"""Loop gain via Tian's loop-based two-port algorithm, on the MNA system.

Implements Eq. 30 of Tian, Visvanathan, Hantgan, Kundert, "Striving for
small-signal stability", IEEE Circuits & Devices Mag., Jan. 2001 -- the
BILATERAL return-loop model, which accounts for reverse transmission around
the loop (the unilateral 2-readout combination T = -(TvTi-1)/(Tv+Ti+2) is
the paper's *normal* return ratio and errs by the reverse-transmission term,
~1 dB in this fixture's deep-cancellation tail; see docs/loopgain-plan.md).

The probe is a designated 0-V source branch in the loop (schematic: analogLib
``iprobe``, mapped to a CIN vsource; the branch is a DC short, so the bias is
untouched). Two analyses on the SAME matrix A (the paper's double-injection,
Eqs. 22-23), four readouts:

- E1, series unit voltage on the probe's branch row (exactly what
  ``build_mna(input_name=probe)`` produces):   B = -i_b,  D = v_p ;
- E2, unit current into the p-side node:       A = -i_b,  C = v_q
  (with the 0-V branch present, v_q = v_p identically here).

    T = (2*(A*D - B*C) - A + D) / (2*(B*C - A*D) + A - D + 1)      [Eq. 30]

Every float evaluation of these reads -- the scans, the reduction
pursuit, the compensation updater, the margin ledger's derivatives --
goes through analysis.tianreads, which also documents why read C is
taken on row p there.

All readouts are Cramer ratios over the shared determinant Dt = det A, so T
assembles into an exact rational in s (numerators Nb_v, Np_v from E1 and
Nb_p, Nq_p from E2):

    T = [2*(Nb_v*Nq_p - Nb_p*Np_v) + Dt*(Nb_p + Np_v)]
        / [2*(Nb_p*Np_v - Nb_v*Nq_p) - Dt*(Nb_p + Np_v) + Dt**2]

A symbolic solve uses a form of Eq. 30 that is linear in determinants.
Let W = det(A with column b set to e_p and column q set to e_b). By
Cramer's rule for two columns, W/Dt is the 2x2 determinant of the two
solves on rows b and q, and with v_q = v_p - 1 under E1 it equals
A - (A*D - B*C). The product term of Eq. 30 is therefore W, which up to
sign is the minor of A with rows {b, p} and columns {b, q} removed, as
the Desnanot-Jacobi identity says, and

    T = -N / (Dt - N),   N = Np_v - Nb_p - 2 W

with Np_v = adj[p, b] and Nb_p = adj[b, p]: four determinants of one
matrix, and no product of two polynomials.

Sign convention matches Spectre ``stb`` (which implements the same paper):
arg T = +180 deg at DC, PM = arg T at |T| = 1, GM at arg T = 0. Validated
against the stb fixture to <=0.02 dB over the FULL sweep to 10 GHz,
reverse-transmission tail included. Dead ends kept for the record: the
across-branch current injection (degenerate: everything flows through the
0-V short), and a branch-opening determinant ratio (a wire is not a Bode
element; the determinant identity lives in return_ratio() below, per the
paper's device-based gain-nulling algorithm).
"""
from __future__ import annotations

import dataclasses

import numpy as np

import sympy as sp

from ..engine.mna import (MnaError, MnaSystem, S, TransferFunction,
                          _det, hybrid_split, numeric_A, numeric_subs,
                          sanitize, solve_det_ratio)
from ..keep import is_all
from .tianreads import combine as tian_combine_reads
from .tianreads import probe_rows, reads

# the cancel-ops guard lives in engine.interp: one number for
# every "skip the final cancel() when the expression is huge"
# site
from ..engine.interp import _CANCEL_OPS_LIMIT, numeric_s_dets


def _probe_nodes(system: MnaSystem, probe: str) -> tuple[int, int]:
    """Node-row indices (p, q) of the probe branch, from its incidence
    column: +1 on the p row, -1 on the q row. tianreads.probe_rows
    does the lookup and checks that the branch is closed."""
    r = probe_rows(system, probe)
    return r.p, r.q


class NumericTian:
    """The numeric Eq. 30 for SCAN pricing: per frequency, the Tian
    loop gain needs the series-voltage solve x_v = Z z (the system is
    built with input_name=probe, so z is the unit probe injection) and
    the p-node current solve x_i = Z[:, p] -- a COLUMN of the same
    inverse. Four scalars combine into T, so a candidate's rank-one
    update of Z updates T through the same reads: the ac-ground and
    removal scans price against the loop gain with the identical
    one-inverse-per-frequency machinery they use for a transfer. The
    reads and the combination are those of analysis.tianreads; read C
    is taken on row `c`."""

    def __init__(self, system: MnaSystem, probe: str):
        self.probe_rows = probe_rows(system, probe, injected=True)
        self.ib = self.probe_rows.ib
        self.p, self.q = self.probe_rows.p, self.probe_rows.q
        self.c = self.probe_rows.c

    #: the rows a scan must read/update per solve
    @property
    def rows(self):
        return tuple(dict.fromkeys((self.ib, self.p, self.c)))

    @staticmethod
    def combine(xv_ib, xv_p, xi_ib, xi_c):
        """T from the four Tian reads (stb sign convention): entries
        ib and p of the series-voltage solve, ib and c of the current
        solve."""
        return tian_combine_reads(-xv_ib, xv_p, -xi_ib, xi_c)

    def response(self, Z, z):
        """T at one frequency from the full inverse Z and the probe
        rhs z, plus the two solve vectors for candidate updates."""
        xv = Z @ z
        xi = Z[:, self.p]
        return self.combine(xv[self.ib], xv[self.p],
                            xi[self.ib], xi[self.c]), xv, xi


def numeric_loop_response(primitives, ground, probe, freqs,
                          alias=None) -> np.ndarray:
    """T(f) of the circuit, numerically: one inverse per frequency
    through NumericTian. The scans' joint re-solve and the reduction
    bench's measured comparison, for the loop-gain contract."""
    from ..engine.mna import build_mna

    system = build_mna(primitives, ground, probe, alias)
    tian = NumericTian(system, probe)
    A = numeric_A(system, "numeric loop response")
    fn = sp.lambdify(S, A, "numpy")
    z = np.array(system.z.tolist(), dtype=complex).ravel()
    out = np.empty(len(freqs), dtype=complex)
    for i, f in enumerate(np.atleast_1d(np.asarray(freqs, dtype=float))):
        Z = np.linalg.inv(np.asarray(fn(2j * np.pi * f), dtype=complex))
        out[i], _xv, _xi = tian.response(Z, z)
    return out


def tian_determinants(system: MnaSystem, probe: str,
                      progress=None) -> dict:
    """The five Cramer determinants the numeric Eq. 30 combines, as
    exact polynomials in s at the system's numeric values:

      Dt    the shared system determinant
      Nb_v  i_b under the series-voltage injection E1  (B = -Nb_v/Dt)
      Np_v  v_p under E1                               (D =  Np_v/Dt)
      Nb_p  i_b under the p-side current injection E2  (A = -Nb_p/Dt)
      Nq_p  v_q under E2                               (C =  Nq_p/Dt)

    Exposed because each determinant is MULTILINEAR in the element
    values -- affine in every element that stamps once -- while the
    Eq. 30 combination of them is quadratic (den = -num + Dt^2).
    A parametric study therefore needs only the four corner
    determinants of a pair to pin that pair's whole dependence
    EXACTLY, instead of one assembled solve per parameter point: with
    d_S the determinant with the elements of S removed,

      d(a, b) = d_ab + (d_b - d_ab) a + (d_a - d_ab) b
                     + (d_0 - d_a - d_b + d_ab) a b

    for scale factors a, b. One nominal, n single-removal and
    C(n,2) pair-removal evaluations thus fix every pair-plane of an
    n-element study, and every root locus and sensitivity jet on it
    follows analytically -- no finite differences, no step size.
    Multiplicity caveat: a symbol carrying k stamps (matched twins
    share one symbol) is degree k, not affine, and needs k+1 points
    per dimension.

    progress: optional callable(done, total) over the sweep's
    determinants, as for solve_tf."""
    rows = probe_rows(system, probe, injected=True)
    ib, p, q = rows.ib, rows.p, rows.q
    z_i = sp.zeros(system.A.rows, 1)
    z_i[p, 0] = 1                       # unit current into the p side (E2)
    A_num = numeric_A(system, "Tian determinants")
    z_v = system.z

    def cramer(col: int, z: sp.Matrix) -> sp.Matrix:
        Ak = A_num.copy()
        Ak[:, col] = z
        return Ak

    # the numeric-s sweep, not five QQ[s] determinants: the same exact
    # polynomials (bit-identical, checked on the fastldo and Miller
    # fixtures), about 3x faster overall on a 31x31 LDO (130 numeric-s
    # dets at 0.1 s against 5 symbolic ones at 8 s) -- and the sweep
    # reports progress and can cancel
    keys = ("Nb_v", "Np_v", "Nb_p", "Nq_p")
    Dt, nums = numeric_s_dets(
        A_num, [cramer(ib, z_v), cramer(p, z_v),
                cramer(ib, z_i), cramer(q, z_i)], progress)
    return {"Dt": Dt, **dict(zip(keys, nums))}


def tian_linear(system: MnaSystem, probe: str) -> tuple[list, list]:
    """Eq. 30 as -N/(Dt - N), linear in four determinants of the system
    matrix (module docstring): the (num, den) combinations that
    engine.mna.solve_det_ratio takes, each [(coefficient, reps)], reps
    the columns replaced by unit vectors as (column, row) pairs. The
    minor W rests on v_q = v_p - 1 under E1, which holds because
    probe_rows has checked the branch row is exactly v_p - v_q."""
    rows = probe_rows(system, probe)
    ib, p, q = rows.ib, rows.p, rows.q
    n_d = ((p, ib),)                    # Np_v = adj[p, b]: v_p under E1
    n_a = ((ib, p),)                     # Nb_p = adj[b, p]: i_b under E2
    w = ((ib, p), (q, ib))               # the second-order minor
    N = [(1, n_d), (-1, n_a), (-2, w)]
    return ([(-c, r) for c, r in N],
            [(1, ())] + [(-c, r) for c, r in N])


def tian_combine(d: dict):
    """Eq. 30 from the five determinants: returns (num, den) with
    T = -num/den. The single place the combination is spelled, shared
    by loop_gain's numeric path and by parametric studies that
    reconstruct T from determinants they varied themselves."""
    Dt, Nb_v, Np_v = d["Dt"], d["Nb_v"], d["Np_v"]
    Nb_p, Nq_p = d["Nb_p"], d["Nq_p"]
    num = sp.expand(2 * (Nb_v * Nq_p - Nb_p * Np_v)
                    + Dt * (Nb_p + Np_v))
    den = sp.expand(2 * (Nb_p * Np_v - Nb_v * Nq_p)
                    - Dt * (Nb_p + Np_v) + Dt * Dt)
    return num, den


def loop_gain(system: MnaSystem, probe: str, keep=(),
              progress=None, note=None) -> TransferFunction:
    """Tian loop gain at `probe` (a 0-V vsource branch inside the loop),
    as an exact rational T(s) in the Spectre stb sign convention.

    `system` must be built with ``input_name=probe`` so the series-voltage
    injection RHS is in place. keep follows the tf() convention: [] (the
    default; None is its alias) fully numeric (the five Cramer
    determinants of tian_determinants, by solve_tf's numeric-s sweep),
    [names] hybrid, ALL fully symbolic -- one solve of the four
    determinants of tian_linear by engine.mna.solve_det_ratio, routed
    like tf(), so kept symbols stay symbolic in T."""
    probe_rows(system, probe, injected=True)

    if not is_all(keep):
        keep = [] if keep is None else list(keep)
    # Eq. 30 linear in four determinants of the one matrix, solved as
    # one job and cancelled by one gcd, the numeric case included: the
    # quadratic form of tian_combine carries det A in both numerator and
    # denominator, and the numeric T kept it, at twice the degree, with
    # coefficients no explanation of the numerals could match. The four
    # rational solves combined through their products, which this also
    # replaces, grew to the size of the answer before it cancels: a
    # regulator with ten kept symbols reached millions of terms. Eq. 30
    # yields the classical return ratio, positive real at DC under
    # negative feedback; Spectre's loopGain displays -T, and the stb
    # convention is followed throughout.
    from ..phases import SOLVING, announce

    announce(note, SOLVING)
    if note is not None:
        note("Tian: det A, two cofactors and one second-order minor, "
             "in one solve")
    num, den = tian_linear(system, probe)
    expr = solve_det_ratio(system, num, den, keep, progress=progress,
                           note=note)

    return TransferFunction(expr=expr, values=dict(system.values),
                            symbols=dict(system.symbols))


def reduced_loop_gain(analyzer, probe: str, keep=(), *,
                      tol_db: float = 0.5,
                      fmin: float = 1e3, fmax: float = 1e7,
                      max_elements=None, phase_tol_deg=None,
                      strategy=None, strategy_opts=None,
                      progress=None, note=None):
    """Reduced-ORDER Tian loop gain: keep only the reactances that
    shape T(s) over the band under the tolerance strategy, zero the
    rest, then solve T on the pruned system. The transfer pursuit's
    exact greedy runs unchanged -- only the response evaluator
    differs: T is the Eq.-30 combination of two per-frequency solves
    (series-voltage and p-side current injections), so removing a
    reactance is the same stamp subtraction from Q.

    Returns (TransferFunction, ReactanceReduction)."""
    red, system, vals, keepl = loop_reactance_pursuit(
        analyzer, probe, keep, tol_db=tol_db, fmin=fmin, fmax=fmax,
        max_elements=max_elements, phase_tol_deg=phase_tol_deg,
        strategy=strategy, strategy_opts=strategy_opts,
        progress=progress, note=note)
    # with the note: the Log otherwise falls silent after the pursuit
    # for as long as the solve and its combination take
    from ..phases import SOLVING, announce

    announce(note, SOLVING)
    T = loop_gain(dataclasses.replace(system, values=vals), probe,
                  keepl, progress=progress, note=note)
    return T, red


def loop_reactance_pursuit(analyzer, probe: str, keep=(), *,
                           tol_db: float = 0.5,
                           fmin: float = 1e3, fmax: float = 1e7,
                           max_elements=None, phase_tol_deg=None,
                           strategy=None, strategy_opts=None,
                           progress=None, note=None):
    """The reactance selection of reduced_loop_gain, without its
    solve: which reactances the lowest-order loop gain keeps over the
    band under the strategy. Suggest keep set reads it, so the letters
    it suggests are the ones the solve keeps.

    Returns (ReactanceReduction, system, values with the removed
    reactances at zero, the keep list)."""
    import math

    from ..engine.mna import S
    from .criteria import make_criterion
    from .sensitivity import (ReactanceReduction, _greedy_elimination,
                              _reactive_symbols, _stamp_derivatives)

    from .tianreads import denominator

    system = analyzer.system(probe)
    rows = probe_rows(system, probe)

    subs = numeric_subs(system, "reduced loop gain")
    A_v = system.A.xreplace(subs)
    P = np.array(A_v.xreplace({S: sp.Integer(0)}).tolist(), dtype=complex)
    Q = np.array(A_v.diff(S).tolist(), dtype=complex)
    z_v = np.array(system.z.T.tolist()[0], dtype=complex)
    z_i = np.zeros_like(z_v)
    z_i[rows.p] = 1.0

    ndec = max(1.0, math.log10(fmax / fmin))
    freqs = np.logspace(math.log10(fmin), math.log10(fmax),
                        int(8 * ndec) + 1)
    w = 2j * np.pi * freqs

    def T_of(Q_eff: np.ndarray) -> np.ndarray:
        out = np.empty(len(freqs), dtype=complex)
        for j, wj in enumerate(w):
            An = P + wj * Q_eff
            try:
                xv = np.linalg.solve(An, z_v)
                yi = np.linalg.solve(An, z_i)
            except np.linalg.LinAlgError:
                out[j] = np.nan
                continue
            r = reads(xv, yi, rows)
            out[j] = (tian_combine_reads(*r) if denominator(*r) != 0
                      else np.nan)
        return out

    params = _stamp_derivatives(system, subs)
    stamps = {name: (x0, BP, BQ) for name, x0, BP, BQ in params}
    react_all = sorted(n for n in _reactive_symbols(analyzer)
                       if n in stamps)
    contrib = {c: stamps[c][0] * stamps[c][2] for c in react_all}
    from ..keep import norm_keep_list

    keepl = norm_keep_list(keep)
    keep_set = set(() if is_all(keepl) else keepl)
    # the ticked reactances stay in the model the elimination judges:
    # never a candidate for removal, counted against the limit
    tick = [n for n in react_all if n in keep_set]
    react = [n for n in react_all if n not in keep_set]

    T_full = T_of(Q)
    m = np.isfinite(T_full) & (np.abs(T_full) > 0)
    mag_full = np.abs(T_full)
    crit = make_criterion(strategy=strategy,
                          strategy_opts=dict(strategy_opts or {}),
                          eps=None, tol_db=tol_db,
                          phase_tol_deg=phase_tol_deg)
    sig = crit.window(freqs, mag_full, m, T_full)
    if not sig.any():
        sig = m
    crit.prepare(freqs, T_full, sig)

    def err(Tr: np.ndarray) -> float:
        return crit.error(freqs, T_full, mag_full, Tr, sig)

    if crit.cap is not None and max_elements is None:
        max_elements = crit.cap
    # BACKWARD elimination, not the transfer tool's add-back: an
    # AC-coupled loop (the common DC-closed/AC-open stb rig) is
    # identically zero with every reactance removed, so a from-zero
    # greedy faces an infinite baseline no single restoration can
    # improve. Starting full, the contract holds by construction and
    # each removal is priced against it.
    selected, errors, Tr = _greedy_elimination(
        T_of, err, contrib, react, Q, crit.tol, crit.unit,
        note, progress)
    baseline = float(err(Tr))
    final = errors[-1] if errors else baseline
    n_kept = len(selected) + len(tick)
    met = bool(final <= crit.tol + 1e-12) and \
        (max_elements is None or n_kept <= max_elements)
    if note is not None and not met and \
            max_elements is not None and n_kept > max_elements:
        note(f"{n_kept} reactance(s) remain above the order "
             f"cap {max_elements}: the loop needs them to hold the "
             f"contract")
    red = ReactanceReduction(
        selected=selected, errors_db=errors, baseline_db=baseline,
        tol_db=tol_db, freqs=freqs, metric="complex",
        sig_lo=float(freqs[sig].min()), sig_hi=float(freqs[sig].max()),
        strategy=strategy, met=met,
        metrics=crit.metrics(freqs, Tr, sig),
        h_full=np.where(m, T_full, 0.0), criterion=crit, ticked=tick)

    vals = dict(system.values)
    for n in react:
        if n not in set(selected) and n in vals:
            vals[n] = 0.0
            red.zeroed.append(n)
    return red, system, vals, keepl


def return_ratio(system: MnaSystem, source: str,
                 keep=()) -> TransferFunction:
    """Bode/Rosenstark return ratio of a designated controlled source, via
    the return-difference determinant identity

        F(s) = 1 + RR(s) = det A(k) / det A(k -> 0)

    which holds for a controlled-source gain k (each stamp is rank-one in
    k). One determinant with k kept symbolic yields both evaluations, so
    the hybrid machinery applies: extra `keep` names stay symbolic in RR.

    `source` is the symbol name as used in keep sets (e.g. ``gm_I0.MP2``).
    When matched devices share the symbol, RR is the joint return ratio of
    ALL stamps carrying it -- the pair acting together.

    Convention: classical Bode -- RR is positive real at DC for negative
    feedback. The Spectre-stb loop gain of a probe in the same loop is
    approximately ``-RR`` wherever the loop signal flows through the
    source (they differ by forward feedthrough that bypasses it, e.g. the
    C_C path at high frequency). `system` needs no excitation
    (``input_name=None``)."""
    name = sanitize(source)
    if name not in system.symbols:
        cands = sorted(n for n in system.symbols if name.split("_")[0] in n)
        raise MnaError(
            f"source {source!r}: no such symbol; close matches: {cands[:6]}")
    if name not in system.values:
        raise MnaError(f"source {source!r} has no numeric operating-point "
                       f"value to evaluate the return difference at")

    x = system.symbols[name]
    val = sp.Rational(repr(system.values[name]))
    if is_all(keep):                              # fully symbolic
        A_h = system.A
    else:
        subs, _ = hybrid_split(system,
                               [name] + list(() if keep is None else keep))
        A_h = system.A.xreplace(subs)

    # One determinant, a polynomial in s, x and the kept symbols. The
    # expansion by minors over a polynomial ring (engine/polydet.py)
    # serves the fully symbolic case whatever its size, and a hybrid or
    # numeric one when its plan is small; the split by powers of x and
    # the cancellation happen in the ring. The fraction-field
    # determinant stays for the matrices that path declines.
    from ..engine.mna import _direct_job
    from ..engine.interp import direct_memory_budget
    from ..engine.polydet import HYBRID_PLAN_MINORS, PolyDetMemory

    job = _direct_job(A_h, [], [], system,
                      max_minors=None if is_all(keep) else HYBRID_PLAN_MINORS)
    pair = None
    if job is not None:
        job.mem_budget = direct_memory_budget()
        try:
            pair = job.det_ratio(x, val)
        except PolyDetMemory:
            raise MnaError(
                f"the determinant outgrew the memory a direct solve may "
                f"use ({job.mem_budget / 2 ** 30:.2g} GB; "
                f"CIN_DIRECT_MEMORY_GB sets it): keep fewer symbols "
                f"symbolic") from None
    if pair is not None:
        expr = pair[0] / pair[1]
    else:
        D = _det(A_h)
        num = sp.expand(D.xreplace({x: val})
                        - D.xreplace({x: sp.Integer(0)}))
        den = sp.expand(D.xreplace({x: sp.Integer(0)}))
        expr = num / den
        if sp.count_ops(expr) <= _CANCEL_OPS_LIMIT:
            expr = sp.cancel(expr)
    return TransferFunction(expr=expr, values=dict(system.values),
                            symbols=dict(system.symbols))
