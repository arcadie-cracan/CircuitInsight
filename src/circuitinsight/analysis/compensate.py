"""Candidate compensation-branch screening (milestone N-A of
docs/compensation-synthesis-plan.md).

Only OP-invariant candidates are considered: a capacitor or series-RC branch
across a node pair (or node to ground) carries no DC current, so the
operating point of the reconstruction is untouched -- one DC solve spans the
whole compensation design space. Adding admittance Y(s) across incidence
vector b is a rank-one MNA update,

    det(A + Y b b^T) = det(A) * (1 + Y(s) * Z_port(s)),
    Z_port = b^T A^{-1} b   (driving-point impedance across the candidate),

the one-port return-ratio identity (Tian Eqs. 4-8 / Bode). Everything here
follows from it:

- **screening**: sensitivities of every natural frequency p to a new cap at
  every pair, dp/dC = -p (w*.b)(b.v) / (w*. A' v), with w, v the left/right
  null vectors of A(p) -- ALL pairs at once from one SVD per pole;
- **exact loci**: Z_port as an exact rational Nz/D (two Cramer solves per
  pair); a cap C moves the natural frequencies to the roots of
  D(s) + s C Nz(s); a series RC to the roots of D (1 + sRC) + s C Nz;
- **the design goal**, stated the structured-design (Delft) way rather than
  as a bare phase-margin floor: the servo (closed-loop) response should be
  maximally flat (Butterworth poles), and the attainable bandwidth is
  budgeted by the midband loop gain and the n dominant loop poles,

      omega_h = |(1 - L_MB) * prod_{i=1..n} p_i|^{1/n}.

  Compensation places poles on that Butterworth circle; PM/GM stay derived,
  reported metrics. (Verhoeven et al., Structured Electronic Design; the
  TU Delft webbook formulates the goal exactly so.)

Second objective: **least area** -- among goal-achieving networks, minimize
the total added capacitance (primary; caps dominate area) with resistance
as a weighted secondary. The screening leverage |dp/dC| is the
area-efficiency proxy: Miller-multiplied bridges and phantom zeros move
poles per femtofarad, load caps per picofarad.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import sympy as sp

from ..engine.mna import (MnaError, MnaSystem, S, _det, numeric_A,
                          scaled_roots)
from . import tianreads


def _pair_incidence(system: MnaSystem, node_a: str, node_b: str | None):
    """Incidence vector b for a branch node_a -> node_b (None = ground)."""
    n = system.A.rows
    b = np.zeros(n)
    if node_a not in system.node_index:
        raise MnaError(f"unknown node {node_a!r}")
    b[system.node_index[node_a]] = 1.0
    if node_b is not None:
        if node_b not in system.node_index:
            raise MnaError(f"unknown node {node_b!r}")
        b[system.node_index[node_b]] -= 1.0
    return b


@dataclass
class PoleCapScreen:
    """Sensitivity of one natural frequency to a unit cap at every candidate
    pair: dp/dC in (rad/s)/F, keyed by (node_a, node_b) with node_b=None for
    a shunt-to-ground candidate."""
    pole_hz: complex
    dpdc: dict[tuple[str, str | None], complex] = field(default_factory=dict)

    def ranked(self, top: int = 10):
        """Pairs by |dp/dC| descending -- where a small cap moves THIS pole
        the most (the direction of movement is the complex phase)."""
        return sorted(self.dpdc.items(), key=lambda kv: -abs(kv[1]))[:top]


def cap_pole_screen(system: MnaSystem, n_poles: int = 4,
                    pairs=None) -> list[PoleCapScreen]:
    """Screen every candidate pair against the first n_poles natural
    frequencies. One SVD per pole; O(N^2) pairs read off the null vectors.

    dp/dC = -p * (conj(w).b)(b.v) / (conj(w). A'(p) v)   [A = P + s Q]
    """
    A_v = numeric_A(system)
    Q = np.array(A_v.diff(S).tolist(), dtype=complex)
    P = np.array(A_v.xreplace({S: sp.Integer(0)}).tolist(), dtype=complex)

    den = system_det(system)
    roots = scaled_roots(den.all_coeffs())      # the full det ladder
    roots = roots[np.argsort(np.abs(roots))]
    roots = roots[np.abs(roots) > 0][:n_poles]

    nodes = sorted(system.node_index, key=system.node_index.get)
    nn = len(nodes)
    if pairs is None:
        pairs = [(nodes[i], nodes[j]) for i in range(nn)
                 for j in range(i + 1, nn)]
        pairs += [(n_, None) for n_ in nodes]

    out = []
    for p in roots:
        M = P + p * Q
        U, sv, Vh = np.linalg.svd(M)
        v = Vh[-1].conj()
        w = U[:, -1]
        denom = np.vdot(w, Q @ v)
        wj = w.conj()
        scr = PoleCapScreen(pole_hz=complex(p / (2 * np.pi)))
        for (na, nb) in pairs:
            ia = system.node_index[na]
            wb = wj[ia]
            bv = v[ia]
            if nb is not None:
                ib = system.node_index[nb]
                wb = wb - wj[ib]
                bv = bv - v[ib]
            scr.dpdc[(na, nb)] = complex(-p * wb * bv / denom)
        out.append(scr)
    return out


def port_impedance_rational(system: MnaSystem, node_a: str,
                            node_b: str | None = None, D=None):
    """Exact rational Z_port = Nz/D across (node_a, node_b|ground):
    two Cramer numerators over the shared determinant. Returns
    (Nz, D) as sympy Polys in s. `D`, when given, is det A as a Poly:
    it depends only on the system, and the suggester recomputed it for
    every candidate (15 symbolic determinants of 43 on the Miller
    bench)."""
    A_v = numeric_A(system)
    b = _pair_incidence(system, node_a, node_b)
    z = sp.Matrix([[sp.Integer(int(x))] for x in b])

    def cramer(col: int) -> sp.Expr:
        Ak = A_v.copy()
        Ak[:, col] = z
        return _det(Ak)

    ia = system.node_index[node_a]
    Nz = cramer(ia)
    if node_b is not None:
        Nz = Nz - cramer(system.node_index[node_b])
    if D is None:
        D = system_det(system)
    return sp.Poly(sp.expand(Nz), S), D


def port_polys_exact(system: MnaSystem, pairs):
    """(D, {pair: {k: coefficient of s^k}}): det A and the port
    numerators Nz(s) = b' adj(A(s)) b of many branch pairs, exactly, by
    evaluation and interpolation instead of symbolic determinants.

    The two Cramer determinants per pair and det A were 393 s and 14 s
    of the folded cascode's phase-margin search, spent in sympy's
    fraction arithmetic in s. A = P + s Q is n x n and linear in s, so
    det A has degree at most n and each Nz at most n - 1: n + 1 points
    fix them all. At each integer point one exact rational LU gives
    det A and A^-1 B for every pair at once, Nz = det A * b' A^-1 b, and
    one exact Vandermonde solve returns the coefficients. Exact, so the
    coefficients are those of the Cramer path and so are the roots;
    floating point was tried first and lost 2.6 % on the fc's clustered
    closed-loop poles, a cluster of k near-equal roots moving as the
    k-th root of the coefficient error. A point where A is singular is
    skipped for the next integer."""
    from sympy import QQ
    from sympy.polys.matrices import DomainMatrix
    from sympy.polys.matrices.exceptions import DMNonInvertibleMatrixError

    A = numeric_A(system)
    n = A.rows
    Pd = DomainMatrix.from_Matrix(A.xreplace({S: sp.Integer(0)})
                                  ).convert_to(QQ)
    Qd = DomainMatrix.from_Matrix(A.diff(S)).convert_to(QQ)
    pairs = list(pairs)
    B = np.column_stack([_pair_incidence(system, *p) for p in pairs]) \
        if pairs else np.zeros((n, 0))
    Bd = DomainMatrix([[QQ(int(x)) for x in row] for row in B.tolist()],
                      (n, len(pairs)), QQ)
    pts, rows = [], []
    k = 0
    while len(pts) < n + 1:
        k += 1
        if k > 4 * n + 8:
            raise MnaError("too many singular points for the port "
                           "interpolation")
        Ak = Pd + Qd * QQ(k)
        d = Ak.det()
        if d == 0:
            continue
        try:
            X = Ak.lu_solve(Bd) if pairs else None
        except DMNonInvertibleMatrixError:
            continue
        vals = [d]
        for j in range(len(pairs)):
            col = [QQ(int(x)) for x in B[:, j]]
            vals.append(d * sum((col[i] * X[i, j].element
                                 for i in range(n) if col[i]), QQ(0)))
        pts.append(k)
        rows.append(vals)
    V = DomainMatrix([[QQ(p) ** e for e in range(n + 1)] for p in pts],
                     (n + 1, n + 1), QQ)
    Y = DomainMatrix(rows, (n + 1, len(pairs) + 1), QQ)
    Cf = V.lu_solve(Y)                     # Cf[e, j]: coeff of s^e
    to = QQ.to_sympy
    dco = {e: to(Cf[e, 0].element) for e in range(n + 1)
           if Cf[e, 0].element != 0}
    D = sp.Poly.from_dict({(e,): v for e, v in dco.items()}, S) \
        if dco else sp.Poly(0, S)
    nums = {}
    for j, p in enumerate(pairs):
        nums[p] = {e: to(Cf[e, j + 1].element) for e in range(n + 1)
                   if Cf[e, j + 1].element != 0}
    return D, nums


def system_det(system: MnaSystem) -> sp.Poly:
    """det A of the system as a Poly in s, the D every port impedance of
    it shares: exact, by interpolation (port_polys_exact), the symbolic
    determinant only if too many points are singular. The candidate
    screen and the pole participation each took 20 s of the folded
    cascode's search on the symbolic one."""
    # memoized on the system: the screen, the participation and the
    # suggester each ask for it; keyed on the matrix and the values, so
    # a system whose values change is never served a stale det
    key = (id(system.A), tuple(sorted(system.values.items())))
    hit = system.__dict__.get("_det_memo")
    if hit is not None and hit[0] == key:
        return hit[1]
    try:
        D = port_polys_exact(system, [])[0]
    except MnaError:
        D = sp.Poly(sp.expand(_det(numeric_A(system))), S)
    system.__dict__["_det_memo"] = (key, D)
    return D


def _scaled_roots(poly: sp.Poly) -> np.ndarray:
    """Sorted roots of a sympy Poly through the engine's frequency-scaled
    rooting -- ONE algorithm. The max-normalized float64 conversion that
    lived here loses roots once the ladder outgrows float64 (the poles()
    lesson), and these polys carry the full det-of-A ladder INSIDE the
    sizing loop."""
    r = scaled_roots(poly.all_coeffs())
    return r[np.argsort(np.abs(r))]


def _is_rhp(poles, rel_tol: float = 1e-6) -> bool:
    """True if any natural frequency is genuinely in the right half plane,
    by a SCALE-INVARIANT damping test: a pole p counts as unstable only when
    Re(p) > rel_tol * |p| (its damping ratio is negative by more than the
    noise floor).

    An absolute threshold in Hz (the old `poles.real > 1e-3`) is fragile: a
    high-degree characteristic polynomial rooted numerically gives its large
    (GHz) roots an absolute real-part error of ~|p|*eps, which on a fast
    circuit is many orders above 1 mHz -- so a genuinely stable pole would be
    misread as unstable and its candidate spuriously dropped. The relative
    test tracks the pole magnitude, so the same numerical noise (Re/|p| ~
    1e-9..1e-12) never trips it while a real instability (Re/|p| from ~1e-4
    up to O(1)) always does. Poles negligible against the spectral scale
    (numerical zeros near the origin) are ignored -- their relative real part
    is meaningless."""
    p = np.asarray(poles, dtype=complex)
    if p.size == 0:
        return False
    mag = np.abs(p)
    scale = mag.max()
    if scale == 0:
        return False
    live = mag > 1e-9 * scale                    # ignore origin/zero roots
    return bool(np.any(p.real[live] > rel_tol * mag[live]))


def cap_locus(system: MnaSystem, node_a: str, node_b: str | None,
              C_values) -> list[np.ndarray]:
    """Natural frequencies (Hz, sorted by |.|) after adding a capacitor C
    across the pair, for each C: roots of D(s) + s*C*Nz(s). Exact rank-one
    update -- no re-solve of the network per value."""
    Nz, D = port_impedance_rational(system, node_a, node_b)
    s = S
    out = []
    for C in np.atleast_1d(C_values):
        poly = sp.Poly(D.as_expr() + s * sp.Rational(repr(float(C)))
                       * Nz.as_expr(), s)
        out.append(_scaled_roots(poly) / (2 * np.pi))
    return out


def rc_locus(system: MnaSystem, node_a: str, node_b: str | None,
             C: float, R_values) -> list[np.ndarray]:
    """Natural frequencies after adding a series R-C branch across the pair:
    roots of D(s)*(1 + sRC) + s*C*Nz(s), per R."""
    Nz, D = port_impedance_rational(system, node_a, node_b)
    s = S
    Cq = sp.Rational(repr(float(C)))
    out = []
    for R in np.atleast_1d(R_values):
        Rq = sp.Rational(repr(float(R)))
        poly = sp.Poly(D.as_expr() * (1 + s * Rq * Cq)
                       + s * Cq * Nz.as_expr(), s)
        out.append(_scaled_roots(poly) / (2 * np.pi))
    return out


# ------------------------------------------------- the Delft-style goal


def servo_bandwidth(T, n: int) -> float:
    """Attainable MFM (Butterworth) servo bandwidth in Hz from the loop
    gain: omega_h = |(1 - L_MB) * prod_{i=1..n} p_i|^{1/n} with L_MB the
    midband (DC here) loop gain and p_i the n dominant loop poles
    (structured-design bandwidth budget; homogeneous, so evaluated in Hz).
    `T` is the loop-gain TransferFunction in the stb convention (T(0)
    negative real under negative feedback)."""
    # the exact-coefficient read: a near-DC value is usually the largest
    # the loop gain takes, but float64 on a big assembled rational can
    # still cancel or overflow term-wise; poles() below pays for the
    # exact machinery anyway, so the Horner point is free
    l0 = complex(T.numeric_hp([1e-3])[0])
    poles = T.poles()[:n]
    if len(poles) < n:
        raise MnaError(f"loop gain has only {len(poles)} poles, need {n}")
    prod = np.prod(np.abs(poles))
    return float(abs(1 - l0) ** (1.0 / n) * prod ** (1.0 / n))


def butterworth_targets(f_h: float, n: int) -> np.ndarray:
    """Target closed-loop pole positions (Hz, complex, LHP) for an n-th
    order Butterworth (MFM) response with bandwidth f_h."""
    k = np.arange(n)
    ang = np.pi * (2 * k + n + 1) / (2 * n)
    return f_h * np.exp(1j * ang)


# ============================ N-B: semantic candidate generation =========


def dc_gain_matrix(system: MnaSystem):
    """Node-to-node DC voltage-gain proxies a[i, j] = Z_ij(0)/Z_jj(0): the
    voltage appearing at node i when node j is driven, sources zeroed --
    the detector behind Miller-bridge candidates (strongly inverting pairs
    get Miller multiplication). Returns (nodes, a)."""
    A_v = numeric_A(system)
    P = np.array(A_v.xreplace({S: sp.Integer(0)}).tolist(), dtype=float)
    M = np.linalg.inv(P)
    nodes = sorted(system.node_index, key=system.node_index.get)
    n = len(nodes)
    Z = M[:n, :n]
    d = np.diag(Z).copy()
    d[np.abs(d) < 1e-300] = np.inf
    return nodes, Z / d[None, :]


def miller_candidates(system: MnaSystem, min_gain: float = 2.0):
    """Bridge positions across inverting gain >= min_gain: candidate
    pole-splitting (Miller) pairs, strongest inversion first. Returns
    [(node_in, node_out, gain)] with gain = a(out from in) < 0."""
    nodes, a = dc_gain_matrix(system)
    out = []
    n = len(nodes)
    for j in range(n):              # driven (stage input)
        for i in range(n):          # response (stage output)
            if i != j and a[i, j] < -min_gain:
                out.append((nodes[j], nodes[i], float(a[i, j])))
    out.sort(key=lambda t: t[2])
    return out


def pole_participation(system: MnaSystem, n_poles: int = 4):
    """Which nodes own each natural frequency: modal participation
    |w_k conj * v_k| per node from the left/right null vectors, normalized.
    Shunt/damping candidates go where the offending pole lives. Returns
    [(pole_hz, [(node, participation), ...] descending)]."""
    A_v = numeric_A(system)
    Q = np.array(A_v.diff(S).tolist(), dtype=complex)
    P = np.array(A_v.xreplace({S: sp.Integer(0)}).tolist(), dtype=complex)
    den = system_det(system)
    # frequency-scaled rooting on the SYMPY coefficients: the max-scaled
    # float64 conversion loses roots outright once the coefficient
    # ladder outgrows float64 (the poles() lesson) -- these are the
    # CLOSED-loop natural frequencies, a wide ladder on any full bench
    roots = scaled_roots(den.all_coeffs())
    roots = roots[np.argsort(np.abs(roots))]
    roots = roots[np.abs(roots) > 0][:n_poles]

    nodes = sorted(system.node_index, key=system.node_index.get)
    n = len(nodes)
    out = []
    for p in roots:
        U, sv, Vh = np.linalg.svd(P + p * Q)
        v = Vh[-1].conj()
        w = U[:, -1]
        part = np.abs(w[:n].conj() * v[:n])
        tot = part.sum() or 1.0
        ranked = sorted(zip(nodes, part / tot), key=lambda t: -t[1])
        out.append((complex(p / (2 * np.pi)), ranked))
    return out


class LoopGainUpdater:
    """Sherman-Morrison fast path: the Eq.-30 loop gain at the probe,
    re-evaluated for ANY candidate branch (pair, Y(s)) on a frequency grid
    without re-factoring the network. Per frequency, A^{-1} and the two
    injection solutions are cached; a candidate updates each solution in
    closed form:

        x_new = x - Y (b.x) / (1 + Y b.A^{-1}b) * (A^{-1}b).

    Scores phantom-zero / damping candidates by their effect on the loop
    gain near the crossover; feeds the MFM cost in N-C."""

    def __init__(self, system: MnaSystem, probe: str, freqs):
        if probe not in system.branch_index:
            raise MnaError(f"probe {probe!r} is not a branch")
        self.system = system
        self.probe = probe
        self.freqs = np.atleast_1d(np.asarray(freqs, dtype=float))
        self.rows = tianreads.probe_rows(system, probe, grounded_q=True)
        self.ib, self.ip, self.iq = self.rows.ib, self.rows.p, self.rows.q

        A_v = numeric_A(system, "loop-gain updater")
        fn = sp.lambdify(S, A_v, "numpy")
        self.Minv, self.xv, self.xi = [], [], []
        for f in self.freqs:
            M = np.linalg.inv(np.asarray(fn(2j * np.pi * f), complex))
            xv, xi = tianreads.columns(M, self.rows)
            self.Minv.append(M)
            self.xv.append(xv)
            self.xi.append(xi)

    def __getstate__(self):
        """Pickle by RECIPE, not by state: the lambdified matrix
        function cannot cross a process boundary, and the cached
        inverses are 300 dense matrices nobody wants on a pipe. The
        engine process ships (system, probe, freqs); the GUI side
        rebuilds -- the same one-time cost the bench paid in-process."""
        return {"system": self.system, "probe": self.probe,
                "freqs": self.freqs}

    def __setstate__(self, state):
        self.__init__(state["system"], state["probe"], state["freqs"])

    def _tian(self, xv, xi):
        """T from the two solves, cached or updated, through the shared
        reads. A branch added across node rows leaves the probe's own
        row as probe_rows checked it, so the closed 0-V branch that
        read C on row p relies on still holds."""
        return tianreads.combine(*tianreads.reads(xv, xi, self.rows))

    def baseline(self) -> np.ndarray:
        return np.array([self._tian(xv, xi)
                         for xv, xi in zip(self.xv, self.xi)])

    def with_branch(self, node_a: str, node_b: str | None,
                    Y_of_s) -> np.ndarray:
        """T(j 2 pi f) with admittance Y (callable of s) added across the
        pair, via Sherman-Morrison on the cached solutions."""
        # everything but Y depends on the pair alone: M b, b'M b and the
        # projections of the two solves, at the read rows only. Cached
        # per pair, a sizing grid point is O(frequencies); recomputed
        # per point it was 44 s of the Miller bench's 158 s search
        bMb, bxv, bxi, Mb, xv0, xi0 = self._pair_terms(node_a, node_b)
        Y = np.array([complex(Y_of_s(2j * np.pi * f))
                      for f in self.freqs])
        den = 1 + Y * bMb
        xv = xv0 - (Y * bxv / den)[:, None] * Mb
        xi = xi0 - (Y * bxi / den)[:, None] * Mb
        # columns 0..3 are the read rows ib, p, ib, c: the reads
        # (B, D, A, C) = (-xv[ib], xv[p], -xi[ib], xi[c]) over frequency
        return tianreads.combine(-xv[:, 0], xv[:, 1], -xi[:, 2], xi[:, 3])

    def _pair_terms(self, node_a: str, node_b: str | None):
        memo = self.__dict__.setdefault("_pair_memo", {})
        key = (node_a, node_b)
        hit = memo.get(key)
        if hit is not None:
            return hit
        b = _pair_incidence(self.system, node_a, node_b)
        r = self.rows
        idx = [r.ib, r.p, r.ib, r.c]
        F = len(self.freqs)
        bMb = np.empty(F, complex)
        bxv = np.empty(F, complex)
        bxi = np.empty(F, complex)
        Mb4 = np.empty((F, 4), complex)
        xv4 = np.empty((F, 4), complex)
        xi4 = np.empty((F, 4), complex)
        for k in range(F):
            Mb = self.Minv[k] @ b
            bMb[k] = b @ Mb
            bxv[k] = b @ self.xv[k]
            bxi[k] = b @ self.xi[k]
            Mb4[k] = Mb[idx]
            xv4[k] = self.xv[k][idx]
            xi4[k] = self.xi[k][idx]
        hit = (bMb, bxv, bxi, Mb4, xv4, xi4)
        memo[key] = hit
        return hit

    def with_branches(self, branches) -> np.ndarray:
        """T(j 2 pi f) with SEVERAL admittance branches added at once
        (Woodbury update on the cached solutions). branches: iterable of
        (node_a, node_b|None, Y_of_s) -- e.g. a mirrored symmetric pair
        for fully-differential compensation."""
        branches = list(branches)
        Bcols = [_pair_incidence(self.system, na, nb)
                 for na, nb, _ in branches]
        B = np.column_stack(Bcols)
        out = np.empty(len(self.freqs), complex)
        for i, f in enumerate(self.freqs):
            s = 2j * np.pi * f
            Yd = np.array([complex(Y(s)) for _, _, Y in branches])
            Minv = self.Minv[i]
            W = Minv @ B                     # dim x k
            G = B.T @ W                      # k x k
            core = np.diag(1.0 / Yd) + G
            xv = self.xv[i] - W @ np.linalg.solve(core, B.T @ self.xv[i])
            xi = self.xi[i] - W @ np.linalg.solve(core, B.T @ self.xi[i])
            out[i] = self._tian(xv, xi)
        return out


def pair_port_rational(system: MnaSystem, pair_a, pair_b):
    """(N11, N12, D): self and cross Cramer numerators of the 2x2 port
    impedance matrix for two branch pairs (N22 = N11 under matched
    symmetry, which is the intended use)."""
    A_v = numeric_A(system)
    b1 = _pair_incidence(system, *pair_a)
    b2 = _pair_incidence(system, *pair_b)
    z1 = sp.Matrix([[sp.Integer(int(x))] for x in b1])
    z2 = sp.Matrix([[sp.Integer(int(x))] for x in b2])

    def functional(zvec, pair):
        Ak = A_v.copy()
        ia = system.node_index[pair[0]]
        Ak[:, ia] = zvec
        n = _det(Ak)
        if pair[1] is not None:
            Ak = A_v.copy()
            Ak[:, system.node_index[pair[1]]] = zvec
            n = n - _det(Ak)
        return n

    N11 = functional(z1, pair_a)
    N12 = functional(z2, pair_a)
    D = _det(A_v)
    return (sp.Poly(sp.expand(N11), S), sp.Poly(sp.expand(N12), S),
            sp.Poly(sp.expand(D), S))


def pair_locus_family(system: MnaSystem, pair_a, pair_b):
    """roots(C, R) for a SYMMETRIC mirrored pair of series-RC branches
    (same Y on both). Under matched symmetry the rank-2 determinant
    factorizes by modes:

        det(I + Y G2) = (1 + Y (Z11+Z12)) (1 + Y (Z11-Z12)),

    so the natural frequencies are the union of two rank-1 loci (the
    even- and odd-mode port impedances) with one copy of the
    unperturbed poles (roots of D) removed -- exact pole/zero
    accounting of F+ F- / D. Assumes the circuit is matched-symmetric
    under the mirror that maps pair_a to pair_b."""
    N11, N12, D = pair_port_rational(system, pair_a, pair_b)
    s = S
    Dx = D.as_expr()
    Np = sp.expand(N11.as_expr() + N12.as_expr())
    Nm = sp.expand(N11.as_expr() - N12.as_expr())
    d_roots = _scaled_roots(D)

    def roots(C: float, R: float = 0.0) -> np.ndarray:
        Cq = sp.Rational(repr(float(C)))
        Rq = sp.Rational(repr(float(R)))
        rr = []
        for Nx in (Np, Nm):
            poly = sp.Poly(Dx * (1 + s * Rq * Cq) + s * Cq * Nx, s)
            rr.append(_scaled_roots(poly))
        allr = list(np.concatenate(rr))
        for dr in d_roots:
            j = min(range(len(allr)), key=lambda m: abs(allr[m] - dr))
            allr.pop(j)
        return np.asarray(allr) / (2 * np.pi)

    return roots


def multi_port_rational(system: MnaSystem, pairs):
    """The k x k matrix of port cofactor-numerators M[i][j] = b_i^T adj(A) b_j
    (so Z_ij = M[i][j]/D) for an arbitrary, not-necessarily-symmetric set of
    branch pairs, plus D = det A. Two Cramer numerators per ordered pair.
    Generalizes pair_port_rational() (which assumes a matched 2-pair)."""
    A_v = numeric_A(system)
    D = _det(A_v)
    zs = [sp.Matrix([[sp.Integer(int(x))]
                     for x in _pair_incidence(system, *p)]) for p in pairs]

    def numer(pi, zj):
        ia = system.node_index[pi[0]]
        Ak = A_v.copy(); Ak[:, ia] = zj
        val = _det(Ak)
        if pi[1] is not None:
            Ak = A_v.copy(); Ak[:, system.node_index[pi[1]]] = zj
            val = val - _det(Ak)
        return sp.expand(val)

    M = [[sp.Poly(numer(pi, zs[j]), S) for j in range(len(pairs))]
         for pi in pairs]
    return M, sp.Poly(sp.expand(D), S)


def pole_scale_of(system: MnaSystem) -> float:
    """Geometric-mean magnitude of the uncompensated finite natural
    frequencies -- ONE symbolic s-determinant. Candidate sweeps reuse it
    across every multi_locus call on the same system."""
    droots = _scaled_roots(system_det(system))
    mag = np.abs(droots[np.abs(droots) > 0])
    return float(np.exp(np.mean(np.log(mag)))) if mag.size else 1.0


def multi_locus(system: MnaSystem, pairs, pole_scale: float | None = None):
    """roots(values) for a SET of independently sized OP-invariant branches
    across `pairs` (values = [(C, R), ...] per branch, R=0 -> plain C):
    the exact closed-loop natural frequencies (Hz) with the k branches
    installed, with no re-solve of the network per value.

    The reconstructed system is linear in s -- A(s) = P + s Q (conductances
    and transconductors are constant, every capacitance stamps s C, no
    inductors) -- so a plain cap adds C into Q across its incidence and a
    series R-C adds an internal node (R into P, C into Q), keeping the
    augmented system linear and giving the branch its LHP zero exactly. The
    natural frequencies are the roots of the characteristic polynomial
    g(s) = det(P + s Q), of degree = the number of dynamic states.

    g is recovered by interpolation on a circle in the scaled variable
    u = s/rho (rho ~ the base pole scale, from the uncompensated finite
    eigenvalues): g(rho*w^m) = sum_j a_j (rho w^m)^j sampled at the M roots of
    unity w^m gives a_j rho^j = FFT(g)/M, so g's coefficients (and hence its
    roots) come out with uniform relative accuracy regardless of the
    coefficient dynamic range -- which a matrix-cap-model bench (every node
    already dynamic, huge-dynamic-range coefficients) has in abundance. This
    is numerically robust for ANY number of branches and any degree, unlike
    forming det(P)/D^(k-1) as a polynomial (whose degree-~k*deg D intermediate
    loses precision as k grows) or the generalized-eigenvalue pencil (blocked
    here by a broken LAPACK ggev, and index-2 anyway from the 0-V probe
    branches). Verified to ~1e-10 against an explicit internal-node stamp for
    plain, mixed and all-RC sets at k up to 4; k=1 matches locus_family, a
    matched 2-pair matches pair_locus_family."""
    A = numeric_A(system)
    P0 = np.array(A.xreplace({S: sp.Integer(0)}).tolist(), dtype=complex)
    Q0 = np.array(A.diff(S).tolist(), dtype=complex)
    n = P0.shape[0]
    k = len(pairs)
    incs = []
    for na, nb in pairs:
        if na not in system.node_index:
            raise MnaError(f"unknown node {na!r}")
        if nb is not None and nb not in system.node_index:
            raise MnaError(f"unknown node {nb!r}")
        incs.append((system.node_index[na],
                     None if nb is None else system.node_index[nb]))

    # radius = geometric mean of the uncompensated finite pole magnitudes:
    # the circle sits at the pole scale, so coefficient recovery is well
    # conditioned. Correctness does not depend on rho (any M > deg samples
    # fix the polynomial); only conditioning does. The symbolic determinant
    # behind it depends ONLY on `system`, so callers sweeping many candidate
    # branch sets over one system (the suggester) compute pole_scale() once
    # and pass it in -- Iordache's latency principle applied inside a run.
    rho = pole_scale if pole_scale is not None else pole_scale_of(system)

    def roots(values) -> np.ndarray:
        if len(values) != k:
            raise MnaError(f"expected {k} (C, R) values, got {len(values)}")
        extra = sum(1 for v in values if float(v[1]) != 0.0)
        N = n + extra
        P = np.zeros((N, N), complex); P[:n, :n] = P0
        Q = np.zeros((N, N), complex); Q[:n, :n] = Q0
        m = n
        for (ia, ib), (Cv, Rv) in zip(incs, values):
            Cv, Rv = float(Cv), float(Rv)
            if Rv == 0.0:                            # plain cap into Q
                Q[ia, ia] += Cv
                if ib is not None:
                    Q[ib, ib] += Cv; Q[ia, ib] -= Cv; Q[ib, ia] -= Cv
            else:                                    # series R-C via node m
                g = 1.0 / Rv
                P[ia, ia] += g; P[m, m] += g
                P[ia, m] -= g; P[m, ia] -= g
                Q[m, m] += Cv
                if ib is not None:
                    Q[ib, ib] += Cv; Q[m, ib] -= Cv; Q[ib, m] -= Cv
                m += 1
        # interpolate g(u) = det(P + rho*u*Q) on the unit circle, root in u
        M = 1 << max(4, int(np.ceil(np.log2(N + 2))))
        w = np.exp(2j * np.pi * np.arange(M) / M)
        gv = np.array([np.linalg.det(P + (rho * wm) * Q) for wm in w])
        a = (np.fft.fft(gv) / M)[:N + 1]             # a[j] = coeff of u^j
        hi = a[::-1]                                 # highest-order first
        tol = 1e-9 * np.max(np.abs(a))
        nz = np.nonzero(np.abs(hi) > tol)[0]
        if nz.size == 0 or hi.size - nz[0] < 2:
            return np.array([], dtype=complex)       # degenerate (no roots)
        # plain np.roots ON PURPOSE: these coefficients are already
        # scaled by construction (the circle interpolation in u = s/rho
        # IS the frequency scaling), float, and per-grid-point hot --
        # engine.scaled_roots pays sympy log evalfs it does not need
        u = np.roots(hi[nz[0]:])
        w = rho * u
        return w[np.argsort(np.abs(w))] / (2 * np.pi)

    return roots


def locus_family(system: MnaSystem, node_a: str, node_b: str | None,
                 D=None, Nz=None):
    """One-time Z_port extraction for a pair; returns roots(C, R) giving the
    natural frequencies (Hz) with a series-RC (R=0 -> plain C) installed --
    the workhorse for sizing sweeps. `D`: det A, shared by every pair of
    the system (port_impedance_rational). `Nz`: the pair's port numerator
    as {k: coefficient of s^k} from port_polys_exact, which then
    replaces the two exact Cramer determinants; it needs `D`."""
    if Nz is not None and D is not None:
        nco = dict(Nz)
    else:
        Nz_p, D = port_impedance_rational(system, node_a, node_b, D=D)
        nco = {k: v for (k,), v in Nz_p.as_dict().items()}
    # D(s)(1 + sRC) + sC N(s), coefficient by coefficient: c_k = d_k +
    # RC d_(k-1) + C n_(k-1), exact in the rationals as before. Building
    # the sympy Poly from the expression expanded it at every grid point:
    # 80 s of the Miller bench's 158 s phase-margin search
    dco = {k: v for (k,), v in D.as_dict().items()}
    deg = max(max(dco, default=0), max(nco, default=-1) + 1) + 1
    zero = sp.Integer(0)

    def roots(C: float, R: float = 0.0) -> np.ndarray:
        Cq = sp.Rational(repr(float(C)))
        RCq = sp.Rational(repr(float(R))) * Cq
        co = [dco.get(k, zero) + RCq * dco.get(k - 1, zero)
              + Cq * nco.get(k - 1, zero) for k in range(deg, -1, -1)]
        r = scaled_roots(co)
        return r[np.argsort(np.abs(r))] / (2 * np.pi)

    return roots


@dataclass
class Candidate:
    """One suggested OP-invariant compensation position, with semantics."""
    kind: str                        # "miller" | "shunt_rc" | "generic"
    node_a: str
    node_b: str | None               # None = ground
    rationale: str
    score: float                     # kind-specific ranking figure


def generate_candidates(system: MnaSystem, n_poles: int = 3,
                        min_gain: float = 2.0, top: int = 12):
    """Assemble the semantic candidate list for a bench:

    - Miller bridges across strongly inverting node pairs (pole splitting);
    - shunt series-RC at the nodes owning the dominant poles (pole-zero
      cancellation / damping);
    - the strongest generic movers of the dominant pole from the rank-one
      screen, for positions the templates do not explain.

    Sized/ranked against the MFM goal in N-C; this is the vocabulary."""
    cands: list[Candidate] = []
    seen = set()

    for (nin, nout, g) in miller_candidates(system, min_gain)[:top]:
        key = frozenset((nin, nout))
        if key in seen:
            continue
        seen.add(key)
        cands.append(Candidate(
            "miller", nin, nout,
            f"inverting gain {g:.1f} from {nin} to {nout}: a bridge cap is "
            f"Miller-multiplied (pole splitting; add series R for an LHP "
            f"zero)", abs(g)))

    for pole, ranked in pole_participation(system, n_poles):
        node, part = ranked[0]
        key = (node, None)
        if key in seen:
            continue
        seen.add(key)
        cands.append(Candidate(
            "shunt_rc", node, None,
            f"node owns the pole at {pole.real / 1e6:+.3g} MHz "
            f"(participation {part:.0%}): a shunt series-RC damps or "
            f"cancels it", float(part)))

    screens = cap_pole_screen(system, n_poles=1)
    for (pair, dp) in screens[0].ranked(top):
        key = frozenset(x for x in pair if x is not None)
        if key in seen:
            continue
        seen.add(key)
        cands.append(Candidate(
            "generic", pair[0], pair[1],
            f"strongest remaining mover of the dominant pole "
            f"(|dp/dC| = {abs(dp):.2g} rad/s per F)", abs(dp)))

    # load compensation: the nodes already carrying the largest
    # capacitance to GROUND are the design's declared loads, and more
    # of the same capacitance slows the dominant pole -- the
    # single-stage (folded-cascode) compensation. Invisible to the
    # templates above: fc field case, 1 pF at the CL node gave PM 66
    # deg while no bridge in the vocabulary topped 61
    A_v = numeric_A(system)
    Qm = np.array(A_v.diff(S).tolist(), dtype=complex)
    n = len(system.node_index)
    nodes = sorted(system.node_index, key=system.node_index.get)
    cg = np.real(Qm[:n, :n].sum(axis=1))      # row sum = cap to ground
    for i in np.argsort(-cg)[:2]:
        if cg[i] <= 0:
            break
        key = (nodes[i], None)
        if key in seen:
            continue
        seen.add(key)
        cands.append(Candidate(
            "load", nodes[i], None,
            f"the node already carries the largest capacitance to "
            f"ground ({cg[i] * 1e12:.2g} pF): more of it slows the "
            f"dominant pole (single-stage / load compensation)",
            float(cg[i])))
    return cands


# ============================ N-C: goal inversion + area ranking =========


def _dominant_pair(poles: np.ndarray):
    """(f0, zeta) of the dominant dynamics: the smallest-|.| complex pair
    (zeta = -Re/|p|), or the smallest real pole treated as over-damped
    (zeta = 1)."""
    poles = poles[np.argsort(np.abs(poles))]
    for p in poles[:4]:
        if abs(p.imag) > 0.01 * abs(p):
            return float(abs(p)), float(-p.real / abs(p))
    p = poles[0]
    return float(abs(p)), 1.0


def _margins_of(freqs, T):
    """(pm_deg, f_unity, gm_db) in the stb convention; None where the
    crossing is absent. Thin wrapper over sensitivity.loop_margins --
    ONE margin-extraction algorithm, this signature kept for the
    compensate/modes/probeadequacy callers."""
    from .sensitivity import loop_margins

    pm, fu, gm, _ = loop_margins(freqs, T)
    return pm, fu, gm


@dataclass
class Suggestion:
    """One sized, ranked compensation suggestion."""
    candidate: Candidate
    network: str                     # "C" | "series-RC"
    C: float
    R: float                         # 0 for plain C
    achieved: bool                   # met the goal within tolerance
    f0_hz: float                     # |dominant pair| after compensation
    zeta: float                      # damping of the dominant pair
    area: float                      # C/1pF + kappa*R/1kohm
    budget_hz: float                 # the Delft f_h for context
    pm_deg: float | None = None      # derived metrics at the sized values
    gm_db: float | None = None
    f_unity_hz: float | None = None
    spec_dev: float | None = None    # peak sensitivity Ms (goal="spec")
    flat_db: float | None = None     # measured servo peaking (goal="mfm")
    twin: tuple | None = None        # mirrored partner nets (na, nb), if any

    def describe(self) -> str:
        net = (f"{self.C * 1e12:.3g} pF"
               if self.R == 0 else
               f"{self.C * 1e12:.3g} pF + {self.R / 1e3:.3g} kOhm in series")
        where = (f"{self.candidate.node_a} to "
                 f"{self.candidate.node_b or 'ground'}")
        pm = f", PM {self.pm_deg:.1f} deg" if self.pm_deg is not None else ""
        if self.flat_db is not None:
            pm = f", peaking {self.flat_db:+.1f} dB" + pm
        return (f"[{self.candidate.kind}] {net} across {where}: dominant "
                f"pair {self.f0_hz / 1e6:.2f} MHz at zeta={self.zeta:.2f} "
                f"({self.f0_hz / self.budget_hz:.0%} of the "
                f"{self.budget_hz / 1e6:.1f} MHz budget){pm} -- "
                f"{self.candidate.rationale}")


def _peak_sensitivity(freqs, T) -> float:
    """Ms = max_w |1/(1 - T(jw))| -- the peak of the sensitivity function,
    Middlebrook's discrepancy/tolerance quantity: |H/Hinf - 1| = |S| when
    direct feedthrough is negligible (the servo regime). Standard robustness
    metric: Ms ~ 1.3 <-> PM ~ 50 deg, Ms ~ 1.2 <-> PM ~ 60 deg; Ms >= 1
    always (the HF floor as |T| -> 0). Unlike the raw |H/Hinf-1|, it does
    NOT diverge at HF, so it needs no band trimming.

    The return difference is (1 - T), NOT (1 + T): loop_gain() uses the
    Spectre-stb convention (arg T = +180 deg at DC), where instability is
    T = +1 (arg 0), so 1 - T -> 0 there. The exact feedthrough-including
    |H/Hinf-1| is on GftQuartet.spec_deviation for inspection."""
    S = 1.0 / (1.0 - np.asarray(T, dtype=complex))
    return float(np.max(np.abs(S)))


def _flatness_db(T) -> float:
    """Peaking of the closed-loop servo magnitude |T / (1 - T)| over
    the sweep, in dB above its low-frequency value -- the MEASURED
    maximally-flat-magnitude criterion. The dominant-pair-zeta proxy
    certified fc designs that peaked +6.6 dB off a ~120 MHz doublet
    the two-pole picture cannot see, and rejected the flattest design
    on the bench for reading overdamped (zeta 0.89). Same stb-sign
    convention as _peak_sensitivity: instability is T = +1."""
    H = np.asarray(T, dtype=complex)
    H = H / (1.0 - H)
    m = 20.0 * np.log10(np.abs(H) + 1e-300)
    return float(np.max(m) - m[0])


def _prelude_T0(system: MnaSystem, probe: str, torn, cache):
    """The uncompensated numeric loop gain T0 of a search, and the
    content fingerprint of `torn` (None without it).

    `torn` = (primitives, ground, cut) matching `system`. With a cut,
    T0 is solved by halves through the tearing latency cache, so after
    an edit only the changed half re-solves; without one, as for the
    mirrored halves of a fully differential bench, the whole T0 is
    still reused across runs under tearing.t0_key, the key the session
    shares with the margin ledger."""
    from .loopgain import loop_gain

    if torn is None:
        return loop_gain(system, probe, []), None
    from .tearing import _fingerprint, split_loop_gain, t0_key

    t_prims, t_ground, t_cut = torn
    fp = _fingerprint(t_prims, t_ground)
    if t_cut is not None:
        return split_loop_gain(t_prims, t_ground, probe, t_cut, keep=[],
                               cache=cache), fp
    if cache is None:
        return loop_gain(system, probe, []), fp
    key = t0_key(fp, probe)
    T0 = cache.get(key)
    if T0 is None:
        T0 = loop_gain(system, probe, [])
        cache[key] = T0
    return T0, fp


def suggest_compensation(system: MnaSystem, probe: str, *,
                         goal: str = "mfm", pm_target: float = 60.0,
                         n_budget: int = 2, zeta_tol: float = 0.05,
                         candidates=None, kappa: float = 0.05,
                         c_grid=None, r_grid=None, mirror=None,
                         ms_target: float = 1.3, top: int = 5,
                         flat_tol_db: float = 1.0,
                         corner_systems=(),
                         torn=None, cache: dict | None = None,
                         progress=None) -> list[Suggestion]:
    """Size every candidate against the goal and rank by AREA among the
    achievers (then by goal deviation for the rest).

    goal="mfm" (default, the structured-design formulation): hold the
    MEASURED closed-loop servo magnitude |T/(1-T)| flat -- peaking at
    most flat_tol_db above its low-frequency value (Butterworth peaks
    0 dB) -- with all natural frequencies LHP; among the feasible
    (C, R) family of each candidate, pick the LEAST-AREA point. The
    dominant-pair (f0, zeta) is reported for reading, no longer the
    criterion: the zeta proxy certified fc designs that peaked
    +6.6 dB off a doublet the two-pole picture cannot see, and
    rejected the flattest design on the bench as 'overdamped'. The
    attainable-bandwidth budget f_h = |(1-L_MB) prod p_i|^(1/n) is
    computed from the UNCOMPENSATED loop gain and reported for context
    (budget utilization), not enforced.

    goal="pm": classic phase-margin floor pm_target at the probe (via the
    Sherman-Morrison loop-gain updater); least-area feasible point.

    goal="spec" (Middlebrook's GFT-native target): hold the peak
    sensitivity Ms = max|1/(1+T)| at or below `ms_target` -- the
    discrepancy/D-peaking tolerance, equal to max|H/Hinf-1| when direct
    feedthrough is negligible (the servo regime). A closed-loop robustness
    spec rather than a PM floor: Ms 1.3 ~ PM 50 deg, 1.2 ~ PM 60 deg.
    Least-area feasible point among achievers.

    `system` must be the CLOSED-loop bench built with input_name=probe
    (strip any existing compensation branch from the primitives first).

    `corner_systems` (worst-corner sizing): further MnaSystems of the SAME
    topology at OTHER operating points (process corners, sweep points).
    Every goal then holds at the WORST point of the whole set -- the
    (C, R) chosen is the least-area value that keeps the criterion
    everywhere, not just at the sizing point. The candidate screen, the
    pole locus (RHP gate) and the reported metrics stay on `system`
    (the bound point); the corners only judge. Cost discipline: the
    bound point is evaluated first and a grid point that fails there
    never touches a corner (worst >= bound, since the bound point is in
    the set), and the corner sweep aborts at the first point over
    budget.

    `mirror` (fully-differential circuits): a node map {p-side: n-side,
    ...}. Each candidate is installed as the SYMMETRIC PAIR (itself +
    its mirror image, same value), the area counts both elements, the
    pole locus uses the even/odd-mode factorization
    (pair_locus_family), and the PM evaluation updates both branches.
    Self-symmetric candidates (mirror maps the pair onto itself) stay
    single-ended -- the natural CMFB/tail candidates.
    """

    def _say(msg, done=None, total=None):
        # the search's narration channel: a GUI forwards it to its log
        # (a nine-minute screen used to show nothing after the start)
        if progress is not None:
            progress(msg, done, total)

    # `torn`/`cache`: the symbolic prelude (T0, the candidate screen)
    # served through the tearing latency cache, same wiring and keys as
    # suggest_multi_compensation -- the f1ec066 cache branch below read
    # `cache`/`fp` without these parameters ever existing, so the
    # DEFAULT candidates path raised NameError (field: first Suggest
    # on the fc stb bench; every test passed candidates explicitly)
    _say("uncompensated loop gain T0 (symbolic prelude, cached across "
         "re-runs)…")
    T0, fp = _prelude_T0(system, probe, torn, cache)
    budget = servo_bandwidth(T0, n_budget)
    _say(f"T0 done; attainable-bandwidth budget f_h = {budget:.3g} Hz")

    if candidates is None:
        _say("generating candidate branch positions…")
        if cache is not None and fp is not None:
            key = ("suggest_candidates", fp)
            candidates = cache.get(key)
            if candidates is None:
                candidates = generate_candidates(system)
                cache[key] = candidates
        else:
            candidates = generate_candidates(system)

    # Canonicalize to the probe's p side: its two nodes are one electrical
    # node (0-V branch), but a branch wired to the q side would BYPASS the
    # probe -- the measured loop gain then no longer cuts all loops (the
    # Tian paper's critical-wire requirement) and the PM readout lies.
    upd0 = LoopGainUpdater(system, probe, [1.0])
    inv_nodes = {i: n for n, i in system.node_index.items()}
    p_name, q_name = inv_nodes[upd0.ip], inv_nodes[upd0.iq]
    canon, seen_pairs = [], set()
    for c in candidates:
        na = p_name if c.node_a == q_name else c.node_a
        nb = p_name if c.node_b == q_name else c.node_b
        key = (frozenset(x for x in (na, nb) if x is not None), c.kind)
        if na == nb or key in seen_pairs:
            continue
        seen_pairs.add(key)
        canon.append(Candidate(c.kind, na, nb, c.rationale, c.score))
    candidates = canon

    twins: dict[int, tuple | None] = {}
    if mirror is not None:
        mm = {**mirror, **{v: k for k, v in mirror.items()}}
        paired_seen, kept = set(), []
        for c in candidates:
            twin = (mm.get(c.node_a, c.node_a), mm.get(c.node_b, c.node_b))
            key = frozenset((frozenset((c.node_a, c.node_b)),
                             frozenset(twin)))
            if key in paired_seen:
                continue                 # the mirror image of a kept one
            paired_seen.add(key)
            self_sym = frozenset(twin) == frozenset((c.node_a, c.node_b))
            twins[id(c)] = None if self_sym else twin
            kept.append(c)
        candidates = kept

    if c_grid is None:
        c_grid = np.geomspace(0.2e-12, 60e-12, 34)
    if r_grid is None:
        r_grid = np.concatenate(([0.0], np.geomspace(200.0, 20e3, 12)))

    freqs = np.geomspace(1e4, 1e9, 240)
    upd = LoopGainUpdater(system, probe, freqs)
    upds = [upd]
    if corner_systems:
        _say(f"building {len(corner_systems)} corner loop-gain "
             "updater(s) -- every goal holds at the WORST point…")
        upds += [LoopGainUpdater(s, probe, freqs) for s in corner_systems]

    def _y(C, R):
        return lambda s: s * C / (1 + s * R * C)

    def _T_at(u, pair, C, R, twin):
        Y = _y(C, R)
        if twin is None:
            return u.with_branch(pair[0], pair[1], Y)
        return u.with_branches([(pair[0], pair[1], Y),
                                (twin[0], twin[1], Y)])

    def _T_of(pair, C, R, twin):
        return _T_at(upd, pair, C, R, twin)

    def pm_at(pair, C, R, twin=None):
        return _margins_of(upd.freqs, _T_of(pair, C, R, twin))

    kinds: dict = {}
    for c in candidates:
        kinds[c.kind] = kinds.get(c.kind, 0) + 1
    _say(f"{len(candidates)} candidates ("
         + ", ".join(f"{v} {k}" for k, v in sorted(kinds.items())) + ")"
         + ("; each sized over the C and series-RC grids" if candidates
            else ""))

    out: list[Suggestion] = []
    D_sys = None                     # det A, shared by every pair
    Nz_num: dict = {}                # exact port numerators
    for i_cand, cand in enumerate(candidates):
        _say(f"screening {i_cand + 1}/{len(candidates)}: {cand.kind} "
             f"{cand.node_a} ↔ {cand.node_b or 'gnd'}",
             i_cand, len(candidates))
        pair = (cand.node_a, cand.node_b)
        twin = twins.get(id(cand))
        mult = 1 if twin is None else 2
        if twin is None:
            if D_sys is None:
                singles = [(c.node_a, c.node_b) for c in candidates
                           if twins.get(id(c)) is None]
                try:
                    D_sys, Nz_num = port_polys_exact(system, singles)
                except MnaError:
                    D_sys, Nz_num = system_det(system), {}
            roots = locus_family(system, *pair, D=D_sys,
                                 Nz=Nz_num.get(pair))
        else:
            roots = pair_locus_family(system, pair, twin)
        networks = (("C", [0.0]), ("series-RC", r_grid[1:]))
        for net, rs in networks:
            best = None                  # ((not ok, metric), C, R, f0, zeta)
            best_area = np.inf
            for R in rs:
                if mult * kappa * R / 1e3 >= best_area:
                    continue             # this whole row cannot beat it
                for C in c_grid:
                    area = mult * (C / 1e-12 + kappa * R / 1e3)
                    have_ok = best is not None and not best[0][0]
                    if have_ok and area >= best_area:
                        continue         # cannot improve the area ranking
                    poles = roots(C, R)
                    if _is_rhp(poles):
                        continue
                    f0, zeta = _dominant_pair(poles)
                    sdev = None
                    if goal == "mfm":
                        # MEASURED flatness, not the dominant-pair
                        # zeta proxy: hidden dynamics (the fc doublet)
                        # peak while the pair sits on the circle. Worst
                        # point of the set; bound point first (it
                        # prunes), abort at the first over budget
                        dev, ok = -np.inf, True
                        for u in upds:
                            d = _flatness_db(_T_at(u, pair, C, R, twin))
                            dev = max(dev, d)
                            if d > flat_tol_db:
                                ok = False
                                break
                    elif goal == "pm":
                        dev, ok = -np.inf, True   # pm_target - worst pm
                        for u in upds:
                            pm, fu, gm = _margins_of(
                                u.freqs, _T_at(u, pair, C, R, twin))
                            d = (pm_target - pm) if pm is not None else 1e9
                            dev = max(dev, d)
                            if d > 0:
                                ok = False
                                break
                    elif goal == "spec":
                        dev, ok = -np.inf, True
                        for u in upds:
                            T = _T_at(u, pair, C, R, twin)
                            s_k = _peak_sensitivity(u.freqs, T)
                            pm, fu, gm = _margins_of(u.freqs, T)
                            # a stable loop only: a non-crossing |T|<1
                            # gives a trivially small Ms but is not a
                            # working amp
                            stable = fu is not None and (pm is None
                                                         or pm > 0)
                            dev = max(dev, s_k if stable else 1e9)
                            if u is upd:
                                sdev = s_k    # the bound point's Ms
                            if (not stable) or s_k > ms_target:
                                ok = False
                                break
                    else:
                        raise ValueError(f"unknown goal {goal!r}")
                    key = (not ok, area if ok else dev)
                    if best is None or key < best[0]:
                        best = (key, C, R, f0, zeta, ok, sdev)
                        if ok:
                            best_area = min(best_area, area)
            if best is None:
                continue
            _, C, R, f0, zeta, ok, sdev = best
            pm, fu, gm = pm_at(pair, C, R, twin)
            flat = (float(_flatness_db(_T_of(pair, C, R, twin)))
                    if goal == "mfm" else None)
            scand = cand
            if twin is not None:
                scand = Candidate(cand.kind, cand.node_a, cand.node_b,
                                  cand.rationale + " [symmetric pair with "
                                  f"({twin[0]}, {twin[1]})]", cand.score)
            out.append(Suggestion(
                candidate=scand, network=net, C=float(C), R=float(R),
                achieved=bool(ok), f0_hz=f0, zeta=zeta,
                area=float(mult * (C / 1e-12 + kappa * R / 1e3)),
                budget_hz=budget, pm_deg=pm, gm_db=gm, f_unity_hz=fu,
                spec_dev=(float(sdev) if sdev is not None else None),
                flat_db=flat, twin=twin))

    out.sort(key=lambda s: (not s.achieved, s.area))
    n_ok = sum(1 for s in out if s.achieved)
    _say(f"screen done: {n_ok} goal achiever(s) of {len(out)} sized "
         f"branches; keeping the {min(top, len(out))} best by area")
    return out[:top]


def evaluate_suggestions(system: MnaSystem, probe: str, sugs,
                         freqs=None) -> list:
    """Measured metrics of ALREADY-SIZED suggestions on THIS system's
    operating point -- the corner-robustness primitive. The values were
    chosen at one operating point; here they are re-measured, unchanged,
    on another (a process corner, a sweep point, a transient snapshot).
    One LoopGainUpdater serves the whole list: the per-frequency
    inversions are the cost, each suggestion is a rank-one update.

    Returns one dict per suggestion: flat_db (closed-loop servo
    peaking), pm_deg / gm_db / f_unity_hz (worst-crossing margins),
    ms (peak sensitivity) -- every goal's criterion, so the caller
    gates on whichever it optimized."""
    if freqs is None:
        freqs = np.geomspace(1e4, 1e9, 240)
    upd = LoopGainUpdater(system, probe, freqs)
    out = []
    for sug in sugs:
        def Y(s, C=sug.C, R=sug.R):
            return s * C / (1 + s * R * C)
        a, b = sug.candidate.node_a, sug.candidate.node_b
        if sug.twin is None:
            T = upd.with_branch(a, b, Y)
        else:
            T = upd.with_branches([(a, b, Y),
                                   (sug.twin[0], sug.twin[1], Y)])
        pm, fu, gm = _margins_of(freqs, T)
        out.append({"flat_db": float(_flatness_db(T)), "pm_deg": pm,
                    "gm_db": gm, "f_unity_hz": fu,
                    "ms": float(_peak_sensitivity(freqs, T))})
    return out


# ============================ N-E: multi-branch (NMC) synthesis ===========


@dataclass
class MultiBranch:
    """One installed branch of a multi-branch compensation network. On a
    fully-differential bench a branch is a mirrored PAIR (same value): `twin`
    is the mirror image's (node_a, node_b), or None for a single-ended /
    self-symmetric branch. `mult` (1 or 2) counts the physical elements."""
    kind: str
    node_a: str
    node_b: str | None
    network: str                     # "C" | "series-RC"
    C: float
    R: float
    rationale: str
    twin: tuple | None = None

    @property
    def mult(self) -> int:
        return 1 if self.twin is None else 2

    def physical(self) -> list:
        """The physical (node_a, node_b) branches this entry installs -- one,
        or the mirrored pair."""
        base = (self.node_a, self.node_b)
        return [base] if self.twin is None else [base, self.twin]

    def describe(self) -> str:
        net = (f"{self.C * 1e12:.3g} pF" if self.R == 0 else
               f"{self.C * 1e12:.3g} pF + {self.R / 1e3:.3g} kOhm series")
        pair = (f" (mirror {self.twin[0]} to {self.twin[1] or 'ground'})"
                if self.twin is not None else "")
        return (f"{net} across {self.node_a} to {self.node_b or 'ground'}"
                f"{pair} [{self.kind}]")


@dataclass
class MultiSuggestion:
    """A sized multi-branch (e.g. nested-Miller) compensation network, grown
    one OP-invariant branch at a time by successive rank-one updates."""
    branches: list[MultiBranch]
    achieved: bool
    area: float
    f0_hz: float
    zeta: float
    budget_hz: float
    steps: list[str] = field(default_factory=list)
    pm_deg: float | None = None
    gm_db: float | None = None
    f_unity_hz: float | None = None
    spec_dev: float | None = None

    def describe(self) -> str:
        head = " + ".join(b.describe() for b in self.branches)
        pm = f", PM {self.pm_deg:.1f} deg" if self.pm_deg is not None else ""
        ms = f", Ms {self.spec_dev:.2f}" if self.spec_dev is not None else ""
        return (f"[{len(self.branches)}-branch] {head}: dominant pair "
                f"{self.f0_hz / 1e6:.2f} MHz at zeta={self.zeta:.2f}"
                f"{pm}{ms} (area {self.area:.1f})")


def suggest_multi_compensation(system: MnaSystem, probe: str, *,
                               goal: str = "pm", k_max: int = 2,
                               pm_target: float = 60.0, ms_target: float = 1.3,
                               zeta_tol: float = 0.05, n_budget: int = 2,
                               candidates=None, kappa: float = 0.05,
                               c_grid=None, r_grid=None, mirror=None,
                               min_gain_improve: float = 0.02,
                               flat_tol_db: float = 1.0,
                               torn=None, cache: dict | None = None,
                               progress=None) -> MultiSuggestion:
    """Grow a multi-branch compensation network greedily -- the nested-Miller
    (NMC) story -- when one OP-invariant branch cannot meet the goal alone.

    Each step installs the single branch (sized least-area over the C / series-
    RC grid) that most improves the goal GIVEN the branches already placed;
    the joint effect is exact at every step (the rank-k determinant identity
    for the natural frequencies via multi_locus, the rank-k Woodbury loop gain
    via LoopGainUpdater.with_branches -- no re-solve of the network). Growth
    stops when the goal is met or an added branch improves the goal deviation
    by less than `min_gain_improve` (a further branch does not pay its area).

    goal="pm"/"spec" size against the loop-gain margins / peak sensitivity Ms
    at the probe; goal="mfm" places the dominant closed-loop pair at
    Butterworth damping. `system` must be the closed-loop bench built with
    input_name=probe (strip any existing compensation first).

    `mirror` (fully-differential NMC): a node map {p-side: n-side, ...}. Each
    installed branch is then the SYMMETRIC PAIR (itself + its mirror image,
    same value) -- so a fully-differential amplifier's nested-Miller network
    is synthesized as matched pairs. The pair's joint effect is exact by the
    SAME engines (multi_locus over all physical branches, with_branches over
    all physical Y's -- no even/odd factorization needed since multi_locus is
    already general), the area counts both elements, and self-symmetric
    candidates (mirror maps the pair onto itself -- CMFB/tail positions) stay
    single-ended.
    """

    if goal not in ("pm", "spec", "mfm"):
        raise ValueError(f"unknown goal {goal!r}")

    # `torn` = (primitives, ground, cut) matching `system`: the run's
    # symbolic work (the T0 loop gain, the pole scale, the candidate
    # screen) is then served through / keyed on the tearing latency cache,
    # so a RE-RUN -- the GUI's edit-and-resuggest cycle, a target sweep,
    # a goal change -- pays near zero symbolic determinants for the
    # unchanged circuit, and after an edit only the changed half of the
    # loop gain re-solves (docs/interp-speedup-plan.md S-E).
    T0, fp = _prelude_T0(system, probe, torn, cache)
    budget = servo_bandwidth(T0, n_budget)

    if candidates is None:
        if cache is not None and fp is not None:
            key = ("suggest_candidates", fp)
            candidates = cache.get(key)
            if candidates is None:
                candidates = generate_candidates(system)
                cache[key] = candidates
        else:
            candidates = generate_candidates(system)

    # canonicalize every candidate to the probe's p side (a branch on the q
    # side would bypass the probe and the loop-gain readout would lie -- the
    # Tian critical-wire requirement, exactly as in suggest_compensation)
    upd0 = LoopGainUpdater(system, probe, [1.0])
    inv = {i: n for n, i in system.node_index.items()}
    p_name, q_name = inv[upd0.ip], inv[upd0.iq]
    canon, seen = [], set()
    for c in candidates:
        na = p_name if c.node_a == q_name else c.node_a
        nb = p_name if c.node_b == q_name else c.node_b
        key = frozenset(x for x in (na, nb) if x is not None)
        if na == nb or key in seen:
            continue
        seen.add(key)
        canon.append(Candidate(c.kind, na, nb, c.rationale, c.score))
    candidates = canon

    # mirrored (fully-differential) candidates: keep one of each mirror pair,
    # record its twin (None if self-symmetric) -- same scheme as the
    # single-branch suggest_compensation
    twins: dict[int, tuple | None] = {}
    if mirror is not None:
        mm = {**mirror, **{v: k for k, v in mirror.items()}}
        paired_seen, kept = set(), []
        for c in candidates:
            twin = (mm.get(c.node_a, c.node_a), mm.get(c.node_b, c.node_b))
            key = frozenset((frozenset((c.node_a, c.node_b)), frozenset(twin)))
            if key in paired_seen:
                continue
            paired_seen.add(key)
            self_sym = frozenset(twin) == frozenset((c.node_a, c.node_b))
            twins[id(c)] = None if self_sym else twin
            kept.append(c)
        candidates = kept

    if c_grid is None:
        c_grid = np.geomspace(0.2e-12, 60e-12, 34)
    if r_grid is None:
        r_grid = np.concatenate(([0.0], np.geomspace(200.0, 20e3, 12)))

    upd = LoopGainUpdater(system, probe, np.geomspace(1e4, 1e9, 240))
    if cache is not None and fp is not None:
        key = ("suggest_rho", fp)
        rho_run = cache.get(key)
        if rho_run is None:
            rho_run = pole_scale_of(system)
            cache[key] = rho_run
    else:
        rho_run = pole_scale_of(system)  # ONE symbolic det per run

    def _y(C, R):
        return lambda s: s * C / (1 + s * R * C)

    def _score(root_fn, vals, Ybr):
        """(ok, dev, f0, zeta, pm, gm, fu, sdev) for a trial branch set, or
        None if any natural frequency is in the RHP. `root_fn` is a prebuilt
        multi_locus closure (port numerators cached) so the (C, R) sweep only
        re-roots a polynomial -- no per-value Cramer solves."""
        poles = root_fn(vals)
        # a degenerate size (np.polydiv left a near-constant quotient at this
        # value) or any RHP root -> this size is unusable, skip it
        if poles.size == 0 or _is_rhp(poles):
            return None
        f0, zeta = _dominant_pair(poles)
        pm = gm = fu = sdev = None
        if goal == "mfm":
            # MEASURED flatness (see _flatness_db), margins reported
            T = upd.with_branches(Ybr)
            pm, fu, gm = _margins_of(upd.freqs, T)
            dev = _flatness_db(T)
            ok = dev <= flat_tol_db
        else:
            T = upd.with_branches(Ybr)
            pm, fu, gm = _margins_of(upd.freqs, T)
            if goal == "pm":
                ok = pm is not None and pm >= pm_target
                dev = (pm_target - pm) if pm is not None else 1e9
            else:                                    # spec
                sdev = _peak_sensitivity(upd.freqs, T)
                stable = fu is not None and (pm is None or pm > 0)
                ok = stable and sdev <= ms_target
                dev = sdev if stable else 1e9
        return ok, dev, f0, zeta, pm, gm, fu, sdev

    installed: list[MultiBranch] = []
    inst_pairs: list = []             # FLAT list of installed physical pairs
    inst_vals: list = []              # (C, R) aligned with inst_pairs
    inst_Y: list = []                 # (na, nb, Y) aligned with inst_pairs
    steps: list[str] = []
    prev_dev = np.inf
    last = None

    def _say(msg, done=None, total=None):
        if progress is not None:
            progress(msg, done, total)

    for step in range(k_max):
        _say(f"growth step {step + 1}/{k_max}: screening "
             f"{len(candidates)} candidate branches given "
             f"{len(installed)} installed…", step, k_max)
        placed = set()
        for b in installed:
            for na, nb in b.physical():
                placed.add(frozenset(x for x in (na, nb) if x is not None))
        best = None                  # (rk, cand, twin, net, C, R, sc)
        for cand in candidates:
            pair = (cand.node_a, cand.node_b)
            twin = twins.get(id(cand))
            phys = [pair] if twin is None else [pair, twin]
            if any(frozenset(x for x in p if x is not None) in placed
                   for p in phys):
                continue
            mult = len(phys)
            # port numerators for {installed + this candidate's physical
            # branches}: built ONCE, then the (C, R) grid is cheap rooting
            root_fn = multi_locus(system, inst_pairs + phys,
                                  pole_scale=rho_run)
            for net, rs in (("C", [0.0]), ("series-RC", r_grid[1:])):
                for R in rs:
                    for C in c_grid:
                        vals = inst_vals + [(float(C), float(R))] * mult
                        Ybr = inst_Y + [(p[0], p[1], _y(C, R)) for p in phys]
                        sc = _score(root_fn, vals, Ybr)
                        if sc is None:
                            continue
                        ok, dev = sc[0], sc[1]
                        area = mult * (C / 1e-12 + kappa * R / 1e3)
                        # rank: achievers by least added area, else least dev
                        rk = (not ok, area if ok else dev)
                        if best is None or rk < best[0]:
                            best = (rk, cand, twin, net, float(C), float(R), sc)
        if best is None:
            break
        _, cand, twin, net, C, R, sc = best
        ok, dev, f0, zeta, pm, gm, fu, sdev = sc
        # stop if this branch neither achieves the goal nor meaningfully
        # improves the deviation (it would not pay its area)
        if step > 0 and not ok and (prev_dev - dev) < min_gain_improve * abs(prev_dev):
            break
        rationale = cand.rationale
        if twin is not None:
            rationale += f" [symmetric pair with ({twin[0]}, {twin[1]})]"
        installed.append(MultiBranch(cand.kind, cand.node_a, cand.node_b,
                                     net, C, R, rationale, twin=twin))
        phys = installed[-1].physical()
        inst_pairs.extend(phys)
        inst_vals.extend([(C, R)] * len(phys))
        inst_Y.extend((p[0], p[1], _y(C, R)) for p in phys)
        prev_dev = dev
        last = sc
        steps.append(f"step {step + 1}: add "
                     f"{installed[-1].describe()} -> dev {dev:.3g}"
                     + (" (goal met)" if ok else ""))
        _say(steps[-1])
        if ok:
            break

    if last is None:                 # nothing installable (e.g. all RHP)
        return MultiSuggestion(branches=[], achieved=False, area=0.0,
                               f0_hz=float("nan"), zeta=float("nan"),
                               budget_hz=budget, steps=["no stable branch"])
    ok, dev, f0, zeta, pm, gm, fu, sdev = last
    area = sum(b.mult * (b.C / 1e-12 + kappa * b.R / 1e3) for b in installed)
    return MultiSuggestion(
        branches=installed, achieved=bool(ok), area=float(area),
        f0_hz=f0, zeta=zeta, budget_hz=budget, steps=steps,
        pm_deg=pm, gm_db=gm, f_unity_hz=fu, spec_dev=sdev)
