"""Numeric-guided simplification ("simplification after generation").

Every symbol carries its operating-point value, so each additive term in each
coefficient of N(s)/D(s) has a magnitude. Terms are pruned smallest-first,
per coefficient, and the pruned TF is verified against the original over a
log-frequency grid: the result is the shortest expression that stays inside
an explicit magnitude/phase error budget. What survives is factored and
reported as named results (A0, dominant pole/zero).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import sympy as sp

from ..engine.mna import (MnaError, TransferFunction, numeric_eval,
                          tf_free_symbols)
from ..units import eng

S = sp.Symbol("s")


def _absorb_scalar(f: sp.Expr) -> sp.Expr:
    """Fold a numeric content that sp.factor pulled out of a polynomial
    back into one of its sum factors.

    factor() writes c*(A)(B) with the polynomial's content c in front.
    Dividing two such forms, sympy moves 1/c_d into the numerator, so a
    denominator content of 2.5e-21 prints as a 4e20 on EVERY term of
    both N(s) and D(s) -- observed on the two-reactance Miller form,
    whose 78 uS back-gate term gives the denominator a content the
    other coefficients do not share. A scalar on both sides of the
    fraction bar is not a gain and not a coefficient anyone wrote; it
    belongs inside the sum it was extracted from. +-1 is left alone."""
    c, rest = f.as_coeff_Mul()
    if c == 1 or c == -1 or not c.is_Number:
        return f
    if rest.is_Add:
        return sp.expand(c * rest)
    if rest.is_Mul:
        args = list(rest.args)
        for i, a in enumerate(args):
            if a.is_Add:
                args[i] = sp.expand(c * a)
                return sp.Mul(*args)
    return f


def _tidy(expr: sp.Expr, digits: int = 4) -> sp.Expr:
    """Replace unwieldy exact-Rational coefficients (hybrid-mode artifacts)
    with short Floats. Small numbers (exponents, 1/2 from baluns, unit
    coefficients) are left exact, so fully-symbolic expressions pass through
    unchanged."""
    return expr.replace(
        lambda x: x.is_Number and x.is_Rational
        and (abs(x) > 100 or (x != 0 and abs(x) < sp.Rational(1, 100))
             # a near-1 ratio of two 35-digit integers is just as unwieldy
             # as a large one -- magnitude alone cannot spot it
             or abs(x.p) > 10 ** 12 or x.q > 10 ** 12),
        lambda x: sp.Float(x, digits),
    )


@dataclass
class SimplifiedTF(TransferFunction):
    original: TransferFunction | None = None
    achieved_mag_err_db: float = 0.0
    achieved_phase_err_deg: float = 0.0
    band_hz: tuple[float, float] = (0.0, 0.0)

    def tolerance_margin(self, spread: float = 0.2, top: int = 6,
                         npoints: int = 40) -> float:
        """Worst simplification error (dB) over a PARAMETER REGION, not
        just the nominal point -- the Kolka (MATEC 2021) extension. The
        pruning decision was taken at the nominal OP; a dropped term that
        was marginal there can matter a spread away. Sampled exactly
        (both sides are numeric, so sampling beats their first-order
        bound): the `top` parameters the simplified form is most
        sensitive to are each pushed +/-spread, one at a time, and the
        worst |H_simplified/H_full| over the band is returned.

        One-at-a-time is the honest cheap probe (2*top re-evaluations);
        it bounds single-parameter drift, not worst-case corners."""
        if self.original is None:
            return self.achieved_mag_err_db
        fmin, fmax = self.band_hz
        freq = np.logspace(np.log10(fmin), np.log10(fmax), npoints)

        # rank parameters by how much a spread moves the SIMPLIFIED form:
        # cheap numeric probes on the small expression
        base_s = self.numeric_direct(freq)
        names = [n for n in self.values
                 if self.symbols.get(n) is not None
                 and self.symbols[n] in self.expr.free_symbols]
        scores = []
        for n in names:
            vals = dict(self.values)
            vals[n] = vals[n] * (1 + spread)
            probe = SimplifiedTF(expr=self.expr, values=vals,
                                 symbols=dict(self.symbols))
            with np.errstate(divide="ignore", invalid="ignore"):
                d = np.nanmax(np.abs(
                    20 * np.log10(np.abs(probe.numeric_direct(freq) / base_s))))
            scores.append((float(d), n))
        scores.sort(reverse=True)

        worst = self.achieved_mag_err_db
        for _, n in scores[:top]:
            for sgn in (1 + spread, 1 - spread):
                vals = dict(self.values)
                vals[n] = vals[n] * sgn
                hs = SimplifiedTF(expr=self.expr, values=vals,
                                  symbols=dict(self.symbols)).numeric_direct(freq)
                # the full-original leg reads through the exact Horner:
                # float64 on the big assembled expression cancels where
                # |H| is small in-band (fc field case); the simplified
                # legs are small forms and stay on float64
                hf = TransferFunction(
                    expr=self.original.expr, values=vals,
                    symbols=dict(self.original.symbols)).numeric_hp(freq)
                with np.errstate(divide="ignore", invalid="ignore"):
                    db = np.abs(20 * np.log10(np.abs(hs / hf)))
                db = db[np.isfinite(db)]
                if db.size:
                    worst = max(worst, float(db.max()))
        return worst

    # ------------------------------------------------------ named results
    def dc_gain_expr(self) -> sp.Expr:
        return _tidy(sp.factor(sp.cancel(self.dc_gain())))

    def _edge_ratio(self, poly: sp.Poly) -> sp.Expr | None:
        """a0/a1 of a polynomial in s (rad/s of the dominant root when the
        roots are well separated)."""
        a = list(reversed(poly.all_coeffs()))          # ascending powers
        if len(a) >= 2 and a[0] != 0 and a[1] != 0:
            return _tidy(sp.factor(sp.cancel(a[0] / a[1])))
        return None

    def dominant_pole_expr(self) -> sp.Expr | None:
        """Symbolic dominant-pole magnitude in rad/s (a0/a1 of the
        denominator). Valid when the pole separation ratio is large."""
        return self._edge_ratio(self.num_den[1])

    def dominant_zero_expr(self) -> sp.Expr | None:
        return self._edge_ratio(self.num_den[0])

    def pole_separation(self) -> float:
        p = self.poles()
        return float(abs(p[1]) / abs(p[0])) if len(p) >= 2 else float("inf")

    def report(self) -> str:
        subs = self._subs_map()

        def val(e):
            return complex(e.xreplace(subs))

        lines = []
        n_orig = len(tf_free_symbols(self.original)) if self.original else 0
        lines.append(
            f"simplified within {self.achieved_mag_err_db:.3f} dB / "
            f"{self.achieved_phase_err_deg:.2f} deg over "
            f"{self.band_hz[0]:.3g}..{self.band_hz[1]:.3g} Hz"
            + (f"  (symbols: {n_orig} -> {len(self.expr.free_symbols) - 1})"
               if self.original else "")
        )
        a0 = self.dc_gain_expr()
        v = val(a0)
        lines.append(f"A0   = {a0}")
        lines.append(f"     = {v.real:.4g}  ({20 * np.log10(abs(v)):.2f} dB)")
        p1 = self.dominant_pole_expr()
        if p1 is not None:
            f1 = abs(val(p1)) / (2 * np.pi)
            lines.append(f"p1   = ({p1}) / 2pi")
            lines.append(f"     = {eng(f1, 'Hz')}   (separation x{self.pole_separation():.1f})")
            lines.append(f"GBW  ~ {eng(abs(v) * f1, 'Hz')}")
        z1 = self.dominant_zero_expr()
        if z1 is not None:
            lines.append(f"z1   = ({z1}) / 2pi = {eng(abs(val(z1)) / (2 * np.pi), 'Hz')}")
        return "\n".join(lines)


def _prune_poly(poly: sp.Poly, eps: float, subs: dict) -> dict[int, sp.Expr]:
    """Drop the smallest additive terms of each coefficient, keeping the
    dropped total below eps * |coefficient value|."""
    out: dict[int, sp.Expr] = {}
    for monom, c in poly.terms():
        k = monom[0]
        terms = list(sp.Add.make_args(sp.expand(c)))
        if len(terms) <= 1:
            out[k] = c
            continue
        # SCALE FIRST. On a fully numeric solve each term is an exact
        # integer with hundreds of digits, so complex(t) raises
        # "int too large to convert to float" -- but the pruning decision
        # is scale-invariant, so divide by the largest term (a sympy Float
        # keeps the exponent) and convert only the ratios.
        exact = [t.xreplace(subs) for t in terms]
        mags = [sp.Abs(sp.N(e, 30)) for e in exact]
        scale = max(mags)
        if scale == 0:
            out[k] = c
            continue
        vals = [complex(sp.N(e / scale, 30)) for e in exact]
        total = abs(sum(vals))
        if total == 0.0:
            out[k] = c
            continue
        order = sorted(range(len(terms)), key=lambda i: abs(vals[i]))
        keep = set(range(len(terms)))
        dropped = 0.0
        for i in order:
            if dropped + abs(vals[i]) <= eps * total:
                dropped += abs(vals[i])
                keep.discard(i)
            else:
                break
        out[k] = sp.Add(*[terms[i] for i in sorted(keep)])
    return out


def _to_expr(coeffs: dict[int, sp.Expr]) -> sp.Expr:
    return sp.Add(*[c * S**k for k, c in coeffs.items() if c != 0])


#: symbolic cosmetics (cancel of the candidate ratio, factor of the final
#: result) are capped by operation count: on a 9-keep solve the final
#: sp.factor alone was 16 of 41 seconds, purely for display
_COSMETIC_OPS_LIMIT = 4000

#: and the final factor by term count as well: a sum of a few hundred
#: products in many symbols has no factored form anyone reads, and
#: finding out took 17 of 23 s on an 8-stage ladder's 367 terms in 16
#: symbols, under the operation cap
_COSMETIC_TERMS_LIMIT = 120


def _term_values_ring(poly: sp.Poly, subs: dict):
    """_term_values for a Poly in s over ZZ[gens] or QQ[gens], the form a
    symbolic solve gives: each term is read from the ring's own monomials
    and valued in logarithms, sign apart, so neither the coefficient's
    re-expansion nor 30-digit evalf per term is needed -- they were 2.5 s
    of an 8.7 s simplify on a 2130-term op amp. The terms come back in
    the order sp.expand would give them, so ties break as before. None
    when the domain is anything else or a value is zero or not real."""
    import math

    dom = poly.domain
    if not (dom.is_PolynomialRing and (dom.dom.is_ZZ or dom.dom.is_QQ)):
        return None
    gens = list(dom.symbols)
    logv, sign = [], []
    for g in gens:
        if g not in subs:
            return None
        try:
            v = complex(subs[g])
        except (TypeError, ValueError):
            return None
        if v.imag != 0 or v.real == 0 or not math.isfinite(v.real):
            return None
        logv.append(math.log(abs(v.real)))
        sign.append(-1 if v.real < 0 else 1)

    def log_abs(c):
        if dom.dom.is_ZZ:
            return math.log(abs(int(c))), (1 if c > 0 else -1)
        p, q = int(c.numerator), int(c.denominator)
        return math.log(abs(p)) - math.log(q), (1 if p > 0 else -1)

    raw: dict[int, tuple] = {}
    top = -math.inf
    for (k,), elem in poly.rep.to_dict().items():
        terms, logs, sgn = [], [], []
        for exps, c in elem.items():
            lc, sc = log_abs(c)
            lg = lc + sum(e * logv[i] for i, e in enumerate(exps) if e)
            for i, e in enumerate(exps):
                if e and sign[i] < 0 and e % 2:
                    sc = -sc
            coef = dom.dom.to_sympy(c)
            terms.append(sp.Mul(coef, *[gens[i] ** e
                                        for i, e in enumerate(exps) if e]))
            logs.append(lg)
            sgn.append(sc)
            top = max(top, lg)
        raw[k] = (terms, logs, sgn)
    out = {}
    for k, (terms, logs, sgn) in raw.items():
        val = {t: sc * math.exp(lg - top) for t, lg, sc in zip(terms, logs, sgn)}
        order = list(sp.Add.make_args(sp.Add(*terms)))
        if len(order) != len(terms):
            return None
        out[k] = (order, np.array([val[t] for t in order], dtype=complex))
    return out


def _term_values(poly: sp.Poly, subs: dict):
    """Value every additive term of every coefficient ONCE: per power k,
    (term expressions, complex values on one per-polynomial scale).

    This is what makes the eps search cheap: a prune candidate is a term
    SUBSET, so its response is a subset sum of these values times
    (jw)^k -- pure numpy, no sympy in the loop. The common scale keeps
    hybrid-mode giant integers inside float64; it divides out of every
    ratio the search ever takes."""
    fast = _term_values_ring(poly, subs)
    if fast is not None:
        return fast
    exacts: dict[int, tuple] = {}
    mags_all = []
    for monom, c in poly.terms():
        k = monom[0]
        terms = list(sp.Add.make_args(sp.expand(c)))
        ex = [t.xreplace(subs) for t in terms]
        mags = [sp.Abs(sp.N(e, 30)) for e in ex]
        exacts[k] = (terms, ex)
        mags_all += mags
    scale = max(mags_all) if mags_all else sp.Integer(1)
    if scale == 0:
        scale = sp.Integer(1)
    return {k: (terms, np.array([complex(sp.N(e / scale, 30)) for e in ex],
                                dtype=complex))
            for k, (terms, ex) in exacts.items()}


def _select_terms(vals: np.ndarray, eps: float) -> np.ndarray:
    """The greedy rule of _prune_poly on precomputed values: drop the
    smallest terms while the dropped total stays under eps x |sum|."""
    n = len(vals)
    keep = np.ones(n, dtype=bool)
    if eps > 0.0 and n and not np.any(vals):
        # every term is worth nothing at these values (a symbol set to
        # zero): the coefficient goes as a whole. The exact rung, eps = 0,
        # keeps it, as it keeps everything
        return np.zeros(n, dtype=bool)
    if n <= 1 or eps <= 0.0:
        return keep
    total = abs(vals.sum())
    if total == 0.0:
        return keep
    dropped = 0.0
    # the largest term is never dropped: at eps >= 1 (a 10 dB budget
    # puts the whole ladder there) the rule could empty a coefficient
    # outright, zeroing the denominator and auto-rejecting every rung
    for i in np.argsort(np.abs(vals))[:-1]:
        v = abs(vals[i])
        if dropped + v <= eps * total:
            dropped += v
            keep[i] = False
        else:
            break
    return keep


def _subset_response(data: dict, sel: dict, W: np.ndarray) -> np.ndarray:
    """Response of a term subset: sum_k (sum of selected values at k) w^k.
    W[k] holds w**k rows for every power present."""
    out = np.zeros(W.shape[1], dtype=complex)
    for k, (_terms, vals) in data.items():
        c = vals[sel[k]].sum()
        if c != 0:
            out += c * W[k]
    return out


def leading_coefficient(tf) -> float | None:
    """The numeric factor in front of the DC gain's symbol form: for
    A0 = c * gm5 gm13 / (gds5 (gds10 + ...)) this is c. 1.0 when the
    form carries none, None when there is no DC gain to speak of."""
    try:
        dc = sp.together(tf.dc_gain())
    except Exception:
        return None
    if dc is sp.zoo or dc is sp.nan or dc == 0:
        return None
    c, _rest = dc.as_coeff_Mul()
    try:
        return float(c)
    except (TypeError, ValueError):
        return None


def snap_unity(tf, criterion, freqs, h_full):
    """Scale the simplified form so its DC-gain coefficient is exactly 1
    -- the whiteboard form carries no 0.98 -- provided the SNAPPED form
    still satisfies the criterion against the full response (score <= 1,
    measured, never summed). Returns (tf, factor, err_db): the input
    untouched with factor 1.0 and err None when there is nothing to snap
    or the budget does not cover it.

    The factor is a collapsed ratio of unkept parameters on the signal
    path (on fc: the PMOS cascode's gm and its mirror's gds); dividing it
    out is a uniform gain scaling by 20 log10(k) dB, which the lowest-
    order contract prices like any other pruning."""
    k = leading_coefficient(tf)
    if k is None or k <= 0 or abs(k - 1.0) < 1e-9:
        return tf, 1.0, None
    snapped = SimplifiedTF(expr=tf.expr / sp.Float(k, 17),
                           values=dict(tf.values), symbols=dict(tf.symbols),
                           s=tf.s, original=tf.original,
                           achieved_mag_err_db=tf.achieved_mag_err_db,
                           achieved_phase_err_deg=tf.achieved_phase_err_deg,
                           band_hz=tf.band_hz)
    f = np.asarray(freqs, dtype=float)
    try:
        h_snap = snapped.numeric_direct(f)
        score = float(criterion.score(f, np.asarray(h_full), h_snap))
        score0 = float(criterion.score(f, np.asarray(h_full),
                                       tf.numeric_direct(f)))
    except Exception:
        return tf, 1.0, None
    # Within the budget the snap is covered outright. Under an ORDER
    # CAP the budget may already be missed before the snap -- the
    # two-reactance Miller form sits 7 dB off its full response -- and
    # judging the snap against 1 then refuses it always, leaving a
    # 10^18 numeral on both polynomials of a form that is otherwise the
    # textbook's. The reference is the score the form already carries:
    # a snap that does not worsen it beyond a few percent of itself is
    # the same measured approximation it was.
    if not np.isfinite(score):
        return tf, 1.0, None
    if score > 1.0 and not (np.isfinite(score0) and score0 > 1.0
                            and score <= score0 * 1.05):
        return tf, 1.0, None
    err = abs(20.0 * np.log10(k))
    snapped.achieved_mag_err_db = max(float(tf.achieved_mag_err_db), err)
    return snapped, k, err


def simplify_tf(
    tf: TransferFunction,
    mag_tol_db: float = 1.0,
    phase_tol_deg: float = 5.0,
    fmin: float = 10.0,
    fmax: float = 1e10,
    npoints: int = 40,
) -> SimplifiedTF:
    subs = tf._subs_map()
    missing = sorted(str(x) for x in (tf_free_symbols(tf) - {tf.s})
                     - set(subs))
    if missing:
        raise MnaError(f"simplify: no numeric value for symbols: {missing}")

    freq = np.logspace(np.log10(fmin), np.log10(fmax), npoints)
    w = 2j * np.pi * freq
    # the base leg is the FULL assembled expression, where float64
    # cancels catastrophically once |H| is small against its own terms
    # (fc field case) -- a garbage reference mis-prices every candidate.
    # The exact-coefficient Horner is ~ms at npoints; candidates stay on
    # the float64 subset-sum path (small forms, evaluated thousands of
    # times in the eps search).
    h0 = tf.numeric_hp(freq)
    mask = np.abs(h0) > np.max(np.abs(h0)) * 1e-9

    num, den = tf.num_den

    def evaluate(expr: sp.Expr) -> np.ndarray:
        # shared evaluator: it carries the mpmath fallback for coefficients
        # that overflow float64 (large circuits, fully numeric solves)
        return numeric_eval(expr.xreplace(subs), tf.s, freq)

    def verify(expr: sp.Expr) -> tuple[bool, float, float]:
        hp = evaluate(expr)
        m = mask & (np.abs(hp) > 0)
        if not m.any():
            return False, np.inf, np.inf
        mag = np.max(np.abs(20 * np.log10(np.abs(hp[m]) / np.abs(h0[m]))))
        ph = np.max(np.abs(np.degrees(np.angle(hp[m] * np.conj(h0[m])))))
        return (mag <= mag_tol_db and ph <= phase_tol_deg), float(mag), float(ph)

    # value every term ONCE; the eps search is then pure numpy subset
    # sums -- the old loop re-expanded, re-evaluated and re-lambdified the
    # whole rational at every level (41 s on a 4-keep folded cascode; this
    # search is milliseconds, and the symbolic assembly runs once)
    ndata = _term_values(num, subs)
    ddata = _term_values(den, subs)
    kmax = max([*ndata, *ddata], default=0)
    W = np.array([w ** k for k in range(kmax + 1)])
    h0n = _subset_response(ndata, {k: np.ones(len(v[1]), bool)
                                   for k, v in ndata.items()}, W)
    h0d = _subset_response(ddata, {k: np.ones(len(v[1]), bool)
                                   for k, v in ddata.items()}, W)
    ok0 = (h0d != 0)
    h0s = np.where(ok0, h0n / np.where(ok0, h0d, 1.0), np.nan)

    # A_0 / Z_0 is a HEADLINE number, and the band starts at fmin: a
    # dominant pole below it leaves DC contractually unconstrained,
    # and the pruning once drifted a miller A_0 by 3.8 dB while
    # honoring the band. The DC ratio is guarded by the same budget.
    n0 = ndata.get(0)
    d0 = ddata.get(0)
    dc_full = None
    if n0 is not None and d0 is not None:
        sn, sd = n0[1].sum(), d0[1].sum()
        if sn != 0 and sd != 0:
            dc_full = sn / sd

    def numeric_check(nsel, dsel) -> bool:
        hn = _subset_response(ndata, nsel, W)
        hd = _subset_response(ddata, dsel, W)
        m = mask & ok0 & (hd != 0)
        if not m.any():
            return False
        hp = hn[m] / hd[m]
        r = hp / h0s[m]
        good = (r != 0) & np.isfinite(r)
        if not good.all():
            return False
        mag = np.max(np.abs(20 * np.log10(np.abs(r))))
        ph = np.max(np.abs(np.degrees(np.angle(r))))
        if not (mag <= mag_tol_db and ph <= phase_tol_deg):
            return False
        if dc_full is not None:
            sn = n0[1][nsel[0]].sum()
            sd = d0[1][dsel[0]].sum()
            if sn == 0 or sd == 0:
                return False
            ddc = abs(20 * np.log10(abs((sn / sd) / dc_full)))
            if ddc > mag_tol_db:
                return False
        return True

    def assemble(nsel, dsel) -> sp.Expr:
        nd = {k: sp.Add(*[t for t, keepit in zip(terms, nsel[k]) if keepit])
              for k, (terms, _v) in ndata.items()}
        dd = {k: sp.Add(*[t for t, keepit in zip(terms, dsel[k]) if keepit])
              for k, (terms, _v) in ddata.items()}
        e = _to_expr(nd) / _to_expr(dd)
        if sp.count_ops(e) <= _COSMETIC_OPS_LIMIT:
            e = sp.cancel(e)
        return e

    tol_lin = 10 ** (mag_tol_db / 20) - 1
    result = None
    win_sel = None
    for eps in (2 * tol_lin, tol_lin, tol_lin / 2, tol_lin / 4, tol_lin / 10,
                tol_lin / 40, 0.0):
        nsel = {k: _select_terms(v[1], eps) for k, v in ndata.items()}
        dsel = {k: _select_terms(v[1], eps) for k, v in ddata.items()}
        if eps > 0.0 and not numeric_check(nsel, dsel):
            continue                    # cheap rejection, no symbolic work
        expr = assemble(nsel, dsel)
        ok, mag, ph = verify(expr)      # the official numbers, on the real expr
        if ok:
            result = (expr, mag, ph)
            win_sel = (nsel, dsel)
            break
    if result is None:                                  # eps=0 must pass
        raise MnaError("simplify: even the unpruned TF failed verification")

    # per-term harvest: the shared-eps ladder couples every coefficient
    # to ONE knob, so a phase-sensitive term can veto prunes that are
    # individually free (fc field report: 187.6 nS survived beside a
    # gm 1900x larger because OTHER drops at the same eps moved the
    # phase near a doublet past the budget). Retry the survivors one
    # at a time, smallest first, keeping each drop only while the
    # subset check still passes -- pure numpy per attempt.
    if win_sel is not None:
        nsel, dsel = win_sel
        cands = []
        for data, sel in ((ndata, nsel), (ddata, dsel)):
            for k, (terms, vals) in data.items():
                for i in range(len(vals)):
                    if sel[k][i]:
                        cands.append((abs(vals[i]), sel, k, i))
        cands.sort(key=lambda c: c[0])
        harvested = False
        for _v, sel, k, i in cands:
            if sel[k].sum() <= 1:
                continue                # a coefficient never empties
            sel[k][i] = False
            if numeric_check(nsel, dsel):
                harvested = True
            else:
                sel[k][i] = True
        if harvested:
            expr = assemble(nsel, dsel)
            ok, mag, ph = verify(expr)
            if ok:
                result = (expr, mag, ph)

    expr, mag, ph = result
    n, d = sp.fraction(sp.together(expr))
    n, d = sp.expand(n), sp.expand(d)
    # hybrid-mode rationals carry a huge common scale; normalize it away
    cmax = max(
        (abs(t.as_coeff_Mul()[0]) for t in sp.Add.make_args(d)),
        default=sp.Integer(1),
    )
    # factoring is DISPLAY only, and two things make it explode: sheer
    # size (ops), and hybrid-mode GIANT integer coefficients -- sp.factor
    # runs factorint on the polynomial's integer content, which for a
    # ~500-digit content means seconds of Miller-Rabin per call (measured:
    # 15 of 24 s, in sympy.external.ntheory). Neither makes the result
    # more readable, so both skip the factoring.
    huge = cmax > sp.Integer(10) ** 40 or max(
        (abs(t.as_coeff_Mul()[0]) for t in sp.Add.make_args(n)),
        default=sp.Integer(0)) > sp.Integer(10) ** 40
    if cmax not in (0, 1):
        n, d = sp.expand(n / cmax), sp.expand(d / cmax)
    small = (len(sp.Add.make_args(n)) + len(sp.Add.make_args(d))
             <= _COSMETIC_TERMS_LIMIT)
    if (not huge and small
            and sp.count_ops(n) + sp.count_ops(d) <= _COSMETIC_OPS_LIMIT):
        expr = _tidy(_absorb_scalar(sp.factor(n))
                     / _absorb_scalar(sp.factor(d)))
    else:
        expr = _tidy(n / d)

    return SimplifiedTF(
        expr=expr,
        values=dict(tf.values),
        symbols=dict(tf.symbols),
        original=tf,
        achieved_mag_err_db=mag,
        achieved_phase_err_deg=ph,
        band_hz=(fmin, fmax),
    )
