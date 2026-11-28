"""The leading part of a symbolic transfer function under a stated dominance.

A hand analysis says "the output resistances are large" or "the
parasitic capacitances are small" and drops what that makes
negligible. The exact symbolic result has every term; to compare it
with a hand formula, or to read it, the same statement is applied to
it here.

The transfer function is N(s)/D(s) with coefficients that are
polynomials in the kept symbols. Scale every symbol named large by a
factor x and every one named small by 1/x. Each term of each
coefficient then goes as a power of x, its weight.

- The default keeps, in each coefficient of each power of s, the terms
  of the highest weight. This is the hand analyst's approximation:
  every coefficient right to leading order, so the DC gain keeps its
  finite value g_m1 r_o1 g_m2 r_o2 and each pole its leading formula.
- `limit=True` takes x to infinity for the function as a whole: only
  the powers of s whose coefficients have the highest weight of all
  survive, in the numerator and in the denominator. A Miller amplifier
  with its output resistances large becomes g_m1/(s C_C) times its
  second-order factor, which is the form design equations are printed
  in. The limit must be finite and nonzero.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations

import numpy as np
import sympy as sp

from ..engine.mna import tf_free_symbols

__all__ = ["leading_part", "Dominance", "find_dominance"]

_CANCEL_OPS = 20000
_GIVE_UP = 3             # symbols of a dominance given up to reach a finite limit


def _symbols(tf, names) -> list[sp.Symbol]:
    out = []
    for n in names or ():
        if isinstance(n, sp.Symbol):
            out.append(n)
            continue
        sym = tf.symbols.get(n)
        if sym is None:
            sym = next((s for k, s in tf.symbols.items() if str(s) == n), None)
        if sym is None or sym not in tf_free_symbols(tf):
            have = sorted(str(s) for s in tf_free_symbols(tf) - {tf.s})
            raise ValueError(f"{n!r} is not a symbol of this transfer function; it has: {', '.join(have) or 'none'}")
        out.append(sym)
    return out


def _lead(coeff, large, small):
    """(the terms of highest weight, that weight) of one coefficient."""
    gens = large + small
    coeff = sp.expand(coeff)
    if coeff == 0:
        return sp.Integer(0), None
    if not (coeff.free_symbols & set(gens)):
        return coeff, 0
    poly = sp.Poly(coeff, *gens)
    nl = len(large)
    best, kept = None, sp.Integer(0)
    for monom, c in poly.terms():
        w = sum(monom[:nl]) - sum(monom[nl:])
        if best is None or w > best:
            best, kept = w, sp.Integer(0)
        if w == best:
            kept += c * sp.Mul(*[g ** e for g, e in zip(gens, monom)])
    return kept, best


def leading_part(tf, large=(), small=(), limit: bool = False):
    """The transfer function with only its leading terms for `large`
    symbols large and `small` symbols small; names as in tf.symbols.
    Returns a TransferFunction with the same values, so it can be
    evaluated beside the exact one."""
    from ..engine.mna import TransferFunction

    large, small = _symbols(tf, large), _symbols(tf, small)
    if not large and not small:
        raise ValueError("name at least one large or small symbol")
    if set(large) & set(small):
        raise ValueError("a symbol cannot be both large and small")
    num, den = tf.num_den
    s = tf.s

    def side(poly):
        coeffs = poly.all_coeffs()[::-1]              # lowest power of s first
        led = [_lead(c, large, small) for c in coeffs]
        top = max((w for _, w in led if w is not None), default=None)
        if limit:
            led = [(c if w == top else sp.Integer(0), w) for c, w in led]
        return sum(c * s ** k for k, (c, _) in enumerate(led)), top

    n_expr, n_top = side(num)
    d_expr, d_top = side(den)
    if n_top is None:
        raise ValueError("the numerator is zero")
    if limit and n_top != d_top:
        how = "grows without bound" if n_top > d_top else "goes to zero"
        raise ValueError(
            f"no finite nonzero limit: the transfer function {how}, as the "
            f"scale to the power {n_top - d_top}; use limit=False for the leading "
            f"part of each coefficient")
    expr = n_expr / d_expr
    if sp.count_ops(expr) < _CANCEL_OPS:
        expr = sp.cancel(expr)
    return TransferFunction(expr=expr, values=dict(tf.values), symbols=dict(tf.symbols), s=s)


# ---- the dominance found, not stated

@dataclass
class Dominance:
    """Which symbols may be taken large or small, and what that leaves."""
    large: list
    small: list
    tf: object                      # the leading part of each coefficient
    err_db: float
    err_deg: float
    band_hz: tuple
    limit: object = None            # the limit of the whole function, or None
    limit_err_db: float | None = None
    limit_err_deg: float | None = None
    limit_from_hz: float | None = None
    # the part of the dominance the limit was taken under: all of it, or
    # the largest subset for which the whole function has a finite limit
    limit_large: list = field(default_factory=list)
    limit_small: list = field(default_factory=list)
    tried: int = 0

    def describe(self) -> str:
        from ..units import eng

        if not (self.large or self.small):
            return ("no symbol can be taken large or small within the "
                    "tolerance over this band")
        parts = []
        if self.large:
            parts.append("large: " + ", ".join(self.large))
        if self.small:
            parts.append("small: " + ", ".join(self.small))
        lines = ["; ".join(parts),
                 f"  the leading part of each coefficient is within "
                 f"{self.err_db:.2g} dB and {self.err_deg:.2g} deg of the "
                 f"exact function from {eng(self.band_hz[0], 'Hz')} to "
                 f"{eng(self.band_hz[1], 'Hz')}"]
        if self.limit is not None:
            text = sp.sstr(sp.factor(self.limit.expr))
            under = ""
            if (self.limit_large, self.limit_small) != (self.large, self.small):
                bits = []
                if self.limit_large:
                    bits.append("large " + ", ".join(self.limit_large))
                if self.limit_small:
                    bits.append("small " + ", ".join(self.limit_small))
                under = " of " + " and ".join(bits)
            lines.append(f"  in the limit{under}: H(s) -> "
                         f"{text if len(text) <= 400 else '(long: see limit.expr)'}")
            lines.append(f"  which is within {self.limit_err_db:.2g} dB and "
                         f"{self.limit_err_deg:.2g} deg above "
                         f"{eng(self.limit_from_hz, 'Hz')}")
        return "\n".join(lines)


def find_dominance(tf, *, candidates=None, mag_tol_db: float = 1.0,
                   phase_tol_deg: float = 5.0, fmin: float | None = None,
                   fmax: float | None = None) -> Dominance:
    """The dominance a hand analysis would state, found from the values:
    the symbols that can be taken large, and those that can be taken
    small, with the leading part of each coefficient still within the
    tolerances of the exact function over the band.

    Each symbol is tried alone in both directions; those that pass are
    added one by one, the cheapest first, while the combination still
    passes. The limit of the whole function under the same dominance is
    then taken where it exists: the form design equations are written in,
    compared with the exact function above its dominant pole.

    The band runs by default from a hundredth of the lowest root to ten
    times the gain-bandwidth product, or to the highest root where there
    is none. `candidates` restricts the symbols tried."""
    subs = tf._subs_map()
    names = {str(v): k for k, v in tf.symbols.items()}
    free = [x for x in tf_free_symbols(tf) if x is not tf.s and x in subs]
    if candidates is not None:
        want = set(_symbols(tf, candidates))
        free = [x for x in free if x in want]
    free.sort(key=str)

    roots = [abs(r) for r in list(tf.poles()) + list(tf.zeros()) if abs(r) > 0]
    poles = sorted(abs(p) for p in tf.poles() if abs(p) > 0)
    lo = fmin if fmin is not None else (min(roots) / 100 if roots else 1.0)
    if fmax is not None:
        hi = fmax
    else:
        try:
            gbw = abs(tf.dc_value()) * poles[0] if poles else None
        except Exception:
            gbw = None
        hi = (10 * gbw if gbw and np.isfinite(gbw) and gbw > 0
              else max(roots) if roots else 1e9)
    hi = max(hi, 10 * lo)
    f = np.logspace(np.log10(lo), np.log10(hi), 121)
    h0 = np.asarray(tf.numeric(f))
    ok = np.isfinite(h0) & (h0 != 0)

    def error(other, mask=None):
        m = ok if mask is None else ok & mask
        if not m.any():
            return np.inf, np.inf
        try:
            h = np.asarray(other.numeric(f[m]))
        except Exception:
            return np.inf, np.inf
        r = h / h0[m]
        if not np.all(np.isfinite(r)) or np.any(r == 0):
            return np.inf, np.inf
        return (float(np.max(np.abs(20 * np.log10(np.abs(r))))),
                float(np.max(np.abs(np.degrees(np.angle(r))))))

    def within(e):
        return e[0] <= mag_tol_db and e[1] <= phase_tol_deg

    def lead(large, small, limit=False):
        try:
            return leading_part(tf, large=large, small=small, limit=limit)
        except (ValueError, sp.PolynomialError, ZeroDivisionError):
            return None

    def _size(x):
        return sum(len(sp.Add.make_args(sp.expand(c)))
                   for poly in x.num_den for c in poly.all_coeffs())

    size = _size(tf)
    tried, passed = 0, []
    for x in free:
        for way in ("large", "small"):
            tried += 1
            got = lead([x], []) if way == "large" else lead([], [x])
            if got is None or _size(got) >= size:
                continue                 # nothing dropped: says nothing
            e = error(got)
            if within(e):
                passed.append((max(e[0] / mag_tol_db, e[1] / phase_tol_deg),
                               x, way))
    # a symbol that passes both ways keeps the cheaper one
    passed.sort(key=lambda t: t[0])
    large, small, best = [], [], tf
    for _, x, way in passed:
        if x in large or x in small:
            continue
        tried += 1
        trial = lead(large + [x], small) if way == "large" else \
            lead(large, small + [x])
        if trial is not None and within(error(trial)):
            (large if way == "large" else small).append(x)
            best = trial
    err = error(best) if (large or small) else (0.0, 0.0)
    out = Dominance(large=sorted(names.get(str(x), str(x)) for x in large),
                    small=sorted(names.get(str(x), str(x)) for x in small),
                    tf=best, err_db=err[0], err_deg=err[1],
                    band_hz=(float(lo), float(hi)), tried=tried)
    if (large or small) and poles:
        # the limit of the whole function: under all of the dominance, or
        # under the most of it whose limit is finite and within the
        # tolerances above the dominant pole. A symbol can pass coefficient
        # by coefficient and still take a term the limit needs: with the
        # last stage's transconductance large, nested Miller loses its
        # load capacitor. Failing that, the limit that is least off
        accepted = [(x, True) for x in large] + [(x, False) for x in small]
        accepted.sort(key=lambda a: next(i for i, (_, y, _w) in enumerate(passed)
                                         if y is a[0]))
        start = 100 * poles[0] if 1e3 * poles[0] < hi else 10 * poles[0]
        found = None

        def score(e):
            return max(e[0] / mag_tol_db, e[1] / phase_tol_deg)

        for k in range(0, min(_GIVE_UP, len(accepted) - 1) + 1):
            for gone in combinations(reversed(accepted), k):
                kept = [a for a in accepted if a not in gone]
                lim = lead([x for x, big in kept if big],
                           [x for x, big in kept if not big], limit=True)
                out.tried += 1
                if lim is None:
                    continue
                e = error(lim, f >= start)
                if np.isfinite(e[0]) and (found is None
                                          or score(e) < score(found[1])):
                    found = (lim, e, kept)
            if found and within(found[1]):
                break
        if found:
            lim, e, kept = found
            out.limit, out.limit_err_db, out.limit_err_deg = lim, e[0], e[1]
            out.limit_from_hz = float(start)
            out.limit_large = sorted(names.get(str(x), str(x)) for x, big in kept if big)
            out.limit_small = sorted(names.get(str(x), str(x)) for x, big in kept if not big)
    return out
