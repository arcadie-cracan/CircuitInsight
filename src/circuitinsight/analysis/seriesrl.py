"""Series R, L equivalent of an impedance that rises with frequency.

An output impedance with a zero below its first pole -- a follower, an
LDO pass stage, a regulated rail seen by its load -- looks like a
resistor in series with an inductor until the pole. Designers read it
that way: the flat-impedance condition ESR = R, C = L/R^2 needs exactly
those two numbers, which a hand analysis computes by hand.

The equivalent is the first-order Taylor expansion of Z(s) at s = 0,
taken from the exact coefficients:

    Z(s) = (n0 + n1 s + ...) / (d0 + d1 s + ...)
    R = n0/d0,   L = (n1 d0 - n0 d1)/d0^2

For a one-pole-one-zero Z = R (1 + s/wz)/(1 + s/wp) this is
L = R (1/wz - 1/wp). It is reported only when L > 0, that is when |Z|
rises, together with the frequency up to which |R + j w L| stays within
a tolerance of |Z|.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

__all__ = ["SeriesRL", "series_rl"]


@dataclass
class SeriesRL:
    r_ohm: float
    l_h: float
    f_valid_hz: float | None     # |R + jwL| within `tol` of |Z| below this
    tol: float
    # the two as formulas in the kept symbols, pruned within a budget;
    # None on a numeric solve or where they do not prune to one
    r_expr: object = None
    l_expr: object = None

    @property
    def f_corner_hz(self) -> float:
        """R/(2 pi L), where the inductive part equals the resistive."""
        return self.r_ohm / (2.0 * math.pi * self.l_h)

    def describe(self) -> str:
        from ..units import eng

        from .arrange import arranged

        r = "" if self.r_expr is None else f"{arranged(self.r_expr)} = "
        ind = "" if self.l_expr is None else f"{arranged(self.l_expr)} = "
        s = (f"series R, L equivalent: R = {r}{eng(self.r_ohm, 'Ω')}, "
             f"L = {ind}{eng(self.l_h, 'H')}, R/(2πL) = "
             f"{eng(self.f_corner_hz, 'Hz')}")
        if self.f_valid_hz is not None:
            s += (f"; |R + jωL| within {self.tol:.0%} of |Z| up to "
                  f"{eng(self.f_valid_hz, 'Hz')}")
        return s


_MAX_TERMS = 2000            # a formula is not attempted past this many terms


def _formulas(num, den, subs, r: float, ind: float, budget: float):
    """R = n0/d0 and L = (n1 d0 - n0 d1)/d0^2 as pruned formulas, or None
    for one that has no symbol, is too long, or does not prune."""
    import sympy as sp

    from .simplify import _tidy
    from .template import _drop_unit_floats, _n_terms, _prune_ratio

    def coeff(poly, k):
        c = poly.all_coeffs()
        return sp.sympify(c[-1 - k]) if len(c) > k else sp.Integer(0)

    n0, n1, d0, d1 = coeff(num, 0), coeff(num, 1), coeff(den, 0), coeff(den, 1)
    out = []
    for top, bottom, value in ((n0, d0, r),
                               (sp.expand(n1 * d0 - n0 * d1),
                                sp.expand(d0 ** 2), ind)):
        e = None
        symbolic = bool(top.free_symbols or bottom.free_symbols)
        if symbolic and _n_terms([top, bottom]) <= _MAX_TERMS:
            try:
                e, _ = _prune_ratio(top, bottom, subs, complex(value), budget)
            except (TypeError, ValueError, ZeroDivisionError):
                e = None
            if e is not None:
                e = _drop_unit_floats(_tidy(sp.factor(e)))
        out.append(e)
    return out


def series_rl(tf, *, tol: float = 0.1, freqs=None,
              h=None, budget: float = 0.05) -> SeriesRL | None:
    """The series R, L equivalent of the impedance `tf`, or None when Z
    has no finite positive DC value or does not rise (L <= 0). `freqs`
    and `h` are an existing sweep of Z to measure the validity range
    on; without them a sweep is made around R/(2 pi L)."""
    import sympy as sp

    num, den = tf.num_den
    subs = tf._subs_map()

    def low(poly, k):
        c = poly.all_coeffs()
        if len(c) <= k:
            return 0.0
        return float(sp.N(sp.sympify(c[-1 - k]).xreplace(subs), 30))

    n0, n1, d0, d1 = low(num, 0), low(num, 1), low(den, 0), low(den, 1)
    if d0 == 0.0 or not all(map(math.isfinite, (n0, n1, d0, d1))):
        return None
    r = n0 / d0
    ind = (n1 * d0 - n0 * d1) / d0 ** 2
    if not (r > 0 and ind > 0):
        return None
    if freqs is None or h is None:
        fc = r / (2.0 * math.pi * ind)
        freqs = np.geomspace(fc * 1e-4, fc * 1e4, 1601)
        # the float path: numeric_hp is for a handful of points, and a
        # 10 % validity edge does not need its precision
        h = np.asarray(tf.numeric(freqs))
    f = np.asarray(freqs, float)
    z = np.abs(np.asarray(h, complex))
    fit = np.abs(r + 2j * np.pi * f * ind)
    with np.errstate(divide="ignore", invalid="ignore"):
        bad = ~(np.abs(fit / z - 1.0) <= tol)
    if bad.size == 0 or bad[0]:
        f_valid = None
    elif not bad.any():
        f_valid = float(f[-1])
    else:
        f_valid = float(f[int(np.argmax(bad)) - 1])
    r_expr, l_expr = _formulas(num, den, subs, r, ind, budget)
    return SeriesRL(r_ohm=float(r), l_h=float(ind), f_valid_hz=f_valid,
                    tol=tol, r_expr=r_expr, l_expr=l_expr)
