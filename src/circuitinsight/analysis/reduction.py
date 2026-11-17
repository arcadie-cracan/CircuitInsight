"""A model brought down to the order a hand analysis works at.

A paper's design equations often rest on a model of lower order than the
circuit's: a pole and a zero close together, a doublet, are taken to
cancel, and the rest is written as if they were not there (Lee and Mok
2003: a cubic for a model of order four). A symbolic model cannot
cancel a pole against a zero that are only near each other, so the move
is the one the hand analysis makes: each polynomial is read as the
product of its runs of coefficients, a real root from two adjacent
coefficients and a pair from three, the cut that fits the roots best
(template._best_cut); the run that holds the dropped root goes, and the
rest is kept as that product, with the polynomial's lowest coefficient,
so the dc value is exact:

    P(s) ~ a_m s^m (1 + s a_(m+1)/a_m) (1 + s a_(m+2)/a_(m+1) + s^2 a_(m+3)/a_(m+1)) ...

The result says what it cost: how far apart the dropped pole and zero
are, and how far each kept root of the product lies from the exact one.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field

import numpy as np
import sympy as sp

from ..engine.mna import MnaError, TransferFunction, scaled_roots


@dataclass
class Reduction:
    """The reduced function and what the reduction cost."""
    tf: TransferFunction
    dropped: list = field(default_factory=list)    # [(kind, f_hz)]
    apart: float | None = None                     # |pole/zero - 1| of a dropped doublet
    kept_error: float = 0.0                        # worst kept root against the exact one
    order: tuple = (0, 0)                          # (numerator, denominator) degrees left

    def describe(self) -> str:
        from ..units import eng

        what = ", ".join(f"the {k} at {eng(f, 'Hz')}" for k, f in self.dropped)
        lines = [f"reduced to order {self.order[1]} over {self.order[0]}: without {what}"]
        if self.apart is not None:
            lines.append(f"  the dropped pole and zero are {self.apart * 100:.2g}% apart")
        lines.append(f"  every kept root read from its own run of coefficients, the worst "
                     f"{self.kept_error * 100:.2g}% from the exact one")
        return "\n".join(lines)


def _factor(a, grp, rts, vals, kind, subs, budget):
    """One run as its factor, normalized to 1 at dc, in the pruned formula
    the designer form would print for it: (1 + s/w) for a root,
    (1 + s 2 zeta w0/w0^2 + s^2/w0^2) for a pair."""
    from .template import _quad_roots, _quadratic_pair, _single

    s = sp.Symbol("s")
    k = grp[0]
    if len(grp) == 1:
        v = -vals[k] / vals[k + 1]
        w, _d = _single(a[k], a[k + 1], complex(v.real, 0.0), subs, budget)
        if w is None:
            w = sp.Abs(a[k] / a[k + 1])
        return 1 - s / w if v.real > 0 else 1 + s / w
    q = _quad_roots(vals[k], vals[k + 1], vals[k + 2])
    got = _quadratic_pair((a[k], a[k + 1], a[k + 2]), (complex(q[0]), complex(q[1])),
                          kind, subs, budget, hold=float("inf"))
    if got and got[0].zeta_w0 is not None:
        w0sq = got[0].expr ** 2
        return 1 + s * got[0].zeta_w0 / w0sq + s ** 2 / w0sq
    if got and got[0].quad_b is not None:
        b, c = got[0].quad_b, got[0].quad_c
        return 1 + s * b / c + s ** 2 / c
    if got and len(got) == 2 and all(x.expr is not None for x in got):
        out = sp.Integer(1)
        for x in got:
            out *= (1 - s / x.expr) if x.rhp else (1 + s / x.expr)
        return out
    return 1 + s * a[k + 1] / a[k] + s ** 2 * a[k + 2] / a[k]


def _roots_of(poly: sp.Poly, subs: dict) -> np.ndarray:
    a = [complex(sp.N(c.xreplace(subs), 30)) for c in poly.all_coeffs()]
    return np.asarray(sorted(scaled_roots([sp.Float(v.real, 30) for v in a]), key=abs))


def _cut_factor(f: sp.Poly, subs: dict, drop_hz: list[float], kind: str, budget: float):
    """One exact factor without the runs that hold the roots at `drop_hz`,
    normalized to 1 at dc: the product of its other runs' factors."""
    from .template import _best_cut

    a = list(reversed(f.all_coeffs()))                    # ascending, no root at 0
    vals = [complex(sp.N(c.xreplace(subs), 30)) for c in a]
    rts = _roots_of(f, subs)
    at = [int(np.argmin([abs(np.log(abs(r) / (2 * np.pi * h))) for r in rts])) for h in drop_hz]
    cut = _best_cut(vals, list(rts), whole=True, alone=set(at))
    if cut is None:
        raise MnaError("reduce: the polynomial cannot be read as runs of coefficients")
    gone = set()
    for k in at:
        grp = next(g for g, _e in cut if k in g)
        if len(grp) == 2:
            raise MnaError("reduce: the root to drop is one of a complex pair; a pair "
                           "goes as a whole, with its partner")
        gone.add(grp)
    expr, worst = sp.Integer(1), 0.0
    for grp, err in cut:
        if grp in gone:
            continue
        worst = max(worst, err)
        expr *= _factor(a, grp, rts, vals, kind, subs, budget)
    return expr, worst, len(gone)


def _side(poly: sp.Poly, subs: dict, drop_hz: list[float], kind: str, budget: float):
    """The polynomial without the roots at `drop_hz`: its lowest
    coefficient times its exact factors, each normalized to 1 at dc, and
    the factor that holds a dropped root read as the product of its other
    runs (_cut_factor); with the kept roots' worst error and the degree
    left. Without a root to drop the polynomial is returned exact."""
    from .template import _exact_factors

    s = poly.gens[0]
    if not drop_hz:
        return poly.as_expr(), 0.0, poly.degree()
    a = list(reversed(poly.all_coeffs()))
    m = next((k for k, c in enumerate(a) if c != 0), 0)   # roots at the origin
    expr, worst, dropped = a[m] * s ** m, 0.0, 0
    left = list(drop_hz)
    for f in _exact_factors(poly):
        rts = _roots_of(f, subs)
        mine = [h for h in left if len(rts) and min(abs(np.log(abs(r) / (2 * np.pi * h))) for r in rts) < 1e-6]
        if not mine:
            fa = list(reversed(f.all_coeffs()))
            expr *= sum(c / fa[0] * s ** k for k, c in enumerate(fa))
            continue
        for h in mine:
            left.remove(h)
        if f.degree() == len(mine):
            dropped += len(mine)
            continue                                       # the factor goes whole
        e, w, n = _cut_factor(f, subs, mine, kind, budget)
        expr *= e.subs(sp.Symbol("s"), s)
        worst, dropped = max(worst, w), dropped + n
    if left:
        raise MnaError("reduce: no root of the function at "
                       + ", ".join(f"{h:.4g} Hz" for h in left))
    return expr, worst, poly.degree() - dropped


def drop_roots(tf: TransferFunction, poles=(), zeros=(), *, budget: float = 0.05) -> Reduction:
    """The function without the poles and zeros at the given frequencies
    (Hz, or lines of the designer form as "pole 1", "zero 0"): each side
    read as the product of its runs of coefficients, the runs that hold
    them left out, each run that stays in the pruned formula of its root
    or pair. A doublet, a pole and a zero dropped together, is the usual
    use; its distance is reported."""
    from .template import template_form

    form = None

    def hz(x, kind):
        nonlocal form
        if isinstance(x, str):
            form = form or template_form(tf)
            k, _, i = x.partition(" ")
            lines = form.poles if k == "pole" else form.zeros
            g = next((g for g in lines if g.index == int(i)), None)
            if g is None or k != kind:
                raise ValueError(f"there is no {x}")
            return g.f_hz
        return float(x)

    p_hz = [hz(x, "pole") for x in poles]
    z_hz = [hz(x, "zero") for x in zeros]
    if not p_hz and not z_hz:
        raise ValueError("name at least one pole or zero to drop")
    subs = tf._subs_map()
    n, d = tf.num_den
    ne, nerr, ndeg = _side(n, subs, z_hz, "zero", budget)
    de, derr, ddeg = _side(d, subs, p_hz, "pole", budget)
    apart = None
    if len(p_hz) == 1 and len(z_hz) == 1:
        apart = abs(p_hz[0] / z_hz[0] - 1)
    out = dataclasses.replace(tf, expr=ne / de)
    return Reduction(tf=out, dropped=[("pole", f) for f in p_hz] + [("zero", f) for f in z_hz],
                     apart=apart, kept_error=max(nerr, derr), order=(ndeg, ddeg))
