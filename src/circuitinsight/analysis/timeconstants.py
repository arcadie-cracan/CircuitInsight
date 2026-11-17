"""Time constants and transfer constants as formulas.

`analysis.bandwidth` computes the zero-value time constants of a network
exactly and prints them as numbers, element by element. A hand analysis
writes the same quantities as formulas, tau = C times the resistance the
capacitor sees, and that is what this module reads off a symbolic
transfer function.

With H(s) = (n0 + n1 s + n2 s^2 + ...)/(d0 + d1 s + d2 s^2 + ...) and
x_i the reactive elements, every term of d1 holds exactly one x_i and
every term of d2 exactly two (Hajimiri, TCAS-I 2010):

    H0       = n0/d0
    tau_i^0  = (the terms of d1 with x_i)/d0        zero-value time constant
    H^i      = (the terms of n1 with x_i)/(the terms of d1 with x_i)
                                                    the gain with x_i infinite
    tau_j^i  = (the terms of d2 with x_i x_j)/(the terms of d1 with x_i)
                                                    x_j's constant with x_i infinite
    b1 = sum of tau_i^0,   b2 = sum over pairs of tau_i^0 tau_j^i

Each formula is pruned within a budget against its own exact value, like
a root formula of the designer form, and printed with parallel
combinations written as such.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import sympy as sp

from ..engine.mna import MnaError, TransferFunction
from .arrange import arranged
from .simplify import _tidy
from .template import _drop_unit_floats, _prune_ratio

__all__ = ["ConstantRow", "TimeConstantForms", "time_constant_formulas"]


@dataclass
class ConstantRow:
    name: str
    tau: sp.Expr                  # tau_i^0, pruned
    tau_value: float              # exact, seconds
    h: sp.Expr | None             # H^i, pruned; None when it has no formula
    h_value: float | None
    share: float                  # tau_i^0 / b1

    def describe(self) -> str:
        from ..units import eng

        text = (f"{self.name}: tau0 = {arranged(self.tau)} = "
                f"{eng(self.tau_value, 's')} ({self.share:.0%} of b1)")
        if self.h_value is not None:
            ht = "0" if self.h_value == 0 else arranged(self.h)
            text += f"; H^{self.name} = {ht}"
            if self.h_value != 0:
                text += f" ({eng(self.h_value, sig=4)})"
        return text


@dataclass
class TimeConstantForms:
    h0: sp.Expr | None
    h0_value: float
    rows: list[ConstantRow] = field(default_factory=list)
    # (j, i) -> (tau_j^i pruned, its value): x_j's constant with x_i infinite
    pairs: dict = field(default_factory=dict)
    b1: float = 0.0
    b2: float = 0.0
    budget: float = 0.05

    def row(self, name: str) -> ConstantRow:
        return next(r for r in self.rows if r.name == name)

    def describe(self, pairs: int = 6) -> str:
        from ..units import eng

        lines = []
        if self.h0 is not None:
            lines.append(f"H0 = {arranged(self.h0)}  ({eng(self.h0_value, sig=4)})")
        if self.b1 > 0:
            lines.append(f"b1 = sum of tau0 = {eng(self.b1, 's')}; "
                         f"1/(2 pi b1) = {eng(1 / (2 * np.pi * self.b1), 'Hz')}")
        lines += ["  " + r.describe() for r in self.rows]
        tau = {r.name: r.tau_value for r in self.rows}
        top = sorted(self.pairs.items(),
                     key=lambda kv: -abs(tau[kv[0][1]] * kv[1][1]))[:pairs]
        for (j, i), (e, v) in top:
            lines.append(f"  tau_{j}^{i} = {arranged(e)} = {eng(v, 's')}")
        if self.b2:
            lines.append(f"b2 = sum of tau0_i tau_j^i = {self.b2:.4g} s^2")
        return "\n".join(lines)


def _with(expr: sp.Expr, *xs: sp.Symbol) -> sp.Expr:
    """The terms of an expanded sum that contain every one of xs."""
    return sp.Add(*[t for t in sp.Add.make_args(expr)
                    if all(x in t.free_symbols for x in xs)])


def time_constant_formulas(tf: TransferFunction, reactive, *,
                           budget: float = 0.05) -> TimeConstantForms:
    """The time and transfer constants of `tf` as formulas. `reactive`
    names its reactive symbols, the capacitors and inductors; the
    Analyzer's `time_constants()` supplies them. The function must have a
    DC solution, and every reactive element must be a symbol in it."""
    subs = tf._subs_map()
    num, den = tf.num_den
    n = [sp.expand(c) for c in reversed(num.all_coeffs())]
    d = [sp.expand(c) for c in reversed(den.all_coeffs())]
    if not d or d[0] == 0:
        raise MnaError("time constants: the function has no DC solution "
                       "(a pole at the origin)")
    xs = {}
    for name in reactive:
        if name not in tf.symbols:
            raise MnaError(f"time constants: {name} is not a symbol of this "
                           f"function; solve it with every reactance kept")
        xs[name] = tf.symbols[name]
    rsyms = set(xs.values())
    d1 = d[1] if len(d) > 1 else sp.Integer(0)
    for t in sp.Add.make_args(d1):
        if t != 0 and len(t.free_symbols & rsyms) != 1:
            raise MnaError(
                "time constants: a first-order coefficient term does not "
                "hold exactly one reactive element; the list of reactive "
                "symbols is incomplete, or a reactance is not a symbol")
    n1 = n[1] if len(n) > 1 else sp.Integer(0)
    d2 = d[2] if len(d) > 2 else sp.Integer(0)

    def val(e) -> float:
        return float(sp.re(sp.N(sp.sympify(e).xreplace(subs), 30)))

    def ratio(top, bottom):
        """(pruned formula, exact value); (None, value) when it cannot be
        pruned to a formula."""
        exact = val(top) / val(bottom)
        if exact == 0:
            return sp.Integer(0), 0.0
        sign = -1 if exact < 0 else 1
        e, _ = _prune_ratio(sign * top, bottom, subs, complex(abs(exact)), budget)
        if e is None:
            return None, exact
        return sign * _drop_unit_floats(_tidy(sp.factor(e))), exact

    h0, h0_v = None, val(n[0]) / val(d[0])
    if n[0] != 0:
        h0, _ = ratio(n[0], d[0])
    out = TimeConstantForms(h0=h0, h0_value=h0_v, budget=budget)
    d1_of = {name: _with(d1, x) for name, x in xs.items()}
    taus = {}
    for name, x in xs.items():
        if d1_of[name] == 0:
            continue                     # the element does not load the network
        e, v = ratio(d1_of[name], d[0])
        taus[name] = v
        h_e, h_v = None, None
        if n[0] != 0 or n1 != 0:
            h_e, h_v = ratio(_with(n1, x), d1_of[name])
        out.rows.append(ConstantRow(name=name, tau=e if e is not None else sp.nan,
                                    tau_value=v, h=h_e, h_value=h_v, share=0.0))
    out.b1 = float(sum(taus.values()))
    for r in out.rows:
        r.share = r.tau_value / out.b1 if out.b1 else 0.0
    out.rows.sort(key=lambda r: -abs(r.tau_value))
    names = [r.name for r in out.rows]
    b2 = 0.0
    for a_, i in enumerate(names):
        for j in names[a_ + 1:]:
            both = _with(d2, xs[i], xs[j])
            if both == 0:
                continue
            for first, second in ((i, j), (j, i)):
                e, v = ratio(both, d1_of[first])
                if e is not None:
                    out.pairs[second, first] = (e, v)
            b2 += val(both) / val(d[0])
    out.b2 = float(b2)
    return out
