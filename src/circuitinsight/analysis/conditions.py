"""The conditions and assumptions behind the designer form's formulas.

A paper prints its formulas with what they rest on: "the poles are real
if C_C2 C_L > 4 C_C1^2", "assuming g_m2 r_o2 >> C_C1/C_C2". The designer
form chooses each form from the values and prunes each formula within a
budget, which is the same two decisions made silently. This module states
them:

- `pair_conditions(tf)`: for each pair the designer form reads from a
  quadratic s^2 + b s + c, the condition for its roots to be real,
  b^2 > 4 c, and, where b or c has terms of both signs, the condition for
  them to be in the left half-plane. Each is an inequality between the
  positive and the negative terms, with the ratio the values give it now.
  One that would not fit a line is stated through b and c, which the
  pair's own line defines.
- `TemplateForm.assumptions()` (analysis/template.py): for each formula
  pruned from a ratio of coefficients, the largest terms that were
  dropped against the largest kept beside them, as "kept >> dropped" with
  the present ratio. The weakest come first: they are the ones a change
  of values breaks.

The conditions are most readable on the limit of large output
resistances, `H.dominance().limit` or `H.leading(large=[...],
limit=True)`: there b and c are the two or three terms a paper has.
"""
from __future__ import annotations

from dataclasses import dataclass

import sympy as sp

from .hurwitz import _num, _sides, _tidy
from .template import RootFormula, TemplateForm, template_form

__all__ = ["Condition", "pair_conditions", "conditions_text"]

_COND_TEXT = 240         # characters: a longer inequality is stated through b, c


@dataclass
class Condition:
    """lhs > rhs, with where it stands at the operating point."""
    what: str
    lhs: sp.Expr
    rhs: sp.Expr
    margin: float | None          # lhs/rhs now; None when rhs is zero
    holds: bool
    # the same condition through the pair's b and c, for when the two
    # sides are too long to print
    compact: str = ""

    def describe(self) -> str:
        from ..units import eng_expr_str

        state = "holds" if self.holds else "does not hold"
        m = f", lhs/rhs = {self.margin:.3g}" if self.margin is not None else ""
        full = f"{eng_expr_str(self.lhs)} > {eng_expr_str(self.rhs)}"
        if len(full) > _COND_TEXT and self.compact:
            full = self.compact
        return f"{self.what}: {full}  ({state}{m})"


def _condition(what: str, expr: sp.Expr, subs: dict,
               compact: str = "") -> Condition | None:
    """expr > 0 as an inequality between its positive and its negative
    terms; None when it has terms of one sign only, since it then holds,
    or fails, whatever the values."""
    n, d = sp.fraction(sp.together(expr))
    if _num(d, subs) < 0:
        n = -n
    n = sp.expand(n)
    if n == 0:
        return None
    lhs, rhs, margin = _sides(n, subs)
    if lhs == 0 or rhs == 0:
        return None
    lhs, rhs = _tidy(lhs, rhs)
    return Condition(what=what, lhs=lhs, rhs=rhs, margin=margin,
                     holds=bool(_num(n, subs) > 0), compact=compact)


def _pair(g: RootFormula):
    """(b, c, how they are named) of the quadratic s^2 + b s + c a pair
    was read from."""
    if g.cluster is not None or g.expr is None:
        return None
    if g.zeta_w0 is not None:
        return g.zeta_w0, sp.cancel(g.expr ** 2), ("2*zeta*w0", "w0^2")
    if g.quad_b is not None and (g.partner is None or g.partner > g.index):
        return g.quad_b, g.quad_c, ("b", "c")
    return None


def pair_conditions(tf, form: TemplateForm | None = None, *,
                    budget: float = 0.05) -> list[Condition]:
    """The conditions on the pairs of the designer form of `tf`: real
    roots, and the left half-plane where that is not automatic. They are
    taken from the pair's printed formulas, so they carry the same
    pruning."""
    form = form or template_form(tf, budget=budget)
    subs = tf._subs_map()
    out = []
    for g in list(form.poles) + list(form.zeros):
        got = _pair(g)
        if got is None:
            continue
        b, c, (bn, cn) = got
        name = f"{g.kind} {g.index}"
        if g.partner is not None and g.zeta_w0 is None:
            name = f"{g.kind}s {g.index} and {g.partner}"
        line = f"as for {g.kind} {g.index}"
        sq = f"({bn})^2" if "*" in bn else f"{bn}^2"
        real = _condition(f"{name} real", b ** 2 - 4 * c, subs,
                          f"{sq} > 4*{cn}, {line}")
        if real is not None:
            out.append(real)
        if g.kind == "pole":
            for label, e, short in (
                    ("in the left half-plane", b, f"{bn} > 0, {line}"),
                    ("not split across the axis", c, f"{cn} > 0, {line}")):
                cond = _condition(f"{name} {label}", e, subs, short)
                if cond is not None:
                    out.append(cond)
    return out


def conditions_text(tf, form: TemplateForm | None = None, *,
                    budget: float = 0.05) -> str:
    """The assumptions of the designer form's formulas and the conditions
    on its pairs, as the lines a report appends; empty when there are
    none."""
    form = form or template_form(tf, budget=budget)
    lines = list(form.assumptions())
    conds = pair_conditions(tf, form, budget=budget)
    if conds:
        lines.append("conditions:")
        lines += ["  " + c.describe() for c in conds]
    return "\n".join(lines)
