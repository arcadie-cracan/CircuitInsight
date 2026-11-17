"""Formulas arranged the way a hand analysis writes them.

The tool's formulas come out expanded: `Rf1*Rf2/(Rf1 + Rf2)`,
`(Rf1 + Rf2)/(Cf2*Rf1*Rf2)`, `Gm1*Gm2*Rb*Ro1*Ro2/(Gm1*Ro1*Ro2 + Rb)`. A
paper writes `Rf1 || Rf2`, `1/(Cf2 (Rf1 || Rf2))` and
`Gm2 (Rb || Gm1 Ro1 Ro2)`. The value is the same; the arrangement says
which elements share a node. This module recognises that one pattern and
prints it:

    a monomial over a sum of monomials is the parallel combination of
    the monomial divided by each term of the sum, with their common
    factor pulled out; a sum of monomials over a monomial is one over
    such a combination.

Nothing else is rearranged, and an expression that does not fit is
printed as it was. The arrangement is a way of printing: the expression
is not changed.
"""
from __future__ import annotations

import sympy as sp

__all__ = ["parallel_parts", "arranged"]

_MAX_BRANCHES = 4


def _monomial(e: sp.Expr) -> bool:
    """A product of symbols to integer powers and a number: no sum
    anywhere inside."""
    if e.is_number or e.is_Symbol:
        return True
    if e.is_Pow:
        return e.base.is_Symbol and e.exp.is_Integer
    if e.is_Mul:
        return all(_monomial(a) for a in e.args)
    return False


def _positive(e: sp.Expr) -> bool:
    c, _ = e.as_coeff_Mul()
    return bool(c.is_number and c > 0)


def parallel_parts(expr: sp.Expr):
    """(common factor, branches) when `expr` is a monomial over a sum of
    two to four positive monomials, so that expr = common * (b1 || b2 ||
    ...); None otherwise. A branch is itself a monomial. The common factor
    is what every branch shares, 1 when they share nothing."""
    n, d = sp.fraction(sp.together(expr))
    n, d = sp.expand(n), sp.expand(d)
    if d.is_Add and not _positive(n) and not any(_positive(x) for x in d.args):
        n, d = -n, sp.expand(-d)         # both negative: the same ratio
    if not _monomial(n) or not d.is_Add:
        return None
    terms = d.args
    if not 2 <= len(terms) <= _MAX_BRANCHES:
        return None
    if not all(_monomial(t) and _positive(t) for t in terms) or not _positive(n):
        return None
    branches = [sp.cancel(n / t) for t in terms]
    if not all(_monomial(b) for b in branches):
        return None
    # what the branches share: the lowest power of each symbol, where
    # every branch has it in its numerator
    common = sp.Integer(1)
    syms = set().union(*[b.free_symbols for b in branches])
    for x in sorted(syms, key=str):
        low = min(sp.degree(sp.numer(b), x) if x in sp.numer(b).free_symbols
                  else 0 for b in branches)
        if low > 0:
            common *= x ** low
    branches = [sp.cancel(b / common) for b in branches]
    if any(b.is_number for b in branches):
        return None                      # a branch of 1: not a combination
    if all(all(str(x)[:1] in "Cc" for x in b.free_symbols) for b in branches):
        return None                      # capacitors in series, not in parallel
    # a branch with something left in its denominator, 1/Gm, stays a
    # monomial and prints as it is
    branches.sort(key=lambda b: (len(str(b)), str(b)))
    return common, branches


def _text(e: sp.Expr) -> str:
    from ..units import eng_expr_str

    return eng_expr_str(e)


def _branch_text(b: sp.Expr) -> str:
    t = _text(b)
    return f"({t})" if ("/" in t or "+" in t or " - " in t) else t


def _combo(common: sp.Expr, branches) -> str:
    body = " || ".join(_branch_text(b) for b in branches)
    if common == 1:
        return body
    return f"{_text(common)}*({body})"


def _negative(expr: sp.Expr) -> bool:
    """Negative for positive symbols, judged with every symbol at one:
    enough for the products and sums of monomials this module arranges,
    and anything else falls back to the plain text."""
    try:
        v = expr.xreplace({x: sp.Integer(1) for x in expr.free_symbols})
        return bool(v.is_number and v.is_real and v < 0)
    except (TypeError, ValueError):
        return False


def arranged(expr: sp.Expr) -> str:
    """`expr` as text, with a parallel combination written as one. Falls
    back to the plain text whenever the pattern does not fit or would not
    be shorter."""
    plain = _text(expr)
    if _negative(expr):
        # an inverting gain: the combination is of its magnitude
        inner = arranged(-expr)
        if "||" not in inner:
            return plain
        bare = " || " in inner and not (inner.startswith("1/(")
                                        or inner.endswith(")"))
        return f"-({inner})" if bare else "-" + inner
    try:
        got = parallel_parts(expr)
        if got is not None:
            text = _combo(*got)
        else:
            # a sum over a monomial: one over a combination
            inv = parallel_parts(1 / expr)
            if inv is None:
                return plain
            common, branches = inv
            # 1/(C*(Ra || Rb)): the part every branch shares stays under
            # the bar beside the combination
            text = f"1/({_combo(common, branches)})"
    except (TypeError, ValueError, sp.PolynomialError, ZeroDivisionError):
        return plain
    return text if len(text) <= len(plain) + 2 else plain
