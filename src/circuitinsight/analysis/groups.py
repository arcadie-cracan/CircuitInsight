"""Groups that recur, found and named.

A hand analysis names what recurs: the total capacitance of a node, C_1 +
C_m, a stage gain, A_2h = (g_m2 + g_ma) R_a (Peng and Sansen 2004), and
writes it once. The tool's coefficients carry such a group as terms that
share a cofactor, C_a g_m3 R_2 R_a (g_m2 + g_ma), in sum after sum.

recurring_groups() finds them: in every coefficient of the numerator and
the denominator, the terms that differ in one symbol only are gathered,
and a sum of those symbols that turns up again and again is a group. It
reports how often, and the factor that comes with it every time.

name() writes a formula with groups put in under their names; the
designer form uses it through TemplateForm.named(), for display: the
expressions themselves are not changed.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import sympy as sp


@dataclass
class Group:
    inner: sp.Expr                 # the sum of symbols, Gm2 + Gma
    count: int                     # the sums of the function it turns up in
    always: sp.Expr                # the monomial it comes with every time

    def describe(self) -> str:
        with_ = "" if self.always == 1 else f", always with {self.always}"
        return f"{self.inner}: {self.count} times{with_}"


def _monomial(t):
    c, rest = t.as_coeff_Mul()
    pw = {}
    for f in sp.Mul.make_args(rest):
        b, e = f.as_base_exp()
        if not b.is_Symbol or not e.is_Integer:
            return None
        pw[b] = pw.get(b, 0) + int(e)
    return c, pw


def _buckets(A, skip):
    """The terms of the sum A gathered by their cofactor: {(number,
    cofactor powers): [the one symbol each term has beyond it]}."""
    terms = [_monomial(t) for t in sp.Add.make_args(A)]
    if any(t is None for t in terms) or len(terms) < 2:
        return {}
    out = defaultdict(list)
    for c, pw in terms:
        for x, e in pw.items():
            if e != 1 or x in skip:
                continue
            cof = dict(pw)
            del cof[x]
            out[(c, tuple(sorted(cof.items(), key=lambda kv: str(kv[0]))))].append(x)
    return out


def recurring_groups(tf, *, top: int = 8, min_count: int = 2) -> list[Group]:
    """The sums of symbols that recur in the function's coefficients, the
    most frequent first, each with the monomial that always comes with it."""
    n, d = tf.num_den
    seen = defaultdict(list)
    for A in list(n.all_coeffs()) + list(d.all_coeffs()):
        A = sp.expand(A)
        for (_c, cof), xs in _buckets(A, {tf.s}).items():
            if len(set(xs)) >= 2:
                seen[sp.Add(*sorted(set(xs), key=str))].append(dict(cof))
    out = []
    for inner, cofs in seen.items():
        if len(cofs) < min_count:
            continue
        common = dict(cofs[0])
        for c in cofs[1:]:
            common = {k: min(v, c[k]) for k, v in common.items() if k in c}
        out.append(Group(inner, len(cofs), sp.Mul(*[k ** v for k, v in common.items()])))
    out.sort(key=lambda g: (-g.count, -len(g.inner.args), str(g.inner)))
    return out[:top]


def name(expr: sp.Expr, names: dict) -> sp.Expr:
    """`expr` with each group of `names` ({symbol: group}) put in where its
    terms stand together: a group (sum) * (monomial K) is put in for terms
    that carry the sum's symbols over a cofactor K divides."""
    if expr is None:
        return None
    parts = []
    for sym, group in names.items():
        g = sp.factor(group)
        inner = next((a for a in sp.Mul.make_args(g) if isinstance(a, sp.Add)), None)
        if inner is None:
            continue
        k = sp.cancel(g / inner)
        parts.append((sym, inner, k))
    if not parts:
        return expr

    def rewrite(A):
        A = sp.expand(A)
        for sym, inner, k in parts:
            xs = set(inner.args)
            if not all(x.is_Symbol for x in xs):
                continue
            changed = True
            while changed:
                changed = False
                for (c, cof), got in _buckets(A, set()).items():
                    if not xs <= set(got):
                        continue
                    m = c * sp.Mul(*[b ** e for b, e in cof])
                    q = sp.cancel(m / k)
                    if sp.fraction(q)[1] != 1:
                        continue
                    A = sp.expand(A - m * inner) + q * sym
                    changed = True
                    break
        return A

    def product(e):
        """A product with the group's sum among its factors and K in the
        rest: the sum and K go, the name comes in."""
        powers = e.as_powers_dict()
        for sym, inner, k in parts:
            p = powers.get(inner, 0)
            if not p or not p.is_Integer:
                continue
            rest = sp.powsimp(e / (inner * k) ** p)
            # K^p must divide what is left: each of K's symbols stays on the
            # side of the line it was on, or goes
            have = rest.as_powers_dict()
            if all(have.get(x, 0) == 0 or (have[x] > 0) == (p > 0) for x in k.free_symbols):
                return sym ** p * rest
        return e

    def walk(e):
        if isinstance(e, sp.Add):
            return rewrite(sp.Add(*[walk(a) for a in e.args]))
        if isinstance(e, sp.Mul):
            return product(sp.Mul(*[walk(a) for a in e.args]))
        if e.args:
            return e.func(*[walk(a) for a in e.args])
        return e

    return walk(sp.factor(expr))
