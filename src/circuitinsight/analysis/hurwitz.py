"""Stability as conditions on the kept symbols, and where it ends.

`hurwitz_conditions` turns the characteristic polynomial of a solved
loop into the Lienard-Chipart conditions: every coefficient positive,
and every other Hurwitz determinant from the highest down. With symbols
kept, each condition is an inequality a designer can read, pruned under
the same rule as every other approximation in the package: drop the
smallest terms at the operating point while the dropped part stays
within a budget of the condition's own value, measured on the sum and
not on the terms, so two large terms that nearly cancel are both kept.
Each condition prints as "positive terms > negative terms" with its
margin at the operating point; one with no negative term holds for any
positive values of its symbols, which is worth saying.

`stability_boundary` answers the numeric question along one parameter:
move one symbol, or a matched set together, over a range and report
where the closed loop changes verdict, from the certificate's roots of
D - N, refined by bisection, with the frequency of the root pair that
crosses the axis there.

Characteristic polynomial: in the stb convention of loop_gain, the
closed loop's poles are the roots of D - N (1 - T = (D - N)/D). For an
open-loop gain A in unity negative feedback they are the roots of
D + N. A Tian loop gain that is not in minimal form carries common
factors of N and D into D - N; their roots are closed-loop poles as
well, so the verdict is unchanged, but the polynomial is longer than it
needs to be.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from functools import reduce

import numpy as np
import sympy as sp

__all__ = ["HurwitzCondition", "HurwitzReport", "hurwitz_conditions",
           "StabilityBoundary", "stability_boundary"]

#: above this order the symbolic determinants grow too fast to be useful
MAX_ORDER = 10


@dataclass
class HurwitzCondition:
    name: str                   # "a2" (coefficient of s^2) or "D3"
    expr: sp.Expr               # the full condition, > 0 for stability
    kept: sp.Expr               # pruned under the budget
    lhs: sp.Expr                # positive terms of `kept`, common factor out
    rhs: sp.Expr                # minus its negative terms; 0 when none
    value: float                # full expr at the operating point
    dropped: float              # |full - kept| / |full| at the OP
    always: bool                # no negative term in the full expr

    @property
    def holds(self) -> bool:
        return self.value > 0

    @property
    def margin(self) -> float | None:
        """lhs/rhs at the operating point: 1.35 means 35 % to spare,
        below 1 the condition fails. None when rhs is 0."""
        return self._margin

    _margin: float | None = None

    def describe(self) -> str:
        from ..units import eng_expr_str

        if self.always:
            return (f"{self.name}: {eng_expr_str(self.lhs)} > 0, holds "
                    f"for any positive values")
        state = "holds" if self.holds else "FAILS"
        m = (f", lhs/rhs = {self._margin:.3g}"
             if self._margin is not None else "")
        drop = (f", {self.dropped:.1%} of the value dropped"
                if self.dropped > 0 else "")
        return (f"{self.name}: {eng_expr_str(self.lhs)} > "
                f"{eng_expr_str(self.rhs)}  ({state}{m}{drop})")


@dataclass
class HurwitzReport:
    order: int
    poly: list                          # descending coefficients
    conditions: list = field(default_factory=list)
    budget: float = 0.05
    subs: dict = field(default_factory=dict, repr=False)   # the operating point

    @property
    def stable(self) -> bool:
        return all(c.holds for c in self.conditions)

    @property
    def failing(self) -> list:
        return [c for c in self.conditions if not c.holds]

    def solve_for(self, name: str) -> str:
        """Each condition that holds `name` to the first power, solved for
        it, the direction of the inequality read from the operating point:
        f3*f4 > f1*f4 + f2*f3 as f4 > f2*f3/(f3 - f1), You et al.'s (10).
        The pruned form of each condition is solved,
        as it is printed."""
        from ..units import eng_expr_str

        lines = []
        for c in self.conditions:
            if c.always:
                continue
            # the printed form: positive terms against negative, the common
            # positive factor out, which the full condition still carries
            cond = sp.expand(c.lhs - c.rhs)
            x = next((v for v in cond.free_symbols if str(v) == name), None)
            if x is None:
                continue
            num, den = sp.fraction(sp.together(cond))
            try:
                P = sp.Poly(sp.expand(num), x)
            except sp.PolynomialError:
                lines.append(f"{c.name}: not a polynomial in {name}")
                continue
            sign_d = 1.0 if den == 1 else float(sp.N(den.xreplace(self.subs)))
            flip = 1 if sign_d > 0 else -1
            try:
                now = float(sp.N(x.xreplace(self.subs)))
            except (TypeError, ValueError):
                now = None
            if P.degree() == 1:
                a, b = P.all_coeffs()
                av = float(sp.N(a.xreplace(self.subs))) * flip
                bound = sp.factor(sp.cancel(-b / a))
                n_, d_ = sp.fraction(bound)
                if n_.could_extract_minus_sign() and len(sp.Add.make_args(sp.expand(d_))) > 1:
                    # -a/(b - c) as a/(c - b), as a hand analysis writes it
                    bound = sp.Mul(sp.factor(-n_), sp.Pow(sp.factor(sp.expand(-d_)), -1))
                rel = ">" if av > 0 else "<"
                try:
                    at = float(sp.N(bound.xreplace(self.subs)))
                    state = (f"  ({name} = {now:.4g}, the bound {at:.4g})"
                             if now is not None else "")
                except (TypeError, ValueError):
                    state = ""
                lines.append(f"{c.name}: {name} {rel} {eng_expr_str(bound)}{state}")
            elif P.degree() == 2:
                # a x^2 + b x + c > 0: outside the roots when a > 0, between
                # them when a < 0; the roots at the operating point say which
                # side the circuit is on
                a, b, c0 = P.all_coeffs()
                av = float(sp.N(a.xreplace(self.subs))) * flip
                disc = b ** 2 - 4 * a * c0
                r1 = (-b - sp.sqrt(disc)) / (2 * a)
                r2 = (-b + sp.sqrt(disc)) / (2 * a)
                try:
                    v1 = complex(sp.N(r1.xreplace(self.subs)))
                    v2 = complex(sp.N(r2.xreplace(self.subs)))
                except (TypeError, ValueError):
                    lines.append(f"{c.name}: of degree 2 in {name}, not solved")
                    continue
                if abs(v1.imag) > 1e-9 * abs(v1) or abs(v2.imag) > 1e-9 * abs(v2):
                    always = "holds" if av > 0 else "fails"
                    lines.append(f"{c.name}: of degree 2 in {name} with no real root: "
                                 f"it {always} for any {name}")
                    continue
                lo, hi = sorted([(v1.real, r1), (v2.real, r2)], key=lambda q: q[0])
                where = (f"{name} > {eng_expr_str(hi[1])} or {name} < {eng_expr_str(lo[1])}"
                         if av > 0 else
                         f"{eng_expr_str(lo[1])} < {name} < {eng_expr_str(hi[1])}")
                state = (f"  ({name} = {now:.4g}; the roots {lo[0]:.4g} and {hi[0]:.4g})"
                         if now is not None else "")
                lines.append(f"{c.name}: {where}{state}")
            else:
                lines.append(f"{c.name}: of degree {P.degree()} in {name}, not solved")
        if not lines:
            return f"no condition holds {name}"
        return "\n".join(lines)

    def describe(self) -> str:
        head = (f"Lienard-Chipart conditions, order {self.order}: "
                f"{'stable' if self.stable else 'UNSTABLE'} at the "
                f"operating point")
        return "\n".join([head] + ["  " + c.describe()
                                   for c in self.conditions])


def _char_poly(tf, feedback: str) -> list:
    """Descending coefficients of the characteristic polynomial."""
    num, den = tf.num_den
    n = [sp.sympify(c) for c in num.all_coeffs()]
    d = [sp.sympify(c) for c in den.all_coeffs()]
    w = max(len(n), len(d))
    n = [sp.Integer(0)] * (w - len(n)) + n
    d = [sp.Integer(0)] * (w - len(d)) + d
    if feedback == "loop":
        p = [a - b for a, b in zip(d, n)]
    elif feedback == "unity":
        p = [a + b for a, b in zip(d, n)]
    else:
        raise ValueError("feedback must be 'loop' (a loop gain T in the "
                         "stb convention) or 'unity' (an open-loop gain "
                         "in unity negative feedback)")
    p = [sp.expand(c) for c in p]
    while p and p[0] == 0:
        p.pop(0)
    return p


def hurwitz_cost(tf, feedback: str = "loop") -> tuple[float, int]:
    """(cost, largest) for the Lienard-Chipart conditions of tf: cost is
    the product of the term counts of the n - 1 largest coefficients of
    the characteristic polynomial, the size of the largest Hurwitz
    determinant before it cancels, and largest the term count of the
    largest coefficient. On the Miller bench the conditions took 0.6 s
    at a cost of 540, 5.4 s at 2.7e4, 28 s at 2.5e5 and 83 s at 1.2e6,
    while the loop gain itself solved in under a second."""
    p = _char_poly(tf, feedback)
    counts = sorted((len(sp.Add.make_args(c)) for c in p), reverse=True)
    k = max(len(p) - 2, 1)
    cost = 1.0
    for c in counts[:k]:
        cost *= c
    return cost, (counts[0] if counts else 0)


def _num(e, subs) -> sp.Float:
    """The value at the operating point as a 30-digit sympy Float, not a
    Python float: Hurwitz determinants of unscaled coefficients pass
    1e308 (a two-stage OTA's D4 reaches about 1e350), where a float
    turns every comparison and ratio into inf or nan."""
    return sp.N(sp.sympify(e).xreplace(subs), 30)


def _tidy(lhs, rhs):
    """The two sides as they print. Small integer coefficients stay exact
    (an NMC's Cm1 GL > CL G1 + Cm1 G1 + Cm1 G2). Otherwise both sides
    are divided by the same power of ten, bringing the largest
    coefficient to order one, and shown as floats: unscaled MNA
    coefficients run past 1e308, which no float can print, and exact
    quotients print as 70-digit fractions. Dividing both sides by one
    positive number leaves the inequality unchanged."""
    terms = [t for side in (lhs, rhs) for t in sp.Add.make_args(side)
             if t != 0]
    coeffs = [abs(t.as_coeff_Mul()[0]) for t in terms]
    if not coeffs or all(c.is_Integer and c < 10 ** 6 for c in coeffs):
        return lhs, rhs
    k = int(sp.floor(sp.log(max(coeffs), 10)))
    scale = sp.Integer(10) ** (-k)
    return (sp.N(sp.expand(lhs * scale), 4),
            sp.N(sp.expand(rhs * scale), 4))


#: when the value is settled by one sign alone, the other side is shown
#: by its largest monomials: this many at most, or until this share of
#: that side is in
_OTHER_SIDE_MAX = 4
_OTHER_SIDE_SHARE = 0.8


def _prune(expr, subs, budget):
    """(kept, dropped_fraction): keep the largest monomials at the OP
    until what is left out is within `budget` of the full value.

    A condition is an inequality between its positive and its negative
    monomials. Far from the boundary one sign carries the value alone,
    and the budget would keep that sign only: a condition that holds
    would print as "... > 0" and one that fails as "0 > ...", neither
    saying what would have to change. The other side is therefore put
    back by its largest monomials."""
    terms = list(sp.Add.make_args(sp.expand(expr)))
    vals = [_num(t, subs) for t in terms]
    total = sum(vals)
    if total == 0:
        return sp.Add(*terms), 0.0
    order = sorted(range(len(terms)), key=lambda i: -abs(vals[i]))
    kept, ksum = [], 0.0
    for i in order:
        if kept and abs(total - ksum) <= budget * abs(total):
            break
        kept.append(i)
        ksum += vals[i]
    sign = 1 if vals[kept[0]] > 0 else -1
    if all((vals[i] > 0) == (sign > 0) for i in kept):
        other = [i for i in order if vals[i] != 0
                 and (vals[i] > 0) != (sign > 0)]
        side = sum(abs(vals[i]) for i in other)
        got = 0.0
        for i in other[:_OTHER_SIDE_MAX]:
            kept.append(i)
            ksum += vals[i]
            got += abs(vals[i])
            if got >= _OTHER_SIDE_SHARE * side:
                break
    return (sp.Add(*[terms[i] for i in kept]),
            float(abs(total - ksum) / abs(total)))


def _sides(kept, subs):
    """(lhs, rhs, margin): positive and negated negative monomials at the
    OP, with the positive common factor of all of them divided out."""
    terms = list(sp.Add.make_args(kept))
    if len(terms) > 1:
        g = reduce(sp.gcd, terms)
        c, _ = g.as_coeff_Mul()
        if c < 0:
            g = -g
        if g != 0 and g != 1:
            terms = [sp.cancel(t / g) for t in terms]
    elif terms and terms[0] != 0:
        # one monomial: its numeric coefficient says nothing about sign
        # beyond its own, which the side it lands on already records
        c, rest = terms[0].as_coeff_Mul()
        if c.is_number and c != 0 and rest != 1:
            terms = [rest if c > 0 else -rest]
    pos = [t for t in terms if _num(t, subs) > 0]
    neg = [-t for t in terms if _num(t, subs) < 0]
    lhs, rhs = sp.Add(*pos), sp.Add(*neg)
    margin = None
    if neg:
        r = _num(rhs, subs)
        margin = float(_num(lhs, subs) / r) if r else None
    return lhs, rhs, margin


def _always_positive(expr) -> bool:
    """Every monomial has a positive numeric coefficient: with positive
    symbols the expression cannot reach zero."""
    for t in sp.Add.make_args(sp.expand(expr)):
        c, _ = t.as_coeff_Mul()
        if not (c.is_number and c > 0):
            return False
    return True


def hurwitz_conditions(tf, *, feedback: str = "loop",
                       budget: float = 0.05) -> HurwitzReport:
    """The Lienard-Chipart stability conditions of a solved loop, as
    inequalities on its kept symbols. `feedback` is 'loop' for a loop
    gain in the stb convention (closed-loop poles: roots of D - N) or
    'unity' for an open-loop gain in unity negative feedback (D + N).
    `budget` is the relative error each pruned condition may carry at
    the operating point. Symbols are assumed positive, as element
    values and transconductances are."""
    subs = tf._subs_map()
    p = _char_poly(tf, feedback)
    n = len(p) - 1
    if n < 1:
        raise ValueError("the characteristic polynomial has no roots")
    if n > MAX_ORDER:
        raise ValueError(
            f"order {n}: symbolic Hurwitz determinants grow too fast past "
            f"order {MAX_ORDER}; keep fewer reactances, or use "
            f"stability_boundary along one parameter")
    if _num(p[0], subs) < 0:
        p = [-c for c in p]

    def cond(name, expr):
        val = _num(expr, subs)
        kept, dropped = _prune(expr, subs, budget)
        # the printed sides at order one: the same inequality, finite
        # coefficients (value itself may be inf as a float, sign intact)
        lhs, rhs, margin = _sides(kept, subs)
        lhs, rhs = _tidy(lhs, rhs)
        c = HurwitzCondition(name=name, expr=expr, kept=kept, lhs=lhs,
                             rhs=rhs, value=float(val), dropped=dropped,
                             always=_always_positive(expr))
        c._margin = margin
        return c

    conds = [cond(f"a{n - i}", c) for i, c in enumerate(p)]
    # Lienard-Chipart: with every coefficient positive, the determinants
    # D_{n-1}, D_{n-3}, ... decide
    def a(k):
        return p[k] if 0 <= k <= n else sp.Integer(0)

    H = sp.Matrix(n, n, lambda i, j: a(2 * j - i + 1))
    for k in range(n - 1, 1, -2):
        det = sp.expand(H[:k, :k].det(method="berkowitz"))
        conds.append(cond(f"D{k}", det))
    return HurwitzReport(order=n, poly=p, conditions=conds, budget=budget, subs=subs)


# ---------------------------------------------------------- boundary ---

@dataclass
class StabilityBoundary:
    symbols: tuple
    grid: np.ndarray                    # the values scanned
    rhp: np.ndarray                     # closed-loop RHP count at each
    crossings: list = field(default_factory=list)
    # [{"value", "f_hz", "kind": "pair"|"real", "stable_side": "above"|"below"}]

    def describe(self) -> str:
        from ..units import eng

        who = " = ".join(self.symbols)
        lo, hi = self.grid[0], self.grid[-1]
        if not self.crossings:
            v = "stable" if self.rhp[0] == 0 else "unstable"
            return (f"{who}: {v} over the whole range {eng(lo)} to "
                    f"{eng(hi)}")
        out = [f"{who} from {eng(lo)} to {eng(hi)}:"]
        for c in self.crossings:
            how = (f"a pair crosses the imaginary axis at "
                   f"{eng(c['f_hz'], 'Hz')}" if c["kind"] == "pair"
                   else "a real root crosses the origin")
            out.append(f"  boundary at {eng(c['value'])}: {how}; stable "
                       f"{c['stable_side']} it" if c["stable_side"] else
                       f"  boundary at {eng(c['value'])}: {how}; the RHP "
                       f"count changes from {c['rhp_below']} to "
                       f"{c['rhp_above']}")
        return "\n".join(out)


def stability_boundary(tf, symbols, lo: float, hi: float, *,
                       feedback: str = "loop", n_grid: int = 41,
                       rtol: float = 1e-4) -> StabilityBoundary:
    """Where the closed loop changes verdict as `symbols` (one name, or a
    matched set moved together) go from `lo` to `hi`. Each value is
    judged by the stability certificate, the roots of D - N; changes
    between grid points are bisected on a log scale to `rtol`. The
    symbols must be kept in `tf`. `feedback` as for hurwitz_conditions."""
    from .stability import _closed_loop_roots, stability_certificate

    if isinstance(symbols, str):
        symbols = (symbols,)
    symbols = tuple(symbols)
    # tf.symbols names every element; the kept ones are those left in
    # the expression, the rest are exact numbers there
    from ..engine.mna import tf_free_symbols

    free = tf_free_symbols(tf)
    missing = [s for s in symbols
               if s not in tf.symbols or tf.symbols[s] not in free]
    if missing:
        raise ValueError(f"not kept in this solve: {missing}; solve with "
                         f"them in keep")
    if feedback == "unity":
        tf = dataclasses.replace(tf, expr=-tf.expr)
    elif feedback != "loop":
        raise ValueError("feedback must be 'loop' or 'unity'")

    def at(x):
        return dataclasses.replace(
            tf, values={**tf.values, **{s: float(x) for s in symbols}})

    def z(x) -> int:
        return int(stability_certificate(at(x))["closed_loop_rhp"])

    grid = np.geomspace(lo, hi, n_grid)
    counts = np.array([z(x) for x in grid])
    crossings = []
    for k in np.where(np.diff(counts) != 0)[0]:
        a, b = grid[k], grid[k + 1]
        za, zb = counts[k], counts[k + 1]
        while b / a - 1.0 > rtol:
            m = float(np.sqrt(a * b))
            if z(m) == za:
                a = m
            else:
                b = m
        x0 = float(np.sqrt(a * b))
        # the root on the axis: the closed-loop root nearest to it, read
        # on the unstable side of the boundary
        side = b if zb > za else a
        t = at(side)
        ex = t._exact_coeffs
        if ex is not None:
            raw_n, raw_d = ex
        else:
            n_, d_ = t.num_den
            raw_n, raw_d = n_.all_coeffs(), d_.all_coeffs()
        roots = _closed_loop_roots(t, raw_n, raw_d)
        r = roots[np.argmin(np.abs(roots.real) / np.maximum(np.abs(roots),
                                                             1e-300))]
        pair = abs(r.imag) > 1e-6 * abs(r)
        stable_side = ("above" if zb == 0 else "below" if za == 0
                       else None)
        crossings.append({"value": x0,
                          "f_hz": float(abs(r.imag) / (2 * np.pi))
                          if pair else 0.0,
                          "kind": "pair" if pair else "real",
                          "stable_side": stable_side,
                          "rhp_below": int(za), "rhp_above": int(zb)})
    return StabilityBoundary(symbols=symbols, grid=grid, rhp=counts,
                             crossings=crossings)
