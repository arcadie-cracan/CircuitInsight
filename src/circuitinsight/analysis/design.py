"""Design equations from the formulas of a solved transfer function.

The analysis side of a hand derivation ends with a gain, a GBW and a
formula per root; `analysis.template` prints those. The design side
turns them round: an element is chosen so that a coefficient vanishes,
a zero meets a pole, a pair has a given damping, a pole sits at a given
multiple of the GBW, or the closed loop is a Butterworth response. Each
of these is one short equation in formulas the tool already holds, and
this module solves it for the element named.

Three parts:

- `constrain(tf, relations)`: relations between symbols, such as
  R_C = 1/g_m2 or g_m3 = K g_m2, substituted into the function. A design
  equation is usually written under such relations, and its result is
  one.
- the design moves: `null_coefficient`, `match_roots`,
  `match_numerator`, `set_damping`, `place_pole`, `for_phase_margin`,
  `butterworth`. Each returns a `Design`: the element as a formula,
  pruned within a budget like every formula of the template, its value
  beside the value the element has now, and a check that states what
  the exact function does with that value.
- `phase_margin(tf)`: the margin as a formula, 90 degrees less one
  arctangent per root with the crossover taken at the GBW, beside the
  exact margin.

Nothing here changes the transfer function it is given.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import numpy as np
import sympy as sp

from ..engine.mna import MnaError, TransferFunction
from .arrange import arranged
from .simplify import _tidy
from .template import (RootFormula, TemplateForm, _drop_unit_floats,
                       _prune_ratio, _terms, template_form)

__all__ = ["Design", "DesignValue", "MarginFormula", "constrain",
           "null_coefficient", "match_roots", "match_numerator",
           "set_damping", "place_pole", "for_phase_margin", "butterworth",
           "phase_margin", "exact_margin"]


_FUNCTIONS = {"sqrt", "pi"}     # the only names a relation may use that are not symbols


# ---- relations between symbols

def _symbol(tf: TransferFunction, name) -> sp.Symbol:
    if isinstance(name, sp.Symbol):
        return name
    if name not in tf.symbols:
        raise ValueError(f"no symbol named {name!r}; the function has "
                         f"{', '.join(sorted(tf.symbols)) or 'none'}")
    return tf.symbols[name]


def _parse(text, tf: TransferFunction, new: dict) -> sp.Expr:
    """An expression in the function's symbol names; a name it does not
    have becomes a parameter, kept in `new`."""
    if isinstance(text, sp.Expr):
        return text
    if isinstance(text, (int, float)):
        return sp.sympify(text)
    local = dict(tf.symbols)
    local.update(new)
    # every other name is a parameter, whatever sympy would read it as:
    # gamma, beta and zeta are functions there
    for name in re.findall(r"[A-Za-z_][A-Za-z_0-9]*", str(text)):
        if name not in local and name not in _FUNCTIONS:
            new[name] = local[name] = sp.Symbol(name, positive=True)
    return sp.sympify(str(text), locals=local)


def constrain(tf: TransferFunction, relations: dict,
              values: dict | None = None) -> TransferFunction:
    """The function with relations between its symbols put in.

    `relations` maps a symbol name to an expression in the other names:
    {"Rc": "1/Gm2"}, {"Gm3": "Gm2"}, {"Gm3a": "K*Gm3b"}. A name the
    function does not have, K here, is a new parameter. Its value comes
    from `values`, or, when it is the only new name in its relation, from
    the values the symbols have now, so that the numbers do not move.

    A relation without a parameter does move the numbers when the values
    disagree with it: the result is evaluated with the symbols that are
    left. `result.relations` lists what each relation did."""
    new: dict[str, sp.Symbol] = {}
    subs, notes = {}, []
    vals = dict(tf.values)
    given = dict(values or {})
    num = tf._subs_map()
    for name, text in relations.items():
        sym = _symbol(tf, name)
        before = set(new)
        expr = _parse(text, tf, new)
        if sym in expr.free_symbols:
            raise ValueError(f"the relation for {name} contains {name}")
        fresh = [n for n in new if n not in before]
        for n in fresh:
            if n in given:
                vals[n] = float(given[n])
            elif len(fresh) == 1 and str(sym) in tf.values:
                known = {x: v for x, v in num.items() if x is not sym}
                sol = sp.solve(sp.Eq(expr.xreplace(known), tf.values[str(sym)]),
                               new[n])
                real = [float(v) for v in sol if v.is_real]
                if not real:
                    raise ValueError(f"no real value of {n} gives {name} "
                                     f"its present value")
                vals[n] = min(real, key=lambda v: (v <= 0, abs(v)))
            else:
                raise ValueError(f"give a value for the parameter {n}")
        subs[sym] = expr
        full = {**num, **{new[n]: sp.Float(vals[n]) for n in new if n in vals}}
        try:
            now = float(sp.N(expr.xreplace(full)))
            was = tf.values.get(str(sym))
            notes.append(f"{name} = {sp.sstr(expr)}"
                         + (f": {was:.4g} -> {now:.4g}" if was is not None
                            and abs(now - was) > 1e-9 * abs(was) else ""))
        except (TypeError, ValueError):
            notes.append(f"{name} = {sp.sstr(expr)}")
    expr = tf.expr.xreplace(subs)
    if sp.count_ops(expr) < 20000:
        expr = sp.cancel(expr)
    gone = {str(x) for x in subs}
    symbols = {k: v for k, v in tf.symbols.items() if k not in gone}
    symbols.update(new)
    out = TransferFunction(expr=expr,
                           values={k: v for k, v in vals.items() if k not in gone},
                           symbols=symbols, s=tf.s)
    out.__dict__["relations"] = list(getattr(tf, "relations", [])) + notes
    return out


def in_terms(tf: TransferFunction, defs: dict) -> TransferFunction:
    """The function written in named quantities, {"f1": "Gm1/Cm1"}: each
    name is a new parameter with the value its definition has now, and
    one symbol of the definition is replaced by it -- a transconductance
    first, then a conductance or resistance, then any other -- one that
    the definition holds to the first power and no other definition has
    taken. A value (expression, symbol) names the symbol to replace. These
    are a paper's variables, in which its conditions are short: with the
    stage frequencies f_i = g_mi/C_mi a nested Gm-C amplifier reads as
    You et al.'s (4). See constrain()."""
    relations, taken = {}, set()
    for name, spec in defs.items():
        if name in tf.symbols:
            raise ValueError(f"{name} is already a symbol of the function")
        text, pick = (spec if isinstance(spec, tuple) else (spec, None))
        expr = _parse(text, tf, {})
        new = sp.Symbol(name, positive=True)
        order = sorted((x for x in expr.free_symbols if str(x) in tf.symbols
                        and str(x) not in taken),
                       key=lambda x: (0 if str(x).lower().startswith("gm") else
                                      1 if str(x)[:1] in "GR" else 2, str(x)))
        if pick is not None:
            order = [tf.symbols[pick]] if pick in tf.symbols else []
        done = False
        for x in order:
            num = sp.fraction(sp.together(new - expr))[0]
            try:
                deg = sp.Poly(num, x).degree()
            except sp.PolynomialError:
                continue
            if deg != 1:
                continue
            sol = sp.solve(sp.Eq(new, expr), x)
            if len(sol) != 1:
                continue
            relations[str(x)] = sp.sstr(sol[0])
            taken.add(str(x))
            done = True
            break
        if not done:
            raise ValueError(f"{name}: no symbol of {text} can be replaced by it")
    return constrain(tf, relations)


_FULL_TEXT = 120         # characters: a full solution this short is printed too
_INFINITE_HZ = 1e15      # a root above this has left: it is rounding


# ---- the result of a design move

@dataclass
class DesignValue:
    """One element as a formula, and what it comes to."""
    name: str
    expr: sp.Expr                 # pruned within the budget
    exact: sp.Expr                # as solved
    value: float
    now: float | None             # the element's value in the function given
    displacement: float = 0.0     # |pruned/exact - 1| at the operating point

    def describe(self) -> str:
        from ..units import eng, eng_expr_str

        text = f"{self.name} = {arranged(self.expr)} = {eng(self.value, sig=4)}"
        if self.now is not None:
            text += f" (now {eng(self.now, sig=4)})"
        if self.displacement > 5e-4:
            text += f" [{self.displacement * 100:.2g}% off the full solution"
            full = eng_expr_str(_clean(sp.factor(self.exact)))
            text += f": {full}]" if len(full) <= _FULL_TEXT else "]"
        return text


@dataclass
class Design:
    """What was asked, the element or elements that do it, and what the
    exact function does once they have those values."""
    what: str
    values: list[DesignValue] = field(default_factory=list)
    check: str = ""
    tf: TransferFunction | None = None   # the function with the values put in
    alternatives: list[list[DesignValue]] = field(default_factory=list)

    @property
    def expr(self) -> sp.Expr:
        return self.values[0].expr

    @property
    def value(self) -> float:
        return self.values[0].value

    def limit(self, small=(), large=()) -> "Design":
        """The solution as the named symbols go to zero (`small`) or to
        infinity (`large`): the short design equation a paper prints, such
        as C_m = 2 g_m1 C_L/(A_v2 g_mL) once the parasitics are taken small,
        with what it costs against the full solution at the operating
        point (Fan et al. 2005)."""
        if not small and not large:
            raise ValueError("name at least one small or large symbol")
        subs = self.tf._subs_map() if self.tf is not None else {}
        names = {str(x): x for v in self.values for x in v.exact.free_symbols}
        rows, costs = [], []
        for v in self.values:
            e = v.exact
            for n, to in [(n, 0) for n in small] + [(n, sp.oo) for n in large]:
                x = names.get(n)
                if x is None or x not in e.free_symbols:
                    continue
                e = sp.limit(e, x, to)
            if e.is_zero or e.has(sp.oo, sp.zoo, sp.nan):
                raise MnaError(f"design: {v.name} has no finite limit there")
            # |x| of an element that is positive at the operating point is x:
            # a square root's sqrt(x^2) leaves it behind
            e = e.replace(lambda q: isinstance(q, sp.Abs)
                          and _num(q.args[0], subs).real > 0,
                          lambda q: q.args[0])
            e = _clean(sp.factor(sp.simplify(e)))
            got = _num(e, subs).real
            rows.append(DesignValue(v.name, e, e, float(got), v.now, 0.0))
            cost = abs(got / v.value - 1) if v.value else 0.0
            costs.append(f"{v.name} = {got:.4g} is {cost * 100:.2g}% from the full "
                         f"solution's {v.value:.4g}")
        held = ", ".join([f"{n} small" for n in small] + [f"{n} large" for n in large])
        return Design(what=f"{self.what}, with {held}", values=rows, check="; ".join(costs),
                      tf=self.tf, alternatives=[])

    def describe(self) -> str:
        lines = [self.what + ":"] + ["  " + v.describe() for v in self.values]
        if self.check:
            lines.append("  " + self.check)
        if self.alternatives:
            lines.append(f"  ({len(self.alternatives)} other solution(s) not "
                         f"taken: negative, complex or further from the "
                         f"present values)")
        return "\n".join(lines)


def _num(e, subs) -> complex:
    return complex(sp.N(sp.sympify(e).xreplace(subs), 30))


def _clean(expr: sp.Expr) -> sp.Expr:
    """Numbers as a reader writes them: a float within rounding of an
    integer is that integer, any other keeps four digits; a ratio whose
    numerator starts with a minus sign has it moved to the denominator,
    -2/(a - b) as 2/(b - a)."""
    rep = {}
    for x in expr.atoms(sp.Float):
        v = float(x)
        if v != 0 and abs(v - round(v)) < 5e-5 * abs(v):
            rep[x] = sp.Integer(round(v))
        else:
            rep[x] = sp.Float(float(f"{v:.4g}"))
    expr = expr.xreplace(rep)
    n, d = sp.fraction(sp.together(expr))
    if n.could_extract_minus_sign() and len(_terms(d)) > 1:
        expr = sp.Mul(sp.factor(-n), sp.Pow(sp.factor(sp.expand(-d)), -1))
    return expr


def _prune(sol: sp.Expr, subs: dict, budget: float) -> tuple[sp.Expr, float]:
    """A solution pruned like a root formula: smallest terms first while
    its value stays within the budget. One that is not a ratio of
    polynomials in plain symbols is returned as solved."""
    exact = _num(sol, subs)
    if exact == 0 or sol.has(sp.Pow) and any(
            not p.exp.is_Integer for p in sol.atoms(sp.Pow)):
        return _clean(sp.simplify(sol)), 0.0
    n, d = sp.fraction(sp.together(sol))
    sign = -1 if exact.real < 0 else 1
    expr, disp = _prune_ratio(sign * n, d, subs, complex(abs(exact)), budget)
    if expr is None:
        return _clean(sp.factor(sol)), 0.0
    return _clean(sign * _drop_unit_floats(_tidy(sp.factor(expr)))), float(disp)


def _with(tf: TransferFunction, values: dict) -> TransferFunction:
    return TransferFunction(expr=tf.expr, values={**tf.values, **values},
                            symbols=dict(tf.symbols), s=tf.s)


def _solutions(eqs, unknowns, tf, budget):
    """Solve, keep the real positive solutions, nearest the present values
    first. Returns a list of lists of DesignValue."""
    subs_all = tf._subs_map()
    known = {x: v for x, v in subs_all.items() if x not in unknowns}
    try:
        sols = sp.solve(eqs, unknowns, dict=True)
    except NotImplementedError as ex:
        raise MnaError(f"design: no closed-form solution ({ex})") from None
    out = []
    for sol in sols:
        if set(sol) != set(unknowns):
            continue
        row, ok, dist = [], True, 0.0
        for x in unknowns:
            try:
                v = _num(sol[x], known)
            except (TypeError, ValueError):
                ok = False
                break
            if abs(v.imag) > 1e-9 * abs(v) or v.real <= 0:
                ok = False
                break
            now = tf.values.get(str(x))
            expr, disp = _prune(sol[x], known, budget)
            row.append(DesignValue(str(x), expr, sol[x], float(v.real), now, disp))
            if now:
                dist += abs(math.log(v.real / now))
        if ok:
            out.append((dist, row))
    out.sort(key=lambda t: t[0])
    return [row for _, row in out]


def _finish(what, rows, tf, check) -> Design:
    if not rows:
        raise MnaError(f"design: {what} has no real positive solution")
    new = _with(tf, {v.name: v.value for v in rows[0]})
    return Design(what=what, values=rows[0], check=check(new), tf=new,
                  alternatives=rows[1:])


def _line(form: TemplateForm, which: str) -> RootFormula:
    kind, _, idx = which.partition(" ")
    lines = form.poles if kind == "pole" else form.zeros if kind == "zero" else None
    if lines is None or not idx.isdigit():
        raise ValueError(f"{which!r}: name a root as 'pole 1' or 'zero 0'")
    for g in lines:
        if g.index == int(idx):
            if g.expr is None or g.cluster is not None or g.long_terms is not None:
                raise MnaError(f"design: {which} has no formula to work with")
            return g
    raise ValueError(f"there is no {which}")


def _solving_form(g: RootFormula) -> tuple[sp.Expr, str]:
    """The formula a design move solves with, and how to say so: a root
    of a quadratic far from its partner by its split form, c/b or b, as
    the designer form prints it and a hand design writes it, rather than
    -b/2 -+ sqrt(b^2/4 - c), which the solve carries into a square
    root."""
    if g.split_expr is not None:
        part = "c/b" if g.split_expr != g.quad_b and g.split_expr != -g.quad_b else "b"
        return g.split_expr, (f", by its split form {part} "
                              f"({g.split_displacement * 100:.2g}% off)")
    return g.expr, ""


# ---- the design moves

def null_coefficient(tf: TransferFunction, unknown: str, power: int,
                     side: str = "num", *, budget: float = 0.05) -> Design:
    """The element that makes one coefficient of the numerator, or of the
    denominator, zero: the nulling resistor that removes a zero."""
    x = _symbol(tf, unknown)
    poly = tf.num_den[0 if side == "num" else 1]
    coeffs = list(reversed(poly.all_coeffs()))
    if not 0 <= power < len(coeffs) or coeffs[power] == 0:
        raise ValueError(f"the {side} has no s^{power} term")
    c = coeffs[power]
    if x not in c.free_symbols:
        raise ValueError(f"the s^{power} coefficient does not contain {unknown}")
    rows = _solutions([c], [x], tf, budget)
    before = abs(_num(c, tf._subs_map()))
    subs = tf._subs_map()

    def check(new):
        scale = sum(abs(_num(t, subs)) for t in _terms(c)) or 1.0
        left = abs(_num(c, new._subs_map())) / scale
        zs = sorted(abs(z) for z in (new.zeros() if side == "num" else new.poles())
                    if abs(z) < _INFINITE_HZ)
        gone = ("vanishes" if left < 1e-9 else
                f"is {left:.1g} of the sum of its terms")
        return (f"with it the coefficient {gone} (now {before / scale:.2g} of "
                f"that sum); the {'zeros' if side == 'num' else 'poles'} left "
                f"are at {', '.join(_hz(z) for z in zs[:4]) or 'none'}")

    name = "numerator" if side == "num" else "denominator"
    return _finish(f"the s^{power} coefficient of the {name} is zero", rows, tf, check)


def _hz(f) -> str:
    from ..units import eng

    return eng(float(abs(f)), "Hz")


def match_roots(tf: TransferFunction, a: str, b: str, unknown: str, *,
                form: TemplateForm | None = None, budget: float = 0.05) -> Design:
    """The element that puts one root on another, by their formulas:
    `match_roots(H, "zero 0", "pole 1", "Rc")`."""
    form = form or template_form(tf, budget=budget)
    ga, gb = _line(form, a), _line(form, b)
    for name, g in ((a, ga), (b, gb)):
        if g.damping is not None:
            raise MnaError(
                f"design: {name} is a complex pair (zeta {g.damping:.3g}), and "
                f"putting one root on it matches its natural frequency only: "
                f"a pair is cancelled by a pair, with its damping as well -- "
                f"match_numerator does that, or set_damping above 1 first "
                f"makes the pair two real roots")
    x = _symbol(tf, unknown)
    ea, how_a = _solving_form(ga)
    eb, how_b = _solving_form(gb)
    if x not in (ea - eb).free_symbols:
        raise ValueError(f"neither formula contains {unknown}")
    rows = _solutions([ea - eb], [x], tf, budget)

    def check(new):
        ra = new.poles() if ga.kind == "pole" else new.zeros()
        rb = new.poles() if gb.kind == "pole" else new.zeros()
        best = min(((abs(p - q) / abs(q), p, q) for p in ra for q in rb
                    if abs(q) > 0), default=None)
        if best is None:
            return ""
        return (f"with it the exact {ga.kind} at {_hz(best[1])} and {gb.kind} "
                f"at {_hz(best[2])} are {best[0] * 100:.2g}% apart")

    return _finish(f"{a}{how_a} on {b}{how_b}", rows, tf, check)


def match_numerator(tf: TransferFunction, unknowns, *, budget: float = 0.05) -> Design:
    """The elements that make the numerator equal to the denominator's
    factor of the same degree, power by power: a cancellation of every
    zero at once. The function must be in the form where that factor
    stands alone, which is the limit of large output resistances:
    `match_numerator(H.leading(large=[...], limit=True), ["Rv", "Rc"])`."""
    xs = [_symbol(tf, u) for u in unknowns]
    num, den = tf.num_den
    b = [c for c in reversed(num.all_coeffs())]
    a = [c for c in reversed(den.all_coeffs())]
    b = b[next(i for i, c in enumerate(b) if c != 0):]
    a = a[next(i for i, c in enumerate(a) if c != 0):]
    if len(a) != len(b) or len(b) < 2:
        raise MnaError(
            "design: the numerator and the denominator's factor differ in "
            "degree; take the limit first, H.leading(large=[...], limit=True), "
            "so that the dominant pole is a pole at the origin")
    eqs = [sp.together(b[k] / b[0] - a[k] / a[0]) for k in range(1, len(b))]
    eqs = [sp.fraction(e)[0] for e in eqs]
    if len(eqs) != len(xs):
        raise ValueError(f"{len(eqs)} coefficients to match need {len(eqs)} "
                         f"unknowns, {len(xs)} given")
    rows = _solutions(eqs, xs, tf, budget)

    def check(new):
        done = constrain(tf, {v.name: v.exact for v in rows[0]})
        text = sp.sstr(sp.factor(done.expr))
        ps = [p for p in sorted(new.poles(), key=abs) if abs(p) > 0]
        zs = [z for z in sorted(new.zeros(), key=abs) if abs(z) > 0]
        return ("with them the function is "
                + (text if len(text) < 200 else "of lower order")
                + f"; exact poles away from the origin: {', '.join(_hz(p) for p in ps[:4]) or 'none'}"
                + f", zeros: {', '.join(_hz(z) for z in zs[:4]) or 'none'}")

    return _finish("the numerator equal to the denominator's factor", rows, tf, check)


def set_damping(tf: TransferFunction, unknown: str, zeta: float = math.sqrt(0.5),
                pair: str | None = None, *, form: TemplateForm | None = None,
                budget: float = 0.05) -> Design:
    """The element that gives a pair its damping: zeta = 1/sqrt(2) by
    default, the value for which a second-order factor 1 + a1 s + a2 s^2
    has a1^2/a2 = 2. `pair` names the pair, "pole 1"; left out, it is the
    lowest pair of poles the designer form reads as one. On a function
    with finite output resistances the damping carries their terms and
    the solution may not be a ratio; the limit of large resistances,
    H.leading(large=[...], limit=True), gives the form a hand design
    solves."""
    form = form or template_form(tf, budget=budget)
    if pair is None:
        found = next((x for x in form.poles if x.cluster is None and x.expr is not None
                      and (x.zeta_w0 is not None or x.quad_b is not None)), None)
        if found is None:
            raise MnaError("design: the designer form reads no pair of poles")
        pair = f"pole {found.index}"
    g = _line(form, pair)
    x = _symbol(tf, unknown)
    if g.zeta_w0 is not None:
        w0sq, zw = sp.cancel(g.expr ** 2), g.zeta_w0
    elif g.quad_b is not None:
        w0sq, zw = g.quad_c, g.quad_b
    else:
        raise MnaError(f"design: {pair} is not read as a pair")
    eq = sp.fraction(sp.together(zw ** 2 - 4 * sp.nsimplify(zeta ** 2, rational=True,
                                                            tolerance=1e-12) * w0sq))[0]
    if x not in eq.free_symbols:
        raise ValueError(f"the pair's formulas do not contain {unknown}")
    rows = _solutions([eq], [x], tf, budget)

    def check(new):
        ps = [p for p in (new.poles() if g.kind == "pole" else new.zeros())
              if abs(p.imag) > 1e-9 * abs(p)]
        if not ps:
            return "with it the exact roots are real"
        p = min(ps, key=lambda p: abs(math.log(abs(p) / (g.f_hz or abs(p)))))
        return (f"with it the exact pair is at {_hz(p)} with zeta "
                f"{-p.real / abs(p):.3g}")

    return _finish(f"{pair} with zeta = {zeta:.4g}", rows, tf, check)


def place_pole(tf: TransferFunction, unknown: str, ratio: float,
               pole: str = "pole 1", *, form: TemplateForm | None = None,
               budget: float = 0.05) -> Design:
    """The element that puts a pole at `ratio` times the GBW."""
    form = form or template_form(tf, budget=budget)
    if form.gbw is None:
        raise MnaError("design: the GBW has no formula here")
    g = _line(form, pole)
    expr, how = _solving_form(g)
    x = _symbol(tf, unknown)
    r = sp.nsimplify(ratio, rational=True) if float(ratio).is_integer()         else sp.Float(ratio, 6)
    eq = sp.fraction(sp.together(expr - r * form.gbw))[0]
    if x not in eq.free_symbols:
        raise ValueError(f"neither the pole nor the GBW contains {unknown}")
    rows = _solutions([eq], [x], tf, budget)

    def check(new):
        ps = sorted(new.poles(), key=abs)
        gbw = _gbw_value(new)
        if gbw is None or len(ps) < 2:
            return ""
        p = min(ps[1:], key=lambda p: abs(math.log(abs(p) / (ratio * gbw))))
        pm = exact_margin(new)
        return (f"with it the exact pole is at {_hz(p)}, {abs(p) / gbw:.3g} "
                f"times the GBW of {_hz(gbw)}"
                + (f"; phase margin {pm[1]:.1f} deg at {_hz(pm[0])}" if pm else ""))

    return _finish(f"{pole} at {ratio:.4g} times the GBW{how}", rows, tf, check)


def for_phase_margin(tf: TransferFunction, unknown: str, pm_deg: float,
                     pole: str = "pole 1", *, form: TemplateForm | None = None,
                     budget: float = 0.05) -> Design:
    """The element for a phase margin, by the rule a hand design uses:
    one nondominant pole, the crossover at the GBW, tan(PM) = pole/GBW.
    The check states the exact margin reached, which the other roots and
    the crossover's distance from the GBW move."""
    d = place_pole(tf, unknown, math.tan(math.radians(pm_deg)), pole,
                   form=form, budget=budget)
    d.what = (f"a phase margin of {pm_deg:g} deg by tan(PM) = {pole}/GBW")
    return d


def butterworth(tf: TransferFunction, unknowns, *, zeros: bool = False,
                budget: float = 0.05) -> Design:
    """The elements that make the unity-feedback closed loop a Butterworth
    response of order two or three. The characteristic polynomial is
    D + N, or D + N(0) with zeros=False, which is how the rule is derived
    by hand. For c0 + c1 s + c2 s^2 + c3 s^3 the conditions are
    c0 c2 = c1^2/2 and c0^2 c3 = c1^3/8."""
    xs = [_symbol(tf, u) for u in unknowns]
    num, den = tf.num_den
    n = list(reversed(num.all_coeffs()))
    d = list(reversed(den.all_coeffs()))
    if not zeros:
        n = n[:1]
    size = max(len(n), len(d))
    c = [(n[k] if k < len(n) else 0) + (d[k] if k < len(d) else 0)
         for k in range(size)]
    sign = -1 if _num(n[0] / next(x for x in d if x != 0), tf._subs_map()).real < 0 else 1
    if sign < 0:                          # an inverting gain: D - N
        c = [(d[k] if k < len(d) else 0) - (n[k] if k < len(n) else 0)
             for k in range(size)]
    order = len(c) - 1
    if order == 2:
        eqs = [2 * c[0] * c[2] - c[1] ** 2]
    elif order == 3:
        eqs = [2 * c[0] * c[2] - c[1] ** 2, 8 * c[0] ** 2 * c[3] - c[1] ** 3]
    else:
        raise MnaError(f"design: a closed loop of order {order}; Butterworth "
                       f"conditions are written for orders 2 and 3")
    if len(eqs) != len(xs):
        raise ValueError(f"order {order} needs {len(eqs)} unknown(s)")
    rows = _solutions([sp.expand(e) for e in eqs], xs, tf, budget)

    def check(new):
        sub = new._subs_map()
        cv = [_num(x, sub) for x in c]
        roots = np.roots([x.real for x in reversed(cv)])
        w = np.abs(roots)
        pair = [r for r in roots if abs(r.imag) > 1e-9 * abs(r)]
        text = (f"with them the closed-loop poles are at "
                f"{', '.join(_hz(x / (2 * np.pi)) for x in sorted(w))}")
        if pair:
            text += f", the pair with zeta {-pair[0].real / abs(pair[0]):.3g}"
        return text + ("" if zeros else "; zeros not counted")

    return _finish(f"a Butterworth closed loop of order {order}", rows, tf, check)


# ---- the phase margin as a formula

def _gbw_value(tf: TransferFunction) -> float | None:
    """|gain| x dominant pole in Hz, or the integrator's gain."""
    num, den = tf.num_den
    b = list(reversed(num.all_coeffs()))
    a = list(reversed(den.all_coeffs()))
    k = next((i for i, c in enumerate(a) if c != 0), None)
    sub = tf._subs_map()
    try:
        if k == 1:
            return abs(_num(b[0] / a[1], sub)) / (2 * np.pi)
        ps = sorted(tf.poles(), key=abs)
        return abs(tf.dc_value()) * abs(ps[0]) if ps else None
    except Exception:
        return None


def exact_margin(tf: TransferFunction) -> tuple[float, float] | None:
    """The unity-gain frequency in Hz and the phase margin in degrees of
    the function taken as an open-loop gain in negative feedback, from its
    exact response: the last crossing of 0 dB. The margin is 180 degrees
    less the lag from the phase the gain constant alone would have."""
    roots = [abs(x) for x in list(tf.poles()) + list(tf.zeros()) if abs(x) > 0]
    if not roots:
        return None
    lo, hi = min(roots) / 1e3, max(max(roots) * 1e3, (_gbw_value(tf) or 1) * 1e2)
    f = np.logspace(np.log10(max(lo, 1e-9)), np.log10(hi), 4001)
    h = tf.numeric(f)
    mag = np.abs(h)
    idx = np.where((mag[:-1] >= 1) & (mag[1:] < 1))[0]
    if not len(idx):
        return None
    ph = np.unwrap(np.angle(h))
    base = round(ph[0] / (np.pi / 2)) * (np.pi / 2)
    if round(ph[0] / (np.pi / 2)) % 2:          # an integrator's 90 degrees
        base += np.pi / 2
    i = idx[-1]
    t = -np.log(mag[i]) / (np.log(mag[i + 1]) - np.log(mag[i]))
    fu = float(np.exp(np.log(f[i]) + t * np.log(f[i + 1] / f[i])))
    lag = base - (ph[i] + t * (ph[i + 1] - ph[i]))
    return fu, float(180 - np.degrees(lag))


def _unity_rhp(tf: TransferFunction) -> tuple[int, list]:
    """The closed-loop poles in the right half-plane of `tf` taken, as
    exact_margin takes it, as an open-loop gain in negative feedback
    about its own sign at dc: the stability certificate of the loop gain
    T = -sign(A0)*A. A margin read off an unstable loop is a number that
    means nothing (227 deg on a four-stage NMC with a
    pair in the right half-plane)."""
    import dataclasses

    from .marginledger import stability_certificate

    try:
        roots = [complex(x) for x in list(tf.poles()) + list(tf.zeros())]
        nz = [abs(x) for x in roots if abs(x) > 0]
        f0 = (min(nz) if nz else 1.0) * 1e-4
        k = (sum(1 for x in tf.poles() if abs(x) <= 1e-12 * (max(nz) if nz else 1))
             - sum(1 for x in tf.zeros() if abs(x) <= 1e-12 * (max(nz) if nz else 1)))
        h = complex(np.asarray(tf.numeric([f0]))[0]) * (1j ** k)
        sgn = 1 if h.real >= 0 else -1
        cert = stability_certificate(dataclasses.replace(tf, expr=-sgn * tf.expr))
    except Exception:                       # noqa: BLE001 -- no verdict, no claim
        return 0, []
    hz = [float(abs(x)) for x in cert.get("closed_loop_rhp_hz", []) or []]
    return int(cert.get("closed_loop_rhp", 0) or 0), hz


@dataclass
class MarginFormula:
    """PM ~ 90 - sum of atan(GBW/pole) + sum of atan(GBW/zero), the
    crossover taken at the GBW."""
    text: str
    legend: list[str]
    expr: sp.Expr | None          # degrees, in the kept symbols
    value_deg: float              # the formula at the operating point
    exact_deg: float | None       # from the exact response
    f_unity_hz: float | None
    gbw_hz: float | None
    tan_rule: sp.Expr | None = None   # tan(PM) when one pole decides it
    tan_rule_text: str = ""
    #: the stability certificate of the loop the margin is about: the
    #: closed-loop poles in the right half-plane, and where (Hz)
    closed_loop_rhp: int = 0
    closed_loop_rhp_hz: tuple = ()

    def describe(self) -> str:
        from ..units import eng

        lines = [self.text] + ["  " + x for x in self.legend]
        if self.tan_rule_text:
            lines.append("  " + self.tan_rule_text)
        if self.closed_loop_rhp:
            seen = []                        # a pair is listed once
            for f in self.closed_loop_rhp_hz:
                if all(abs(abs(f) - g) > 1e-6 * abs(f) for g in seen):
                    seen.append(abs(f))
            where = ", ".join(eng(f, "Hz") for f in seen[:4])
            tail = (f"  the closed loop is UNSTABLE: {self.closed_loop_rhp} pole(s) in "
                    f"the right half-plane{', at ' + where if where else ''}; "
                    f"a phase margin does not describe it, and the formula's "
                    f"{self.value_deg:.1f} deg"
                    + (f" and the {self.exact_deg:.1f} deg of phase at the 0 dB "
                       f"crossing" if self.exact_deg is not None else "")
                    + " mean nothing here")
            return "\n".join(lines + [tail])
        tail = f"  the formula gives {self.value_deg:.1f} deg"
        if self.exact_deg is not None:
            tail += f"; the exact margin is {self.exact_deg:.1f} deg"
            if self.f_unity_hz and self.gbw_hz:
                tail += (f" at {eng(self.f_unity_hz, 'Hz')}, a crossover "
                         f"{(self.f_unity_hz / self.gbw_hz - 1) * 100:+.0f}% "
                         f"from the GBW")
        return "\n".join(lines + [tail])


def phase_margin(tf: TransferFunction, form: TemplateForm | None = None, *,
                 budget: float = 0.05, reach: float = 30.0) -> MarginFormula:
    """The phase margin of an open-loop gain as a formula in the root
    formulas of its designer form. Roots further than `reach` times the
    GBW are left out; a root without a formula enters as its number."""
    from ..units import eng, eng_expr_str

    form = form or template_form(tf, budget=budget)
    gbw_hz = form.gbw_hz
    if not gbw_hz:
        raise MnaError("phase margin: the function has no GBW")
    subs = tf._subs_map()
    # the formula's own GBW where there is one, so that the value printed
    # is the value of the expression
    wg = (abs(_num(form.gbw, subs)) if form.gbw is not None
          else 2 * np.pi * gbw_hz)
    G = form.gbw if form.gbw is not None else sp.Float(wg)
    legend = [f"GBW = {eng_expr_str(form.gbw)} rad/s   [{eng(gbw_hz, 'Hz')}]"
              if form.gbw is not None else f"GBW = 2*pi*{eng(gbw_hz, 'Hz')}"]
    parts, expr, value = ["90"], sp.Integer(90), 90.0
    all_sym = form.gbw is not None
    deciding = []

    def add(g: RootFormula, sign: int, seen: set):
        nonlocal expr, value, all_sym
        if id(g) in seen or g.f_hz <= 0 or g.f_hz > reach * gbw_hz:
            return
        seen.add(id(g))
        tag = f"w{'p' if g.kind == 'pole' else 'z'}{g.index}"
        have = g.expr is not None and g.cluster is None and g.long_terms is None
        w_num = 2 * np.pi * g.f_hz
        if g.damping is not None:
            if have and g.zeta_w0 is not None:
                w, zw = g.expr, g.zeta_w0
                wv, zv = abs(_num(w, subs)), _num(zw, subs).real
                legend.append(f"{tag} = {g.display or eng_expr_str(w)} rad/s, "
                              f"2*zeta*{tag} = {eng_expr_str(zw)} rad/s")
            else:
                wv, zv = w_num, 2 * g.damping * w_num
                w, zw = sp.Float(wv), sp.Float(zv)
                all_sym = False
                legend.append(f"{tag} = 2*pi*{eng(g.f_hz, 'Hz')}, zeta = {g.damping:.3g}")
            term = sp.atan2(zw * G, w ** 2 - G ** 2) * 180 / sp.pi
            tv = math.degrees(math.atan2(zv * wg, wv ** 2 - wg ** 2))
            parts.append(f"{'-' if sign < 0 else '+'} atan2(2*zeta*{tag}*GBW, {tag}^2 - GBW^2)")
        else:
            if have:
                w = g.expr
                wv = abs(_num(w, subs))
                legend.append(f"{tag} = {g.display or eng_expr_str(w)} rad/s{g.legend}"
                              f"   [{eng(g.f_hz, 'Hz')}{' RHP' if g.rhp else ''}]")
            else:
                wv, w = w_num, sp.Float(w_num)
                all_sym = False
                legend.append(f"{tag} = 2*pi*{eng(g.f_hz, 'Hz')}"
                              f"{' RHP' if g.rhp else ''}   [no formula]")
            if g.rhp:
                sign = -sign if g.kind == "zero" else sign
            term = sp.atan(G / w) * 180 / sp.pi
            tv = math.degrees(math.atan(wg / wv))
            parts.append(f"{'-' if sign < 0 else '+'} atan(GBW/{tag})")
            if g.kind == "pole" and sign < 0:
                deciding.append((g, w))
        expr = expr + sign * term
        value += sign * tv

    seen: set = set()
    for g in form.poles[1:]:
        add(g, -1, seen)
    for g in form.zeros:
        add(g, +1, seen)
    exact = exact_margin(tf)
    rhp, rhp_hz = _unity_rhp(tf)
    tan_rule, tan_text = None, ""
    if len(deciding) >= 1 and all_sym:
        g, w = deciding[0]
        others = len(parts) - 2
        tan_rule = sp.cancel(w / form.gbw)
        tan_text = (f"tan(PM) ~ wp{g.index}/GBW = {eng_expr_str(tan_rule)}"
                    + ("" if not others else f"   [pole {g.index} alone; the "
                       f"other {others} term(s) left out]"))
    return MarginFormula(
        text="PM ~ " + " ".join(parts) + " deg", legend=legend,
        expr=expr if all_sym else None, value_deg=float(value),
        exact_deg=None if exact is None else exact[1],
        f_unity_hz=None if exact is None else exact[0], gbw_hz=float(gbw_hz),
        tan_rule=tan_rule, tan_rule_text=tan_text,
        closed_loop_rhp=rhp, closed_loop_rhp_hz=tuple(rhp_hz))
