"""The units of the numerals in a formula.

A formula the tool prints keeps some coefficients as numbers: a lumped
sum of output conductances becomes "80 u", a product of them "19.82 p".
The usability rerun found that a reader checks a pole's units by hand
and stops at the first numeral: "19.82 p" read as picofarads makes the
pole come out in ohms. The symbols carry their units in their names, so
the numerals' units follow by balance: every term of a sum shares one
unit, and a product must come to the unit of what it states, rad/s for
a pole. What is left over is the numeral's unit.

A unit is a pair of exponents over siemens and seconds: F = S s,
ohm = 1/S, H = s/S, rad/s = 1/s. Lives outside gui/ so the analysis
layer can use it.
"""
from __future__ import annotations

from fractions import Fraction

PURE = (Fraction(0), Fraction(0))
SIEMENS = (Fraction(1), Fraction(0))
FARAD = (Fraction(1), Fraction(1))
OHM = (Fraction(-1), Fraction(0))
HENRY = (Fraction(-1), Fraction(1))
RAD_S = (Fraction(0), Fraction(-1))
RAD_S2 = (Fraction(0), Fraction(-2))

_BY_TEXT = {"S": SIEMENS, "F": FARAD, "Ω": OHM, "H": HENRY}


def symbol_unit_text(name: str) -> str:
    """SI unit for a device symbol, inferred from its name.

    Two naming schemes coexist: an intrinsic parameter carries the quantity as a
    prefix (``gm_I0_MN1``, ``cgd_I0_MP2``), while a passive's value symbol is just
    its (possibly hierarchical) instance name (``I0_Cc``, ``CL``, ``I0_Rz``). For
    the latter the element type is the leading letter of the *leaf* segment, not
    of the whole name -- keying off the whole name lets the ``I0_`` prefix
    masquerade as a current (``I0_Cc`` -> ``14.7 pA``)."""
    n = name.lower()
    if n.startswith(("geq_", "ceq_", "req_")):
        return {"g": "S", "c": "F", "r": "Ω"}[n[0]]   # lumped equivalents
    if n.startswith(("gm", "gds", "gmb", "go", "gpi", "gmu", "gbd", "gbs")):
        return "S"                    # trans/output/junction conductances
    if n.startswith("c"):
        return "F"                    # intrinsic caps (cgd/cgs/...) and C-named caps
    # passive value keyed by instance name: type = first letter of the leaf
    leaf = n.replace(".", "_").split("_")[-1]
    if leaf.startswith("c"):
        return "F"                    # capacitance, e.g. I0_Cc
    if leaf.startswith("r"):
        return "Ω"                    # resistance, e.g. I0_Rz
    if leaf.startswith("l"):
        return "H"                    # inductance
    return ""


class _Free:
    """A numeral: its unit is whatever the balance leaves."""


class _Unknown:
    """A symbol of no known unit, or a sum that does not balance."""


FREE, UNKNOWN = _Free(), _Unknown()


def _add(u, v):
    return (u[0] + v[0], u[1] + v[1])


def _sub(u, v):
    return (u[0] - v[0], u[1] - v[1])


def _scale(u, k):
    return (u[0] * k, u[1] * k)


def _exponent(e):
    import sympy as sp

    if isinstance(e, sp.Rational):
        return Fraction(int(e.p), int(e.q))
    return None


def _unit(e):
    """The unit of e, FREE when a numeral leaves it open, UNKNOWN when a
    symbol has no unit or a sum does not balance."""
    import sympy as sp

    if isinstance(e, sp.Number):
        # a coefficient that prints as 1 is a weight, not a unit carrier:
        # "1 * gm" balances a sum as gm does
        return PURE if _is_one(e) else FREE
    if isinstance(e, sp.NumberSymbol):
        return PURE                               # pi, E
    if isinstance(e, sp.Symbol):
        u = _BY_TEXT.get(symbol_unit_text(e.name))
        return u if u is not None else UNKNOWN
    if isinstance(e, sp.Add):
        units = [_unit(t) for t in e.args]
        fixed = [u for u in units if isinstance(u, tuple)]
        if any(u is UNKNOWN for u in units) and not fixed:
            return UNKNOWN
        if not fixed:
            return FREE
        if any(u != fixed[0] for u in fixed):
            return UNKNOWN
        return fixed[0]
    if isinstance(e, sp.Mul):
        units = [_unit(f) for f in e.args]
        if any(u is UNKNOWN for u in units):
            return UNKNOWN
        if any(u is FREE for u in units):
            return FREE
        out = PURE
        for u in units:
            out = _add(out, u)
        return out
    if isinstance(e, sp.Pow):
        k = _exponent(e.exp)
        b = _unit(e.base)
        if k is None:
            return UNKNOWN
        return _scale(b, k) if isinstance(b, tuple) else b
    return UNKNOWN


def _is_one(v) -> bool:
    try:
        return numeral_text(v) == "1"
    except (TypeError, ValueError):
        return False


def _assign(e, want, out):
    """Walk e, which must come to unit `want` (None: not known), and
    put (numeral, unit or None) for each numeral in out."""
    import sympy as sp

    if isinstance(e, sp.Number):
        out.append((e, want))
        return
    if isinstance(e, (sp.Symbol, sp.NumberSymbol)):
        return
    if isinstance(e, sp.Add):
        u = _unit(e)
        here = u if isinstance(u, tuple) else want
        for t in e.args:
            _assign(t, here, out)
        return
    if isinstance(e, sp.Mul):
        units = [(f, _unit(f)) for f in e.args]
        free = [f for f, u in units if u is FREE]
        known = PURE
        for _f, u in units:
            if isinstance(u, tuple):
                known = _add(known, u)
        for f, u in units:
            if isinstance(u, tuple):
                _assign(f, u, out)
            elif u is UNKNOWN:
                _assign(f, None, out)
        if len(free) == 1 and want is not None \
                and not any(u is UNKNOWN for _f, u in units):
            _assign(free[0], _sub(want, known), out)
        else:
            for f in free:
                _assign(f, None, out)
        return
    if isinstance(e, sp.Pow):
        k = _exponent(e.exp)
        b = _unit(e.base)
        if isinstance(b, tuple):
            _assign(e.base, b, out)
        elif want is not None and k:
            _assign(e.base, _scale(want, 1 / k), out)
        else:
            _assign(e.base, None, out)
        return
    for a in getattr(e, "args", ()):
        _assign(a, None, out)


def numeral_units(expr, want=None) -> list:
    """[(numeral, unit)] for the numerals of a formula that comes to
    unit `want`; unit is None where the balance cannot fix it. Exponents
    and a lone sign are not numerals."""
    import sympy as sp

    if expr is None or not isinstance(expr, sp.Basic):
        return []
    out: list = []
    _assign(expr, want, out)
    keep = []
    for v, u in out:
        if _is_one(v):
            continue
        if u == PURE and v.is_Integer:
            continue                          # a count: 2 gm
        keep.append((v, u))
    return keep


_SUP = str.maketrans("-0123456789/", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹ᐟ")


def _power(base: str, k: Fraction) -> str:
    if k == 1:
        return base
    return base + str(k).translate(_SUP)


def _spelled(parts) -> str:
    up = [_power(b, k) for b, k in parts if k > 0]
    down = [_power(b, -k) for b, k in parts if k < 0]
    if not up and not down:
        return ""
    text = "·".join(up) or "1"
    if down:
        text += "/" + "·".join(down)
    return text


def _unit_parts(u):
    """[(base, exponent)]: the shorter of the farad and the second
    spellings of u."""
    a, b = u
    in_farads = [("F", b), ("S", a - b)] if b >= 0 else None
    in_seconds = [("S", a), ("s", b)]
    for parts in (in_farads, in_seconds):
        if parts is not None:
            parts[:] = [("Ω", -k) if base == "S" and k < 0 else (base, k)
                        for base, k in parts]

    def weight(parts):
        return sum(abs(k) for _b, k in parts) if parts else 1e9

    best = min((p for p in (in_farads, in_seconds) if p is not None),
               key=weight)
    return best


def unit_text(u) -> str:
    """'S²', 'F', 'Ω', '1/s', 'F·S': the shorter of the farad and the
    second spellings."""
    if u is None:
        return "?"
    return _spelled(_unit_parts(u))


def unit_tex(u) -> str:
    """The same unit for mathtext: 'S^{2}', '\\Omega', '1/s'."""
    if u is None:
        return "?"
    names = {"Ω": r"\Omega"}

    def power(base, k):
        b = r"\mathrm{" + base + "}" if base not in names else names[base]
        return b if k == 1 else b + "^{" + str(k) + "}"

    parts = _unit_parts(u)
    up = [power(b, k) for b, k in parts if k > 0]
    down = [power(b, -k) for b, k in parts if k < 0]
    text = r"\cdot ".join(up) or "1"
    if down:
        text += "/" + r"\cdot ".join(down)
    return text


def meaning(u) -> str:
    """What a numeral of unit u most likely is, in a few words."""
    if u is None:
        return ""
    names = {PURE: "a pure number", SIEMENS: "a conductance",
             FARAD: "a capacitance", OHM: "a resistance",
             (Fraction(0), Fraction(1)): "a time constant",
             RAD_S: "a rate",
             (Fraction(2), Fraction(1)): "a capacitance times a conductance",
             (Fraction(1), Fraction(2)): "a product of two capacitances "
                                         "over a conductance",
             (Fraction(2), Fraction(2)): "a product of two capacitances"}
    if u in names:
        return names[u]
    a, b = u
    if b == 0 and a > 1 and a.denominator == 1:
        n = int(a)
        words = {2: "two", 3: "three", 4: "four"}
        return f"a product of {words.get(n, n)} conductances"
    return ""


def numeral_text(v) -> str:
    """A numeral as the formulas print it: '19.82 p', '0.5', '80 u'."""
    from .units import eng

    x = abs(float(v))
    if 0.1 <= x < 1000:
        return f"{x:.4g}"
    return eng(x, sig=4)


def numerals_line(items, pure_notes=None) -> str:
    """One line for the Summary: each numeral of the formulas above with
    its unit and what it most likely is, or "" when there are none.
    `pure_notes` gives the origin of a pure number where the circuit
    knows it, as {0.5: "from the ideal balun I5, ..."}, matched within
    1 %: a reduced form prints the balun's half as 0.4981."""
    seen: dict = {}
    value: dict = {}
    for v, u in items:
        key = numeral_text(v)
        value.setdefault(key, abs(float(v)))
        if key not in seen or seen[key] is None:
            seen[key] = u
    parts = []
    for key, u in seen.items():
        if u is None:
            parts.append(f"{key} has no unit the balance can fix")
        elif u == PURE:
            why = next((w for k, w in (pure_notes or {}).items()
                        if abs(value[key] / k - 1.0) < 0.01), None)
            parts.append(f"{key} is a pure number"
                         + (f", {why}" if why else ""))
        else:
            m = meaning(u)
            parts.append(f"{key} is in {unit_text(u)}"
                         + (f", {m}" if m else ""))
    if not parts:
        return ""
    return ("numerals: " + "; ".join(parts)
            + ". Each is a lumped value of the circuit; Explain the "
              "numbers names the elements behind it")
