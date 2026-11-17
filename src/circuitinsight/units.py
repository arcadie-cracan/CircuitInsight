"""Engineering notation for every human-facing figure.

One formatter for the whole tree: analysis describe() methods and the
GUI both print through this, so a frequency is always "20.5 kHz" and a
capacitance "63.8 fF" -- never a bare 2.046e4. Lives outside gui/ so
the analysis layer can use it without importing Qt or matplotlib.
"""
from __future__ import annotations

import math

_PREFIXES = {-18: "a", -15: "f", -12: "p", -9: "n", -6: "u", -3: "m",
             0: "", 3: "k", 6: "M", 9: "G", 12: "T"}


def eng_expr_str(expr) -> str:
    """sympy sstr with numeric coefficients in engineering notation:
    4.83174808323383e-5*gds -> '48.32 u*gds'. Small integers (powers,
    counts) and values in the comfortable 0.1..1000 range stay as they
    are. The LaTeX path does the same through view._eng_coeff_tex; this
    is its plain-text sibling for describe() lines."""
    import sympy as sp

    reps = {}
    for a in expr.atoms(sp.Float, sp.Rational):
        if a.is_Integer and abs(int(a)) < 1000:
            continue                          # exponents and counts
        try:
            val = float(a)
        except (TypeError, ValueError):
            continue
        if val != 0 and not 0.1 <= abs(val) < 1000:
            reps[a] = sp.Symbol(eng(val, sig=4))
    return sp.sstr(expr.xreplace(reps) if reps else expr)


def db(x: float) -> float:
    """20*log10(|x|), with the zero guard every inline copy re-derived
    differently: db(0) is -inf, never an exception."""
    x = abs(x)
    if math.isnan(x):
        return float("nan")             # no value, not a zero
    return 20.0 * math.log10(x) if x > 0 else float("-inf")


def db_str(v: float, digits: int = 2, unit: str = "dB") -> str:
    """A DC level in dB for status lines: 'no DC value' when the level
    is NaN, as for an impedance that goes as 1/(sC) at DC."""
    if v is None or math.isnan(v):
        return "no DC value"
    return f"{v:.{digits}f} {unit}"


def from_db(d: float) -> float:
    """The amplitude ratio for a dB figure: from_db(20) == 10."""
    return 10.0 ** (d / 20.0)


def eps_to_db_deg(eps: float) -> tuple[float, float]:
    """A relative tolerance projected onto the two Bode axes:
    |dH|/|H| <= eps bounds the magnitude within ~8.7*eps dB and the
    phase within ~57*eps degrees."""
    return 20.0 * math.log10(1.0 + eps), math.degrees(eps)


def dc_text(value, unit: str = "", dbu: str = "dB", *, sig: int = 4) -> str:
    """A DC value as the reports print it, '12.3 kΩ  (81.80 dBΩ)', or
    'no DC value' when the response has none: an impedance that goes as
    1/(sC) at DC has an infinite or undefined s = 0 value, which printed
    as 'nan' before."""
    try:
        mag = abs(complex(value))
    except (TypeError, ValueError):
        return "no DC value"
    if not math.isfinite(mag):
        return "no DC value"
    return f"{eng(mag, unit, sig=sig)}  ({db(mag):.2f} {dbu})"


def eng(x: float, unit: str = "", *, sig: int = 3) -> str:
    """Engineering notation, e.g. '1.24 kHz', '12.9 MHz', '63.8 fF'.
    The separator is a thin space (U+2009), matching the GUI's historic
    output."""
    x = float(x)
    if x == 0 or not math.isfinite(x):
        return f"{x:g}{unit}"
    exp = int(math.floor(math.log10(abs(x)) / 3) * 3)
    # 999.7 at sig=3 rounds to 1000: move up a prefix, or the format
    # falls back to '1e+03 MHz'
    if abs(float(f"{x / 10 ** exp:.{sig}g}")) >= 1000.0:
        exp += 3
    if not -18 <= exp <= 12:
        # outside the prefix table (below atto, above tera): a clamped
        # prefix would glue scientific notation to a wrong prefix
        # ('1.097e-08 a'); plain scientific is the honest form
        return f"{x:.{sig}g}{' ' if unit else ''}{unit}"
    suffix = _PREFIXES[exp] + unit
    if not suffix:
        return f"{x / 10 ** exp:.{sig}g}"
    return f"{x / 10 ** exp:.{sig}g} {suffix}"
