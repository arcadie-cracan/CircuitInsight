"""The units of a formula's numerals, by balance (dimensions.py), and
the frequency a designer types under the plot. Fixture-free."""
from fractions import Fraction

import sympy as sp

from circuitinsight.dimensions import (FARAD, OHM, PURE, RAD_S, SIEMENS,
                                       meaning, numeral_units, numerals_line,
                                       symbol_unit_text, unit_tex, unit_text)

gm1, gm2, Cc, CL = sp.symbols("gm_MN0 gm_MP2 I0_Cc CL", positive=True)


def _units(expr, want=RAD_S):
    return {round(float(abs(v)), 18): u for v, u in numeral_units(expr, want)}


def test_a_pole_numeral_is_in_siemens_squared_not_farads():
    """The usability rerun's pole: a lecturer read 19.82 p as pF and the
    pole came out in ohms. The balance gives S^2 and S."""
    p1 = -sp.Float(19.82e-12) * gm1 / (Cc * gm2 * (sp.Float(80e-6) + gm1))
    u = _units(p1)
    assert u[19.82e-12] == (Fraction(2), Fraction(0))
    assert u[80e-6] == SIEMENS
    line = numerals_line(numeral_units(p1, RAD_S)).replace(" ", " ")
    assert "19.82 p is in S², a product of two conductances" in line
    assert "80 u is in S, a conductance" in line


def test_a_weight_that_prints_as_one_balances_its_sum():
    """(12.54 k gm1 gm2 + 1.0 gm2)/(12.54 k Cc gm1 + 1.0 Cc - ...): the
    1.0 is a weight, so 12.54 k is in ohms."""
    one = sp.Float(0.99996)
    z1 = ((sp.Float(12.54e3) * gm1 * gm2 + one * gm2)
          / (sp.Float(12.54e3) * Cc * gm1 + one * Cc
             - sp.Float(51.28e-6) * gm1 * gm2))
    u = _units(z1)
    assert u[12.54e3] == OHM
    assert u[51.28e-6] == (Fraction(-1), Fraction(1))      # ohm second
    assert 0.99996 not in u


def test_a_pure_factor_and_a_sqrt():
    assert _units(sp.Float(0.5) * gm1 / Cc)[0.5] == PURE
    w0 = sp.sqrt(sp.Float(2e-6) * gm1 / (Cc * CL))
    (u,) = _units(w0).values()
    assert u == (Fraction(1, 2), Fraction(0))
    assert numerals_line([]) == ""
    # a pure number whose origin the circuit knows says it, matched
    # within 1 %: a reduced form prints the balun's half as 0.4981
    why = {0.5: "from the ideal balun I5, which puts half of VIND on vin_p"}
    line = numerals_line([(0.4981, PURE), (3.0, PURE)], why)
    assert "0.4981 is a pure number, from the ideal balun I5" in line
    assert "; 3 is a pure number. " in line


def test_a_gain_without_its_unit_still_balances_its_sums():
    a0 = sp.Mul(sp.Float(0.5), sp.Float(80.03e-6) + gm1,
                1 / (sp.Float(80e-6) + gm1), evaluate=False)
    u = _units(a0, None)
    assert u[80.03e-6] == SIEMENS and u[80e-6] == SIEMENS
    assert u[0.5] is None
    assert _units(a0, PURE)[0.5] == PURE


def test_unit_spellings():
    assert [unit_text(x) for x in (SIEMENS, FARAD, OHM, RAD_S)] == \
        ["S", "F", "Ω", "1/s"]
    assert unit_text((Fraction(0), Fraction(1))) == "s"
    assert unit_text((Fraction(2), Fraction(1))) == "F·S"
    assert unit_tex(OHM) == r"\Omega"
    assert unit_tex((Fraction(2), Fraction(0))) == r"\mathrm{S}^{2}"
    assert meaning((Fraction(0), Fraction(1))) == "a time constant"
    assert symbol_unit_text("I0_Cc") == "F"
    assert symbol_unit_text("gds_I0_MN1") == "S"
