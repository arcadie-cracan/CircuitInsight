"""The conditions on the designer form's pairs and the assumptions behind
its pruned formulas (analysis/conditions.py, TemplateForm.assumptions)."""
import pytest
import sympy as sp

from circuitinsight.analysis.conditions import conditions_text, pair_conditions
from circuitinsight.analysis.template import template_form
from test_design import RO, solve, three_stage


def _nr(gm2):
    """Reversed nested Miller with one resistor R_C = 1/g_m2, in the limit
    of large output resistances."""
    H = solve(three_stage("nr", gm2=gm2, gm3=812e-6, cc2=5.5e-12, rc=1 / gm2))
    return H.leading(large=RO, limit=True)


def test_the_pair_s_conditions_on_the_limit_form():
    """s^2 + b s + c with b = (C_L g_m2 + C_C1 g_m2 - C_C1 g_m3)/(C_L C_C1):
    the pair is in the left half-plane while g_m2 (1 + C_L/C_C1) > g_m3."""
    L = _nr(812e-6)
    y = L.symbols
    conds = {c.what: c for c in pair_conditions(L)}
    lhp = conds["poles 0 and 1 in the left half-plane"]
    assert sp.simplify(lhp.lhs - (y["CL"] * y["Gm2"] + y["Cc1"] * y["Gm2"])) == 0
    assert sp.simplify(lhp.rhs - y["Cc1"] * y["Gm3"]) == 0
    assert lhp.holds and lhp.margin == pytest.approx(1 + 10 / 3.7, rel=1e-6)
    assert lhp.describe() == ("poles 0 and 1 in the left half-plane: CL*Gm2 + Cc1*Gm2 > Cc1*Gm3"
                              "  (holds, lhs/rhs = 3.7)")
    real = conds["poles 0 and 1 real"]
    assert real.holds and real.margin == pytest.approx(1.0, abs=0.02)      # at the edge: C_C2 C_L = 4 C_C1^2
    # a second stage five times weaker: the pair is complex and unstable
    weak = {c.what: c for c in pair_conditions(_nr(160e-6))}
    lhp = weak["pole 0 in the left half-plane"]
    assert not lhp.holds and lhp.margin == pytest.approx(160 * 3.703 / 812, rel=1e-3)
    assert "(does not hold, lhs/rhs = 0.73)" in lhp.describe()
    assert not weak["pole 0 real"].holds


def test_a_condition_too_long_for_a_line_is_stated_through_b_and_c():
    H = solve(three_stage("nr", gm2=812e-6, gm3=812e-6, cc2=5.5e-12, rc=1 / 812e-6))
    conds = {c.what: c for c in pair_conditions(H)}
    real = conds["poles 1 and 2 real"]
    assert real.describe().startswith("poles 1 and 2 real: b^2 > 4*c, as for pole 1  (holds, lhs/rhs = 1.0")
    assert len(sp.Add.make_args(real.lhs)) > 10           # the two sides are kept in full
    # a complex pair is named through what its line prints
    N = solve(three_stage("nmc", gm1=100e-6, gm2=100e-6, gm3=1e-3, cc1=4e-12, cc2=1e-12, ro3=5e3))
    c = next(x for x in pair_conditions(N) if x.what == "pole 1 real")
    assert "(2*zeta*w0)^2 > 4*w0^2, as for pole 1  (does not hold" in c.describe()


def test_what_the_pruned_formulas_assume():
    """The second pole's formula drops C_L C_C1 beside C_L C_C2 g_m2 r_o2:
    it holds while C_C2 g_m2 r_o2 >> C_C1, a factor 17.8 here."""
    H = solve(three_stage("vf", rv=1.8e3))
    y = H.symbols
    t = template_form(H)
    got = {(big, small): v for big, small, v in t.poles[1].assumes}
    key = (y["Cc2"] * y["Gm2"] * y["Ro2"], y["Cc1"])
    assert got[key] == pytest.approx(2.2e-12 * 120e-6 * 250e3 / 3.7e-12, rel=1e-6)
    lines = t.assumptions()
    assert lines[0] == "assumes, weakest first:"
    assert lines[1] == "  Cc2*Gm2*Ro2 >> Cc1  (a factor 17.8 now; pole 1, pole 2)"
    factors = [float(x.split("a factor ")[1].split(" now")[0]) for x in lines[1:]]
    assert factors == sorted(factors)
    # a formula that dropped nothing assumes nothing
    assert t.zeros[0].assumes == [] and t.zeros[0].displacement < 1e-9
    text = conditions_text(H, t)
    assert text.startswith("assumes, weakest first:") and "conditions:" not in text
    # a numeric solve has neither
    assert conditions_text(solve(three_stage("vf", rv=1.8e3), keep=[])) == ""
