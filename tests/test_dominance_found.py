"""The dominance found from the values (analysis/dominance.py,
TransferFunction.dominance): which symbols a hand analysis would call
large or small, and the limit of the whole function under them."""
import sympy as sp

from test_design import RO, solve, three_stage


def test_nested_miller_finds_its_output_resistances():
    """Coefficient by coefficient more passes than the output resistances:
    the last stage's transconductance large, the load small. The limit of
    the whole function holds only under the resistances, and that is the
    one printed: the form the design equations are written in."""
    H = solve(three_stage("nmc", gm1=100e-6, gm2=100e-6, gm3=10e-3, cc1=4e-12, cc2=1e-12, ro3=5e3))
    d = H.dominance()
    assert {"Ro1", "Ro2", "Ro3"} <= set(d.large)
    assert d.err_db < 1.0 and d.err_deg < 5.0
    assert d.limit_large == ["Ro1", "Ro2", "Ro3"] and d.limit_small == []
    assert sp.simplify(d.limit.expr - H.leading(large=RO, limit=True).expr) == 0
    assert d.limit_err_db < 1.0 and d.limit_err_deg < 5.0
    text = d.describe()
    assert "in the limit of large Ro1, Ro2, Ro3: H(s) -> " in text
    assert "the leading part of each coefficient is within" in text
    # with the last stage's transconductance large as well the limit loses
    # the load capacitor: finite, and far off
    lost = H.leading(large=RO + ["Gm3"], limit=True)
    assert H.symbols["CL"] not in lost.expr.free_symbols


def test_a_resistance_that_cannot_be_taken_large_is_left_out():
    """With C_C1/C_C2 = 37 and a second-stage gain of 100, the terms that
    r_o2 large would drop are a third of two coefficients."""
    H = solve(three_stage("vbor", cl=500e-12, cc1=11e-12, cc2=0.3e-12, gm1=140e-6, gm2=500e-6, gm3=500e-6,
                          rc=2.56e3, rv=90.1e3, ro1=1e6, ro2=200e3, ro3=40e3))
    d = H.dominance()
    assert d.large == ["Ro1", "Ro3"] and d.small == []
    assert H.symbols["Ro2"] in d.limit.expr.free_symbols
    assert d.limit_err_db < 0.2 and d.limit_err_deg < 2.0
    assert (d.limit_large, d.limit_small) == (d.large, d.small)
    assert "in the limit: H(s) -> " in d.describe()


def test_the_follower_network_and_a_restricted_search():
    H = solve(three_stage("vf", rv=1.8e3))
    d = H.dominance()
    assert {"Ro1", "Ro3"} <= set(d.large) and d.limit is not None
    assert d.limit_err_db < 1.0 and d.limit_err_deg < 5.0
    # the limit is a pole at the origin times the rest: A0/(1 + s/p1) -> GBW/s
    num, den = d.limit.num_den
    assert den.eval(0) == 0 and num.eval(0) != 0
    one = H.dominance(candidates=["Ro1"])
    assert one.large == ["Ro1"] and one.small == []
    none = H.dominance(candidates=["Rv"])
    assert none.large == [] and none.small == [] and none.limit is None
    assert none.describe().startswith("no symbol can be taken large or small")
