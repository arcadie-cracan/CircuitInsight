"""Design equations from a solved transfer function (analysis/design.py):
relations between symbols, the design moves, and the phase margin as a
formula. Each move is checked against the design equation a hand
analysis prints for the same circuit."""
import math
import warnings

import numpy as np
import pytest
import sympy as sp

from circuitinsight import Analyzer
from circuitinsight.analysis import design
from circuitinsight.analysis.template import template_form
from circuitinsight.engine.mna import MnaError

F = np.logspace(0, 9, 46)
RO = ["Ro1", "Ro2", "Ro3"]


def _r(n, p, q, v):
    return {"name": n, "device_type": "resistor", "terminals": {"p": p, "n": q}, "params": {"r": repr(float(v))}}


def _c(n, p, q, v):
    return {"name": n, "device_type": "capacitor", "terminals": {"p": p, "n": q}, "params": {"c": repr(float(v))}}


def _g(n, p, q, cp, cn, v):
    return {"name": n, "device_type": "vccs", "terminals": {"p": p, "n": q, "cp": cp, "cn": cn}, "params": {"gm": repr(float(v))}}


def _buf(n, out, inp):
    return {"name": n, "device_type": "vcvs", "terminals": {"p": out, "n": "0", "cp": inp, "cn": "0"}, "params": {"gain": "1"}}


def _cin(inst):
    return {"cin_version": "0.1", "design": {"name": "t", "source": {"kind": "hand"}}, "top": "main", "ground": ["0"],
            "definitions": {"main": {"ports": [], "instances": [
                {"name": "VI", "device_type": "vsource", "terminals": {"p": "vi", "n": "0"}}] + inst}}}


def three_stage(kind, cl=10e-12, cc1=3.7e-12, cc2=2.2e-12, gm1=116e-6, gm2=120e-6, gm3=556e-6, rc=0.0, rv=0.0, **ro):
    """Three stages, the second one inverting, with the outer capacitor
    from node 1 to the output and the inner one around the second stage.

    "nr": one resistor R_C from node 1 to the common plate of both capacitors.
    "vf2": each capacitor driven through an ideal follower.
    "vf": the inner capacitor driven through a follower of output resistance R_v.
    "vbor": "vf" with R_C in series with the outer capacitor.
    "nmc": nested Miller, the last stage inverting, both capacitors on the output."""
    ro1, ro2, ro3 = ro.get("ro1", 344e3), ro.get("ro2", 250e3), ro.get("ro3", 53e3)
    if kind == "nmc":
        return _cin([_g("Gm1", "0", "v1", "vi", "0", gm1), _r("Ro1", "v1", "0", ro1),
                     _g("Gm2", "0", "v2", "v1", "0", gm2), _r("Ro2", "v2", "0", ro2),
                     _g("Gm3", "vo", "0", "v2", "0", gm3), _r("Ro3", "vo", "0", ro3), _c("CL", "vo", "0", cl),
                     _c("Cc1", "v1", "vo", cc1), _c("Cc2", "v2", "vo", cc2)])
    inst = [_g("Gm1", "v1", "0", "vi", "0", gm1), _r("Ro1", "v1", "0", ro1),
            _g("Gm2", "v2", "0", "v1", "0", gm2), _r("Ro2", "v2", "0", ro2),
            _g("Gm3", "0", "vo", "v2", "0", gm3), _r("Ro3", "vo", "0", ro3), _c("CL", "vo", "0", cl)]
    if kind == "nr":
        inst += [_r("Rc", "v1", "j", rc), _c("Cc1", "j", "vo", cc1), _c("Cc2", "j", "v2", cc2)]
    elif kind == "vf2":
        inst += [_buf("E1", "b1", "vo"), _c("Cc1", "v1", "b1", cc1), _buf("E2", "b2", "v2"), _c("Cc2", "v1", "b2", cc2)]
    elif kind in ("vf", "vbor"):
        inst += [_buf("E2", "b2", "v2"), _r("Rv", "y", "b2", rv), _c("Cc2", "v1", "y", cc2)]
        inst += ([_c("Cc1", "v1", "vo", cc1)] if kind == "vf" else [_c("Cc1", "v1", "k", cc1), _r("Rc", "k", "vo", rc)])
    return _cin(inst)


def solve(cin, **kw):
    """Every element a symbol; a follower's gain is put back to one, which
    is itself a relation between symbols."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        H = Analyzer.from_cin(cin).tf("VI", "vo", **kw)
    gains = {n: 1 for n in H.symbols if n in ("E1", "E2")}
    return H.constrain(gains) if gains else H


def test_relations_between_symbols():
    H = solve(three_stage("nr", rc=1 / 120e-6))
    y = H.symbols
    L = H.leading(large=RO, limit=True)
    K = L.constrain({"Rc": "1/Gm2"})
    assert "Rc" not in K.symbols and y["Rc"] not in K.expr.free_symbols
    # with R_C = 1/g_m2 the numerator is 1 + s C_C1/g_m2
    n = K.num_den[0]
    assert n.degree() == 1
    assert sp.simplify(n.all_coeffs()[0] / n.all_coeffs()[1] - y["Cc1"] / y["Gm2"]) == 0
    assert K.relations == ["Rc = 1/Gm2"]
    # a parameter takes the value that leaves the numbers where they are
    P = H.constrain({"Gm3": "K*Gm2"})
    assert P.values["K"] == pytest.approx(556 / 120) and "Gm3" not in P.values
    assert P.numeric(F) == pytest.approx(H.numeric(F), rel=1e-9)
    # one without a parameter moves them, and says by how much
    M = H.constrain({"Gm3": "Gm2"})
    assert M.relations == ["Gm3 = Gm2: 0.000556 -> 0.00012"]
    assert abs(M.dc_value()) == pytest.approx(abs(H.dc_value()) * 120 / 556, rel=1e-9)
    with pytest.raises(ValueError):
        H.constrain({"Rc": "Rc/2"})
    with pytest.raises(ValueError):
        H.constrain({"Rx": "1/Gm2"})
    with pytest.raises(ValueError):
        H.constrain({"Gm3": "K*M*Gm2"})


def test_the_nulling_resistor_that_removes_a_zero():
    """R_C = 1/g_m2 takes the s^2 term out of the numerator."""
    H = solve(three_stage("nr", rc=5e3))
    y = H.symbols
    d = design.null_coefficient(H.leading(large=RO, limit=True), "Rc", 2)
    assert sp.simplify(d.expr - 1 / y["Gm2"]) == 0
    assert d.value == pytest.approx(1 / 120e-6) and d.values[0].now == pytest.approx(5e3)
    # on the function with its output resistances the solution has more
    # terms; pruned within the budget it is the same formula
    full = design.null_coefficient(H, "Rc", 2)
    assert sp.simplify(full.expr - 1 / y["Gm2"]) == 0
    assert full.value == pytest.approx(1 / 120e-6, rel=0.05)
    assert len(full.tf.zeros()) == 2 and max(abs(z) for z in full.tf.zeros()) > 1e10
    text = d.describe()
    assert "the s^2 coefficient of the numerator is zero:" in text and "Rc = 1/Gm2 = " in text and "(now " in text
    with pytest.raises(ValueError):
        design.null_coefficient(H, "CL", 2)


def test_two_zeros_put_on_two_poles():
    """A follower's R_v and an outer R_C that cancel both nondominant
    poles: R_v = C_L/(g_m3 C_C1), R_C = C_C2 (C_C1 + C_L)/(g_m3 C_C1^2)."""
    H = solve(three_stage("vbor", cl=500e-12, cc1=11e-12, cc2=0.3e-12, gm1=140e-6, gm2=500e-6, gm3=500e-6, rc=2.56e3, rv=90.1e3,
                          ro1=1e6, ro2=200e3, ro3=40e3))
    y = H.symbols
    L = H.leading(large=RO, limit=True)
    d = design.match_numerator(L, ["Rv", "Rc"])
    got = {v.name: v for v in d.values}
    assert sp.simplify(got["Rv"].expr - y["CL"] / (y["Gm3"] * y["Cc1"])) == 0
    assert sp.simplify(got["Rc"].exact - y["Cc2"] * (y["Cc1"] + y["CL"]) / (y["Gm3"] * y["Cc1"] ** 2)) == 0
    # pruned within the budget, C_C1 goes against the 500 pF load; the line says so and prints the full form
    assert sp.simplify(got["Rc"].expr - y["Cc2"] * y["CL"] / (y["Gm3"] * y["Cc1"] ** 2)) == 0
    assert "[2.2% off the full solution: Cc2*(CL + Cc1)/(Cc1**2*Gm3)]" in got["Rc"].describe()
    assert got["Rv"].value == pytest.approx(90.9e3, rel=1e-3) and got["Rc"].value == pytest.approx(2534, rel=1e-3)
    assert "with them the function is Gm1/(Cc1*s)" in d.describe()
    with pytest.raises(MnaError):
        design.match_numerator(H, ["Rv", "Rc"])          # the dominant pole is still a factor
    with pytest.raises(ValueError):
        design.match_numerator(L, ["Rv"])


def test_an_element_for_a_phase_margin():
    """Two ideal followers: tan(PM) = g_m3 C_C1^2/(g_m1 C_C2 C_L)."""
    H = solve(three_stage("vf2"))
    y = H.symbols
    d = design.for_phase_margin(H, "Cc2", 60)
    want = 556e-6 * 3.7e-12 ** 2 / (116e-6 * 10e-12 * math.tan(math.radians(60)))
    assert d.value == pytest.approx(want, rel=0.03)
    assert d.expr.free_symbols == {y["Gm1"], y["Gm3"], y["Cc1"], y["CL"]}
    assert "a phase margin of 60 deg by tan(PM) = pole 1/GBW" in d.what
    # the exact margin is stated, and is the rule's usual few degrees over
    pm = design.exact_margin(d.tf)
    assert 61 < pm[1] < 64 and f"phase margin {pm[1]:.1f} deg" in d.check
    # the same through a ratio
    p = design.place_pole(H, "Cc2", 2.0)
    assert sp.simplify(p.expr - y["Gm3"] * y["Cc1"] ** 2 / (2 * y["Gm1"] * y["CL"])) == 0
    assert "2 times the GBW" in p.check or "times the GBW" in p.check


def test_a_pair_given_its_damping():
    H = solve(three_stage("nmc", gm1=100e-6, gm2=100e-6, gm3=10e-3, cc1=4e-12, cc2=1e-12, ro3=5e3))
    y = H.symbols
    d = design.set_damping(H, "Cc2")
    # w0^2 = g_m2 g_m3/(C_L C_C2), 2 zeta w0 = g_m3/C_L where g_m3 >> g_m2
    assert sp.simplify(d.expr - 2 * y["Gm2"] * y["CL"] / y["Gm3"]) == 0
    pair = [p for p in d.tf.poles() if abs(p.imag) > 1e-9 * abs(p)]
    assert -pair[0].real / abs(pair[0]) == pytest.approx(0.707, rel=0.04)
    assert "zeta 0.7" in d.check
    with pytest.raises(MnaError):
        design.set_damping(H, "Cc2", pair="pole 0")


def test_a_butterworth_closed_loop():
    """Nested Miller: C_m1 = 4 (g_m1/g_mL) C_L and C_m2 = 2 (g_m2/g_mL) C_L."""
    H = solve(three_stage("nmc", gm1=100e-6, gm2=100e-6, gm3=10e-3, cc1=4e-12, cc2=1e-12, ro3=5e3))
    y = H.symbols
    d = design.butterworth(H.leading(large=RO, limit=True), ["Cc1", "Cc2"])
    got = {v.name: v for v in d.values}
    assert sp.simplify(got["Cc1"].expr - 4 * y["Gm1"] * y["CL"] / y["Gm3"]) == 0
    assert sp.simplify(got["Cc2"].expr - 2 * y["Gm2"] * y["CL"] / y["Gm3"]) == 0
    assert "the pair with zeta 0.5" in d.check and "zeros not counted" in d.check
    with pytest.raises(ValueError):
        design.butterworth(H.leading(large=RO, limit=True), ["Cc1"])


def test_a_zero_put_on_a_pole():
    H = solve(_cin([_g("Gm1", "0", "v1", "vi", "0", 60e-6), _r("Ro1", "v1", "0", 1.3e6), _c("Co1", "v1", "0", 50e-15),
                    _g("Gm2", "vo", "0", "v1", "0", 200e-6), _r("Ro2", "vo", "0", 380e3), _c("CL", "vo", "0", 1.5e-12),
                    _r("Rc", "v1", "y", 8e3), _c("Cc", "y", "vo", 1e-12)]))
    y = H.symbols
    d = design.match_roots(H, "zero 0", "pole 1", "Rc")
    # the zero 1/(C_C (R_C - 1/g_m2)) on the second pole g_m2/C_L: R_C = (1 + C_L/C_C)/g_m2
    assert d.value == pytest.approx((1 + 1.5) / 200e-6, rel=0.1)
    assert y["Gm2"] in d.expr.free_symbols and "% apart" in d.check
    with pytest.raises(ValueError):
        design.match_roots(H, "zero 0", "pole 9", "Rc")


def test_the_phase_margin_as_a_formula():
    H = solve(three_stage("vf", rv=1.8e3))
    t = template_form(H)
    m = design.phase_margin(H, t)
    assert m.text == "PM ~ 90 - atan(GBW/wp1) + atan(GBW/wz0) deg"
    assert any(x.startswith("GBW = Gm1/Cc1 rad/s") for x in m.legend)
    # the formula with the zero is within 2 degrees of the exact margin,
    # which is at a crossover below the GBW
    assert m.value_deg == pytest.approx(66.8, abs=0.5) and m.exact_deg == pytest.approx(68.0, abs=0.5)
    assert m.f_unity_hz < m.gbw_hz
    v = float(sp.N(m.expr.xreplace(H._subs_map())))
    assert v == pytest.approx(m.value_deg, abs=1e-6)
    # tan(PM) by the second pole alone, as a formula
    assert sp.simplify(m.tan_rule - t.poles[1].expr / t.gbw) == 0
    assert "tan(PM) ~ wp1/GBW = " in m.describe() and "the exact margin is" in m.describe()


def _smc(cp2):
    """Three stages, one capacitor C_m from the output to node 1 (Fan et al.
    2005, the SMC without its feed-forward stage): the second and third
    poles are the roots of one quadratic, far apart when C_p2 is small."""
    return _cin([_g("Gm1", "0", "v1", "vi", "0", 274.7e-6), _r("Ro1", "v1", "0", 3.64e6),
                 _g("Gm2", "0", "v2", "v1", "0", 271.1e-6), _r("Ro2", "v2", "0", 49.9e3), _c("Cp2", "v2", "0", cp2),
                 _g("GmL", "vo", "0", "v2", "0", 695.9e-6), _r("RoL", "vo", "0", 25e3), _c("CL", "vo", "0", 120e-12),
                 _c("Cm", "v1", "vo", 7e-12)])


def test_a_pole_of_a_quadratic_is_placed_by_its_split_form():
    """Far from its partner the second pole is c/b, which the designer form
    prints; placing it there gives the paper's (11), C_m = 2 g_m1 C_L/(A_v2
    g_mL), where solving -b/2 + sqrt(b^2/4 - c) gives a square root."""
    H = solve(_smc(20e-15))
    y = H.symbols
    d = design.place_pole(H, "Cm", 2.0)
    assert "by its split form c/b" in d.what
    assert sp.simplify(d.expr - 2 * y["Gm1"] * y["CL"] / (y["Gm2"] * y["GmL"] * y["Ro2"])) == 0
    assert all(q.exp.is_Integer for q in d.expr.atoms(sp.Pow))        # no square root


def test_a_root_is_not_put_on_a_complex_pair():
    """One real root cannot cancel a pair: the move refuses and says what
    does."""
    H = solve(three_stage("nmc", gm1=100e-6, gm2=100e-6, gm3=10e-3, cc1=4e-12, cc2=0.2e-12, ro3=5e3))
    t = template_form(H)
    pair = next(g for g in t.poles if g.damping is not None)
    with pytest.raises(MnaError, match="complex pair"):
        design.match_roots(H, "zero 0", f"pole {pair.index}", "Cc2", form=t)


def test_the_margin_of_an_unstable_loop_is_not_a_margin():
    """A loop with closed-loop poles in the right half-plane has a 0 dB
    crossing and a phase there, but no margin: the formula says it is
    unstable instead (an NMC read as 227 deg)."""
    H = solve(three_stage("nmc", gm1=100e-6, gm2=100e-6, gm3=1e-3, cc1=0.2e-12, cc2=0.2e-12, ro3=5e3))
    A = Analyzer.from_cin(three_stage("nmc", gm1=100e-6, gm2=100e-6, gm3=1e-3, cc1=0.2e-12, cc2=0.2e-12,
                                      ro3=5e3)).tf("VI", "vo", keep=[])
    n, d = A.num_den
    nn = np.array([float(c) for c in n.all_coeffs()])
    dd = np.array([float(c) for c in d.all_coeffs()])
    nn = np.concatenate([np.zeros(len(dd) - len(nn)), nn])
    sign = np.sign(nn[-1] / dd[-1])                    # feedback negative about the dc sign
    assert np.any(np.roots(dd + sign * nn).real > 0)   # the closed loop is unstable
    m = design.phase_margin(H)
    assert m.closed_loop_rhp >= 1
    text = m.describe()
    assert "UNSTABLE" in text and "the exact margin is" not in text
    # and a stable one still reads its margin
    ok = design.phase_margin(solve(three_stage("vf", rv=1.8e3)))
    assert ok.closed_loop_rhp == 0 and "the exact margin is" in ok.describe()


def test_a_function_in_a_papers_variables_and_a_condition_solved_for_one(nested_gmc):
    """The stage frequencies f_i = g_mi/C_mi put in: the nested Gm-C
    amplifier reads as You et al.'s (4), and its stability condition D3,
    solved for f_4, is their (10), f_4 > f_2/(1 - f_1/f_3)."""
    from circuitinsight.analysis.hurwitz import hurwitz_conditions

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        H = nested_gmc().tf("VI", "vo")
    L = H.leading(large=[f"Ro{i}" for i in range(1, 5)], limit=True)
    L = L.constrain({"Gmf1": "Gm1", "Gmf2": "Gm2", "Gmf3": "Gm3"})
    F = L.in_terms(f1="Gm1/Cm1", f2="Gm2/Cm2", f3="Gm3/Cm3", f4="Gm4/CL")
    f = {str(x): x for x in F.expr.free_symbols}
    s = F.s
    want = f["f1"] * f["f2"] * f["f3"] * f["f4"] / (
        s * (f["f2"] * f["f3"] * f["f4"] + f["f3"] * f["f4"] * s + f["f4"] * s ** 2 + s ** 3))
    assert sp.simplify(F.expr - want) == 0
    # the values did not move
    assert abs(complex(F.numeric([1e6])[0]) / complex(L.numeric([1e6])[0]) - 1) < 1e-9
    text = hurwitz_conditions(F, feedback="unity").solve_for("f4")
    assert "D3: f4 > f2*f3/(-f1 + f3)" in text
    with pytest.raises(ValueError):
        L.in_terms(Gm1="Gm2/Cm2")                          # a name the function has


def test_a_design_solution_in_its_limit_is_the_papers_equation():
    """C_m for the second pole at 2 GBW, solved whole, is a square root;
    with C_p2 small it is the paper's (11), C_m = 2 g_m1 C_L/(A_v2 g_mL),
    and says what that costs (Fan et al. 2005)."""
    H = solve(_smc(50e-15))
    d = design.place_pole(H, "Cm", 2.0)
    y = H.symbols
    lim = d.limit(small=["Cp2"])
    assert sp.simplify(lim.expr - 2 * y["Gm1"] * y["CL"] / (y["Gm2"] * y["GmL"] * y["Ro2"])) == 0
    assert "with Cp2 small" in lim.what and "from the full solution" in lim.check
    with pytest.raises(ValueError):
        d.limit()

