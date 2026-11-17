"""The designer form's formulas beyond one line per root: GBW as a
formula, a pair's damping, the split forms of a wide real pair, two
coupled roots read as a pair, and the factored form with its order
reduction (analysis/template.py)."""
import json
import warnings
from pathlib import Path

import numpy as np
import pytest
import sympy as sp

from circuitinsight import Analyzer
from circuitinsight.analysis.template import factored_form, template_form

FIX = Path(__file__).resolve().parent / "fixtures"


def _r(n, p, q, v):
    return {"name": n, "device_type": "resistor", "terminals": {"p": p, "n": q}, "params": {"r": repr(v)}}


def _c(n, p, q, v):
    return {"name": n, "device_type": "capacitor", "terminals": {"p": p, "n": q}, "params": {"c": repr(v)}}


def _l(n, p, q, v):
    return {"name": n, "device_type": "inductor", "terminals": {"p": p, "n": q}, "params": {"l": repr(v)}}


def _g(n, p, q, cp, cn, v):
    return {"name": n, "device_type": "vccs", "terminals": {"p": p, "n": q, "cp": cp, "cn": cn}, "params": {"gm": repr(v)}}


def _cin(inst):
    return {"cin_version": "0.1", "design": {"name": "t", "source": {"kind": "hand"}}, "top": "main", "ground": ["0"],
            "definitions": {"main": {"ports": [], "instances": [
                {"name": "VI", "device_type": "vsource", "terminals": {"p": "vi", "n": "0"}}] + inst}}}


def miller(rc=5e3):
    """A two-stage Miller amplifier with a nulling resistor."""
    return _cin([_g("Gm1", "0", "v1", "vi", "0", 60e-6), _r("Ro1", "v1", "0", 1.3e6), _c("Co1", "v1", "0", 50e-15),
                 _g("Gm2", "vo", "0", "v1", "0", 200e-6), _r("Ro2", "vo", "0", 380e3), _c("CL", "vo", "0", 1.5e-12),
                 _r("Rc", "v1", "y", rc), _c("Cc", "y", "vo", 1e-12)])


def solve(cin, out="vo", **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return Analyzer.from_cin(cin).tf("VI", out, **kw)


def val(e, H):
    return complex(sp.N(e.xreplace(H._subs_map())))


def test_gbw_is_a_formula():
    H = solve(miller())
    y = H.symbols
    t = template_form(H)
    assert sp.simplify(t.gbw - y["Gm1"] / y["Cc"]) == 0
    assert t.gbw_kind == "A0 x dominant pole" and t.gbw_displacement < 0.05
    # the number beside it is still the product with the exact root
    assert t.gbw_hz == pytest.approx(abs(t.dc_gain_value) * t.poles[0].f_hz)
    assert abs(val(t.gbw, H)) / (2 * np.pi) == pytest.approx(t.gbw_hz, rel=0.05)
    assert "GBW ~ Gm1/Cc rad/s = " in t.describe()


def test_gbw_of_an_integrator_and_of_a_response_that_is_zero_at_dc():
    H = solve(miller())
    y = H.symbols
    L = H.leading(large=["Ro1", "Ro2"], limit=True)         # a pole at the origin
    t = template_form(L)
    assert sp.simplify(t.gbw - y["Gm1"] / y["Cc"]) == 0
    assert t.gbw_kind.startswith("an integrator")
    assert t.gbw_hz == pytest.approx(60e-6 / 1e-12 / (2 * np.pi), rel=1e-6)

    # a high-pass section, then a gain stage: flat from 1/(R1 C1) to 1/(R2 C2)
    B = solve(_cin([_c("C1", "vi", "a", 1e-6), _r("R1", "a", "0", 1e3),
                    _g("Gm", "0", "vo", "a", "0", 1e-3), _r("R2", "vo", "0", 100e3), _c("C2", "vo", "0", 1e-12)]))
    t = template_form(B)
    assert t.dc_gain_value == 0
    assert sp.simplify(t.gbw - B.symbols["Gm"] / B.symbols["C2"]) == 0
    assert t.gbw_kind.startswith("the flat gain")
    assert t.gbw_hz == pytest.approx(1e-3 / 1e-12 / (2 * np.pi), rel=1e-3)
    assert "GBW ~ Gm/C2 rad/s" in t.describe()


def test_a_numeric_solve_keeps_the_number():
    t = template_form(solve(miller(), keep=[]))
    assert t.gbw is None and t.gbw_hz > 1e6
    assert "(A0 x dominant pole)" in t.describe()


def test_damping_of_a_pair_as_one_square_root():
    H = solve(_cin([_r("R", "vi", "a", 20.0), _l("L", "a", "vo", 1e-6), _c("C", "vo", "0", 1e-9)]))
    y = H.symbols
    p = template_form(H).poles[0]
    assert p.damping == pytest.approx(0.316, rel=1e-2)
    assert sp.simplify(p.zeta_expr ** 2 - y["C"] * y["R"] ** 2 / (4 * y["L"])) == 0
    assert abs(val(p.zeta_expr, H)) == pytest.approx(p.damping, rel=1e-6)
    assert ", zeta = sqrt(" in p.describe()
    # a damping of several terms is not printed a second time as a quotient
    q = next(x for x in template_form(solve(miller(rc=0.0))).poles + template_form(solve(miller(rc=0.0))).zeros)
    assert ", zeta = (" not in q.describe()


def test_split_forms_of_a_wide_real_pair():
    """Two RC sections 7.7 times apart: no single ratio is within 5 %,
    so the pair is read from its quadratic, with c/b and b beside it."""
    H = solve(_cin([_r("R1", "vi", "m", 1e3), _c("C1", "m", "0", 1e-6), _r("R2", "m", "vo", 1e3), _c("C2", "vo", "0", 0.2e-6)]))
    t = template_form(H)
    p0, p1 = t.poles
    assert p0.quad_b is not None and p0.partner == 1 and p1.partner == 0
    text = p0.describe()
    assert "apart by a factor 7.67" in text and "c/b = " in text and " and b = " in text
    assert "apart by a factor" not in p1.describe()          # said once
    b, c = val(p0.quad_b, H).real, val(p0.quad_c, H).real
    w = sorted(2 * np.pi * x.f_hz for x in (p0, p1))
    assert c / b == pytest.approx(w[0], rel=0.13) and b == pytest.approx(w[1], rel=0.14)


@pytest.fixture(scope="module")
def coupled():
    cin = json.loads((FIX / "three_stage_qr.cin.json").read_text(encoding="utf-8"))
    names = {i["name"] for i in cin["definitions"]["main"]["instances"]} - {"VI"}
    H = solve(cin, keep=sorted(names))
    return H, template_form(H)


def test_two_coupled_roots_read_as_a_pair(coupled):
    """The nondominant pair is crowded by the damping branch's pole, so no
    three coefficients of the full denominator hold it. Its own quadratic
    does, and is printed as w0 and 2*zeta*w0, each with its error."""
    H, t = coupled
    y = H.symbols
    p = t.poles[1]
    assert p.damping == pytest.approx(0.219, rel=1e-2)
    assert p.cluster is None and p.expr is not None and p.full_model and p.reliable
    assert y["Gm2"] in p.expr.free_symbols and y["Gm3"] in p.expr.free_symbols
    assert abs(val(p.expr, H)) / (2 * np.pi) == pytest.approx(p.f_hz, rel=0.05)
    assert p.displacement < 0.05 and 0.05 < p.zeta_displacement < 0.25
    text = p.describe()
    assert "w0 = sqrt(" in text and "off the full model" in text and "coupled" not in text
    assert f"(zeta {p.zeta_displacement * 100:.2g}% off)" in text


def test_factored_form_and_order_reduction():
    H = solve(miller())
    t = template_form(H)
    f = factored_form(H, t)
    assert f.head == "H(s) ~ A0 / ((1 + s/wp0)(1 + s/wp1)(1 + s/wp2))"
    assert f.dropped == [] and f.cancelled == []          # R_C = 1/g_m2: the zero is at infinity
    assert f.err_db < 1.0 and f.err_deg < 5.0
    assert any(x.startswith("A0 = ") for x in f.legend) and any(x.startswith("wp1 = ") for x in f.legend)
    assert "GBW = Gm1/Cc rad/s" in f.integrator
    # the product is a function of s that does what the text says
    freq = np.logspace(np.log10(f.band_hz[0]), np.log10(f.band_hz[1]), 41)
    s = H.s
    g = sp.lambdify(s, f.expr.xreplace(H._subs_map()), "numpy")(2j * np.pi * freq)
    r = g / H.numeric(freq)
    assert np.max(np.abs(20 * np.log10(np.abs(r)))) == pytest.approx(f.err_db, abs=0.05)
    # a narrower band needs fewer roots, and says which it left out
    n = factored_form(H, t, fmax=1e5)
    assert n.head == "H(s) ~ A0 / (1 + s/wp0)" and len(n.dropped) == 2
    assert n.err_db < 1.0 and n.err_deg < 5.0
    assert "left out: " in n.describe()


def test_factored_form_cancels_a_doublet():
    """A series R2, C branch behind a small R1: its pole and zero are 1 %
    apart, and only the load capacitor's pole is left."""
    H = solve(_cin([_r("R1", "vi", "vo", 10.0), _r("R2", "vo", "x", 1e3), _c("C", "x", "0", 1e-6), _c("CL", "vo", "0", 16e-6)]))
    t = template_form(H)
    assert len(t.poles) == 2 and len(t.zeros) == 1
    f = factored_form(H, t, fmax=1e4)
    assert len(f.cancelled) == 1 and "pole 0 and zero 0" in f.cancelled[0]
    assert f.head == "H(s) ~ A0 / (1 + s/wp1)"
    assert f.err_db < 1.0 and f.err_deg < 5.0
    assert "cancelled: pole 0 and zero 0" in f.describe()


def test_a_coefficient_that_cancels_at_the_values_leaves_no_root():
    """R_C = 1/g_m2 to the last bit: the s^2 coefficient of the numerator
    is 1e-20 of its terms, not zero, and used to give a zero at 1e22 Hz
    with a line of its own."""
    cin = _cin([_g("Gm1", "0", "v1", "vi", "0", 60e-6), _r("Ro1", "v1", "0", 1.3e6), _c("Co1", "v1", "0", 50e-15),
                _g("Gm2", "vo", "0", "v1", "0", 1e-3), _r("Ro2", "vo", "0", 380e3), _c("CL", "vo", "0", 1.5e-12),
                _r("Rc", "v1", "y", 1e3), _c("Cc", "y", "vo", 1e-12)])
    H = solve(cin)
    for T in (H, H.leading(large=["Ro1", "Ro2"])):
        t = template_form(T)
        assert all(z.f_hz < 1e15 for z in t.zeros)
        assert "e+2" not in t.describe()
        f = factored_form(T, t)
        assert f.err_db < 1.0 and "e+2" not in f.describe()


def _cascode_load(gm1):
    """A gain stage into a node loaded by R_b and a cascode: the output
    resistance is R_b || g_m1 r_o1 r_o2."""
    return solve(_cin([_g("Gm2", "y", "0", "vi", "0", 100e-6), _r("Rb", "y", "0", 5e6),
                       _g("Gm1", "y", "x", "0", "x", gm1), _r("Ro1", "y", "x", 200e3), _r("Ro2", "x", "0", 300e3),
                       _c("Cy", "y", "0", 1e-12)]), out="y")


def test_formulas_are_printed_with_parallel_combinations():
    t = template_form(_cascode_load(200e-6))
    text = t.describe()
    assert "A0 = -Gm2*(Rb || Gm1*Ro1*Ro2)" in text
    assert "~ 1/(Cy*(Rb || Gm1*Ro1*Ro2)) rad/s (1.2% off)" in text
    assert t.dc_shorter is None and t.poles[0].shorter is None
    f = factored_form(_cascode_load(200e-6), t)
    assert "A0 = -Gm2*(Rb || Gm1*Ro1*Ro2)" in f.legend[0]
    assert any(x.startswith("wp0 = 1/(Cy*(Rb || Gm1*Ro1*Ro2)) rad/s") for x in f.legend)


def test_the_next_shorter_form_is_printed_with_its_error():
    """With g_m1 r_o1 = 10 the hand form is 9 % off: the 5 % budget keeps
    more terms, and the line adds the shorter form and what it costs."""
    H = _cascode_load(50e-6)
    y = H.symbols
    t = template_form(H)
    p = t.poles[0]
    assert p.displacement < 0.05 and 0.05 < p.shorter_displacement < 0.15
    hand = (y["Gm1"] * y["Ro1"] * y["Ro2"] + y["Rb"]) / (y["Cy"] * y["Gm1"] * y["Rb"] * y["Ro1"] * y["Ro2"])
    assert sp.simplify(p.shorter - hand) == 0
    assert abs(abs(val(p.shorter, H)) / (2 * np.pi * p.f_hz) - 1) == pytest.approx(p.shorter_displacement, abs=1e-6)
    assert "; shorter: 1/(Cy*(Rb || Gm1*Ro1*Ro2)) (9.8% off)" in p.describe()
    assert 0.05 < t.dc_shorter_displacement < 0.15
    assert "; shorter: -Gm2*(Rb || Gm1*Ro1*Ro2) (8.9% off)" in t.describe()


def test_a_shorter_form_inside_the_budget_is_the_formula():
    """At a 2 % budget the greedy pruning stops at a term whose removal
    alone costs more; with another's it costs 1.2 %. The shorter form is
    then the formula, not an addition."""
    t = template_form(_cascode_load(200e-6), budget=0.02)
    p = t.poles[0]
    assert p.shorter is None and p.displacement < 0.02
    assert "~ 1/(Cy*(Rb || Gm1*Ro1*Ro2)) rad/s (1.2% off)" in p.describe()
