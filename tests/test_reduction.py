"""A model brought down to the order a hand analysis works at
(analysis/reduction.py): a pole-zero doublet dropped, each side read as
the product of its runs of coefficients. The circuit is Lee and Mok 2003,
Fig. 5(b), whose closed loop (5) is a cubic where the
model is of order four."""
import warnings

import numpy as np
import pytest
import sympy as sp

from circuitinsight import Analyzer
from circuitinsight.analysis import design
from circuitinsight.engine.mna import MnaError

PI2 = 2 * np.pi
CL, CA, CM = 120e-12, 7e-12, 3e-12
GM1 = PI2 * 4.5e6 * CA
GM3 = 4 * GM1 * CL / 88e-12
GM2 = 11e-12 * GM3 / (2 * CL)
C1 = CA ** 2 * (GM3 - GM2) / (2 * GM1 * CL)


def _g(n, p, q, cp, cn, v):
    return {"name": n, "device_type": "vccs", "terminals": {"p": p, "n": q, "cp": cp, "cn": cn}, "params": {"gm": repr(v)}}


def _r(n, p, q, v):
    return {"name": n, "device_type": "resistor", "terminals": {"p": p, "n": q}, "params": {"r": repr(v)}}


def _c(n, p, q, v):
    return {"name": n, "device_type": "capacitor", "terminals": {"p": p, "n": q}, "params": {"c": repr(v)}}


def affc():
    """Fig. 5(b): three stages, C_m around the last two, the feed-forward
    g_mf, and the active feedback g_ma in series with C_a."""
    inst = [{"name": "VI", "device_type": "vsource", "terminals": {"p": "in", "n": "0"}},
            _g("Gm1", "v2", "0", "in", "0", GM1), _r("R1", "v2", "0", 1e6), _c("C1", "v2", "0", C1),
            _g("Gm2", "0", "v3", "v2", "0", GM2), _r("R2", "v3", "0", 500e3),
            _g("Gm3", "vo", "0", "v3", "0", GM3), _r("RL", "vo", "0", 25e3), _c("CL", "vo", "0", CL),
            _c("Cm", "v3", "vo", CM), _c("Ca", "vo", "va", CA), _g("Gma", "va", "v2", "va", "0", 4 * GM1),
            _g("Gmf", "vo", "0", "v2", "0", GM3)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return Analyzer.from_cin({"cin_version": "0.1", "top": "main", "ground": ["0"],
                                  "definitions": {"main": {"ports": [], "instances": inst}}}).tf("VI", "vo")


def _doublet(H):
    from circuitinsight.analysis.template import template_form

    f = template_form(H)
    z = min((g for g in f.zeros if g.damping is None), key=lambda g: g.f_hz)
    p = min((g for g in f.poles if g.index > 0), key=lambda g: abs(g.f_hz / z.f_hz - 1))
    return f"pole {p.index}", f"zero {z.index}"


def test_a_doublet_is_dropped_and_the_rest_kept():
    H = affc()
    pole, zero = _doublet(H)
    r = H.drop(poles=[pole], zeros=[zero])
    assert r.order == (1, 3)
    assert r.apart == pytest.approx(0.23, abs=0.02)            # 2.86 and 3.52 MHz
    assert r.kept_error < 0.2 and "apart" in r.describe()
    # the dc value is exact, the dominant pole within a few percent, and the
    # other zero, an exact factor of the numerator, is kept exact
    dc0 = complex(H.numeric([1e-3])[0])
    dc1 = complex(r.tf.numeric([1e-3])[0])
    assert abs(dc1 / dc0 - 1) < 1e-6
    p0 = sorted(abs(x) for x in H.poles())[0]
    p1 = sorted(abs(x) for x in r.tf.poles())[0]
    assert p1 == pytest.approx(p0, rel=0.03)
    assert [abs(z) for z in r.tf.zeros()] == pytest.approx([abs(H.zeros()[-1])], rel=1e-9)


def test_the_reduced_model_takes_the_butterworth_conditions_of_a_cubic():
    """Of order four the closed loop has no Butterworth move; reduced, it
    gives the paper's (11) g_ma = 4 g_m1 where C_L >> C_a."""
    H = affc()
    pole, zero = _doublet(H)
    L = H.drop(poles=[pole], zeros=[zero]).tf.leading(large=["R1", "R2", "RL"], limit=True)
    with pytest.raises(MnaError):
        design.butterworth(H.leading(large=["R1", "R2", "RL"], limit=True), ["Gma", "C1"])
    d = design.butterworth(L, ["Gma", "C1"])
    gma = next(v for v in d.values if v.name == "Gma")
    y = {str(x): x for x in gma.expr.free_symbols}
    assert set(y) == {"CL", "Gm1", "Ca", "Gm3"}
    limit = sp.limit(gma.expr / y["Gm1"], y["CL"], sp.oo)
    assert float(limit) == pytest.approx(4.0)
    assert gma.value == pytest.approx(4 * (CL * GM1 - CA * GM3 / 4) / (CL + CA), rel=1e-3)


def test_one_root_of_a_pair_is_not_dropped():
    H = affc()
    from circuitinsight.analysis.template import template_form

    pair = next(g for g in template_form(H).poles if g.damping is not None)
    with pytest.raises(MnaError, match="pair"):
        H.drop(poles=[pair.f_hz * 1.0])
    with pytest.raises(ValueError):
        H.drop()
