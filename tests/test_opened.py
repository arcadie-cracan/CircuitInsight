"""opened=... on Analyzer.tf() and loop_gain(): a 0 V source in a wire
is opened for signals, its n side held at signal ground, without
touching the netlist or the operating point. Checked against the same
circuit built with the wire left out."""
import numpy as np
import pytest

from circuitinsight import Analyzer
from circuitinsight.engine.mna import MnaError

F = np.logspace(0, 9, 91)


def _r(n, p, q, v):
    return {"name": n, "device_type": "resistor", "terminals": {"p": p, "n": q}, "params": {"r": repr(v)}}


def _c(n, p, q, v):
    return {"name": n, "device_type": "capacitor", "terminals": {"p": p, "n": q}, "params": {"c": repr(v)}}


def _g(n, p, q, cp, cn, v):
    """v (v_cp - v_cn) flows out of node p into node q."""
    return {"name": n, "device_type": "vccs", "terminals": {"p": p, "n": q, "cp": cp, "cn": cn}, "params": {"gm": repr(v)}}


def _v(n, p, q):
    return {"name": n, "device_type": "vsource", "terminals": {"p": p, "n": q}}


def nmc(feedback="probe"):
    """A three-stage nested-Miller amplifier in unity feedback, with a
    0 V source in the feedback wire (VP0) and one in series with each
    compensation capacitor. feedback="cut": no wire, the inverting
    input held by a source of its own; "out_held": the same with the
    output held and the input loose. R_in keeps the input node defined
    when it is the loose side."""
    inst = [_v("VI", "in", "0"), _r("Rin", "fb", "0", 1e12),
            _g("Gm1", "0", "v1", "fb", "in", 380e-6), _r("Ro1", "v1", "0", 170e3),
            _g("Gm2", "0", "v2", "v1", "0", 310e-6), _r("Ro2", "v2", "0", 210e3),
            _g("Gm3", "vo", "0", "v2", "0", 1150e-6), _r("Ro3", "vo", "0", 57e3), _c("CL", "vo", "0", 20e-12),
            _v("VP1", "v1", "a1"), _c("Cc1", "a1", "j", 20e-12),
            _v("VP2", "v2", "b1"), _c("Cc2", "b1", "j", 15e-12), _r("Rc", "j", "vo", 870.0)]
    if feedback == "probe":
        inst.append(_v("VP0", "vo", "fb"))
    elif feedback == "cut":
        inst.append(_v("VFB", "fb", "0"))
    else:
        # the output node tied to ground, the input left to R_in
        inst.append(_v("VOUT", "vo", "0"))
    return {"cin_version": "0.1", "design": {"name": "nmc", "source": {"kind": "hand"}}, "top": "main", "ground": ["0"],
            "definitions": {"main": {"ports": [], "instances": inst}}}


def test_inner_loop_with_the_outer_loop_opened():
    closed, cut = Analyzer.from_cin(nmc()), Analyzer.from_cin(nmc("cut"))
    for probe in ("VP1", "VP2"):
        got = closed.loop_gain(probe, keep=[], opened=["VP0"]).numeric(F)
        want = cut.loop_gain(probe, keep=[]).numeric(F)
        assert got == pytest.approx(want, rel=1e-9)
    # with the wire in place the same probe reads another function: the
    # return ratio of C_C1 in an amplifier that is unstable without it
    T_in = closed.loop_gain("VP1", keep=[])
    T_cut = closed.loop_gain("VP1", keep=[], opened="VP0")
    assert np.max(np.abs(T_in.numeric(F) / T_cut.numeric(F) - 1)) > 0.5
    assert all(p.real < 0 for p in T_cut.poles())


def test_open_loop_gain_from_the_closed_netlist():
    closed, cut = Analyzer.from_cin(nmc()), Analyzer.from_cin(nmc("cut"))
    A = closed.tf("VI", "vo", keep=[], opened=["VP0"])
    assert A.numeric(F) == pytest.approx(cut.tf("VI", "vo", keep=[]).numeric(F), rel=1e-9)
    assert abs(A.dc_value()) == pytest.approx(380e-6 * 170e3 * 310e-6 * 210e3 * 1150e-6 * 57e3, rel=1e-9)
    assert abs(closed.tf("VI", "vo", keep=[]).dc_value()) == pytest.approx(1.0, rel=1e-3)
    # symbols kept, and the default route untouched afterwards
    As = closed.tf("VI", "vo", keep=["Gm1", "Cc1"], opened=["VP0"])
    assert {"Gm1", "Cc1"} <= {str(x) for x in As.expr.free_symbols}
    assert As.numeric(F) == pytest.approx(A.numeric(F), rel=1e-9)


def test_the_held_side_can_be_named():
    closed = Analyzer.from_cin(nmc())
    # holding the output instead: nothing reaches the output node
    got = closed.loop_gain("VP1", keep=[], opened={"VP0": "vo"}).numeric(F)
    want = Analyzer.from_cin(nmc("out_held")).loop_gain("VP1", keep=[]).numeric(F)
    assert got == pytest.approx(want, rel=1e-6)
    default = closed.loop_gain("VP1", keep=[], opened={"VP0": "fb"}).numeric(F)
    assert default == pytest.approx(closed.loop_gain("VP1", keep=[], opened=["VP0"]).numeric(F), rel=1e-12)


def test_refusals():
    an = Analyzer.from_cin(nmc())
    with pytest.raises(MnaError):
        an.loop_gain("VP1", keep=[], opened=["VP1"])          # the probe itself
    with pytest.raises(MnaError):
        an.loop_gain("VP1", keep=[], opened=["Rc"])           # not a 0 V source
    with pytest.raises(MnaError):
        an.loop_gain("VP1", keep=[], opened={"VP0": "v2"})    # not one of its nets
    with pytest.raises(MnaError):
        an.tf("VI", "vo", keep=[], opened=["VI"])             # the input
