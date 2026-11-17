"""Slew balance from the operating point (analysis/slew.py): the roles
of the devices at each node, which capacitors reach the output, and the
warning when the output stage is the slow one.

The three-stage amplifier is a SKY130 re-design after Cannizzaro et
al. 2007, with its operating-point currents typed in. In Spectre its
class-A version with 30 uA in the output stage does not settle after a
200 mV step; with 81 uA it does, and so does the class-AB version."""
import math

import pytest

from circuitinsight.adapters.cin import flatten, parse_cin
from circuitinsight.analysis.slew import SlewError, slew_report


def _two(n, t, p, q, **params):
    d = {"name": n, "device_type": t, "terminals": {"p": p, "n": q}}
    if params:
        d["params"] = {k: repr(v) for k, v in params.items()}
    return d


def _mos(n, pol, d, g, s, b):
    return {"name": n, "device_type": "mosfet", "terminals": {"d": d, "g": g, "s": s, "b": b}, "params": {"polarity": pol}}


def _vcvs(n, p, cp):
    return {"name": n, "device_type": "vcvs", "terminals": {"p": p, "n": "0", "cp": cp, "cn": "0"}, "params": {"gain": "1"}}


def _flat(inst):
    return flatten(parse_cin({"cin_version": "0.1", "design": {"name": "t", "source": {"kind": "hand"}}, "top": "main",
                              "ground": ["0"], "definitions": {"main": {"ports": [], "instances": inst}}}))


def three_stage(class_ab=False, i3=30.3e-6, cc1=8.09e-12, cc2=7.76e-12):
    """An NMOS pair with a PMOS mirror (v1), a PMOS common-source stage
    with an NMOS mirror and a PMOS load (v2), an NMOS output device
    with a PMOS load that is a current source, or driven from v1."""
    inst = [
        _two("VDD", "vsource", "vdd", "0"), _two("VIN", "vsource", "inp", "0"), _two("IB", "isource", "vdd", "vbn"),
        _vcvs("EBN", "vbnb", "vbn"), _vcvs("EBP", "vbpb", "vbp"),
        _two("IP1", "vsource", "v1", "a1"), _two("IP2", "vsource", "v2", "b1"), _two("IPRB", "vsource", "vo", "fb"),
        _two("CL", "capacitor", "vo", "0", c=10e-12),
        _two("CC1", "capacitor", "a1", "j", c=cc1), _two("CC2", "capacitor", "b1", "j", c=cc2), _two("RC", "resistor", "j", "vo", r=2065.0),
        _mos("M0", "n", "t1", "vbnb", "0", "0"),
        _mos("M1", "n", "n3", "fb", "t1", "0"), _mos("M2", "n", "v1", "inp", "t1", "0"),
        _mos("M3", "p", "n3", "n3", "vdd", "vdd"), _mos("M4", "p", "v1", "n3", "vdd", "vdd"),
        _mos("M9", "p", "n10", "v1", "vdd", "vdd"),
        _mos("M10", "n", "n10", "n10", "0", "0"), _mos("M11", "n", "v2", "n10", "0", "0"),
        _mos("M13", "p", "v2", "vbpb", "vdd", "vdd"),
        _mos("M20", "n", "vo", "v2", "0", "0"),
        _mos("M21", "p", "vo", "v1" if class_ab else "vbpb", "vdd", "vdd"),
        _mos("MBN", "n", "vbn", "vbn", "0", "0"), _mos("MBN2", "n", "vbp", "vbn", "0", "0"), _mos("MBP", "p", "vbp", "vbp", "vdd", "vdd"),
    ]
    ids = {"M0": 18.2e-6, "M1": 9.1e-6, "M2": 9.1e-6, "M3": 9.1e-6, "M4": 9.1e-6, "M9": 10.1e-6, "M10": 10.1e-6,
           "M11": 10.16e-6, "M13": 10.16e-6, "M20": i3, "M21": i3, "MBN": 2e-6, "MBN2": 2.03e-6, "MBP": 2.03e-6}
    # NMOS currents positive, PMOS negative, as a simulator reports them
    op = {k: {"ids": (-v if k in ("M3", "M4", "M9", "M13", "M21", "MBP") else v)} for k, v in ids.items()}
    return _flat(inst), op


def _by_node(rep):
    return {n.node: n for n in rep.nodes}


def test_class_a_output_stage_is_the_slow_one():
    flat, op = three_stage()
    rep = slew_report(flat, op, "vo", inp="VIN")
    n = _by_node(rep)
    assert set(n) == {"vo", "v1", "v2"}
    # the pair can steer its whole tail either way; the second stage's
    # load is a current source, its mirror is driven; the output device
    # can turn on hard, its load cannot
    assert (n["v1"].i_up, n["v1"].i_down) == pytest.approx((18.2e-6, 18.2e-6))
    assert n["v2"].i_up == pytest.approx(10.16e-6) and n["v2"].i_down == math.inf
    assert n["vo"].i_up == pytest.approx(30.3e-6) and n["vo"].i_down == math.inf
    # the far plates sit behind the nulling resistor and the probes
    assert n["vo"].cap_f == pytest.approx(10e-12 + 8.09e-12 + 7.76e-12)
    assert n["v1"].cap_f == pytest.approx(8.09e-12) and n["v2"].cap_f == pytest.approx(7.76e-12)
    assert rep.rise == pytest.approx(30.3e-6 / 25.85e-12)           # 1.17 V/us, the output node
    assert rep.fall == pytest.approx(10.16e-6 / 7.76e-12)           # 1.31 V/us, node v2
    assert n["v1"].rise == pytest.approx(18.2e-6 / 8.09e-12)        # 2.25 V/us
    (w,) = rep.warnings()
    assert "output rising" in w and "v1" in w
    text = "\n".join(rep.describe())
    assert "set by the output node vo" in text and "slew imbalance" in text


def test_enough_output_current_or_class_ab_balances_it():
    flat, op = three_stage(i3=80.8e-6, cc1=3.867e-12, cc2=2.378e-12)
    rep = slew_report(flat, op, "vo", inp="VIN")
    assert rep.warnings() == []
    assert rep.rise == pytest.approx(18.2e-6 / 3.867e-12)           # the first stage decides
    flat, op = three_stage(class_ab=True, i3=29.06e-6, cc1=4.226e-12, cc2=2.041e-12)
    rep = slew_report(flat, op, "vo", inp="VIN")
    n = _by_node(rep)
    assert n["vo"].i_up == math.inf and n["vo"].i_down == math.inf  # both output devices are driven
    assert rep.warnings() == []
    assert rep.rise == pytest.approx(18.2e-6 / 4.226e-12)


def test_capacitive_feedback_loads_the_output_in_series():
    """A two-stage amplifier in a switched-capacitor gain stage: the
    summing node has no device current, so C_f loads the output in
    series with C_s; the 100 GOhm bias resistor is not a path. The tail
    is an ideal source: the pair steers what its sources carry."""
    inst = [
        _two("VDD", "vsource", "vdd", "0"), _two("VINP", "vsource", "inp", "0"), _two("VIN", "vsource", "vi", "0"),
        _two("ITAIL", "isource", "t1", "0"), _two("IB", "isource", "vdd", "vbn"),
        _two("CS", "capacitor", "vi", "x", c=1e-12), _two("CF", "capacitor", "x", "vo", c=1e-12), _two("CO", "capacitor", "vo", "0", c=1e-12),
        _two("RDC", "resistor", "x", "vo", r=1e11),
        _two("RC", "resistor", "v1", "y", r=3685.0), _two("CC", "capacitor", "y", "vo", c=0.772e-12),
        _mos("M1", "n", "n3", "x", "t1", "0"), _mos("M2", "n", "v1", "inp", "t1", "0"),
        _mos("M3", "p", "n3", "n3", "vdd", "vdd"), _mos("M4", "p", "v1", "n3", "vdd", "vdd"),
        _mos("M6", "p", "vo", "v1", "vdd", "vdd"), _mos("M7", "n", "vo", "vbn", "0", "0"),
        _mos("MBN", "n", "vbn", "vbn", "0", "0"),
    ]
    op = {"M1": {"ids": 4.55e-6}, "M2": {"ids": 4.56e-6}, "M3": {"ids": -4.55e-6}, "M4": {"ids": -4.56e-6},
          "M6": {"ids": -20.6e-6}, "M7": {"ids": 20.6e-6}, "MBN": {"ids": 2e-6}}
    rep = slew_report(_flat(inst), op, "vo", inp="VIN")
    n = _by_node(rep)
    assert set(n) == {"vo", "v1"}
    assert n["vo"].cap_f == pytest.approx(1e-12 + 0.5e-12 + 0.772e-12)
    # down: M2 takes the whole tail; up: the mirror passes it on in its own ratio
    assert n["v1"].i_down == pytest.approx(9.11e-6)
    assert n["v1"].i_up == pytest.approx(9.11e-6 * 4.56 / 4.55)
    assert n["vo"].i_up == math.inf and n["vo"].i_down == pytest.approx(20.6e-6)
    assert rep.fall == pytest.approx(20.6e-6 / 2.272e-12)


def test_refusals():
    flat, op = three_stage()
    with pytest.raises(SlewError):
        slew_report(flat, op, "vdd", inp="VIN")           # a supply does not slew
    with pytest.raises(SlewError):
        slew_report(flat, {}, "vo", inp="VIN")            # no currents to read
    with pytest.raises(SlewError):
        slew_report(flat, op, "n10", inp="VIN")           # no capacitor on that net
