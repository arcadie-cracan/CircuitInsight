"""Step response and settling time from the poles and zeros
(analysis/stepresponse.py): closed forms for one pole, a complex pair,
a pole-zero doublet and a repeated pole; the frozen slow roots of an
AC-coupled response; and a circuit built through the Analyzer."""
import math

import numpy as np
import pytest
import sympy as sp

from circuitinsight import Analyzer
from circuitinsight.analysis.stepresponse import (StepResponseError,
                                                  step_from_roots)
from circuitinsight.engine.mna import TransferFunction

S = sp.Symbol("s")


def _tf(expr) -> TransferFunction:
    return TransferFunction(expr=sp.sympify(expr), values={}, symbols={}, s=S)


def test_one_pole():
    w = 2 * math.pi * 1e6
    tf = _tf(3 / (1 + S / sp.Float(w)))
    sr = tf.step_response()
    assert sr.final == pytest.approx(3.0)
    t = np.linspace(0, 2e-6, 201)
    assert sr.y(t) == pytest.approx(3 * (1 - np.exp(-w * t)), abs=1e-12)
    assert tf.step(t) == pytest.approx(sr.y(t))
    for eps in (1e-2, 1e-3, 1e-4):
        assert tf.settling_time(eps) == pytest.approx(math.log(1 / eps) / w, rel=1e-9)
    assert len(sr.modes) == 1 and not sr.modes[0].paired
    assert sr.modes[0].amplitude.real == pytest.approx(1.0)
    assert sr.overshoot() == (0.0, 0.0)


def test_complex_pair_against_the_closed_form():
    wn, zeta = 2 * math.pi * 1e5, 0.4
    tf = _tf(1 / (1 + 2 * zeta * S / sp.Float(wn) + S ** 2 / sp.Float(wn) ** 2))
    sr = tf.step_response()
    wd = wn * math.sqrt(1 - zeta ** 2)
    t = np.linspace(0, 60 / wn, 2001)
    want = 1 - np.exp(-zeta * wn * t) * (np.cos(wd * t) + zeta * wn / wd * np.sin(wd * t))
    assert sr.y(t) == pytest.approx(want, abs=1e-10)
    (m,) = sr.modes
    assert m.paired and m.zeta == pytest.approx(zeta)
    peak, tpk = sr.overshoot()
    assert peak == pytest.approx(math.exp(-math.pi * zeta / math.sqrt(1 - zeta ** 2)), rel=1e-4)
    assert tpk == pytest.approx(math.pi / wd, rel=1e-3)
    # the settling time is the last crossing of the band, inside the envelope's
    ts = sr.settling_time(1e-3)
    assert abs(sr.error([ts])[0]) == pytest.approx(1e-3, rel=1e-6)
    later = np.linspace(ts * 1.0001, 5 * ts, 4001)
    assert np.all(np.abs(sr.error(later)) <= 1e-3)
    assert ts <= m.clears_at(1e-3)


def test_doublet_leaves_a_slow_mode_the_margin_does_not_show():
    """An integrator with a doublet at K_z times its unity-gain
    frequency, displaced by delta, closed in unity feedback (Giustolisi
    & Palumbo 2019, eq. (10)). The slow mode's
    amplitude is about -K_z delta and it sets the settling time once
    the band is below it."""
    kz, d = 0.1, 0.1
    T = (1 + S / sp.Float(kz)) / (S * (1 + (1 + d) * S / sp.Float(kz)))
    tf = _tf(sp.cancel(T / (1 + T)))
    sr = tf.step_response()
    A = (kz + 1) / (2 * (1 + d))
    B = math.sqrt((kz + 1) ** 2 - 4 * (1 + d) * kz) / (2 * (1 + d))
    C = (kz - 1) / (2 * (1 + d))
    t = np.linspace(0, 80, 4001)
    assert sr.error(t) == pytest.approx(np.exp(-A * t) * (np.cosh(B * t) + C / B * np.sinh(B * t)), abs=1e-12)
    slow = sr.modes[0]
    assert slow.rate == pytest.approx(A - B)
    assert slow.amplitude.real == pytest.approx((1 + C / B) / 2)
    assert slow.amplitude.real == pytest.approx(-kz * d, rel=0.3)
    # at 1 % the fast mode still decides; at 0.1 % the slow one does
    assert sr.limiting_mode(1e-2) is not slow
    assert sr.limiting_mode(1e-3) is slow
    assert sr.settling_time(1e-3) > 3 * math.log(1000)
    text = "\n".join(sr.describe(1e-3))
    assert "settles to 1" in text and "amplitude" in text


def test_repeated_poles_are_one_mode_with_a_polynomial():
    """Equal or nearly equal poles have amplitudes of order one over
    their spacing that float64 cannot sum; the cluster is one mode."""
    t = np.linspace(0, 30, 601)
    sr = _tf(1 / (1 + S) ** 2).step_response()
    assert [m.order for m in sr.modes] == [2]
    assert sr.y(t) == pytest.approx(1 - (1 + t) * np.exp(-t), abs=1e-12)
    sr3 = _tf(1 / (1 + S) ** 3).step_response()
    assert [m.order for m in sr3.modes] == [3]
    assert sr3.y(t) == pytest.approx(1 - (1 + t + t * t / 2) * np.exp(-t), abs=1e-12)
    # two poles 1e-4 apart against their exact response, whose own
    # float64 evaluation is good to 1e-16/1e-4; and 1e-10 apart against
    # the double pole, from which they differ by that order
    d = 1e-4
    near = step_from_roots([], [-1.0 / (2 * math.pi), -(1.0 + d) / (2 * math.pi)])
    assert [m.order for m in near.modes] == [2]
    assert near.y(t) == pytest.approx(1 - ((1 + d) * np.exp(-t) - np.exp(-(1 + d) * t)) / d, abs=1e-10)
    near = step_from_roots([], [-1.0 / (2 * math.pi), -(1.0 + 1e-10) / (2 * math.pi)])
    assert near.y(t) == pytest.approx(1 - (1 + t) * np.exp(-t), abs=1e-9)
    # a critically damped pair split by rounding is a real double pole
    crit = step_from_roots([], [complex(-1, 1e-12) / (2 * math.pi), complex(-1, -1e-12) / (2 * math.pi)])
    (m,) = crit.modes
    assert m.order == 2 and not m.paired
    assert crit.y(t) == pytest.approx(1 - (1 + t) * np.exp(-t), abs=1e-9)
    assert crit.settling_time(1e-3) == pytest.approx(9.2334, rel=1e-4)
    assert m.clears_at(1e-3) >= crit.settling_time(1e-3)


def test_right_half_plane_pole_does_not_settle():
    sr = _tf(1 / ((1 + S) * (1 - S / 50))).step_response()
    assert not sr.stable
    assert sr.settling_time(1e-3) == math.inf
    assert "does not settle" in sr.describe()[0]


def test_ac_coupled_response_needs_fmin_and_settles_to_the_plateau():
    """A high-pass corner at 1 Hz in front of a 1 MHz pole: the step
    response returns to zero in seconds; on the microsecond scale it
    settles to the plateau, which is what a settling time means there."""
    w1, w2 = 2 * math.pi * 1.0, 2 * math.pi * 1e6
    tf = _tf(-2 * (S / sp.Float(w1)) / ((1 + S / sp.Float(w1)) * (1 + S / sp.Float(w2))))
    with pytest.raises(StepResponseError):
        tf.step_response()
    sr = tf.step_response(fmin=1e3)
    assert sr.frozen == (1, 1)
    assert sr.final == pytest.approx(-2.0, rel=1e-5)
    assert sr.settling_time(1e-3) == pytest.approx(math.log(1000) / w2, rel=1e-6)
    # a lone slow pole has no zero to cancel with: no plateau
    with pytest.raises(StepResponseError):
        _tf(1 / ((1 + S / sp.Float(w1)) * (1 + S / sp.Float(w2)))).step_response(fmin=1e3)


def test_integrator_is_refused():
    with pytest.raises(StepResponseError):
        _tf(1 / (S * (1 + S))).step_response()


def test_step_from_roots_matches_the_transfer_function():
    zeros, poles = [-3e6], [-1e6 + 2e6j, -1e6 - 2e6j, -2e7]
    sr = step_from_roots(zeros, poles, final=0.5)
    w = 2 * math.pi
    den = np.real(np.poly(w * np.array(poles)))
    expr = sp.Float(0.5) * (1 - S / sp.Float(w * zeros[0])) * sp.Float(den[-1]) \
        / sum(sp.Float(c) * S ** k for k, c in enumerate(den[::-1]))
    t = np.linspace(0, 2e-6, 101)
    assert _tf(expr).step(t) == pytest.approx(sr.y(t), abs=1e-9)
    assert sr.y([0.0])[0] == pytest.approx(0.0, abs=1e-12)       # one more pole than zeros
    assert sr.error([0.0])[0] == pytest.approx(1.0)
    assert sr.y(t[-1:])[0] == pytest.approx(0.5, abs=1e-3)


def test_circuit_two_rc_sections():
    """Two buffered RC sections through the Analyzer: poles at 1/(R C),
    the step response is the product's."""
    def r(n, p, q, v):
        return {"name": n, "device_type": "resistor", "terminals": {"p": p, "n": q}, "params": {"r": repr(v)}}

    def c(n, p, q, v):
        return {"name": n, "device_type": "capacitor", "terminals": {"p": p, "n": q}, "params": {"c": repr(v)}}

    cin = {"cin_version": "0.1", "design": {"name": "rc2", "source": {"kind": "hand"}}, "top": "main", "ground": ["0"],
           "definitions": {"main": {"ports": [], "instances": [
               {"name": "VI", "device_type": "vsource", "terminals": {"p": "in", "n": "0"}},
               r("R1", "in", "a", 1e3), c("C1", "a", "0", 1e-9),
               {"name": "E1", "device_type": "vcvs", "terminals": {"p": "b", "n": "0", "cp": "a", "cn": "0"}, "params": {"gain": "1"}},
               r("R2", "b", "out", 1e3), c("C2", "out", "0", 4e-9)]}}}
    tf = Analyzer.from_cin(cin).tf("VI", "out", keep=[])
    a, b = 1 / (1e3 * 1e-9), 1 / (1e3 * 4e-9)
    t = np.linspace(0, 5e-5, 501)
    want = 1 - (a * np.exp(-b * t) - b * np.exp(-a * t)) / (a - b)
    assert tf.step(t) == pytest.approx(want, abs=1e-9)
    assert tf.settling_time(1e-3) == pytest.approx(
        math.log((a / (a - b)) / 1e-3) / b, rel=1e-3)


def test_report_carries_the_step_line_and_the_cache_is_shed():
    """A solved gain's summary states the settling time and the mode
    that sets it; the cached responses do not travel with a pickled tf."""
    import pickle
    import warnings
    from pathlib import Path

    pytest.importorskip("matplotlib").use("Agg")
    from circuitinsight import SessionController
    from circuitinsight.gui import view

    fix = Path(__file__).resolve().parent / "fixtures" / "spectre" / "ota5t"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = SessionController.open(fix / "tb_ota5t.cin.json", fix / "psf").solve("VIND", "vout", [])
    text = view.summary_text(r)
    assert "step    : settles to" in text and "within 0.1 % after" in text
    sr = r.tf.step_response()
    assert r.tf.step_response() is sr                       # cached per fmin
    assert sr.settling_time(1e-3) > 0
    assert "_step_responses" not in pickle.loads(pickle.dumps(r.tf)).__dict__


def test_a_peak_far_above_a_small_final_value_is_given_as_the_peak():
    """A supply transfer settles to 14.65 u but passes the step through
    at high frequency first: "overshoot 7.28e+06 %" said nothing
    (usability rerun). Past 100 % the line gives the peak itself."""
    k, wz, wp = 1e-3, 2 * math.pi * 50.0, 2 * math.pi * 1e5
    # H = k (1 + s/wz) / (1 + s/wp): final k, high-frequency gain k wp/wz
    tf = _tf(k * (1 + S / sp.Float(wz)) / (1 + S / sp.Float(wp)))
    sr = tf.step_response()
    head = sr.describe()[0]
    assert "overshoot" not in head
    assert "peaks at 2 per unit step" in head and "before settling" in head
