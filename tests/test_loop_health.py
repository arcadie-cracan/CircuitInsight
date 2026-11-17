"""What the phase margin hides, read beside it (analysis/loophealth.py),
and small report fixes that hand analyses of published circuits asked
for.

Fixtures:
- spectre/cbcas: the current-buffer amplifier of Hurst et al. 2004 in
  its `cas` state
  (SKY130, Cc = 3 pF as captured). Its open-loop gain in unity feedback
  reads a 61 deg phase margin and peaks 23 dB in closed loop.
- nmc_hand.cin.json: the NMC hand model of Leung and Mok.
  Table I's row 2 crosses unity a quarter past GBW.
- spectre/pstage: one P-stage at 1 mA load (SKY130); Z(0) is
  21.9 ohm and Z rises through a zero at 83 MHz.
"""
import dataclasses
import json
import warnings
from pathlib import Path

import numpy as np
import pytest
import sympy as sp

from circuitinsight import Analyzer
from circuitinsight.adapters.spectre import SpectreRun
from circuitinsight.analysis.loophealth import (closed_loop_peak,
                                                loop_gbw, loop_readout,
                                                unity_crossings)
from circuitinsight.analysis.marginledger import margin_ledger
from circuitinsight.analysis.seriesrl import series_rl
from circuitinsight.analysis.template import template_form
from circuitinsight.engine.mna import S, TransferFunction
from circuitinsight.units import db, db_str, dc_text, eng

FIX = Path(__file__).resolve().parent / "fixtures"
W = 2 * sp.pi
F = np.logspace(0, 11, 8001)


def _stb(open_loop):
    """A unity-feedback open-loop gain A as a loop gain in the stb
    convention, T = -A."""
    return TransferFunction(sp.together(-open_loop))


def _readout(T, f=F):
    return loop_readout(f, T.numeric_hp(f), tf=T)


# ------------------------------------------------- synthetic loops -----

def test_a_plain_two_pole_loop_has_nothing_to_warn_about():
    T = _stb(1e3 / ((S / (W * 1e3) + 1) * (S / (W * 1.73e6) + 1)))
    ro = _readout(T)
    assert ro.pm_deg == pytest.approx(62.9, abs=0.5)
    assert ro.unity_crossings == 1
    assert ro.peak_db == pytest.approx(0.1, abs=0.2)
    assert ro.gbw_hz == pytest.approx(1e6, rel=1e-3)
    assert ro.crossover_shift == pytest.approx(-0.11, abs=0.02)
    assert ro.verdict == "stable"
    assert ro.warnings == []
    line = ro.margin_line()
    assert "closed-loop peak +0.1 dB" in line
    assert "11% below GBW" in line


def test_an_rhp_pair_far_above_crossover_hides_behind_an_84_degree_margin():
    """The margin reads 84 deg, set by two LHP poles; an RHP pair at
    1 GHz, where |T| is far below unity, stays in the right half-plane
    when the loop closes. The certificate's roots of D - N say so."""
    T = _stb(1e3 / ((S / (W * 1e3) + 1) * (S / (W * 1e7) + 1)
                    * (S ** 2 / (W * 1e9) ** 2 - 0.2 * S / (W * 1e9) + 1)))
    ro = _readout(T)
    assert ro.pm_deg == pytest.approx(84.4, abs=0.5)
    assert ro.verdict == "unstable"
    assert len(ro.open_loop_rhp) == 1
    f0, zeta = ro.open_loop_rhp[0]
    assert f0 == pytest.approx(1e9, rel=1e-6)
    assert zeta == pytest.approx(-0.1, rel=1e-6)
    joined = "\n".join(ro.warnings)
    assert "UNSTABLE although the phase margin reads 84.4°" in joined
    assert "right-half-plane poles, a pair at 1 GHz" in joined
    assert "do not decide stability" in joined
    # peaking of an unstable loop is not a number to read
    assert "not applicable" in ro.margin_line()


def test_a_resonance_past_crossover_crosses_unity_three_times():
    """A lightly damped pair lifts |T| back over unity after the first
    crossing: three crossings, the worst margin 26 deg, and a closed
    loop peaking 7 dB."""
    A = (1e3 / ((S / (W * 1e3) + 1) * (S / (W * 3e7) + 1))
         * (S ** 2 / (W * 5e6) ** 2 + 0.6 * S / (W * 5e6) + 1)
         / (S ** 2 / (W * 5.5e6) ** 2 + 0.02 * S / (W * 5.5e6) + 1))
    ro = _readout(_stb(A))
    assert ro.unity_crossings == 3
    assert ro.pm_deg == pytest.approx(25.9, abs=0.5)
    assert ro.peak_db == pytest.approx(7.2, abs=0.3)
    assert ro.verdict == "stable"
    joined = "\n".join(ro.warnings)
    assert "crosses 0 dB 3 times" in joined
    assert "closed-loop peak 7.2 dB" in joined


def test_gbw_needs_an_isolated_real_lhp_dominant_pole():
    # a triple pole: no one-pole slope to extrapolate along
    assert loop_gbw([-0.1, -0.1, -0.1], 1e4) is None
    # a zero next to the dominant pole
    assert loop_gbw([-1e3, -1e7], 1e3, [-1.5e3]) is None
    # an RHP dominant pole, a pair, an integrator, too little gain
    assert loop_gbw([1e3, -1e7], 1e3) is None
    assert loop_gbw([-1e3 + 1e3j, -1e3 - 1e3j], 1e3) is None
    assert loop_gbw([0.0, -1e7], 1e3) is None
    assert loop_gbw([-1e3, -1e7], 0.5) is None
    assert loop_gbw([-1e3, -1e7], 1e3) == pytest.approx(1e6)


def test_curve_helpers_on_a_bare_sweep():
    f = np.logspace(0, 8, 2001)
    s = 2j * np.pi * f
    T = -1e3 / ((s / (2 * np.pi * 1e3) + 1) * (s / (2 * np.pi * 2e6) + 1))
    (fu,) = unity_crossings(f, T)
    assert fu == pytest.approx(9.10e5, rel=0.01)
    # PM 66 deg: no peaking, the maximum is the DC value T0/(T0 + 1)
    pk, fpk = closed_loop_peak(f, T)
    assert pk == pytest.approx(20 * np.log10(1e3 / 1001), abs=1e-4)
    assert fpk < 1e3                       # on the flat low-frequency part
    # a curve alone: no certificate, no GBW, still a peak and a count
    ro = loop_readout(f, T)
    assert ro.verdict is None and ro.gbw_hz is None
    assert ro.peak_db == pk and ro.unity_crossings == 1


def test_the_ledger_carries_the_readout_and_prints_its_warnings():
    T = _stb(1e3 / ((S / (W * 1e3) + 1) * (S / (W * 1e7) + 1)
                    * (S ** 2 / (W * 1e9) ** 2 - 0.2 * S / (W * 1e9) + 1)))
    led = margin_ledger(T)
    assert led.readout is not None
    assert led.readout.verdict == led.stability["verdict"] == "unstable"
    lines = led.describe()
    assert lines[0].startswith("PM 84.")
    assert any(ln.startswith("warning: UNSTABLE although") for ln in lines)


# ------------------------------------------------- case fixtures -------

@pytest.fixture(scope="module")
def cas_loop():
    d = FIX / "spectre" / "cbcas"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run = SpectreRun(d / "tb_cb_cas.cin.json", d / "psf_cas")
    A = run.analyzer(cap_model="matrix").tf("VIND", "vod", keep=[])
    return dataclasses.replace(A, expr=-A.expr)


def test_cas_peaks_23_db_behind_a_61_degree_margin(cas_loop):
    """The `cas` design met 60 deg at Cc = 2.96 pF
    and peaked 23.2 dB in closed loop. At the captured 3 pF the margin
    is 61.3 deg, the peak 23.4 dB, and the readout warns."""
    f = np.logspace(2, 10, 4001)
    ro = loop_readout(f, cas_loop.numeric_hp(f), tf=cas_loop)
    assert ro.pm_deg == pytest.approx(61.3, abs=0.3)
    assert ro.peak_db == pytest.approx(23.4, abs=0.3)
    assert ro.verdict == "stable"
    assert "closed-loop peak +23.4 dB" in ro.margin_line()
    assert any(w.startswith("closed-loop peak 23.4 dB")
               and "61.3° margin understates" in w for w in ro.warnings)


def _nmc():
    return Analyzer.from_cin(json.loads(
        (FIX / "nmc_hand.cin.json").read_text(encoding="utf-8")))


def _nmc_loop(gm, cm):
    an = _nmc()
    v = dict(G1=gm[0] * 1e-6, G2=gm[1] * 1e-6, GL=gm[2] * 1e-6,
             Cm1=cm[0] * 1e-12, Cm2=cm[1] * 1e-12, CL=100e-12)
    A = an.tf("V1", "out", keep=list(v))
    return dataclasses.replace(A, expr=-A.expr, values={**A.values, **v}), v


@pytest.mark.parametrize("gm, cm, shift, warned", [
    ((92, 28, 1050), (35, 5), 0.04, False),       # Table I row 1
    ((386, 28, 1050), (147, 5), 0.26, True),      # Table I row 2
])
def test_nmc_crossover_shift_from_gbw(gm, cm, shift, warned):
    """Hand formulas for the NMC margin take f_u = GBW. Row 1
    crosses 4 % past GBW; in row 2 the zero pair pushes the crossing a
    quarter past it, and the readout says so."""
    T, v = _nmc_loop(gm, cm)
    f = np.logspace(0, 10, 6001)
    ro = loop_readout(f, T.numeric_hp(f), tf=T)
    assert ro.gbw_hz == pytest.approx(v["G1"] / v["Cm1"] / (2 * np.pi),
                                      rel=0.01)
    assert ro.crossover_shift == pytest.approx(shift, abs=0.01)
    assert any("past GBW" in w for w in ro.warnings) is warned


def test_session_loop_gain_reports_the_peak_beside_the_margin():
    """The session's loop-gain Result carries the readout and the text
    report prints it on the margins line."""
    from circuitinsight.gui import view
    from circuitinsight.session import SessionController

    d = FIX / "spectre" / "miller"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s = SessionController.open(d / "tb_ota2s_stb.cin.json",
                                   d / "psf_stb")
    r = s.loop_gain("IPRB0", [])
    assert r.pm_deg is not None and r.peak_db is not None
    assert r.unity_crossings == 1
    assert r.stability_verdict == "stable"
    assert not any(w.startswith("UNSTABLE") for w in r.warnings)
    # the numeric T is the ledger's T0, its certificate rooted once
    (T0,) = [v for k, v in s._tear_cache.items() if k[0] == "suggest_T0"]
    assert T0 is r.tf and "_closed_loop_roots" in T0.__dict__
    assert r.margin_line.startswith(f"PM {r.pm_deg:.1f}°")
    assert "closed-loop peak" in r.margin_line
    assert "margins : PM" in view.summary_text(r)
    ref = s.loop_reference()
    assert ref[3].peak_db is not None and ref[3].unity_crossings == 1


# ------------------------------------------------- report fixes --------

def _lna_input():
    """An LNA input stage reduced to its hand model: L_g into the
    gate, C_gs to the source, L_s to ground and g_m from gate-source
    into the source node. Z_in goes as 1/(s C_gs) at DC."""
    return {"cin_version": "0.1", "top": "main", "ground": ["0"],
            "definitions": {"main": {"ports": [], "instances": [
                {"name": "Lg", "device_type": "inductor",
                 "terminals": {"p": "in", "n": "g"},
                 "params": {"l": "10n"}},
                {"name": "Cgs", "device_type": "capacitor",
                 "terminals": {"p": "g", "n": "s"},
                 "params": {"c": "200f"}},
                {"name": "Ls", "device_type": "inductor",
                 "terminals": {"p": "s", "n": "0"},
                 "params": {"l": "1n"}},
                {"name": "G1", "device_type": "vccs",
                 "terminals": {"p": "0", "n": "s", "cp": "g", "cn": "s"},
                 "params": {"gm": "10m"}},
            ]}}}


def test_an_impedance_with_no_dc_value_says_so():
    """The designer form printed 'A0 = nan' for Z_in."""
    Z = Analyzer.from_cin(_lna_input()).impedance("in", keep=[])
    text = template_form(Z).describe()
    assert "nan" not in text
    assert text.splitlines()[0].startswith("A0: no DC value")
    assert dc_text(complex("nan"), "Ω", "dBΩ") == "no DC value"
    assert dc_text(float("inf")) == "no DC value"
    assert dc_text(10.0, "Ω", "dBΩ") == f"{eng(10.0, 'Ω', sig=4)}  (20.00 dBΩ)"
    # the session's NaN DC level: no '-inf dB' in the status lines
    assert np.isnan(db(complex("nan")))
    assert db_str(db(complex("nan"))) == "no DC value"
    assert db_str(-6.0206) == "-6.02 dB"
    assert db(0.0) == float("-inf")                 # a real zero stays one


def test_validity_not_applicable_instead_of_nan():
    """bandwidth_report's validity is NaN when the dominant
    root is a pair; the text form says 'not applicable'."""
    an = Analyzer.from_cin({
        "cin_version": "0.1", "top": "main", "ground": ["0"],
        "definitions": {"main": {"ports": [], "instances": [
            {"name": "V1", "device_type": "vsource",
             "terminals": {"p": "vin", "n": "0"}},
            {"name": "R1", "device_type": "resistor",
             "terminals": {"p": "vin", "n": "a"}, "params": {"r": "10"}},
            {"name": "L1", "device_type": "inductor",
             "terminals": {"p": "a", "n": "vout"}, "params": {"l": "1u"}},
            {"name": "C1", "device_type": "capacitor",
             "terminals": {"p": "vout", "n": "0"}, "params": {"c": "1n"}},
        ]}}})
    rep = an.bandwidth_report()
    assert np.isnan(rep.validity)
    assert rep.validity_text == "not applicable"
    assert "not applicable" in rep.report()


def test_pstage_series_r_l_equivalent():
    """The P-stage's R and L were computed by hand. The
    equivalent is the first-order expansion of Z at s = 0: R is Z(0),
    21.9 ohm, and R/(2 pi L) the zero at 83 MHz. Spectre's xf agrees
    on the range where R + j w L holds."""
    d = FIX / "spectre" / "pstage"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run = SpectreRun(d / "tb_p_1m.cin.json", d / "psf_p_1m")
    Z = Analyzer(run.flat, run.op_data,
                 cap_model="matrix").impedance("out", keep=[])
    rl = series_rl(Z)
    assert rl.r_ohm == pytest.approx(21.9, abs=0.05)
    assert rl.l_h == pytest.approx(42.1e-9, rel=0.01)
    assert rl.f_corner_hz == pytest.approx(
        min(abs(z) for z in Z.zeros()), rel=0.01)
    assert 3e8 < rl.f_valid_hz < 6e8
    xf = run.xf()
    on_xf = series_rl(Z, freqs=xf.freq, h=xf.tf("IPORT"))
    assert on_xf.f_valid_hz == pytest.approx(rl.f_valid_hz, rel=0.05)
    assert "series R, L equivalent: R = 21.9" in rl.describe()


def test_series_r_l_only_for_a_rising_impedance():
    # a falling impedance, R parallel C: no equivalent
    fall = TransferFunction(sp.together(1e3 / (1 + S * 1e3 * 1e-9)))
    assert series_rl(fall) is None
    # a one-pole-one-zero rise: L = R (1/wz - 1/wp)
    wz, wp, R = 2 * np.pi * 1e6, 2 * np.pi * 1e8, 50.0
    rise = TransferFunction(sp.together(
        R * (1 + S / sp.Float(wz)) / (1 + S / sp.Float(wp))))
    rl = series_rl(rise)
    assert rl.r_ohm == pytest.approx(R)
    assert rl.l_h == pytest.approx(R * (1 / wz - 1 / wp), rel=1e-9)


# ------------------------------------------------- vector and delay margins

def test_delay_margin_is_pm_over_omega_at_the_crossing():
    T = _stb(1e3 / ((S / (W * 1e3) + 1) * (S / (W * 1.73e6) + 1)))
    ro = _readout(T)
    expect = np.radians(ro.pm_deg) / (2 * np.pi * ro.f_unity_hz)
    assert ro.delay_margin_s == pytest.approx(expect, rel=0.01)
    assert ro.vector_margin == pytest.approx(0.77, abs=0.02)
    assert "delay margin" in ro.margin_line()
    assert "vector margin 0.77" in ro.margin_line()


def test_a_close_pass_between_healthy_margins_is_flagged():
    """A Nyquist curve built by hand: PM 60 deg at the unity crossing,
    GM 10 dB at the critical-phase crossing, and between them a swing
    to |T| = 0.79 at 20 deg from the critical point, 0.37 away from it.
    Neither margin sees that swing; the vector margin does."""
    f = np.logspace(3, 9, 6001)
    x = np.log10(f)
    mag_db = 40.0 - 20.0 * (x - 3.0)              # 0 dB at 100 kHz
    # stb phase: 180 at DC, 60 at f_u, a dip to 20 deg at 126 kHz where
    # |T| is 0.79, then down through 0 past 316 kHz where |T| is -10 dB
    ph = np.interp(x, [3.0, 5.0, 5.05, 5.1, 5.15, 5.5, 9.0],
                   [180.0, 60.0, 40.0, 20.0, 40.0, 0.5, -60.0])
    h = 10 ** (mag_db / 20) * np.exp(1j * np.radians(ph))
    ro = loop_readout(f, h)
    assert ro.pm_deg == pytest.approx(60.0, abs=0.5)
    assert ro.gm_db is not None and ro.gm_db > 6.0
    assert ro.unity_crossings == 1                 # f_u sits on a sample
    assert ro.vector_margin == pytest.approx(0.37, abs=0.02)
    assert ro.f_vm_hz == pytest.approx(10 ** 5.1, rel=0.02)
    assert any(w.startswith("vector margin") for w in ro.warnings)


def test_delay_margin_is_zero_when_any_crossing_has_no_margin():
    """Three crossings: the first with a positive margin, a later one
    past the critical phase. The delay margin is 0, not the first
    crossing's PM/omega; with no crossing at all it is undefined."""
    from circuitinsight.analysis.loophealth import _crossings, delay_margin

    A = 1e3 / ((S / (W * 1e3) + 1)
               * (S ** 2 / (W * 3e6) ** 2 + 0.05 * S / (W * 3e6) + 1))
    T = _stb(A)
    f = np.logspace(0, 9, 6001)
    h = T.numeric_hp(f)
    xs = _crossings(f, h)
    assert len(xs) == 3 and xs[0][1] > 0 and min(p for _, p in xs) <= 0
    assert delay_margin(f, h) == 0.0
    assert "delay margin 0: a crossing is already at or past" in         loop_readout(f, h).margin_line()
    assert delay_margin(f, np.full(f.size, 0.5 + 0j)) is None


def test_vector_margin_zero_says_the_curve_hits_the_critical_point():
    import warnings as _w

    from circuitinsight.analysis.loophealth import LoopReadout

    ro = LoopReadout(pm_deg=10.0, f_unity_hz=1e6, gm_db=None,
                     f_180_hz=None, vector_margin=0.0, f_vm_hz=2e6)
    with _w.catch_warnings():
        _w.simplefilter("error")                # no divide-by-zero
        line = ro.margin_line()
    assert "inf" not in line
    assert "passes through the critical point at 2 MHz" in line
    assert not ro.margin_line(margins=False).startswith("PM")


def test_margin_warnings_follow_the_certificate():
    """The old PM-only warning never contradicts the verdict."""
    from circuitinsight.analysis.loophealth import margin_warnings

    assert margin_warnings(-20.0, None) == ["UNSTABLE: phase margin -20.0 deg"]
    assert margin_warnings(-20.0, "unstable")[0].startswith("UNSTABLE")
    (w,) = margin_warnings(-20.0, "stable")
    assert "UNSTABLE" not in w and "closed loop is stable" in w
    assert margin_warnings(30.0, "stable") == ["low phase margin: 30.0 deg"]
    assert margin_warnings(60.0, "stable") == []
    assert margin_warnings(None, "stable")[0].startswith("no unity-gain")


def test_dc_value_of_a_hybrid_loop_without_simplify(monkeypatch):
    """The DC value of a hybrid T is read from n(0)/d(0) with the
    operating point substituted, never through dc_gain()'s simplify,
    which takes minutes on a loop with several kept symbols."""
    from circuitinsight.analysis import loophealth
    from circuitinsight.engine.mna import TransferFunction as TF

    keep = ["G1", "G2", "GL", "Cm1", "Cm2", "CL", "Ro1", "Ro2"]
    A = _nmc().tf("V1", "out", keep=keep)
    T = dataclasses.replace(A, expr=-A.expr)
    assert len(T.expr.free_symbols - {T.s}) == 8

    def boom(self):
        raise AssertionError("dc_gain() was called")

    monkeypatch.setattr(TF, "dc_gain", boom)
    v = loophealth._dc_value(T)
    ref = complex(T.numeric_hp([1e-6])[0])
    assert v == pytest.approx(ref, rel=1e-6)
    assert v.real == pytest.approx(-(100e-6 * 1e6 * 50e-6 * 1e6
                                     * 1e-3 * 50e3), rel=1e-9)


def test_dc_value_divides_before_it_leaves_exact_arithmetic():
    """A numeric loop's n(0) and d(0) are exact integers far past float
    range; converting each first gave inf/inf and no DC value."""
    from circuitinsight.analysis import loophealth

    big = sp.Integer(10) ** 400
    T = TransferFunction((3 * big + S) / (big + S))
    assert loophealth._dc_value(T) == pytest.approx(3.0)


def test_dc_gain_is_simplified_once_and_dc_value_never():
    """A solve reads H(0) for its value, its LaTeX and its designer
    form. dc_gain() is cached on the TransferFunction, so the hybrid
    simplify runs once; dc_value() gives the number without it and
    agrees with it."""
    import pickle

    keep = ["G1", "G2", "GL", "Cm1", "Cm2", "CL", "Ro1", "Ro2"]
    A = _nmc().tf("V1", "out", keep=keep)
    calls = []
    real = sp.simplify

    def counting(e, *a, **k):
        calls.append(1)
        return real(e, *a, **k)

    import circuitinsight.engine.mna as mna
    try:
        mna.sp.simplify = counting
        v = A.dc_value()
        assert calls == []                       # the number: no simplify
        g1, g2 = A.dc_gain(), A.dc_gain()
        assert g1 is g2 and len(calls) == 1      # the expression: once
    finally:
        mna.sp.simplify = real
    assert v == pytest.approx(complex(g1.xreplace(A._subs_map())),
                              rel=1e-12)
    # the cache is derived state and does not travel with a pickle
    assert "_dc_gain" not in pickle.loads(pickle.dumps(A)).__dict__
    # no DC value: NaN, as the session's _numeric_dc always returned
    Z = Analyzer.from_cin(_lna_input()).impedance("in", keep=[])
    assert np.isnan(Z.dc_value())
