"""The gain a designer quotes is the flat gain in the band, not H(0).

Field question, 2026-11-30: an AC-coupled stage has H(0) = 0, so the
headline read 0 (-inf dB), no gain formula showed, the A0 hover was the
low-frequency slope, and the singularity sections had no gain section.
"""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from circuitinsight import Analyzer
from circuitinsight.analysis.flatgain import flat_gain, flat_gain_of


def _cin(insts):
    return {"cin_version": "0.1", "top": "main", "ground": ["0"],
            "definitions": {"main": {"ports": [], "instances": insts}}}


_STAGE = [
    {"name": "V1", "device_type": "vsource",
     "terminals": {"p": "vin", "n": "0"}},
    {"name": "G1", "device_type": "vccs",
     "terminals": {"p": "vout", "n": "0", "cp": "a", "cn": "0"},
     "params": {"gm": "1m"}},
    {"name": "RL", "device_type": "resistor",
     "terminals": {"p": "vout", "n": "0"}, "params": {"r": "100k"}},
    {"name": "CL", "device_type": "capacitor",
     "terminals": {"p": "vout", "n": "0"}, "params": {"c": "1p"}},
    {"name": "R1", "device_type": "resistor",
     "terminals": {"p": "a", "n": "0"}, "params": {"r": "10k"}},
]
#: the input coupled through C1: band-pass, flat from 1/(2 pi C1 R1)
#: to 1/(2 pi RL CL) at -gm RL C1 R1 / (C1 R1 + RL CL)
_BANDPASS = _STAGE + [
    {"name": "C1", "device_type": "capacitor",
     "terminals": {"p": "vin", "n": "a"}, "params": {"c": "1u"}}]
#: ... or through a resistor: low-pass, the DC gain -gm RL / 2
_LOWPASS = _STAGE + [
    {"name": "Rs", "device_type": "resistor",
     "terminals": {"p": "vin", "n": "a"}, "params": {"r": "10k"}}]


def _tf(insts, keep):
    return Analyzer.from_cin(_cin(insts)).tf("V1", "vout", keep=keep)


def test_a_band_pass_stage_quotes_its_in_band_gain():
    for keep in ([], ["G1", "RL", "C1"]):
        fg = flat_gain_of(_tf(_BANDPASS, keep), 0.1, 1e10)
        assert fg.kind == "mid" and fg.m == 1
        assert fg.value == pytest.approx(-100 * 1e-2 / (1e-2 + 1e-7))
        assert fg.f_lo == pytest.approx(1 / (2 * np.pi * 1e-2), rel=0.1)
        assert fg.f_hi == pytest.approx(1 / (2 * np.pi * 1e-7), rel=0.1)
        assert "mid-band" in fg.describe()


def test_a_low_pass_stage_keeps_its_dc_gain():
    fg = flat_gain_of(_tf(_LOWPASS, ["G1"]), 0.1, 1e10)
    assert fg.kind == "dc" and fg.m == 0
    assert fg.value == pytest.approx(-50.0)
    assert fg.describe() == "DC"


def test_nothing_flat_claims_nothing():
    # H = 1/s over the whole band: no flat stretch
    assert flat_gain([1], [1, 0], 1.0, 1e6) is None


def _result(insts, keep):
    from circuitinsight.session import Result

    tf = _tf(insts, keep)
    f = np.logspace(-1, 10, 50)
    return Result(inp="V1", out="vout", keep=keep,
                  dc_gain=complex(tf.dc_value()), dc_gain_db=-np.inf,
                  poles_hz=np.array([]), zeros_hz=np.array([]), n_terms=4,
                  freqs=f, h=tf.numeric(f), h_ref=None, ref_label=None,
                  tf=tf, flat_gain=flat_gain_of(tf, 0.1, 1e10))


def test_the_views_quote_and_write_the_in_band_gain():
    """The status line, the Summary and the Expression view: the in-band
    gain with where it is flat, and its formula, the ratio of the s^1
    coefficients with the kept letters."""
    from circuitinsight.gui.view import gain_db_text, summary_text
    from circuitinsight.gui.view.simplify import _expr_lines

    r = _result(_BANDPASS, ["G1", "RL", "C1", "R1", "CL"])
    assert gain_db_text(r).startswith("40.00 dB mid-band, flat")
    summary = summary_text(r)
    assert "A mid   : 100" in summary and "DC gain : 0" in summary
    lines = _expr_lines(r)
    head, formula = lines[0]
    assert head.startswith(r"A_{V,\mathrm{mid}}")
    for letter in ("C1", "G1", "R1", "RL", "CL"):
        assert letter in formula
    assert "mid-band, flat" in lines[1][1]
    # a low-pass result reads as before
    lp = _result(_LOWPASS, ["G1", "RL"])
    assert "mid-band" not in gain_db_text(lp)
    assert _expr_lines(lp)[0][0].startswith("A_{V0}")


def test_the_gain_hover_and_section_use_the_s_m_coefficients():
    """The A0 hover and the singularity section of a band-pass result
    attribute a_m / b_m, shares subtracting at power m, not the lowest
    coefficients (whose ratio is the low-frequency slope)."""
    from circuitinsight.analysis.singularities import singularity_sections
    from circuitinsight.gui.view import numeral_tips

    stories = [NS(part="num", k=1, value=-1.0,
                  contributors=[("gm", 1.0), ("rl", 1.0), ("c1", 1.0)]),
               NS(part="den", k=0, value=1e-3, contributors=[]),
               NS(part="den", k=1, value=1e-2,
                  contributors=[("c1", 0.99), ("cl", 0.01)]),
               NS(part="den", k=2, value=1e-9,
                  contributors=[("c1", 1.0), ("cl", 1.0)])]
    secs = singularity_sections(stories, dc_label="A_mid", gain_power=1,
                                gain_note="in-band gain, flat 16 Hz – 1.6 MHz")
    gain = secs[0]
    assert gain.kind == "dc" and gain.heading().startswith(
        "A_mid · in-band gain")
    got = dict(gain.contributors)
    assert got["gm"] == pytest.approx(1.0) and got["rl"] == pytest.approx(1.0)
    assert "c1" not in got     # 1.00 - 0.99: cancels in a_1 / b_1
    # without the power, the gain section is skipped: N has no s^0
    assert all(s.kind != "dc" for s in singularity_sections(stories))
    r = NS(flat_gain=NS(kind="mid", m=1))
    tip = numeral_tips(stories, result=r)["A0"]
    assert tip.startswith("<b>A mid</b>") and "gm +100%" in tip


def test_dc_wins_when_flat_unless_a_plateau_stands_far_above():
    """A response flat at DC reads its DC value, as before: a 20 dB
    shelf does not change that, nor does a wider plateau of an
    impedance (the Miller OTA's closed-loop output impedance read as a
    mid-band value before this rule). A leaky coupling, a tiny DC gain
    under a far higher plateau, reads the plateau."""
    # (1 + s/z) / (1 + s/p), z = 1 krad/s, p = 10 krad/s: a 20 dB shelf
    shelf = flat_gain([1e-3, 1], [1e-4, 1], 1.0, 1e8)
    assert shelf.kind == "dc" and shelf.value == pytest.approx(1.0)
    # (eps + k s) / ((1 + s t1)(1 + s t2)): DC eps, plateau k / t1
    eps, k, t1, t2 = 1e-6, 1e-2, 1e-2, 1e-9
    leaky = flat_gain([k, eps], [t1 * t2, t1 + t2, 1], 1e-3, 1e10)
    assert leaky.kind == "mid" and leaky.m == 1
    assert leaky.value == pytest.approx(k / (t1 + t2))
    # an impedance keeps its DC value whenever it is flat there
    z = flat_gain([1e-3, 1], [1e-7, 1], 1.0, 1e10, dc_margin_db=None)
    assert z.kind == "dc" and z.value == pytest.approx(1.0)
