"""Time constants and transfer constants as formulas
(analysis/timeconstants.py), against the hand forms of a common-emitter
stage and against the numeric report of the same network."""
import importlib.util
import sys
import warnings
from pathlib import Path

import pytest
import sympy as sp

from circuitinsight.analysis.timeconstants import time_constant_formulas
from circuitinsight.engine.mna import MnaError

BENCH = Path(__file__).resolve().parent / "ttc_reference.py"
_spec = importlib.util.spec_from_file_location("ttc_reference", BENCH)
bench = importlib.util.module_from_spec(_spec)
sys.modules.setdefault("ttc_reference", bench)
_spec.loader.exec_module(bench)
NAMES = ["Cp", "Cm", "CL"]


@pytest.fixture(scope="module")
def ce():
    an = bench.analyzer("ce", bench.ce_inst())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        H = an.tf("V1", "c")
        rep = an.bandwidth_report("V1", "c")
    return H, time_constant_formulas(H, NAMES), rep


def val(e, H):
    return float(sp.N(sp.sympify(e).xreplace(H._subs_map())))


def test_the_hand_forms_of_a_common_emitter_stage(ce):
    H, t, _ = ce
    y = H.symbols
    R1, rp, R2, Gm = y["R1"], y["rp"], y["R2"], y["Gm"]
    assert sp.simplify(t.h0 + Gm * R2 * rp / (R1 + rp)) == 0
    # tau_pi = C_pi (R1 || r_pi), tau_L = C_L R2
    assert sp.simplify(t.row("Cp").tau - y["Cp"] * R1 * rp / (R1 + rp)) == 0
    assert sp.simplify(t.row("CL").tau - y["CL"] * R2) == 0
    # tau_mu = C_mu (R_b + R2 + g_m R_b R2) with R_b = R1 || r_pi: pruned,
    # within the budget of the exact value
    cm = t.row("Cm")
    assert cm.tau_value == pytest.approx(1.2e-9, rel=0.01)
    assert val(cm.tau, H) == pytest.approx(cm.tau_value, rel=0.05)
    assert y["Cm"] in cm.tau.free_symbols and Gm in cm.tau.free_symbols
    # the Miller capacitor is the only one with a transfer constant
    assert t.row("Cp").h_value == 0 and t.row("CL").h_value == 0
    assert cm.h_value == pytest.approx(0.02387, rel=1e-3)
    assert val(cm.h, H) == pytest.approx(cm.h_value, rel=0.05)
    # tau_mu with C_pi infinite is C_mu R2; C_pi with C_L infinite is C_pi R_b
    assert sp.simplify(t.pairs["Cm", "Cp"][0] - y["Cm"] * R2) == 0
    assert sp.simplify(t.pairs["Cp", "CL"][0] - y["Cp"] * R1 * rp / (R1 + rp)) == 0


def test_the_numbers_are_the_numeric_report_s(ce):
    H, t, rep = ce
    rows = {r.name: r for r in rep.rows}
    assert t.h0_value == pytest.approx(rep.h0, rel=1e-9)
    assert t.b1 == pytest.approx(rep.b1, rel=1e-9)
    assert t.b2 == pytest.approx(rep.b2, rel=1e-9)
    for r in t.rows:
        assert r.tau_value == pytest.approx(rows[r.name].tau, rel=1e-9)
        assert r.h_value == pytest.approx(rows[r.name].h, rel=1e-9, abs=1e-12)
        assert r.share == pytest.approx(rows[r.name].tau / rep.b1, rel=1e-9)
    for (j, i), (_, v) in t.pairs.items():
        assert v == pytest.approx(rep.tau_second(j, i), rel=1e-9)
    assert [r.name for r in t.rows] == ["Cm", "CL", "Cp"]         # largest first


def test_the_text_writes_parallel_combinations(ce):
    _, t, _ = ce
    text = t.describe()
    assert "H0 = " in text and "b1 = sum of tau0 = 1.67" in text
    assert "Cp: tau0 = Cp*(R1 || rp) = 71.4" in text
    assert "CL: tau0 = CL*R2 = 400" in text and "H^CL = 0" in text
    assert "tau_Cm^Cp = Cm*R2 = 40" in text
    assert "1/(2 pi b1) = 95.4" in text


def test_refusals(ce):
    H, _, _ = ce
    with pytest.raises(MnaError, match="not a symbol"):
        time_constant_formulas(H, NAMES + ["Cx"])
    with pytest.raises(MnaError, match="exactly one reactive"):
        time_constant_formulas(H, ["Cp", "Cm"])
    with pytest.raises(MnaError, match="no DC solution"):
        time_constant_formulas(H.leading(large=["R2"], limit=True), NAMES)


def test_the_analyzer_supplies_the_reactive_names(ce):
    _, t, _ = ce
    an = bench.analyzer("ce", bench.ce_inst())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        got = an.time_constants("V1", "c")
    assert [r.name for r in got.rows] == [r.name for r in t.rows]
    assert got.describe() == t.describe()


def test_series_r_l_as_formulas():
    """A source follower driven from R_s: Z_out = (1 + s C_gs R_s)/(g_m + s C_gs),
    so R = 1/g_m and L = C_gs (g_m R_s - 1)/g_m^2."""
    from circuitinsight.analysis.seriesrl import series_rl

    an = bench.analyzer("sf", [{"name": "I1", "device_type": "isource", "terminals": {"p": "0", "n": "o"}},
                               bench.R("Rs", "g", "0", "100k"), bench.C("Cgs", "g", "o", "50f"),
                               bench.G("Gm", "0", "o", "g", "o", "1m")])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        Z = an.tf("I1", "o")
    y = Z.symbols
    rl = series_rl(Z)
    assert rl.r_ohm == pytest.approx(1e3) and rl.l_h == pytest.approx(50e-15 * 99 / 1e-6, rel=1e-6)
    assert sp.simplify(rl.r_expr - 1 / y["Gm"]) == 0
    assert sp.simplify(rl.l_expr - y["Cgs"] * y["Rs"] / y["Gm"]) == 0          # g_m R_s = 100: the -1 is 1 %
    text = rl.describe()
    assert "R = 1/Gm = 1" in text and "L = Cgs*Rs/Gm = 4.95" in text
    # a numeric solve keeps the numbers alone
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        num = series_rl(an.tf("I1", "o", keep=[]))
    assert num.r_expr is None and num.l_expr is None and "R = 1" in num.describe()
