"""Stability as conditions on kept symbols (Lienard-Chipart), and the
boundary along one parameter (analysis/hurwitz.py).

Cross-checks: Beleca's four loops against the certificate; a textbook
cubic; the NMC hand model of Leung and Mok, whose determinant condition
and scanned boundary must agree; and the current-buffer amplifier of
Hurst et al. in its `cas` state, stable only inside a window of Cc.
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
from circuitinsight.analysis.hurwitz import (MAX_ORDER, hurwitz_conditions,
                                             stability_boundary)
from circuitinsight.analysis.marginledger import stability_certificate
from circuitinsight.engine.mna import S, TransferFunction

FIX = Path(__file__).resolve().parent / "fixtures"

T1 = 1e4 * (S + 1) ** 2 / (S / 0.1 + 1) ** 3
T2 = 1e4 * (S + 1) ** 2 / ((S / 0.1 + 1) ** 3 * (S / 6 + 1) ** 2)
T3 = 16 * (S + 1) / (S * (S / 0.1 - 1) * (S / 5 + 1) ** 2)
T4 = 500 * (S + 1) / (S * (S / 0.1 - 1) * (S / 5 + 1) ** 2)


@pytest.mark.parametrize("expr", [T1, T2, T3, T4],
                         ids=["T1", "T2", "T3", "T4"])
def test_hurwitz_agrees_with_the_certificate_on_beleca_loops(expr):
    """Conditionally stable, unstable, and with origin and RHP open-loop
    poles: the conditions decide as the roots of D - N do."""
    T = TransferFunction(sp.together(-expr))
    rep = hurwitz_conditions(T)
    assert rep.stable is (stability_certificate(T)["verdict"] == "stable")


def test_a_cubic_reads_the_textbook_condition():
    """s^3 + a s^2 + b s + c is stable when a b > c."""
    a, b, c = sp.symbols("a b c", positive=True)
    A = TransferFunction(c / (S ** 3 + a * S ** 2 + b * S),
                         values={"a": 2.0, "b": 3.0, "c": 5.0},
                         symbols={"a": a, "b": b, "c": c})
    rep = hurwitz_conditions(A, feedback="unity")
    assert rep.order == 3 and rep.stable
    (d2,) = [x for x in rep.conditions if x.name == "D2"]
    assert sp.simplify(d2.lhs - a * b) == 0 and sp.simplify(d2.rhs - c) == 0
    assert d2.margin == pytest.approx(6.0 / 5.0)
    assert d2.dropped == 0.0
    assert all(x.always for x in rep.conditions if x.name != "D2")
    assert "holds for any positive values" in rep.describe()
    # c past a b: the same condition fails
    A2 = dataclasses.replace(A, values={"a": 2.0, "b": 3.0, "c": 7.0})
    rep2 = hurwitz_conditions(A2, feedback="unity")
    assert not rep2.stable and [x.name for x in rep2.failing] == ["D2"]
    assert "FAILS" in rep2.describe()


def _nmc():
    return Analyzer.from_cin(json.loads(
        (FIX / "nmc_hand.cin.json").read_text(encoding="utf-8")))


def test_nmc_condition_and_boundary_agree():
    """The NMC hand model in unity feedback is third order, and
    its one determinant condition prunes to
    Cm1 GL > CL G1 + Cm1 G1 + Cm1 G2, that is GL > G1 (1 + CL/Cm1) + G2,
    held 2.5 to 1 at the paper's values. Scanning GL alone finds the
    same boundary as the full determinant's root."""
    an = _nmc()
    keep = ["G1", "G2", "GL", "Cm1", "Cm2", "CL", "Ro1", "Ro2", "RL"]
    A = an.tf("V1", "out", keep=keep)
    rep = hurwitz_conditions(A, feedback="unity")
    assert rep.order == 3 and rep.stable
    (d2,) = [x for x in rep.conditions if x.name == "D2"]
    sy = A.symbols
    expect_l = sy["Cm1"] * sy["GL"]
    expect_r = sy["CL"] * sy["G1"] + sy["Cm1"] * sy["G1"] + sy["Cm1"] * sy["G2"]
    assert sp.simplify(d2.lhs - expect_l) == 0
    assert sp.simplify(d2.rhs - expect_r) == 0
    assert d2.margin == pytest.approx(2.5, rel=0.01)
    assert d2.dropped < 0.05

    # the full condition's root in GL, every other value at the OP
    others = {k: v for k, v in A._subs_map().items() if k != sy["GL"]}
    roots = sp.Poly(sp.expand(d2.expr.xreplace(others)), sy["GL"]).nroots()
    gl_exact = max(float(sp.re(r)) for r in roots if abs(sp.im(r)) < 1e-30)

    b = stability_boundary(an.tf("V1", "out", keep=["GL"]), "GL", 1e-5,
                           1e-2, feedback="unity")
    (c,) = b.crossings
    assert c["value"] == pytest.approx(gl_exact, rel=1e-3)
    assert c["kind"] == "pair" and c["stable_side"] == "above"
    assert c["f_hz"] == pytest.approx(6.72e6, rel=0.01)
    assert "stable above it" in b.describe()


def test_boundary_refuses_a_symbol_not_kept():
    an = _nmc()
    with pytest.raises(ValueError, match="not kept"):
        stability_boundary(an.tf("V1", "out", keep=["GL"]), "Cm1", 1e-13,
                           1e-11, feedback="unity")


def test_order_guard():
    poly = sp.prod([(S / k + 1) for k in range(1, MAX_ORDER + 3)])
    with pytest.raises(ValueError, match="grow too fast"):
        hurwitz_conditions(TransferFunction(sp.together(1 / poly)),
                           feedback="unity")


def test_cas_is_stable_only_inside_a_window_of_cc():
    """The `cas` circuit: with both Miller capacitors moved together the
    closed loop is stable from 1.7 pF to 16.6 pF only. Above it a pair at
    51 MHz returns to the right half-plane while the first unity
    crossing still reads 88 deg; a scan that reads the first crossing
    lists those values as healthy. Its 60 deg design,
    2.96 pF, is inside the window."""
    d = FIX / "spectre" / "cbcas"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run = SpectreRun(d / "tb_cb_cas.cin.json", d / "psf_cas")
    A = run.analyzer(cap_model="matrix").tf("VIND", "vod",
                                            keep=["CCP", "CCN"])
    b = stability_boundary(A, ("CCP", "CCN"), 0.1e-12, 40e-12,
                           feedback="unity", n_grid=31)
    lo, hi = b.crossings
    assert lo["value"] == pytest.approx(1.70e-12, rel=0.02)
    assert lo["stable_side"] == "above" and lo["kind"] == "pair"
    assert lo["f_hz"] == pytest.approx(44.7e6, rel=0.03)
    assert hi["value"] == pytest.approx(16.6e-12, rel=0.02)
    assert hi["stable_side"] == "below"
    assert hi["f_hz"] == pytest.approx(50.6e6, rel=0.03)
    assert lo["value"] < 2.96e-12 < hi["value"]
    assert np.all(b.rhp[(b.grid > 2e-12) & (b.grid < 16e-12)] == 0)


# ------------------------------------------------- the session and report

MILLER = Path(__file__).resolve().parent / "fixtures" / "spectre" / "miller"


@pytest.fixture(scope="module")
def ota_loop():
    """The two-stage OTA's loop gain with gm of the second stage and the
    Miller capacitor kept: order 5, coefficients near 1e176, so its D4
    passes the float range."""
    import warnings

    from circuitinsight import SessionController

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        c = SessionController.open(MILLER / "tb_ota2s_stb.cin.json",
                                   MILLER / "psf_stb", cap_model="matrix")
        return c, c.loop_gain("IPRB0", keep=["gm_I0_MP2", "I0.Cc"])


def test_session_attaches_the_conditions_to_a_kept_loop_gain(ota_loop):
    c, r = ota_loop
    rep = r.hurwitz
    assert rep is not None and r.hurwitz_note is None
    assert rep.order == 5 and rep.stable
    # the conditions and the certificate say the same thing
    assert r.stability_verdict == "stable"
    # a numeric solve has no symbols to state conditions in, and no note
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r0 = c.loop_gain("IPRB0")
    assert r0.hurwitz is None and r0.hurwitz_note is None


def test_conditions_past_the_float_range_print_finite(ota_loop):
    """D4 of unscaled MNA coefficients is about 1e350 at the operating
    point: every printed coefficient used to read inf and the margin
    nan. Comparisons now run in 30-digit Floats and the printed sides
    are scaled by one power of ten."""
    _, r = ota_loop
    (d4,) = [x for x in r.hurwitz.conditions if x.name == "D4"]
    assert d4.holds
    assert d4.margin == pytest.approx(8.28, rel=0.01)
    for cond in r.hurwitz.conditions:
        text = cond.describe()
        assert "inf" not in text and "nan" not in text
        assert len(text) < 300


def test_boundary_through_the_session_takes_the_keep_spelling(ota_loop):
    c, r = ota_loop
    b = c.stability_boundary(r, "I0.Cc")          # the keep table's name
    assert b.symbols == ("I0_Cc",)
    assert not b.crossings and (b.rhp == 0).all()
    assert "stable over the whole range" in b.describe()
    with pytest.raises(ValueError, match="not kept"):
        c.stability_boundary(r, "I0.CL")


def test_the_summary_prints_the_conditions(ota_loop):
    from circuitinsight.gui.view.report import stability_lines, summary_text

    _, r = ota_loop
    lines = stability_lines(r)
    assert lines[0].startswith("stability: Lienard-Chipart conditions, "
                               "order 5: stable")
    assert len(lines) == 1 + len(r.hurwitz.conditions)
    assert "stability: Lienard-Chipart" in summary_text(r)


def test_past_the_auto_order_the_note_says_why():
    from types import SimpleNamespace

    from circuitinsight.gui.view.report import stability_lines
    from circuitinsight.session import HURWITZ_AUTO_ORDER, _hurwitz_for

    class Big:
        expr = sp.Symbol("x") * sp.Symbol("s")
        symbols = {"x": sp.Symbol("x")}

        @staticmethod
        def poles():
            return [1.0] * (HURWITZ_AUTO_ORDER + 1)

    rep, note = _hurwitz_for(Big)
    assert rep is None and "past" in note
    assert stability_lines(SimpleNamespace(hurwitz=None, hurwitz_note=note)) \
        == [f"stability: {note}"]


def test_large_conditions_are_not_computed_unasked(ota_loop):
    """The conditions are priced before they are computed: past
    HURWITZ_AUTO_COST the loop gain comes back at once with a note
    saying why, where the usability study's default ten ticks spent
    twenty minutes in the Hurwitz determinants behind a loop gain that
    solved in under a second. A small set still gets them."""
    import time
    import warnings

    from circuitinsight.analysis.hurwitz import hurwitz_cost
    from circuitinsight.session import HURWITZ_AUTO_COST

    c, small = ota_loop
    assert small.hurwitz is not None
    assert hurwitz_cost(small.tf)[0] <= HURWITZ_AUTO_COST
    keep = ["gm_I0_MN0", "gm_I0_MP2", "I0.Cc", "CL", "gm_I0_MP1",
            "kgg_I0_MP1", "kgg_I0_MP2", "kgg_I0_MN0", "kdg_I0_MN0",
            "kdg_I0_MP2"]
    t0 = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        big = c.loop_gain("IPRB0", keep=keep, max_seconds=None)
    assert time.time() - t0 < 60
    assert big.hurwitz is None
    assert "not computed" in big.hurwitz_note
    assert "terms" in big.hurwitz_note


def test_a_condition_far_from_its_boundary_still_shows_both_sides():
    """s^3 + A s^2 + B s + K: D2 is A B - K. Far on either side one sign
    carries the value within the budget, and the pruned condition used to
    read "A*B > 0" or "0 > K"."""
    A, B, K = sp.symbols("A B K", positive=True)

    def d2(a, b, k):
        tf = TransferFunction(expr=K / (S ** 3 + A * S ** 2 + B * S),
                              values={"A": a, "B": b, "K": k},
                              symbols={"A": A, "B": B, "K": K})
        rep = hurwitz_conditions(tf, feedback="unity")
        return rep, next(c for c in rep.conditions if c.name == "D2")

    rep, c = d2(1.0, 1.0, 100.0)
    assert not rep.stable and not c.holds
    assert (c.lhs, c.rhs) == (A * B, K)
    assert c.margin == pytest.approx(0.01)
    assert c.describe().startswith("D2: A*B > K  (FAILS, lhs/rhs = 0.01")

    rep, c = d2(10.0, 10.0, 1.0)
    assert rep.stable and c.holds
    assert (c.lhs, c.rhs) == (A * B, K)
    assert c.margin == pytest.approx(100.0)
    assert "(holds, lhs/rhs = 100" in c.describe()
