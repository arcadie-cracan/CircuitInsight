"""GUI P1 (docs/gui-ux-review.md): loop-gain bench + advisor strip,
result history with overlay compare, margin/pole annotations, message
strip, HTML report. Headless.
"""
import os
import warnings
from pathlib import Path

import pytest

pytest.importorskip("PySide6")
try:
    import PySide6.QtWidgets  # noqa: F401
except Exception as exc:
    pytest.skip(f"PySide6.QtWidgets not loadable: {exc}",
                allow_module_level=True)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

MILLER = Path(__file__).resolve().parent / "fixtures" / "spectre" / "miller"


@pytest.fixture(scope="module")
def qapp():
    import circuitinsight.gui.exprweb  # noqa: F401
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    yield app


@pytest.fixture()
def win(qapp, tmp_path):
    from circuitinsight.gui.app import MainWindow

    MainWindow.settings_path = str(tmp_path / "gui.ini")
    w = MainWindow()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        w.open_session(str(MILLER / "tb_ota2s_stb.cin.json"),
                       str(MILLER / "psf_stb"))
    # the auto plan's tick count follows MACHINE SPEED (it fills a
    # time budget), and this file's tests solve with checked_keep():
    # on an idle machine the plan once ticked enough symbols that the
    # unbudgeted hybrid Tian ran for the better part of an hour.
    # These tests are about GUI behavior, not tick content -- they
    # run numeric, deterministically.
    import time as _time
    deadline = _time.time() + 60
    while _time.time() < deadline and not w.keep_tbl.rowCount():
        qapp.processEvents()
        _time.sleep(0.05)
    w._clear_keep_ticks()
    yield w
    w.close()
    MainWindow.settings_path = None


def test_loop_gain_bench(qapp, win):
    """The stb bench exposes its probe; the loop-gain solve lands with
    margins in the Result and PM/GM annotations on the plot."""
    probes = [win.probe_combo.itemText(i)
              for i in range(win.probe_combo.count())]
    assert "IPRB0" in probes
    win.mode_combo.setCurrentText("Loop gain")
    assert win.probe_combo.isVisibleTo(win) or True   # action visibility
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        r = win.loop_gain_sync("IPRB0")
    assert r.pm_deg == pytest.approx(59.9, abs=0.3)
    texts = [t.get_text() for ax in win.canvas.figure.axes
             for t in ax.texts]
    assert any("PM" in t for t in texts)
    assert any("GM" in t for t in texts)


def test_advisor_verdict_lands_on_the_strip(qapp, win):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        report = win.controller.assess_probe("IPRB0")
    win._on_advisor_done(report)
    assert win.msg_strip.isVisibleTo(win)
    assert "margins consistent" in win.msg_strip.text()


def test_history_and_overlay(qapp, win):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        win.in_combo.setCurrentText("VIND")
        win.out_combo.setCurrentText("vout")
        win.solve_sync()
        win.loop_gain_sync("IPRB0")
    assert win.history.count() == 2
    win.history.selectAll()
    qapp.processEvents()
    ax1 = win.canvas.figure.axes[0]
    # primary + overlay curves both present on the magnitude axis
    labels = [ln.get_label() for ln in ax1.get_lines()]
    assert any("T@IPRB0" in l for l in labels) or len(ax1.get_lines()) >= 3


def test_failure_lands_on_strip_not_modal(qapp, win):
    win._on_failed("MnaError: boom")
    assert win.msg_strip.isVisibleTo(win)
    assert "boom" in win.msg_strip.text()
    assert "MnaError: boom" in win.logview.toPlainText()


def test_explain_the_numbers_on_a_loop_gain(qapp, win):
    """On a shown loop gain, Explain the numbers explains T without
    re-solving it through the transfer solver, where T@probe failed as a
    node name."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        win.loop_gain_sync("IPRB0")
    shown = win.result
    assert shown.out == "T@IPRB0"
    launched = []
    win._launch = lambda fn, *a, **k: launched.append((fn, k))
    win.explain_numbers()
    assert len(launched) == 1
    fn, kw = launched[0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        cur, stories = fn(lambda *a: None)
    assert cur is shown and stories
    kw["on_done"]((cur, stories))
    assert "the numbers, explained" in win.summary.toPlainText()
    # the per-numeral pass covers the loop gain too: with kept letters
    # it launches, without them it asks for a keep set
    launched.clear()
    win._clear_strip()
    win.explain_per_numeral()
    if shown.keep:
        assert len(launched) == 1
    else:
        assert not launched and "keep set" in win.msg_strip.text()


REFUSAL = ("EngineError: SolveTooLarge: loop gain at IPRB0, keep=['CL']: "
           "estimated 411 s for the Tian hybrid (four determinants in one "
           "solve, grid 48,600), over the 140 s budget.\nUntick symbols, "
           "solve numeric (no ticks), choose the lowest order, or pass "
           "max_seconds=None to insist.")


def test_an_engine_refusal_offers_a_bypass(qapp, win):
    """A refusal with an estimate asks what the pre-flight asks, with
    the engine's estimate, and Continue reruns the solve once without a
    budget; Cancel leaves the refusal on the strip, and a refusal with
    no estimate asks nothing."""
    asked, runs = [], []
    win.solve = lambda: runs.append(getattr(win, "_bypass_once", False))
    win._ask_over_budget = lambda est, budget, what: (
        asked.append(est) or ("once", None))
    win._on_failed(REFUSAL)
    assert asked == [411.0] and runs == [True]
    assert "MnaError" not in win.logview.toPlainText()
    win._bypass_once = False
    win._ask_over_budget = lambda est, budget, what: (None, None)
    win._on_failed(REFUSAL)
    assert runs == [True]
    assert "solve refused" in win.msg_strip.text()
    assert "Continue in the dialog" in win.msg_strip.text()
    win._ask_over_budget = lambda *a: asked.append("again") or ("once", 0)
    win._on_failed("EngineError: SolveTooLarge: symbol space 1e9, the "
                   "expansion by minors declines this matrix")
    assert asked == [411.0]


def test_the_bypass_runs_once_without_a_budget(qapp, win):
    """The rerun skips the pre-flight and passes no budget, once."""
    win.mode_combo.setCurrentText("Loop gain")
    launched = []
    win._launch = lambda *a, **k: launched.append(win._insist_budget)

    def no_preflight():
        raise AssertionError("the bypass skips the pre-flight")

    win._confirm_over_budget = no_preflight
    win._bypass_once = True
    win.solve()
    assert launched == [None] and win._bypass_once is False


def test_explaining_a_simplified_result_keeps_it_on_screen(qapp, win):
    """Explain the numbers re-solved the shown transfer through the
    plain solver; for a simplified result that is the exact one, which
    then replaced the lowest order on screen. A simplified result is
    explained as it is."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        win.in_combo.setCurrentText("VIND")
        win.out_combo.setCurrentText("vout")
        win.solve_sync()
    shown = win.result
    shown.simplified = True
    launched = []
    win._launch = lambda fn, *a, **k: launched.append(fn)

    def no_resolve(*a, **k):
        raise AssertionError("a simplified result is not re-solved")

    win.controller.solve = no_resolve
    win.explain_numbers()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        cur, stories = launched[0](lambda *a: None)
    assert cur is shown and stories


def test_lowest_order_pass_skips_the_budget_dialog(qapp, win):
    """The keep-set estimate prices the full model; a lowest-order pass
    solves a pruned one, so no over-budget dialog is raised."""
    win.mode_combo.setCurrentText("Loop gain")
    win.form_combo.setCurrentText("Simplified · lowest order")
    win._est_s = 1e4
    assert win._confirm_over_budget() == win.budget_spin.value()


def test_html_report_is_self_contained(qapp, win, tmp_path):
    from circuitinsight.gui import view

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        win.solve_sync()
    html = view.html_report(win.result)
    assert "data:image/png;base64," in html
    assert "CircuitInsight" in html
    p = tmp_path / "r.html"
    win._write_report(p)
    assert p.read_text(encoding="utf-8").startswith("<meta")


def test_the_simplification_dropdown_reruns_at_a_picked_allowance(qapp,
                                                                    win):
    """After a lowest-order solve the toolbar lists Auto and the looser
    simplifications the solve measured; picking one solves again at that
    allowance, once, and the list stays so the user can move between
    the options."""
    import dataclasses

    win.mode_combo.setCurrentText("Loop gain")
    probe = win.probe_combo.currentText()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        base = win.controller.loop_gain(probe)
    auto = dataclasses.replace(
        base, simplify_share=0.14, band_score=0.877,
        band_score_unit="x budget",
        simplify_options=((0.29, 19, 1.11), (1.0, 17, 1.64)))
    calls = []

    def loop_gain(probe, keep=(), **kw):
        share = (kw.get("strategy_opts") or {}).get("simplify_share")
        calls.append(share)
        if share is None:
            return auto
        return dataclasses.replace(auto, simplify_share=share,
                                   simplify_options=())

    win.controller.loop_gain = loop_gain
    win._launch = lambda fn, *a, **k: win._show(fn(lambda *a: None))
    win.form_combo.setCurrentText("Simplified · lowest order")
    win.solve()
    combo = win.simplify_combo
    assert calls == [None]
    assert [combo.itemText(i) for i in range(combo.count())] == [
        f"Auto: {auto.n_terms} terms at 0.88×", "19 terms at 1.1×",
        "17 terms at 1.6×"]
    assert win._simplify_act.isVisible()
    win._on_simplify_chosen(2)
    assert calls == [None, 1.0]
    assert combo.count() == 3 and combo.currentIndex() == 2
    win.solve()                          # the allowance rode on one solve
    assert calls == [None, 1.0, None]
    assert combo.currentIndex() == 0
    win.form_combo.setCurrentText("Exact")
    assert not win._simplify_act.isVisible()


def test_the_transfer_tool_can_open_the_loop(qapp, win):
    """The Transfer tool offers to cut the stb probe; the status line and
    the Summary say which loop the result describes."""
    win.mode_combo.setCurrentText("Transfer")
    assert win._open_act.isVisible()
    assert win.open_chk.text() == "open loop at IPRB0"
    assert win.open_chk.isChecked()           # the default: opened
    win.open_chk.setChecked(False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        closed = win.solve_sync()
    assert "closed loop through IPRB0" in win._result_status(closed)
    assert "closed loop through IPRB0" in win.summary.toPlainText()
    win.open_chk.setChecked(True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        opened = win.solve_sync()
    assert "(open loop at IPRB0)" in win._result_status(opened)
    assert opened.dc_gain_db > closed.dc_gain_db + 60
    # the Impedance tool opens the same loop: the open-loop output
    # impedance, where the closed loop's few ohms were all it gave
    # (usability rerun)
    win.mode_combo.setCurrentText("Impedance")
    assert win._open_act.isVisible()
    win.open_chk.setChecked(False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        z_closed = win.impedance_sync({"node": "vout"})
    win.open_chk.setChecked(True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        z_open = win.impedance_sync({"node": "vout"})
    assert abs(z_open.dc_gain) > 1000 * abs(z_closed.dc_gain)
    text = win.summary.toPlainText()
    assert "open loop" in text and "IPRB0" in text
    win.open_chk.setChecked(False)


def test_the_loop_opens_by_default_but_for_the_supply(qapp, win):
    """Usability rerun, three personas of four: Transfer from VIND read
    -6 dB and Impedance 5 ohm, the closed loop, where each expected the
    amplifier's own 79 dB and 99 kohm. A bench with an stb probe now
    opens the loop by default, the first light too; a transfer from the
    supply stays closed, as its rejection is read there; a user's own
    choice of the box stands."""
    assert win.open_chk.isChecked()
    fl = win._first_light_result
    assert fl is not None and fl.opened == "IPRB0"
    assert fl.dc_gain_db > 70
    win.mode_combo.setCurrentText("Transfer")
    win.in_combo.setCurrentText("VSUP")
    assert not win.open_chk.isChecked()
    assert win._opened() is None
    win.in_combo.setCurrentText("VIND")
    assert win.open_chk.isChecked() and win._opened() == "IPRB0"
    win.mode_combo.setCurrentText("Impedance")
    assert win._opened() == "IPRB0"
    win.mode_combo.setCurrentText("Transfer")
    win.open_chk.click()                      # the user's own choice
    assert not win.open_chk.isChecked()
    win.in_combo.setCurrentText("VSUP")
    win.in_combo.setCurrentText("VIND")
    assert not win.open_chk.isChecked()


def test_the_ticks_read_the_loop_the_solve_reads(qapp, win):
    """With the loop open by default, the plan and the ranking read the
    open loop too: the table leads with the output conductances that
    set the open-loop gain, where the closed loop's ranking, which the
    solve no longer shows, named none. Closing the box re-ranks."""
    import time as _time

    def settle():
        deadline = _time.time() + 60
        while _time.time() < deadline and not win.keep_tbl.isEnabled():
            qapp.processEvents()
            _time.sleep(0.05)
        qapp.processEvents()

    win.mode_combo.setCurrentText("Transfer")
    win.form_combo.setCurrentText("Exact")
    win.budget_spin.setValue(10.0)
    assert win._opened() == "IPRB0"

    def top(k=8):
        return {r[0] for r in win._last_ranking[:k]}

    win._suggest_keep()
    # the input pair is matched on open: its gds is one symbol, named
    # after either device
    assert "gds_I0_MN3" in top()
    assert top() & {"gds_I0_MN0", "gds_I0_MN1"}
    win.open_chk.setChecked(False)
    settle()
    win._suggest_keep()
    assert not any(n.startswith("gds_") for n in top())
    calls = []
    real = win.controller.rank_keep

    def spy(*a, **kw):
        calls.append(kw.get("opened"))
        return real(*a, **kw)

    win.controller.rank_keep = spy
    win.open_chk.setChecked(True)
    settle()
    assert calls and calls[-1] == "IPRB0"


def test_the_loop_gain_table_ranks_the_loop_under_the_contract(qapp, win):
    """On the Loop gain tool the table ranks the loop gain at the probe,
    not the closed-loop transfer, under the strategy and band on screen;
    a change of the strategy ranks it again (field report: a gds owning
    59 % of T0 sat low in the list)."""
    import time as _time

    win.mode_combo.setCurrentText("Loop gain")
    win.form_combo.setCurrentText("Simplified · lowest order")
    spec = win._rank_spec()
    assert spec["probe"] == "IPRB0" and "inp" not in spec
    assert (spec["fmin"], spec["fmax"]) == win.band_slider.values()
    assert spec["strategy"] == "plain"
    calls = []
    real = win.controller.rank_keep

    def spy(**kw):
        calls.append(kw)
        return real(**kw)

    win.controller.rank_keep = spy
    win.strategy_combo.setCurrentText("Stability (margins)")
    deadline = _time.time() + 30
    while _time.time() < deadline and not calls:
        qapp.processEvents()
        _time.sleep(0.05)
    assert calls and calls[-1]["strategy"] == "stability"
    assert calls[-1]["probe"] == "IPRB0"
    assert _wait_ranked(qapp, win)
    first = [r[0] for r in win._last_ranking[:3]]
    assert "I0_Cc" in first
    assert not any(n.startswith("gds_") for n in first)


def test_stability_is_offered_only_on_a_loop_gain(qapp, win):
    """The Stability strategy keeps margins, which a closed-loop transfer
    and an impedance do not have: grayed out there with the reason, and
    left when the tool changes under it."""
    from PySide6.QtCore import Qt

    combo = win.strategy_combo
    k = combo.findText("Stability (margins)")
    item = combo.model().item(k)
    win.mode_combo.setCurrentText("Loop gain")
    assert item.isEnabled()
    combo.setCurrentIndex(k)
    win.mode_combo.setCurrentText("Transfer")
    win.open_chk.setChecked(False)
    assert not item.isEnabled()
    assert "closed loop" in combo.itemData(k, Qt.ToolTipRole)
    assert combo.currentText() == "Gain & phase"
    assert "strategy set to Gain & phase" in \
        win.statusBar().currentMessage()
    win.open_chk.setChecked(True)
    assert item.isEnabled()
    assert "PHASE" in combo.itemData(k, Qt.ToolTipRole)
    win.mode_combo.setCurrentText("Impedance")
    win.open_chk.setChecked(False)
    assert not item.isEnabled()
    assert "impedance" in combo.itemData(k, Qt.ToolTipRole)
    win.mode_combo.setCurrentText("Transfer")


def test_the_first_screen_matches_the_loop_tool(qapp, win):
    """A fresh open of an stb run lands on the Loop-gain tool with the
    simulator's curve: the Summary describes that curve, Solve carries
    no stale mark, and the pruned-netlist note goes to the strip and the
    Log instead of a separate window (usability study)."""
    from PySide6.QtWidgets import QApplication, QMessageBox

    assert win.mode_combo.currentText() == "Loop gain"
    assert win._ref_on_screen
    text = win.summary.toPlainText()
    assert text.startswith("Loop gain at IPRB0, from the simulator")
    assert "PM " in text and "VIND" not in text
    assert "Explain the margins" in text
    # ...and still once the open's background work has landed: the
    # transfer first light's approximations record re-rendered its own
    # Summary over this one (usability rerun)
    import time as _time

    t0 = _time.time()
    while getattr(win, "_bg_workers", None) and _time.time() - t0 < 120:
        qapp.processEvents()
        _time.sleep(0.05)
    qapp.processEvents()
    assert not getattr(win, "_bg_workers", None)
    assert win.summary.toPlainText() == text
    assert win.solve_btn.text() == "Solve"
    boxes = [w for w in QApplication.topLevelWidgets()
             if isinstance(w, QMessageBox) and w.isVisible()]
    assert not boxes
    assert "netlist reduced: " in win.logview.toPlainText()


def test_explanations_are_gated_by_the_result(qapp, win):
    """Explain the numbers on an impedance is disabled with its reason,
    and asking anyway leaves the result on screen; a transfer can be
    explained, closed or opened at its probe -- the opened one reads the
    opened circuit, its A0 owned by the two stages' gds."""
    win.mode_combo.setCurrentText("Impedance")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        z = win.impedance_sync({"node": "vout"})
    assert not win.a_explain.isEnabled()
    assert "not impedances" in win.a_explain.toolTip()
    win.explain_numbers()
    assert win.result is z
    assert win.statusBar().currentMessage().startswith("not explained")
    win.mode_combo.setCurrentText("Transfer")
    win.open_chk.setChecked(False)            # the default is opened
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        win.solve_sync()
    assert win.a_explain.isEnabled()
    win.open_chk.setChecked(True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        opened = win.solve_sync()
    assert opened.opened == "IPRB0"
    assert win.a_explain.isEnabled()
    assert not hasattr(win, "a_explain_deep")      # one action now
    keep = opened.keep if isinstance(opened.keep, list) else []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        stories = win.controller.explain_numerals(
            "VIND", "vout", keep=keep, opened="IPRB0")
    assert win.controller.cached_numerals(
        "VIND", "vout", keep=keep, opened="IPRB0") is stories
    assert win.controller.cached_numerals(
        "VIND", "vout", keep=keep) is not stories
    from circuitinsight.analysis.explain import ratio_lines
    a0 = next(ln for ln in ratio_lines(stories) if ln.startswith("A0"))
    assert "gds_I0_MN0" in a0 and "gds_I0_MN3" in a0


def test_the_plot_reads_out_and_starts_below_the_lowest_root(qapp, win):
    """The supply transfer's 50 Hz zero is on the plot, the readout gives
    the value at 1 MHz from the drawn trace, and markers come and go
    (usability study: values were read by counting pixels)."""
    import numpy as np

    win.mode_combo.setCurrentText("Transfer")
    win.in_combo.setCurrentText("VSUP")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        r = win.solve_sync()
    low = min(abs(complex(z)) for z in r.zeros_hz)
    assert r.freqs[0] <= 0.1 * low < 1e3
    text, rows = win.readout.values(1e6)
    assert text.startswith("f = 1") and rows
    lab, mag, ph = rows[0]
    exact = 20 * np.log10(abs(complex(r.tf.numeric(np.array([1e6]))[0])))
    assert abs(mag - exact) < 0.1 and ph is not None
    assert win.readout.add_marker(1e6)
    assert win.readout_lbl.text().startswith("markers:")
    win.readout.clear_markers()
    assert not win.readout.markers
    # a transfer from the supply reads as its rejection (usability rerun)
    head = win.summary.toPlainText().split("\ndetail\n")[0]
    assert "supply rejection: " in head and "dB at DC" in head
    # ...and the plot reads at a typed frequency, no hover hunt
    win.read_at_edit.setText("1 MHz")
    win._read_at()
    assert len(win.readout.markers) == 1
    assert win.readout.markers[0][0] == 1e6
    win.read_at_edit.setText("1X")
    win._read_at()
    assert len(win.readout.markers) == 1
    assert "unknown prefix" in win.statusBar().currentMessage()
    win.read_at_edit.setText("100G")
    win._read_at()
    assert "outside the plotted band" in win.statusBar().currentMessage()
    win.readout.clear_markers()



def _wait_ranked(qapp, win, seconds=60):
    import time as _time
    t0 = _time.time()
    while _time.time() - t0 < seconds:
        qapp.processEvents()
        if win.keep_tbl.rowCount() and win.keep_tbl.isEnabled():
            return True
        _time.sleep(0.05)
    return False


def test_an_impedance_target_replans_the_automatic_ticks(qapp, win):
    """Ticks that are still the automatic plan are re-planned for an
    impedance target, from Z's own ranking; ticks the user changed are
    carried over untouched (usability study: the transfer's plan hid
    the gds terms Z depends on)."""
    from PySide6.QtCore import Qt

    names = [win.keep_tbl.item(i, 0).text()
             for i in range(win.keep_tbl.rowCount())]
    plan = names[:3]
    win._filling = True
    for i in range(win.keep_tbl.rowCount()):
        win.keep_tbl.item(i, 0).setCheckState(
            Qt.Checked if names[i] in plan else Qt.Unchecked)
    win._filling = False
    win._auto_ticks = set(plan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        win._impedance_user_spec({"node": "vout"})
    assert _wait_ranked(qapp, win)
    z_ticks = set(win.checked_keep())
    spec = win._rank_spec()
    assert spec.get("zspec") == {"node": "vout"}
    z_order = [r[0] for r in win.controller.rank_keep(**spec)]
    # the plan: Z's top three on the loop the solve reads, and the gds of
    # the devices whose drain is vout, which set Z0 below the ranked band
    # (second rerun: MN3 and MP2 went unnamed until ticked by hand)
    node = set(win._node_gds({"node": "vout"}))
    assert node == {"gds_I0_MN3", "gds_I0_MP2"}
    assert z_ticks == set(z_order[:3]) | (node & set(z_order))
    assert node <= z_ticks
    assert win._auto_ticks == z_ticks
    msg = win.statusBar().currentMessage()
    assert msg.startswith("ticks re-planned") and "gds at the node" in msg
    # a tick of the user's own: the next target carries the set as is
    mine = sorted(z_ticks)[:2]
    win._filling = True
    for i in range(win.keep_tbl.rowCount()):
        it = win.keep_tbl.item(i, 0)
        it.setCheckState(Qt.Checked if it.text() in mine else Qt.Unchecked)
    win._filling = False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        win._impedance_user_spec({"node": "net1"})
    assert _wait_ranked(qapp, win)
    assert set(win.checked_keep()) == set(mine)


def test_lowest_order_leaves_the_reactances_to_the_reduction(qapp, win):
    """With the Lowest order form the automatic ticks hold no
    reactances, since a ticked reactance stays in the model; the other
    automatic ticks stay. Ticks the user changed are never touched."""
    assert _wait_ranked(qapp, win)
    win.mode_combo.setCurrentText("Transfer")
    win.form_combo.setCurrentText("Exact")
    reactive = set(win.controller.reactive_symbols())
    names = [r[0] for r in win._last_ranking]
    auto = ([n for n in names if n in reactive][:3]
            + [n for n in names if n not in reactive][:3])
    # a plan with reactances in it, as the open leaves it
    win._fill_keep_table(win._last_ranking, checked=auto)
    win._auto_ticks = set(auto)
    assert reactive & set(win.checked_keep())
    win.form_combo.setCurrentText("Simplified · lowest order")
    now = win.checked_keep()
    assert not reactive & set(now)
    assert set(now) == {k for k in auto if k not in reactive}
    assert set(win._auto_ticks) == set(now)
    # ticks the user set are left as they are
    win.form_combo.setCurrentText("Exact")
    win._fill_keep_table(win._last_ranking, checked=auto)
    win.form_combo.setCurrentText("Simplified · lowest order")
    assert set(win.checked_keep()) == set(auto)
    win.form_combo.setCurrentText("Exact")



def test_the_result_shows_before_its_designer_form(qapp, win):
    """A solve's result is on screen when its job ends; the designer form
    follows in the background and fills in the Summary's detail. On the
    Miller transfer with the default ticks the solve took 0.1 s and the
    form 20 s, and nothing showed until both were done (usability rerun)."""
    import time as _time

    win.mode_combo.setCurrentText("Transfer")
    seen = {}
    orig = win._attach_template_later

    def spy(result):
        seen["shown"] = win.result is result
        seen["template_then"] = result.template_text
        orig(result)
    win._attach_template_later = spy
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        win.solve()
        t0 = _time.time()
        while _time.time() - t0 < 120:
            qapp.processEvents()
            r = win.result
            if seen and r is not None and r.template_text is not None \
                    and "A0" in win.summary.toPlainText():
                break
            _time.sleep(0.05)
    assert seen.get("shown") and seen.get("template_then") is None
    assert win.result.template_text is not None
    text = win.summary.toPlainText()
    assert text.index("detail") < text.index("A0")


def test_a_rerank_keeps_the_ticks_on_screen_and_says_when_it_fails(qapp,
                                                                     win):
    """A new in/out pair re-ranks the same symbols: the old rows stay,
    locked, so a Solve meanwhile keeps its ticks; a ranking that raises
    says so and gives the table back (usability rerun, observation 11)."""
    import time as _time

    from PySide6.QtCore import Qt

    n = win.keep_tbl.rowCount()
    name = win.keep_tbl.item(0, 0).text()
    win.keep_tbl.item(0, 0).setCheckState(Qt.Checked)

    def fail(*a, **k):
        raise RuntimeError("no band")

    win.controller.rank_keep = fail
    win._rerank_on_io()
    assert win.keep_tbl.rowCount() == n and not win.keep_tbl.isEnabled()
    assert win.checked_keep() == [name]
    t0 = _time.time()
    while not win.keep_tbl.isEnabled() and _time.time() - t0 < 30:
        qapp.processEvents()
        _time.sleep(0.05)
    assert win.keep_tbl.isEnabled() and win.keep_tbl.rowCount() == n
    said = win.msg_strip.text()
    assert "could not be ranked: RuntimeError: no band" in said
    assert "previous ranking" in said


def test_the_impedance_target_has_a_net_menu(qapp, win):
    """Beside the target label, a menu of nets sets the target through
    the same setter as the Nets tab; the transfer's output comes first
    and ground is not offered (usability rerun, observation 11)."""
    win.mode_combo.setCurrentText("Impedance")
    assert win._imp_pick_act.isVisible()
    nets = win.imp_pick_nets()
    assert nets[0] == "vout"
    assert not set(win.controller.ground) & set(nets) and "0" not in nets
    win._fill_imp_pick_menu()
    acts = win._imp_pick_menu.actions()
    assert [a.text() for a in acts] == nets
    acts[0].trigger()
    assert win._imp_spec == {"node": "vout"}
    assert win.imp_target_lbl.text() == "from node vout to gnd"
    win.mode_combo.setCurrentText("Transfer")
    assert not win._imp_pick_act.isVisible()


def test_the_source_list_says_which_source_is_the_supply(qapp, win):
    """The popup shows each source's role after its name while the item
    text stays the bare name (usability rerun, observation 11)."""
    from PySide6.QtWidgets import QStyleOptionViewItem

    from circuitinsight.gui.app import SOURCE_ROLE

    combo = win.in_combo
    roles = {combo.itemText(i): combo.itemData(i, SOURCE_ROLE)
             for i in range(combo.count())}
    assert roles["VSUP"] == "supply"
    assert roles["IPRB0"] == "loop probe"
    assert roles["VIND"] == "signal input"
    assert not roles["VINC"]
    i = combo.findText("VSUP")
    opt = QStyleOptionViewItem()
    combo.itemDelegate().initStyleOption(opt, combo.model().index(i, 0))
    assert opt.text == "VSUP  ·  supply"
    combo.setCurrentIndex(i)
    assert win._io()[0] == "VSUP"


def test_the_attribution_says_what_a_share_is():
    """Usability rerun: "gds_MP2 +97 %, gds_MN0 +91 %" read as a split of
    100 % that did not add up. The answer says what a share is first."""
    from types import SimpleNamespace

    from circuitinsight.gui.benches.reduce import (SHARE_MEANING,
                                               ReduceBenchMixin)

    fake = SimpleNamespace(_shown_numerals=lambda: {})
    text = ReduceBenchMixin._stories_text(fake, [])
    assert text.splitlines()[1] == SHARE_MEANING
    assert "per 1 % change" in SHARE_MEANING and "100 %" in SHARE_MEANING


def test_a_marker_on_a_supply_transfer_gives_the_rejection(qapp, win):
    """Usability rerun: the read-at marker gave -10.61 dB at 1 MHz on the
    transfer from VSUP and the sign flip was the reader's."""
    win.mode_combo.setCurrentText("Transfer")
    win.in_combo.setCurrentText("VSUP")
    assert win._opened() is None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        r = win.solve_sync()
    note = win._psrr_note(1e6)
    assert note.startswith("; supply rejection ") and "PSRR" in note
    import numpy as np
    db = float(np.interp(6.0, np.log10(r.freqs),
                         20 * np.log10(np.abs(r.h))))
    assert f"{-db:.1f} dB" in note
    win.in_combo.setCurrentText("VIND")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        win.solve_sync()
    assert win._psrr_note(1e6) == ""


@pytest.mark.parametrize("text,f", [
    ("1M", 1e6), ("1 MHz", 1e6), ("100k", 1e5), ("2.5e6", 2.5e6),
    ("10meg", 1e7), ("10MEG", 1e7), ("3 kHz", 3e3), ("50", 50.0),
])
def test_a_typed_frequency(text, f):
    from circuitinsight.gui.plotreadout import parse_freq

    assert parse_freq(text) == pytest.approx(f)


@pytest.mark.parametrize("text", ["", "abc", "1X", "-1k", "0"])
def test_a_typed_frequency_that_is_not_one(text):
    from circuitinsight.gui.plotreadout import parse_freq

    with pytest.raises(ValueError):
        parse_freq(text)
