"""GUI P0 (docs/gui-ux-review.md): splitter sizing, persistence +
recents, cancellable worker, toolbar shortcuts, copy-LaTeX. Headless.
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

FIX = Path(__file__).resolve().parent / "fixtures" / "spectre" / "ota5t"


@pytest.fixture(scope="module")
def qapp():
    import circuitinsight.gui.exprweb  # noqa: F401  (import order for WebEngine)
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    yield app


@pytest.fixture()
def win(qapp, tmp_path):
    from circuitinsight.gui.app import MainWindow

    MainWindow.settings_path = str(tmp_path / "gui.ini")
    w = MainWindow()
    yield w
    w.close()
    MainWindow.settings_path = None


def test_splitter_gives_plots_the_width(qapp, win):
    """The P0-a bug: setSizes before show() was clobbered and the plots
    collapsed to a sliver. With stretch factors + showEvent re-apply the
    right pane must end up wider than the left."""
    win.resize(1400, 860)
    win.show()
    qapp.processEvents()
    left, right = win.h_split.sizes()
    assert right > left, f"plots pane squeezed: left={left}, right={right}"


def test_settings_roundtrip_and_recents(qapp, tmp_path, win):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        win.open_session(str(FIX / "tb_ota5t.cin.json"), str(FIX / "psf"))
    win.mag_spin.setValue(2.5)
    win.close()                                   # persists via closeEvent

    from circuitinsight.gui.app import MainWindow
    w2 = MainWindow()
    try:
        assert w2.mag_spin.value() == pytest.approx(2.5)
        pairs = w2.recents()
        assert pairs and pairs[0][0].endswith("tb_ota5t.cin.json")
        # the File menu shows it
        acts = [a.text() for a in w2.m_recent.actions()]
        assert any("tb_ota5t" in a for a in acts)
    finally:
        w2.close()


def test_worker_cancel_lands_between_grid_points(qapp):
    from circuitinsight.gui.app import _Worker

    state = {"cancelled": False, "done": False, "steps": 0}

    def slow(progress):
        for i in range(10_000):
            state["steps"] = i
            progress(i, 10_000)                   # cancellation checkpoint
        return "finished"

    w = _Worker(slow)
    w.cancelled.connect(lambda: state.__setitem__("cancelled", True))
    w.done.connect(lambda _: state.__setitem__("done", True))
    w.cancel()                                    # pre-cancelled: first cb raises
    w.start()
    assert w.wait(5000)
    qapp.processEvents()
    assert state["cancelled"] and not state["done"]
    assert state["steps"] == 0


def test_shortcuts_and_toolbar(qapp, win):
    from PySide6.QtGui import QKeySequence

    assert win.toolbar is not None
    assert win.a_solve.shortcut() == QKeySequence("Ctrl+Return")
    assert win.a_export.shortcut() == QKeySequence("Ctrl+E")
    assert win.a_copy_tex.shortcut() == QKeySequence("Ctrl+L")
    # the two toolbars are real QToolBars on the window (shared row)
    from PySide6.QtWidgets import QToolBar
    assert len(win.findChildren(QToolBar)) >= 2


def test_copy_latex_puts_tf_on_clipboard(qapp, win):
    from PySide6.QtWidgets import QApplication

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        win.open_session(str(FIX / "tb_ota5t.cin.json"), str(FIX / "psf"))
        win.solve_sync()
    assert win.a_copy_tex.isEnabled()
    # the displayed form, as one align* block
    win.copy_latex()
    text = QApplication.clipboard().text()
    assert text.startswith(r"\begin{align*}") and "&=" in text
    # the expanded H(s) has its own verb
    win.copy_latex_expanded()
    text = QApplication.clipboard().text()
    assert text.startswith("H(s) = ")
    assert "s" in text and len(text) > 20


def test_progress_text_names_the_phase_and_ticks_elapsed(qapp, win):
    """A solve that cannot report units still has to look alive: without an
    elapsed clock an indeterminate bar makes "working" and "wedged" look
    identical. The estimate rides along so a bad one is visible while you
    wait, not only afterwards."""
    import time as _t

    win._est_s = 4.0

    win._run_est = 4.0          # what _launch records
    win._live_est = None
    win._t0 = _t.monotonic() - 1.0
    win._set_phase("preparing")
    txt = win.progress.format()
    assert txt.startswith("preparing")
    assert "1s" in txt and "~4s" in txt           # estimate rides along

    # once elapsed OVERTAKES it, the estimate grows rather than
    # asserting a finish time that has already passed
    win._t0 = _t.monotonic() - 7.0
    win._refresh_progress()
    txt = win.progress.format()
    assert "7s" in txt and "(over)" in txt
    assert win._live_est > 7.0

    win._on_progress(3, 28)                       # mid-sweep
    txt = win.progress.format()
    assert "evaluating" in txt and "3/28" in txt
    # the TEXT carries the units; the BAR is time-driven (elapsed over
    # the live estimate) so it keeps moving between unit reports
    assert win.progress.maximum() == 1000
    assert 0 < win.progress.value() <= 1000

    win._on_progress(28, 28)                      # sweep done, rebuild left
    assert "reconstructing" in win.progress.format()
    assert win.progress.maximum() == 1000         # still time-driven


def test_progress_flags_an_estimate_that_has_been_blown(qapp, win):
    import time as _t

    win._est_s = 2.0

    win._run_est = 2.0          # what _launch records
    win._live_est = None
    win._t0 = _t.monotonic() - 30.0
    win._set_phase("evaluating", 5, 40)
    # the estimate self-corrects (30 s at 1/8 done projects ~240 s), so
    # elapsed no longer overtakes it -- what must stay visible is that
    # the PROMISE was blown: the live number ran away from the
    # pre-solve one
    txt = win.progress.format()
    assert "(over)" in txt
    assert win._live_est > 1.5 * win._est_s


def _fresh_run(win, run_est=None):
    """The state _launch leaves before the worker starts."""
    import time as _t

    win._est_s = run_est
    win._run_est = run_est
    win._live_est = None
    win._stage = None
    win._t0 = _t.monotonic()
    win._phase_totals, win._phase_runs = {}, {}
    win._phase, win._phase_t0 = None, None
    win._set_phase("preparing")


def test_named_stages_label_the_bar_of_a_lowest_order_solve(qapp, win):
    """A lowest-order solve is a pursuit, a solve of the pruned model, a
    combination and a simplification. Its units used to be read as one
    solver's: the pursuit as 'evaluating', all after it as
    'reconstructing', projected from the pursuit's time (field report: a
    stalled Tian combination shown as 'reconstructing', 5010 s against a
    projected 32 s). The engine names each stage, and units count as a
    solver's only in the solving stage."""
    _fresh_run(win)
    win._on_note("phase: pruning reactances")
    win._on_progress(10, 73)
    assert win.progress.format().startswith("pruning reactances 10/73")
    win._on_progress(73, 73)                      # the pursuit's end ...
    txt = win.progress.format()
    assert txt.startswith("pruning reactances") and "reconstructing" not in txt
    win._on_note("- CL removed -> error 0.37 (0 reactance(s) stay)")
    win._on_note("phase: solving")
    assert win.progress.format().startswith("solving")
    win._on_progress(3, 28)                       # the solver's own units
    assert win.progress.format().startswith("evaluating 3/28")
    win._on_progress(28, 28)
    assert win.progress.format().startswith("reconstructing")
    win._on_note("phase: combining")
    assert win.progress.format().startswith("combining")
    win._on_note("phase: simplifying")
    assert win.progress.format().startswith("simplifying")
    log = win.logview.toPlainText()
    assert "CL removed" in log                    # ordinary notes are logged
    assert "phase: pruning reactances (at" in log
    assert "phase: combining (at" in log
    # no pursuit-based projection: none before the solving stage. The
    # solver's own projection after its evaluation may log or not, as
    # the clock runs (CI logged one where this machine did not)
    before = log.split("phase: solving")[0]
    assert "projected total" not in before
    win._t0 = None


def test_a_phase_projects_from_its_own_rate(qapp, win):
    """Units done since the phase began, over the seconds since it began:
    a solve that starts 60 s into a run and does 10 of 40 units in 10 s
    ends near 60 + 40 s, not at 70 s / (10/40) = 280 s."""
    _fresh_run(win)
    win._on_note("phase: solving")
    win._t0 -= 60.0                               # 60 s spent before it
    win._on_progress(1, 40)                       # enters evaluating at 1
    win._t0 -= 10.0
    win._phase_t0 -= 10.0                         # 10 s into the phase
    win._on_progress(11, 40)
    assert 95 < win._live_est < 110
    win._t0 = None


def test_lowest_order_launch_quotes_no_estimate(qapp, win):
    """The keep-set estimate prices the full model's exact solve: a
    lowest-order pass neither quotes it nor teaches the time model
    from it."""
    assert win._estimate_kw({"form": "lowest"})["est_s"] is None
    assert "prunes" in win._estimate_kw({"form": "lowest"})["est_why"]
    assert win._estimate_kw({"form": "simplified"}) == {}
    assert win._estimate_kw({}) == {}


def test_open_error_text_diagnoses_stale_op(qapp):
    """A join failure names missing OP records; the dialog adds the
    diagnosis (an edited schematic Analyzed against the pre-edit
    simulation) and the remedy. Other failures stay untouched."""
    from circuitinsight.gui.app import MainWindow

    e = RuntimeError("OP join failed: I0.NM30: no OP record found")
    t = MainWindow._open_error_text(e)
    assert "RuntimeError" in t and "predates the netlist" in t
    assert "DEACTIVATED" in t
    assert "predates" not in MainWindow._open_error_text(ValueError("x"))
