"""One Explain the numbers: the coefficient pass runs after every solve
for the hovers, and the menu action resolves every number, beside kept
letters too, with no separate 'deep' action."""
import os
import time
import warnings
from pathlib import Path

import pytest

pytest.importorskip("PySide6")
try:
    import PySide6.QtWidgets  # noqa: F401
except Exception as exc:                                  # pragma: no cover
    pytest.skip(f"PySide6.QtWidgets not loadable: {exc}",
                allow_module_level=True)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

FIX = Path(__file__).resolve().parent / "fixtures" / "spectre" / "miller"


@pytest.fixture(scope="module")
def qapp():
    import circuitinsight.gui.exprweb  # noqa: F401
    from PySide6.QtWidgets import QApplication
    yield QApplication.instance() or QApplication([])


def _win():
    from circuitinsight.gui.app import MainWindow

    w = MainWindow()
    type(w).settings_path = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        w.open_session(FIX / "tb_ota2s_stb.cin.json", FIX / "psf_stb", None)
    return w


def test_one_action_routes_by_the_keep_set(qapp):
    w = _win()
    try:
        assert not hasattr(w, "a_explain_deep")
        launched = []
        w._launch = lambda fn, label, **kw: launched.append((label, fn, kw))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = w.controller.loop_gain("IPRB0", keep=["gm_I0_MP2", "I0_Cc"])
            w._show(r)
        w.explain_all()
        assert len(launched) == 1 and "resolving each numeral" in launched[0][0]
        launched.clear()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r0 = w.controller.loop_gain("IPRB0")
            w._show(r0)
        w.explain_all()
        assert len(launched) == 1
        assert "explaining the numbers" in launched[0][0]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cur, stories = launched[0][1](lambda *a: None)
        launched[0][2]["on_done"]((cur, stories))
        assert "the numbers, explained" in w.summary.toPlainText()
        assert "covers every number" in w.statusBar().currentMessage()
    finally:
        w.close()


def test_the_coefficient_pass_runs_after_a_solve(qapp, monkeypatch):
    """With the automatic pass on, a solve's coefficient stories arrive
    off the GUI thread and feed the hovers; the Summary gains the block
    only when Explain the numbers is asked of that result."""
    monkeypatch.setenv("CIRCUITINSIGHT_AUTO_EXPLAIN", "1")
    w = _win()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = w.controller.loop_gain("IPRB0")
            w._show(r)
            t0 = time.time()
            while time.time() - t0 < 60:
                qapp.processEvents()
                if w.controller.cached_numerals(r.inp, r.out, keep=[]):
                    break
                time.sleep(0.05)
        assert w.controller.cached_numerals(r.inp, r.out, keep=[])
        w.summary.setPlainText(w._summary_with_extras(r))
        assert "the numbers, explained" not in w.summary.toPlainText()
    finally:
        w.close()


def test_a_click_on_an_unresolved_number_explains(qapp):
    """With letters kept and the numbers beside them not resolved yet,
    the Expression view offers the click: the payload says so, the
    hover ends with the note, and the bridge's request runs Explain the
    numbers. Once resolved, a click ticks a part instead."""
    from circuitinsight.gui import exprweb

    w = _win()
    try:
        if w.exprweb is None:
            pytest.skip("no WebEngine: the Expression view is a canvas")
        sent = []
        orig = w.exprweb.set_payload
        w.exprweb.set_payload = lambda p: (sent.append(p), orig(p))
        launched = []
        w._launch = lambda fn, label, **kw: launched.append(label)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = w.controller.loop_gain("IPRB0", keep=["gm_I0_MP2", "I0_Cc"])
            w._show(r)
        assert sent and sent[-1]["can_explain"] is True
        w.exprweb.bridge.explainRequested.emit()
        assert launched and "resolving each numeral" in launched[-1]

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            deep = w.controller.explain_per_numeral(
                r.inp, r.out, keep=r.keep, zeroed=r.zeroed, fast=True)
            w._on_explain_deep_done(deep)
        assert sent[-1]["can_explain"] is False
        assert exprweb.ExprBridge.explainRequested is not None
    finally:
        w.close()


def test_the_page_script_parses():
    """The Expression page's script, checked by Node when it is there."""
    import re
    import shutil
    import subprocess

    node = shutil.which("node")
    if node is None:
        pytest.skip("node not installed")
    html = (Path(__file__).resolve().parents[1] / "src" / "circuitinsight"
            / "gui" / "assets" / "expr.html").read_text(encoding="utf-8")
    scripts = re.findall(r"<script>(.*?)</script>", html, re.S)
    assert scripts
    js = "\n".join(scripts)
    out = subprocess.run([node, "--check", "-"], input=js, text=True,
                         capture_output=True)
    assert out.returncode == 0, out.stderr
