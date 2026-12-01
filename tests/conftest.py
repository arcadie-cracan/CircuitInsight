import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import atexit
import gc
import itertools
import os
import shutil
import tempfile

# everything a test run writes outside tmp_path lives under this process's
# own scratch directory: pytest-xdist workers each import this file, so none
# of them can see another's state
_SCRATCH = Path(tempfile.mkdtemp(prefix="ci-test-"))
atexit.register(shutil.rmtree, _SCRATCH, ignore_errors=True)

# the solve-time calibration loads lazily from the user cache and every
# observed solve writes back to it: point both at a throwaway directory,
# so the suite neither depends on this machine's learned model nor
# teaches it test-sized lessons (set in the environment, so spawned
# engine processes inherit it)
os.environ["CIRCUITINSIGHT_CACHE_DIR"] = str(_SCRATCH / "cal")

# the venv's MKL cannot always load its threading layer, and then any complex
# LAPACK call kills the process
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
# most GUI tests read the keep table by row index: its singularity
# sections (a background solve that reorders it) stay off unless a
# test turns them on
os.environ.setdefault("CIRCUITINSIGHT_KEEP_SECTIONS", "0")
# the automatic coefficient pass after a solve runs off the GUI thread;
# tests that want it call it, others keep their timing
os.environ.setdefault("CIRCUITINSIGHT_AUTO_EXPLAIN", "0")

# Qt's offscreen platform on Windows finds no fonts unless told where they
# are, and then draws every glyph as a box: an ink measurement near a label
# reads the boxes (the junction-dot floor test read 10 px of ink where a
# bare dot has half of one)
if sys.platform == "win32":
    os.environ.setdefault(
        "QT_QPA_FONTDIR",
        os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts"))

# under xdist the cores are already spoken for: 16 workers each starting the
# default 14-process solver pool, with BLAS threads inside, would run slower
# than serial. Two pool processes keep the pool path exercised on the workers
# that have not imported Qt (_spawn_would_deadlock forces the rest serial).
if os.environ.get("PYTEST_XDIST_WORKER"):
    os.environ.setdefault("CIRCUITINSIGHT_WORKERS", "2")
    for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(_var, "1")

import pytest

from circuitinsight.gui import state as _state     # does not import Qt

_FIXTURES = (Path(__file__).parent / "fixtures").resolve()
_STATES = _SCRATCH / "states"
_state_path_beside_cin = _state.state_path


def _state_path_off_the_fixture_tree(cin, name="last"):
    """Autosave writes <cin>.last.cistate BESIDE the CIN, and ticks now
    restore from it by default -- with workers sharing the checked-in
    fixture tree, one test's autosave would become another's restored
    ticks. Same layout, but under this process's scratch directory; a CIN
    a test copied into tmp_path keeps the real rule."""
    p = _state_path_beside_cin(cin, name)
    try:
        rel = p.resolve().relative_to(_FIXTURES)
    except ValueError:
        return p
    out = _STATES / rel
    out.parent.mkdir(parents=True, exist_ok=True)
    return out


_state.state_path = _state_path_off_the_fixture_tree

_settings_files = itertools.count()


@pytest.fixture(autouse=True)
def _no_state_bleed_between_tests():
    """A test that opens a fixture in place must not inherit whatever the
    previous test left: fresh last-states and a fresh QSettings file for
    each test. (Without the latter, a window with no settings_path reads
    and writes the user's real settings.) Tests that WANT persistence copy
    their fixture into tmp_path and exercise it there."""
    shutil.rmtree(_STATES, ignore_errors=True)
    os.environ["CIRCUITINSIGHT_SETTINGS"] = str(
        _SCRATCH / f"settings{next(_settings_files)}.ini")
    yield


@pytest.fixture(autouse=True)
def _no_window_bleed_between_tests():
    """Destroy the windows a test leaves behind. They are held alive by
    their own signal connections, and QApplication.setStyleSheet repolishes
    every live widget: a theme switch that takes 0.3 s on its own took 116 s
    behind the suite's accumulated hundreds of windows. Closing also shuts
    down any engine child they own."""
    yield
    if "PySide6.QtWidgets" not in sys.modules:
        return
    from PySide6.QtCore import QCoreApplication, QEvent
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        return
    windows = app.topLevelWidgets()
    if not windows:
        return
    for w in windows:
        try:
            w.close()
        except Exception:
            # a window whose constructor raised has no working closeEvent.
            # It still has to go: left alive, it fails this teardown again
            # after every later test of the process
            pass
        w.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    # The Python halves of those windows are reference cycles. Until the
    # collector frees them, the wrappers they hold of items that are not
    # QObjects (QStandardItem) stay registered at addresses Qt has just
    # released, and a new Qt object allocated at one of them is handed the
    # stale wrapper: QToolBar.addWidget() returned a QStandardItem in a
    # MainWindow constructor, in about one parallel run of two.
    gc.collect()


@pytest.fixture(autouse=True)
def _no_calibration_bleed_between_tests():
    """Every estimate-then-tf() now teaches the in-process solve-time
    model: restore it after each test, so one test's lessons cannot move
    another's estimates."""
    est = sys.modules.get("circuitinsight.analysis.estimate")
    saved = (est._CAL, est._CAL_SETTLED) if est is not None else None
    yield
    if saved is not None:
        est._CAL, est._CAL_SETTLED = saved


@pytest.fixture
def resistive_ladder():
    """A factory: n series and n shunt resistors of distinct values driven
    by V1, output at node n<n>. Its answer is a sum of s-free monomials,
    a Fibonacci number of them."""
    from circuitinsight import Analyzer

    def make(n):
        inst = [{"name": "V1", "device_type": "vsource", "terminals": {"p": "n0", "n": "0"}}]
        for k in range(1, n + 1):
            inst += [{"name": f"RS{k}", "device_type": "resistor", "terminals": {"p": f"n{k - 1}", "n": f"n{k}"},
                      "params": {"r": f"{1000 * 1.3 ** k:.6g}"}},
                     {"name": f"RP{k}", "device_type": "resistor", "terminals": {"p": f"n{k}", "n": "0"},
                      "params": {"r": f"{10000 / 1.3 ** k:.6g}"}}]
        return Analyzer.from_cin({"cin_version": "0.1", "top": "main", "ground": ["0"],
                                  "definitions": {"main": {"ports": [], "instances": inst}}})
    return make


@pytest.fixture
def nested_gmc():
    """A factory for the four-stage nested Gm-C amplifier of You et al.
    1997 at their design: an Analyzer, input VI,
    output vo."""
    import numpy as np

    from circuitinsight import Analyzer

    def make():
        """The four-stage nested Gm-C amplifier of You et al. 1997 at their
        design of Section V: f_1 : f_2 : f_3 : f_4 = 1 : 2 : 5 : 5 MHz,
        C_m1 = C_m2 = C_m3 = 5 pF, C_L = 10 pF, g_mfi = g_mi, 25 dB a stage."""
        pi2 = 2 * np.pi
        cl, cm = 10e-12, 5e-12
        gm = [pi2 * 1e6 * cm, pi2 * 2e6 * cm, pi2 * 5e6 * cm, pi2 * 5e6 * cl]
        g = lambda n, p, q, cp, cn, v: {"name": n, "device_type": "vccs",  # noqa: E731
                                        "terminals": {"p": p, "n": q, "cp": cp, "cn": cn}, "params": {"gm": repr(v)}}
        r = lambda n, p, q, v: {"name": n, "device_type": "resistor", "terminals": {"p": p, "n": q}, "params": {"r": repr(v)}}  # noqa: E731
        c = lambda n, p, q, v: {"name": n, "device_type": "capacitor", "terminals": {"p": p, "n": q}, "params": {"c": repr(v)}}  # noqa: E731
        nodes = ["in", "v1", "v2", "v3", "vo"]
        inst = [{"name": "VI", "device_type": "vsource", "terminals": {"p": "in", "n": "0"}}]
        for i in range(1, 5):
            a, b = nodes[i - 1], nodes[i]
            ctl = ("0", "in") if i == 1 else (a, "0")
            inst.append(g(f"Gm{i}", "0", b, *ctl, gm[i - 1]) if i < 4 else g(f"Gm{i}", b, "0", *ctl, gm[i - 1]))
            inst.append(r(f"Ro{i}", b, "0", 10 ** (25 / 20) / gm[i - 1]))
            if i < 4:
                inst.append(c(f"Cm{i}", "vo", b, cm))
                inst.append(g(f"Gmf{i}", "vo", "0", *ctl, gm[i - 1]))
        inst.append(c("CL", "vo", "0", cl))
        return Analyzer.from_cin({"cin_version": "0.1", "top": "main", "ground": ["0"],
                                  "definitions": {"main": {"ports": [], "instances": inst}}})
    return make
