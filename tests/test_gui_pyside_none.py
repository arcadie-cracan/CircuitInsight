"""PySide6 must not take references from None it never gave.

PySide6 6.12.0 on Python 3.11 does: every Qt call that returns None,
a void method or a value that converts to None, lowers None's
reference count by one. Python 3.12 made None immortal, so it is safe
there; on 3.11 the count reaches zero after a few thousand calls and
the interpreter aborts ("none_dealloc: deallocating None"). GitHub's
Ubuntu 3.11 runner died that way at the end of the 0.8.0 to 0.8.2
suites, and the GUI itself would die the same way in use.

pyproject.toml keeps PySide6 below 6.12 on Python 3.11. This test names
the bug if a release that still has it is installed there anyway, and
tells when the bound can be lifted: install the candidate on 3.11 and
run this file.
"""
import gc
import os
import sys

import pytest

pytest.importorskip("PySide6")
try:
    import PySide6.QtWidgets  # noqa: F401
except Exception as exc:                          # broken Qt install
    pytest.skip(f"PySide6.QtWidgets not loadable: {exc}",
                allow_module_level=True)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(scope="module")
def qapp():
    import circuitinsight.gui.exprweb  # noqa: F401  (import order for WebEngine)
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


@pytest.mark.skipif(sys.version_info >= (3, 12),
                    reason="None is immortal from Python 3.12")
def test_qt_calls_returning_none_keep_none_s_count(qapp):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QComboBox, QLabel

    import PySide6

    cb = QComboBox()
    cb.addItems(["a", "b"])
    lbl = QLabel("x")
    calls = {
        "a void method, QLabel.setText": lambda: lbl.setText("x"),
        "a void method, QComboBox.setCurrentIndex":
            lambda: cb.setCurrentIndex(0),
        "a value that converts to None, QComboBox.itemData":
            lambda: cb.itemData(0, Qt.UserRole + 7),
    }
    n = 50
    for what, call in calls.items():
        gc.collect()
        before = sys.getrefcount(None)
        for _ in range(n):
            call()
        gc.collect()
        lost = before - sys.getrefcount(None)
        assert lost < n // 2, (
            f"PySide6 {PySide6.__version__} took {lost} references from "
            f"None in {n} calls of {what}: on Python 3.11 the interpreter "
            f"aborts once None's count reaches zero. Keep PySide6 below "
            f"this release on 3.11 (pyproject.toml)")
