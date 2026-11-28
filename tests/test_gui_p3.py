"""Usability phase 3.3: one number format, a changed form marks the
result on screen as stale, and plain labels with the term kept in the
tooltip."""
import os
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

FIX = Path(__file__).resolve().parent / "fixtures" / "spectre"


@pytest.fixture(scope="module")
def qapp():
    import circuitinsight.gui.exprweb  # noqa: F401
    from PySide6.QtWidgets import QApplication
    yield QApplication.instance() or QApplication([])


def test_numbers_form_and_labels(qapp):
    from circuitinsight.gui.app import MainWindow

    w = MainWindow()
    type(w).settings_path = None
    try:
        # one number format, whatever the desktop's locale
        assert w.mag_spin.textFromValue(1.0) == "1.00"
        assert w.comp_pm_spin.textFromValue(60.0) == "60.00"
        # plain labels, the term in the tooltip
        assert w._budget_lbl.text().strip() == "allowed error:"
        assert "error budget" in w._budget_lbl.toolTip()
        assert w.ledger_btn.text() == "Explain the margins"
        assert "margin ledger" in w.ledger_btn.toolTip()
        assert "ĝm" in w.a_lump_gmb.text() and "Lump" not in w.a_lump_gmb.text()

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            w.open_session(FIX / "miller" / "tb_ota2s_stb.cin.json",
                           FIX / "miller" / "psf_stb", None)
            w.mode_combo.setCurrentText("Transfer")
            w.form_combo.setCurrentText("Exact")
            r = w.controller.solve("VIND", "vout", keep=[])
            w._show(r)
        w._refresh_solve_hint()
        assert w.solve_btn.text() == "Solve"
        # a changed form leaves an exact result on screen: stale
        w.form_combo.setCurrentText("Simplified · lowest order")
        assert w.solve_btn.text() == "Solve *"
        assert "the form" in w.solve_btn.toolTip()
        # changed back to the result's own form: not stale
        w.form_combo.setCurrentText("Exact")
        assert w.solve_btn.text() == "Solve"

        # an applied compensation changes the circuit under the result
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            w.controller.apply_compensation(
                "IPRB0", [dict(node_a="I0.net1", node_b="vout",
                               C=3.78e-12, R=3.75e3)],
                removed=("I0.Cc", "I0.Rz"))
        w._refresh_solve_hint()
        assert w.solve_btn.text() == "Solve *"
        assert "the compensation" in w.solve_btn.toolTip()
        w.controller.revert_compensation()
        w._refresh_solve_hint()
        assert w.solve_btn.text() == "Solve"
    finally:
        w.close()
