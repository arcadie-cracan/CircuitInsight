"""GUI tail: Modes and GFT benches, matches-list UX, keep filter.
Headless."""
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

FIX = Path(__file__).resolve().parent / "fixtures" / "spectre"


@pytest.fixture(scope="module")
def qapp():
    import circuitinsight.gui.exprweb  # noqa: F401
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    yield app


def _win(tmp_path, cin, psf):
    from circuitinsight.gui.app import MainWindow

    MainWindow.settings_path = str(tmp_path / "gui.ini")
    w = MainWindow()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        w.open_session(str(cin), str(psf))
    return w


def test_modes_bench(qapp, tmp_path):
    w = _win(tmp_path, FIX / "fd" / "tb_fdota_stb.cin.json",
             FIX / "fd" / "psf_dm")
    try:
        w.mode_combo.setCurrentText("Modes")
        assert w.probe2_combo.count() >= 2
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            rep = w.modes_sync("FDPRB.IPRB_DM", "FDPRB.IPRB_CM")
        assert rep.margins[0][0] == pytest.approx(64.9, abs=0.3)
        # the CM margin is the sensitive one: auto-matching once fused the
        # input pair with the CMFB devices and distorted it to 55.3
        assert rep.margins[1][0] == pytest.approx(61.5, abs=0.3)
        labels = [ln.get_label() for ln in w.canvas.figure.axes[0].get_lines()]
        assert any("PM 64.9" in ln for ln in labels)
        assert "modes:" in w.msg_strip.text()
        assert "Schur certificate" in w.msg_strip.text()
    finally:
        w.close()
        type(w).settings_path = None


def test_gft_bench_exact_badge(qapp, tmp_path):
    w = _win(tmp_path, FIX / "miller" / "tb_ota2s_stb.cin.json",
             FIX / "miller" / "psf_stb")
    try:
        w.mode_combo.setCurrentText("GFT")
        w.in_combo.setCurrentText("VIND")
        w.out_combo.setCurrentText("vout")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            payload = w.gft_sync("IPRB0", "VIND", "vout", "vin_p", -1)
        assert payload["residual"] == 0.0
        assert "EXACT" in w.msg_strip.text()
        labels = [ln.get_label() for ln in w.canvas.figure.axes[0].get_lines()]
        assert "H" in labels and "feedthrough" in labels
    finally:
        w.close()
        type(w).settings_path = None


def test_gft_reference_defaults_to_the_other_input(qapp, tmp_path):
    """The error reference combo took its first net, vout: on a follower
    with the probe in the feedback wire that is the probe's own node,
    the null row vanishes and the first GFT Solve failed with "Singular
    matrix". The circuit suggests the input pair's other gate, a
    reference the user picks stays, and a probe terminal is refused
    with a message that names the suggestion."""
    from circuitinsight.engine.mna import MnaError

    w = _win(tmp_path, FIX / "miller" / "tb_ota2s_stb.cin.json",
             FIX / "miller" / "psf_stb")
    try:
        assert w.probe_combo.currentText() == "IPRB0"
        assert w.gft_ref_combo.currentText() == "vin_p"
        assert w.controller.gft_suggested_ref("IPRB0") == "vin_p"
        w.gft_ref_combo.setCurrentText("net1")
        w.gft_ref_combo.activated.emit(w.gft_ref_combo.currentIndex())
        w._suggest_gft_ref()
        assert w.gft_ref_combo.currentText() == "net1"   # the user's
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            with pytest.raises(MnaError, match="here vin_p"):
                w.controller.gft_quartet("IPRB0", "VIND", "vout", "vout", -1)
    finally:
        w.close()
        type(w).settings_path = None


def test_match_decorations_unmatch_and_tint(qapp, tmp_path):
    """Match sets live on the Instances tree: every member wears 🔗n and
    the group tint; Unmatch with a linked member selected dissolves
    exactly that group."""
    from circuitinsight.gui.devtree import LINK

    w = _win(tmp_path, FIX / "ota5t" / "tb_ota5t.cin.json",
             FIX / "ota5t" / "psf")
    try:
        assert len(w._match_groups) >= 1          # auto-setup suggested pairs
        linked = [it for it in w.devices.leaf_items() if LINK in it.text(0)]
        assert len(linked) >= 2                   # members carry the mark
        tinted = sum(1 for it in linked
                     if it.background(0).color().name() != "#000000")
        assert tinted == len(linked)              # and the group tint
        n0 = len(w._match_groups)
        # the name BEFORE unmatching: set_groups rebuilds the tree (the
        # alphabetical ordering re-sorts), so held items do not survive
        member = w.devices.device_name(linked[0])
        w.devices.setCurrentItem(linked[0])       # select one member
        w.unmatch_selected()
        assert len(w._match_groups) == n0 - 1
        assert all(member not in g for g in w._match_groups)
    finally:
        w.close()
        type(w).settings_path = None


def test_keep_filter_hides_rows(qapp, tmp_path):
    w = _win(tmp_path, FIX / "ota5t" / "tb_ota5t.cin.json",
             FIX / "ota5t" / "psf")
    try:
        assert w.keep_tbl.rowCount() > 4
        w.keep_filter.setText("gm_")
        hidden = sum(w.keep_tbl.isRowHidden(i)
                     for i in range(w.keep_tbl.rowCount()))
        shown = w.keep_tbl.rowCount() - hidden
        assert hidden > 0 and shown > 0
        for i in range(w.keep_tbl.rowCount()):
            if not w.keep_tbl.isRowHidden(i):
                assert "gm_" in w.keep_tbl.item(i, 0).text()
        w.keep_filter.setText("")
        assert not any(w.keep_tbl.isRowHidden(i)
                       for i in range(w.keep_tbl.rowCount()))
    finally:
        w.close()
        type(w).settings_path = None


def test_session_report_accumulates(qapp, tmp_path):
    w = _win(tmp_path, FIX / "miller" / "tb_ota2s_stb.cin.json",
             FIX / "miller" / "psf_stb")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            w.in_combo.setCurrentText("VIND")
            w.out_combo.setCurrentText("vout")
            # the auto plan budgets the TRANSFER solve; on a fast
            # machine it ticks enough symbols (cap-matrix k-terms
            # included) that the unbudgeted hybrid Tian loop gain
            # below runs away. This test is about the report, so it
            # runs numeric: untick everything, deterministically
            from PySide6.QtCore import Qt
            for i in range(w.keep_tbl.rowCount()):
                it = w.keep_tbl.item(i, 0)
                if it is not None:
                    it.setCheckState(Qt.Unchecked)
            w.solve_sync()
            w.add_to_report()
            w.loop_gain_sync("IPRB0")
            w.add_to_report()
        assert len(w._report_sections) == 2
        assert w.a_export_session.isEnabled()
        from circuitinsight.gui import view
        html = view.session_report("t", w._report_sections)
        assert html.count("<h2>") == 2
        assert html.count("data:image/png;base64,") == 2
        assert "T@IPRB0" in html
    finally:
        w.close()
        type(w).settings_path = None


def test_csv_traces_and_region_column(qapp, tmp_path):
    from circuitinsight.gui import view

    w = _win(tmp_path, FIX / "ota5t" / "tb_ota5t.cin.json",
             FIX / "ota5t" / "psf")
    try:
        regions = [w.devices.info(it)["region"]
                   for it in w.devices.leaf_items()
                   if w.devices.info(it)["type"] == "mosfet"]
        assert regions and all(r == "sat" for r in regions if r)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            w.solve_sync()
        csv = view.traces_csv(w.result)
        lines = csv.strip().splitlines()
        assert lines[0].startswith("freq_hz,model_db,model_deg")
        assert len(lines) > 100
    finally:
        w.close()
        type(w).settings_path = None


def test_group_toggle_preserves_checks(qapp, tmp_path):
    w = _win(tmp_path, FIX / "ota5t" / "tb_ota5t.cin.json",
             FIX / "ota5t" / "psf")
    try:
        before = set(w.checked_keep())
        assert before                              # auto-setup ticked some
        n = w.keep_tbl.rowCount()
        w.group_chk.setChecked(True)
        assert w.keep_tbl.rowCount() == n
        assert set(w.checked_keep()) == before
    finally:
        w.close()
        type(w).settings_path = None


def test_mode_and_band_shading_persist(qapp, tmp_path):
    from circuitinsight.gui.app import MainWindow

    w = _win(tmp_path, FIX / "ota5t" / "tb_ota5t.cin.json",
             FIX / "ota5t" / "psf")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            w.simplify_sync()
        assert w.result.band_fmin == 1e3           # carried on the Result
        # the shaded band renders as a patch on both axes
        assert len(w.canvas.figure.axes[0].patches) >= 1
        w.mode_combo.setCurrentText("Loop gain")
        w.close()
        w2 = MainWindow()
        try:
            assert w2.mode_combo.currentText() == "Loop gain"
        finally:
            w2.close()
    finally:
        type(w).settings_path = None


def test_impedance_bench_with_xf_truth(qapp, tmp_path):
    """The Impedance bench: any isource/vsource is a port candidate
    (IPORT first in controller.ports -- the tool itself has no port
    dropdown, its target is the toolbar sentence); the run's xf result
    is the overlay truth, and with the GUI's matrix cap model the
    reconstruction tracks it to ~0.01 dB."""
    import numpy as np

    w = _win(tmp_path, FIX / "follower3p" / "tb_follower3p.cin.json",
             FIX / "follower3p" / "psf_z")
    try:
        assert "xf" in w.controller.analyses()
        w.mode_combo.setCurrentText("Impedance")
        assert w.controller.ports[0] == "IPORT"
        # the probe combo is loop-gain vocabulary: hidden here, and
        # never the impedance target
        assert not w._probe_act.isVisible()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            r = w.impedance_sync("IPORT")
        # re-pinned twice: first for the weighted match-value default
        # (978.4, measured 2026-07-30 -- the price of the suggested
        # match overwriting the follower's devices), then for the
        # common-node structural rule (2026-08-23), which rightly
        # suggests NO matches on this bench -- the followers share no
        # net -- so Z tracks xf at DC to 8e-5 dB again
        assert w.controller.suggest_matches() == []
        assert abs(r.dc_gain) == pytest.approx(986.8, abs=1.0)
        assert r.h_ref is not None and "xf" in r.ref_label
        err = np.max(np.abs(20 * np.log10(np.abs(r.h) / np.abs(r.h_ref))))
        assert err < 0.1
        assert "Z(IPORT)" in w._history_label(r)
    finally:
        w.close()
        type(w).settings_path = None


def test_modes_bench_overlays_the_runs_stb(qapp, tmp_path):
    """The Modes plot carries the run's own stb curve on the matching
    locus -- simulator truth wherever it exists."""
    w = _win(tmp_path, FIX / "fd" / "tb_fdota_stb.cin.json",
             FIX / "fd" / "psf_dm")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            w.modes_sync("FDPRB.IPRB_DM", "FDPRB.IPRB_CM")
        labels = [ln.get_label() for ln in w.canvas.figure.axes[0].get_lines()]
        assert any("Spectre stb" in ln for ln in labels)
    finally:
        w.close()
        type(w).settings_path = None


def test_latex_aliases_edit_persist_and_render(qapp, tmp_path):
    """Editing the Devices-table LaTeX column aliases a device instance:
    every symbol of that device gets the new subscript, the alias
    persists per-CIN, and it reloads on reopen."""
    from circuitinsight.gui.app import MainWindow

    MainWindow.settings_path = str(tmp_path / "gui.ini")
    w = MainWindow()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            w.open_session(str(FIX / "ota5t" / "tb_ota5t.cin.json"),
                           str(FIX / "ota5t" / "psf"))
        # set MN0's alias through the tree's context-menu path (the
        # dialog calls the same worker)
        w._apply_device_alias("I0.MN0", "M_1")
        assert w.controller.sym_aliases.get("I0.MN0") == "M_1"
        from circuitinsight.gui import view
        assert view.symbol_tex("gm_I0_MN0",
                               aliases=w.controller.sym_aliases) == "g_{m,M_1}"
        w.close()
        # reopen: the alias comes back from QSettings
        w2 = MainWindow()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            w2.open_session(str(FIX / "ota5t" / "tb_ota5t.cin.json"),
                            str(FIX / "ota5t" / "psf"))
        try:
            assert w2.controller.sym_aliases.get("I0.MN0") == "M_1"
        finally:
            w2.close()
    finally:
        MainWindow.settings_path = None


def test_latex_aliases_device_and_symbol(qapp, tmp_path):
    """Two alias surfaces sharing one store: the Devices 'LaTeX' column
    aliases a whole device (subscript across all its symbols), the keep
    table's 'LaTeX' column overrides ONE symbol and wins over the device
    alias. Both persist per-CIN and only their own column edits."""
    from PySide6.QtCore import Qt

    from circuitinsight.gui.app import MainWindow
    from circuitinsight.gui import view

    MainWindow.settings_path = str(tmp_path / "gui.ini")
    w = MainWindow()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            w.open_session(str(FIX / "ota5t" / "tb_ota5t.cin.json"),
                           str(FIX / "ota5t" / "psf"))
        # the tree is view-only (alias edits go through the context-menu
        # dialog); the keep table still gates editability per cell
        from PySide6.QtWidgets import QAbstractItemView
        assert w.devices.editTriggers() == QAbstractItemView.NoEditTriggers
        assert not (w.keep_tbl.item(0, 0).flags() & Qt.ItemIsEditable)
        assert w.keep_tbl.item(0, 4).flags() & Qt.ItemIsEditable

        # device alias -> remaps every symbol of I0.MN0
        w._apply_device_alias("I0.MN0", "M_1")
        al = w.controller.sym_aliases
        assert al["I0.MN0"] == "M_1"
        assert view.symbol_tex("gm_I0_MN0", aliases=al) == "g_{m,M_1}"
        assert view.symbol_tex("gds_I0_MN0", aliases=al) == "g_{ds,M_1}"

        # per-symbol override on any listed symbol is stored verbatim and
        # wins over a device alias for that exact symbol
        assert w.keep_tbl.rowCount() > 0
        sym = w.keep_tbl.item(0, 0).text()
        w.keep_tbl.item(0, 4).setText(r"\hat{g}")
        assert w.controller.sym_aliases[sym] == r"\hat{g}"
        assert view.symbol_tex(sym, aliases=w.controller.sym_aliases) == r"\hat{g}"

        # persistence across reopen
        w.close()
        w2 = MainWindow()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            w2.open_session(str(FIX / "ota5t" / "tb_ota5t.cin.json"),
                            str(FIX / "ota5t" / "psf"))
        try:
            assert w2.controller.sym_aliases.get("I0.MN0") == "M_1"
            assert w2.controller.sym_aliases.get(sym) == r"\hat{g}"
        finally:
            w2.close()
    finally:
        MainWindow.settings_path = None


def test_impact_ionization_advisory_in_gui(qapp, tmp_path):
    """Opening an II-active run without a gii model surfaces the warning:
    the flagged device is red in the table with a tooltip, and the
    message strip names it."""
    w = _win(tmp_path, FIX / "r2r" / "r2r_bias_pos_loop.cin.json",
             FIX / "r2r" / "psf")
    try:
        assert "MN0" in getattr(w, "_ii", {})
        assert "impact ionization" in w.devices.item_for("MN0").toolTip(0)
        assert "impact ionization" in w.msg_strip.text()
        assert w.msg_strip.isVisibleTo(w)
    finally:
        w.close()
        type(w).settings_path = None


def test_cap_toggle_reruns_through_the_async_dispatcher(qapp, tmp_path):
    """The fc hang: toggling the cap model re-ran the last analysis
    SYNCHRONOUSLY on the GUI thread — with a keep set ticked that is
    the full hybrid solve, minutes frozen, no progress, no Cancel. The
    re-run must go through the async Solve dispatcher instead."""
    w = _win(tmp_path, FIX / "ota5t" / "tb_ota5t.cin.json",
             FIX / "ota5t" / "psf")
    try:
        assert w.result is not None              # first light happened
        assert w.mode_combo.currentText() == "Transfer"
        calls = []
        w.solve = lambda: calls.append(True)     # the async dispatcher
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            w.a_matrix_caps.setChecked(False)    # matrix -> lumped, re-opens
        assert w.controller.cap_model == "lumped"
        assert calls, "the re-run must dispatch through solve(), not _sync"
    finally:
        w.close()
        type(w).settings_path = None


def test_cap_model_toggle_reopens_and_persists(qapp, tmp_path):
    """The Model-menu charge-matrix toggle: default matrix, flipping to
    lumped re-opens the run with the other model (visible on the follower
    Zout, where the two differ by ~0.7 dB), and the choice persists."""
    import numpy as np

    from circuitinsight.gui.app import MainWindow

    MainWindow.settings_path = str(tmp_path / "gui.ini")
    w = MainWindow()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            w.open_session(str(FIX / "follower3p" / "tb_follower3p.cin.json"),
                           str(FIX / "follower3p" / "psf_z"))
        assert w.controller.cap_model == "matrix"
        assert w.a_matrix_caps.isChecked()
        w.mode_combo.setCurrentText("Impedance")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            r_matrix = w.impedance_sync("IPORT")
        em = np.max(np.abs(20 * np.log10(np.abs(r_matrix.h)
                                         / np.abs(r_matrix.h_ref))))
        # flip to lumped -> re-opens, model changes
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            w.a_matrix_caps.setChecked(False)
        assert w.controller.cap_model == "lumped"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            r_lumped = w.impedance_sync("IPORT")
        el = np.max(np.abs(20 * np.log10(np.abs(r_lumped.h)
                                         / np.abs(r_lumped.h_ref))))
        assert el > em                       # lumped tracks xf worse
        # matrix bound re-pinned 0.05 -> 0.1 for the weighted match-value
        # default (its weights serve the suggested TRANSFER; this bench
        # measures an impedance -- see test_impedance_bench_with_xf_truth);
        # lumped stays >0.3, so the cap-model contrast is untouched
        assert em < 0.1 and el > 0.3
        w.close()
        # persistence
        w2 = MainWindow()
        try:
            assert w2.cap_model == "lumped" and not w2.a_matrix_caps.isChecked()
        finally:
            w2.close()
    finally:
        MainWindow.settings_path = None


def test_gft_bench_reduced_quartet(qapp, tmp_path):
    """The GFT flavor of the form ladder: the lowest order computes
    the quartet OF THE REDUCED MODEL -- reactances chosen under the
    toolbar contract on H, zeroed in both systems -- so the identity
    stays exact-rational on that model and the strip prices the one
    approximation. The numeric bench has nothing for full order to
    prune, so that entry is disabled in this mode."""
    w = _win(tmp_path, FIX / "miller" / "tb_ota2s_stb.cin.json",
             FIX / "miller" / "psf_stb")
    try:
        w.mode_combo.setCurrentText("GFT")
        assert w._form_act.isVisible()
        fo = w.form_combo.findText("Simplified · full order")
        assert not w.form_combo.model().item(fo).isEnabled()
        w.in_combo.setCurrentText("VIND")
        w.out_combo.setCurrentText("vout")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            payload = w.gft_sync(
                "IPRB0", "VIND", "vout", "vin_p", -1,
                reduce_kw=dict(strategy="plain",
                               strategy_opts={"gain_db": 1.0,
                                              "phase_deg": 5.0},
                               fmin=1e3, fmax=1e7))
        assert payload["residual"] == 0.0        # exact on the reduced
        assert payload["headline"].startswith("quartet of the REDUCED")
        assert "reduced to" in payload["headline"]
        assert "REDUCED" in w.msg_strip.text()
        assert "EXACT" in w.msg_strip.text()
        # leaving GFT re-enables the full-order entry
        w.mode_combo.setCurrentText("Transfer")
        assert w.form_combo.model().item(fo).isEnabled()
    finally:
        w.close()
        type(w).settings_path = None
