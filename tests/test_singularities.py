"""The keep table's sections: which parameters set each singularity."""
import dataclasses
import warnings
from pathlib import Path

import numpy as np
import pytest
import sympy as sp

FIX = Path(__file__).resolve().parent / "fixtures" / "spectre"


@pytest.fixture(scope="module")
def qapp():
    pytest.importorskip("PySide6")
    try:
        import PySide6.QtWidgets  # noqa: F401
    except Exception as exc:                      # broken Qt install
        pytest.skip(f"PySide6.QtWidgets not loadable: {exc}")
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    import circuitinsight.gui.exprweb  # noqa: F401
    from PySide6.QtWidgets import QApplication

    yield QApplication.instance() or QApplication([])


def _poles_zeros(sysm, probe):
    from circuitinsight.analysis.loopgain import loop_gain
    from circuitinsight.engine.mna import S

    n, d = sp.fraction(sp.together(loop_gain(sysm, probe, []).expr))
    out = []
    for e in (d, n):
        c = [complex(x) for x in sp.Poly(sp.expand(e), S).all_coeffs()]
        out.append(np.roots(c))
    return out


def test_each_root_share_is_its_measured_log_sensitivity():
    """A share is d ln|p| / d ln x at the operating point, from the
    coefficient stories. Nudging the top contributor of each real root
    by 1 % and re-rooting the lowest-order loop gain must move the root
    by the share times 1 %, to first order."""
    from circuitinsight.session import SessionController

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        c = SessionController.open(FIX / "miller" / "tb_ota2s_stb.cin.json",
                                   FIX / "miller" / "psf_stb")
        opts = {"gain_db": 1.0, "phase_deg": 10.0}
        secs = c.rank_singularities(probe="IPRB0", strategy="plain",
                                    strategy_opts=opts, fmin=1.0, fmax=1e8)
        r = c.loop_gain("IPRB0", keep=[], form="lowest", strategy="plain",
                        strategy_opts=opts, band_fmin=1.0, band_fmax=1e8)
        base = c._analyzer_for(None).system("IPRB0")
    assert secs[0].kind == "dc" and secs[0].label == "T0"
    roots = [s for s in secs if s.kind != "dc"]
    assert roots and any(s.kind == "pole" for s in roots)
    vals = dict(base.values)
    vals.update({n: 0.0 for n in r.zeroed if n in vals})
    sysm = dataclasses.replace(base, values=vals)
    p0, z0 = _poles_zeros(sysm, "IPRB0")
    checked = 0
    for s in roots:
        if s.zeta is not None or not s.contributors:
            continue
        name, share = s.contributors[0]
        if abs(share) < 0.1:
            continue
        w = 2 * np.pi * s.f_hz
        pool = p0 if s.kind == "pole" else z0
        p = pool[np.argmin(np.abs(np.abs(pool) - w))]
        v2 = dict(vals)
        v2[name] = vals[name] * 1.01
        p1, z1 = _poles_zeros(dataclasses.replace(sysm, values=v2), "IPRB0")
        pool2 = p1 if s.kind == "pole" else z1
        q = pool2[np.argmin(np.abs(pool2 - p))]
        moved = np.log(abs(q) / abs(p)) / np.log(1.01)
        assert abs(moved - share) < 0.05 * abs(share) + 0.01, (s, moved)
        checked += 1
    assert checked >= 2


def test_sections_read_like_hand_analysis():
    """On the Miller OTA's loop gain the right-half-plane zero is
    gm_MP2 / cgd_MP2, the textbook feedforward zero, and the DC gain is
    set by transconductances over output conductances."""
    from circuitinsight.session import SessionController

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        c = SessionController.open(FIX / "miller" / "tb_ota2s_stb.cin.json",
                                   FIX / "miller" / "psf_stb")
        secs = c.rank_singularities(
            probe="IPRB0", strategy="plain",
            strategy_opts={"gain_db": 1.0, "phase_deg": 10.0},
            fmin=1.0, fmax=1e10)
    dc = secs[0]
    top = dict(dc.contributors)
    assert any(n.startswith("gm_") and v > 0 for n, v in top.items())
    assert any(n.startswith("gds_") and v < 0 for n, v in top.items())
    rhp = [s for s in secs if s.kind == "zero" and s.rhp]
    assert rhp, [s.heading() for s in secs]
    names = {n for n, _v in rhp[0].contributors[:3]}
    assert any("MP2" in n and n.startswith("gm_") for n in names)
    assert any(n.startswith("cgd_") for n in names) or \
        any(n.startswith("I0_Cc") or n == "I0_Cc" for n in names), \
        rhp[0].contributors
    assert "RHP" in rhp[0].heading()


def test_the_keep_table_reads_by_singularity(qapp, tmp_path, monkeypatch):
    """Field request: the designer reads a result by its singularities,
    so the keep table lists the symbols by what they set: a header per
    singularity (DC gain first, then the roots by frequency), each symbol
    once under the first section that names it, a reference line where
    a later section names it too, the rest by band sensitivity. Headers
    fold on a click, filter with the rows, and never carry a tick."""
    import time

    from PySide6.QtCore import Qt

    from circuitinsight.gui.app import MainWindow

    monkeypatch.setenv("CIRCUITINSIGHT_KEEP_SECTIONS", "1")
    MainWindow.settings_path = str(tmp_path / "s.ini")
    win = MainWindow()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        win.open_session(str(FIX / "miller" / "tb_ota2s_stb.cin.json"),
                         str(FIX / "miller" / "psf_stb"))
    try:
        assert win._keep_sort() == "by singularity"
        win.mode_combo.setCurrentText("Loop gain")
        win._rank()
        t0 = time.time()
        while time.time() - t0 < 120 and not win._sections_valid():
            qapp.processEvents()
            time.sleep(0.05)
        assert win._sections_valid(), "the sections arrive"
        rows = [win.keep_tbl.item(i, 0) for i in range(
            win.keep_tbl.rowCount())]
        kinds = [(it.data(Qt.UserRole) or ("sym",))[0] for it in rows]
        heads = [it.text() for it, k in zip(rows, kinds) if k == "header"]
        assert heads[0].endswith("T0 · DC gain"), heads
        assert any(" p1 · " in h for h in heads), heads
        assert heads[-1].endswith("other symbols · by band sensitivity")
        syms = [it.text() for it, k in zip(rows, kinds) if k == "sym"]
        assert len(syms) == len(set(syms)), "each symbol has one row"
        assert set(syms) == {r[0] for r in win._last_ranking}
        assert "ref" in kinds, "a later section names an earlier symbol"
        # folding the first section hides its symbols, not its header
        first = next(i for i, k in enumerate(kinds) if k == "header")
        nxt = next(i for i, k in enumerate(kinds) if k == "header"
                   and i > first)
        win._on_keep_clicked(rows[first])
        assert all(win.keep_tbl.isRowHidden(i)
                   for i in range(first + 1, nxt))
        assert not win.keep_tbl.isRowHidden(first)
        assert rows[first].text().startswith("▸")
        win._on_keep_clicked(rows[first])
        assert not any(win.keep_tbl.isRowHidden(i)
                       for i in range(first + 1, nxt))
        # ticks and 'clear ticks' touch symbol rows only
        win._clear_keep_ticks()
        rows[first + 1].setCheckState(Qt.Checked)
        assert win.checked_keep() == [rows[first + 1].text()]
        win._clear_keep_ticks()
        assert win.checked_keep() == []
        assert not rows[first].flags() & Qt.ItemIsUserCheckable
        # the filter keeps a header only where a row under it matches
        win.keep_filter.setText("gds_")
        qapp.processEvents()
        vis = [i for i in range(len(rows)) if not win.keep_tbl.isRowHidden(i)]
        assert any("gds_" in rows[i].text() for i in vis)
        for i in vis:
            kind = (rows[i].data(Qt.UserRole) or ("sym",))[0]
            assert kind == "header" or "gds_" in rows[i].text(),                 rows[i].text()
        win.keep_filter.setText("")
        # the other orders: no section rows; A-Z sorts by name, and
        # 'by device' is the device grouping, in step both ways
        win.sort_combo.setCurrentText("A–Z")
        names = [win.keep_tbl.item(i, 0).text()
                 for i in range(win.keep_tbl.rowCount())]
        assert names == sorted(names, key=str.lower)
        assert all((win.keep_tbl.item(i, 0).data(Qt.UserRole)
                    or ("sym",))[0] == "sym"
                   for i in range(win.keep_tbl.rowCount()))
        win.sort_combo.setCurrentText("by device")
        assert win.group_chk.isChecked()
        win.group_chk.setChecked(False)
        assert win._keep_sort() == "by sensitivity"
        ranked = [r[0] for r in win._last_ranking]
        assert [win.keep_tbl.item(i, 0).text()
                for i in range(win.keep_tbl.rowCount())] == ranked
    finally:
        win.close()


def test_a_numeral_click_ticks_its_largest_part(qapp, tmp_path):
    """The click lands in the keep table: the symbol is ticked, shown
    and selected, and the status line says what the next solve does."""
    import warnings

    from circuitinsight.gui.app import MainWindow

    MainWindow.settings_path = str(tmp_path / "s.ini")
    win = MainWindow()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        win.open_session(str(FIX / "miller" / "tb_ota2s_stb.cin.json"),
                         str(FIX / "miller" / "psf_stb"))
    try:
        win._rank()
        win._clear_keep_ticks()
        name = win.keep_tbl.item(win.keep_tbl.rowCount() - 1, 0).text()
        win._numticks = {"den:1:x": name}
        win._tick_from_numeral("den:1:x")
        assert win.checked_keep() == [name]
        assert "Solve to write it in letters" in \
            win.statusBar().currentMessage()
        win._tick_from_numeral("not-a-tag")       # nothing to do
        assert win.checked_keep() == [name]
    finally:
        win.close()


def test_every_strong_contributor_is_listed_past_the_count():
    """A contributor whose share is at least STRONG_SHARE is listed even
    when `top` stronger ones set the same root; weaker ones fill up to
    `top` only. A shared parameter is then listed under every root it
    moves, and the keep table gives it a reference row there."""
    from circuitinsight.analysis.singularities import STRONG_SHARE, _ranked

    shares = {f"s{i}": 1.0 - 0.1 * i for i in range(9)}   # 1.0 ... 0.2
    shares.update(weak1=0.05, weak2=0.03, tiny=0.001)
    got = [n for n, _ in _ranked(shares, top=6, min_share=0.02)]
    assert got == [f"s{i}" for i in range(9)]
    assert all(abs(shares[n]) >= STRONG_SHARE for n in got)
    got = [n for n, _ in _ranked({"a": 0.5, "b": 0.05, "c": 0.03,
                                  "d": 0.001}, top=6, min_share=0.02)]
    assert got == ["a", "b", "c"]
