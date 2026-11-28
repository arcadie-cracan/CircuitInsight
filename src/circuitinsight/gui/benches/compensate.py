"""The Compensate bench: suggestion table, branch preview, the what-if
mirror."""
from __future__ import annotations

from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QLabel, QLineEdit,
    QPushButton, QSpinBox, QTableWidget, QTableWidgetItem, QVBoxLayout,
    QWidget)
from .. import theme
from .. import view

#: the goal combo: (label shown, the search's goal name)
GOALS = (("flat closed loop", "mfm"), ("phase margin", "pm"),
         ("sensitivity", "spec"))



def _pm_cell(pm, floor) -> str:
    """A suggestion's phase margin with its reserve over the PM floor, so
    a 70.2° row for a 70° floor reads as thin."""
    if not pm:
        return "—"
    return f"{pm:.1f}° ({pm - floor:+.1f})"

class CompensateBenchMixin:
    def _comp_controls_col(self):
        """The bench's controls as a LEFT-COLUMN panel: it takes the
        keep-symbolic column's slot while Compensate is active (the
        suggester never reads the keep set -- rank-one screening on the
        numeric operating point -- so showing the symbols list there
        invited ticking symbols into a 10-minute hybrid Solve that buys
        the tool nothing)."""
        from PySide6.QtWidgets import QFormLayout, QGroupBox

        box = QGroupBox("Compensate")
        form = QFormLayout(box)
        self.comp_probe_combo = QComboBox()
        self.comp_probe_combo.setToolTip(
            "The loop to compensate: the probe cutting it. One probe in\n"
            "the run (the stb probe) needs no choice; a multi-loop design\n"
            "(nmc3: three iprobes) picks its loop here.")
        # ONE probe state, two views: the toolbar combo (hidden in this
        # bench) stays the source of truth for every loop bench
        self.comp_probe_combo.currentTextChanged.connect(
            lambda t: t and self.probe_combo.setCurrentText(t))
        self.probe_combo.currentTextChanged.connect(self._comp_sync_probe)
        form.addRow("loop:", self.comp_probe_combo)
        self.goal_combo = QComboBox()
        # plain labels, the search's own goal names as item data
        for text, code in GOALS:
            self.goal_combo.addItem(text, code)
        self.goal_combo.setToolTip(
            "flat closed loop: hold the measured closed-loop magnitude\n"
            "     flat (peaking ≤ 1 dB; Butterworth peaks 0 dB)\n"
            "phase margin: meet a phase-margin floor\n"
            "sensitivity: hold the peak sensitivity Ms = max|1/(1-T)|\n"
            "     (Middlebrook's discrepancy target; Ms 1.3 ~ PM 50°,\n"
            "     1.2 ~ PM 60°)")
        self.goal_combo.currentIndexChanged.connect(
            lambda _i: self._on_goal_changed(self.goal()))
        form.addRow("goal:", self.goal_combo)
        self.flat_lbl = QLabel("peaking ≤:")
        self.flat_spin = self._spin(1.0, 0.1, 3.0, 0.1, " dB")
        self.flat_spin.setDecimals(1)
        self.flat_spin.setToolTip(
            "The mfm flatness budget: measured closed-loop |T/(1-T)|\n"
            "peaking above its low-frequency value. Butterworth peaks\n"
            "0 dB; 1 dB admits the mild ringing a series-R zero trades\n"
            "for capacitance.")
        form.addRow(self.flat_lbl, self.flat_spin)
        self.pm_lbl = QLabel("PM at least:")
        self.comp_pm_spin = self._spin(60.0, 30.0, 85.0, 1.0, " °")
        self.comp_pm_spin.setToolTip(
            "The phase margin a suggestion must reach. With the goal\n"
            "\"phase margin\" the search sizes branches for it; with the\n"
            "other goals it is a floor the table's green rows also meet.")
        form.addRow(self.pm_lbl, self.comp_pm_spin)
        self.ms_lbl = QLabel("Ms target:")
        self.ms_spin = self._spin(1.3, 1.0, 3.0, 0.05, "")
        self.ms_spin.setDecimals(2)
        form.addRow(self.ms_lbl, self.ms_spin)
        self.kmax_spin = QSpinBox()
        self.kmax_spin.setRange(1, 3)
        self.kmax_spin.setValue(1)
        self.kmax_spin.setToolTip(
            "1: rank single OP-invariant branches by area.\n"
            ">1: grow a nested (NMC) network one branch at a time, stopping\n"
            "when the goal is met or a further branch does not pay its area.")
        form.addRow("branches:", self.kmax_spin)
        self.exclude_edit = QLineEdit()
        self.exclude_edit.setPlaceholderText("I0.Cc, I0.Rz")
        self.exclude_edit.setToolTip(
            "Existing compensation instances to remove before suggesting:\n"
            "the re-compensate workflow. Removing a C or series-RC branch is\n"
            "operating-point invariant, so the reconstruction stays exact and\n"
            "one DC solve still spans the whole design space.")
        form.addRow("remove existing:", self.exclude_edit)
        self.mirror_chk = QCheckBox("mirrored")
        self.mirror_chk.setToolTip(
            "Fully-differential: install each branch as a matched symmetric\n"
            "pair (itself plus its mirror image, same value). The map is\n"
            "derived from p/n node names; self-symmetric positions such as\n"
            "CMFB or tail stay single-ended.")
        form.addRow("", self.mirror_chk)
        self.robust_chk = QCheckBox("size at worst corner")
        self.robust_chk.setToolTip(
            "Size each branch so the goal holds at EVERY operating point\n"
            "of the discovered set, not just the bound one -- the least-\n"
            "area value that survives its worst corner. Shown only when\n"
            "the run carries a point set; single branches only.")
        self.robust_chk.setVisible(False)
        form.addRow("", self.robust_chk)
        self.suggest_btn = QPushButton("Suggest compensation")
        self.suggest_btn.clicked.connect(self.suggest_comp)
        form.addRow(self.suggest_btn)
        self.comp_apply_btn = QPushButton("Apply to the circuit")
        self.comp_apply_btn.setToolTip(
            "Make the selected suggestion part of the working circuit,\n"
            "with the removed parts taken out, and solve the loop gain\n"
            "on it to confirm the previewed margin. Every later analysis\n"
            "sees the compensated circuit until Revert.")
        self.comp_apply_btn.setEnabled(False)
        self.comp_apply_btn.clicked.connect(self.apply_comp)
        form.addRow(self.comp_apply_btn)
        self.comp_revert_btn = QPushButton("Revert compensation")
        self.comp_revert_btn.setToolTip(
            "Back to the circuit before Apply.")
        self.comp_revert_btn.setEnabled(False)
        self.comp_revert_btn.clicked.connect(self.revert_comp)
        form.addRow(self.comp_revert_btn)
        self._on_goal_changed(self.goal())
        return box

    def goal(self) -> str:
        """The search's goal name: "mfm", "pm" or "spec"."""
        return self.goal_combo.currentData() or "mfm"

    def set_goal(self, code: str) -> None:
        """Select a goal by its search name; for tests and scripting."""
        i = self.goal_combo.findData(code)
        if i < 0:
            raise ValueError(f"unknown compensation goal {code!r}")
        self.goal_combo.setCurrentIndex(i)

    def _comp_sync_probe(self, text: str):
        """Toolbar probe -> panel mirror (population and cross-bench
        changes land here); a single-probe run shows a fixed loop."""
        combo = getattr(self, "comp_probe_combo", None)
        if combo is None:
            return
        items = [self.probe_combo.itemText(i)
                 for i in range(self.probe_combo.count())]
        have = [combo.itemText(i) for i in range(combo.count())]
        if items != have:
            combo.blockSignals(True)
            combo.clear()
            combo.addItems(items)
            combo.blockSignals(False)
        if text and combo.currentText() != text:
            combo.blockSignals(True)
            combo.setCurrentText(text)
            combo.blockSignals(False)
        combo.setEnabled(combo.count() > 1)

    def _comp_page(self):
        page = QWidget()
        v = QVBoxLayout(page)
        self.comp_tbl = QTableWidget(0, 10)
        self.comp_tbl.setHorizontalHeaderLabels(
            ["pair", "network", "C", "R", "area", "ζ", "PM", "peak",
             "worst PM", "worst peak"])
        self.comp_tbl.horizontalHeaderItem(7).setToolTip(
            "The measured criterion value: closed-loop peaking (mfm) "
            "or peak sensitivity Ms (spec)")
        for j in (8, 9):
            self.comp_tbl.horizontalHeaderItem(j).setToolTip(
                "The same branch re-measured on EVERY operating point of "
                "the set (corners, sweep points): the worst case, with "
                "the point that set it in the cell's tooltip")
            # shown only when the session has an operating-point set
            self.comp_tbl.setColumnHidden(j, True)
        self.comp_tbl.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.comp_tbl.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.comp_tbl.itemSelectionChanged.connect(self._on_comp_selected)
        v.addWidget(self.comp_tbl, 1)
        self._comp_hint = QLabel(
            "Select a row to preview its loop gain instantly (rank-one "
            "update, no re-solve).")
        self._comp_hint.setWordWrap(True)
        v.addWidget(self._comp_hint)
        self._comp_steps = QLabel("")
        self._comp_steps.setWordWrap(True)
        v.addWidget(self._comp_steps)
        self._comp_suggestions = []
        self._comp_multi = None
        self._comp_exclude = ()
        self._comp_probe = None
        self._comp_upd = None
        self._comp_robust = None
        self._comp_goal_kw = {}
        self._comp_preview_pm = None
        self._comp_tab = page
        return page

    def _on_goal_changed(self, goal):
        """Each goal shows its own target beside the PM floor, which has
        its own row whatever the goal: flatness (mfm), peak sensitivity
        (spec)."""
        for w in (self.flat_lbl, self.flat_spin):
            w.setVisible(goal == "mfm")
        for w in (self.ms_lbl, self.ms_spin):
            w.setVisible(goal == "spec")

    def _comp_mirror(self):
        """The p/n mirror map for this design, or None when unchecked."""
        if not self.mirror_chk.isChecked() or self.controller is None:
            return None
        return view.mirror_map(
            self.controller.probe_node_index(self._comp_probe)) or None

    def _comp_kw(self):
        """Goal-specific keywords, so an unused target never reaches the
        session cache key."""
        goal = self.goal()
        kw = {"goal": goal}
        if goal == "mfm":
            kw["flat_tol_db"] = self.flat_spin.value()
        elif goal == "pm":
            kw["pm_target"] = self.comp_pm_spin.value()
        elif goal == "spec":
            kw["ms_target"] = self.ms_spin.value()
        return kw

    def suggest_comp(self):
        if self.controller is None:
            return
        probe = self.probe_combo.currentText()
        if not probe:
            self.statusBar().showMessage("no loop probe in this design")
            return
        self._comp_probe = probe
        kw = self._comp_kw()
        self._comp_goal_kw = dict(kw)
        exclude = tuple(s.strip() for s in self.exclude_edit.text().split(",")
                        if s.strip())
        self._comp_exclude = exclude
        if exclude:
            kw["exclude"] = exclude
        k_max = self.kmax_spin.value()
        mirror = self._comp_mirror()
        if mirror is not None:
            kw["mirror"] = mirror
        what = "network" if k_max > 1 else "branches"

        def fn(_cb):
            # the search narrates through the worker's note signal
            # (queued -- Log lines land on the GUI thread), the
            # screening counter through the progress channel
            def prog(msg, done=None, total=None):
                self.worker_note(msg)
                if done is not None and total:
                    _cb(done, total)

            prog("baseline loop gain (numeric, no kept symbols)…")
            baseline = self.controller.loop_gain(probe)
            pm = baseline.pm_deg
            prog("baseline done"
                 + (f": PM {pm:.1f}°" if pm is not None else ""))
            if k_max > 1:
                res = self.controller.suggest_multi_compensation(
                    probe, k_max=k_max, progress=prog, **kw)
            elif (self.robust_chk.isChecked()
                  and self.controller.op_points):
                res = self.controller.suggest_robust_compensation(
                    probe, progress=prog, **kw)
            else:
                res = self.controller.suggest_compensation(
                    probe, progress=prog, **kw)
            robust = None
            if k_max == 1 and self.controller.op_points and res:
                n = len(self.controller.op_points)
                prog(f"re-measuring the suggestions on all {n} "
                     f"operating points…")
                robust = self.controller.suggestion_robustness(
                    probe, res, exclude=exclude, progress=prog)
            return (baseline, res, robust)

        self._launch(fn, f"searching compensation {what} at {probe} "
                         f"({kw['goal']})…", est_s=None,
                     on_done=self._on_comp_done)

    def suggest_sync(self, probe, *, k_max=1, robust=False, **kw):
        """Blocking search, for tests and scripting. k_max > 1 grows a
        multi-branch (NMC) network instead of ranking single branches;
        robust=True sizes single branches at the worst operating point."""
        self._comp_probe = probe
        self._comp_exclude = tuple(kw.get("exclude", ()))
        self._comp_goal_kw = {k: v for k, v in kw.items()
                              if k in ("goal", "flat_tol_db", "pm_target",
                                       "ms_target")}
        baseline = self.controller.loop_gain(probe)
        if k_max > 1:
            res = self.controller.suggest_multi_compensation(
                probe, k_max=k_max, **kw)
        elif robust:
            res = self.controller.suggest_robust_compensation(probe, **kw)
        else:
            res = self.controller.suggest_compensation(probe, **kw)
        robust = None
        if k_max == 1 and self.controller.op_points and res:
            robust = self.controller.suggestion_robustness(
                probe, res, exclude=self._comp_exclude)
        self._on_comp_done((baseline, res, robust))
        return self._comp_multi if k_max > 1 else self._comp_suggestions

    def _on_comp_done(self, payload):
        self._tick.stop()
        self._t0 = None
        self.progress.hide()
        self.cancel_btn.hide()
        self._job_finished(self.suggest_btn)
        self._comp_clear_proposed()           # old selection's overlay
        baseline, res, *rest = payload
        robust = rest[0] if rest else None
        self._comp_robust = robust
        self._comp_baseline = baseline
        self._comp_upd = None                     # rebuilt lazily on select
        if not self._comp_probe:
            self._comp_probe = self.probe_combo.currentText()
        self._show(baseline)
        tbl = self.comp_tbl

        if hasattr(res, "branches"):              # MultiSuggestion (NMC)
            for j in (8, 9):
                tbl.setColumnHidden(j, True)
            self._comp_multi = res
            self._comp_suggestions = []
            rows = res.branches
            tbl.setRowCount(len(rows))
            for i, b in enumerate(rows):
                pair = f"{b.node_a} ↔ {b.node_b or 'gnd'}"
                if b.twin is not None:
                    pair += f"  (+{b.twin[0]} ↔ {b.twin[1] or 'gnd'})"
                cells = (pair, b.network, view.eng(b.C, "F"),
                         view.eng(b.R, "Ω"),
                         f"{b.mult * (b.C / 1e-12 + 0.05 * b.R / 1e3):.1f}",
                         "—", "—", "—")
                for j, text in enumerate(cells):
                    tbl.setItem(i, j, QTableWidgetItem(text))
                self._comp_tint_row(i, res.achieved
                                    and self._comp_pm_floor_ok(res.pm_deg))
            self._comp_steps.setText("  ·  ".join(res.steps))
            ms = (f", Ms {res.spec_dev:.2f}" if res.spec_dev is not None
                  else "")
            pm = (f", PM {res.pm_deg:.1f}°" if res.pm_deg is not None else "")
            verdict = "goal met" if res.achieved else "goal NOT met"
            self._comp_hint.setText(
                f"{len(rows)}-branch network, area {res.area:.1f}, "
                f"ζ {res.zeta:.3f}{pm}{ms} — {verdict}. "
                f"Select any row to preview the whole network.")
            self.tabs.setCurrentWidget(self._comp_tab)
            self._update_crumb()      # the Suggest step just completed
            self.statusBar().showMessage(
                f"{len(rows)}-branch network at {self._comp_probe} "
                f"({verdict})")
            self._comp_reset_selection()
            return

        self._comp_multi = None
        self._comp_suggestions = list(res)
        self._comp_steps.setText("")
        # a new search: no row is previewed until one is selected, and
        # the hint must not keep the previous search's preview PM
        self._comp_reset_selection()
        self._comp_hint.setText(
            "Select a row to preview its loop gain instantly (rank-one "
            "update, no re-solve), then Apply to the circuit to confirm.")
        for j in (8, 9):
            tbl.setColumnHidden(j, robust is None)
        floor = self.comp_pm_spin.value()
        tbl.setRowCount(len(self._comp_suggestions))
        for i, sg in enumerate(self._comp_suggestions):
            pair = f"{sg.candidate.node_a} ↔ "                    f"{sg.candidate.node_b or 'gnd'}"
            peak = ("—" if sg.flat_db is None and sg.spec_dev is None
                    else f"{sg.flat_db:+.1f} dB" if sg.flat_db is not None
                    else f"Ms {sg.spec_dev:.2f}")
            cells = (pair, sg.network, view.eng(sg.C, "F"),
                     view.eng(sg.R, "Ω"),
                     f"{sg.area:.1f}", f"{sg.zeta:.3f}",
                     _pm_cell(sg.pm_deg, floor), peak)
            for j, text in enumerate(cells):
                tbl.setItem(i, j, QTableWidgetItem(text))
            tbl.item(i, 6).setToolTip(
                f"phase margin, and in brackets its reserve over the "
                f"{floor:g}° floor")
            ok = sg.achieved and self._comp_pm_floor_ok(sg.pm_deg)
            if robust is not None:
                rb = robust[i]
                wpm = rb["worst_pm_deg"]
                it = QTableWidgetItem(
                    f"{wpm:.1f}°" if wpm is not None else "no crossing")
                it.setToolTip(f"at {rb['worst_pm_label']}")
                tbl.setItem(i, 8, it)
                if self._comp_goal_kw.get("goal") == "spec":
                    it = QTableWidgetItem(f"Ms {rb['worst_ms']:.2f}")
                    it.setToolTip(f"at {rb['worst_ms_label']}")
                else:
                    it = QTableWidgetItem(f"{rb['worst_flat_db']:+.1f} dB")
                    it.setToolTip(f"at {rb['worst_flat_label']}")
                tbl.setItem(i, 9, it)
                ok = ok and self._comp_worst_ok(rb)
            self._comp_tint_row(i, ok)
        # the peak column is measured only by the flatness and Ms goals
        tbl.setColumnHidden(7, all(sg.flat_db is None and sg.spec_dev is None
                                   for sg in self._comp_suggestions))
        tbl.resizeColumnsToContents()
        notes = []
        best = self._comp_suggestions[0] if self._comp_suggestions else None
        if (best is not None and best.pm_deg is not None
                and 0 <= best.pm_deg - floor < 1.0):
            notes.append(
                f"The top row clears the {floor:g}° floor by only "
                f"{best.pm_deg - floor:.1f}°: the search sizes a branch to "
                f"just meet the floor, so raise the floor to keep a reserve.")
        if robust is None:
            notes.append(
                "Worst-case columns appear when the session has an "
                "operating-point set.")
        if notes:
            self._comp_hint.setText(self._comp_hint.text() + " "
                                    + " ".join(notes))
        self.tabs.setCurrentWidget(self._comp_tab)
        self._update_crumb()          # the Suggest step just completed
        extra = (f" (worst case over {len(robust[0]['labels'])} operating "
                 f"points shown)" if robust else "")
        self.statusBar().showMessage(
            f"{len(self._comp_suggestions)} suggestions at "
            f"{self._comp_probe}; select one to preview{extra}")

    def _comp_pm_floor_ok(self, pm) -> bool:
        """The PM floor, held by every green row whatever the goal."""
        return pm is not None and pm >= self.comp_pm_spin.value() - 1e-9

    def _comp_reset_selection(self):
        """No row selected, nothing to apply: a fresh table."""
        self.comp_tbl.blockSignals(True)
        self.comp_tbl.clearSelection()
        self.comp_tbl.blockSignals(False)
        self.comp_apply_btn.setEnabled(False)

    def _comp_branches(self, row) -> list[dict]:
        """The selected row as branches for apply_compensation: node_a,
        node_b (None for ground), C and R, the whole network for a
        multi-branch suggestion and the mirror twin for a mirrored one."""
        out = []
        if self._comp_multi is not None:
            for b in self._comp_multi.branches:
                for na, nb in b.physical():
                    out.append(dict(node_a=na, node_b=nb, C=b.C, R=b.R))
            return out
        sg = self._comp_suggestions[row]
        for na, nb, _y in self._preview_branches(row):
            out.append(dict(node_a=na, node_b=nb, C=sg.C, R=sg.R))
        return out

    def apply_comp(self):
        """Apply the selected suggestion to the working circuit and solve
        the loop gain on it, as a job."""
        rows = {i.row() for i in self.comp_tbl.selectedIndexes()}
        if self.controller is None or not rows:
            return
        row = min(rows)
        branches = self._comp_branches(row)
        probe, removed = self._comp_probe, self._comp_exclude
        preview = self._comp_preview_pm

        def fn(_cb):
            return {"result": self.controller.apply_compensation(
                        probe, branches, removed=removed),
                    "preview_pm": preview}

        self._launch(fn, f"applying the compensation at {probe}…",
                     est_s=None, on_done=self._on_comp_applied)

    def apply_comp_sync(self, row: int = 0):
        """Blocking Apply of `row`, for tests and scripting."""
        self.comp_tbl.selectRow(row)
        out = {"result": self.controller.apply_compensation(
                   self._comp_probe, self._comp_branches(row),
                   removed=self._comp_exclude),
               "preview_pm": self._comp_preview_pm}
        self._on_comp_applied(out)
        return out["result"]

    def _on_comp_applied(self, out):
        self._tick.stop()
        self._t0 = None
        self.progress.hide()
        self.cancel_btn.hide()
        self._job_finished(self.comp_apply_btn)
        r = out["result"]
        self._show(r)
        self.comp_revert_btn.setEnabled(True)
        pm = (f"PM {r.pm_deg:.1f}° at {view.eng(r.pm_freq_hz, 'Hz')}"
              if r.pm_deg is not None else "no unity crossing")
        prev = out.get("preview_pm")
        same = (f" (the preview said {prev:.1f}°)" if prev is not None
                else "")
        summ = self.controller.compensation_summary() or {}
        gone = summ.get("removed") or []
        # an empty "remove existing" adds the branch BESIDE the circuit's
        # own compensation, and nothing said so: a lecturer could not
        # tell whether I0.Cc was replaced (usability rerun)
        msg = (f"compensation applied: {pm} on the compensated circuit"
               f"{same}" + (f"; removed {', '.join(gone)}" if gone else
                            "; added beside the existing compensation, "
                            "none removed (name instances under "
                            "'remove existing' to replace them)"))
        self._comp_hint.setText(msg + ". Revert compensation undoes it.")
        self.statusBar().showMessage(msg)
        if getattr(self, "_sch_hints", None):
            try:
                self._schematic_render()
            except Exception:                     # noqa: BLE001
                pass                              # decoration only

    def revert_comp(self):
        """Back to the circuit before Apply, with its loop gain shown."""
        if self.controller is None:
            return
        probe = (self.controller.compensation_summary() or {}).get(
            "probe") or self._comp_probe
        self.controller.revert_compensation()
        self.comp_revert_btn.setEnabled(False)
        self._comp_clear_proposed()
        self._comp_upd = None
        if probe:
            r = self.controller.loop_gain(probe)
            self._show(r)
            pm = (f"PM {r.pm_deg:.1f}°" if r.pm_deg is not None
                  else "no unity crossing")
            self.statusBar().showMessage(
                f"compensation reverted: {pm} on the circuit as before")
        self._comp_hint.setText("Compensation reverted.")

    def _comp_worst_ok(self, rb: dict) -> bool:
        """The launch-time goal, held at the WORST operating point: the
        verdict tint demands the criterion everywhere, not at nominal."""
        kw = self._comp_goal_kw
        goal = kw.get("goal", "mfm")
        if goal == "pm":
            wpm = rb["worst_pm_deg"]
            return wpm is not None and wpm >= kw.get("pm_target", 60.0)
        if goal == "spec":
            return rb["worst_ms"] <= kw.get("ms_target", 1.3)
        return rb["worst_flat_db"] <= kw.get("flat_tol_db", 1.0)

    def _comp_tint_row(self, row: int, achieved: bool):
        """The verdict is the row's COLOR, not a column: green tint
        within the goal, red tint outside it (the SEVERITY tints the
        strip already speaks)."""
        from PySide6.QtGui import QBrush, QColor

        key = "ok" if achieved else "error"
        brush = QBrush(QColor(theme.SEVERITY[key][0]))
        for j in range(self.comp_tbl.columnCount()):
            it = self.comp_tbl.item(row, j)
            if it is not None:
                it.setBackground(brush)

    def _comp_updater(self):
        """Preview updater on the SAME system the search ran on. When the
        search excluded existing compensation, the preview must exclude it
        too, or it would stack the suggestion on top of the branches the
        search had removed and report a margin nobody designed."""
        if self._comp_upd is None:
            self._comp_upd = self.controller.loop_updater(
                self._comp_probe, exclude=self._comp_exclude)
        return self._comp_upd

    @staticmethod
    def _admittance(C, R):
        """Y(s) of a series R-C branch (R = 0 is a plain capacitor)."""
        return lambda s: s * C / (1 + s * R * C)

    def _preview_branches(self, row):
        """The physical (node_a, node_b, Y) branches the selected row
        installs. For a multi-branch network this is the WHOLE network, since
        the intermediate states are not designs the tool proposes; for a
        single suggestion it is that branch, plus its mirror image when the
        search ran mirrored."""
        import re

        if self._comp_multi is not None:
            out = []
            for b in self._comp_multi.branches:
                Y = self._admittance(b.C, b.R)
                out.extend((na, nb, Y) for na, nb in b.physical())
            return out
        sg = self._comp_suggestions[row]
        Y = self._admittance(sg.C, sg.R)
        out = [(sg.candidate.node_a, sg.candidate.node_b, Y)]
        # the single-branch suggester records a mirrored twin in its rationale
        m = re.search(r"\[symmetric pair with \(([^,]+), ([^)]+)\)\]",
                      sg.candidate.rationale)
        if m:
            a, b = (x.strip() for x in m.groups())
            out.append((a, None if b in ("None", "gnd") else b, Y))
        return out

    def _on_comp_selected(self):
        import numpy as np

        rows = {i.row() for i in self.comp_tbl.selectedIndexes()}
        if not rows or not (self._comp_suggestions or self._comp_multi):
            return
        upd = self._comp_updater()
        branches = self._preview_branches(min(rows))
        T = (upd.with_branches(branches) if len(branches) > 1
             else upd.with_branch(*branches[0]))
        f = upd.freqs
        view.bode_figure(self._comp_baseline, self.canvas.figure)
        ax1, ax2 = self.canvas.figure.axes[:2]
        ax1.semilogx(f, 20 * np.log10(np.abs(T)), color=theme.ORANGE, lw=1.3,
                     ls="--", label="preview")
        ax2.semilogx(f, np.degrees(np.unwrap(np.angle(T))), color=theme.ORANGE,
                     lw=1.3, ls="--")
        view.figure_legend(self.canvas.figure, ax1)
        theme.style_figure(self.canvas.figure)
        self.canvas.draw_idle()
        from ...analysis.sensitivity import loop_margins
        pm, fpm, gm, _ = loop_margins(f, T)
        self._comp_preview_pm = pm
        self.comp_apply_btn.setEnabled(True)
        note = (f"preview PM {pm:.1f}° @ {view.eng(fpm, 'Hz')}"
                if pm is not None else "preview: no crossing")
        if gm is not None:
            note += f",  GM {gm:.1f} dB"
        if len(branches) > 1:
            note += f"  ({len(branches)} branches installed)"
        note += self._comp_show_on_schematic(min(rows), branches)
        self._comp_hint.setText(note)

    def _comp_show_on_schematic(self, row, branches) -> str:
        """Overlay the selected suggestion's physical branches on the
        Schematic pane (accent glyph between its nets, sized label);
        returns a short note for the hint line. Quietly nothing when
        the run has no schematic hints."""
        entries = []
        if self._comp_multi is not None:
            for b in self._comp_multi.branches:
                lbl = view.eng(b.C, "F") + (
                    f" + {view.eng(b.R, 'Ω')}" if b.R else "")
                for na, nb in b.physical():
                    entries.append((na, nb, lbl, bool(b.R)))
        else:
            sg = self._comp_suggestions[row]
            lbl = view.eng(sg.C, "F") + (
                f" + {view.eng(sg.R, 'Ω')}" if sg.R else "")
            for na, nb, _y in branches:
                entries.append((na, nb, lbl, bool(sg.R)))
        self._sch_proposed = tuple(entries)
        if not getattr(self, "_sch_hints", None):
            return ""
        try:
            from ...schematic import compose
            self._schematic_render()
            drawn = int(getattr(compose, "last_proposed_drawn", 0))
        except Exception:                     # noqa: BLE001
            return ""                         # decoration only
        if drawn:
            return "  — drawn on the Schematic page"
        return ("  — branch nets are not on the current Schematic "
                "page (descend to the block that owns them)")

    def _comp_clear_proposed(self):
        """Withdraw the schematic overlay (new results, bench left)."""
        if getattr(self, "_sch_proposed", ()):
            self._sch_proposed = ()
            if getattr(self, "_sch_hints", None):
                try:
                    self._schematic_render()
                except Exception:             # noqa: BLE001
                    pass
