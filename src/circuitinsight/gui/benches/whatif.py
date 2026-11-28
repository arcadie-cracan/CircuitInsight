"""The What-if bench: per-symbol value sliders re-evaluating the shown
model live."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QLabel, QVBoxLayout, QWidget)
from .. import theme
from .. import view

class WhatIfMixin:
    # ------------------------------------------------------------- what-if
    def _whatif_page(self):
        from PySide6.QtWidgets import QGridLayout

        page = QWidget()
        v = QVBoxLayout(page)
        self._wf_hint = QLabel(
            "Solve with a keep set to get sliders: each kept symbol can be "
            "swept ×0.25…"
            "×4 while the rest of the circuit stays "
            "EXACT at the operating point.")
        self._wf_hint.setWordWrap(True)
        self._wf_hint_default = self._wf_hint.text()
        v.addWidget(self._wf_hint)
        self._wf_grid_host = QWidget()
        self._wf_grid = QGridLayout(self._wf_grid_host)
        self._wf_grid.setContentsMargins(0, 0, 0, 0)
        v.addWidget(self._wf_grid_host)
        self._wf_pm = QLabel("")
        v.addWidget(self._wf_pm)
        # the inverse question: which factor on one knob gives a target
        from PySide6.QtWidgets import (QComboBox, QDoubleSpinBox,
                                       QHBoxLayout, QPushButton)

        row = QHBoxLayout()
        row.addWidget(QLabel("PM target:"))
        self._wf_target = QDoubleSpinBox()
        self._wf_target.setRange(10.0, 89.0)
        self._wf_target.setValue(60.0)
        self._wf_target.setSuffix(" °")
        self._wf_target.setDecimals(1)
        row.addWidget(self._wf_target)
        row.addWidget(QLabel("by changing"))
        self._wf_knob = QComboBox()
        row.addWidget(self._wf_knob)
        self._wf_find = QPushButton("Find the factor")
        self._wf_find.setToolTip(
            "Scan the chosen symbol from ×1/64 to ×64, the other sliders\n"
            "as set, and return the factor nearest ×1 that gives the\n"
            "target phase margin, with what it means for the element.")
        # clicked() sends its checked flag, False, which whatif_target
        # took for the target: every search from the button looked for
        # PM 0.0 deg (usability rerun, observation 6)
        self._wf_find.clicked.connect(
            lambda _checked=False: self.whatif_target())
        row.addWidget(self._wf_find)
        row.addStretch(1)
        self._wf_target_row = QWidget()
        self._wf_target_row.setLayout(row)
        self._wf_target_row.setVisible(False)
        v.addWidget(self._wf_target_row)
        self._wf_answer = QLabel("")
        self._wf_answer.setWordWrap(True)
        self._wf_answer.setTextInteractionFlags(Qt.TextSelectableByMouse)
        v.addWidget(self._wf_answer)
        v.addStretch(1)
        self._wf_sliders = {}
        self._wf_eval = None
        self._whatif_tab = page
        return page

    def _rebuild_whatif(self, result):
        from PySide6.QtWidgets import QSlider

        while self._wf_grid.count():
            item = self._wf_grid.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()
        self._wf_sliders = {}
        self._wf_pm.setText("")
        self._wf_answer.setText("")
        self._wf_target_row.setVisible(False)
        self._wf_knob.clear()
        self._wf_hint.setText(self._wf_hint_default)
        if getattr(result, "reduced_order", False):
            # a lowest-order model is certified for ONE band at ONE
            # operating point; a slider excursion moves the operating
            # point, and the dropped dynamics that would react are no
            # longer in the model to react. Refusing with the reason
            # teaches the contract; the fix is one form-selector click.
            self._wf_hint.setText(
                "What-if is disabled for lowest-order results: moving a "
                "parameter can silently leave the band and operating "
                "point the reduction was certified for — the dropped "
                "poles cannot respond. Solve as Simplified · full order "
                "to explore parameters.")
            self._wf_hint.setVisible(True)
            self._wf_eval = None
            return
        wf = view.whatif_fn(result)
        self._wf_eval = wf
        self._wf_hint.setVisible(wf is None)
        if wf is None:
            return
        names, _ = wf
        for row, name in enumerate(names):
            lbl = QLabel(name)
            sl = QSlider(Qt.Horizontal)
            sl.setRange(0, 100)
            sl.setValue(50)
            sl.valueChanged.connect(self._on_whatif_changed)
            val = QLabel("×1.00")
            self._wf_grid.addWidget(lbl, row, 0)
            self._wf_grid.addWidget(sl, row, 1)
            self._wf_grid.addWidget(val, row, 2)
            self._wf_sliders[name] = (sl, val)
        # a target margin is a loop-gain question
        if result.out.startswith("T@"):
            self._wf_knob.addItems(names)
            self._wf_target_row.setVisible(True)

    def whatif_target(self, target_deg: float | None = None,
                      name: str | None = None):
        """The factor on one kept symbol that gives a target phase
        margin, the other sliders as set: scanned on a log grid from
        x1/64 to x64, the crossing nearest x1 bisected. Writes the answer
        and moves the slider when the factor is in its range. Returns
        the factor, or None when no factor in the range reaches it."""
        import math

        import numpy as np

        from ...analysis.sensitivity import loop_margins

        if self._wf_eval is None or self.result is None:
            return None
        target = (self._wf_target.value() if target_deg is None
                  else float(target_deg))
        name = name or self._wf_knob.currentText()
        if not name:
            return None
        names, ev = self._wf_eval
        f = np.asarray(self.result.freqs, dtype=float)
        base = self.whatif_factors()

        def pm_at(k):
            fac = dict(base)
            fac[name] = k
            pm, *_ = loop_margins(f, ev(f, fac))
            return pm

        grid = np.geomspace(1 / 64, 64, 49)
        pms = [pm_at(k) for k in grid]
        brackets = []
        for i in range(len(grid) - 1):
            a, b = pms[i], pms[i + 1]
            if a is None or b is None:
                continue
            if (a - target) * (b - target) <= 0 and a != b:
                brackets.append((grid[i], grid[i + 1], a))
        if not brackets:
            lo = min(p for p in pms if p is not None) if any(
                p is not None for p in pms) else None
            hi = max(p for p in pms if p is not None) if lo is not None \
                else None
            span = (f"; over ×1/64 to ×64 it reads {lo:.1f}° to {hi:.1f}°"
                    if lo is not None else "")
            self._wf_answer.setText(
                f"No factor on {name} gives PM {target:.1f}°{span}.")
            return None
        a, b, pa = min(brackets, key=lambda t: abs(math.log(t[0] * t[1])))
        for _ in range(40):
            m = math.sqrt(a * b)
            pm = pm_at(m)
            if pm is None:
                break
            if (pa - target) * (pm - target) <= 0:
                b = m
            else:
                a, pa = m, pm
        k = math.sqrt(a * b)
        # the search holds the other sliders where they are: say so when
        # any is moved, or a second search reads as starting from nowhere
        moved = [f"{n} ×{v:.2f}" for n, v in base.items()
                 if n != name and abs(v - 1.0) > 0.005]
        held = (f" With the other sliders as set: {', '.join(moved)}."
                if moved else "")
        self._wf_answer.setText(
            f"PM {target:.1f}° needs {name} ×{k:.3g}"
            f"{self._whatif_in_terms(name, k)}.{held}")
        sl = self._wf_sliders.get(name, (None, None))[0]
        if sl is not None and 0.25 <= k <= 4.0:
            sl.setValue(round(50 + 50 * math.log(k, 4.0)))
        return k

    def _whatif_in_terms(self, name: str, k: float) -> str:
        """What a factor on a symbol means for its element: a component's
        new value, a device parameter's bias, through the exponent with
        which the parameter follows the bias current."""
        from ...analysis.marginledger import rebias_exponent

        tf = self.result.tf
        v = tf.values.get(name)
        head = name.split("_", 1)[0].lower()
        explicit = head not in ("gm", "gmbs", "gds", "gii", "cgs", "cgd",
                                "cgb", "cdb", "csb", "cjd", "cjs") \
            and not head.startswith("k")
        if explicit and v is not None:
            return (f": {view.eng(abs(v), view.op_unit(name))} → "
                    f"{view.eng(abs(v) * k, view.op_unit(name))}")
        e = rebias_exponent(name)
        if e:
            how = "√I" if e == 0.5 else ("I" if e == 1.0 else f"I^{e:g}")
            return (f", that is its device's bias current ×{k ** (1 / e):.3g} "
                    f"if {head} goes as {how} (strong inversion; in "
                    f"subthreshold g_m goes as I)")
        return (", a capacitance that does not follow the bias: change "
                "the device's size")

    def whatif_factors(self) -> dict:
        out = {}
        for name, (sl, _val) in self._wf_sliders.items():
            out[name] = 4.0 ** ((sl.value() - 50) / 50.0)
        return out

    def _on_whatif_changed(self, _v=None):
        if self._wf_eval is None or self.result is None:
            return
        import numpy as np

        factors = self.whatif_factors()
        for name, (sl, val) in self._wf_sliders.items():
            val.setText(f"×{factors[name]:.2f}")
        names, ev = self._wf_eval
        f = np.asarray(self.result.freqs, dtype=float)
        h = ev(f, factors)
        view.bode_figure(self.result, self.canvas.figure)
        ax1, ax2 = self.canvas.figure.axes[:2]
        ax1.semilogx(f, 20 * np.log10(np.abs(h)), color=theme.ORANGE,
                     lw=1.3, ls="--", label="what-if")
        ax2.semilogx(f, np.degrees(np.unwrap(np.angle(h))),
                     color=theme.ORANGE, lw=1.3, ls="--")
        view.figure_legend(self.canvas.figure, ax1)
        theme.style_figure(self.canvas.figure)
        self.canvas.draw_idle()
        if self.result.out.startswith("T@"):
            from ...analysis.sensitivity import loop_margins
            pm, fpm, gm, _ = loop_margins(f, h)
            self._wf_pm.setText(
                f"what-if margins:  PM {pm:.1f}°"
                f" @ {view.eng(fpm, 'Hz')}" +
                (f",  GM {gm:.1f} dB" if gm is not None else "")
                if pm is not None else "what-if: no unity crossing")
