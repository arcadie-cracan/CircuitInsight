"""A readout for the Bode canvas: hover shows the frequency and every
drawn trace's magnitude and phase under the cursor, a click drops a
marker with its values, a double-click clears the markers.

The usability study found no way to read a value off the plot: a
designer counted pixels to get the supply rejection at 1 MHz. The
readout reads the traces as drawn, so it serves every figure the canvas
shows -- a model, the simulator's curve, a what-if overlay -- without
knowing which.
"""
from __future__ import annotations

import re

import numpy as np

from ..units import eng


def _traces(ax, labelled: bool = True):
    """(label, x, y) for the data lines of an axis: the labelled ones,
    or with labelled=False every line long enough to be a trace -- the
    phase axis draws its traces without labels."""
    out = []
    for ln in ax.get_lines():
        lab = ln.get_label() or ""
        if getattr(ln, "_readout", False):
            continue
        if labelled and lab.startswith("_"):
            continue
        x = np.asarray(ln.get_xdata(), dtype=float)
        y = np.asarray(ln.get_ydata(), dtype=float)
        if x.size < (2 if labelled else 10) or x.size != y.size:
            continue
        out.append((lab, x, y))
    return out


_FREQ_RE = re.compile(
    r"^\s*([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)\s*"
    r"([a-zA-Z]*?)\s*(?:[hH][zZ])?\s*$")
# a frequency as a designer types it: M is mega, m is milli, and the
# SPICE spelling meg is mega too
_FREQ_SFX = {"": 1.0, "T": 1e12, "G": 1e9, "M": 1e6, "meg": 1e6,
             "k": 1e3, "K": 1e3, "m": 1e-3, "u": 1e-6}


def parse_freq(text: str) -> float:
    """A typed frequency: "1M", "1 MHz", "100k", "2.5e6", "10meg"."""
    m = _FREQ_RE.match(text or "")
    if not m:
        raise ValueError(f"cannot read {text!r} as a frequency")
    sfx = m.group(2)
    scale = _FREQ_SFX.get("meg" if sfx.lower() == "meg" else sfx)
    if scale is None:
        raise ValueError(f"unknown prefix {sfx!r} in {text!r}")
    f = float(m.group(1)) * scale
    if not f > 0:
        raise ValueError(f"a frequency must be positive: {text!r}")
    return f


def _at(x, y, f):
    """y at frequency f, interpolated in log f; None outside the trace."""
    ok = np.isfinite(x) & np.isfinite(y) & (x > 0)
    x, y = x[ok], y[ok]
    if x.size < 2 or not (x.min() <= f <= x.max()):
        return None
    order = np.argsort(x)
    return float(np.interp(np.log10(f), np.log10(x[order]), y[order]))


class PlotReadout:
    """Attach to a matplotlib canvas whose figure is a Bode pair:
    magnitude on the first axis, phase on the second, sharing x."""

    def __init__(self, canvas, label, nav=None, on_marker=None):
        self.canvas = canvas
        self.label = label                # a QLabel under the plot
        self.nav = nav
        self.on_marker = on_marker        # callback(text) for a marker
        self._cursor = []                 # vertical lines, per figure
        self.markers = []                 # (f, text, artists)
        canvas.mpl_connect("motion_notify_event", self._move)
        canvas.mpl_connect("button_press_event", self._press)
        canvas.mpl_connect("axes_leave_event", self._leave)
        self.label.setText(self.hint())

    @staticmethod
    def hint() -> str:
        return ("hover the plot to read it; click to drop a marker, "
                "double-click to clear the markers")

    # ------------------------------------------------------------ model
    def _axes(self):
        axes = [a for a in self.canvas.figure.axes if a.get_visible()]
        return (axes[0], axes[1]) if len(axes) >= 2 else (None, None)

    def values(self, f: float):
        """(text, [(label, mag_db, phase_deg)]) at frequency f."""
        mag_ax, ph_ax = self._axes()
        if mag_ax is None:
            return "", []
        ph_traces = _traces(ph_ax, labelled=False)
        phases = {lab: (x, y) for lab, x, y in ph_traces
                  if not lab.startswith("_")}
        ph_list = [(x, y) for _lab, x, y in ph_traces]
        rows = []
        for k, (lab, x, y) in enumerate(_traces(mag_ax)):
            m = _at(x, y, f)
            if m is None:
                continue
            px = phases.get(lab) or (ph_list[k] if k < len(ph_list)
                                     else None)
            p = _at(*px, f) if px is not None else None
            rows.append((lab, m, p))
        unit = mag_ax.get_ylabel() or ""
        mag_u = "dBΩ" if "Ω" in unit else "dB"
        parts = []
        for lab, m, p in rows:
            s = f"{lab} {m:+.2f} {mag_u}"
            if p is not None:
                s += f", {p:+.1f}°"
            parts.append(s)
        text = f"f = {eng(f, 'Hz')}   " + "   |   ".join(parts) \
            if parts else ""
        return text, rows

    # ------------------------------------------------------------ events
    def _busy_nav(self) -> bool:
        return bool(self.nav is not None and getattr(self.nav, "mode", ""))

    def _cursor_lines(self):
        mag_ax, ph_ax = self._axes()
        if mag_ax is None:
            return []
        alive = [ln for ln in self._cursor
                 if ln.axes is not None and ln in ln.axes.get_lines()
                 and ln.axes in (mag_ax, ph_ax)]
        if len(alive) != 2:
            for ln in alive:
                ln.remove()
            self._cursor = []
            for ax in (mag_ax, ph_ax):
                ln = ax.axvline(np.nan, color="0.45", lw=0.7, ls=":",
                                zorder=0)
                ln._readout = True
                ln.set_label("_cursor")
                self._cursor.append(ln)
        return self._cursor

    def _move(self, ev):
        mag_ax, ph_ax = self._axes()
        if ev.inaxes not in (mag_ax, ph_ax) or ev.xdata is None \
                or ev.xdata <= 0:
            return
        text, _rows = self.values(float(ev.xdata))
        if not text:
            return
        self.label.setText(text)
        for ln in self._cursor_lines():
            ln.set_xdata([ev.xdata, ev.xdata])
        self.canvas.draw_idle()

    def _leave(self, _ev):
        for ln in self._cursor:
            if ln.axes is not None:
                ln.set_xdata([np.nan, np.nan])
        self.label.setText(self.marker_summary() or self.hint())
        self.canvas.draw_idle()

    def _press(self, ev):
        mag_ax, ph_ax = self._axes()
        if self._busy_nav() or ev.inaxes not in (mag_ax, ph_ax) \
                or ev.xdata is None or ev.button != 1:
            return
        if ev.dblclick:
            self.clear_markers()
            return
        self.add_marker(float(ev.xdata))

    # ------------------------------------------------------------ markers
    def add_marker(self, f: float):
        text, rows = self.values(f)
        if not rows:
            return None
        mag_ax, _ph = self._axes()
        lab, m, p = rows[0]
        dot, = mag_ax.plot([f], [m], "o", ms=4, color="0.2", zorder=5)
        dot._readout = True
        dot.set_label("_marker")
        note = mag_ax.annotate(
            f"{eng(f, 'Hz')}\n{m:+.1f} dB" + (f", {p:+.0f}°"
                                              if p is not None else ""),
            (f, m), xytext=(6, 6), textcoords="offset points",
            fontsize=7, color="0.2")
        self.markers.append((f, text, [dot, note]))
        self.label.setText(self.marker_summary())
        self.canvas.draw_idle()
        if self.on_marker is not None:
            self.on_marker(text, f)
        return text

    def read_at(self, text: str) -> str:
        """Drop a marker at a typed frequency: the value at 1 MHz was a
        hover hunt in the usability rerun. Returns the marker's text,
        or why there is none."""
        try:
            f = parse_freq(text)
        except ValueError as exc:
            return str(exc)
        got = self.add_marker(f)
        if got is None:
            return f"{eng(f, 'Hz')} is outside the plotted band"
        return got

    def clear_markers(self):
        for _f, _t, arts in self.markers:
            for a in arts:
                try:
                    a.remove()
                except (ValueError, AttributeError):
                    pass              # the figure was redrawn since
        self.markers = []
        self.label.setText(self.hint())
        self.canvas.draw_idle()

    def forget(self):
        """The figure was redrawn: its markers went with it."""
        self.markers = []
        self._cursor = []
        self.label.setText(self.hint())

    def marker_summary(self) -> str:
        if not self.markers:
            return ""
        return "markers:  " + "    ".join(t for _f, t, _a in self.markers)
