"""Matplotlib figures for both front ends (desktop and notebook).
No Qt imports, ever."""
from __future__ import annotations
import warnings
import numpy as np
from ...units import eng  # noqa: E402,F401  (re-exported: view.eng)
from .simplify import _expr_lines


#: overlay palette after the primary blue (Okabe-Ito, colorblind-safe)
_OVERLAY_COLORS = ("#D55E00", "#009E73", "#CC79A7", "#E69F00")

#: theme-dependent DATA colors, plain strings so this module stays
#: Qt-free: the reference trace and zero lines were literal black, and
#: the pole/zero ticks a dark grey -- invisible on a dark ground. The
#: app switches these with the chrome theme (set_fig_theme); the
#: Okabe-Ito cycle and the primary blue read on both grounds and stay.
_FIGPALS = {
    "light": {"reference": "k", "muted": "#666666", "rhp": "#D00000"},
    "dark": {"reference": "#d0d0d0", "muted": "#9aa0a6", "rhp": "#ff6e5e"},
}
FIGPAL = dict(_FIGPALS["light"])

def _drawable(fig) -> None:
    """Give a collapsed figure a nominal size before drawing into it.
    A canvas whose pane is collapsed (the other pane's full-height
    toggle, or a splitter dragged shut) has a figure 0 px tall; its
    axes transform is then singular and the first artist added raised
    LinAlgError, which aborted the solve's done-handler: the status
    never cleared and Solve stayed disabled. The canvas resets the
    size from the widget on its next resize, so the nominal size is
    never seen."""
    w, h = fig.get_size_inches()
    if w * fig.dpi < 4 or h * fig.dpi < 4:
        fig.set_size_inches(max(w, 6.4), max(h, 4.0), forward=False)


def set_fig_theme(name: str) -> None:
    """Point the data colors at the named theme ('light' | 'dark')."""
    FIGPAL.update(_FIGPALS[name])

def _annotate_margins(ax1, ax2, result, source: str = ""):
    """PM/GM markers for a loop-gain Result (pm_deg set by
    session.loop_gain); silently nothing for ordinary transfers.
    `source` names where the margins come from, "model" or "simulator":
    the plot's PM and the Margins card can differ in the last digit, and
    an unlabelled pair read as a contradiction (usability study)."""
    src = f"{source} " if source else ""
    pm = getattr(result, "pm_deg", None)
    if pm is None:
        return
    ax1.axhline(0.0, color=FIGPAL["reference"], lw=0.5, ls=":",
                alpha=0.6)
    if result.pm_freq_hz:
        for ax in (ax1, ax2):
            ax.axvline(result.pm_freq_hz, color="#009E73", lw=0.7, ls="--",
                       alpha=0.8)
        # the crossing's phase depends on the plotted convention: the
        # stb trace sits at the folded PM itself (a 180-anchored
        # loop), a rising-from-zero loop at pm - 360; the old fixed
        # pm - 180 spot fell OUTSIDE the axis on stb plots and the
        # label was silently clipped. Pick whichever candidate the
        # axis holds, else pin near the top edge.
        y0, y1 = ax2.get_ylim()
        for y in (pm, pm - 360.0, pm - 180.0):
            if y0 < y < y1:
                break
        else:
            y = y1 - 0.1 * (y1 - y0)
        label = f"{src}PM {pm:.1f}° @ {eng(result.pm_freq_hz, 'Hz')}"
        # the margin alone hides peaking: the closed-loop peak rides
        # on the same label (a 60 deg design can peak 23 dB)
        peak = getattr(result, "peak_db", None)
        if peak is not None and \
                getattr(result, "stability_verdict", None) != "unstable":
            label += f", closed-loop peak {peak:+.1f} dB"
        elif getattr(result, "stability_verdict", None) == "unstable":
            label += ", closed loop UNSTABLE"
        ax2.annotate(label,
                     xy=(result.pm_freq_hz, y),
                     xytext=(4, 4), textcoords="offset points",
                     fontsize=7, color="#009E73")
    gm = getattr(result, "gm_db", None)
    if gm is not None and result.gm_freq_hz:
        ax1.axvline(result.gm_freq_hz, color="#CC79A7", lw=0.7, ls=":",
                    alpha=0.8)
        y0, y1 = ax1.get_ylim()
        ygm = -gm if y0 < -gm < y1 else y0 + 0.1 * (y1 - y0)
        ax1.annotate(f"{src}GM {gm:.1f} dB", xy=(result.gm_freq_hz, ygm),
                     xytext=(4, 4), textcoords="offset points",
                     fontsize=7, color="#CC79A7")

def _pole_zero_ticks(ax1, result, f):
    """Small markers along the top edge of the magnitude axis at the
    pole/zero magnitudes (x = poles, o = zeros; red = RHP)."""
    lo, hi = float(np.min(f)), float(np.max(f))
    ymin, ymax = ax1.get_ylim()
    y = ymax - 0.04 * (ymax - ymin)
    for roots, marker in ((result.poles_hz, "x"), (result.zeros_hz, "o")):
        for r in np.atleast_1d(roots):
            fr = abs(complex(r))
            if not (lo <= fr <= hi) or fr == 0:
                continue
            rhp = complex(r).real > 0
            ax1.plot([fr], [y], marker=marker, ms=4,
                     color=(FIGPAL["rhp"] if rhp else FIGPAL["muted"]),
                     mew=1.0, ls="none", clip_on=False)

def bode_figure(result, fig=None, overlays=(), labels=None):
    """Magnitude/phase Bode of the model, with the AC-sim overlay if present,
    PM/GM annotations for loop-gain results, and pole/zero tick markers.
    `overlays`: additional Results drawn for comparison (history multi-select).
    `labels`: (main label, [overlay labels]) to override the in->out
    naming -- the Reduce bench's "as imported" vs "ticked reduction".
    Pass an existing Figure (e.g. a Qt canvas's) to draw into it."""
    from matplotlib.figure import Figure

    fig = fig if fig is not None else Figure(figsize=(5.2, 4.0))
    # Clearing a figure that already holds sharex-linked LOG axes makes
    # matplotlib reset them to (0, 1) and warn about the non-positive 0. It
    # discards that limit anyway and we set proper ones below, so the warning
    # is pure noise on every redraw into an existing canvas.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*non-positive.*",
                                category=UserWarning)
        # zero-margin shared axes can also collapse to identical xlims
        # during the clear; both limits are discarded and reset below
        warnings.filterwarnings("ignore", message=".*identical low and high.*",
                                category=UserWarning)
        fig.clear()
    _drawable(fig)
    ax1 = fig.add_subplot(2, 1, 1)
    ax2 = fig.add_subplot(2, 1, 2, sharex=ax1)

    f = np.asarray(result.freqs, dtype=float)
    h = np.asarray(result.h)
    label = f"{result.inp} → {result.out}" if not overlays         else f"{result.out}"
    main_label = label if overlays else "model"
    over_labels = [f"{other.out}" for other in overlays]
    if labels:
        main_label = labels[0]
        over_labels = list(labels[1])[:len(overlays)] + over_labels[
            len(labels[1]):]
    ax1.semilogx(f, 20 * np.log10(np.abs(h)), color="#0072B2", lw=1.4,
                 label=main_label)
    ax2.semilogx(f, np.degrees(np.unwrap(np.angle(h))), color="#0072B2", lw=1.4)
    if result.h_ref is not None:
        hr = np.asarray(result.h_ref)
        ax1.semilogx(f, 20 * np.log10(np.abs(hr)),
                 color=FIGPAL["reference"], ls="--", lw=1.0,
                     label=result.ref_label or "sim")
        ax2.semilogx(f, np.degrees(np.unwrap(np.angle(hr))),
                 color=FIGPAL["reference"],
                     ls="--", lw=1.0)
    for i, other in enumerate(overlays):
        fo = np.asarray(other.freqs, dtype=float)
        ho = np.asarray(other.h)
        c = _OVERLAY_COLORS[i % len(_OVERLAY_COLORS)]
        ls = "--" if labels else "-"          # a comparison reads dashed
        ax1.semilogx(fo, 20 * np.log10(np.abs(ho)), color=c, lw=1.1,
                     ls=ls, label=over_labels[i])
        ax2.semilogx(fo, np.degrees(np.unwrap(np.angle(ho))), color=c,
                     lw=1.1, ls=ls)

    if getattr(result, "simplified", False) and \
            getattr(result, "band_fmin", None) is not None:
        for ax in (ax1, ax2):
            ax.axvspan(result.band_fmin, result.band_fmax,
                       color="#0072B2", alpha=0.05, lw=0)
    # an impedance result is dimensioned: its magnitude axis reads
    # dB-ohm, matching the Z_0 line in the Expression view
    if str(getattr(result, "out", "") or "").startswith("Z"):
        ax1.set_ylabel("|Z| (dBΩ)")
    else:
        ax1.set_ylabel("|H| (dB)")
    ax2.set_ylabel("phase (deg)")
    ax2.set_xlabel("frequency (Hz)")
    # one shared frequency axis: labels only under the phase plot, and
    # no x padding -- the data spans the full axes width, so the band
    # slider above aligns with what it highlights
    ax1.tick_params(labelbottom=False)
    for ax in (ax1, ax2):
        ax.grid(True, which="both", alpha=0.25, lw=0.4)
        ax.margins(x=0)
    _annotate_margins(ax1, ax2, result, "model")
    _pole_zero_ticks(ax1, result, f)
    # layout FIRST: the legend anchors to the axes' final position, so
    # it stays centered on the frequency axis, not on the figure.
    # pad trimmed from the 1.08 default — the default costs ~15 px per
    # side; the right edge then stretches to just half an x tick label,
    # since no artist lives right of the axes
    fig.tight_layout(rect=(0, 0.06, 1, 1), pad=0.35)
    fig.subplots_adjust(right=0.985)
    figure_legend(fig, ax1)
    return fig

def reference_figure(freqs, h, label, margins=None, fig=None):
    """The run's loop-gain ground truth ALONE -- the loop benches'
    first light: an stb (or declared-AC) curve needs no model solve,
    so it shows the moment the bench opens, in its overlay styling
    (dashed black), with margins annotated from the curve. The model's
    solid line joins it after the first Solve."""
    from matplotlib.figure import Figure

    fig = fig if fig is not None else Figure(figsize=(5.2, 4.0))
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*non-positive.*",
                                category=UserWarning)
        warnings.filterwarnings("ignore", message=".*identical low and high.*",
                                category=UserWarning)
        fig.clear()
    _drawable(fig)
    ax1 = fig.add_subplot(2, 1, 1)
    ax2 = fig.add_subplot(2, 1, 2, sharex=ax1)
    f = np.asarray(freqs, dtype=float)
    hr = np.asarray(h)
    ax1.semilogx(f, 20 * np.log10(np.abs(hr)),
                 color=FIGPAL["reference"], ls="--", lw=1.0,
                 label=label)
    ax2.semilogx(f, np.degrees(np.unwrap(np.angle(hr))),
                 color=FIGPAL["reference"],
                 ls="--", lw=1.0)
    ax1.set_ylabel("|H| (dB)")
    ax2.set_ylabel("phase (deg)")
    ax2.set_xlabel("frequency (Hz)")
    ax1.tick_params(labelbottom=False)
    for ax in (ax1, ax2):
        ax.grid(True, which="both", alpha=0.25, lw=0.4)
        ax.margins(x=0)
    if margins is not None:
        _annotate_margins(ax1, ax2, margins, "simulator")
    fig.tight_layout(rect=(0, 0.06, 1, 1), pad=0.35)
    fig.subplots_adjust(right=0.985)
    figure_legend(fig, ax1)
    return fig


def figure_legend(fig, ax1):
    """The legend on ONE line right below the frequency-axis label,
    center-aligned to the axis (the axes are offset right by the y
    labels, so figure-center would sit visibly left of the axis).
    Rebuilt from ax1's labeled lines -- the what-if overlay re-calls
    this after adding its dashed trace.

    The vertical anchor is MEASURED from the xlabel's laid-out extent:
    a fixed figure-fraction offset scales with window height and put
    the legend on top of the label on short canvases."""
    handles, labels = ax1.get_legend_handles_labels()
    if not handles:
        return          # never delete a legend we cannot rebuild: a call
    #                     at a label-less moment used to kill it for good
    for lg in list(fig.legends):
        lg.remove()
    axb = fig.axes[1] if len(fig.axes) > 1 else ax1
    h_px = fig.get_size_inches()[1] * fig.dpi
    need = 26.0 / max(h_px, 1.0)                 # one legend row + gap
    y = _legend_anchor_y(fig, axb)
    if y < need:
        # no room under the frequency label (a short canvas): LIFT the
        # axes grid to make some. The old fallback moved the legend
        # into the axes' top-right corner instead -- two homes, and
        # the corner one wandered and read badly (field audit: one
        # home, always below the axis).
        try:
            lift = min(0.35, need - y + 2.0 / max(h_px, 1.0))
            fig.subplots_adjust(bottom=fig.subplotpars.bottom + lift)
            y = _legend_anchor_y(fig, axb)
        except Exception:
            pass
        y = max(y, need)
    pos = axb.get_position()
    fig._ci_legend_y = y                         # refresh_legend compares
    leg = fig.legend(handles, labels, loc="upper center",
                     bbox_to_anchor=((pos.x0 + pos.x1) / 2, y),
                     ncol=max(1, len(labels)), frameon=False, fontsize=8,
                     borderaxespad=0.0, columnspacing=1.4,
                     handlelength=1.6)
    # self-inked from the figure palette: the legend is REBUILT on
    # every resize, long after theme.style_figure swept the figure --
    # sweep-only inking left it black-on-dark (field report)
    for t in leg.get_texts():
        t.set_color(FIGPAL["reference"])

def _legend_anchor_y(fig, axb) -> float:
    h_px = fig.get_size_inches()[1] * fig.dpi
    y = axb.get_position().y0 - 46.0 / max(h_px, 1)   # fallback: ticks+label
    try:
        ren = fig.canvas.get_renderer()
        bb = axb.xaxis.label.get_window_extent(renderer=ren)
        y = bb.transformed(fig.transFigure.inverted()).y0 - 4.0 / h_px
    except Exception:
        pass
    return y

def relayout(fig) -> None:
    """Re-run the layout at the CURRENT canvas size. tight_layout
    stores FRACTIONS, computed for whatever width the canvas had at
    render time -- first light renders before the pane is laid out,
    so a margin sized for a narrow moment survived as a dead strip
    at full width (field report). Called from the canvases' resize
    hook; the draw hooks re-anchor the legend and the Error
    alignment afterwards."""
    if not fig.axes:
        return
    try:
        fig.tight_layout(rect=(0, 0.06, 1, 1), pad=0.35)
        fig.subplots_adjust(right=0.985)
    except Exception:                             # noqa: BLE001
        pass          # a degenerate size mid-construction: next resize


def refresh_legend(fig) -> None:
    """Re-anchor the bottom legend after a canvas resize: the xlabel's
    figure-fraction position shifts with height (its pad is in points),
    so a legend placed for one size collides at another. Called from the
    canvas draw hook; rebuilds only when the anchor actually moved, so
    the draw loop converges."""
    if len(fig.axes) < 2:
        return
    if not fig.legends:
        # a redraw path dropped it (or a label-less moment refused to
        # build one): resurrect instead of only re-anchoring survivors
        figure_legend(fig, fig.axes[0])
        return
    axb = fig.axes[1]
    y = _legend_anchor_y(fig, axb)
    if abs(y - getattr(fig, "_ci_legend_y", 1e9)) < 0.004:
        return
    figure_legend(fig, fig.axes[0])

def whatif_fn(result):
    """Compile the kept-symbolic TF once: returns (names, f(freqs, factors))
    where factors maps kept-symbol name -> multiplier on its OP value.
    The rest of the circuit stays the EXACT rationals of the operating
    point -- that is the whole point: what-if on one knob, exact
    everywhere else. None when the result has no (finite) keep set."""
    import sympy as sp

    keep = result.keep
    if not isinstance(keep, list) or not keep:
        return None
    tf = result.tf
    # the keep table stores full symbol names (gm_I0_MN1); instance-suffix
    # keeps (hybrid_split semantics) expand to every matching symbol
    names = []
    for n in tf.symbols:
        if n in tf.values and (n in keep
                               or any(n.endswith("_" + k) for k in keep)):
            names.append(n)
    if not names or len(names) > 12:
        return None
    syms = [tf.symbols[n] for n in names]
    s = sp.Symbol("s")
    fn = sp.lambdify((s, *syms), tf.expr, "numpy")
    fn_mp = None

    def evaluate(freqs, factors):
        nonlocal fn_mp
        vals = [tf.values[n] * float(factors.get(n, 1.0)) for n in names]
        w = 2j * np.pi * np.asarray(freqs, dtype=float)
        try:
            out = np.broadcast_to(fn(w, *vals), w.shape).astype(complex)
            if not np.all(np.isfinite(out[w != 0])):
                raise OverflowError
        except (OverflowError, TypeError, ValueError):
            # the non-kept parameters are exact rationals, so on a large
            # circuit the coefficients overflow float64 even though the
            # ratio does not -- same fallback as TransferFunction.numeric
            import mpmath

            if fn_mp is None:
                fn_mp = sp.lambdify((s, *syms), tf.expr, "mpmath")
            with mpmath.workdps(50):
                # the KEPT values must be mpf too: a huge int times a plain
                # float overflows before mpmath ever sees the product
                mv = [mpmath.mpf(v) for v in vals]
                out = np.array([complex(fn_mp(mpmath.mpc(0, wi.imag), *mv))
                                for wi in w], dtype=complex)
        return out

    return names, evaluate

def fidelity(result):
    """(max |dB| error, max |deg| error) of the model against the AC sim, or None.

    This is the model-vs-SIMULATOR gap: the small-signal reconstruction (hybrid-pi,
    lumped caps) versus the simulator's own device models. It is a property of the
    modelling, and is INDEPENDENT of the keep set -- non-kept parameters become the
    exact rationals of their OP values, so every keep set is exact and reproduces
    this same curve.

    Do not confuse it with `simplify()`'s error, which is measured against the FULL
    SYMBOLIC MODEL, not against the simulator. Two errors, two baselines; reporting
    one while plotting the other is what made results impossible to interpret.
    """
    if result.h_ref is None:
        return None
    h, hr = np.asarray(result.h), np.asarray(result.h_ref)
    dmag = np.abs(20 * np.log10(np.abs(h)) - 20 * np.log10(np.abs(hr)))
    dph = np.abs(np.degrees(np.unwrap(np.angle(h)))
                 - np.degrees(np.unwrap(np.angle(hr))))
    return float(np.max(dmag)), float(np.max(dph))


#: a loop gain's model-vs-simulator gap is judged where |T| is at least
#: this many dB: the crossover and the gain margin live there, and far
#: below it a lumped model leaving the simulator's device models costs
#: no margin (Miller stb bench: within 1 dB to 100 MHz, 24.5 dB at
#: 10 GHz where |T| is -45 dB)
FIDELITY_LOOP_FLOOR_DB = -30.0
#: any other response's gap is judged within this many dB of its peak,
#: the floor the reduction enforces its band on
FIDELITY_FLOOR_DB = 60.0


def fidelity_window(result, loop: bool = False):
    """The model-vs-simulator gap where the response matters, and the
    whole sweep's for comparison, or None without a simulator curve.

    `loop` judges a loop gain where the simulator's |T| is at least
    FIDELITY_LOOP_FLOOR_DB; otherwise the window is within
    FIDELITY_FLOOR_DB of the simulator's peak. Returns a dict: dmag,
    dph (max in the window), lo, hi (the window's edges in Hz), floor
    (its description), whole (True when the window is the whole sweep),
    all_dmag, all_dph and f_worst (the whole sweep's worst point)."""
    if result.h_ref is None:
        return None
    f = np.asarray(result.freqs, dtype=float)
    h, hr = np.asarray(result.h), np.asarray(result.h_ref)
    ref_db = 20 * np.log10(np.abs(hr))
    dmag = np.abs(20 * np.log10(np.abs(h)) - ref_db)
    dph = np.abs(np.degrees(np.unwrap(np.angle(h)))
                 - np.degrees(np.unwrap(np.angle(hr))))
    if loop:
        mask = ref_db >= FIDELITY_LOOP_FLOOR_DB
        floor = f"|T| ≥ {FIDELITY_LOOP_FLOOR_DB:g} dB"
    else:
        mask = ref_db >= np.max(ref_db) - FIDELITY_FLOOR_DB
        floor = f"|H| within {FIDELITY_FLOOR_DB:g} dB of its peak"
    if not mask.any():
        mask = np.ones_like(mask)
    k = int(np.argmax(dmag))
    return {"dmag": float(np.max(dmag[mask])),
            "dph": float(np.max(dph[mask])),
            "lo": float(f[mask].min()), "hi": float(f[mask].max()),
            "floor": floor, "whole": bool(mask.all()),
            "all_dmag": float(dmag[k]), "all_dph": float(np.max(dph)),
            "f_worst": float(f[k])}

def error_figure(result, fig=None):
    """Residual against the AC sim, which two overlapping Bode curves cannot show.

    Also draws simplify()'s budget, so the two errors are visibly distinct: the
    residual is model-vs-simulator, the budget is simplified-vs-full-model.
    """
    from matplotlib.figure import Figure

    fig = fig if fig is not None else Figure(figsize=(5.2, 3.0))
    fig.clear()
    _drawable(fig)
    if result.h_ref is None:
        ax = fig.add_subplot(1, 1, 1)
        ax.axis("off")
        opened = getattr(result, "opened", None)
        why = ("no AC reference: the simulator ran the closed loop, and "
               f"this result opens it at {opened}" if opened
               else "no AC reference in this run")
        ax.text(0.5, 0.5, why, ha="center", va="center", fontsize=9,
                wrap=True)
        return fig

    f = np.asarray(result.freqs, dtype=float)
    h, hr = np.asarray(result.h), np.asarray(result.h_ref)
    dmag = 20 * np.log10(np.abs(h)) - 20 * np.log10(np.abs(hr))
    dph = (np.degrees(np.unwrap(np.angle(h)))
           - np.degrees(np.unwrap(np.angle(hr))))

    ax1 = fig.add_subplot(2, 1, 1)
    ax2 = fig.add_subplot(2, 1, 2, sharex=ax1)
    ax1.semilogx(f, dmag, color="#D55E00", lw=1.2)
    ax2.semilogx(f, dph, color="#D55E00", lw=1.2)
    for ax, budget in ((ax1, result.mag_err_db), (ax2, result.phase_err_deg)):
        ax.axhline(0.0, color=FIGPAL["reference"], lw=0.6, ls=":")
        if result.simplified and budget is not None:
            for sign in (+1, -1):
                ax.axhline(sign * budget, color="#0072B2", lw=0.8, ls="--")
    ax1.set_ylabel("Δ|H| (dB)")
    ax2.set_ylabel("Δphase (deg)")
    ax2.set_xlabel("frequency (Hz)")
    ref = getattr(result, "ref_label", None) or "AC sim"
    if not ref.startswith("exact"):
        ref = "AC sim"
    ax1.set_title(f"model − {ref}   (blue: simplify budget, vs the full "
                  "model)", fontsize=8)
    # same recipe as the Bode above it: one shared frequency axis and
    # no x padding, so the residual sits visually aligned under the
    # main plots
    ax1.tick_params(labelbottom=False)
    for ax in (ax1, ax2):
        ax.grid(True, which="both", alpha=0.25, lw=0.4)
        ax.margins(x=0)
    fig.tight_layout()
    return fig

def expr_figure(result, fig=None, fontsize: float = 11.0, base: bool = True,
                aliases: dict | None = None):
    """Render the readable expressions as mathtext, one line per entry.

    ``base`` picks leaf device names (g_{m,MN1}) over the full hierarchy
    (g_{m,I0.MN1})."""
    from matplotlib.figure import Figure

    lines = _expr_lines(result, base=base, aliases=aliases)
    fig = fig if fig is not None else Figure(figsize=(7.0, 0.42 * len(lines) + 0.3))
    fig.clear()
    _drawable(fig)
    ax = fig.add_axes([0.01, 0.0, 0.98, 1.0])
    ax.axis("off")

    n = max(len(lines), 1)
    step = 1.0 / (n + 0.5)
    y = 1.0 - 0.6 * step
    for label, tex in lines:
        # continuation of a wrapped product (empty label): indent, so it reads as
        # a continuation rather than a new statement
        x = 0.0 if label else 0.05
        ax.text(x, y, f"${label}{tex}$", fontsize=fontsize, va="center",
                ha="left")
        y -= step
    return fig

def _fig_b64(fig) -> str:
    """Render a Figure to a base64 PNG for the self-contained report."""
    import base64
    import io

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    return base64.b64encode(buf.getvalue()).decode("ascii")
