"""Text, Markdown, HTML and CSV report generation."""
from __future__ import annotations
from ...keep import is_all
import numpy as np
from ...units import dc_text
from ...units import eng  # noqa: E402,F401  (re-exported: view.eng)
from .figures import _fig_b64, bode_figure, error_figure, expr_figure, fidelity_window
from .format import _fmt_root
from .simplify import _expr_lines, _result_qty, tf_latex



def mid_gain(result):
    """The result's in-band gain when it is not its DC gain (a
    FlatGain of kind 'mid', analysis/flatgain.py), else None."""
    fg = getattr(result, "flat_gain", None)
    return fg if fg is not None and fg.kind == "mid" else None


def gain_db_text(result, digits: int = 2) -> str:
    """The level a status line quotes: the DC gain in dB, or, for a
    band-pass result, the in-band gain and where it is flat (H(0) = 0
    printed as -inf dB before)."""
    from ...units import db_str

    fg = mid_gain(result)
    if fg is not None:
        return f"{fg.db:.{digits}f} dB {fg.describe()}"
    return db_str(result.dc_gain_db, digits)

def stability_lines(result) -> list[str]:
    """The Lienard-Chipart conditions of a loop gain solved with symbols
    kept, one line each, or the note saying why there are none."""
    hz = getattr(result, "hurwitz", None)
    if hz is not None:
        head, *conds = hz.describe().split("\n")
        return [f"stability: {head}"] + [f"  {c.strip()}" for c in conds]
    note = getattr(result, "hurwitz_note", None)
    return [f"stability: {note}"] if note else []


#: a condition's side with more terms than this prints its largest
#: terms at the operating point and says how many are left out
STABILITY_TERMS = 4


def _side_tex(e, subs, aliases, full):
    """One side of a condition in KaTeX, its symbols tagged for the
    web view's hover. Cut to its largest terms at the operating point
    unless `full`."""
    import sympy as sp

    from .format import latex_eng

    terms = list(sp.Add.make_args(sp.expand(e)))
    if full or len(terms) <= STABILITY_TERMS:
        return latex_eng(e, wrap=True, aliases=aliases)

    def size(t):
        try:
            return abs(sp.N(t.xreplace(subs), 30))
        except Exception:                         # noqa: BLE001
            return 0
    top = sorted(terms, key=size, reverse=True)[:STABILITY_TERMS]
    rest = len(terms) - len(top)
    return (latex_eng(sp.Add(*top), wrap=True, aliases=aliases)
            + rf" + \cdots\;\text{{{rest} more terms}}")


def stability_katex(result, aliases=None, *, full: bool = False,
                    good: str = "#1e5c2f", bad: str = "#8a1c12"):
    """The Lienard-Chipart conditions of a loop gain solved with symbols
    kept, as KaTeX lines for the web view: a check mark or a cross, the
    condition named a_5 or D_4, its two sides in the session's aliases
    and what holds at the operating point. Long sides are cut to their
    largest terms unless `full`. Returns {"lines", "values"} or None
    when the result carries no conditions."""
    import re

    import sympy as sp

    from .format import op_unit

    hz = getattr(result, "hurwitz", None)
    if hz is None or not hz.conditions:
        return None
    subs = getattr(hz, "subs", {}) or {}
    lines, present = [], set()
    for c in hz.conditions:
        name = re.sub(r"^([A-Za-z]+)(\d+)$", r"\1_{\2}", c.name)
        mark = (rf"\textcolor{{{good}}}{{\checkmark}}" if c.holds
                else rf"\textcolor{{{bad}}}{{\times}}")
        lhs = _side_tex(c.lhs, subs, aliases, full)
        present |= {s.name for s in sp.sympify(c.lhs).free_symbols}
        if c.always:
            body = (rf"{lhs} > 0\qquad\text{{for any positive values}}")
        else:
            rhs = _side_tex(c.rhs, subs, aliases, full)
            present |= {s.name for s in sp.sympify(c.rhs).free_symbols}
            state = "holds" if c.holds else "FAILS"
            bits = [state]
            if c.margin is not None:
                bits.append(f"lhs/rhs = {float(c.margin):.3g}")
            if c.dropped > 0:
                bits.append(f"{c.dropped:.1%} of the value dropped"
                            .replace("%", r"\%"))
            body = (rf"{lhs} > {rhs}\qquad\text{{{', '.join(bits)}}}")
        lines.append(rf"{mark}\quad {name}:\;" + body)
    values = {}
    by_name = {getattr(k, "name", str(k)): v for k, v in subs.items()}
    for n in present:
        if n in by_name:
            try:
                values[n] = eng(float(by_name[n]), op_unit(n))
            except Exception:                     # noqa: BLE001
                pass
    return {"lines": lines, "values": values}


def step_lines(result, eps: float = 1e-3) -> list[str]:
    """The step response of a gain that has a DC value: the settling
    time, and the mode that is the last to leave the error band with
    its amplitude. A doublet's slow tail shows here and in no margin.
    Nothing for a response with no DC value, an integrator or an
    AC-coupled one."""
    try:
        d = result.tf.step_response().describe(eps, top=1)
    except Exception:                             # noqa: BLE001
        return []
    return ["step    : " + d[0].replace("step response: ", "", 1)] + d[1:2]


def headline_roots(roots, n: int = 4) -> str:
    """Poles or zeros as a designer reads them: a complex pair once, as
    its natural frequency with zeta; a real root as its frequency; a
    right-half-plane root tagged RHP. At most n entries."""
    from ...units import eng

    out, used = [], set()
    rs = [complex(r) for r in roots]
    for i, r in enumerate(rs):
        if i in used:
            continue
        used.add(i)
        w = abs(r)
        rhp = " RHP" if r.real > 0 else ""
        if abs(r.imag) > 1e-9 * max(w, 1.0):
            for j in range(i + 1, len(rs)):
                if j not in used and abs(rs[j] - r.conjugate()) <= 1e-6 * w:
                    used.add(j)
                    break
            zeta = -r.real / w if w else 0.0
            out.append(f"{eng(w, 'Hz')} pair (ζ {zeta:.2f}){rhp}")
        else:
            out.append(f"{eng(w, 'Hz')}{rhp}")
    more = f" … ({len(out)} in all)" if len(out) > n else ""
    return ", ".join(out[:n]) + more


def reactances_as_numbers(result) -> list:
    """The reactances a lowest-order model keeps that its formulas show
    as numbers: kept by the reduction, not ticked, so not letters.
    Since the Lowest order form leaves the reactances to the reduction,
    Cc and CL vanished from a student's formula into numerals with
    nothing on the Summary to say so (usability rerun)."""
    kept = getattr(result, "reactances_kept", ()) or ()
    tf = getattr(result, "tf", None)
    if not kept or tf is None:
        return []
    try:
        free = {str(x) for x in tf.expr.free_symbols}
    except Exception:                             # noqa: BLE001
        return []
    return [n for n in kept if n not in free]


def accuracy_line(result, ledger=None) -> str:
    """ONE accuracy statement for a result: exact, or the measured error
    of the displayed form against the full model over its band. The
    usability study met four different "within" figures on one screen.

    With the approximations record (`ledger`), a working circuit that
    differs from the imported one by more than the allowed error says
    so here, naming the steps: "exact, no approximation" above "OVER
    THE ALLOWED ERROR: 3.55x" read as a contradiction."""
    core, note = _accuracy_core(result), _circuit_note(ledger)
    if note and core == "accuracy: exact, no approximation":
        # the solve made none, the working circuit did
        core = "accuracy: the solve is exact"
    return core + note


def _circuit_note(ledger) -> str:
    """The working circuit against the imported one, when the record
    measured it over the allowed error; "" otherwise."""
    if not ledger:
        return ""
    cs = ledger.get("circuit_score")
    if cs is None or cs <= 1.0:
        return ""
    steps = [f"{e['step']} at {e['score']:.2g}×"
             for e in ledger.get("entries", ())
             if not e.get("exact") and e.get("score") is not None]
    return ("; the working circuit is NOT within the allowed error of "
            f"the imported one: {cs:.2g}× of it"
            + (f", from {', '.join(steps)}" if steps else ""))


def _accuracy_core(result) -> str:
    from ...units import eng

    band = ""
    lo, hi = getattr(result, "band_fmin", None), getattr(result, "band_fmax",
                                                         None)
    if lo and hi:
        band = f" over {eng(lo, 'Hz')}–{eng(hi, 'Hz')}"
    if getattr(result, "reduced_order", False):
        n = len(result.poles_hz)
        score = getattr(result, "band_score", None)
        s_unit = getattr(result, "band_score_unit", "") or ""
        mag = getattr(result, "mag_err_db", None)
        head = (f"accuracy: lowest order, lowered to {n} "
                f"pole{'s' * (n != 1)}, the displayed form")
        if score is not None and s_unit == "x budget":
            # one verdict, then the figure: "within 3.3x the allowed
            # error -- over the allowed error" read as a contradiction
            dbs = f" ({mag:.2g} dB)" if mag is not None else ""
            verdict = "within" if score <= 1.0 else "NOT within"
            text = (f"{head} {verdict} the allowed error of the full "
                    f"model{band}: {score:.2g}× of it{dbs}")
        else:
            if score is not None and s_unit == "fraction":
                err = f"{score:.1%}"
            else:
                err = (f"{mag:.2g} dB" if mag is not None
                       else "an unmeasured error")
            text = f"{head} within {err} of the full model{band}"
        if getattr(result, "unstable_model", False):
            # the instability first: "within the allowed error ... --
            # UNSTABLE MODEL" read as a validated model (usability
            # rerun); a fit in gain says nothing for a model with a
            # right-half-plane pole the circuit lacks
            fit = (f"; its fit to the full model{band}, {score:.2g}× of "
                   f"the allowed error, does not make it usable"
                   if score is not None and s_unit == "x budget" else "")
            text = (f"{head}: UNSTABLE MODEL, not a description of the "
                    f"circuit -- it has a right-half-plane pole the full "
                    f"model does not have{fit}")
        return text
    if getattr(result, "simplified", False):
        mag = getattr(result, "mag_err_db", None)
        ph = getattr(result, "phase_err_deg", None)
        n = len(result.poles_hz)
        kept = f"all {n} pole{'s' * (n != 1)} kept"
        return (f"accuracy: full order, {kept}, terms pruned within "
                f"{mag:.2g} dB / {ph:.2g}° of the full model{band}"
                if mag is not None and ph is not None else
                f"accuracy: full order, {kept}, terms pruned")
    return "accuracy: exact, no approximation"


def summary_text(result, ledger=None) -> str:
    """Human-readable one-block summary of a solve."""
    # keep is ALL (fully symbolic) or a list; [] means fully numeric. These
    # are opposites — reporting both as "numeric" is what the old falsy test
    # did back when fully-symbolic was spelled None.
    if is_all(result.keep):
        mode = "   (fully symbolic)"
    elif result.keep:
        mode = f"   keep: {', '.join(result.keep)}"
    else:
        mode = "   (numeric — no symbols kept)"
    lines = [
        f"{result.inp} → {result.out}{mode}",
    ]
    loop = getattr(result, "loop_state", "")
    if loop:
        lines.append(f"  {loop}")
    # the HEADLINE first: the value, the margins of a loop, the poles and
    # zeros, and one accuracy statement -- the first screen answers the
    # question; the designer form and the record follow under "detail"
    # (usability study: the answer was buried among the internals)
    q = _result_qty(result)
    label, unit, dbu = {
        "Z": ("Z0      ", "Ω", "dBΩ"),
        "Y": ("Y0      ", "S", "dBS"),
        "T": ("T0      ", "", "dB"),
    }.get(q, ("DC gain ", "", "dB"))
    fg = mid_gain(result)
    if fg is not None:
        # a band-pass result's quoted gain is the flat one, not H(0)
        mid = {"Z": "Z mid   ", "Y": "Y mid   ",
               "T": "T mid   "}.get(q, "A mid   ")
        lines.append(f"{mid}: "
                     + dc_text(fg.value, unit, dbu) + f", {fg.describe()}")
    lines.append(f"{label}: " + dc_text(result.dc_gain, unit, dbu))
    if getattr(result, "from_supply", False) and q not in ("Z", "Y", "T"):
        # a transfer from a supply rail is read as its rejection: the
        # designer of the usability rerun negated -96.7 dB by hand
        try:
            import math

            rej = -20.0 * math.log10(abs(complex(result.dc_gain)))
            lines.append(f"supply rejection: {rej:.1f} dB at DC, the "
                         f"inverse of this gain; for a unity-gain loop "
                         f"it is the PSRR")
        except (ValueError, ZeroDivisionError, TypeError):
            pass
    ml = getattr(result, "margin_line", None)
    if ml:
        lines.append(f"margins : {ml}")
    poles = list(result.poles_hz)
    zeros = list(result.zeros_hz)
    if poles:
        lines.append("poles   : " + headline_roots(poles))
    if zeros:
        lines.append("zeros   : " + headline_roots(zeros))
    fn = getattr(result, "formula_note", "")
    if fn:
        lines.append(f"formulas: {fn}")
    nums = reactances_as_numbers(result)
    if nums:
        shown = ", ".join(nums[:4])
        more = f" and {len(nums) - 4} more" if len(nums) > 4 else ""
        lines.append(f"letters : the model keeps {shown}{more} as numbers, "
                     "not letters; tick them to see them in the formulas")
    lines.append(accuracy_line(result, ledger))
    lines += ["", "detail"]
    # designer numbers: A0, GBW, one formula per root, where they exist
    tpl = getattr(result, "template_text", None)
    if tpl:
        lines += [tpl, ""]
    if q == "Z" and getattr(result, "tf", None) is not None:
        # an impedance that rises reads as R in series with L
        try:
            from ...analysis.seriesrl import series_rl

            rl = series_rl(result.tf, freqs=result.freqs, h=result.h)
        except Exception:
            rl = None
        if rl is not None:
            lines.append(f"R, L    : {rl.describe()}")
    if q not in ("Z", "Y", "T") and getattr(result, "tf", None) is not None:
        lines += step_lines(result)
    lines += stability_lines(result)
    if len(poles) > 4:
        lines.append("poles   : " + ", ".join(_fmt_root(p) for p in poles[:12])
                     + (" …" if len(poles) > 12 else ""))
    if len(zeros) > 4:
        lines.append("zeros   : " + ", ".join(_fmt_root(z) for z in zeros[:12])
                     + (" …" if len(zeros) > 12 else ""))
    # Two errors against two DIFFERENT baselines. Reporting one while plotting the
    # other is what made these results impossible to interpret.
    if result.simplified:
        lines.append(
            f"terms   : {result.n_terms} (from {result.n_terms_full}) — pruned "
            f"within {result.mag_err_db:.3f} dB / {result.phase_err_deg:.2f}° "
            f"of the FULL MODEL")
    else:
        lines.append(f"terms   : {result.n_terms}")

    # the gap where the response matters: the whole sweep's maximum read
    # 24.5 dB on a loop gain within 1 dB of stb up to 100 MHz
    fw = fidelity_window(result, loop=(q == "T"))
    if fw is not None:
        if fw["whole"]:
            lines.append(f"vs sim  : {fw['dmag']:.3f} dB / {fw['dph']:.2f}° "
                         f"max (model fidelity — independent of the keep "
                         f"set)")
        else:
            lines.append(f"vs sim  : {fw['dmag']:.3f} dB / {fw['dph']:.2f}° "
                         f"max where {fw['floor']}, {eng(fw['lo'], 'Hz')}–"
                         f"{eng(fw['hi'], 'Hz')} (model fidelity — "
                         f"independent of the keep set)")
            lines.append(f"          over the whole sweep {fw['all_dmag']:.3g} "
                         f"dB / {fw['all_dph']:.3g}°, worst at "
                         f"{eng(fw['f_worst'], 'Hz')}")

    # The keep set is the most misread control in the tool: it selects which
    # parameters stay as letters, and cannot trade accuracy, because the rest
    # become the EXACT rationals of their OP values.
    if not is_all(result.keep) and result.keep:
        lines.append("note    : the ticked symbols choose which parameters "
                     "stay as letters, and every choice is exact; the "
                     "allowed error is what trades accuracy for a "
                     "shorter form")
    if getattr(result, "circuit_state", "as imported") != "as imported":
        lines.append("circuit : REDUCED — AC-grounded bias nodes; the "
                     "grounding cost was measured at apply time (Reduce "
                     "bench), and this result is exact for that circuit")
    for w in result.warnings:
        lines.append(f"⚠ {w}")
    for n in getattr(result, "notes", None) or ():
        lines.append(f"note    : {n}")
    det = getattr(result, "details", None)
    if det:
        lines.append("")
        lines.append("how this result was made")
        for d in det:
            lines.append(f"  · {d}")
    return "\n".join(lines)

def markdown_report(result) -> str:
    """A self-contained Markdown report of the current solve."""
    md = [f"# CircuitInsight — {result.inp} → {result.out}", "",
          "```", summary_text(result), "```", "",
          "## Expressions", ""]
    md += [f"$${label.strip()}{tex}$$" for label, tex in _expr_lines(result)]
    md += ["", "## Transfer function (expanded)", "",
           f"$$H(s) = {tf_latex(result)}$$", ""]
    return "\n".join(md)

def report_section(title: str, fig, text: str) -> str:
    """One lab-notebook entry: heading, the CURRENT figure, the summary
    block. Appended to a session report by the GUI's Add-to-report."""
    b64 = _fig_b64(fig)
    return (f"<h2>{title}</h2>\n<pre>{text}</pre>\n"
            f"<img alt='{title}' src='data:image/png;base64,{b64}'>")

def session_report(title: str, sections: list[str]) -> str:
    """The accumulated session report: SLiCAP-style, the report IS the
    artifact -- every Add-to-report click appends a section."""
    head = ("<meta charset='utf-8'>"
            f"<title>{title}</title>"
            "<style>body{font-family:sans-serif;max-width:900px;"
            "margin:2em auto;padding:0 1em}pre{background:#f4f4f4;"
            "padding:1em;overflow-x:auto}img{max-width:100%}"
            "h1{font-size:1.4em}h2{font-size:1.1em;border-top:1px solid "
            "#ddd;padding-top:0.8em}</style>"
            f"<h1>{title}</h1>")
    return head + "\n" + "\n".join(sections)

def traces_csv(result) -> str:
    """The current curves as CSV: frequency, model magnitude/phase, and
    the sim reference when present."""
    import io

    buf = io.StringIO()
    f = np.asarray(result.freqs, dtype=float)
    h = np.asarray(result.h)
    cols = ["freq_hz", "model_db", "model_deg"]
    data = [f, 20 * np.log10(np.abs(h)),
            np.degrees(np.unwrap(np.angle(h)))]
    if result.h_ref is not None:
        hr = np.asarray(result.h_ref)
        cols += ["ref_db", "ref_deg"]
        data += [20 * np.log10(np.abs(hr)),
                 np.degrees(np.unwrap(np.angle(hr)))]
    buf.write(",".join(cols) + "\n")
    for row in zip(*data):
        buf.write(",".join(f"{x:.10g}" for x in row) + "\n")
    return buf.getvalue()

def html_report(result) -> str:
    """A single-file HTML report: summary, Bode, expressions (rendered by
    matplotlib mathtext -- no JS, opens anywhere), and the error view.
    All images embedded as base64."""
    imgs = [("Bode", _fig_b64(bode_figure(result)))]
    try:
        imgs.append(("Expressions", _fig_b64(expr_figure(result))))
    except Exception:
        pass
    if result.h_ref is not None:
        imgs.append(("Model − AC sim", _fig_b64(error_figure(result))))

    parts = [
        "<meta charset='utf-8'>",
        "<title>CircuitInsight — "
        f"{result.inp} → {result.out}</title>",
        "<style>body{font-family:sans-serif;max-width:900px;margin:2em auto;"
        "padding:0 1em}pre{background:#f4f4f4;padding:1em;overflow-x:auto}"
        "img{max-width:100%}h1{font-size:1.4em}h2{font-size:1.1em}</style>",
        f"<h1>CircuitInsight — {result.inp} "
        f"→ {result.out}</h1>",
        "<pre>" + summary_text(result) + "</pre>",
    ]
    for title, b64 in imgs:
        parts.append(f"<h2>{title}</h2>")
        parts.append(f"<img alt='{title}' src='data:image/png;base64,{b64}'>")
    return "\n".join(parts)
