"""Headless view-model for the CircuitInsight front ends.

`SessionController` is the single object both the PySide6 desktop app and the
teaching notebooks drive. It wraps the simulator-neutral core (`Analyzer` over a
CIN + operating-point data), holds the user's choices (input/output, matched
pairs, keep-set), runs solves on demand, caches results, and hands back a plain
`Result` the UIs render.

Independence contract (see docs/gui-virtuoso-integration-plan.md): this module and
everything it imports are simulator- and GUI-neutral. It never imports Qt, and
never imports the Cadence/Virtuoso integration layer. Simulator back ends are
reached only through the adapters (`open(..., simulator=...)`), so the
ngspice/LTspice/offline paths stay first-class.
"""
from __future__ import annotations

import math
import os
import types
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import numpy as np
import sympy as sp

from .keep import (ALL, is_all, norm_keep,  # noqa: F401
                   norm_keep_list)
from .units import db, eng

__all__ = ["SessionController", "Result", "DeviceInfo", "SolveTooLarge"]

# Above this symbol-space size a fully symbolic (keep=ALL) determinant on
# the fraction-field path, the one left when the expansion by minors
# declines the matrix, is hopeless. The 5T OTA -- a 13-device circuit --
# sits at 2.8e14; the expansion solves it in a fraction of a second.
_SYMBOLIC_GRID_LIMIT = 1e6


def _expansion_seconds(est) -> float | None:
    """What a fully symbolic solve on the expansion by minors costs a
    session: the solve, then the reading of its answer that every Result
    does (SolveEstimate.convert_s). None when the expansion declines the
    matrix, a path no model prices."""
    if est.path != "expand" or est.seconds is None:
        return None
    return est.seconds + (est.convert_s or 0.0)


@dataclass
class DeviceInfo:
    """One reconstructed device, for the source/topology view."""
    name: str
    device_type: str
    terminals: dict[str, str]


class SolveTooLarge(RuntimeError):
    """A solve was refused because its predicted cost blew the budget."""


@dataclass
class Result:
    """Everything a front end needs to render one solve. Plain data, no Qt.
    The exact LaTeX of H(s) and of its dc gain is rendered when it is first
    read: on a large answer it costs more than the solve."""
    inp: str
    out: str
    keep: object                # ALL = fully symbolic; [] = numeric
    # numeric summary
    dc_gain: complex
    dc_gain_db: float
    poles_hz: np.ndarray            # complex, ascending |.|, in Hz
    zeros_hz: np.ndarray
    n_terms: int                    # symbolic complexity (num+den monomials)
    # Bode data
    freqs: np.ndarray               # Hz
    h: np.ndarray                   # complex TF over freqs
    h_ref: np.ndarray | None        # reference AC (sim), if available
    ref_label: str | None
    # what the ratio IS, from the port quantities: 'AV' v/v, 'AI' i/i,
    # 'Z' v/i (transimpedance, ohms), 'Y' i/v (transadmittance,
    # siemens), 'T' loop gain -- picks the display symbol and unit
    qty: str = "AV"
    # advisories (pole separation, RHP zeros, missing reference, ...)
    warnings: list[str] = field(default_factory=list)
    # advisories about the circuit or the run, not faults of the result:
    # the Summary lists them, the warning strip does not (usability
    # study: "poles not well separated" on nearly every result, Exact
    # included, taught users to ignore the strip)
    notes: list[str] = field(default_factory=list)
    # the underlying TransferFunction, opaque to UIs (simplification, export)
    tf: object = None
    # set by simplify(); None/False for a plain solve
    simplified: bool = False
    mag_err_db: float | None = None       # achieved simplification error
    phase_err_deg: float | None = None
    n_terms_full: int | None = None       # complexity before pruning
    # set by loop_gain(); None for ordinary transfer solves. Spectre stb
    # convention: PM = arg T at |T|=1, GM = -|T|dB where arg T crosses 0.
    pm_deg: float | None = None
    pm_freq_hz: float | None = None
    gm_db: float | None = None
    gm_freq_hz: float | None = None
    # beside the margins (analysis/loophealth.py): the closed-loop peak
    # |T/(T-1)| in dB and where it sits, how many times |T| crosses 0 dB,
    # GBW = |T0| x the dominant pole and the crossover's shift from it
    # (f_u/GBW - 1), and the certificate's closed-loop verdict
    peak_db: float | None = None
    peak_freq_hz: float | None = None
    unity_crossings: int | None = None
    gbw_hz: float | None = None
    crossover_shift: float | None = None
    stability_verdict: str | None = None
    margin_line: str | None = None
    # the Lienard-Chipart conditions on the kept symbols
    # (analysis/hurwitz.py), for a loop gain solved with symbols kept
    # and of order HURWITZ_AUTO_ORDER or less; hurwitz_note says why
    # they are absent when symbols were kept but none were computed
    hurwitz: object = None
    hurwitz_note: str | None = None
    # simplify/reduce band (for plot shading); None for plain solves
    band_fmin: float | None = None
    band_fmax: float | None = None
    # the gain a designer quotes: the flat gain in the band
    # (analysis/flatgain.py) -- kind 'dc' for a low-pass result,
    # 'mid' where H(0) is zero or infinite or not where |H| is
    # flat; None when nothing is flat in the plotted range
    flat_gain: object = None
    # the band the budget was actually ENFORCED over: inside the chosen
    # band, the part where |H| stays within the enforcement window of its
    # peak. Recorded for the report and the tests; the GUI's tolerance
    # tubes are drawn from the toolbar band, which the strategy and
    # anchored paths enforce in full (enforced_* == band_* there).
    enforced_fmin: float | None = None
    enforced_fmax: float | None = None
    # designer-form summary (A0, GBW, per-root formulas), pre-rendered by
    # attach_template(); None when not computed or not computable
    template_text: str | None = None
    # which working circuit produced this: "as imported" or "reduced"
    # (AC grounds applied + dead sources removed + passives lumped)
    circuit_state: str = "as imported"
    # True for lowest-order results (reduce_solve): certified only over
    # [band_fmin, band_fmax] AT THIS OPERATING POINT -- consumers that
    # move parameters (What-if) must refuse or warn
    reduced_order: bool = False
    # lowest-order criterion record (previously attribute-injected):
    # which strategy judged the reduction, its normalized score (<=1 met)
    # with its unit, and the anchored-mode parameters. mag_err_db keeps
    # ONE meaning -- an achieved error in dB -- it used to carry a dB, a
    # fraction, or a normalized score depending on the branch, and the
    # view printed all three as dB.
    strategy: str | None = None
    band_score: float | None = None
    band_score_unit: str = ""
    eps: float | None = None
    anchor: float | None = None
    details: list = field(default_factory=list)
    certificate: object = None
    # lowest-order: the DC-gain coefficient divided out (1.0 = none)
    snap_factor: float = 1.0
    # lowest-order loop gain: the reactances set to zero before T was
    # solved, so an explanation of its numerals reads the same model
    zeroed: tuple = ()
    # the reactances a lowest-order model keeps (criteria._kept_names): the
    # Summary names those that appear as numbers, not letters
    reactances_kept: tuple = ()
    # what the result describes: "closed loop through IPRB0", or the cut
    # made by opening the loop at a probe; empty without a probe
    loop_state: str = ""
    # the 0 V sources the solve opened for signals, as passed to opened=
    # (a name, a list, or {name: net}); None for the closed loop. What
    # compares this result with the imported circuit must open the same
    # loop: the approximations record measured an open-loop result at
    # 79 dB against the closed loop at -6 dB and reported 70x the
    # allowed error
    opened: object = None
    # a reduced model with a right-half-plane pole the full model lacks:
    # its step and its stability say nothing about the circuit
    unstable_model: bool = False
    # the lowest pole's formula, in one plain sentence, when it has none
    formula_note: str = ""
    # a transfer from a supply source: the headline reads its rejection
    from_supply: bool = False
    # lowest-order: the coefficient simplification's allowance, as a
    # multiple of the collapse budgets, and the looser allowances it
    # measured, ((allowance, n_terms, error in the criterion's units),
    # ...), each with fewer terms over the budget
    simplify_share: float | None = None
    simplify_options: tuple = ()

    @cached_property
    def tf_latex(self) -> str:
        return sp.latex(self.tf.expr)

    @cached_property
    def dc_gain_latex(self) -> str:
        return sp.latex(self.tf.dc_gain())


def _poly_terms(poly: sp.Poly) -> int:
    """Monomials of a Poly once its coefficients are expanded. Over a
    polynomial domain each coefficient is already a sum of distinct
    monomials, so it is counted without turning it into an expression."""
    if poly.domain.is_PolynomialRing:
        return sum(map(len, poly.rep.to_list())) or 1
    return sum(len(sp.Add.make_args(sp.expand(c))) for _, c in poly.terms())



def _reduction_err(red) -> float:
    """The reduction's own final error, in its criterion's units."""
    return float(red.errors_db[-1]) if red.errors_db else \
        float(red.baseline_db)


#: under an order cap the reduction may already miss the budget; the
#: coefficient simplification may then add this share of the score the
#: form already carries, the same allowance the snap gets
_OVER_BUDGET_SHARE = 0.05


def _collapse_share(crit, red, mag, phase):
    """(mag_db, phase_deg) the coefficient simplification may spend after
    the reduction: what the reduction left of the budget, as a share of
    the collapse budgets. Magnitude in dB and phase add point by point
    when two approximations are chained, so the displayed form stays
    within the contract the reduction met. Before this split the
    simplification got the whole budget again, and on the Miller bench a
    1 dB contract met at 0.87 dB displayed 1.22 dB."""
    frac = _share_fraction(crit, red)
    return mag * frac, phase * frac


#: allowances the coefficient simplification tries beyond the share the
#: reduction left, added to that share, and fixed rungs as multiples of
#: the collapse budgets; the result keeps the fewest-terms form whose
#: measured error stays within the contract, and offers the others
_SHARE_STEPS = (0.1, 0.25, 0.5)
_SHARE_RUNGS = (1.0, 1.5, 2.0)


@dataclass
class _Simplification:
    share: float            # the allowance taken, x the collapse budgets
    n_terms: int
    err: float | None       # displayed error before the snap, crit units
    limit: float            # the error the choice had to stay within
    options: tuple          # ((share, n_terms, err), ...): fewer terms,
                            # over the limit -- the suggestions


def _share_fraction(crit, red) -> float:
    rc = getattr(red, "criterion", None) or crit
    s = _reduction_err(red) / rc.tol if rc.tol else 0.0
    if not np.isfinite(s):
        return 1.0
    frac = 1.0 - s if s < 1.0 else _OVER_BUDGET_SHARE * s
    return min(max(frac, 0.0), 1.0)


def _simplify_on_budget(H, crit, red, mag, phase, fmin, fmax,
                        share=None):
    """The coefficient simplification, chosen by measurement: every
    allowance on a short ladder is tried on the reduced form, and the
    form kept is the one with the fewest terms whose error against the
    full response, measured on the reduction's band, stays within the
    contract -- or within the score the form already carries plus a few
    percent, under an order cap. The two errors do not simply add: on
    the folded cascode a looser allowance gave 32 terms at 0.74x the
    budget where the remaining share alone gave 46 terms at 0.98x. The
    rungs with fewer terms over the limit are returned as suggestions.
    The choice never exceeds 1x the collapse budgets, the allowance the
    caller asked for: the band measure does not see below fmin, and on
    the Miller bench a 1.5x rung met a 0.35 dB contract in band while
    moving the DC gain by 1.1 dB. The rungs above 1x are suggestions
    only. A rung the simplification cannot verify, such as an allowance
    near zero, drops out. `share` forces one allowance. Returns
    (tf, _Simplification)."""
    rc = getattr(red, "criterion", None) or crit
    s = _reduction_err(red) / rc.tol if rc.tol else 0.0
    limit = rc.tol * (1.0 if not s >= 1.0
                      else s * (1.0 + _OVER_BUDGET_SHARE))
    base = _share_fraction(crit, red)
    if share is not None:
        rungs = [float(share)]
    else:
        rungs = sorted({round(f, 9) for f in
                        [base] + [base + d for d in _SHARE_STEPS]
                        + [g for g in _SHARE_RUNGS if g > base]})
    from .engine.mna import MnaError

    trials, failure = [], None
    for f in rungs:
        try:
            Hs = H.simplify(mag_tol_db=mag * f, phase_tol_deg=phase * f,
                            fmin=fmin, fmax=fmax)
        except MnaError as exc:
            failure = exc
            continue
        trials.append((f, _n_terms(Hs), _displayed_err(Hs, crit, red),
                       Hs))

    def err_of(t):
        return math.inf if t[2] is None else t[2]

    eligible = [t for t in trials
                if share is not None or t[0] <= 1.0 + 1e-9]
    if not eligible:
        raise failure or MnaError("simplify: no allowance could be "
                                  "verified")
    ok = [t for t in eligible if err_of(t) <= limit * (1 + 1e-9)]
    if share is not None:
        chosen = eligible[0]
    elif ok:
        chosen = min(ok, key=lambda t: (t[1], err_of(t)))
    else:
        chosen = min(eligible, key=lambda t: (err_of(t), t[1]))
    best = {}
    for t in trials:
        if t[1] < chosen[1] and (t[1] not in best
                                 or err_of(t) < err_of(best[t[1]])):
            best[t[1]] = t
    # only the options that buy something: each with less error than
    # every option that has fewer terms still
    front, floor = [], math.inf
    for t in sorted(best.values(), key=lambda t: t[1]):
        if err_of(t) < floor:
            front.append(t)
            floor = err_of(t)
    options = tuple((t[0], t[1], t[2])
                    for t in sorted(front, key=lambda t: -t[1]))
    return chosen[3], _Simplification(share=chosen[0], n_terms=chosen[1],
                                      err=chosen[2], limit=limit,
                                      options=options)


def _reactances_kept(red) -> tuple:
    """The reactances a reduced model keeps, by symbol name."""
    try:
        from .analysis.criteria import _kept_names
        return tuple(_kept_names(red))
    except Exception:                             # noqa: BLE001
        return ()


def _band_reference(red, full_result):
    """(criterion, freqs, h_full) the reduction scored against: its own
    criterion object, which carries the floor and phase settings the
    session's copy may lack, its band grid and its full response.
    full_result() supplies the reference only where the reduction kept
    none."""
    rc = getattr(red, "criterion", None)
    freqs, h_full = red.freqs, getattr(red, "h_full", None)
    if h_full is None:
        full = full_result()
        freqs, h_full = full.freqs, full.h
    return rc, np.asarray(freqs, dtype=float), np.asarray(h_full)


def _displayed_err(tf, crit, red, full_result=None) -> float | None:
    """The DISPLAYED form's error on the reduction's band against the
    full response, in the criterion's units: the figure a result
    reports. The reduction's own error leaves out what the coefficient
    simplification and the snap drop afterwards, which on the Miller
    bench took a 0.87 dB reduction to 1.22 dB on screen. None when the
    form cannot be evaluated there."""
    try:
        rc, f, h_full = _band_reference(red, full_result)
        rc = rc or crit
        ev = getattr(tf, "numeric_min", None) or tf.numeric
        got = float(rc.score(f, h_full, np.asarray(ev(f)))) * rc.tol
    except Exception:                             # noqa: BLE001
        return None
    return got if np.isfinite(got) else None


def _displayed_db(tf, red, full_result=None) -> float | None:
    """The displayed form's worst gain error in dB on the reduction's
    band against the full response. None when it cannot be evaluated."""
    try:
        _rc, f, h_full = _band_reference(red, full_result)
        ev = getattr(tf, "numeric_min", None) or tf.numeric
        h = np.asarray(ev(f))
        ok = np.isfinite(h) & np.isfinite(h_full) & (np.abs(h_full) > 0) \
            & (np.abs(h) > 0)
        if not ok.any():
            return None
        got = float(np.max(np.abs(20 * np.log10(np.abs(h[ok])
                                                 / np.abs(h_full[ok])))))
    except Exception:                             # noqa: BLE001
        return None
    return got if np.isfinite(got) else None


def _fallback_db(crit, tf, red, simp_db, full_result=None) -> float:
    """The dB figure a criterion without its own dB reports: for the
    Stability strategy the displayed form's measured gain error against
    the full model. The coefficient simplification's error against the
    reduced model stood there, 0.36 dB beside a model that missed a
    9.6 dB closed-loop peak by 41 dB."""
    if getattr(crit, "name", "") != "stability":
        return simp_db
    got = _displayed_db(tf, red, full_result)
    return simp_db if got is None else got


STABILITY_NO_LOOP = (
    "the Stability strategy compares phase and gain margins, which "
    "belong to a loop gain; {what}, so its 'margins' are read where "
    "|H| happens to cross 0 dB and the score says nothing about "
    "stability: use the Loop-gain tool, or open the loop")


def _snap_on_band(Hs, crit, red, full_result):
    """The coefficient snap, judged on the contract's band: the grid and
    the full response the reduction scored against, not the default
    grid of a plain solve, which can miss the band and accept a snap
    that moves the in-band gain by 6 dB. Returns (tf, factor, err_db,
    band_err, red_err): band_err is the displayed form's measured error
    on the band, red_err the reduction's own, both in the criterion's
    units; band_err falls back to red_err when the form cannot be
    evaluated."""
    from .analysis.simplify import snap_unity

    red_err = _reduction_err(red)
    rc, freqs, h_full = _band_reference(red, full_result)
    Hs, snap_k, snap_err = snap_unity(Hs, rc or crit, freqs, h_full)
    got = _displayed_err(Hs, crit, red, full_result)
    return Hs, snap_k, snap_err, (red_err if got is None else got), red_err


def _note_displayed(r, crit, red, band_err, red_err, simp=None):
    """Say in the Summary what the reduction reached and what the
    displayed form measures, which simplification allowance was taken
    and what the looser ones would give, and flag in the headline a form
    that the coefficient simplification took over a budget the
    reduction met."""
    def fmt(x):
        if x is None:
            return "an error that could not be measured"
        score, unit, _ = crit.score_fields(x, x)
        if score is None:
            return f"{x:.3g} dB"
        if unit == "fraction":
            return f"{x:.1%}"
        return f"{x:.3g}× the allowed error"

    ticked = list(getattr(red, "ticked", None) or ())
    cap = getattr(getattr(red, "criterion", None), "cap", None)
    if ticked and cap is not None and len(ticked) >= cap:
        r.details.append(
            f"the ticked reactances alone, {len(ticked)}, "
            f"{'fill' if len(ticked) == cap else 'exceed'} the reactance "
            f"limit of {cap}: the reduction could add none of its own; "
            f"untick a capacitance to let it choose")
    if simp is not None:
        r.simplify_share = float(simp.share)
        r.simplify_options = tuple(simp.options)
        r.details.append(
            f"coefficient simplification: given {simp.share:.2g}× "
            f"the allowed error, {simp.n_terms} terms at "
            f"{fmt(simp.err)}, the fewest terms within {fmt(simp.limit)}")
        if simp.options:
            r.details.append(
                "fewer terms at a larger error: " + "; ".join(
                    f"{n} terms at {fmt(e)}, given {f:.2g}×"
                    for f, n, e in simp.options))

    if abs(band_err - red_err) > 0.01 * max(abs(red_err), crit.tol):
        r.details.append(
            f"measured on the displayed form: {fmt(band_err)}; the "
            f"reduction alone reached {fmt(red_err)}; the difference is "
            f"the coefficient simplification")
    if red.met and band_err > crit.tol * (1 + 1e-9) and r.warnings:
        head = r.warnings[0]
        tail = " (details in Summary)"
        if head.endswith(tail):
            head = head[:-len(tail)]
        r.warnings[0] = (head + " — ALLOWED ERROR NOT MET once the coefficients "
                         "are simplified" + tail)

def _flag_unstable_model(r, full_result) -> None:
    """Flag a reduced model that grew a right-half-plane pole the full
    model does not have: the status and the strip say so first. The
    usability study met one presented as "LOWERED to 3 poles, within
    0.97 dB" while the Summary said its step does not settle."""
    rhp = [p for p in np.atleast_1d(r.poles_hz) if np.real(p) > 0]
    if not rhp:
        return
    try:
        full_rhp = [p for p in full_result().poles_hz if np.real(p) > 0]
    except Exception:                                 # noqa: BLE001
        full_rhp = []
    if len(full_rhp) >= len(rhp):
        return
    from .units import eng

    r.unstable_model = True
    where = ", ".join(eng(abs(p), "Hz") for p in rhp[:3])
    r.warnings.insert(
        0, f"UNSTABLE MODEL: the reduced model has a right-half-plane "
           f"pole at {where} that the full model does not have; its step "
           f"and stability readings do not describe the circuit -- raise "
           f"the reactance limit or narrow the band")


def _auto_fmin(tf, fmin: float = 1e3, floor: float = 1e-2) -> float:
    """The plot's low edge for an exact result: a decade under its
    lowest nonzero pole or zero when that lies below fmin, never under
    floor. The fixed 1 kHz edge hid the supply transfer's 50 Hz zero
    while the status line quoted the DC value (usability study)."""
    try:
        roots = [abs(complex(r)) for r in list(tf.poles()) + list(tf.zeros())]
    except Exception:                                 # noqa: BLE001
        return fmin
    roots = [r for r in roots if r > 0 and np.isfinite(r)]
    if not roots:
        return fmin
    lo = 0.1 * min(roots)
    if lo >= fmin:
        return fmin
    return max(floor, 10.0 ** np.floor(np.log10(lo)))


def _formula_note(form, reduced: bool = False) -> str:
    """One plain sentence on the lowest pole's formula for the headline:
    why there is none, and what gives one. The usability study met "root
    of a polynomial of 126 terms, too long to print" where a student
    expected gm/(A·C)."""
    poles = list(getattr(form, "poles", []) or [])
    if not poles:
        return ""
    p = poles[0]
    coupled = (getattr(p, "cluster", None) is not None
               or getattr(p, "cluster_of", None) is not None)
    if getattr(p, "expr", None) is not None and not coupled \
            and getattr(p, "long_terms", None) is None:
        return ""
    if coupled:
        pair = (" -- it is one of a complex pair, which a single-pole "
                "hand model does not describe"
                if getattr(p, "damping", None) is not None else "")
        why = (f"the lowest pole has no formula of its own: it is set by "
               f"its neighbours together, through one polynomial{pair}")
    elif getattr(p, "long_terms", None) is not None:
        upto = "up to " if getattr(p, "long_bound", False) else ""
        why = (f"the lowest pole's formula runs to {upto}{p.long_terms} "
               f"terms")
    else:
        why = "the lowest pole has no closed form"
    if reduced:
        return (why + "; a lower reactance limit, or fewer ticked symbols, "
                "gives a smaller model")
    return (why + "; Simplified · lowest order, with only the symbols you "
            "want to see ticked, gives a hand-sized model")


def _n_terms(tf) -> int:
    # a direct solve's ring form counts its terms without num_den
    n = tf.n_terms() if hasattr(tf, "n_terms") else None
    return sum(map(_poly_terms, tf.num_den)) if n is None else n




from .analysis.flatgain import flat_gain_of  # noqa: E402


def _numeric_dc(tf) -> complex:
    """True dc gain: the TF at s=0 with every kept symbol at its OP value
    (frequency-independent, so unaffected by where the dominant pole sits)."""
    return tf.dc_value()


#: a loop gain with kept symbols gets its Lienard-Chipart conditions
#: automatically up to this order; past it the symbolic Hurwitz
#: determinants cost more than a solve should spend unasked
HURWITZ_AUTO_ORDER = 6
#: ...and up to this size of the largest Hurwitz determinant, before it
#: cancels (analysis.hurwitz.hurwitz_cost). The conditions are sympy
#: determinants of the coefficients; on the Miller bench they took 5 s
#: at this size and 83 s at 1.2e6, behind a loop gain solved in under a
#: second (usability study: the default ten ticks ran for twenty minutes
#: under the "combining" label, against a 3 s estimate)
HURWITZ_AUTO_COST = 3e4


def _kept_symbols(tf) -> list[str]:
    """The symbol names still symbolic in `tf`, in its own order. These
    are sanitized names: a keep entry 'I0.Cc' is 'I0_Cc' here."""
    from .engine.mna import tf_free_symbols

    free = tf_free_symbols(tf)
    return [n for n, sym in tf.symbols.items() if sym in free]


def _tf_symbol(tf, name: str) -> str | None:
    """`name` as `tf` spells it: a keep-table entry ('I0.Cc') or a
    symbol name ('I0_Cc'), or None when it is not kept in `tf`."""
    from .engine.mna import sanitize

    kept = _kept_symbols(tf)
    for cand in (name, sanitize(name)):
        if cand in kept:
            return cand
    return None


def _hurwitz_for(tf):
    """(report, note) for a solved loop gain: the Lienard-Chipart
    conditions when symbols are kept and the order allows, else None
    and, when symbols were kept, the reason there are none."""
    if not _kept_symbols(tf):
        return None, None
    order = len(tf.poles())
    if order > HURWITZ_AUTO_ORDER:
        return None, (f"stability conditions not computed: order {order} "
                      f"is past {HURWITZ_AUTO_ORDER}; keep fewer reactances, "
                      f"or find the boundary along one symbol")
    from .analysis.hurwitz import hurwitz_conditions, hurwitz_cost

    try:
        cost, largest = hurwitz_cost(tf)
        if cost > HURWITZ_AUTO_COST:
            return None, (
                f"stability conditions not computed: the characteristic "
                f"polynomial's coefficients run to {largest} terms, and "
                f"its largest Hurwitz determinant would take minutes to "
                f"state; keep fewer symbols, or find the boundary along "
                f"one symbol")
        return hurwitz_conditions(tf), None
    except Exception as exc:                          # noqa: BLE001
        return None, f"stability conditions not computed: {exc}"


def _compensated_primitives(prims, ground, comp: dict) -> list:
    """`prims` with the applied compensation: the instances in
    comp["removed"] deleted, each branch of comp["branches"] added as a
    capacitor, or a resistor and a capacitor in series through an
    internal node, between its two nets (None is ground)."""
    from .engine.primitives import Primitive

    gone = set(comp.get("removed", ()))
    out = [p for p in prims if p.inst not in gone]
    gnd = ground[0]
    for b in comp.get("branches", ()):
        name, na, nb = b["name"], b["node_a"], b["node_b"] or gnd
        if b.get("R"):
            mid = f"{name}#m"
            out.append(Primitive(f"R{name}", "", "r", (na, mid),
                                 float(b["R"])))
            out.append(Primitive(f"C{name}", "", "c", (mid, nb),
                                 float(b["C"])))
        else:
            out.append(Primitive(f"C{name}", "", "c", (na, nb),
                                 float(b["C"])))
    return out


def _significance_floors(by_inst: dict) -> dict:
    """Per instance: 5% of the dominant conductance and of the dominant
    capacitance -- the line below which a parameter ratio is noise, not a
    mismatch. Shared by suggest_matches and match_conflicts so they cannot
    disagree about what counts."""
    sig: dict = {}
    for inst, params in by_inst.items():
        gmax = max((abs(v) for k, v in params.items()
                    if k.startswith("g")), default=0.0)
        cmax = max((abs(v) for k, v in params.items()
                    if k[:1] in "ck"), default=0.0)
        sig[inst] = {"g": 0.05 * gmax, "c": 0.05 * cmax}
    return sig


class SessionController:
    """Stateful, headless controller over one analysis session."""

    def __init__(self):
        self._run = None                 # simulator adapter run (opaque)
        self._analyzer = None            # built lazily, rebuilt when matches change
        self._matches: list[tuple[str, ...]] = []
        self._cache: dict[tuple, Result] = {}
        # Iordache's latency principle across a session: torn
        # sub-solves and the suggester's symbolic prelude are
        # keyed on a CONTENT fingerprint, so an edit re-solves
        # only what changed. Never cleared on its own -- a stale
        # entry is impossible, since the fingerprint IS the
        # identity of the circuit half it describes.
        self._tear_cache: dict = {}
        self._op_values = None               # op_values() lazy cache
        self._has_stb: bool | None = None    # lazily probed, cached
        #: net whose AC response the user DECLARED to be the return
        #: ratio; None = no declaration (see declare_ac_loop_gain)
        self.ac_loop_gain: str | None = None
        self.cin_path: Path | None = None
        self.op_path: Path | None = None
        #: discovered operating-point set ([] = single OP) + active index
        self.op_points: list = []
        self._op_index: int = 0
        self._adapter_kw: dict = {}
        self.simulator: str | None = None
        self.cap_model: str = "lumped"   # see open(cap_model=...)
        self.mos_model: str = "separate"  # see open(mos_model=...)
        self._reduction: dict | None = None   # apply_reduction state
        # apply_compensation state: branches added to the working
        # circuit and existing instances removed from it
        self._compensation: dict | None = None
        # matched-value policy: how a group's shared symbols get their
        # numeric values. Default "weighted" -- the band-sensitivity-weighted
        # mean, which found the load-bearing member on BOTH benches
        # (model-vs-sim: ota5t 0.039 dB vs first-wins 0.077; folded cascode
        # 0.347 vs 1.804). "representative" with no chosen representative is
        # the historic first-stamp-wins behavior, kept selectable.
        self._match_policy: str = "weighted"
        self._match_reps: dict[frozenset, str] = {}
        self._match_io: tuple[str, str] | None = None   # weighted's context
        self._match_orig: dict | None = None   # pre-policy values, for reports
        self._sens_wcache: dict = {}           # weights per (inp, out) -- the
                                               # pristine OP never changes
        #: instance/symbol -> LaTeX alias for expression rendering (GUI)
        self.sym_aliases: dict[str, str] = {}

    # ------------------------------------------------------------------ open
    @classmethod
    def open(cls, cin_path, op_path, *, simulator: str = "spectre",
             cap_model: str = "lumped", mos_model: str = "separate",
             **adapter_kw) -> "SessionController":
        """Open a session from a CIN topology + a simulator's OP results.

        `simulator` selects the adapter; only "spectre" exists today, but the
        entry point is neutral so ngspice/LTspice slot in the same way.

        `cap_model`: "lumped" (five-capacitor, default) or "matrix" (exact
        charge matrix). On strongly non-reciprocal processes (SKY130) the
        matrix model is the accurate one -- loop-gain margins in particular
        shift by ~0.1 deg / 0.6% between the two on the two-stage bench.

        `mos_model`: "separate" (gm and gmbs stamped independently,
        default) or "lumped-gmb" (EXACT per-device bundle: where gate
        and bulk sit at the same AC potential one symbol
        ghat = gm + gmb carries both, and a bulk-tied-to-source gmbs is
        dropped as inert; see models.small_signal._lump_gmb).
        """
        self = cls()
        # the solve-time calibration loads WHEREVER the session lives:
        # in engine-process mode the child prices every estimate, and
        # it used to price with the factory default while the GUI
        # process faithfully learned into a file the child never read
        # (field case: three overruns and the estimate went DOWN)
        try:
            from .analysis import estimate as _e
            cached = _e.load_calibration()
            if cached is not None:
                _e.set_calibration(cached)
        except Exception:                         # noqa: BLE001
            pass
        self.simulator = simulator
        self.cap_model = cap_model
        self.mos_model = mos_model
        # one topology, possibly MANY operating points: a multi-point
        # run (corners, a parametric sweep) opens on its first point
        # with the whole set discoverable (op_points) and switchable
        # (set_op_point) -- values change, connectivity never does.
        # How points are laid out on disk is the ADAPTER's convention.
        self._adapter_kw = dict(adapter_kw)
        self.cin_path = Path(cin_path)
        pts = self._adapter_discover(op_path)
        if not pts and Path(op_path).suffix == ".json":
            raise ValueError(f"points manifest {op_path} lists no "
                             "operating point with OP data")
        self.op_points = pts if len(pts) > 1 else []
        self._op_index = 0
        if pts:
            op_path = pts[0].psf
        self._run = self._make_run(op_path)
        self.op_path = Path(op_path)
        return self

    def _adapter_discover(self, op_path) -> list:
        """The operating-point set at op_path. A POINTS MANIFEST (a
        .json file a launcher wrote from the simulator's own results
        database -- the official point names) is simulator-neutral and
        wins; otherwise the active adapter discovers the set from the
        on-disk layout, which is its business."""
        p = Path(op_path)
        if p.is_file() and p.suffix == ".json":
            from .adapters.points import load_points_manifest

            return load_points_manifest(p)
        if self.simulator == "spectre":
            from .adapters.spectre.points import discover_op_points

            return discover_op_points(op_path)
        return []

    def _make_run(self, op_path):
        """Construct the active adapter's run for one results location
        -- the ONE place the simulator choice is dispatched, shared by
        open() and set_op_point()."""
        if self.simulator == "spectre":
            from .adapters.spectre import SpectreRun

            return SpectreRun(self.cin_path, op_path, **self._adapter_kw)
        raise ValueError(f"unknown simulator adapter {self.simulator!r}")

    @property
    def op_point_labels(self) -> list[str]:
        """Labels of the discovered operating points ([] = single-OP)."""
        return [p.label for p in self.op_points]

    def set_op_point(self, i: int) -> None:
        """Bind the session to operating point `i` of the discovered
        set. The topology, matches (structural), applied reduction and
        the return-ratio declaration all survive -- they are session
        state, re-derived on the rebuilt analyzer; every cached result
        described the OTHER operating point and goes."""
        if not self.op_points:
            raise ValueError("this session has a single operating point")
        if i == self._op_index:
            return
        pt = self.op_points[i]
        self._run = self._make_run(pt.psf)
        self._op_index = i
        self.op_path = Path(pt.psf)
        self._analyzer = None
        self._cache.clear()
        self._op_values = None
        self._has_stb = None

    # -------------------------------------------------------- introspection
    @property
    def devices(self) -> list[DeviceInfo]:
        return [DeviceInfo(d.name, d.device_type, dict(d.terminals))
                for d in self._run.flat.devices]

    @property
    def ground(self) -> list[str]:
        return list(self._run.flat.ground)

    @property
    def nets(self) -> list[str]:
        gnd = set(self._run.flat.ground)
        seen: dict[str, None] = {}
        for d in self._run.flat.devices:
            for net in d.terminals.values():
                if net not in gnd:
                    seen.setdefault(net, None)
        return list(seen)

    def sources(self) -> list[str]:
        return [d.name for d in self._run.flat.devices
                if d.device_type in ("vsource", "isource")]

    #: net-name fragments that mark a supply rail
    _SUPPLY_NETS = ("vdd", "vcc", "vss", "vee", "avdd", "dvdd", "vsup",
                    "supply", "vpwr")

    def supply_sources(self) -> list[str]:
        """The voltage sources that feed a supply rail: a terminal net
        named as a rail (vdd, vcc, vss, vsup, ...). A transfer from one
        is a supply rejection, which the Summary names as such."""
        out = []
        for d in self.devices:
            if d.device_type != "vsource":
                continue
            nets = [str(n).lower().rstrip("!") for n in
                    (d.terminals or {}).values()]
            if any(any(k in n for k in self._SUPPLY_NETS) for n in nets):
                out.append(d.name)
        return out

    def input_ports(self) -> list[str]:
        """Candidate inputs: excited sources first (nonzero AC magnitude), then
        the remaining independent sources."""
        srcs = self.sources()
        try:
            excited = [s for s in self._run.excited_sources() if s in srcs]
        except Exception:
            excited = []
        rest = [s for s in srcs if s not in excited]
        return excited + rest

    def suggested_input(self) -> str | None:
        ports = self.input_ports()
        return ports[0] if ports else None

    def output_nets(self) -> list[str]:
        return self.nets

    @property
    def reductions(self) -> list[str]:
        """Human-readable notes on netlist reductions applied when the run was
        opened -- e.g. simulator-pruned (0-valued) passives folded out. Empty
        when nothing was reduced."""
        return list(getattr(self._run, "reductions", None) or [])

    def suggested_output(self) -> str | None:
        """Best guess at the output net, so the first solve is meaningful rather
        than landing on the first net alphabetically (a bias node, typically).

        Heuristic only -- prefers out/vout-like names, penalizes inputs, bias,
        supplies and internal (dotted / netNN) nets. The user can override.
        """
        nets = self.output_nets()
        if not nets:
            return None
        gnd = {g.lower() for g in self._run.flat.ground}

        def score(n: str) -> int:
            ln, s = n.lower(), 0
            if ln in ("out", "vout", "vo", "output", "outp", "voutp"):
                s += 100
            if ln.startswith(("out", "vout")):
                s += 40
            if "out" in ln and "in" not in ln:
                s += 20
            if any(k in ln for k in ("vin", "in_", "inp", "inn",
                                     "bias", "vb", "cm", "dm", "ref", "cascn",
                                     "cascp")):
                s -= 30
            if "net" in ln or "." in n:                 # internal node
                s -= 25
            if ln in gnd or ln in ("vdd", "vss", "vcc", "gnd") or ln.endswith("!"):
                s -= 100
            return s

        best = max(nets, key=score)                     # ties keep first order
        return best

    # ----------------------------------------------------------- configuration
    def set_matches(self, *groups: tuple[str, ...]) -> None:
        """Declare matched-instance groups (each a tuple of instance names).
        Invalidates the analyzer and result cache."""
        self._matches = [tuple(g) for g in groups if len(g) >= 2]
        self._analyzer = None
        self._op_values = None
        self._cache.clear()

    # ------------------------------------------------- matched-value policy
    # Matching declares devices to share SYMBOLS; some single value set must
    # then stand for the whole group. Three policies, none universally best
    # (measured: first-wins beats the mean on the ota5t, the mean beats it
    # on the folded cascode -- the response follows whichever member's
    # parameter is load-bearing, which no fixed rule can know):
    #   representative -- one member's values stand for the group. With no
    #       representative chosen this is EXACTLY the historic engine
    #       behavior (first to stamp wins), so nothing re-pins.
    #   mean           -- the arithmetic group mean, parameter by parameter.
    #   weighted       -- the mean weighted by each member's band
    #       sensitivity: the member that shapes the response most pulls
    #       hardest. Needs an (inp, out) context; falls back to the
    #       suggested ones.

    @property
    def match_value_policy(self) -> str:
        return self._match_policy

    def set_match_value_policy(self, policy: str,
                               inp: str | None = None,
                               out: str | None = None) -> None:
        if policy not in ("representative", "mean", "weighted"):
            raise ValueError(f"unknown match value policy {policy!r}")
        self._match_policy = policy
        if inp and out:
            self._match_io = (inp, out)
        self._analyzer = None
        self._op_values = None
        self._cache.clear()

    def set_match_representative(self, inst: str) -> None:
        """Make `inst`'s values stand for its whole match group (and switch
        the policy to representative)."""
        for g in self._matches:
            if inst in g:
                self._match_reps[frozenset(g)] = inst
                self._match_policy = "representative"
                self._analyzer = None
                self._op_values = None
                self._cache.clear()
                return
        raise ValueError(f"{inst!r} is not in any match group")

    def match_representative(self, group) -> str | None:
        return self._match_reps.get(frozenset(group))

    def _sens_weights(self, an) -> dict[str, float]:
        """|band sensitivity| per UNMATCHED symbol name, for the weighted
        policy. Computed on a pristine analyzer so each member keeps its own
        symbol; failures degrade to {} (equal weights)."""
        try:
            io = self._match_io or (self.suggested_input(),
                                    self.suggested_output())
            if not (io[0] and io[1]):
                return {}
            if io in self._sens_wcache:
                return self._sens_wcache[io]
            base = self._run.analyzer(cap_model=self.cap_model,
                                    mos_model=self.mos_model)
            rep = base.band_sensitivities(io[0], io[1])
            w = {n: abs(s) for n, s in rep.ranking}
            self._sens_wcache[io] = w
            return w
        except Exception:
            return {}

    def _apply_match_values(self, an) -> list:
        """Rewrite the group members' parameter values per the active
        policy, so the engine's first-wins fusion becomes harmless (every
        member carries the same value). Representative-with-no-choice
        returns the primitives untouched -- the historic behavior."""
        import dataclasses

        if not self._matches or self._match_policy == "representative" \
                and not self._match_reps:
            return an.primitives
        by_inst: dict[str, dict[str, float]] = {}
        for p in an.primitives:
            if p.param and p.value is not None:
                by_inst.setdefault(p.inst, {})[p.param] = p.value
        weights = (self._sens_weights(an)
                   if self._match_policy == "weighted" else {})
        override: dict[tuple, float] = {}
        for g in self._matches:
            rep = self._match_reps.get(frozenset(g))
            params = set().union(*(by_inst.get(m, {}) for m in g))
            for param in params:
                vals = {m: by_inst[m][param] for m in g
                        if param in by_inst.get(m, {})}
                if len(vals) < 2:
                    continue
                if self._match_policy == "representative":
                    if rep is None or param not in by_inst.get(rep, {}):
                        continue
                    v = by_inst[rep][param]
                elif self._match_policy == "mean":
                    v = sum(vals.values()) / len(vals)
                else:                                  # weighted
                    def w_of(m):
                        key = f"{param}_{m.replace('.', '_')}"
                        return weights.get(key, 0.0)
                    tot = sum(w_of(m) for m in vals)
                    if tot > 0:
                        v = sum(w_of(m) * x for m, x in vals.items()) / tot
                    else:
                        v = sum(vals.values()) / len(vals)
                for m in vals:
                    # plain float: np.float64 sneaks in via the sensitivity
                    # weights, and sp.Rational(repr(np.float64)) is the
                    # known numpy2 crash
                    override[(m, param)] = float(v)
        if not override:
            return an.primitives
        return [dataclasses.replace(p, value=override[(p.inst, p.param)])
                if (p.inst, p.param) in override else p
                for p in an.primitives]

    def match_conflicts(self, tol: float = 0.05) -> list[tuple]:
        """Where the declared matches overwrite reality: matching shares the
        FIRST member's values, so every member parameter that differs from
        it by more than `tol` is a place the model just moved. Returns
        [(param, kept_inst, other_inst, ratio)] sorted worst first.

        Only SIGNIFICANT parameters count: a parameter below 5% of the
        device's dominant same-kind one (caps against the largest cap,
        conductances against the largest conductance) is skipped -- the
        ota5t's true input pair differs 4.6x on a kbd that is 4% of cgs,
        and reporting that as a conflict would teach users to ignore the
        report. The same floor governs suggest_matches.

        This is the pre-check for what engine.mna warns about at build
        time -- those warnings go to the Python layer and a GUI user never
        sees them; this is the same information as data, so a front end
        can say 'these matches fused devices whose gds differs 3.2x'
        BEFORE the wrong plot appears."""
        final: dict[str, dict[str, float]] = {}
        first_at: dict[str, int] = {}
        for i, p in enumerate(self._analyzer_ready().primitives):
            if p.param and p.value is not None:
                final.setdefault(p.inst, {})[p.param] = p.value
                first_at.setdefault(p.inst, i)
        orig = self._match_orig or final
        sig = _significance_floors(orig)
        out = []
        for g in self._matches:
            # what the model actually uses: post-policy, and under the
            # historic default that is the values of whichever member
            # STAMPS first (netlist order), not the first tuple name
            g = sorted(g, key=lambda n: first_at.get(n, 1 << 30))
            rep = self._match_reps.get(frozenset(g))
            src = (rep if rep is not None
                   else g[0] if self._match_policy == "representative"
                   else f"the {self._match_policy} value")
            used = final.get(g[0], {})
            for member in g:
                for param, v_used in used.items():
                    v_real = orig.get(member, {}).get(param)
                    if v_real is None or v_real == 0 or v_used == 0:
                        continue
                    kind = "g" if param.startswith("g") else "c"
                    floor = min(sig.get(g[0], {}).get(kind, 0.0),
                                sig.get(member, {}).get(kind, 0.0))
                    if abs(v_used) < floor and abs(v_real) < floor:
                        continue
                    ratio = abs(v_used / v_real)
                    if ratio > 0 and abs(ratio - 1.0) > tol:
                        out.append((param, src, member,
                                    max(ratio, 1.0 / ratio)))
        out.sort(key=lambda t: -t[3])
        return out

    @property
    def matches(self) -> list[tuple[str, ...]]:
        return list(self._matches)

    def suggest_matches(self) -> list[tuple[str, ...]]:
        """Heuristic matched sets to review: transistors that are structurally
        identical (same device type and parameters — polarity, multiplier, and
        W/L when the CIN carries them) are likely matched. A suggestion, not a
        decision — the user applies/edits it via set_matches()."""
        groups: dict[tuple, list[str]] = {}
        order: list[tuple] = []
        for d in self._run.flat.devices:
            if d.device_type not in ("mosfet", "bjt", "npn", "pnp"):
                continue
            # only siblings (same subckt scope) can be a matched set — keeps a
            # bench device from matching an identically-sized in-DUT one
            parent = d.name.rsplit(".", 1)[0] if "." in d.name else ""
            key = (parent, d.device_type,
                   tuple(sorted((d.params or {}).items())))
            if key not in groups:
                groups[key] = []
                order.append(key)
            groups[key].append(d.name)

        # Structural identity is necessary but not sufficient: aliasing is
        # only exact when the operating points MATCH. The params key cannot
        # see everything (e.g. L rides in meta, and bias branches differ),
        # so refine each group by gm proximity -- the fd bench's input
        # pair, CMFB tail, and CMFB error pair are all m=1 nfets that
        # would otherwise fuse into one 5-device alias and distort the CM
        # loop by ~6 deg.
        try:
            opv = self.op_values()
        except Exception:
            opv = {}

        # Matching shares the first member's VALUES, so a suggestion is only
        # sound when the operating points agree on EVERY shared parameter --
        # not just gm. The folded cascode is the calibration case: eight
        # NMOS with gm within 2% (same current) fused into one alias, but
        # gds differed 3.2x (different vds) and the junction caps up to 49x
        # (different drain bias), and the shared values cost 3.6 dB of DC
        # gain. Per-kind tolerances: gm 2% (the original criterion), other
        # conductances 25%, capacitances 50% -- true pairs on real silicon
        # show cap spreads up to ~15% (the ota5t flagship's cjd is 7%
        # apart), so 50% keeps them while splitting bias-plane strangers.
        try:
            prims = self._analyzer_ready().primitives
        except Exception:
            prims = []
        by_inst: dict[str, dict[str, float]] = {}
        for p in prims:
            if p.param and p.value is not None:
                by_inst.setdefault(p.inst, {})[p.param] = p.value

        # gm's 2% is the strict default (it kept the fd bench's input
        # pair from fusing with its CMFB pair). A MIRROR earns more: when
        # the set shares its gate net and V_GS and V_TH agree within
        # 1 mV (source-tied legs give exact equality), and the legs
        # carry the same current, the only gm difference left is
        # channel-length modulation, and its size is
        # predictable from the set's own operating point:
        # dgm/gm ~ dId/Id = gds*dVds/Id. The budget is 2% plus that
        # measured term, capped at 10% -- a tight-Vds mirror gets almost
        # no slack, a wide one gets what its physics justifies, and
        # gate-independent lookalikes never qualify.
        terms_by = {d.name: dict(d.terminals)
                    for d in self._run.flat.devices}

        def _op(name):
            try:
                return self.device_op(name) or {}
            except Exception:
                return {}

        def _gm_tol(members, cand):
            allm = list(members) + [cand]
            if len({terms_by.get(m, {}).get("g") for m in allm}) != 1:
                return 0.02
            ops = [_op(m) for m in allm]
            vgs = [o.get("vgs") for o in ops]
            vth = [o.get("vth") for o in ops]
            if any(v is None for v in vgs + vth):
                return 0.02
            if max(vgs) - min(vgs) > 1e-3 or max(vth) - min(vth) > 1e-3:
                return 0.02
            vds = [o.get("vds") for o in ops]
            gds = [o.get("gds") for o in ops]
            ids = [abs(o.get("ids") or 0.0) for o in ops]
            if any(v is None for v in vds + gds) or not all(ids):
                return 0.02
            dvds = max(abs(v) for v in vds) - min(abs(v) for v in vds)
            budget = 0.02 + dvds * (sum(gds) / len(gds))                 / (sum(ids) / len(ids))
            budget = min(budget, 0.10)
            # the currents must agree to within the same budget: a
            # ratioed or differently loaded leg is not this mirror
            if max(ids) / min(ids) - 1.0 > budget:
                return 0.02
            return budget

        def _tol(param, members=(), cand=None):
            if param == "gm":
                return _gm_tol(members, cand) if cand else 0.02
            if param.startswith("g"):
                return 0.25
            return 0.50

        # significance floor per instance and kind: a ratio test on a
        # parameter that is a few percent of the device's dominant one is
        # noise, not a mismatch -- the ota5t's true input pair differs 4.6x
        # on kbd, at 4% of the device's cgs, and physically it matters not
        # at all. Kinds: conductances (g*) against the largest g, caps
        # (c*/k*) against the largest cap.
        sig = _significance_floors(by_inst)

        def compatible(members, cand):
            """cand against the RUNNING MEAN of the subgroup so far --
            a fixed head made membership depend on netlist order: the
            fc cascode NM4 differed 2.8% in gm from head NM3 (out, at
            a 2% tolerance) but 0.9% from NM5; against the group mean
            it belongs. Genuinely different devices stay out (NM2's gm
            is 4x off any mean)."""
            pb = by_inst.get(cand)
            withop = [m for m in members if by_inst.get(m)]
            if not pb or not withop:
                return True                    # no OP data: keep old behavior
            params = set().union(*(by_inst[m].keys() for m in withop))
            for param in params:
                vals = [by_inst[m][param] for m in withop
                        if param in by_inst[m]]
                vb = pb.get(param)
                if not vals or vb is None or vb == 0:
                    continue
                va = sum(vals) / len(vals)
                if va == 0:
                    continue
                kind = "g" if param.startswith("g") else "c"
                floor = min([sig[m][kind] for m in withop]
                            + [sig[cand][kind]])
                if abs(va) < floor and abs(vb) < floor:
                    continue                   # both insignificant: skip
                r = abs(vb / va)
                r = max(r, 1.0 / r) if r > 0 else float("inf")
                if r - 1.0 > _tol(param, withop, cand):
                    return False
            return True

        def gm_of(name):
            return opv.get("gm_" + name.replace(".", "_"))

        # one more STRUCTURAL criterion: a matched set shares at least
        # one net. A true pair touches at gate, source or drain (the
        # input pair's common source, a mirror's common gate); two
        # same-sized devices in unrelated branches do not, and only the
        # bias plane distinguishes them. Ground and global nets do not
        # count -- every bulk ties to gnd!, which would connect
        # everything. Connectivity components via union-find.
        skip_nets = set(self.ground) |             set(getattr(self._run.flat, "global_nets", ()) or ())
        terms_of = {d.name: {n for n in d.terminals.values()
                             if n not in skip_nets}
                    for d in self._run.flat.devices}

        def _components(members):
            parent = {m: m for m in members}

            def find(x):
                while parent[x] != x:
                    parent[x] = parent[parent[x]]
                    x = parent[x]
                return x

            by_net: dict = {}
            for m in members:
                for n in terms_of.get(m, ()):
                    by_net.setdefault(n, []).append(m)
            for ms in by_net.values():
                for other in ms[1:]:
                    ra, rb = find(ms[0]), find(other)
                    if ra != rb:
                        parent[rb] = ra
            comps: dict = {}
            for m in members:
                comps.setdefault(find(m), []).append(m)
            return [c for c in comps.values()]

        refined: list[tuple[str, ...]] = []
        for k in order:
            for members in _components(groups[k]):
                if len(members) < 2:
                    continue
                self._refine_members(members, gm_of, compatible, refined)
        return refined

    @staticmethod
    def _refine_members(members, gm_of, compatible, refined):
        # greedy clustering against each subgroup's head, gm-sorted so
        # near-identical devices are adjacent
        members = sorted(members, key=lambda n: (gm_of(n) is None,
                                                 gm_of(n) or 0.0))
        remaining = list(members)
        while remaining:
            head = remaining.pop(0)
            sub = [head]
            still = []
            for cand in remaining:
                if compatible(sub, cand):
                    sub.append(cand)          # the mean now includes cand
                else:
                    still.append(cand)
            remaining = still
            if len(sub) >= 2:
                refined.append(tuple(sub))

    def name_bearer(self, group) -> str:
        """The member whose NAME labels the group's shared symbols: the
        one whose parameters shape the in->out response most (band
        sensitivity, the weighted policy's own numbers), so the formula
        reads g_m,NM5 for the cascode on the signal path rather than
        g_m,NM3 for its mirror twin. A user-chosen representative wins;
        ties and a missing context fall back to the group order."""
        rep = self._match_reps.get(frozenset(group))
        if rep is not None and rep in group:
            return rep
        w = self._sens_weights(None)
        if not w:
            return group[0]

        def score(m):
            key = m.replace(".", "_")
            return sum(v for n, v in w.items() if n.endswith("_" + key))
        best = max(group, key=score)
        return best if score(best) > 0 else group[0]

    def _build_analyzer(self, run):
        """The session's whole analyzer pipeline over ANY run of the
        same topology -- matches, matched-value policy, the applied
        reduction. Shared by _analyzer_ready (the bound run) and the
        per-operating-point rebuilds of suggestion_robustness. Returns
        (analyzer, pre-policy values) and mutates no session state."""
        an = run.analyzer(cap_model=self.cap_model,
                          mos_model=self.mos_model)
        for group in self._matches:
            # the name bearer first: analyzer.match names the
            # shared symbols after its first argument
            lead = self.name_bearer(group)
            an.match(lead, *[m for m in group if m != lead])
        # capture pre-policy values FIRST: conflict reports must compare
        # against reality, not against what the policy already wrote
        orig: dict = {}
        for p_ in an.primitives:
            if p_.param and p_.value is not None:
                orig.setdefault(p_.inst, {})[p_.param] = p_.value
        an.primitives = self._apply_match_values(an)
        if self._reduction is not None:
            # the reduction is session state, not analyzer state: any
            # rebuild (e.g. matches changed) re-applies it from its
            # recorded node set, so it cannot silently evaporate
            an.primitives = self._reduced_primitives(
                an, self._reduction["nodes"],
                self._reduction.get("removals", ()))
        if self._compensation is not None:
            # the applied compensation is session state too, re-applied
            # on every rebuild, after the reduction it was sized on
            an.primitives = _compensated_primitives(
                an.primitives, an.flat.ground, self._compensation)
        return an, orig

    def _analyzer_ready(self):
        if self._analyzer is None:
            self._analyzer, self._match_orig = \
                self._build_analyzer(self._run)
        return self._analyzer

    # --------------------------------------------------------------- planning
    def estimate(self, inp: str, out: str, keep=ALL, opened=None):
        """SolveEstimate for tf(inp, out, keep) — gate a solve on predicted
        cost; `opened` prices the circuit with that probe cut."""
        return self._analyzer_for(opened).estimate_solve_time(inp, out,
                                                              keep)

    def estimate_loop(self, probe: str, keep=()):
        """SolveEstimate for loop_gain(probe, keep): the Tian hybrid is
        one solve of four determinants of the probe system (det A, two
        cofactors and a second-order minor), where a transfer solves two
        (det A and one cofactor), so the estimate is one solve's with
        n_dets and seconds scaled by 2. The keep plan budgets the
        TRANSFER solve; this is what the same ticks cost at the
        probe."""
        import dataclasses

        from .analysis.loopgain import _probe_nodes

        an = self._analyzer_ready()
        system = an.system(probe)
        p, _q = _probe_nodes(system, probe)
        est = an.estimate_solve_time(probe, system.unknowns[p], keep)
        return dataclasses.replace(
            est, n_dets=est.n_dets * 2,
            seconds=(est.seconds * 2 if est.seconds is not None
                     else None))

    def estimate_z(self, spec, keep=()):
        """SolveEstimate for impedance_result(spec, keep): one solve on
        the probe-injected system. Raises for between-two-nets specs
        (two numerator solves, no single-probe system) -- callers fall
        back to the transfer estimate."""
        an2, probe, node = self._z_probe_analyzer(spec)
        return an2.estimate_solve_time(probe, node, keep)

    def _guard_loop_cost(self, probe, keep, max_seconds) -> None:
        """The loop-gain twin of _guard_cost: ticks budgeted for the
        transfer can cost ~2x at the probe (field report: a fast
        machine's auto plan froze the bench for minutes -- the plan
        gates tf(), nothing gated T). ALL on the expansion by minors is
        priced and gated like a hybrid; ALL whose plan the expansion
        declines is refused on grid size; a hybrid is gated only when
        a budget is given."""
        keep = norm_keep_list(keep)
        if max_seconds is None and not is_all(keep):
            return
        if not is_all(keep) and not keep:
            return                      # numeric: the fast path, never gated
        try:
            est = self.estimate_loop(probe, keep)
        except Exception:
            return                      # an estimate is a courtesy
        if is_all(keep):
            secs = _expansion_seconds(est)
            if secs is not None:
                if max_seconds is None or secs <= max_seconds:
                    return
                raise SolveTooLarge(
                    f"loop gain at {probe}, fully symbolic (keep=ALL): "
                    f"estimated {secs:.0f} s for the expansion by minors "
                    f"and the reading of its ~{est.terms:.3g} terms, over "
                    f"the {max_seconds:.0f} s budget.\nTick a keep set, "
                    f"keep=[] for a numeric T, or pass max_seconds=None "
                    f"to insist.")
            if est.grid_size <= _SYMBOLIC_GRID_LIMIT:
                return
            raise SolveTooLarge(
                f"loop gain at {probe}, fully symbolic (keep=ALL): "
                f"{len(est.kept_names)} symbols, symbol space "
                f"{est.grid_size:.3g}, and the expansion by minors "
                f"declines this matrix. The fraction-field determinant "
                f"left does not finish at this size.\n"
                f"Tick a keep set, or keep=[] for a numeric T.")
        if est.seconds is None or est.seconds <= max_seconds:
            return
        raise SolveTooLarge(
            f"loop gain at {probe}, keep={list(keep)}: estimated "
            f"{est.seconds:.0f} s for the Tian hybrid (four "
            f"determinants in one solve, grid {est.grid_size:,}), over "
            f"the {max_seconds:.0f} s budget.\nThe keep plan budgeted "
            f"the TRANSFER solve — T costs ~2x with the same ticks. "
            f"Untick symbols, solve numeric (no ticks), choose the "
            f"lowest order, or pass max_seconds=None to insist.")

    #: the most symbols a suggested keep set holds: the what-if bench
    #: hangs a slider on each kept symbol and takes twelve at most
    #: (gui/view/figures.whatif_fn). Time used to hold the suggestion
    #: below that; the expansion by minors does not.
    SUGGEST_MAX_KEEP = 12

    def suggest_keep(self, inp: str, out: str, budget_s: float,
                     probe: str | None = None, opened=None, ranking=None):
        """Largest band-ranked keep-set whose solve fits `budget_s` and
        whose answer the template and the what-if sliders can still
        take: at most SUGGEST_MAX_KEEP symbols and TEMPLATE_MAX_TERMS
        terms (KeepPlan). With `probe` the ticks are ranked on the
        transfer and priced as the loop gain at that probe, the solve a
        session opened on its stb probe runs first. `opened` ranks and
        prices the circuit with that probe cut, as the solve reads it.
        `ranking`, names or rank_keep rows, is the order to plan from:
        the keep table's own, under the designer's contract."""
        price = ((lambda keep: self.estimate_loop(probe, keep))
                 if probe else None)
        ranked = (None if ranking is None else
                  [r[0] if isinstance(r, (tuple, list)) else r
                   for r in ranking])
        return self._analyzer_for(opened).plan_keep(
            inp, out, budget_s, max_keep=self.SUGGEST_MAX_KEEP,
            max_terms=self.TEMPLATE_MAX_TERMS, price=price, ranked=ranked)

    def reactive_symbols(self) -> list[str]:
        """The symbols of the working model that are reactances: the ones
        a lowest-order solve chooses among, and keeps when ticked."""
        from .analysis.sensitivity import _reactive_symbols

        return sorted(_reactive_symbols(self._analyzer_ready()))

    # ------------------------------------------------------------------ solve
    def _input_net(self, inp: str) -> str | None:
        gnd = set(self._run.flat.ground)
        for d in self._run.flat.devices:
            if d.name == inp:
                p = d.terminals.get("p")
                n = d.terminals.get("n")
                if p is not None and p not in gnd:
                    return p
                if n is not None and n not in gnd:
                    return n
        return None

    def _reference(self, inp: str, out: str):
        """(h_ref, label) — the AC transfer v(out)/v(input net) from the same
        run, for overlay; (None, None) if unavailable."""
        try:
            in_net = self._input_net(inp)
            if in_net is None:
                return None, None
            ac = self._run.ac()
            h_ref = np.asarray(ac.wave(out)) / np.asarray(ac.wave(in_net))
            return np.asarray(ac.freq), (h_ref, f"AC sim  v({out})/v({in_net})")
        except Exception:
            return None, None

    # ------------------------------------------------------------------
    # The frozen GUI surface (engine-process plan E-A): everything the
    # GUI needs is a NAMED method here -- no reaching for the analyzer,
    # the run, or private helpers. These four promote what the benches
    # used to take raw; each stays a thin delegation so the behavior is
    # bit-identical to the poke it replaces.
    def ac_reference(self, inp: str, out: str):
        """The run's AC transfer for overlay: (freqs, (h, label)) or
        (None, None) when the run has no usable AC."""
        return self._reference(inp, out)

    def stb_curves(self):
        """The run's stb result (freq + loop_gain arrays) for overlay;
        raises like the underlying reader when the run has none."""
        return self._run.stb()

    def mode_loop(self, probe_a: str, probe_b: str):
        """The Modes bench's eigenloci report for two tagged probes."""
        return self._analyzer_ready().mode_loop(probe_a, probe_b)

    def probe_node_index(self, probe: str) -> dict:
        """Node-name -> index map of the probe's system (the Compensate
        bench derives the p/n mirror map from the names)."""
        return dict(self._analyzer_ready().system(probe).node_index)

    def loop_updater(self, probe: str, exclude=(), n_freqs: int = 300):
        """A LoopGainUpdater for instant previews, built on the SAME
        system the suggestion search ran on: `exclude` strips the
        instances the search was told to ignore, so a preview never
        stacks a suggestion on top of branches the search removed."""
        import numpy as np

        from .analysis.compensate import LoopGainUpdater
        from .engine.mna import build_mna

        an = self._analyzer_ready()
        drop = set(exclude)
        if drop:
            system = build_mna(
                [p for p in an.primitives if p.inst not in drop],
                an.flat.ground, probe, an._alias)
        else:
            system = an.system(probe)
        return LoopGainUpdater(system, probe,
                               np.geomspace(1.0, 1e10, n_freqs))

    def gft_suggested_ref(self, probe: str) -> str | None:
        """The GFT error reference the circuit suggests for `probe`: the
        control terminal of the transistor paired with the one the probe
        drives -- same device type, sharing its source or emitter off
        ground. For a follower with the probe in the feedback wire that
        is the error amplifier's other input. None when no such pair
        exists; the user then chooses."""
        devs = list(self._run.flat.devices)
        pr = next((d for d in devs if d.name == probe), None)
        if pr is None:
            return None
        sides = set(pr.terminals.values())
        gnd = set(self._run.flat.ground)
        for net in pr.terminals.values():
            for d in devs:
                for ck, sk in (("g", "s"), ("b", "e")):
                    if d.terminals.get(ck) != net:
                        continue
                    tail = d.terminals.get(sk)
                    if tail is None or tail in gnd:
                        continue
                    for o in devs:
                        other = o.terminals.get(ck)
                        if (o is not d and o.device_type == d.device_type
                                and o.terminals.get(sk) == tail
                                and other is not None
                                and other not in sides
                                and other not in gnd):
                            return other
        return None

    def gft_quartet(self, probe: str, inp: str, out: str, ref: str,
                    c: int, reduce_kw=None) -> dict:
        """The GFT bench's quartet payload (H, Hinf, loop, feedthrough
        over frequency, the exact-identity residual, and the reduced-
        model headline when reduce_kw asks for one). Moved here from
        the bench: it is analysis, and it touched the analyzer raw."""
        import dataclasses

        import numpy as np
        import sympy as sp

        from .analysis import nested_gft
        from .analysis.gft import _probe_indices
        from .engine.mna import S

        an = self._analyzer_ready()
        sys_in = an.system(inp)
        sys_pr = an.system(probe)
        # the reference on a probe terminal leaves the quartet undefined:
        # the null row V(ref) + c V(p) vanishes, or T divides by zero.
        # The GUI's first net was vout, which is the probe's own node on
        # a follower, and Solve failed with "Singular matrix"
        ip0, iq0, _ib0 = _probe_indices(sys_pr, probe)
        if nested_gft._node(sys_pr, ref) in (ip0, iq0):
            from .engine.mna import MnaError

            hint = self.gft_suggested_ref(probe)
            raise MnaError(
                f"GFT: the error reference {ref} is a terminal of the "
                f"probe {probe}; choose the node the loop compares the "
                f"fed-back signal with, the other input of the error "
                f"amplifier" + (f", here {hint}" if hint else ""))
        headline = None
        if reduce_kw is not None:
            from .analysis.criteria import make_criterion
            from .analysis.sensitivity import _reactive_symbols

            strat = reduce_kw.get("strategy")
            opts = dict(reduce_kw.get("strategy_opts") or {})
            lo = float(reduce_kw.get("fmin", 1e3))
            hi = float(reduce_kw.get("fmax", 1e7))
            tol_db = float(reduce_kw.get("tol_db", 0.5))
            red = an.dominant_reactances(inp, out, tol_db, lo, hi,
                                         strategy=strat,
                                         strategy_opts=opts)
            dropped = set(_reactive_symbols(an)) - set(red.selected)

            def _zero(sysm):
                vals = dict(sysm.values)
                for n in dropped:
                    if n in vals:
                        vals[n] = 0.0
                return dataclasses.replace(sysm, values=vals)

            sys_in = _zero(sys_in)
            sys_pr = _zero(sys_pr)
            crit = make_criterion(strategy=strat, strategy_opts=opts,
                                  eps=None, tol_db=tol_db)
            band_err = (float(red.errors_db[-1]) if red.errors_db
                        else float(red.baseline_db))
            headline = ("quartet of the REDUCED model: "
                        + (crit.headline(red, band_err, lo, hi)
                           if crit.name
                           else crit.headline(red, band_err, lo, hi,
                                              tol_db=tol_db)))
        A = nested_gft._exact_A(sys_pr)
        pr = _probe_indices(sys_pr, probe)
        err = (nested_gft._node(sys_pr, ref), int(c))
        io = nested_gft._node(sys_pr, out)
        fn_A = sp.lambdify(S, A, "numpy")
        z_in = np.asarray(sys_in.z, dtype=complex).ravel()
        z_pr = np.asarray(sys_pr.z, dtype=complex).ravel()
        freqs = np.geomspace(1.0, 1e10, 240)
        qs = [nested_gft._num_quartet(
                  np.asarray(fn_A(2j * np.pi * f), complex),
                  z_in, z_pr, io, pr, err) for f in freqs]
        pack = {k: np.array([q[k] for q in qs]) for k in qs[0]}
        worst = 0.0
        for sv in (2, 3):
            A0 = A.xreplace({S: sp.Rational(sv)})
            q = nested_gft._point_quartet(A0, sys_in.z, sys_pr.z,
                                          io, pr, err)
            r = nested_gft._residual_of(q)
            if r != 0:
                worst = max(worst, abs(float((r / q["H"]).evalf())))
        return {"freqs": freqs, "q": pack, "residual": worst,
                "probe": probe, "ref": ref, "c": c, "inp": inp,
                "out": out, "headline": headline}

    def set_alias(self, name: str, tex: str) -> None:
        """Set (or, with an empty string, remove) one LaTeX alias.
        The GUI used to poke the dict; a named mutation is required
        for the engine-process boundary (plan E-A)."""
        if tex:
            self.sym_aliases[name] = tex
        else:
            self.sym_aliases.pop(name, None)

    def set_aliases(self, mapping: dict, *, merge: bool = False) -> None:
        """Replace (or with merge=True, update) the whole alias store --
        the restore paths' bulk form of set_alias."""
        if merge:
            self.sym_aliases.update(mapping)
        else:
            self.sym_aliases = dict(mapping)

    @property
    def op_index(self) -> int:
        """The bound operating point's index (see set_op_point)."""
        return self._op_index

    def can_rank_z(self, spec) -> bool:
        """Whether the impedance target resolves to a ground-referenced
        port the Z ranking can serve -- the GUI's pre-resolve check
        before it falls back to the transfer ranking (and says so)."""
        try:
            self._z_probe_analyzer(spec)
            return True
        except Exception:                         # noqa: BLE001
            return False

    def observe_solve(self, predicted_s: float, actual_s: float,
                      key: str, eval_s: float | None = None,
                      recon_s: float | None = None) -> None:
        """Feed a finished solve into the persistent solve-time
        calibration -- HERE, where the estimates are priced (the GUI
        used to learn into its own process's copy, which an engine
        child never read)."""
        from .analysis import estimate as _e
        from .engine import interp
        ls = interp.LAST_SOLVE or {}
        if key == "direct":
            # the expansion by minors timed its own phases: each
            # constant of its model learns from its own measurement,
            # not from the wall clock against the estimate
            if not ls.get("observed"):    # Analyzer.tf may have learned it
                ls["observed"] = True
                from .analysis import direct_cost
                direct_cost.observe_direct(self.last_solve())
            return
        if not ls.get("observed"):        # Analyzer.tf may have learned it
            ls["observed"] = True
            # the pool startup is a per-process cost with its own term
            startup = float(ls.get("pool_startup_s") or 0.0)
            if startup > 0:
                _e.observe_pool_startup(startup)
            _e.observe(predicted_s, actual_s - startup,
                       parallel=(key != "serial"), key=key,
                       preload=getattr(self, "_last_preload", 0.0))
        if eval_s and recon_s:
            _e.observe_phases(eval_s, recon_s, key=key)

    def flush_calibration(self) -> None:
        """Forget the learned solve-time model IN THIS PROCESS (and the
        shared file). The GUI flushes its own copy separately; over the
        engine process this call is what reaches the child, where the
        estimates are priced."""
        from .analysis import estimate as _e
        _e.flush_calibration()

    def probe_backend(self) -> str | None:
        """The forced solve backend, None for auto (set_probe_backend)."""
        from .engine import interp
        return interp.PROBE_BACKEND

    def set_probe_backend(self, name: str | None) -> None:
        """Force (or with None, auto-select) the solve backend. The
        GUI used to write the engine module global directly -- which a
        separate engine process never sees; the session is the one
        place both residences share."""
        from .engine import interp
        interp.PROBE_BACKEND = name

    def last_solve(self) -> dict | None:
        """The S-D telemetry of the most recent solve (backend, wall
        time, fallback note) -- read HERE, not off the module global,
        for the same reason as set_probe_backend."""
        from .engine import interp
        return getattr(interp, "LAST_SOLVE", None)

    def call_prepared(self, method: str, args: tuple, kw: dict,
                      prep: dict | None = None, progress=None, note=None):
        """Run a Result-producing method and warm its display caches
        HERE -- in the engine process, before the pickle -- so the GUI
        process never pays the round_expr bill (plan E-D; measured 3 s
        at 1040 terms, tens of seconds on big hybrids). Non-Result
        returns pass through untouched; aliases come from THIS session,
        the authoritative store. The display module is matplotlib-fed
        but Qt-free, imported lazily so a child that never solves never
        loads it."""
        kw = dict(kw)
        if progress is not None:
            kw["progress"] = progress
        if note is not None:
            kw["note"] = note
        # the machine's load BEFORE our own pool saturates it: others'
        # work inflates the wall clock, and observe_solve must know a
        # miss was circumstantial (0.0 where unmeasurable -- Windows)
        try:
            self._last_preload = os.getloadavg()[0] / (os.cpu_count() or 1)
        except (AttributeError, OSError):
            self._last_preload = 0.0
        out = getattr(self, method)(*args, **kw)
        try:
            from .gui.view.simplify import prepare_display
            prep = dict(prep or {})
            prep["aliases"] = dict(self.sym_aliases)
            prepare_display(out, **prep)
        except Exception:                         # noqa: BLE001
            pass                                  # display prep is a bonus
        return out

    def session_snapshot(self) -> dict:
        """The read-only mirror the GUI's chatty paths will be served
        from once the engine lives in its own process (plan E-C): one
        plain-data dict, picklable, no sympy and no analyzer objects.
        Until then it is the frozen inventory of those paths."""
        devs = [dict(name=d.name, device_type=d.device_type,
                     terminals=dict(d.terminals))
                for d in self.devices]
        return {
            "cin_path": str(self.cin_path),
            "devices": devs,
            "ground": list(self.ground),
            "nets": list(self.nets),
            "sources": list(self.sources()),
            "input_ports": list(self.input_ports()),
            "output_nets": list(self.output_nets()),
            "probes": list(self.probes),
            "tagged_probes": list(self.tagged_probes),
            "ports": list(self.ports),
            "analyses": list(self.analyses()),
            "matches": [tuple(g) for g in self.matches],
            "match_value_policy": self.match_value_policy,
            "sym_aliases": dict(self.sym_aliases),
            "op_point_labels": list(self.op_point_labels),
            "op_points_n": len(self.op_points),
            "op_index": self._op_index,
            "cap_model": self.cap_model,
            "mos_model": self.mos_model,
            "ac_loop_gain": self.ac_loop_gain,
            "stb_probe": self.stb_probe(),
            "has_stb": bool(self.has_stb),
            "circuit_state": self.circuit_state,
            "reductions": list(self.reductions),
            "reduction_summary": self.reduction_summary(),
            "lumped_gmb": dict(self.lumped_gmb()),
        }

    def _tf_quantity(self, inp: str, out: str) -> str:
        """The transfer's quantity class from its port kinds: a current
        input makes the ratio dimensioned (v/i = transimpedance 'Z'),
        a current output the dual ('Y'); an impedance result is 'Z'
        outright. The display symbol and unit follow from this."""
        o = str(out or "")
        if o.startswith("Z"):
            return "Z"
        dt = next((d.device_type for d in self.devices if d.name == inp),
                  None)
        in_i = dt == "isource"
        out_i = o.startswith("I(")
        if in_i:
            return "AI" if out_i else "Z"
        return "Y" if out_i else "AV"

    def _assemble(self, tf, inp, out, keep, *, reference, fmin, fmax,
                  points) -> Result:
        """Package any TF-like (exact or simplified) into a Result."""
        freqs = np.logspace(math.log10(fmin), math.log10(fmax), points)
        # the factored read: float64 evaluation of a big assembled
        # rational cancels catastrophically where |H| is small against
        # its own terms; the minimal-root form is well conditioned
        # everywhere, and poles()/zeros() below pay for the roots anyway
        _ev = getattr(tf, "numeric_min", tf.numeric)
        h = np.asarray(_ev(freqs))
        dc = _numeric_dc(tf)
        dc_db = db(dc)
        poles = tf.poles()
        zeros = tf.zeros()

        warns: list[str] = []
        notes: list[str] = []
        ap = np.sort(np.abs(poles))
        if ap.size >= 2 and ap[0] > 0 and ap[1] / ap[0] < 10:
            notes.append(
                f"the two lowest poles are only {ap[1] / ap[0]:.1f}x "
                f"apart, so a single-pole hand model will not hold")
        if np.any(np.real(zeros) > 0):
            notes.append("a right-half-plane zero adds phase lag")

        h_ref = ref_label = None
        if reference:
            fr, packed = self._reference(inp, out)
            if packed is not None:
                # resample onto the sim grid so overlay/error are point-aligned
                freqs = np.asarray(fr, dtype=float)
                h = np.asarray(_ev(freqs))
                h_ref = np.asarray(packed[0])
                ref_label = packed[1]
            else:
                notes.append("no simulator AC curve for this transfer in "
                             "the run: the plot shows the model alone")

        return Result(
            # None records "fully symbolic" — distinct from [] (fully numeric).
            # Coercing both to [] destroyed that, so a Result could not say which
            # solve produced it, and the summary mislabelled every symbolic one.
            inp=inp, out=out,
            keep=norm_keep_list(keep),
            qty=self._tf_quantity(inp, out),
            dc_gain=dc, dc_gain_db=dc_db,
            # an impedance or admittance quotes its DC value whenever
            # it is flat there
            flat_gain=flat_gain_of(
                tf, fmin, fmax,
                dc_margin_db=(None if self._tf_quantity(inp, out)
                              in ("Z", "Y") else 20.0)),
            poles_hz=poles, zeros_hz=zeros, n_terms=_n_terms(tf),
            freqs=freqs, h=h, h_ref=h_ref, ref_label=ref_label,
            warnings=warns, notes=notes, tf=tf,
            circuit_state=self.circuit_state,
            loop_state=self._loop_state(),
            from_supply=self._is_supply(inp),
        )

    def _is_supply(self, inp) -> bool:
        try:
            return inp in self.supply_sources()
        except Exception:                             # noqa: BLE001
            return False

    def _key(self, tag: str, *parts) -> tuple:
        """ONE composition rule for the analysis cache keys: the tag,
        the caller's own discriminators, then ALWAYS the full shared
        configuration -- matches, circuit state, match policy. The
        sixteen hand-built tuples covered three different subsets of
        that configuration; all were safe only because every mutator
        clears the cache, but a key that looks partial reads as an
        oversight and invites one."""
        return (tag, *parts, tuple(self._matches), self.circuit_state,
                self._match_policy)

    def solve(self, inp: str, out: str, keep=ALL, *,
              reference: bool = True, fmin: float | None = None,
              fmax: float = 1e9,
              points: int = 400, max_seconds: float | None = None,
              progress=None, opened=None) -> Result:
        """Solve tf(inp, out, keep) and package a `Result`. Cached.

        opened: probes to cut for signals (Analyzer._open): with the stb
        probe in the feedback wire, the open-loop transfer on the closed
        loop's operating point. The result's loop_state says which.

        keep: ALL (the default) = fully symbolic, [] (or None, its
        alias) = fully numeric, [names] = hybrid.

        A keep=ALL solve runs on the expansion by minors, which is priced
        like a hybrid solve. Only when the expansion declines the matrix and
        the symbol space is large is it refused, budget or not: the
        fraction-field determinant left does not finish at that size.

        progress: optional callable(done, total) over grid points -- a hybrid
        solve's cost IS the grid, and its size is known up front, so this is real
        progress rather than a spinner. Only the interpolation path reports; a
        direct symbolic determinant has no interior to report from.

        max_seconds caps hybrid and priced fully symbolic solves, which are
        slow but finite. It defaults to None -- no cap -- because a long
        solve is often exactly what the user asked for: keeping all twelve
        conductances of a
        two-stage amplifier symbolic takes ~250 s and is the tool's headline
        result. Set it when a front end would rather not block.
        """
        # norm_keep, NOT `keep or ()`: ALL and [] are opposites and both used to
        # hash to (), so a numeric result could be served for a symbolic request.
        # fmin None: a decade under the lowest pole or zero, or 1 kHz
        key = self._key("solve", inp, out, norm_keep(keep),
                        None if fmin is None else float(fmin),
                        float(fmax), int(points),
                        bool(reference), self._opened_key(opened))
        if key not in self._cache:
            self._refuse_opened_input(inp, opened)
            self._guard_cost(inp, out, keep, max_seconds)
            H = self._analyzer_for(opened).tf(inp, out, keep=keep,
                                              progress=progress)
            # the simulator's AC curve is the closed loop's: no overlay
            lo = _auto_fmin(H) if fmin is None else fmin
            r = self._assemble(
                H, inp, out, keep, reference=reference and not opened,
                fmin=lo, fmax=fmax, points=points)
            r.loop_state = self._loop_state(opened)
            r.opened = opened or None
            self._cache[key] = r
        return self._cache[key]

    # ------------------------------------------------ the loop condition
    def loop_probes(self) -> list[str]:
        """The stb probes present in the working circuit: iprobe-tagged
        0 V sources, or the run's designated probe. With one in a
        feedback wire, every transfer and impedance is the closed loop's."""
        try:
            names = list(self.tagged_probes)
            stb = self.stb_probe()
            if stb and stb not in names:
                names.append(stb)
        except Exception:                             # noqa: BLE001
            return []
        an = self._analyzer_ready()
        present = {p.inst for p in an.primitives if p.kind == "vsrc"}
        return [n for n in names if n in present]

    def _loop_state(self, opened=None) -> str:
        """What a transfer or impedance result describes, in words: the
        closed loop through the probes, or the loop cut at the opened
        ones. Empty when the circuit has no probe. The usability study
        found every emulated user reading a correct closed-loop result,
        -6 dB for VIND to vout on the Miller stb bench, as an error."""
        if opened:
            names = [opened] if isinstance(opened, str) else list(opened)
            return (f"open loop: {', '.join(names)} cut for signals, its "
                    f"input side held at signal ground")
        probes = self.loop_probes()
        if probes:
            return f"closed loop through {', '.join(probes)}"
        return ""

    def _analyzer_for(self, opened=None):
        """The analyzer to solve on: the working one, or a copy with the
        named 0 V sources opened for signals (Analyzer._open), so every
        form -- exact, full order, lowest order -- solves the open loop on
        the closed loop's own operating point."""
        an = self._analyzer_ready()
        if not opened:
            return an
        import copy

        names = tuple(sorted([opened] if isinstance(opened, str)
                             else opened))
        memo = self.__dict__.setdefault("_opened_analyzers", {})
        hit = memo.get(names)
        if hit is not None and hit[0] is an:
            return hit[1]
        an2 = copy.copy(an)
        an2.primitives = an._open(list(names), None)
        an2._priced = None
        memo[names] = (an, an2)
        return an2

    @staticmethod
    def _opened_key(opened):
        if not opened:
            return ()
        return tuple(sorted([opened] if isinstance(opened, str)
                            else opened))

    @staticmethod
    def _refuse_opened_input(inp, opened):
        from .engine.mna import MnaError

        names = [opened] if isinstance(opened, str) else list(opened or ())
        if inp in names:
            raise MnaError(f"{inp!r} is the input of this solve and cannot "
                           f"be opened")

    @property
    def probes(self) -> list[str]:
        """Loop-gain probe candidates: ANY vsource branch is a valid Tian
        probe (Spectre's stb accepts any voltage source, not only an
        analogLib iprobe). iprobe-tagged instances come first -- they
        declare intent -- followed by every other vsource."""
        tagged, rest = [], []
        for d in self._run.flat.devices:
            if d.device_type != "vsource":
                continue
            if getattr(d, "meta", {}).get("cell") == "iprobe":
                tagged.append(d.name)
            else:
                rest.append(d.name)
        return tagged + rest

    @property
    def tagged_probes(self) -> list[str]:
        """iprobe-tagged vsources only — declared stb intent. The Tool
        dropdown filters the loop-analysis family on this, while `probes`
        keeps offering every vsource as a Tian candidate."""
        return [d.name for d in self._run.flat.devices
                if d.device_type == "vsource"
                and getattr(d, "meta", {}).get("cell") == "iprobe"]

    @property
    def ports(self) -> list[str]:
        """Impedance-port candidates: isources first (a 0 A isource is the
        parallel Thevenin port marker), then vsources (series ports --
        opened automatically by Analyzer.impedance)."""
        cur, volt = [], []
        for d in self._run.flat.devices:
            if d.device_type == "isource":
                cur.append(d.name)
            elif d.device_type == "vsource":
                volt.append(d.name)
        return cur + volt

    def analyses(self) -> list[str]:
        """What simulator truth the run carries (informative)."""
        try:
            return self._run.analyses()
        except Exception:
            return []

    def impedance_result(self, spec, keep=(), form: str = "exact", *,
                          tol_db: float = 0.5, mag_db: float = 1.0,
                          phase_deg: float = 5.0, strategy=None,
                          strategy_opts=None, fmin=None, fmax=None,
                          points: int = 400, max_elements=None,
                          progress=None, note=None, opened=None) -> Result:
        """Driving-point impedance packaged as a Result. `spec` is a
        port-marker instance name (isource = parallel port, vsource =
        series port), or a dict: {"node": n} for Z(n -> ground),
        {"node": n, "ref": m} for the impedance between two nets,
        {"seen_by": inst} for what a two-terminal element sees at its
        terminals -- the element removed, sources zeroed (Thevenin
        looking outward).

        `form` gives the tool the Transfer solve's three contracts:
        "exact" (default), "simplified" (full order: prune coefficient
        terms within mag_db/phase_deg over [fmin, fmax]), "lowest"
        (reduced order under the tolerance strategy). The lowest form
        works by injecting a unit probe isource at the port -- Z
        becomes an ordinary transfer function and the reactance
        pursuit, the collapse, the snap and the certificate run
        exactly as they do for the Transfer tool. It needs a
        ground-referenced port; between-two-nets specs offer exact
        and full order.

        When the run carries an xf result with a marker port's
        transfer, the exact form overlays it as the simulator truth;
        everything else plots the model alone (never a show-stopper).
        Cached."""
        from .engine.mna import MnaError

        spec, node, ref, disable, label, terms_of = self._resolve_z(spec)
        # the applied reduction rewired its grounded nets onto ground:
        # Z there is 0 by construction and the MNA row is gone -- say
        # so instead of 'node not found'
        red_nodes = set((self._reduction or {}).get("nodes") or ())
        involved = ([n for n in (node, ref) if n] if node is not None
                    else list(terms_of.get(spec.get("port"), {}).values()))
        hit = sorted(set(involved) & red_nodes)
        if hit:
            raise MnaError(
                f"impedance: {', '.join(hit)} is AC-grounded by the "
                f"applied reduction -- Z there is 0 by construction. "
                f"Untick the net in the Reduce bench and Apply, or "
                f"Revert, to measure it.")

        opts = dict(strategy_opts or {})
        key = self._key("impedance", tuple(sorted(spec.items())),
                        norm_keep(keep), form, tol_db, mag_db, phase_deg,
                        strategy, tuple(sorted(opts.items())), fmin, fmax,
                        self._opened_key(opened))
        if key in self._cache:
            return self._cache[key]
        # opened: the stb probe cut for signals, as for a transfer -- the
        # open-loop output impedance, where the closed loop's 5 ohm was
        # all the Impedance tool could give (usability rerun)
        an = self._analyzer_for(opened)
        lo = float(fmin) if fmin is not None else 1e3
        hi = float(fmax) if fmax is not None else             (1e7 if form == "lowest" else 1e9)
        if disable and all(p.inst != disable[0] for p in an.primitives):
            raise MnaError(
                f"impedance: {disable[0]} is not in the working "
                f"circuit (lumped or removed by the applied "
                f"reduction) -- Revert to look from its terminals.")
        if form == "lowest":
            r = self._impedance_lowest(
                spec, keep, an, node, ref, disable, label,
                tol_db=tol_db, mag_db=mag_db, phase_deg=phase_deg,
                strategy=strategy, opts=opts, fmin=lo, fmax=hi,
                points=points, max_elements=max_elements,
                progress=progress, note=note, opened=opened)
            r.loop_state = self._loop_state(opened)
            self._cache[key] = r
            return r
        # the progress callback reaches the solver: without it every
        # impedance solve filed its whole life under 'preparing' and
        # the live estimate had nothing to refine from (field report:
        # 11 s promised, 91.6 s delivered, no phase to blame)
        if "port" in spec:
            tf = an.impedance(port=spec["port"], keep=keep,
                              progress=progress)
        else:
            tf = an.impedance(node=node, ref=ref, keep=keep,
                              disable=disable, progress=progress)
        if form == "simplified":
            H = tf
            tf = H.simplify(mag_tol_db=mag_db, phase_tol_deg=phase_deg,
                            fmin=lo, fmax=hi)
        r = self._assemble(tf, spec.get("port") or node, label, keep,
                           reference=False,
                           fmin=(lo if form == "simplified"
                                 else _auto_fmin(tf)),
                           fmax=(hi if form == "simplified" else 1e9),
                           points=points)
        if form == "simplified":
            r.simplified = True
            r.mag_err_db = float(tf.achieved_mag_err_db)
            r.phase_err_deg = float(tf.achieved_phase_err_deg)
            r.n_terms_full = _n_terms(H)
            r.band_fmin, r.band_fmax = lo, hi
            # a simplified Z is judged against the exact one: the
            # reference curve IS the exact solution, on this grid
            try:
                full = self.impedance_result(dict(spec), keep=(),
                                             opened=opened)
                r.h_ref = np.asarray(getattr(full.tf, "numeric_min",
                                             full.tf.numeric)(r.freqs))
                r.ref_label = "exact Z"
            except Exception:                     # noqa: BLE001
                pass
        r.loop_state = self._loop_state(opened)
        if "port" in spec and form == "exact" and not opened:
            # the xf curve is the closed loop's: none for an opened one
            port = spec["port"]
            try:
                import warnings as _w

                with _w.catch_warnings():
                    _w.simplefilter("ignore")
                    xf = self._run.xf()
                if port in xf.transfers:
                    r.freqs = np.asarray(xf.freq, dtype=float)
                    r.h = np.asarray(getattr(tf, "numeric_min",
                                             tf.numeric)(r.freqs))
                    r.h_ref = np.asarray(xf.tf(port))
                    r.ref_label = f"xf sim  Z via {port}"
            except Exception:
                pass                  # no xf truth in this run -- fine
        self._cache[key] = r
        return r

    def _resolve_z(self, spec):
        """One resolution for every Z consumer -- the solve, the
        pursuit, the ranking: (spec, node, ref, disable, label,
        terms_of). A marker port resolves node/ref lazily (the
        analyzer owns _port_nets); node stays None for it here."""
        from .engine.mna import MnaError

        if isinstance(spec, str):
            spec = {"port": spec}
        # AC ground, not DC ground: in the zeroed small-signal system
        # every net held to ground through ideal vsources (the vdd!
        # rail) IS ground, so an element or ref on the rail makes a
        # ground-referenced port (field case: 'Z seen by I0', an
        # isource from vdd! into a bias node, refused to rank and the
        # keep table silently showed a transfer ranking instead). A
        # seen_by vsource is excluded from the walk -- removing it is
        # the point, it must not earth its own nets.
        try:
            gnd = self._analyzer_ready()._ac_ground_nets(
                exclude=spec.get("seen_by"))
        except Exception:                        # noqa: BLE001
            gnd = set(self.ground)
        gnd |= {"0"}
        terms_of = {d.name: dict(d.terminals)
                    for d in self._run.flat.devices}
        disable: tuple = ()
        node = ref = None
        if "seen_by" in spec:
            inst = spec["seen_by"]
            terms = terms_of.get(inst)
            if terms is None:
                raise MnaError(f"impedance: unknown instance {inst!r}")
            nets = list(dict.fromkeys(terms.values()))
            if len(nets) != 2:
                raise MnaError(f"impedance: {inst} is not a two-terminal "
                               f"element")
            a, b = nets
            if a in gnd:
                a, b = b, a
            if a in gnd:
                raise MnaError(f"impedance: both terminals of {inst} "
                               f"are ground")
            node, ref = a, (None if b in gnd else b)
            disable = (inst,)
            label = f"Z seen by {inst}"
        elif "node" in spec:
            node = spec["node"]
            ref = spec.get("ref") or None
            if ref in gnd:
                ref = None
            if node in gnd:
                raise MnaError("impedance: the node is ground")
            label = f"Z({node})" if ref is None else f"Z({node}, {ref})"
        else:
            label = f"Z({spec['port']})"
        return spec, node, ref, disable, label, terms_of

    def _z_probe_analyzer(self, spec, an=None):
        """(an2, probe, node): the working analyzer with a unit probe
        isource at the spec's port -- the ground-referenced form the
        single-node Z machinery (pursuit, ranking) shares. Raises for
        between-two-nets specs."""
        import copy

        from .engine.mna import MnaError
        from .engine.primitives import Primitive

        an = an if an is not None else self._analyzer_ready()
        spec, node, ref, disable, _label, _t = self._resolve_z(spec)
        if "port" in spec:
            node, ref, series = an._port_nets(spec["port"])
            disable = (spec["port"],) if series else ()
        if node is None or ref is not None:
            raise MnaError(
                "impedance: this needs a ground-referenced port -- "
                "between-two-nets impedance offers Exact and "
                "Simplified · full order.")
        off = set(disable)
        probe = "ZPROBE"
        prims = [p for p in an.primitives if p.inst not in off]
        prims.append(Primitive(inst=probe, param="", kind="isrc",
                               nodes=(an.flat.ground[0], node)))
        an2 = copy.copy(an)
        an2.primitives = prims
        return an2, probe, node

    def rank_symbols_z(self, spec, *, metric: str = "complex",
                       fmin: float | None = None,
                       fmax: float | None = None, opened=None):
        """Band-sensitivity ranking for an IMPEDANCE response: the
        keep table's contributors must be Z's, not the transfer's --
        Z at a bias node is shaped by a different set than the
        VIND->vout path (field report: the ranking led with the
        transfer's gm while Z(net3) was built on another device).
        Same probe injection as the lowest-order solve; same list
        shape as rank_symbols. `opened` ranks the opened loop the solve
        reads: ranked on the closed loop, the open-loop Z0's gds were
        not among the automatic ticks and its devices went unnamed
        (usability rerun)."""
        an2, probe, node = self._z_probe_analyzer(
            spec, self._analyzer_for(opened) if opened else None)
        bs = an2.band_sensitivities(probe, node, metric=metric,
                                    fmin=fmin, fmax=fmax)
        return [(name, float(score), float(bs.peak_frequency(name)))
                for name, score in bs.rank(fmin, fmax)]

    def _impedance_lowest(self, spec, keep, an, node, ref, disable,
                          label, *, tol_db, mag_db, phase_deg, strategy,
                          opts, fmin, fmax, points, max_elements,
                          progress, note, opened=None) -> Result:
        """Lowest-order Z: a unit probe isource at the port makes Z an
        ordinary transfer function -- the same MNA system, the same
        z-vector impedance() builds -- so the reactance pursuit, the
        coefficient collapse, the snap and the order certificate run
        exactly as for the Transfer tool. Ground-referenced ports
        only: the pursuit reads one output node."""

        from .analysis.criteria import make_criterion

        an2, probe, node = self._z_probe_analyzer(spec, an)
        opts = dict(opts)
        share = opts.pop("simplify_share", None)

        crit = make_criterion(strategy=strategy, strategy_opts=opts,
                              eps=None, tol_db=tol_db)
        if max_elements is not None and crit.cap is not None:
            crit.cap = max_elements
        if crit.name:
            mag_db, phase_deg = crit.collapse_budgets()
        H, red = an2.reduced_tf(probe, node, keep, tol_db=tol_db,
                                fmin=fmin, fmax=fmax,
                                max_elements=max_elements,
                                phase_tol_deg=phase_deg,
                                strategy=strategy, strategy_opts=opts,
                                progress=progress, note=note)
        from .phases import SIMPLIFYING, announce

        announce(note, SIMPLIFYING)
        Hs, simp = _simplify_on_budget(H, crit, red, mag_db, phase_deg,
                                       fmin, fmax, share)
        full = self.impedance_result(dict(spec), keep=(), opened=opened)
        Hs, snap_k, snap_err, band_err, red_err = _snap_on_band(
            Hs, crit, red, lambda: full)
        r = self._assemble(Hs, probe, label, keep, reference=False,
                           fmin=fmin, fmax=fmax, points=points)
        # the reference curve IS the exact solution, on this grid --
        # the reduced model is read against the truth it approximates
        try:
            r.h_ref = np.asarray(getattr(full.tf, "numeric_min",
                                         full.tf.numeric)(r.freqs))
            r.ref_label = "exact Z"
        except Exception:                         # noqa: BLE001
            pass
        r.snap_factor = float(snap_k)
        r.simplified = True
        r.reduced_order = True
        r.reactances_kept = _reactances_kept(red)
        score, s_unit, mag_err = crit.score_fields(
            band_err, _fallback_db(crit, Hs, red,
                                   float(Hs.achieved_mag_err_db),
                                   lambda: full))
        if score is not None:
            r.band_score, r.band_score_unit = score, s_unit
        r.mag_err_db = float(mag_err)
        r.phase_err_deg = float(Hs.achieved_phase_err_deg)
        r.n_terms_full = _n_terms(H)
        r.band_fmin, r.band_fmax = float(fmin), float(fmax)
        if getattr(crit, "name", "") == "stability":
            r.warnings.append(STABILITY_NO_LOOP.format(
                what="an impedance is not a loop gain"))
        if strategy is not None:
            r.strategy = strategy
        r.enforced_fmin, r.enforced_fmax = float(fmin), float(fmax)
        r.warnings.insert(0, crit.headline(red, band_err, fmin, fmax,
                                           tol_db=tol_db)
                          if not crit.name
                          else crit.headline(red, band_err, fmin, fmax))
        det = crit.details(red, band_err, fmin, fmax) if crit.name else []
        try:
            from .analysis.certificate import order_certificate as _cert

            cert = _cert(full.freqs, full.h, fmin, fmax,
                         poles_hz=full.poles_hz, zeros_hz=full.zeros_hz)
            det += self._certificate_details(
                r, None, None, fmin, fmax, crit.eps_equivalent(),
                len(red.kept), cert=cert, cap=crit.cap)
        except Exception:                             # noqa: BLE001
            pass                        # advisory, never a show-stopper
        if snap_err is not None:
            det.append(
                f"coefficient snap: the DC gain's leading numeral "
                f"{snap_k:.4g} (a collapsed ratio of unkept parameters "
                f"on the path) divided out -- a uniform {snap_err:.3g} "
                f"dB shift, measured within the budget against the full "
                f"response")
        r.details = det
        _note_displayed(r, crit, red, band_err, red_err, simp)
        return r

    def stb_probe(self) -> str | None:
        """The run's DESIGNATED stb probe (CIN name), when discoverable
        from the psfascii header or the run's netlist. None otherwise."""
        try:
            return self._run.stb_probe()
        except Exception:
            return None

    @property
    def has_stb(self) -> bool:
        """Whether the run carries Spectre stb results — the simulator
        ground truth the loop-analysis benches are gated on."""
        if self._has_stb is None:
            try:
                self._run.stb()
                self._has_stb = True
            except Exception:
                self._has_stb = False
        return self._has_stb

    def declare_ac_loop_gain(self, out_net: str | None):
        """The user's EXPLICIT statement that the run's AC data is a
        return-ratio capture: v(out_net)/v(input) is then the loop-gain
        reference, margins in the stb convention computed from it. None
        withdraws the declaration. This is the only way the loop benches
        open without stb results — a reconstructed loop gain is never
        shown without simulator ground truth to check it against."""
        if out_net != self.ac_loop_gain:
            self._cache.clear()      # cached overlays describe the other truth
        self.ac_loop_gain = out_net

    def loop_reference(self):
        """The run's loop-gain ground truth ALONE: (freqs, T, label,
        margins) from stb results, else from the declared-AC curve,
        else None. margins carries pm_deg/pm_freq_hz/gm_db/gm_freq_hz
        for the plot annotation, extracted from the curve itself. The
        loop benches' first light: simulator truth needs no model
        solve."""
        fr, h, _m, label = self._stb_reference(None)
        if fr is None:
            return None
        from .analysis.sensitivity import loop_margins

        from .analysis.loophealth import loop_readout

        pm, f1, gm, f2 = loop_margins(fr, h)
        # a curve alone: the peak and the crossing count, no certificate
        ro = loop_readout(fr, h, margins=(pm, f1, gm, f2))
        margins = types.SimpleNamespace(pm_deg=pm, pm_freq_hz=f1,
                                        gm_db=gm, gm_freq_hz=f2,
                                        peak_db=ro.peak_db,
                                        peak_freq_hz=ro.f_peak_hz,
                                        unity_crossings=ro.unity_crossings,
                                        warnings=ro.warnings)
        return fr, h, label, margins

    def _stb_reference(self, points_freqs):
        """(freqs, loopGain, margins, label) from the run's stb results,
        else from the DECLARED return-ratio AC data, else (None,)*4."""
        try:
            stb = self._run.stb()
            return (np.asarray(stb.freq, dtype=float),
                    np.asarray(stb.loop_gain),
                    stb, "Spectre stb loopGain")
        except Exception:
            pass
        if self.ac_loop_gain:
            try:
                fr, packed = self._reference(self.suggested_input(),
                                             self.ac_loop_gain)
                if packed is not None:
                    h = np.asarray(packed[0])
                    fr = np.asarray(fr, dtype=float)
                    from .analysis.sensitivity import loop_margins

                    pm, _f1, gm, _f2 = loop_margins(fr, h)
                    obj = types.SimpleNamespace(phase_margin_deg=pm,
                                                gain_margin_db=gm)
                    return (fr, h, obj,
                            f"AC declared as T  v({self.ac_loop_gain})")
            except Exception:
                pass
        return None, None, None, None

    def stability_boundary(self, result, symbol: str, *, span: float = 10.0,
                           n_grid: int = 41):
        """Where the closed loop of a solved loop-gain `result` changes
        verdict as the kept `symbol` moves from its value / span to its
        value x span (analysis/hurwitz.stability_boundary)."""
        from .analysis.hurwitz import stability_boundary

        T = getattr(result, "tf", None)
        if T is None or getattr(result, "qty", None) != "T":
            raise ValueError("the boundary needs a solved loop gain")
        name = _tf_symbol(T, symbol)
        if name is None:
            raise ValueError(f"{symbol} is not kept in this solve; tick it "
                             f"and solve the loop gain again")
        v = abs(float(T.values[name]))
        if not v:
            raise ValueError(f"{symbol} is zero at the operating point")
        return stability_boundary(T, name, v / span, v * span,
                                  n_grid=n_grid)

    def loop_gain(self, probe: str, keep=(), *, reference: bool = True,
                  fmin: float = 1.0, fmax: float = 1e10,
                  points: int = 600, form: str = "exact",
                  tol_db: float = 0.5, mag_db: float = 1.0,
                  phase_deg: float = 5.0, strategy=None,
                  strategy_opts=None, band_fmin=None, band_fmax=None,
                  max_elements=None, note=None,
                  max_seconds: float | None = None,
                  progress=None) -> Result:
        """Tian loop gain at `probe` packaged as a Result: Bode of T with
        the run's Spectre stb overlay when available, phase/gain margins in
        the stb convention, and stability advisories. Cached.

        `form` climbs the same ladder as the Transfer tool: "exact"
        (default), "simplified" (full order: prune T's coefficient
        terms within mag_db/phase_deg over [band_fmin, band_fmax]),
        "lowest" (reduced order under the tolerance strategy; the
        stability strategy gates on the margins themselves). Margins
        and advisories are then those of the simplified T -- the
        honest readout of the form on screen.

        The exact numeric loop gain reads PM, GM and the crossings from
        the margin ledger's cached decomposition, so the Margins bench
        shows the same numbers; every other form interpolates them on a
        4001-point grid. The Result's details say which read it carries.

        The default band starts at 1 Hz so the +180-deg DC phase reference
        unwraps correctly even for sub-kHz dominant poles."""
        opts = dict(strategy_opts or {})
        key = self._key("loopgain", probe, norm_keep(keep),
                        float(fmin), float(fmax), int(points),
                        self.ac_loop_gain, form, tol_db, mag_db,
                        phase_deg, strategy,
                        tuple(sorted(opts.items())),
                        band_fmin, band_fmax)
        if key in self._cache:
            return self._cache[key]
        # the exact and simplified forms are gated on the estimate of
        # the full model's solve. The lowest order is not: it keeps the
        # ticked symbols but zeroes most reactances before it solves,
        # and the estimate, priced on the full model, has no way to see
        # the s-degree that leaves (field report: 411 s refused, 8.5 s
        # run, 9 kept). Its solve still stops at the memory budget.
        if form != "lowest":
            self._guard_loop_cost(probe, keep, max_seconds)

        lo = float(band_fmin) if band_fmin is not None else 1e3
        hi = float(band_fmax) if band_fmax is not None else 1e7
        red = crit = None
        n_terms_full = None
        simp = None
        # the margin ledger's decomposition, which serves the margins
        # of the exact numeric loop gain; see _ledger_decomposition
        led = led_err = None
        if form == "lowest":
            from .analysis.criteria import make_criterion
            from .analysis.loopgain import reduced_loop_gain

            opts = dict(opts)
            share = opts.pop("simplify_share", None)

            crit = make_criterion(strategy=strategy, strategy_opts=opts,
                                  eps=None, tol_db=tol_db)
            if max_elements is not None and crit.cap is not None:
                crit.cap = max_elements
            cmag, cph = (crit.collapse_budgets() if crit.name
                         else (mag_db, phase_deg))
            T, red = reduced_loop_gain(self._analyzer_ready(), probe,
                                       keep=keep, tol_db=tol_db,
                                       fmin=lo, fmax=hi,
                                       max_elements=max_elements,
                                       phase_tol_deg=cph,
                                       strategy=strategy,
                                       strategy_opts=opts,
                                       progress=progress, note=note)
            from .phases import SIMPLIFYING, announce

            announce(note, SIMPLIFYING)
            n_terms_full = _n_terms(T)
            T, simp = _simplify_on_budget(T, crit, red, cmag, cph, lo, hi,
                                          share)
        else:
            an = self._analyzer_ready()
            if not is_all(keep) and not norm_keep_list(keep):
                # the numeric T is the margin ledger's T0: share it
                # through the tearing cache, so the stability
                # certificate cached on it is rooted once for both
                from .analysis.tearing import _fingerprint

                fp = _fingerprint(an.primitives, an.flat.ground)
                T = self._numeric_T0(an, probe, fp=fp, progress=progress,
                                     note=note)
                if form == "exact":
                    try:
                        led = self._ledger_decomposition(an, probe, fp=fp)
                    except Exception as exc:         # noqa: BLE001
                        led_err = exc
            else:
                T = an.loop_gain(probe, keep=keep, progress=progress,
                                 note=note)
            if form == "simplified":
                from .phases import SIMPLIFYING, announce

                announce(note, SIMPLIFYING)
                H0 = T
                n_terms_full = _n_terms(H0)
                T = T.simplify(mag_tol_db=mag_db, phase_tol_deg=phase_deg,
                               fmin=lo, fmax=hi)
        freqs = np.logspace(math.log10(fmin), math.log10(fmax), points)
        h_ref = ref_label = None
        stb_obj = None
        if reference:
            fr, lg, stb_obj, ref_label = self._stb_reference(freqs)
            if fr is not None:
                freqs = fr                     # point-aligned overlay
                h_ref = lg
        # factored read: the loop gain is exactly where float64
        # evaluation dies -- |T| crosses 0 dB by design, and beyond
        # the crossing the assembled expression cancels to noise
        # (folded cascode: up to 25 dB / 179 deg of error)
        _ev = getattr(T, "numeric_min", T.numeric)
        h = np.asarray(_ev(freqs))

        # margins from the model on a dense grid of its own -- the display /
        # overlay grid (e.g. a 20-per-decade stb sweep) is too coarse to place
        # the crossing frequencies accurately
        fd = np.logspace(math.log10(fmin), math.log10(fmax), 4001)
        from .analysis.sensitivity import loop_margins

        h_fd = np.asarray(_ev(fd))
        cert = None
        if led is not None:
            # one set of margins with the Margins bench: the ledger's
            # crossings, refined by bisection on its root-sum
            # reconstruction, where the grid would interpolate linearly
            pm, fpm, gm, fgm = (led.pm_deg, led.f_unity_hz, led.gm_db,
                                led.f_180_hz)
            cert = led.stability
            margin_src = ("margins read from the pole and zero shares "
                          "that Explain the margins shows, the crossings "
                          "refined by bisection; the Margins bench shows "
                          "the same values")
        else:
            pm, fpm, gm, fgm = loop_margins(fd, h_fd)
            why = ("Explain the margins could not read this loop gain "
                   f"({led_err}); " if led_err is not None else
                   "Explain the margins reads only the exact numeric "
                   "loop gain; ")
            margin_src = (f"margins read on a grid: {why}the crossings are "
                          f"interpolated linearly on {len(fd)} points of T "
                          f"from {eng(fmin, 'Hz')} to {eng(fmax, 'Hz')}")
        from .analysis.loophealth import loop_readout

        ro = loop_readout(fd, h_fd, tf=T, certificate=cert,
                          margins=(pm, fpm, gm, fgm))
        from .analysis.loophealth import margin_warnings

        warns: list[str] = margin_warnings(pm, ro.verdict) + ro.warnings
        if reference and h_ref is None:
            warns.append("no stb reference in this run (model only)")
        comp_note = None
        if stb_obj is not None and pm is not None and \
                stb_obj.phase_margin_deg is not None:
            dpm = pm - stb_obj.phase_margin_deg
            if self._compensation is not None:
                # the run's stb is the amplifier before the applied
                # compensation: a different PM is the compensation's
                # effect, not a model error (usability rerun: "model PM
                # deviates from Spectre stb by +10.27 deg" after Apply)
                comp_note = (
                    f"the Spectre stb curve is the amplifier before the "
                    f"applied compensation, PM "
                    f"{stb_obj.phase_margin_deg:.1f}°; the compensated "
                    f"model reads {pm:.1f}°, {dpm:+.1f}°")
                if ref_label:
                    ref_label = f"{ref_label}, before the compensation"
            elif abs(dpm) > 1.0:
                warns.append(f"model PM deviates from Spectre stb by "
                             f"{dpm:+.2f} deg")

        dc = _numeric_dc(T)
        dc_db = db(dc)
        r = Result(
            inp=probe, out=f"T@{probe}",
            keep=norm_keep_list(keep),
            qty="T",
            dc_gain=dc, dc_gain_db=dc_db,
            flat_gain=flat_gain_of(T, float(freqs[0]), float(freqs[-1])),
            poles_hz=T.poles(), zeros_hz=T.zeros(), n_terms=_n_terms(T),
            freqs=freqs, h=h, h_ref=h_ref, ref_label=ref_label,
            warnings=warns, tf=T,
            pm_deg=pm, pm_freq_hz=fpm, gm_db=gm, gm_freq_hz=fgm,
            peak_db=ro.peak_db, peak_freq_hz=ro.f_peak_hz,
            unity_crossings=ro.unity_crossings, gbw_hz=ro.gbw_hz,
            crossover_shift=ro.crossover_shift,
            stability_verdict=ro.verdict, margin_line=ro.margin_line(),
        )
        from .phases import STABILITY, announce

        announce(note, STABILITY)
        r.hurwitz, r.hurwitz_note = _hurwitz_for(T)
        if form != "exact":
            r.simplified = True
            r.mag_err_db = float(T.achieved_mag_err_db)
            r.phase_err_deg = float(T.achieved_phase_err_deg)
            r.n_terms_full = n_terms_full
            r.band_fmin, r.band_fmax = lo, hi
        if red is not None:
            r.reduced_order = True
            r.reactances_kept = _reactances_kept(red)
            r.zeroed = tuple(red.zeroed)
            red_err = _reduction_err(red)
            got = _displayed_err(T, crit, red)
            band_err = red_err if got is None else got
            score, s_unit, mag_err = crit.score_fields(
                band_err, _fallback_db(crit, T, red,
                                       float(T.achieved_mag_err_db)))
            if score is not None:
                r.band_score, r.band_score_unit = score, s_unit
            r.mag_err_db = float(mag_err)
            if strategy is not None:
                r.strategy = strategy
            r.enforced_fmin, r.enforced_fmax = lo, hi
            r.warnings.insert(
                0, crit.headline(red, band_err, lo, hi) if crit.name
                else crit.headline(red, band_err, lo, hi, tol_db=tol_db))
            if crit.name:
                r.details = crit.details(red, band_err, lo, hi)
            _note_displayed(r, crit, red, band_err, red_err, simp)
        r.details.append(margin_src)
        if comp_note:
            r.details.append(comp_note)
        self._cache[key] = r
        return r

    def assess_probe(self, probe: str, **kw):
        """Grade a designated stb probe (docs/loopgain-plan.md Sec. 9):
        margins-vs-closed-loop-pole consistency plus a per-device
        visibility scan naming loop dynamics the probe cannot see (e.g.
        the CMFB loop seen from a DM probe). Returns a ProbeReport whose
        .verdict() is the one-line summary. Cached."""
        key = self._key("adequacy", probe)
        if not kw and key in self._cache:
            return self._cache[key]
        report = self._analyzer_ready().assess_probe(probe, **kw)
        if not kw:                       # kw (grids, eps) may be unhashable
            self._cache[key] = report
        return report

    def template_form(self, inp: str, out: str, keep=ALL, *,
                      budget: float = 0.05):
        """The solved TF in the standard multistage form designers read:
        A0, GBW, and one short formula per pole/zero with the root
        displacement it accepted (analysis/template.py). Cached."""
        key = self._key("template", inp, out, norm_keep(keep), budget)
        if key in self._cache:
            return self._cache[key]
        from .analysis.template import template_form as _tpl

        tpl = _tpl(self.solve(inp, out, keep).tf, budget=budget)
        self._cache[key] = tpl
        return tpl

    #: attach_template skips TFs above this many monomials: the per-root
    #: formula pruning walks additive terms, and a fully symbolic solve of a
    #: real circuit has far too many for that walk to finish interactively
    TEMPLATE_MAX_TERMS = 1000

    def _balun_notes(self, inp: str) -> dict:
        """{numeral: origin} for the factors an ideal balun puts in a
        formula: driven by the input source on its difference port, it
        sets each output to half the input, so a gain from that source
        carries a 0.5 (or a 2) that no element of the amplifier owns.
        A student and a lecturer took "GBW ~ 0.5*gm1/Cc" against the
        textbook gm1/Cc for an error (usability rerun)."""
        if not inp:
            return {}
        try:
            prims = self._analyzer_ready().primitives
            src = next((p for p in prims if p.inst == inp
                        and p.kind in ("vsrc", "isrc")), None)
            if src is None:
                return {}
            for p in prims:
                if p.kind == "balun" and p.nodes[0] in src.nodes \
                        and p.nodes[0] not in set(self.ground) | {"0"}:
                    # an output wired to nothing else drives nothing:
                    # on the Miller bench n is a dangling net1, so only
                    # vin_p carries the half
                    used = {n for q in prims if q is not p
                            for n in q.nodes}
                    outs = [n for n in p.nodes[2:] if n in used]
                    if not outs:
                        continue
                    on = (outs[0] if len(outs) == 1
                          else f"each of {outs[0]} and {outs[1]}")
                    why = (f"from the ideal balun {p.inst}, which puts "
                           f"half of {inp} on {on}")
                    return {0.5: why, 2.0: why}
        except Exception:                             # noqa: BLE001
            pass
        return {}

    def attach_template(self, result, note=None):
        """Fill result.template_text with the designer-form summary — A0,
        GBW, one formula per pole/zero — computed from the result's OWN tf,
        so a simplified or reduced result templates its pruned form, not the
        exact one it came from. Returns the result either way: the template
        is a bonus, never a reason for a solve to fail.

        `note` hears the stage's name: on the Miller stb bench with ten
        kept symbols the form takes 13 s after a 1 s solve, and the
        progress bar called that time "reconstructing"."""
        if result.tf is None or result.template_text is not None:
            return result
        if result.n_terms > self.TEMPLATE_MAX_TERMS:
            return result
        from .analysis.template import factored_form as _fac
        from .analysis.template import template_form as _tpl
        from .phases import DESIGNER_FORM, announce

        announce(note, DESIGNER_FORM)

        try:
            form = _tpl(result.tf)
            # A0's unit, so its numerals get theirs (dimensions.py)
            from . import dimensions as _dim

            form.dc_unit = {"AV": _dim.PURE, "AI": _dim.PURE,
                            "Z": _dim.OHM, "Y": _dim.SIEMENS}.get(
                getattr(result, "qty", None))
            form.pure_notes = self._balun_notes(getattr(result, "inp", ""))
            # a lowest-order form over its allowed error: its GBW moved
            # 833 -> 867 MHz on the 5T OTA with only the strip saying
            # the form missed (usability rerun)
            form.over_budget = bool(
                getattr(result, "reduced_order", False)
                and getattr(result, "band_score_unit", "") == "x budget"
                and (getattr(result, "band_score", None) or 0.0) > 1.0)
            text = form.describe()
        except Exception:
            return result
        try:
            result.formula_note = _formula_note(
                form, bool(getattr(result, "reduced_order", False)))
        except Exception:                             # noqa: BLE001
            pass
        try:
            # the same roots as the product a hand analysis writes
            text += chr(10) + _fac(result.tf, form).describe()
        except Exception:
            pass
        try:
            # what the formulas rest on, and the conditions on the pairs
            from .analysis.conditions import conditions_text

            extra = conditions_text(result.tf, form)
            if extra:
                text += chr(10) + extra
        except Exception:
            pass
        result.template_text = text
        return result

    def scan_ac_grounds(self, inp: str, out: str, *,
                        budget_db: float = 0.1, strategy=None,
                        strategy_opts=None, fmin=None, fmax=None,
                        loop_probe: str | None = None, **kw):
        """Rank the circuit's mirror/bias nodes by the EXACT error that
        declaring them AC grounds would introduce, and recommend the
        largest jointly-safe set (analysis/acground.py). With a
        `strategy`, pricing and gating run under the SAME BandCriterion
        as the order reduction, over the user's band -- one contract,
        one unit; `budget_db` gates only the legacy no-strategy path.
        Cached."""
        opts = dict(strategy_opts or {})
        include = tuple(kw.pop("include", ()) or ())
        key = self._key("acground", inp, out, budget_db, strategy,
                        tuple(sorted(opts.items())), fmin, fmax, include,
                        loop_probe)
        if not kw and key in self._cache:
            return self._cache[key]
        crit, freqs = self._band_criterion(strategy, opts, fmin, fmax)
        if freqs is not None:
            kw.setdefault("freqs", freqs)
        rep = self._analyzer_ready().scan_ac_grounds(
            inp, out, budget_db=budget_db, criterion=crit,
            include=include, loop_probe=loop_probe, **kw)
        if set(kw) <= {"freqs"}:
            self._cache[key] = rep
        return rep

    def suggest_story_keep(self, inp: str, out: str, *,
                           fmin: float = 1e3, fmax: float = 1e7,
                           tol_db: float = 1.0,
                           max_symbols: int = 5,
                           strategy: str | None = None,
                           strategy_opts: dict | None = None,
                           opened=None, ranking=None,
                           probe: str | None = None) -> list[str]:
        """The keep set for a LOWEST-ORDER solve: the letters of the story.

        A lowest-order model is A0 and a dominant pole; the useful keeps
        are exactly the symbols that will appear in those two expressions.
        The band-sensitivity ranking answers a different question (what
        shapes the response anywhere in the band -- right for full order),
        and every extra keep multiplies the solve grid, so a large ranked
        set buys cost without letters.

        Composition: the matching pursuit names the reactances that
        survive the reduction over [fmin, fmax] (keeping them also
        PROTECTS them from being dropped); the sensitivity ranking over
        the same band, restricted to non-reactive symbols, names the
        conductances that set A0 and the pole. Parasitic reactances are
        excluded on purpose -- keeping one would force the order up.

        With a `strategy` the pursuit runs under the SAME contract the
        lowest-order solve will run under -- its budgets and its order
        cap -- so the letters suggested are the letters that solve
        keeps; the legacy dB pursuit is the fallback for callers that
        name no strategy. `opened` reads the circuit with that probe
        cut, as the solve will. `ranking`, names or rank_keep rows,
        orders the conductances: the keep table's own ranking, under the
        designer's contract and band. With `probe`, the Loop gain
        tool's lowest order: the reactances are the ones the loop
        gain's own pursuit keeps (analysis.loopgain
        .loop_reactance_pursuit), not the transfer's. Cached."""
        opts = dict(strategy_opts or {})
        opts.pop("simplify_share", None)
        order = (None if ranking is None else
                 tuple(r[0] if isinstance(r, (tuple, list)) else r
                       for r in ranking))
        key = self._key("storykeep", inp, out, float(fmin),
                        float(fmax), float(tol_db), max_symbols,
                        strategy, tuple(sorted(opts.items())),
                        self._opened_key(opened), order, probe)
        if key in self._cache:
            return list(self._cache[key])
        from .analysis.sensitivity import _reactive_symbols

        an = self._analyzer_for(opened)
        if probe:
            # as loop_gain(form="lowest") runs it: the same criterion,
            # its phase budget and the order cap
            from .analysis.criteria import make_criterion
            from .analysis.loopgain import loop_reactance_pursuit

            crit = make_criterion(strategy=strategy, strategy_opts=opts,
                                  eps=None, tol_db=tol_db)
            cph = crit.collapse_budgets()[1] if crit.name else None
            red = loop_reactance_pursuit(
                self._analyzer_ready(), probe, (), tol_db=tol_db,
                fmin=fmin, fmax=fmax, phase_tol_deg=cph,
                strategy=strategy, strategy_opts=opts)[0]
        else:
            red = an.dominant_reactances(inp, out, tol_db, fmin, fmax,
                                         strategy=strategy,
                                         strategy_opts=opts or None)
        reacts = list(red.selected)
        reactive = _reactive_symbols(an)
        if order is None:
            bs = an.band_sensitivities(inp, out, fmin=fmin, fmax=fmax)
            order = tuple(n for n, _ in bs.rank(fmin, fmax))
        conds = [n for n in order
                 if n not in reactive and n not in reacts]
        room = max(1, max_symbols - 2)
        if probe and len(reacts) > room:
            # the loop's backward elimination has no order cap: on the
            # Miller loop gain over 1 kHz - 1 GHz it kept 14 reactances,
            # every one a letter, none left for the conductances of A0.
            # Tick the ones the ranking puts first; the solve keeps the
            # rest as numbers, so nothing is lost in accuracy
            pos = {n: i for i, n in enumerate(order)}
            reacts = sorted(reacts, key=lambda n: pos.get(n, len(pos)))
            reacts = reacts[:room]
        keep = reacts + conds[:max(0, max_symbols - len(reacts))]
        self._cache[key] = list(keep)
        return keep

    # ---------------------------------------------------- circuit reduction
    # The session holds ONE working circuit, in one of two named states:
    # "as imported" (straight from the CIN + OP) or "reduced" (chosen bias
    # nodes declared AC grounds, the controlled sources that kills removed,
    # parallel ground-referred passives lumped). Grounding is the only
    # approximation in that chain and its cost is MEASURED at apply time;
    # everything after it is exact for the rewritten circuit. Per-session by
    # design: declaring vbn an AC ground changes every subsequent analysis,
    # which is also the honest physics.

    @property
    def circuit_state(self) -> str:
        return "reduced" if self._reduction is not None else "as imported"

    def _band_criterion(self, strategy, strategy_opts, fmin, fmax):
        """(criterion, freqs) for a contract-priced scan: the criterion
        from the strategy surface, the frequency grid spanning the
        user's band. (None, None) when no strategy is given -- the
        legacy dB-budget path."""
        if strategy is None:
            return None, None
        from .analysis.criteria import make_criterion

        crit = make_criterion(strategy=strategy,
                              strategy_opts=strategy_opts)
        freqs = (np.geomspace(float(fmin), float(fmax), 41)
                 if fmin is not None and fmax is not None else None)
        return crit, freqs

    def acground_joint(self, inp: str, out: str, nodes, *,
                       strategy=None, strategy_opts=None,
                       fmin=None, fmax=None) -> dict:
        """Price grounding `nodes` TOGETHER — whatever set the user
        actually ticks, not just the scan's recommendation. Returns
        {"worst_db", "worst_deg", "score"}; the score is x-budget under
        the given contract, None without one."""
        from .analysis.acground import joint_metrics

        crit, freqs = self._band_criterion(strategy, strategy_opts,
                                           fmin, fmax)
        an = self._analyzer_ready()
        return joint_metrics(an.primitives, an.flat.ground, inp, out,
                             nodes, alias=an._alias, freqs=freqs,
                             criterion=crit)

    @staticmethod
    def _contract_response(prims, gnd, inp, out, freqs, alias,
                           loop_probe=None):
        """The numeric response the reduction contract is priced on:
        tf(inp -> out), or -- for an stb bench -- the Tian loop gain
        at `loop_probe` (the quantity a reduction must preserve
        there)."""
        if loop_probe is not None:
            from .analysis.loopgain import numeric_loop_response

            return numeric_loop_response(prims, gnd, loop_probe, freqs,
                                         alias)
        from .analysis import tearing

        return tearing._numeric_response(prims, gnd, inp, out, freqs,
                                         alias)

    def reduction_joint(self, inp: str, out: str, nodes, removals=(), *,
                        strategy=None, strategy_opts=None,
                        fmin=None, fmax=None,
                        loop_probe: str | None = None) -> dict:
        """Price the ticked rewrite -- groundings AND deletions --
        TOGETHER, by re-solving the rewritten circuit (no rank-one
        shortcut composes across both rewrites). Returns {"worst_db",
        "worst_deg", "score"}; the score is x-budget under the given
        contract, None without one. With `loop_probe` the priced
        response is the Tian loop gain (the stb contract)."""
        crit, bandf = self._band_criterion(strategy, strategy_opts,
                                           fmin, fmax)
        f = (np.asarray(bandf, dtype=float) if bandf is not None
             else np.geomspace(1.0, 1e10, 41))
        hb, hr = self.reduction_responses(nodes, inp, out, f,
                                          removals=removals,
                                          loop_probe=loop_probe)
        hb = np.asarray(hb, dtype=complex)
        hr = np.asarray(hr, dtype=complex)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = hr / hb
            db = 20 * np.log10(np.abs(ratio))
            deg = np.degrees(np.angle(ratio))
        out_d = {"worst_db": float(np.nanmax(np.abs(db))),
                 "worst_deg": float(np.nanmax(np.abs(deg))),
                 "score": None}
        if crit is not None:
            out_d["score"] = float(crit.score(f, hb, hr))
        return out_d

    def _reduced_primitives(self, an, nodes, removals=()) -> list:
        """The reduction chain on `an`'s primitives: ground -> deactivate
        -> lump -> delete. Deterministic, so a rebuilt analyzer re-derives
        the same working circuit from the recorded node and removal sets.
        Removals are keyed by instance name AFTER the chain -- the removal
        scan priced them on exactly that circuit, lumped equivalents
        included."""
        from .analysis import tearing
        from .analysis.lumping import deactivate, lump_to_ground

        gnd = an.flat.ground
        lumped = an.primitives
        if nodes:
            grounded = tearing.ac_ground(an.primitives, gnd, nodes)
            live, _dead = deactivate(grounded, gnd)
            lumped, _rep = lump_to_ground(live, gnd)
        if self.mos_model == "lumped-gmb":
            # the COMPOSITION: ac_ground rewired the chosen nets to the
            # ground node, so gates that sat on internal bias nets now
            # meet the exact gm+gmb criterion ON THE REDUCED CIRCUIT --
            # the approximation was the reduction's, already measured
            # and reported; the bundle itself stays exact. Structural
            # grounding is input-independent, so these entries need no
            # input guard ("lumped (reduced)", skipped by it).
            from .models.small_signal import dc_nets, lump_gmb_primitives

            lumped = lump_gmb_primitives(lumped, dc_nets(an.flat),
                                         an.lumped_gmb,
                                         tag="lumped (reduced)")
        if removals:
            rm = set(removals)
            lumped = [p for p in lumped if p.inst not in rm]
        return lumped

    def preview_reduction(self, nodes, removals=()) -> dict:
        """What WOULD the chain do, without changing any state: primitive
        counts, the dead sources, the lump groups, the outright deletions.
        Pure inspection."""
        from .analysis import tearing
        from .analysis.lumping import deactivate, lump_report, lump_to_ground

        base = self._run.analyzer(cap_model=self.cap_model,
                                    mos_model=self.mos_model)
        for group in self._matches:
            base.match(*group)
        gnd = base.flat.ground
        nodes = list(nodes)
        if nodes:
            grounded = tearing.ac_ground(base.primitives, gnd, nodes)
            live, dead = deactivate(grounded, gnd)
            lrep = lump_report(live, gnd)
            lumped, _ = lump_to_ground(live, gnd)
        else:
            dead, live = [], list(base.primitives)
            lumped = live
            lrep = lump_report([], gnd)
        # deletions act on the chained circuit -- the removal scan priced
        # them there; a name that no longer exists deletes nothing
        rm = set(removals)
        removed = sorted({p.inst for p in lumped if p.inst in rm})
        lumped = [p for p in lumped if p.inst not in rm]
        pvals = {f"{p.param or p.kind}_{p.inst}": p.value
                 for p in base.primitives
                 if isinstance(p.value, (int, float))}
        return {
            "nodes": nodes,
            "removals": list(removals),
            "removed": removed,
            "prims_before": len(base.primitives),
            "prims_after": len(lumped),
            "dead_sources": [p.inst for p in dead],
            # per device: what died and what lives on. A device whose
            # gm died but whose gds and capacitances remain is a load,
            # not a removal; only a device with nothing live is gone
            "dead_primitives": [f"{p.param or p.kind}_{p.inst}"
                                for p in dead],
            "devices_silenced": sorted(
                {p.inst for p in dead}
                - {p.inst for p in live}),
            "devices_passive": sorted(
                {p.inst for p in dead}
                & {p.inst for p in live}),
            "lump_groups": [g.describe() for g in lrep.groups],
            "equivalents": [{"name": g.name, "kind": g.kind,
                             "node": g.node, "members": list(g.members),
                             "value": g.value,
                             # each member's own value, from the
                             # UNREDUCED circuit: op_values() describes
                             # the reduced one, where they are gone
                             "member_values": {
                                 m: pvals[m] for m in g.members
                                 if m in pvals}}
                            for g in lrep.groups if g.value is not None],
            "symbols_saved": lrep.symbols_saved,
        }

    def reduction_responses(self, nodes, inp: str, out: str, freqs,
                            removals=(), loop_probe: str | None = None):
        """(H_as_imported, H_reduced) over `freqs`: the numeric in->out
        response of the as-imported circuit (matches applied, no
        reduction) and of the circuit with `nodes` AC-grounded, dead
        sources removed, parallels lumped and the `removals` deleted --
        exactly what Apply would make the working circuit. What the
        Reduce bench PLOTS so a ticked set's cost is a curve inside the
        tolerance tube, not only a number. Both sets empty: both curves
        are the as-imported response."""
        from .analysis import tearing
        from .analysis.lumping import deactivate, lump_to_ground

        base = self._run.analyzer(cap_model=self.cap_model,
                                  mos_model=self.mos_model)
        for group in self._matches:
            lead = self.name_bearer(group)
            base.match(lead, *[m for m in group if m != lead])
        gnd = base.flat.ground
        f = np.asarray(freqs, dtype=float)
        h_base = self._contract_response(base.primitives, gnd, inp, out,
                                         f, base._alias, loop_probe)
        nodes = list(nodes)
        removals = list(removals)
        if not nodes and not removals:
            return h_base, h_base
        prims = base.primitives
        if nodes:
            grounded = tearing.ac_ground(prims, gnd, nodes)
            live, _dead = deactivate(grounded, gnd)
            prims, _ = lump_to_ground(live, gnd)
        if removals:
            rm = set(removals)
            prims = [p for p in prims if p.inst not in rm]
        h_red = self._contract_response(prims, gnd, inp, out, f,
                                        base._alias, loop_probe)
        return h_base, h_red

    def apply_reduction(self, nodes, *, inp: str, out: str,
                        removals=(), strategy=None, strategy_opts=None,
                        fmin=None, fmax=None,
                        loop_probe: str | None = None) -> dict:
        """Make the reduced circuit THE working circuit for every analysis
        that follows, and measure what the rewrite cost end to end — full
        vs reduced numeric response over a wide grid, not the scans'
        estimates. `nodes` are AC-grounded, `removals` (instance names
        from the removal scan, lumped equivalents included) are deleted
        outright. Returns the summary the GUI banners."""

        nodes = list(nodes)
        removals = list(removals)
        if not nodes and not removals:
            raise ValueError("apply_reduction: nothing to apply")
        base = self._run.analyzer(cap_model=self.cap_model,
                                    mos_model=self.mos_model)
        for group in self._matches:
            base.match(*group)
        gnd = base.flat.ground
        summary = self.preview_reduction(nodes, removals)

        self._reduction = {"nodes": nodes, "removals": removals}
        self._analyzer = None
        self._cache.clear()
        self._op_values = None       # OP symbols changed with the circuit
        an = self._analyzer_ready()          # builds the reduced circuit

        f = np.geomspace(1.0, 1e10, 41)
        a = self._contract_response(base.primitives, gnd, inp, out, f,
                                    base._alias, loop_probe)
        b = self._contract_response(an.primitives, gnd, inp, out, f,
                                    an._alias, loop_probe)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = b / a
            db = 20 * np.log10(np.abs(ratio))
            deg = np.degrees(np.angle(ratio))
        summary["worst_db"] = float(np.nanmax(np.abs(db)))
        summary["worst_deg"] = float(np.nanmax(np.abs(deg)))
        summary["inp"], summary["out"] = inp, out
        # the same change priced under the active contract, over the
        # user's band -- the x-budget figure every other approximation
        # reports
        crit, bandf = self._band_criterion(strategy, strategy_opts,
                                           fmin, fmax)
        summary["score"] = None
        summary["loop_probe"] = loop_probe
        if crit is not None:
            fb = bandf if bandf is not None else f
            ab = self._contract_response(base.primitives, gnd, inp, out,
                                         fb, base._alias, loop_probe)
            bb = self._contract_response(an.primitives, gnd, inp, out,
                                         fb, an._alias, loop_probe)
            summary["score"] = float(crit.score(fb, ab, bb))
            summary["criterion"] = crit.name or "dB band"
        self._reduction.update(summary)
        return dict(summary)

    def revert_reduction(self) -> None:
        """Back to the as-imported circuit. Every cache entry describes the
        other state, so the cache goes too."""
        self._reduction = None
        self._analyzer = None
        self._cache.clear()
        self._op_values = None       # OP symbols changed with the circuit

    def apply_compensation(self, probe: str, branches, *, removed=(),
                           label: str = ""):
        """Make a compensation suggestion part of the working circuit and
        confirm it: `branches` are dicts with node_a, node_b (None for
        ground), C and R (0 for a plain capacitor), `removed` the
        existing instances the suggestion replaced. Every later analysis
        sees the compensated circuit until revert_compensation. Returns
        the loop gain at `probe` solved on it, numeric, whose margins are
        the confirmation the preview's rank-one update promised."""
        branches = [dict(b) for b in branches]
        if not branches and not removed:
            raise ValueError("apply_compensation: nothing to apply")
        for i, b in enumerate(branches, 1):
            b.setdefault("name", f"comp{i}")
            b.setdefault("R", 0.0)
        self._compensation = {"probe": probe, "branches": branches,
                              "removed": list(removed), "label": label}
        self._analyzer = None
        self._cache.clear()
        self._op_values = None
        r = self.loop_gain(probe)
        self._compensation.update(pm_deg=r.pm_deg, pm_freq_hz=r.pm_freq_hz,
                                  gm_db=r.gm_db)
        return r

    def revert_compensation(self) -> None:
        """Back to the circuit before the compensation was applied."""
        self._compensation = None
        self._analyzer = None
        self._cache.clear()
        self._op_values = None

    def compensation_summary(self) -> dict | None:
        """The applied compensation: probe, branches, removed instances,
        label and the confirmed margins, or None."""
        if self._compensation is None:
            return None
        out = dict(self._compensation)
        out["branches"] = [dict(b) for b in out["branches"]]
        return out

    def equivalent_elements(self) -> list:
        """The active reduction's lumped equivalents: each a dict with
        name (the symbol in H(s): Geq_I0_net8), kind, node, members
        (the symbols it replaced, e.g. gds_I0_M10) and value. Empty
        without a reduction. The lump is EXACT: parallel same-kind
        elements to ground sum."""
        if self._reduction is None:
            return []
        out = []
        for e in self._reduction.get("equivalents", []):
            d = dict(e)
            # the members as the join keys H(s) uses (dots -> underscores)
            d["members"] = [m.replace(".", "_") for m in e["members"]]
            d["member_values"] = {m.replace(".", "_"): v for m, v in
                                  (e.get("member_values") or {}).items()}
            out.append(d)
        return out

    def equivalent_definitions(self) -> list:
        """[(name, sympy expr over the member symbols, value)] for the
        active reduction's lumped equivalents: a G/C equivalent is the
        SUM of its members, an R equivalent the parallel combination.
        The member symbols are the engine's (positive=True), so the
        expression substitutes cleanly into a result's H(s)."""
        import sympy as sp

        out = []
        for e in self.equivalent_elements():
            syms = [sp.Symbol(m, positive=True) for m in e["members"]]
            if e["kind"] == "r":
                expr = 1 / sum(1 / s_ for s_ in syms)
            else:
                expr = sum(syms)
            out.append((e["name"], expr, e["value"]))
        return out

    def expand_equivalents(self, result):
        """A derived Result whose H(s) has every lumped equivalent
        replaced by its member expression, so A0, N(s), D(s), p1, z1
        read in the original device symbols. The member values join
        the value map (hover). Cached on the result; the result itself
        is returned when there is nothing to expand."""
        from dataclasses import replace as _replace

        defs = self.equivalent_definitions()
        tf = getattr(result, "tf", None)
        if not defs or tf is None or not hasattr(tf, "expr"):
            return result
        cached = getattr(result, "_expanded_result", None)
        if cached is not None and cached[0] == [d[0] for d in defs]:
            return cached[1]
        from .engine.mna import tf_free_symbols

        by_name = {str(s_): s_ for s_ in tf_free_symbols(tf)}
        subs = {}
        for name, expr, _val in defs:
            if name in by_name:
                subs[by_name[name]] = expr
        if not subs:
            return result
        new_expr = tf.expr.xreplace(subs)
        values = dict(getattr(tf, "values", {}) or {})
        symbols = dict(getattr(tf, "symbols", {}) or {})
        mvals = {}
        for e in self.equivalent_elements():
            mvals.update(e.get("member_values") or {})
        for name, expr, _val in defs:
            for s_ in expr.free_symbols:
                n = str(s_)
                symbols.setdefault(n, s_)
                if n in mvals and n not in values:
                    values[n] = float(mvals[n])
        try:
            new_tf = _replace(tf, expr=new_expr, values=values,
                              symbols=symbols)
        except TypeError:
            # a TransferFunction subclass without dataclass fields for
            # these: fall back to a plain TransferFunction
            from .engine.mna import TransferFunction
            new_tf = TransferFunction(expr=new_expr, values=values,
                                      symbols=symbols)
        new_result = _replace(result, tf=new_tf)
        try:
            object.__setattr__(result, "_expanded_result",
                               ([d[0] for d in defs], new_result))
        except Exception:                        # noqa: BLE001
            pass
        return new_result

    def reduction_summary(self) -> dict | None:
        """The apply_reduction summary of the active reduction, or None."""
        return dict(self._reduction) if self._reduction is not None else None

    def approximation_report(self, inp: str, out: str, *,
                             strategy=None, strategy_opts=None,
                             fmin: float = 1e3, fmax: float = 1e9,
                             result=None) -> dict:
        """The LEDGER: every approximation between the imported circuit
        and what the user is looking at, priced under ONE contract, and
        the honest total. Per-step scores are diagnostic; the totals
        are MEASURED end to end (full vs current response under the
        criterion), never summed -- errors do not add linearly, and a
        summed total would be a new lie.

        Entries in composition order: matches (when active), the
        applied AC-ground reduction (when active), the exact gmb bundle
        (no budget spent). circuit_score prices the working circuit
        against the imported one; with a reduced-order or collapsed
        `result`, solve_score carries that solve's own cost and
        grand_score prices the SHOWN response against the imported
        circuit -- the number that can exceed 1x while every step
        individually passed."""
        from .analysis import tearing
        from .analysis.criteria import make_criterion

        crit = make_criterion(strategy=strategy or "plain",
                              strategy_opts=strategy_opts)
        freqs = np.geomspace(float(fmin), float(fmax), 61)
        gnd = self._run.flat.ground

        def resp(an):
            return tearing._numeric_response(an.primitives, gnd, inp,
                                             out, freqs, an._alias)

        pristine = self._run.analyzer(cap_model=self.cap_model,
                                      mos_model=self.mos_model)
        working = self._analyzer_ready()
        h_pristine = resp(pristine)
        h_working = resp(working)
        entries = []
        if self._matches:
            matched = self._run.analyzer(cap_model=self.cap_model,
                                         mos_model=self.mos_model)
            for group in self._matches:
                matched.match(*group)
            matched.primitives = self._apply_match_values(matched)
            h_matched = resp(matched)
            entries.append({
                "step": f"matches ({len(self._matches)} group(s))",
                "score": float(crit.score(freqs, h_pristine, h_matched)),
                "exact": False})
        else:
            h_matched = h_pristine
        if self._reduction is not None:
            bits = []
            if self._reduction["nodes"]:
                bits.append("grounded "
                            + ", ".join(self._reduction["nodes"]))
            if self._reduction.get("removals"):
                bits.append("removed "
                            + ", ".join(self._reduction["removals"]))
            entries.append({
                "step": "reduction [" + "; ".join(bits) + "]",
                "score": float(crit.score(freqs, h_matched, h_working)),
                "exact": False})
        lump = working.lumped_gmb
        if lump:
            n_l = sum(1 for v in lump.values() if v.startswith("lumped"))
            n_d = len(lump) - n_l
            bits = ([f"ĝm on {n_l}"] if n_l else []) +                    ([f"inert gmbs dropped on {n_d}"] if n_d else [])
            entries.append({"step": "gmb bundle ("
                            + ", ".join(bits) + " device(s))",
                            "score": None, "exact": True})
        rep = {"criterion": crit.name or "dB band",
               "band": (float(fmin), float(fmax)),
               "entries": entries,
               "circuit_score": float(crit.score(freqs, h_pristine,
                                                 h_working))}
        if result is not None and getattr(result, "h", None) is not None                 and (getattr(result, "reduced_order", False)
                     or getattr(result, "simplified", False)):
            rf = np.asarray(result.freqs, dtype=float)
            m = (rf >= float(fmin)) & (rf <= float(fmax))
            if m.sum() >= 8:
                # the imported circuit with the result's own loop opened:
                # an open-loop result against the closed loop is two
                # different transfers, not an error
                opened = getattr(result, "opened", None)
                prims = (pristine._open(opened, None) if opened
                         else pristine.primitives)
                if opened:
                    rep["loop_state"] = getattr(result, "loop_state", "")
                hp = tearing._numeric_response(
                    prims, gnd, inp, out, rf[m], pristine._alias)
                rep["solve_score"] = getattr(result, "band_score", None)
                rep["grand_score"] = float(
                    crit.score(rf[m], hp, np.asarray(result.h)[m]))
        return rep

    def scan_removals(self, inp: str, out: str, *,
                      budget_db: float = 0.1, strategy=None,
                      strategy_opts=None, fmin=None, fmax=None,
                      loop_probe: str | None = None, **kw):
        """Which explicit elements can simply be DELETED: every netlist
        passive priced by the exact response shift its removal would cause
        (analysis/removal.py, the Lei & Wu setting-zero idea as a measured
        scan). With a `strategy`, pricing and gating run under the SAME
        BandCriterion as the order reduction, over the user's band.
        With `loop_probe`, priced against the Tian loop gain instead of
        the transfer -- the stb bench's contract. Cached."""
        opts = dict(strategy_opts or {})
        key = self._key("removal", inp, out, budget_db, strategy,
                        tuple(sorted(opts.items())), fmin, fmax,
                        loop_probe)
        if not kw and key in self._cache:
            return self._cache[key]
        an = self._analyzer_ready()
        from .analysis.removal import scan_removals as _scan

        crit, freqs = self._band_criterion(strategy, opts, fmin, fmax)
        if freqs is not None:
            kw.setdefault("freqs", freqs)
        rep_ = _scan(an.primitives, an.flat.ground, inp, out,
                     budget_db=budget_db, alias=an._alias,
                     criterion=crit, loop_probe=loop_probe, **kw)
        if set(kw) <= {"freqs"}:
            self._cache[key] = rep_
        return rep_

    def pole_attribution(self, inp: str, *, n_poles: int = 4, **kw):
        """Which element establishes which pole, verified by nudging the
        top owner and re-rooting (analysis/attribution.py — the Manocha
        recursive-shunt intuition made exact). Cached; poles belong to the
        denominator, so only the input designation matters."""
        key = self._key("poleattr", inp, n_poles)
        if not kw and key in self._cache:
            return self._cache[key]
        from .analysis.attribution import pole_attribution as _attr

        atts = _attr(self._analyzer_ready().system(inp), n_poles=n_poles,
                     **kw)
        if not kw:
            self._cache[key] = atts
        return atts

    def explain_numerals(self, inp: str, out: str, keep=(), *,
                         zeroed=(), progress=None, opened=None, **kw):
        """Which collapsed parameters carry each numeral of the transfer
        function (analysis/explain.py). A hybrid solve substitutes every
        unkept parameter before solving, so the numbers in a simplified
        expression are sums of products whose names are gone; this ranks
        them back, per coefficient of N(s) and D(s), from one matrix
        inverse per s-sample. Kept symbols are excluded — they are
        already letters. Cached; `progress` stays outside the
        cache-bypass kwargs.

        out = "T@probe", as a loop-gain Result names it, explains the
        loop gain at that probe: the numerator and denominator of
        T = -N/(D - N). `zeroed` names the reactances a lowest-order
        result set to zero before its solve (Result.zeroed), so the
        coefficients explained are those of the model it solved.
        `opened` names the probe a transfer result cut (Result.opened):
        the stories read the opened circuit that result was solved on.
        Since the loop opens by default on an stb bench, the closed-only
        explanations left the first transfer unexplainable."""
        zeroed = tuple(sorted(zeroed))
        opened = None if out.startswith("T@") else opened
        key = self._key("numerals", inp, out, tuple(sorted(keep)), zeroed,
                        self._opened_key(opened))
        if not kw and key in self._cache:
            return self._cache[key]
        import dataclasses

        from .analysis.explain import (explain_coefficients,
                                       explain_loop_coefficients)
        from .engine.mna import hybrid_split

        loop = out.startswith("T@")
        sysm = self._analyzer_for(opened).system(out[2:] if loop else inp)
        if zeroed:
            vals = dict(sysm.values)
            vals.update({n: 0.0 for n in zeroed if n in vals})
            sysm = dataclasses.replace(sysm, values=vals)
        _, kept = hybrid_split(sysm, list(keep))
        if loop:
            stories = explain_loop_coefficients(
                sysm, out[2:], exclude=set(kept), progress=progress, **kw)
        else:
            stories = explain_coefficients(sysm, out, exclude=set(kept),
                                           progress=progress, **kw)
        if not kw:
            self._cache[key] = stories
        return stories

    def explain_per_numeral(self, inp: str, out: str, keep=(), *,
                            zeroed=(), progress=None, fast: bool = False,
                            opened=None, **kw):
        """Per-numeral attribution: every collapsed numeral of the hybrid
        expression (coefficient of s^k · kept-monomial) with its
        contributors, from a derivative sweep over the hybrid grid
        (analysis/explain.py). On demand, cached; `progress` reports
        (grid point, total) and is deliberately outside the cache-bypass
        kwargs — a progress bar must not disable caching.

        fast=True runs the float64 circle kernel instead of the exact
        mpfr sweep (~20x, measured): the numeral slots and values come
        from the cached solve's exact expression, shares from the
        kernel, and any slot the kernel cannot confirm arrives with
        approx=True. It solves first if no solve is cached.

        out = "T@probe" resolves the loop gain at that probe, and
        `zeroed` names the reactances a lowest-order result set to zero
        before its solve, as for explain_numerals; so does `opened`."""
        zeroed = tuple(sorted(zeroed))
        opened = None if out.startswith("T@") else opened
        key = self._key("pernumeral", fast, inp, out,
                        tuple(sorted(keep)), zeroed,
                        self._opened_key(opened))
        if not kw and key in self._cache:
            return self._cache[key]
        import dataclasses

        from .analysis import explain as ex
        from .engine.mna import MnaError

        loop = out.startswith("T@")
        probe = out[2:]
        sysm = self._analyzer_for(opened).system(probe if loop else inp)
        if zeroed:
            vals = dict(sysm.values)
            vals.update({n: 0.0 for n in zeroed if n in vals})
            sysm = dataclasses.replace(sysm, values=vals)
        # a lowest-order display leaves the plain solve uncached, so
        # this may BE a full hybrid solve — without the progress thread
        # the deep action sat on a dead bar for its duration
        if loop:
            from .analysis.loopgain import loop_gain, tian_linear

            expr = loop_gain(sysm, probe, list(keep),
                             progress=progress).expr
            num, den = tian_linear(sysm, probe)
        elif zeroed:
            # a lowest-order transfer: the plain solve of its pruned
            # model, the one reduce_solve simplified for display
            from .engine.mna import solve_tf

            expr = solve_tf(sysm, out, list(keep), progress=progress).expr
            num, den = ex.transfer_spec(sysm, out)
        else:
            expr = self.solve(inp, out, keep=list(keep),
                              progress=progress, opened=opened).tf.expr
            num, den = ex.transfer_spec(sysm, out)
        ckw = {k: v for k, v in kw.items() if k in ("top", "min_share")}
        if fast:
            if loop:
                stories = ex.explain_loop_per_numeral_fast(
                    sysm, probe, keep, expr, progress=progress, **kw)
            else:
                stories = ex.explain_per_numeral_fast(
                    sysm, out, keep, expr, progress=progress, **kw)
            # numerals the float64 pass could not confirm, most often
            # because the solve divided out a common factor: the exact
            # pass, which divides it out too, when its grid is small
            if any(st.approx for st in stories):
                try:
                    stories = ex.explain_per_numeral_cancelled(
                        sysm, num, den, keep, expr, progress=progress,
                        max_grid=self.EXACT_NUMERAL_GRID, **ckw)
                except MnaError:
                    pass
        else:
            stories = ex.explain_per_numeral_cancelled(
                sysm, num, den, keep, expr, progress=progress, **ckw)
        if not kw:
            self._cache[key] = stories
        return stories

    #: the largest kept-symbol grid the exact per-numeral pass takes on
    #: its own when the float64 pass leaves numerals unconfirmed: about
    #: 0.75 s a point on the SKY130 folded cascode
    EXACT_NUMERAL_GRID = 64

    def cached_per_numeral(self, inp: str, out: str, keep=(), *,
                           zeroed=(), opened=None):
        """The explain_per_numeral stories if already computed, else
        None — never computes. Exact stories win over fast ones when
        both exist."""
        opened = None if out.startswith("T@") else opened
        parts = (inp, out, tuple(sorted(keep)), tuple(sorted(zeroed)),
                 self._opened_key(opened))
        exact = self._cache.get(self._key("pernumeral", False, *parts))
        if exact is not None:
            return exact
        return self._cache.get(self._key("pernumeral", True, *parts))

    def cached_numerals(self, inp: str, out: str, keep=(), *,
                        zeroed=(), opened=None):
        """The explain_numerals stories if already computed for this
        configuration, else None — never computes. The Expression view's
        numeral hover uses this to know whether to show contributors or
        the run-the-analysis prompt."""
        opened = None if out.startswith("T@") else opened
        key = self._key("numerals", inp, out, tuple(sorted(keep)),
                        tuple(sorted(zeroed)), self._opened_key(opened))
        return self._cache.get(key)

    def advise_split(self, inp: str, out: str, keep=(), **kw):
        """Should this solve be TORN, and where? Returns a SplitAdvice
        whose .verdict() is the one-line summary: the ranked cuts with
        their balance and keep-set split, plus -- when no cut pays as the
        circuit stands -- AC-ground designations that would fix the
        balance, each with the measured dB error it costs.

        Tearing pays only when the halves are balanced AND the keep-set
        is large enough that its exponential split beats the constant
        per-interface solve penalty; the advisory exists because that
        judgement is not obvious from the schematic. Cached."""
        key = self._key("split_advice", inp, out, norm_keep(keep))
        if not kw and key in self._cache:
            return self._cache[key]
        adv = self._analyzer_ready().advise_split(inp, out, keep, **kw)
        if not kw:
            self._cache[key] = adv
        return adv

    def suggest_compensation(self, probe: str, *, goal: str = "mfm",
                             pm_target: float = 60.0,
                             flat_tol_db: float = 1.0, exclude=(),
                             candidates=None, top: int = 5,
                             progress=None, **kw):
        """OP-invariant compensation suggestions at the designated loop
        probe (docs/compensation-synthesis-plan.md): sized C / series-RC
        branches ranked by area among goal achievers. goal="mfm" places the
        dominant closed-loop pair at Butterworth damping within the
        loop-gain bandwidth budget (the structured-design formulation);
        goal="pm" enforces the classic phase-margin floor; goal="spec"
        (Middlebrook) holds the peak sensitivity Ms = max|1/(1+T)| below
        `ms_target` (pass it via **kw) -- the discrepancy/tolerance target,
        = max|H/Hinf-1| in the feedthrough-free servo regime.

        `exclude`: instance names of EXISTING compensation branches to
        strip before suggesting (their removal is OP-invariant, so the
        reconstruction stays exact) -- the "re-compensate this amplifier"
        workflow. Returns analysis.compensate.Suggestion objects (plain
        data; .describe() renders a human line). Cached for the default
        candidate set."""
        from .analysis.compensate import suggest_compensation as _suggest
        from .engine.mna import build_mna

        an = self._analyzer_ready()
        prims = [p for p in an.primitives if p.inst not in set(exclude)]
        system = build_mna(prims, an.flat.ground, probe, an._alias)
        key = None
        # cache only the pristine default path: custom candidates or grid/
        # tolerance overrides (**kw) are not part of the key and must not
        # collide with it
        if candidates is None and not kw:
            key = self._key("suggest", probe, goal, pm_target,
                            flat_tol_db, tuple(sorted(exclude)), top)
            if key in self._cache:
                return self._cache[key]
        out = _suggest(system, probe, goal=goal, pm_target=pm_target,
                       flat_tol_db=flat_tol_db,
                       candidates=candidates, top=top,
                       torn=(prims, an.flat.ground, None),
                       cache=self._tear_cache, progress=progress, **kw)
        if key is not None:
            self._cache[key] = out
        return out

    def margin_ledger(self, probe: str, *,
                      complexity: int = 1) -> dict:
        """The margin ledger at the loop probe: exact per-singularity
        attribution of PM and GM (analysis.marginledger.margin_ledger,
        modes named via participation) plus the per-element
        sensitivity rows (margin_sensitivities). Numeric at the bound
        operating point; cached on the circuit key, so switching the
        OP point re-derives. The loop-gain prelude T0 is shared with
        the compensation suggester through the tearing latency cache
        -- whichever bench runs first pays it once."""
        from .analysis.marginledger import margin_sensitivities
        from .analysis.tearing import _fingerprint
        from .engine.mna import build_mna

        key = self._key("margin_ledger", probe, complexity)
        if key in self._cache:
            return self._cache[key]
        an = self._analyzer_ready()
        system = build_mna(an.primitives, an.flat.ground, probe,
                           an._alias)
        fp = _fingerprint(an.primitives, an.flat.ground)
        led = self._ledger_of(system, fp, probe, an, complexity)
        out = {"ledger": led,
               "sensitivities": margin_sensitivities(
                   system, an.primitives, probe, led, alias=an._alias)}
        self._cache[key] = out
        return out

    def _numeric_T0(self, an, probe: str, *, system=None, fp=None,
                    progress=None, note=None):
        """The numeric loop gain T0 at `probe` of the analyzer `an`,
        through the content-addressed tearing cache under
        tearing.t0_key: the one TransferFunction the loop gain at
        keep=[], the margin ledger and the compensation search share,
        so the stability certificate cached on it is rooted once.
        `system` is the probe's system when the caller has built it,
        and `fp` the fingerprint of an's circuit when it has that."""
        from .analysis.tearing import _fingerprint, t0_key

        if fp is None:
            fp = _fingerprint(an.primitives, an.flat.ground)
        key = t0_key(fp, probe)
        T = self._tear_cache.get(key)
        if T is None:
            if system is None:
                T = an.loop_gain(probe, keep=[], progress=progress,
                                 note=note)
            else:
                from .analysis.loopgain import loop_gain

                T = loop_gain(system, probe, [], progress=progress,
                              note=note)
            self._tear_cache[key] = T
        return T

    def _ledger_decomposition(self, an, probe: str, *, system=None,
                              fp=None, progress=None, note=None):
        """The margin ledger's decomposition of the numeric T0 at
        `probe`: the shares, the crossings refined by bisection, the
        certificate and the readout, without any attribution. It costs
        milliseconds once T0 is solved, against tens of seconds for the
        attribution, so the loop gain at keep=[] can afford it on every
        solve. Cached under tearing.decomposition_key beside T0, so the
        loop gain's Result and the margin ledger read their PM, GM and
        crossings from this one object. Raises what margin_ledger
        raises, for example on a loop gain with two roots at the
        origin."""
        from .analysis.marginledger import margin_ledger as _ledger
        from .analysis.tearing import _fingerprint, decomposition_key

        if fp is None:
            fp = _fingerprint(an.primitives, an.flat.ground)
        key = decomposition_key(fp, probe)
        led = self._tear_cache.get(key)
        if led is None:
            T = self._numeric_T0(an, probe, system=system, fp=fp,
                                 progress=progress, note=note)
            led = _ledger(T)
            self._tear_cache[key] = led
        return led

    def _ledger_of(self, system, fp, probe, an,
                   complexity: int = 1):
        """One point's attributed ledger -- modal owners AND the L-G
        root sensitivities -- through the content-addressed tearing cache:
        the fingerprint IS the identity of the circuit at that
        operating point, so this survives OP switches and is shared
        between margin_ledger and margin_ledger_set.

        The attribution writes into the entries, so it works on a copy
        of the cached decomposition: the decomposition the loop gain
        reads stays as it was, and the margins of the two are the same
        numbers by construction."""
        import copy
        import dataclasses

        from .analysis.marginledger import (attach_root_sensitivities,
                                            attribute_ledger)

        lkey = ("margin_ledger", fp, probe, complexity)
        led = self._tear_cache.get(lkey)
        if led is None:
            base = self._ledger_decomposition(an, probe, system=system,
                                              fp=fp)
            led = dataclasses.replace(base,
                                      entries=copy.deepcopy(base.entries))
            attribute_ledger(led, system)
            attach_root_sensitivities(led, system, an.primitives, probe,
                          alias=an._alias, complexity=complexity)
            self._tear_cache[lkey] = led
        return led

    def port_expression(self, probe: str, f0_hz: float, *,
                        max_keep: int = 5) -> dict:
        """The algebra behind a root's G_eff, asked of the circuit.

        Where a pole's capacitance side reads but its conductance side
        does not, the reconstruction names the remainder G_eff. That
        quantity is the driving-point conductance at the capacitor's
        own port, so rather than inferring it from couplings this
        computes it: at s = 0 the matrix is purely conductive, and two
        determinants give it symbolically in the root's own
        sensitivity-list conductances.

        On demand, like assess_root: the determinants cost seconds
        where the ledger must stay interactive. The returned dict says
        whether the port conductance MATCHES the value the identity
        fixed -- it does exactly when the pole is that node's time
        constant, and where it does not the aggregate stands
        unchanged."""
        from .analysis.marginledger import _tian_context
        from .analysis.stamps import collect_stamps as _collect_stamps
        from .analysis.portg import conductance_for_aggregate
        from .analysis.secondorder import loop_pole_jet
        from .engine.mna import build_mna

        an = self._analyzer_ready()
        system = build_mna(an.primitives, an.flat.ground, probe,
                           an._alias)
        led = self.margin_ledger(probe)["ledger"]
        cands = [e for e in led.entries
                 if e.kind in ("pole", "zero") and e.roots
                 and getattr(e, "reconstruction", None) is not None
                 and e.reconstruction.aggregate]
        if not cands:
            raise ValueError("no root here names an aggregate")
        e = min(cands, key=lambda x: abs(x.f0_hz - f0_hz))
        x = max(e.roots, key=lambda r: r.imag)
        fn, Q, ib, ip = _tian_context(system, probe)
        stamps, vals, _m = _collect_stamps(system, an.primitives,
                                           an._alias)
        g, _H = loop_pole_jet(fn, Q, ib, ip, stamps, vals,
                              2 * np.pi * complex(x))
        # the loop must be OPEN at the probe. A driving-point
        # conductance read with the feedback closed is the conductance
        # the loop presents, not the one the pole is made of -- on the
        # folded cascode that reads 522x the value the identity fixes,
        # so every root would come back as not matching
        out = conductance_for_aggregate(system, e.reconstruction,
                                        stamps, g, probe=probe,
                                        max_keep=max_keep)
        if out is None:
            raise ValueError("this root's aggregate has no readable "
                             "capacitor port")
        out["f0_hz"] = e.f0_hz
        out["aggregate"] = e.reconstruction.aggregate
        # The determinants above prove the VALUE; they do not say it
        # readably -- num/den come back uncancelled, because cancelling
        # them explodes, so what they hand over is a rational with
        # hundred-digit coefficients. The EET peels the same port into
        # parallel branches and names each one, and it costs
        # milliseconds where the determinants cost seconds. On the
        # folded cascode's 20 kHz pole this is the difference between
        # G_eff = gds_PM12 + <cascode branch> and a wall of integers.
        #
        # It gets its OWN symbol list, and a much wider one. `keep`
        # above is capped to bound the determinants, whose cost
        # explodes -- 22 s at three symbols, 562 s at five. The EET
        # costs milliseconds, so spending the determinant's budget on
        # it is a category error: starved of symbols it cannot NAME a
        # branch, and reports it unnamed. The folded cascode's cascode
        # branch is gds_NM10 + gds_PM11 + gds_NM13 over gm_NM14 +
        # gmbs_NM14, and not one of those survives a three-symbol cap.
        out["branches"], out["eet_total"] = [], None
        try:
            from .analysis.portg import (branch_form, branch_instances,
                                         eet_symbols, nested_eet)
            wide = eet_symbols(g, stamps)
            out["eet_symbols"] = wide
            u = stamps[out["port"]][0][1]
            # which member of each matched group actually acts on THIS
            # port -- the shared symbol is named after one member, and
            # on the folded cascode's output branch that member is not
            # the one there (PM12/PM13 for devices that are PM14/PM15)
            insts = branch_instances(system, u, stamps, open_branch=probe)
            out["instances"] = insts
            r = nested_eet(system, u,
                           list(wide) or list(out["keep"]),
                           open_branch=probe)
            if r:
                out["eet_total"] = float(r["total"])
                for gate, info in (r["branches"] or {}).items():
                    f = branch_form(info, gate, vals, insts=insts)
                    out["branches"].append(
                        {"gate": gate,
                         "conductance": float(info["conductance"]),
                         "text": f["text"] if f else None})
        except Exception:                            # noqa: BLE001
            pass          # the value stands even when nothing names it
        return out

    def assess_root(self, probe: str, f0_hz: float):
        """Why a root reads as SHARED, and what would change it.

        Aggregates the root's attribution onto circuit nodes and then
        walks each strong element along a ray, following the root by
        Newton, to see whether its ownership GATHERS anywhere. Three
        answers: already localized (so a missing formula is a gap in
        the reader), collapsible along a named ray (which is where
        compensation belongs), or distributed with no ray that
        gathers it (which calls for topology, not resizing).

        Deliberately on demand: a ray sweep costs seconds, where the
        ledger itself must stay interactive. See analysis.rays."""
        from .analysis import rays
        from .analysis.marginledger import _tian_context
        from .analysis.stamps import collect_stamps as _collect_stamps
        from .analysis.secondorder import loop_pole_jet
        from .engine.mna import build_mna

        an = self._analyzer_ready()
        system = build_mna(an.primitives, an.flat.ground, probe,
                           an._alias)
        led = self.margin_ledger(probe)["ledger"]
        cands = [e for e in led.entries
                 if e.kind in ("pole", "zero") and e.roots]
        if not cands:
            raise ValueError("this loop gain has no attributable roots")
        e = min(cands, key=lambda x: abs(x.f0_hz - f0_hz))
        x = max(e.roots, key=lambda r: r.imag)
        s0 = 2 * np.pi * complex(x)
        fn, Q, ib, ip = _tian_context(system, probe)
        stamps, vals, _m = _collect_stamps(system, an.primitives,
                                           an._alias)
        g, _H = loop_pole_jet(fn, Q, ib, ip, stamps, vals, s0)
        return rays.assess(system, probe, an.primitives, an._alias,
                           g, stamps, s0)

    def margin_ledger_set(self, probe: str, progress=None) -> dict:
        """The margin ledger at EVERY operating point of the discovered
        set -- the raw material of the per-corner comparison view
        (analysis.marginledger.compare_ledgers). The session stays
        bound where it is; each point's bench is built through the
        shared pipeline and its ledger served from the
        content-addressed tearing cache, so a re-run -- or an OP
        switch and back -- pays only for points not yet done."""
        from .analysis.tearing import _fingerprint
        from .engine.mna import build_mna

        if not self.op_points:
            raise ValueError("this session has a single operating point")
        labels = self.op_point_labels
        leds = []
        for k, pt in enumerate(self.op_points):
            if progress is not None:
                progress(f"margin ledger at {labels[k]} "
                         f"({k + 1}/{len(labels)})…", k, len(labels))
            if k == self._op_index:
                an = self._analyzer_ready()
            else:
                an, _ = self._build_analyzer(self._make_run(pt.psf))
            system = build_mna(an.primitives, an.flat.ground, probe,
                               an._alias)
            fp = _fingerprint(an.primitives, an.flat.ground)
            leds.append(self._ledger_of(system, fp, probe, an))
        return {"labels": labels, "ledgers": leds,
                "ref_index": self._op_index}

    def suggest_robust_compensation(self, probe: str, *, goal: str = "mfm",
                                    exclude=(), candidates=None,
                                    top: int = 5, progress=None, **kw):
        """suggest_compensation sized against the WORST operating point
        of the discovered set: each candidate's (C, R) is the least-area
        value that holds the goal at EVERY point (corners, sweep
        points), not just the bound one -- a nominal-sized branch can
        overshoot its flatness budget at a cold corner while a corner
        that peaks harder wants more capacitance. The candidate screen,
        the RHP locus gate and the reported metrics stay on the bound
        point; `achieved` is the worst-corner verdict. Not cached (the
        symbolic prelude still serves from the tearing cache)."""
        from .analysis.compensate import suggest_compensation as _suggest
        from .engine.mna import build_mna

        if not self.op_points:
            raise ValueError("this session has a single operating point")
        an = self._analyzer_ready()
        drop = set(exclude)
        prims = [p for p in an.primitives if p.inst not in drop]
        system = build_mna(prims, an.flat.ground, probe, an._alias)
        labels = self.op_point_labels
        corner = []
        for k, pt in enumerate(self.op_points):
            if k == self._op_index:
                continue
            if progress is not None:
                progress(f"building the {labels[k]} bench "
                         f"({k + 1}/{len(labels)})…")
            a2, _ = self._build_analyzer(self._make_run(pt.psf))
            p2 = [p for p in a2.primitives if p.inst not in drop]
            corner.append(build_mna(p2, a2.flat.ground, probe, a2._alias))
        return _suggest(system, probe, goal=goal, candidates=candidates,
                        top=top, corner_systems=corner,
                        torn=(prims, an.flat.ground, None),
                        cache=self._tear_cache, progress=progress, **kw)

    def suggestion_robustness(self, probe: str, suggestions, *,
                              exclude=(), progress=None) -> list[dict]:
        """Re-measure ALREADY-SIZED suggestions on EVERY operating point
        of the discovered set -- the values stay fixed at what the bound
        point chose, only the operating point moves. This is the corner
        question a single-point mfm certificate cannot answer: a
        pole-zero doublet that sits benign at nominal can peak hard at a
        skewed process corner with the same branch installed.

        Each point rebuilds the full session pipeline (matches, value
        policy, the applied reduction) from ITS op data, then measures
        every goal's criterion through the rank-one loop-gain updater.

        Returns one dict per suggestion, aligned with the input:
        `labels`, per-point `points` (flat_db / pm_deg / gm_db / ms),
        and the worst-case entries `worst_flat_db` / `worst_pm_deg` /
        `worst_ms` each with the label of the corner that set it."""
        from .analysis.compensate import evaluate_suggestions
        from .engine.mna import build_mna

        if not self.op_points:
            raise ValueError("this session has a single operating point")
        suggestions = list(suggestions)
        labels = self.op_point_labels
        drop = set(exclude)
        per_point = []
        for k, pt in enumerate(self.op_points):
            if progress is not None:
                progress(f"measuring on {labels[k]} "
                         f"({k + 1}/{len(labels)})…", k, len(labels))
            if k == self._op_index:
                an = self._analyzer_ready()
            else:
                an, _ = self._build_analyzer(self._make_run(pt.psf))
            prims = [p for p in an.primitives if p.inst not in drop]
            system = build_mna(prims, an.flat.ground, probe, an._alias)
            per_point.append(evaluate_suggestions(system, probe,
                                                  suggestions))
        out = []
        for j in range(len(suggestions)):
            rows = [per_point[k][j] for k in range(len(labels))]
            flats = [r["flat_db"] for r in rows]
            mss = [r["ms"] for r in rows]
            pms = [r["pm_deg"] for r in rows]
            kf = max(range(len(rows)), key=lambda k: flats[k])
            km = max(range(len(rows)), key=lambda k: mss[k])
            if any(p is None for p in pms):
                # a corner with no unity crossing is not a working amp
                kp = next(k for k, p in enumerate(pms) if p is None)
                worst_pm = None
            else:
                kp = min(range(len(rows)), key=lambda k: pms[k])
                worst_pm = pms[kp]
            out.append({
                "labels": labels, "points": rows,
                "worst_flat_db": flats[kf], "worst_flat_label": labels[kf],
                "worst_pm_deg": worst_pm, "worst_pm_label": labels[kp],
                "worst_ms": mss[km], "worst_ms_label": labels[km]})
        return out

    def suggest_multi_compensation(self, probe: str, *, goal: str = "pm",
                                   k_max: int = 2, exclude=(),
                                   candidates=None, progress=None, **kw):
        """Grow a MULTI-branch (nested-Miller / NMC) compensation network at
        the probe, one OP-invariant branch at a time (analysis.compensate.
        suggest_multi_compensation): each step installs the least-area branch
        that most improves the goal given those already placed, the joint
        effect exact at every step (rank-k pole locus + Woodbury loop gain).
        Growth stops when the goal is met or a further branch would not pay
        its area. Use when one branch cannot reach the target -- otherwise it
        returns a single-branch network, same as suggest_compensation.

        `exclude`: existing compensation instances to strip first (the
        re-compensate workflow). Returns a MultiSuggestion (.describe()
        renders it). Not cached (multi-dimensional search; call directly)."""
        from .analysis.compensate import \
            suggest_multi_compensation as _multi
        from .engine.mna import build_mna

        an = self._analyzer_ready()
        prims = [p for p in an.primitives if p.inst not in set(exclude)]
        system = build_mna(prims, an.flat.ground, probe, an._alias)
        # the search itself is numeric (Woodbury + circle rooting); its
        # symbolic prelude (T0, the pole scale, the candidate screen) is
        # what costs, and it depends only on the circuit -- so serve it
        # from the session cache, keyed on the content fingerprint. A
        # re-run after a goal/target change then pays no determinants.
        return _multi(system, probe, goal=goal, k_max=k_max,
                      candidates=candidates,
                      torn=(prims, an.flat.ground, None),
                      cache=self._tear_cache, progress=progress, **kw)

    def _guard_cost(self, inp, out, keep, max_seconds) -> None:
        """Refuse a solve we can see will not finish, or not within the
        caller's budget, instead of hanging.

        * hybrid/numeric -> interpolation or the expansion by minors,
          both priced by the estimate; refused only over a budget the
          caller gave. 250 s of hybrid solving is a result, not a hang.
        * keep=ALL that the expansion by minors takes (estimate path
          'expand') -> priced as well (analysis/direct_cost.py), with
          the reading of the answer that the Result does after the
          solve. It ends, fast or slow: an answer too large for the
          memory budget is an error within seconds. So it is gated
          like a hybrid solve.
        * keep=ALL whose plan the expansion declines -> the fraction-
          field determinant, which no model prices and which does not
          finish past a small symbol space. Judged on `grid_size` and
          refused even with no budget.
        """
        if max_seconds is None and not is_all(keep):
            return
        try:
            est = self._analyzer_ready().estimate_solve_time(inp, out, keep)
        except Exception:
            return                      # an estimate is a courtesy, never a gate

        if is_all(keep):
            secs = _expansion_seconds(est)
            if secs is not None:
                if max_seconds is None or secs <= max_seconds:
                    return
                raise SolveTooLarge(
                    f"{inp} → {out}, fully symbolic (keep=ALL): estimated "
                    f"{secs:.0f} s for the expansion by minors and the "
                    f"reading of its ~{est.terms:.3g} terms, over the "
                    f"{max_seconds:.0f} s budget.\n"
                    f"Use suggest_keep()/plan_keep() to pick a keep set, "
                    f"keep=[] for a numeric solve, or pass max_seconds=None "
                    f"to insist.")
            if est.grid_size <= _SYMBOLIC_GRID_LIMIT:
                return
            raise SolveTooLarge(
                f"{inp} → {out}, fully symbolic (keep=ALL): {len(est.kept_names)} "
                f"symbols, symbol space {est.grid_size:.3g}, and the expansion "
                f"by minors declines this matrix. The fraction-field determinant "
                f"left does not finish at this size.\n"
                f"Use suggest_keep()/plan_keep() to pick a keep set, or keep=[] "
                f"for a numeric solve.")

        if est.seconds is None or est.seconds <= max_seconds:
            return
        raise SolveTooLarge(
            f"{inp} → {out}, keep={list(keep)}: estimated {est.seconds:.0f} s "
            f"(grid {est.grid_size:,}), over the {max_seconds:.0f} s budget.\n"
            f"Use suggest_keep()/plan_keep() to trim the keep set, or pass "
            f"max_seconds=None to run it anyway.")

    def simplify(self, inp: str, out: str, keep=ALL, *,
                 mag_db: float = 1.0, phase_deg: float = 5.0,
                 reference: bool = True, fmin: float = 1e3, fmax: float = 1e9,
                 points: int = 400, progress=None,
                 opened=None) -> Result:
        """Error-budgeted simplification of tf(inp, out, keep): prune negligible
        terms within `mag_db`/`phase_deg`. The Result carries the achieved error
        and the term count before/after pruning. opened as for solve."""
        key = self._key("simplify", inp, out, norm_keep(keep),
                        mag_db, phase_deg, float(fmin), float(fmax),
                        self._opened_key(opened))
        if key not in self._cache:
            self._refuse_opened_input(inp, opened)
            H = self._analyzer_for(opened).tf(inp, out, keep=keep,
                                              progress=progress)
            Hs = H.simplify(mag_tol_db=mag_db, phase_tol_deg=phase_deg,
                            fmin=fmin, fmax=fmax)
            r = self._assemble(Hs, inp, out, keep,
                               reference=reference and not opened,
                               fmin=fmin, fmax=fmax, points=points)
            r.loop_state = self._loop_state(opened)
            r.opened = opened or None
            r.simplified = True
            r.mag_err_db = float(Hs.achieved_mag_err_db)
            r.phase_err_deg = float(Hs.achieved_phase_err_deg)
            r.n_terms_full = _n_terms(H)
            r.band_fmin, r.band_fmax = float(fmin), float(fmax)
            self._cache[key] = r
        return self._cache[key]

    def order_certificate(self, inp: str, out: str, fmin: float,
                          fmax: float):
        """Loewner order certificate over [fmin, fmax]: how much order
        the band demands at a tolerance, from one cached wide numeric
        sweep (milliseconds per call after the first). See
        analysis/certificate.py — ships the doublet caveat."""
        from .analysis.certificate import order_certificate as _cert

        base = self.solve(inp, out, keep=[], reference=False,
                          fmin=1.0, fmax=1e10, points=800)
        return _cert(base.freqs, base.h, fmin, fmax,
                     poles_hz=base.poles_hz, zeros_hz=base.zeros_hz)

    def _certificate_details(self, r, inp, out, fmin, fmax, eps_eq,
                             n_sel, label="", cert=None,
                             cap=None) -> list[str]:
        """The order-certificate verdict + doublet caveat, shared by the
        anchored and strategy reduce reports (and the impedance lowest
        order, which brings its own certificate). Advisory: a
        certificate failure never breaks the solve that earned it.
        `cap` is the contract's order cap: when the band demands more
        than it admits, the detail says the model is the designer's
        approximation rather than calling the cap order-optimal."""
        try:
            if cert is None:
                cert = self.order_certificate(inp, out, fmin, fmax)
            r.certificate = cert
            k = cert.order_at(eps_eq)
            if cap is not None and k > cap and n_sel >= cap:
                at = f" at {label}" if label else " at this tolerance"
                det = [f"capped at {cap} below the order {k} this band "
                       f"needs{at} — the {cap}-reactance model is the "
                       f"designer's approximation, and its miss is "
                       f"measured above"]
            elif n_sel <= k:
                det = [f"order-optimal for this band ({label})" if label
                       else "order-optimal for this band"]
            else:
                at = (f" for this band at {label}" if label
                      else " at comparable tolerance")
                det = [f"an abstract order-{k} fit exists{at}; physical "
                       f"elements need {n_sel} — the cost of named "
                       f"components"]
            if cert.doublets:
                d = cert.doublets[0]
                det.append(
                    f"pole/zero doublet near {eng(d[0], 'Hz')} "
                    f"(separation {d[2]:.1%}) — doublets affect "
                    f"settling, not this frequency response")
            return det
        except Exception:
            return []

    def reduce_solve(self, inp: str, out: str, keep=ALL, *,
                     tol_db: float = 0.5, max_elements: int | None = None,
                     mag_db: float = 1.0, phase_deg: float = 5.0,
                     reference: bool = True, fmin: float = 1e3, fmax: float = 1e7,
                     floor_db: float = 60.0,
                     floor_abs_db: float | None = None,
                     eps: float | None = None,
                     strategy: str | None = None,
                     strategy_opts: dict | None = None,
                     points: int = 400, progress=None,
                     note=None, opened=None) -> Result:
        """Reduced-ORDER symbolic solve: keep only the reactances that shape H(s)
        over [fmin, fmax] (within tol_db), drop the rest, then collapse the
        coefficients with simplify. This lowers the pole count -- which Simplify
        alone never does -- to reach the textbook 2nd-order Miller form.

        The Result records the reactances kept and the reduced model's band error
        vs the FULL model in mag_err_db, and lists them in warnings. That error is
        the real cost of the lower order -- report it, do not hide it.
        """
        opts = dict(strategy_opts or {})
        key = self._key("reduce", inp, out, norm_keep(keep), tol_db,
                        max_elements, mag_db, phase_deg, fmin, fmax,
                        floor_db, floor_abs_db, eps, strategy,
                        tuple(sorted(opts.items())),
                        self._opened_key(opened))
        if key not in self._cache:
            from .analysis.criteria import make_criterion

            self._refuse_opened_input(inp, opened)
            an = self._analyzer_for(opened)
            # ONE criterion object carries the tolerance contract's math
            # (used by the pursuit, see analysis/criteria.py) AND its
            # language (the strip headline, the Summary details, the
            # score units) -- the two halves can no longer drift.
            opts = dict(opts)
            share = opts.pop("simplify_share", None)
            crit = make_criterion(strategy=strategy, strategy_opts=opts,
                                  eps=eps, tol_db=tol_db)
            if max_elements is not None and crit.cap is not None:
                crit.cap = max_elements
            if crit.name:            # anchored or a strategy: the
                # collapse budgets derive from the SAME contract
                mag_db, phase_deg = crit.collapse_budgets()
            H, red = an.reduced_tf(inp, out, keep, tol_db=tol_db,
                                   fmin=fmin, fmax=fmax,
                                   max_elements=max_elements,
                                   floor_db=floor_db,
                                   floor_abs_db=floor_abs_db,
                                   phase_tol_deg=phase_deg,
                                   eps=eps, strategy=strategy,
                                   strategy_opts=opts,
                                   progress=progress, note=note)
            from .phases import SIMPLIFYING, announce

            announce(note, SIMPLIFYING)
            Hs, simp = _simplify_on_budget(H, crit, red, mag_db,
                                           phase_deg, fmin, fmax, share)
            # the coefficient snap: the leading numeral of the DC gain
            # (a collapsed ratio of unkept parameters on the path) goes
            # to exactly 1 when the snapped form still meets the
            # contract against the FULL response -- one more measured
            # approximation, never a cosmetic rounding
            Hs, snap_k, snap_err, band_err, red_err = _snap_on_band(
                Hs, crit, red,
                lambda: self.solve(inp, out, [], opened=opened))
            r = self._assemble(Hs, inp, out, keep,
                               reference=reference and not opened,
                               fmin=fmin, fmax=fmax, points=points)
            r.loop_state = self._loop_state(opened)
            r.opened = opened or None
            if opened and r.h_ref is None:
                # the run's AC curve is the closed loop's, so an opened
                # result had none and the Error tab stood empty
                # (usability rerun): it is read against its own exact
                # solution, as the impedance reduction is
                try:
                    ex = self.solve(inp, out, [], opened=opened)
                    r.h_ref = np.asarray(getattr(
                        ex.tf, "numeric_min", ex.tf.numeric)(r.freqs))
                    r.ref_label = "exact, loop open"
                except Exception:                 # noqa: BLE001
                    pass
            r.snap_factor = float(snap_k)
            r.simplified = True
            r.reduced_order = True
            r.reactances_kept = _reactances_kept(red)
            # the explanations read the model this result was solved on
            r.zeroed = tuple(red.zeroed)
            # the normalized score travels beside mag_err_db with its
            # unit named; mag_err_db itself is ALWAYS a genuine dB figure
            score, s_unit, mag_err = crit.score_fields(
                band_err, _fallback_db(
                    crit, Hs, red, float(Hs.achieved_mag_err_db),
                    lambda: self.solve(inp, out, [], opened=opened)))
            if score is not None:
                r.band_score, r.band_score_unit = score, s_unit
            r.mag_err_db = float(mag_err)
            r.phase_err_deg = float(Hs.achieved_phase_err_deg)
            r.n_terms_full = _n_terms(H)
            r.band_fmin, r.band_fmax = float(fmin), float(fmax)
            ls = str(r.loop_state or "")
            if getattr(crit, "name", "") == "stability" \
                    and ls.startswith("closed loop"):
                r.warnings.append(STABILITY_NO_LOOP.format(
                    what=f"this transfer is the {ls}"))
            if crit.name:
                if strategy is not None:
                    r.strategy = strategy
                else:
                    r.eps = float(eps)
                    r.anchor = float(red.anchor)
                r.enforced_fmin, r.enforced_fmax = float(fmin), float(fmax)
                # the strip gets ONE actionable line; everything else --
                # element names, criterion, certificate verdict, doublet
                # caveat -- lands in r.details, which only the Summary
                # renders
                r.warnings.insert(
                    0, crit.headline(red, band_err, fmin, fmax))
                det = crit.details(red, band_err, fmin, fmax)
                det += self._certificate_details(
                    r, inp, out, fmin, fmax, crit.eps_equivalent(),
                    len(red.kept),
                    label=(f"{eps:.0%}" if crit.name == "anchored"
                           else ""), cap=crit.cap)
                r.details = det
            else:
                if red.sig_hi:                 # the ENFORCED sub-band
                    r.enforced_fmin = float(red.sig_lo)
                    r.enforced_fmax = float(red.sig_hi)
                r.warnings.insert(
                    0, crit.headline(red, band_err, fmin, fmax,
                                     tol_db=tol_db))
            if snap_err is not None:
                r.details.append(
                    f"coefficient snap: the DC gain's leading numeral "
                    f"{snap_k:.4g} (a collapsed ratio of unkept parameters "
                    f"on the path) divided out -- a uniform {snap_err:.3g} "
                    f"dB shift, measured within the budget against the full "
                    f"response")
            _note_displayed(r, crit, red, band_err, red_err, simp)
            _flag_unstable_model(
                r, lambda: self.solve(inp, out, [], opened=opened))
            self._cache[key] = r
        return self._cache[key]

    def rank_symbols(self, inp: str, out: str, *, metric: str = "complex",
                     fmin: float | None = None, fmax: float | None = None,
                     opened=None):
        """Band-sensitivity ranking for keep-set selection: a list of
        (name, score, peak_Hz) descending. All numeric; no symbolic solve.
        `opened`: rank the circuit with that probe cut, as the solve
        will read it."""
        bs = self._analyzer_for(opened).band_sensitivities(
            inp, out, metric=metric, fmin=fmin, fmax=fmax)
        return [(name, float(score), float(bs.peak_frequency(name)))
                for name, score in bs.rank(fmin, fmax)]

    #: the change each symbol is priced at by rank_keep
    RANK_STEP = 0.01
    #: rank_keep's sample density over the band
    RANK_PER_DECADE = 12

    def rank_singularities(self, *, inp: str | None = None,
                           out: str | None = None, probe: str | None = None,
                           zspec=None, strategy: str = "plain",
                           strategy_opts: dict | None = None,
                           fmin: float = 1.0, fmax: float = 1e10,
                           opened=None, top: int = 6):
        """The keep table's sections: the DC gain and each pole and zero
        the band and the allowed error need, each with the parameters
        that set it (analysis/singularities.py), lowest frequency first.

        A numeric lowest-order solve under the same strategy, tolerances
        and band as rank_keep finds the defining singularities; Explain
        the numbers, on the model that solve kept, gives every
        parameter's share in every coefficient, and a root's
        log-sensitivity follows from those. Returns [Singularity], or []
        for an impedance, which has no such reduction. Cached."""
        if zspec is not None:
            return []
        opts = dict(strategy_opts or {})
        key = self._key("singularities", inp, out, probe, strategy,
                        tuple(sorted((k, repr(v)) for k, v in opts.items())),
                        fmin, fmax, self._opened_key(opened), top)
        if key in self._cache:
            return self._cache[key]
        from .analysis.singularities import singularity_sections

        cap = opts.get("cap")
        if probe:
            r = self.loop_gain(probe, keep=[], form="lowest",
                               strategy=strategy, strategy_opts=opts,
                               band_fmin=fmin, band_fmax=fmax,
                               max_elements=cap)
            dc = "T0"
        else:
            r = self.reduce_solve(inp, out, [], strategy=strategy,
                                  strategy_opts=opts, fmin=fmin, fmax=fmax,
                                  max_elements=cap, opened=opened)
            dc = "A0"
        stories = self.explain_numerals(
            r.inp, r.out, keep=[], zeroed=tuple(getattr(r, "zeroed", ())),
            opened=None if probe else opened, top=10 ** 6, min_share=0.0)
        # a band-pass result's gain section is its in-band gain
        fg = getattr(r, "flat_gain", None)
        mid = fg is not None and fg.kind == "mid"
        out_ = singularity_sections(
            stories, dc_label=(dc[0] + "_mid") if mid else dc, top=top,
            gain_power=fg.m if mid else 0,
            gain_note=("in-band gain, " + fg.describe().split(", ", 1)[1])
            if mid else "")
        self._cache[key] = out_
        return out_

    def rank_keep(self, *, inp: str | None = None, out: str | None = None,
                  probe: str | None = None, zspec=None,
                  strategy: str = "plain", strategy_opts: dict | None = None,
                  fmin: float = 1.0, fmax: float = 1e10,
                  opened=None) -> list[tuple[str, float, float]]:
        """The keep table's ranking under the designer's own choices: a
        list of (name, score, peak_Hz), highest score first.

        The response is the one the tool solves: the loop gain at
        `probe`, the impedance `zspec`, or the transfer `inp` -> `out`
        with `opened` cut. Each symbol's score is the share of the
        allowed error that a 1 % change of it spends, priced by the
        same BandCriterion the approximation is judged by, built from
        `strategy` and `strategy_opts`, over [fmin, fmax]. The change
        is first order, from the exact derivative of the response at
        each sample. So the ranking follows the strategy, its
        tolerances and the band: under Stability the elements that
        move PM, GM and the crossing lead; under Gain & phase those
        that move the gain and phase inside the band, the ones that set
        the low-frequency gain among them. The closed-loop transfer
        ranked the loop gain's table before, where the feedback hid the
        conductances that set T0 (field report, a folded cascode: a gds
        owning 59 % of T0 sat low in the list).

        `peak_Hz` is where the symbol moves the response most. A
        strategy that cannot judge the response, Stability on a
        response without a crossing, falls back to Gain & phase with
        its default tolerances. Cached."""
        from .analysis.criteria import make_criterion

        opts = dict(strategy_opts or {})
        opts.pop("simplify_share", None)
        lo, hi = float(fmin), float(fmax)
        if not (lo > 0 and hi > lo):
            raise ValueError(f"rank_keep: bad band [{fmin}, {fmax}]")
        kind = ("loop", probe) if probe else (
            ("z", repr(zspec)) if zspec is not None else ("tf", inp, out))
        key = self._key("rank_keep", kind, strategy,
                        tuple(sorted(opts.items())), round(lo, 9),
                        round(hi, 3), self._opened_key(opened))
        if key in self._cache:
            return list(self._cache[key])
        n = max(8, int(round(self.RANK_PER_DECADE
                             * math.log10(hi / lo))) + 1)
        freqs = np.geomspace(lo, hi, n)
        H, atoms = self._rank_atoms(freqs, inp=inp, out=out, probe=probe,
                                    zspec=zspec, opened=opened)
        ok = np.isfinite(H) & (np.abs(H) > 0)
        if not ok.any() and opened and not probe:
            # the cut leaves no response to rank: rank the closed loop
            # rather than a column of zeros
            H, atoms = self._rank_atoms(freqs, inp=inp, out=out,
                                        zspec=zspec, opened=None)
            ok = np.isfinite(H) & (np.abs(H) > 0)
        rows = self._rank_score(make_criterion(strategy=strategy,
                                               strategy_opts=opts),
                                freqs, H, atoms, ok)
        if strategy != "plain" and not any(s > 0 for _, s, _ in rows):
            rows = self._rank_score(make_criterion(strategy="plain"),
                                    freqs, H, atoms, ok)
        self._cache[key] = list(rows)
        return rows

    def _rank_score(self, crit, freqs, H, atoms, ok):
        """(name, score, peak_Hz) rows, sorted: the criterion's score of
        the response with one symbol changed by RANK_STEP, ties broken
        by the largest log-sensitivity in the band."""
        step = self.RANK_STEP
        f, h = freqs[ok], H[ok]
        rows = []
        for name, a in atoms.items():
            a = np.nan_to_num(np.asarray(a, dtype=complex)[ok])
            mag = np.abs(a)
            if not mag.size or not mag.any():
                rows.append((name, 0.0, float(np.sqrt(f[0] * f[-1]))
                             if f.size else 0.0, 0.0))
                continue
            try:
                sc = float(crit.score(f, h, h * (1.0 + step * a)))
            except Exception:                    # noqa: BLE001
                sc = 0.0
            if not np.isfinite(sc):
                sc = 1e6 if sc > 0 else 0.0
            i = int(np.argmax(mag))
            rows.append((name, sc, float(f[i]), float(mag[i])))
        rows.sort(key=lambda r: (-r[1], -r[3]))
        return [(n, s, p) for n, s, p, _ in rows]

    def _rank_atoms(self, freqs, *, inp=None, out=None, probe=None,
                    zspec=None, opened=None):
        """(H, {symbol: d ln H / d ln x}) on `freqs` for the response
        rank_keep prices: the loop gain at `probe` through the per-
        frequency solves the margin ledger uses, else a transfer or an
        impedance through the band analysis's Jacobi formula."""
        from .analysis.sensitivity import _band_core

        if probe:
            from .analysis import tianreads
            from .analysis.compensate import LoopGainUpdater
            from .analysis.stamps import collect_stamps
            from .engine.mna import build_mna

            an = self._analyzer_ready()
            system = build_mna(an.primitives, an.flat.ground, probe,
                               an._alias)
            upd = LoopGainUpdater(system, probe, freqs)
            T = np.asarray(upd.baseline(), dtype=complex)
            stamps, vals, _meta = collect_stamps(system, an.primitives,
                                                 an._alias)
            atoms = {k: np.zeros(len(freqs), dtype=complex) for k in vals}
            for m, f in enumerate(upd.freqs):
                if not (np.isfinite(T[m]) and T[m] != 0):
                    continue
                d = tianreads.dT_by_symbol(stamps, vals, 2j * np.pi * f,
                                           upd.Minv[m], upd.xv[m],
                                           upd.xi[m], upd.rows)
                for k, v in d.items():
                    if k in atoms:
                        atoms[k][m] = v * vals[k] / T[m]
            return T, atoms
        if zspec is not None:
            base = self._analyzer_for(opened) if opened else None
            an2, src, node = self._z_probe_analyzer(zspec, base)
            core = _band_core(an2, src, node, None, None, freqs=freqs)
        else:
            core = _band_core(self._analyzer_for(opened), inp, out, None,
                              None, freqs=freqs)
        H = np.where(core["valid"], core["H"], np.nan)
        return H, core["atoms"]

    def lumped_gmb(self) -> dict:
        """device -> "lumped" | "dropped (...)" under
        mos_model='lumped-gmb'; empty when separate. What the strip
        reports after the toggle."""
        return dict(self._analyzer_ready().lumped_gmb)

    def model_values(self, name: str) -> dict:
        """param -> the value the WORKING model uses for this device,
        after the match policy, the gmb lump and any reduction: what a
        symbol of it is worth in the next solve. Empty when the device
        has no live primitive (lumped away, reduced)."""
        out = {}
        try:
            prims = self._analyzer_ready().primitives
        except Exception:                        # noqa: BLE001
            return out
        for p in prims:
            if p.inst == name and p.value is not None                     and isinstance(p.value, (int, float)):
                out[p.param or p.kind] = float(p.value)   # a passive's
        return out                                        # value is its kind

    def device_op(self, name: str) -> dict:
        """The full OP record of one device (region, vds, vdsat, ... --
        the reporting metadata that never becomes a stamp), by CIN name."""
        for d in self._run.flat.devices:
            if d.name == name:
                return dict(self._run.op_data.get(d.sim_name) or {})
        return {}

    def impact_ionization_devices(self, tol: float = 0.005):
        """MOSFETs where the DC substrate (impact-ionization) current is a
        non-negligible fraction of Ids AND no gii conductance is modeled --
        the small-signal reconstruction is then INCOMPLETE for them (the
        r2r over-unity lesson: dcOpInfo's gm/gds/gmbs exclude the II
        derivatives the ac/stb linearization uses). Returns [(name, ratio)]
        for isub/ids >= tol, largest first -- a fast, pure-OP advisory; the
        exact gii still needs AC-injection identification."""
        out = []
        for d in self._run.flat.devices:
            if d.device_type != "mosfet":
                continue
            raw = self._run.op_data.get(d.sim_name) or {}
            isub = raw.get("isub", raw.get("iavl"))
            ids = raw.get("ids")
            try:
                ratio = abs(float(isub)) / abs(float(ids))
            except (TypeError, ValueError, ZeroDivisionError):
                continue
            if ratio < tol:
                continue
            params = d.params or {}
            has_gii = ("gii_d" in params or "gii_m" in params
                       or raw.get("gii_d") is not None)
            if not has_gii:
                out.append((d.name, ratio))
        out.sort(key=lambda t: -t[1])
        return out

    def op_values(self) -> dict[str, float]:
        """Operating-point value of every device symbol, name -> value (SI units:
        S for gm/gds, F for caps, ...). What each symbol IS numerically, for the
        ranking table. Device-level, so independent of input/output."""
        if getattr(self, "_op_values", None) is None:
            inp = self.suggested_input()
            src = self.sources()
            inp = inp or (src[0] if src else None)
            sysm = self._analyzer_ready().system(inp) if inp else None
            self._op_values = dict(sysm.values) if sysm is not None else {}
        return self._op_values
