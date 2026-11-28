"""Time model of the direct path: the expansion by minors over a
polynomial ring (engine/polydet.py).

The interpolation solver is priced by counting numeric determinants.
The expansion has no such count; its time is the sum of four phases,
each proportional to a size that is known, or can be estimated, before
the solve:

    conversion   entries of the matrix to ring polynomials    ~ entry terms
    plan walk    line choices on the sparsity pattern         ~ minors
    ring         products, sums and the final GCD             ~ result terms
                                                                + products
    hand-over    the two polynomials as sympy expressions     ~ result terms
                                                                x (1 + factors)

The entry terms and the minor count come exactly from the planned job.
The number of result terms is the unknown: it is estimated from a few
hundred numeric determinants at random points of the unit torus
(polydet.estimate_terms, Parseval's identity), within a factor of two
on the circuits measured. The hand-over is the largest phase of every
solve of more than a thousand terms.

    seconds = c0 + c_conv E + c_minor M n + c_ring T + c_prod P n
              + c_handover T (1 + d)

with E entry terms, M minors, P entry-times-minor products of the plan,
n unknowns, T result terms and d factors per term
(Calibration.predict_direct). On a hand circuit the plan is a few dozen
products and the ring's time is the answer's terms; on a 30-unknown
amplifier with the charge-matrix capacitance model the plan is 100 000
products of small polynomials with long rational coefficients, and
they are the ring's time whatever the keep set. A minor's walk scans
the matrix's lines and a product's numbers are as long as the depth
that formed them, so both are priced per unknown: measured 0.4 us per
minor and unknown, and 0.2 to 0.3 us per product and unknown, on
ladders of 60 to 200 sections and on the folded cascode. The five
constants are this machine's
and live in the one Calibration record beside the interpolation
model's: built-in defaults, calibrate_direct() for a one-off
measurement on two ladders (calibrate() runs it), and observe_direct()
to learn from every real solve, which times its own phases
(CramerJob.stats). Measured on an idle machine on the eleven solves of
surveys/Hand analysis/synap/estimate_check.py, 68 to 129 000 terms:
0.1 to 0.4 ms per entry term, 4 to 9 us per term in the ring on the
answers of more than a thousand terms, 0.35 to 0.45 us per product and
unknown on the folded cascode, 0.9 to 1.8 us per term and factor in the
hand-over; the calibration ladders give 0.36 us per minor and unknown.
With the built-in constants the estimate is 0.8 to 2.2 times the wall
clock on those that take more than 0.05 s, and 0.03 s or less on the
others.
"""
from __future__ import annotations

import math
from dataclasses import replace

from .estimate import (Calibration, get_calibration, save_calibration,
                       set_calibration)

#: a phase shorter than this is timer noise and fixed overhead; it
#: teaches nothing about the per-unit constant
_MIN_PHASE_S = 0.003
#: one observation may move a constant by at most this factor
_OBS_CLAMP = 10.0
#: the learning rate floors here, so the model follows a machine that
#: changes
_OBS_MIN_WEIGHT = 0.15
#: numeric determinants behind one term-count estimate
_DRAWS = 256


# ------------------------------------------------------------ calibration
def _ladder_stats(n: int, keep=None) -> dict:
    """Phase sizes and times of the n-section RC ladder: fully symbolic,
    or with only `keep` symbolic and the rest numeric."""
    from ..analyzer import Analyzer
    from ..engine.mna import _direct_job, hybrid_split
    from .estimate import _ladder_cin

    an = Analyzer.from_cin(_ladder_cin(n))
    system = an.system("Vin")
    A = system.A if keep is None \
        else system.A.xreplace(hybrid_split(system, keep)[0])
    job = _direct_job(A, [system.z], [system.node_index[f"n{n}"]], system)
    job.solve()
    return dict(job.stats, minors=job.n_minors, products=job.n_products)


def calibrate_direct(force: bool = False, cache_path=None,
                     sections: tuple = (6, 8),
                     long_ladder: int = 120) -> Calibration:
    """Measure the five constants of the direct path on this machine,
    install them in the active Calibration and cache it. Two fully
    symbolic RC ladders, 234 and 1 598 terms at the default sizes, each
    timing its own phases, give four of them. The fifth, the time per
    product of a large plan, comes from a long ladder with one symbol
    kept: a few terms in the answer, hundreds of products of small
    polynomials with long rational coefficients. About a second.

    Without force, constants that were already measured are kept."""
    cal = get_calibration()
    if not force and cal.n_samples_direct > 0:
        return cal
    _ladder_stats(sections[0])                    # imports, ring, caches
    runs = [_ladder_stats(n) for n in sections]
    tot = {k: sum(r[k] for r in runs) for k in
           ("entry_terms", "minors", "terms", "t_conv", "t_walk", "t_ring",
            "t_sympy")}
    handed = sum(r["terms"] * (1.0 + r["factors"]) for r in runs)
    c_ring = tot["t_ring"] / tot["terms"]
    # the walk and the products are timed on the long ladder: the small
    # ladders' plans are a few dozen minors, below the timer
    long = _ladder_stats(long_ladder, keep=["R1"])
    n = long["dim"]
    # what the long ladder's ring phase spent beyond its few terms; at
    # least a fifth of it, so timer noise cannot drive the constant to 0
    c_prod = max(long["t_ring"] - c_ring * long["terms"],
                 0.2 * long["t_ring"]) / (long["products"] * n)
    cal = replace(get_calibration(),
                  c_conv=tot["t_conv"] / tot["entry_terms"],
                  c_minor=long["t_walk"] / (long["minors"] * n),
                  c_ring=c_ring, c_prod=c_prod,
                  c_handover=tot["t_sympy"] / handed,
                  n_samples_direct=len(runs) + 1, n_obs_direct=0)
    set_calibration(cal)
    save_calibration(cal, cache_path)
    return cal


def _toward(c: float, measured: float, w: float) -> float:
    """Geometric step of weight w from c toward the measured value, the
    move bounded by _OBS_CLAMP: solve times are ratios, not offsets."""
    ratio = min(max(measured / c, 1.0 / _OBS_CLAMP), _OBS_CLAMP)
    return c * math.exp(w * math.log(ratio))


def observe_direct(record: dict | None, path=None) -> Calibration:
    """Learn from a finished direct solve. `record` is its solve record
    (engine.interp.LAST_SOLVE), which carries the sizes and the measured
    seconds of each phase, so every constant is corrected against its
    own measurement and an error of the term estimate teaches nothing
    wrong. Phases too short to time are skipped."""
    cal = get_calibration()
    if not record or record.get("backend") != "direct" \
            or "t_sympy" not in record:
        return cal
    new = replace(cal)
    w = max(_OBS_MIN_WEIGHT, 1.0 / (cal.n_obs_direct + 1))
    learned = False
    dim = record.get("dim", 1)
    for const, t_key, n_key, per in (("c_conv", "t_conv", "entry_terms", 1),
                                     ("c_minor", "t_walk", "minors", dim)):
        t, n = record.get(t_key, 0.0), record.get(n_key, 0) * per
        if t >= _MIN_PHASE_S and n > 0:
            setattr(new, const, _toward(getattr(cal, const), t / n, w))
            learned = True
    # the ring phase is one measurement for two constants: both move in
    # proportion, by the bounded step toward measured over predicted
    t = record.get("t_ring", 0.0)
    predicted = (cal.c_ring * record.get("terms", 0)
                 + cal.c_prod * record.get("products", 0) * dim)
    if t >= _MIN_PHASE_S and predicted > 0:
        scale = _toward(1.0, t / predicted, w)
        new.c_ring, new.c_prod = cal.c_ring * scale, cal.c_prod * scale
        learned = True
    t, n = record.get("t_sympy", 0.0), record.get("terms", 0)
    if t >= _MIN_PHASE_S and n > 0:
        handed = n * (1.0 + record.get("factors", 0.0))
        new.c_handover = _toward(cal.c_handover, t / handed, w)
        learned = True
    if not learned:
        return cal
    new.n_obs_direct = cal.n_obs_direct + 1
    set_calibration(new)
    save_calibration(new, path)
    return new


# --------------------------------------------------------------- pricing
_TERMS_CACHE: dict = {}                 # circuit -> estimated terms


def _circuit_key(system, k: int) -> tuple:
    return (tuple(system.unknowns), k,
            tuple(sorted(system.stamp_counts.items())),
            tuple(i for i, e in enumerate(system.A) if e != 0),
            tuple(i for i, e in enumerate(system.z) if e != 0))


def symbolic_terms(system, k: int) -> float | None:
    """Estimated terms, numerator plus denominator, of the FULLY symbolic
    transfer to unknown k. A property of the circuit, not of the keep
    set, so it is estimated once per circuit and output."""
    key = _circuit_key(system, k)
    if key not in _TERMS_CACHE:
        from ..engine.polydet import PolyDetUnsupported, estimate_terms

        recip = tuple(system.symbols[n] for n in system.reciprocal
                      if n in system.symbols)
        try:
            den, nums = estimate_terms(system.A, [system.z], [k], recip,
                                       draws=_DRAWS)
            val = den + nums[0]
        except (PolyDetUnsupported, ArithmeticError, ValueError):
            val = None
        if len(_TERMS_CACHE) >= 32:
            _TERMS_CACHE.pop(next(iter(_TERMS_CACHE)))
        _TERMS_CACHE[key] = val
    return _TERMS_CACHE[key]


def price(system, job, k: int, *, kept: int | None, grid: int,
          s_degree: int) -> tuple[float, float]:
    """(seconds, terms) for the planned expansion `job` of the transfer
    to unknown k. `kept` is the number of kept symbols of a hybrid
    solve, None for the fully symbolic one.

    A hybrid solve merges the terms of the fully symbolic answer: its
    two polynomials hold at most one term per grid point and power of
    s, and at most the fully symbolic count. Its terms carry at most
    one factor per kept symbol."""
    dense = 2.0 * grid * (s_degree + 1)
    full = symbolic_terms(system, k)
    factors = job.n_eff + 1                      # the entries and s^k
    if kept is None:
        terms = full if full is not None else dense
    else:
        terms = dense if full is None else min(full, dense)
        factors = min(job.n_eff, kept) + 1
    terms = max(terms, 2.0)
    seconds = get_calibration().predict_direct(
        job.stats["entry_terms"], job.n_minors, terms, factors,
        job.n_products, job.stats["dim"])
    return seconds, terms
