"""The time model of the direct path (analysis/direct_cost.py): the
term count of the answer estimated from numeric determinants, the
constants of this machine measured and learned in the one Calibration
record, and the estimator pricing a planned expansion.
"""
import json
import os
import time
from dataclasses import replace

import pytest

from circuitinsight import ALL, Analyzer
from circuitinsight.analysis import direct_cost as dc
from circuitinsight.analysis import estimate as est
from circuitinsight.analysis.estimate import SolveEstimate
from circuitinsight.engine import polydet
from circuitinsight.engine.mna import build_mna

from test_polydet import KEEP12, RGC


@pytest.fixture
def cal():
    """A calibration of this machine to work on; every test leaves the
    process-wide model as it found it."""
    prev = est.get_calibration()
    base = replace(prev, platform=est._platform_id())
    est.set_calibration(base)
    yield base
    est.set_calibration(prev)


def _impedance_system(an, node):
    sysm = build_mna(an.primitives, an.flat.ground, None)
    k = sysm.node_index[node]
    sysm.z[k, 0] += 1
    return sysm, k


def test_term_count_from_numeric_determinants():
    """Parseval on the unit torus: the regulated cascode's output
    impedance has 67 terms over 150; a few hundred numeric determinants
    say so within a factor of two, before any polynomial is formed."""
    sysm, k = _impedance_system(Analyzer.from_cin(RGC), "vo")
    recip = tuple(sysm.symbols[n] for n in sysm.reciprocal)
    den, nums = polydet.estimate_terms(sysm.A, [sysm.z], [k], recip,
                                       draws=512)
    assert 75 < den < 300
    assert 33 < nums[0] < 134
    # the same draws, the same estimate
    again = polydet.estimate_terms(sysm.A, [sysm.z], [k], recip, draws=512)
    assert again[0] == den


def test_the_fully_symbolic_solve_is_priced(cal):
    an = Analyzer.from_cin(RGC)
    e = est.estimate_solve(an, "V1", "vo", ALL)
    assert e.path == "expand" and e.backend == "direct"
    assert e.path in SolveEstimate.MODELLED
    assert 0 < e.minors < 100
    assert 60 < e.terms < 600          # 46 + 150 for this transfer
    assert 0 < e.seconds < 5           # not the 5.2e5-point grid's hours
    assert "direct expansion" in str(e) and "minors" in str(e)


def test_a_hybrid_solve_is_bounded_by_its_grid(cal):
    an = Analyzer.from_cin(RGC)
    e = est.estimate_solve(an, "V1", "vo", KEEP12[:2])
    assert e.path == "expand"
    # two polynomials, one term per grid point and power of s at most
    assert e.terms <= 2 * e.grid_size * (e.s_degree + 1)
    full = est.estimate_solve(an, "V1", "vo", ALL)
    assert e.seconds < full.seconds


def test_a_declined_plan_stays_unmodelled(monkeypatch, cal):
    an = Analyzer.from_cin(RGC)
    monkeypatch.setattr(polydet, "MAX_MINORS", 3)
    e = est.estimate_solve(an, "V1", "vo", ALL)
    assert e.path == "direct" and e.minors is None and e.terms is None
    assert "not modelled" in str(e)
    monkeypatch.setattr(polydet, "HYBRID_PLAN_MINORS", 3)
    e = est.estimate_solve(an, "V1", "vo", KEEP12[:3])
    assert e.path == "interp" and e.minors is None


def test_calibration_measures_into_the_one_record(tmp_path, cal):
    path = tmp_path / "calibration.json"
    got = dc.calibrate_direct(force=True, cache_path=path, sections=(4, 6),
                              long_ladder=40)
    assert got.n_samples_direct == 3 and got.n_obs_direct == 0
    for name in ("c_conv", "c_minor", "c_ring", "c_prod", "c_handover"):
        assert getattr(got, name) > 0
    # the interpolation model's numbers ride along untouched
    assert (got.a_serial, got.k_parallel) == (cal.a_serial, cal.k_parallel)
    assert est.get_calibration() is got
    # one file holds both models
    stored = json.loads(path.read_text())
    assert stored["c_handover"] == got.c_handover and "a_serial" in stored
    assert est.load_calibration(path) == got
    # measured constants are kept, not re-measured
    assert dc.calibrate_direct(cache_path=path) is got
    # and forgotten with the rest, back to the built-in values
    est.flush_calibration(path)
    assert not path.exists()
    assert est.get_calibration().n_samples_direct == 0
    assert est.get_calibration().c_handover == est._DEFAULT_CAL.c_handover


def test_a_calibration_file_without_the_direct_constants_still_loads(
        tmp_path, cal):
    """A record written before the direct model existed carries none of
    its fields: it loads, with the built-in constants."""
    old = {k: v for k, v in
           json.loads(json.dumps(est.asdict(cal))).items()
           if not (k.startswith("c_") or k.endswith("_direct"))}
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps(old))
    loaded = est.load_calibration(path)
    assert loaded is not None and loaded.n_samples_direct == 0
    assert loaded.c_ring == est._DEFAULT_CAL.c_ring
    # a record of another version of the model keeps its interpolation
    # constants and drops the direct ones, whose units may differ
    stale = dict(est.asdict(cal), direct_model=1, c_minor=1.0,
                 n_samples_direct=3, a_serial=4.5)
    path.write_text(json.dumps(stale))
    loaded = est.load_calibration(path)
    assert loaded.a_serial == 4.5
    assert loaded.c_minor == est._DEFAULT_CAL.c_minor
    assert loaded.n_samples_direct == 0 and loaded.direct_model == 2


def test_learning_corrects_each_constant_from_its_own_phase(tmp_path, cal):
    path = tmp_path / "calibration.json"
    base = replace(cal, n_obs_direct=0)
    est.set_calibration(base)
    record = {"backend": "direct", "entry_terms": 100, "minors": 50,
              "terms": 10_000, "factors": 6.0, "products": 80, "dim": 20,
              # conversion and walk too short to time; the ring three
              # times slower than its constants say, the hand-over half
              "t_conv": 0.001, "t_walk": 0.001,
              "t_ring": 3 * (base.c_ring * 10_000 + base.c_prod * 80 * 20),
              "t_sympy": 0.5 * base.c_handover * 10_000 * (1 + 6.0)}
    got = dc.observe_direct(record, path=path)
    assert got.n_obs_direct == 1
    assert got.c_conv == base.c_conv and got.c_minor == base.c_minor
    assert got.c_ring == pytest.approx(3 * base.c_ring)
    assert got.c_prod == pytest.approx(3 * base.c_prod)
    assert got.c_handover == pytest.approx(0.5 * base.c_handover)
    # the interpolation model learned nothing from a direct solve
    assert got.k_serial == base.k_serial and got.n_obs_serial == base.n_obs_serial
    assert est.load_calibration(path) == got
    # later observations move by a bounded weight, not all the way
    again = dc.observe_direct(record, path=path)
    assert base.c_ring < again.c_ring < 3.5 * got.c_ring
    # a record of another solver, or none, teaches nothing
    assert dc.observe_direct({"backend": "qq"}, path=path) is again
    assert dc.observe_direct(None, path=path) is again


@pytest.mark.skipif(os.environ.get("CI") == "true",
                    reason="a wall-clock model against a fresh install's "
                           "clock: GitHub's Ubuntu runner and the snapshot "
                           "gate measured the calibration slow and the "
                           "solve fast, 8 to 10x apart")
def test_the_estimate_tracks_a_real_solve(tmp_path, cal):
    """Calibrated on two small ladders, the model is asked about a
    larger one (1 598 terms) and then held to the wall clock: within a
    factor of five, the term estimate's factor of two included."""
    dc.calibrate_direct(force=True, cache_path=tmp_path / "c.json",
                        sections=(5, 7), long_ladder=40)
    an = Analyzer.from_cin(est._ladder_cin(8))
    e = est.estimate_solve(an, "Vin", "n8", ALL)
    assert e.path == "expand" and 800 < e.terms < 3200
    t0 = time.perf_counter()
    an.tf("Vin", "n8", keep=ALL)
    actual = time.perf_counter() - t0
    assert actual / 5 < e.seconds < actual * 5


def test_the_solve_record_carries_what_the_model_learns_from():
    from circuitinsight.engine import interp

    an = Analyzer.from_cin(RGC)
    an.impedance("vo", keep=ALL)
    rec = interp.LAST_SOLVE
    assert rec["backend"] == "direct"
    assert rec["terms"] == 217 and rec["n_eff"] == 3
    assert rec["minors"] > 0 and rec["entry_terms"] > 0
    assert rec["dim"] == 7 and rec["products"] >= rec["minors"]
    assert 3 < rec["factors"] < 5      # three entries and a power of s
    for phase in ("t_conv", "t_walk", "t_ring", "t_sympy"):
        assert rec[phase] >= 0


def test_the_keep_planner_holds_the_answer_to_a_size(cal):
    """Every solve of the regulated cascode fits a 5 s budget, so time
    no longer bounds the plan; `max_terms` does. The estimate's term
    count for a hybrid solve is a bound, so the planner counts exactly
    when the bound passes the limit, and the count only grows."""
    an = Analyzer.from_cin(RGC)
    free = an.plan_keep("V1", "vo", 5.0)
    assert len(free.keep) >= 12 and free.max_terms is None
    held = an.plan_keep("V1", "vo", 5.0, max_terms=60)
    assert 0 < len(held.keep) < len(free.keep)
    assert held.keep == free.keep[:len(held.keep)]       # the same ranking
    assert held.estimate.terms <= 60 and held.max_terms == 60
    assert "60 terms" in held.report()
    # the next symbol would have passed the limit
    one_more = free.keep[:len(held.keep) + 1]
    assert est._exact_terms(an, "V1", "vo", one_more) > 60
