"""The direct symbolic path: Cramer's rule by minors over a polynomial
ring (engine/polydet.py).

The field case is the regulated cascode of Sackinger and Guggenbuhl
(JSSC 1990): three transistors, 19 small-signal symbols, a 7x7 MNA
matrix. The fraction-field determinant did not finish it in ten
minutes; the paper's authors had the result from SYNAP in 1990.
"""
import time
from pathlib import Path

import pytest
import sympy as sp

from circuitinsight import ALL, Analyzer
from circuitinsight.engine import polydet
from circuitinsight.engine.mna import MnaError, S, build_mna, solve_tf

GOLDEN = Path(__file__).resolve().parent / "golden" / "circuits"


def _mos(name, d, g, s, b, gm, gds, cgs, cgd, cdb):
    return {"name": name, "device_type": "mosfet",
            "terminals": {"d": d, "g": g, "s": s, "b": b},
            "params": {"polarity": "n", "gm": gm, "gds": gds,
                       "cgs": cgs, "cgd": cgd, "cdb": cdb}}


# Fig. 1 of the paper with the transistor model of Fig. 4 and Table I
RGC = {
    "cin_version": "0.1",
    "design": {"name": "rgc", "source": {"kind": "hand"}},
    "top": "main",
    "ground": ["0"],
    "definitions": {"main": {"ports": [], "instances": [
        {"name": "V1", "device_type": "vsource",
         "terminals": {"p": "vi", "n": "0"}},
        {"name": "VDD", "device_type": "vsource",
         "terminals": {"p": "vdd", "n": "0"}},
        _mos("T1", "x", "vi", "0", "0", "205u", "5.1u", "44f", "8.4f", "58f"),
        _mos("T2", "vo", "g2", "x", "x", "222u", "3.5u", "44f", "8.4f", "30f"),
        {"name": "Cb2", "device_type": "capacitor",
         "terminals": {"p": "x", "n": "vdd"}, "params": {"c": "78f"}},
        _mos("T3", "g2", "x", "0", "0", "33u", "0.3u", "44f", "8.4f", "44f"),
        {"name": "Roi", "device_type": "resistor",
         "terminals": {"p": "g2", "n": "vdd"}, "params": {"r": "6.25Meg"}},
        {"name": "Coi", "device_type": "capacitor",
         "terminals": {"p": "g2", "n": "vdd"}, "params": {"c": "2.7f"}},
        {"name": "Gmi", "device_type": "vccs",
         "terminals": {"p": "vdd", "n": "g2", "cp": "vdd", "cn": "0"},
         "params": {"gm": "0.29u"}},
    ]}},
}


def _terms(expr):
    n, d = sp.fraction(sp.together(expr))
    return (len(sp.Add.make_args(sp.expand(n))),
            len(sp.Add.make_args(sp.expand(d))))


def _same(a, b):
    na, da = sp.fraction(sp.together(a))
    nb, db = sp.fraction(sp.together(b))
    return sp.expand(na * db - nb * da) == 0


def test_regulated_cascode_fully_symbolic():
    an = Analyzer.from_cin(RGC)
    assert len(an.system("V1").symbols) == 19
    t0 = time.perf_counter()
    Z = an.impedance("vo", keep=ALL)
    wall = time.perf_counter() - t0
    assert wall < 30                 # 0.1 s on a desktop; minutes before
    # the output impedance carries 16 of the 19 symbols: gm and cgs of
    # T1 and Gmi multiply the grounded vi and vdd
    assert len(Z.expr.free_symbols - {S}) == 16
    assert _terms(Z.expr) == (67, 150)
    # Table II and Table III of the paper
    assert abs(Z.numeric([1e-3])[0]) == pytest.approx(905.1e6, rel=1e-3)
    p = Z.poles()
    assert p[0].real == pytest.approx(-16.08e3, rel=2e-3)
    assert p[1].real == pytest.approx(-27.66e6, rel=2e-3)
    assert p[2].real == pytest.approx(-85.55e6, rel=2e-3)
    z = sorted(Z.zeros(), key=lambda r: r.imag)
    assert z[1] == pytest.approx(complex(-45.3e6, 71.3e6), rel=2e-3)


def test_every_symbol_by_name_is_the_symbolic_solve():
    """A keep list that leaves nothing to substitute is keep=ALL: it
    takes the direct path, not a 2^19-point interpolation grid."""
    an = Analyzer.from_cin(RGC)
    names = sorted(an.system("V1").symbols)
    t0 = time.perf_counter()
    Zn = an.impedance("vo", keep=names)
    assert time.perf_counter() - t0 < 30
    assert _same(Zn.expr, an.impedance("vo", keep=ALL).expr)


def test_resistance_comes_back_as_resistance():
    """1/R is carried as a conductance and turned back: the result is a
    ratio of integer-coefficient polynomials in R, already cancelled."""
    an = Analyzer.from_cin({
        "cin_version": "0.1",
        "design": {"name": "divider", "source": {"kind": "hand"}},
        "top": "main", "ground": ["0"],
        "definitions": {"main": {"ports": [], "instances": [
            {"name": "V1", "device_type": "vsource",
             "terminals": {"p": "vin", "n": "0"}},
            {"name": "R1", "device_type": "resistor",
             "terminals": {"p": "vin", "n": "out"}, "params": {"r": "1k"}},
            {"name": "R2", "device_type": "resistor",
             "terminals": {"p": "out", "n": "0"}, "params": {"r": "3k"}},
        ]}},
    })
    Z = an.impedance("out")
    R1, R2 = Z.symbols["R1"], Z.symbols["R2"]
    n, d = sp.fraction(Z.expr)
    assert n == R1 * R2 and d == R1 + R2
    H = an.tf("V1", "out")
    n, d = sp.fraction(H.expr)
    assert n == R2 and d == R1 + R2


@pytest.mark.parametrize("name,out", [("cs_amp", "vout"),
                                      ("source_follower", "vout"),
                                      ("cascode", "vout")])
def test_agrees_with_the_field_path(name, out, monkeypatch):
    an = Analyzer.from_cin(GOLDEN / f"{name}.cin.json")
    new = an.tf("V1", out, keep=ALL).expr
    monkeypatch.setattr(polydet, "MAX_MINORS", 0)   # the expansion declines
    old = an.tf("V1", out, keep=ALL).expr
    assert _same(new, old)
    # same normal form: coprime integer polynomials, same sign
    assert _terms(new) == _terms(old)
    assert sp.expand(sp.fraction(new)[1] - sp.fraction(old)[1]) == 0


def test_sympy_ring_gives_the_same_polynomials(monkeypatch):
    an = Analyzer.from_cin(RGC)
    flint_expr = an.impedance("vo").expr
    monkeypatch.setattr(polydet, "_make_ring", polydet._SympyRing)
    assert sp.expand(sp.fraction(an.impedance("vo").expr)[0]
                     - sp.fraction(flint_expr)[0]) == 0


def test_common_factor_is_cancelled():
    """An island the output cannot see multiplies numerator and
    denominator alike; the one GCD at the end removes it."""
    an = Analyzer.from_cin({
        "cin_version": "0.1",
        "design": {"name": "islands", "source": {"kind": "hand"}},
        "top": "main", "ground": ["0"],
        "definitions": {"main": {"ports": [], "instances": [
            {"name": "V1", "device_type": "vsource",
             "terminals": {"p": "vin", "n": "0"}},
            {"name": "R1", "device_type": "resistor",
             "terminals": {"p": "vin", "n": "out"}, "params": {"r": "1k"}},
            {"name": "C1", "device_type": "capacitor",
             "terminals": {"p": "out", "n": "0"}, "params": {"c": "1n"}},
            {"name": "R2", "device_type": "resistor",
             "terminals": {"p": "isl", "n": "0"}, "params": {"r": "2k"}},
            {"name": "C2", "device_type": "capacitor",
             "terminals": {"p": "isl", "n": "0"}, "params": {"c": "3n"}},
        ]}},
    })
    H = an.tf("V1", "out")
    R1, C1 = H.symbols["R1"], H.symbols["C1"]
    assert H.expr.free_symbols == {S, R1, C1}
    assert _same(H.expr, 1 / (1 + S * R1 * C1))


def test_singular_matrix_is_reported():
    an = Analyzer.from_cin({
        "cin_version": "0.1",
        "design": {"name": "loop", "source": {"kind": "hand"}},
        "top": "main", "ground": ["0"],
        "definitions": {"main": {"ports": [], "instances": [
            {"name": "V1", "device_type": "vsource",
             "terminals": {"p": "a", "n": "0"}},
            {"name": "V2", "device_type": "vsource",
             "terminals": {"p": "a", "n": "0"}},
            {"name": "R1", "device_type": "resistor",
             "terminals": {"p": "a", "n": "0"}, "params": {"r": "1k"}},
        ]}},
    })
    with pytest.raises(MnaError, match="singular"):
        an.tf("V1", "a")


def test_cramer_poly_against_sympy_on_a_dense_matrix():
    a, b, c, d = sp.symbols("a b c d")
    A = sp.Matrix([[a + S, b, 1, 0],
                   [c, d + 2 * S, a, b],
                   [1, a * S, b + c, d],
                   [d, 0, S, a + b + c]])
    z = sp.Matrix([1, 0, a, 0])
    pairs, singular = polydet.cramer_poly(A, [z, z], [0, 3])
    assert not singular
    den = A.det(method="berkowitz")
    for (n, dd), k in zip(pairs, (0, 3)):
        Ak = A.copy()
        Ak[:, k] = z
        assert sp.expand(n * den - dd * Ak.det(method="berkowitz")) == 0


def test_expansion_declines_past_its_budget(monkeypatch):
    monkeypatch.setattr(polydet, "MAX_MINORS", 3)
    a = sp.symbols("a0:16")
    A = sp.Matrix(4, 4, a)
    with pytest.raises(polydet.PolyDetUnsupported):
        polydet.cramer_poly(A, [sp.Matrix([1, 0, 0, 0])], [0])


def _growing_memory(monkeypatch, step=2 ** 20):
    """Every reading of the process's memory finds `step` more bytes."""
    seen = [0]

    def probe():
        seen[0] += step
        return seen[0]

    monkeypatch.setattr(polydet, "process_memory", probe)
    monkeypatch.setattr(polydet, "MEM_CHECK_TERMS", 1)
    return seen


def test_expansion_stops_at_its_memory_budget(monkeypatch):
    """A plan of a few minors can still hold more than the process may
    use. It is found while the minors are computed, from the process's
    own memory, so solve() raises, not the constructor."""
    a = sp.symbols("a0:16")
    A, z = sp.Matrix(4, 4, a), sp.Matrix([1, 0, 0, 0])
    seen = _growing_memory(monkeypatch)
    job = polydet.CramerJob(A, [z], [0])
    assert job.mem_budget is None                    # no bound by default
    pairs, singular = job.solve()
    assert not singular and len(sp.Add.make_args(pairs[0][1])) == 24
    assert seen == [0]                               # and no reading
    job = polydet.CramerJob(A, [z], [0])
    job.mem_budget = 3 * 2 ** 20                     # three readings' worth
    with pytest.raises(polydet.PolyDetMemory):
        job.solve()
    assert not job.minors.memo                       # released
    assert 2 ** 21 <= seen[0] <= 5 * 2 ** 20         # the first is the base
    job = polydet.CramerJob(A, [z], [0])
    job.mem_budget = 2 ** 50
    assert not job.solve()[1]


def test_memory_is_checked_before_a_product_not_after(monkeypatch):
    """One product of two large polynomials can add more than the whole
    budget: the growth so far, per term held, is projected onto the
    terms the product will add."""
    m = polydet._Minors({}, 0, 0)
    m.mem_budget = 100
    readings = iter([1000, 1040, 1040])
    monkeypatch.setattr(polydet, "process_memory", lambda: next(readings))
    m.begin()
    m.check_memory(counted=10, gain=10)              # 40 used, 40 ahead
    with pytest.raises(polydet.PolyDetMemory):
        m.check_memory(counted=10, gain=20)          # 40 used, 80 ahead


def test_the_hand_over_to_sympy_is_inside_the_budget(monkeypatch):
    a = sp.symbols("a0:16")
    A, z = sp.Matrix(4, 4, a), sp.Matrix([1, 0, 0, 0])
    job = polydet.CramerJob(A, [z], [0])
    job.mem_budget = 10
    grown = [0]
    monkeypatch.setattr(polydet, "process_memory", lambda: grown[0])
    real = job._pair

    def pair(*args):
        grown[0] = 11                                # the ring phase fitted
        return real(*args)

    monkeypatch.setattr(job, "_pair", pair)
    with pytest.raises(polydet.PolyDetMemory):
        job.solve()


def test_an_unreadable_process_memory_is_no_bound(monkeypatch):
    a = sp.symbols("a0:16")
    A, z = sp.Matrix(4, 4, a), sp.Matrix([1, 0, 0, 0])
    monkeypatch.setattr(polydet, "process_memory", lambda: None)
    monkeypatch.setattr(polydet, "MEM_CHECK_TERMS", 1)
    job = polydet.CramerJob(A, [z], [0])
    job.mem_budget = 1
    assert not job.solve()[1]


def test_process_memory_reads_this_process():
    polydet._PROBE = None
    got = polydet.process_memory()
    assert got is None or got > 2 ** 20


def test_float_entries_are_declined():
    A = sp.Matrix([[sp.Float("1.5") + S, 1], [1, S]])
    with pytest.raises(polydet.PolyDetUnsupported):
        polydet.CramerJob(A, [sp.Matrix([1, 0])], [0])


def test_a_hybrid_solve_past_the_memory_budget_keeps_the_interpolation_solver(
        monkeypatch):
    from circuitinsight.engine import interp

    an = Analyzer.from_cin(RGC)
    want = an.impedance("vo", keep=KEEP12[:3])
    assert interp.LAST_SOLVE["backend"] == "direct"
    monkeypatch.setattr(interp, "direct_memory_budget", lambda: 1)
    _growing_memory(monkeypatch)
    got = an.impedance("vo", keep=KEEP12[:3])
    assert interp.LAST_SOLVE["backend"] == "qq"
    assert _same(got.expr, want.expr)


def test_return_ratio_past_the_memory_budget_is_an_error(monkeypatch):
    from circuitinsight.engine import interp

    an = Analyzer.from_cin(RGC)
    monkeypatch.setattr(interp, "direct_memory_budget", lambda: 1)
    _growing_memory(monkeypatch)
    with pytest.raises(MnaError, match="outgrew the memory"):
        an.return_ratio("gm_T3", keep=ALL)


def test_forced_direct_hybrid_keeps_exact_rationals():
    """method="direct" with a keep subset substitutes exact rationals
    for the rest; the ring is QQ[...] and the pair comes back with
    integer coefficients."""
    an = Analyzer.from_cin(RGC)
    keep = ["gm_T2", "gds_T2", "cgd_T2", "Roi"]
    Zd = an.impedance("vo", keep=keep, method="direct")
    n, d = sp.fraction(sp.together(Zd.expr))
    coeffs = sp.Poly(n, *n.free_symbols).coeffs() \
        + sp.Poly(d, *d.free_symbols).coeffs()
    assert all(c.is_Integer for c in coeffs)
    assert abs(Zd.numeric([1e-3])[0]) == pytest.approx(905.1e6, rel=1e-3)
    sysm = build_mna(an.primitives, an.flat.ground, None)
    sysm.z[sysm.node_index["vo"], 0] += 1
    Zi = solve_tf(sysm, "vo", keep, method="interp")
    f = [1e3, 1e5, 1e7, 1e8]
    assert Zd.numeric(f) == pytest.approx(Zi.numeric(f), rel=1e-9)


# ------------------------------------------------- hybrid solves, auto route
KEEP12 = ["gm_T1", "gds_T1", "gm_T2", "gds_T2", "gm_T3", "gds_T3",
          "cgd_T2", "cgs_T2", "cgd_T3", "Roi", "cdb_T3", "Coi"]


def test_hybrid_auto_takes_the_direct_path_when_the_plan_is_small():
    """Twelve kept symbols are a 4096-point interpolation grid and a
    16-minor expansion: method="auto" takes the expansion, records it,
    and returns what the interpolation solver returns."""
    from circuitinsight.engine import interp

    an = Analyzer.from_cin(RGC)
    seen = []
    Z = an.impedance("vo", keep=KEEP12,
                     progress=lambda d, t: seen.append((d, t)))
    rec = dict(interp.LAST_SOLVE)
    assert rec["backend"] == "direct" and rec["backend_requested"] == "auto"
    assert 0 < rec["minors"] < 100 and rec["wall_s"] > 0
    assert seen and seen[-1][0] == seen[-1][1]       # the done signal
    assert _terms(Z.expr) == (39, 83)
    Zi = an.impedance("vo", keep=KEEP12[:4], method="interp")
    assert interp.LAST_SOLVE["backend"] != "direct"
    Zd = an.impedance("vo", keep=KEEP12[:4])
    assert interp.LAST_SOLVE["backend"] == "direct"
    assert _same(Zd.expr, Zi.expr)


def test_a_forced_backend_keeps_the_interpolation_solver():
    from circuitinsight.engine import interp

    an = Analyzer.from_cin(RGC)
    interp.PROBE_BACKEND = "qq"
    try:
        an.impedance("vo", keep=KEEP12[:3])
        assert interp.LAST_SOLVE["backend"] == "qq"
    finally:
        interp.PROBE_BACKEND = None


def test_a_plan_past_the_budget_keeps_the_interpolation_solver(
        monkeypatch):
    from circuitinsight.engine import interp

    monkeypatch.setattr(polydet, "HYBRID_PLAN_MINORS", 3)
    an = Analyzer.from_cin(RGC)
    an.impedance("vo", keep=KEEP12[:3])
    assert interp.LAST_SOLVE["backend"] == "qq"


def test_numeric_solves_keep_the_s_sweep():
    from circuitinsight.engine import interp

    an = Analyzer.from_cin(RGC)
    an.impedance("vo", keep=[])
    assert interp.LAST_SOLVE["backend"] == "qq-s"


def test_estimate_mirrors_the_direct_route(monkeypatch):
    from circuitinsight.analysis import estimate as est

    an = Analyzer.from_cin(RGC)
    e = est.estimate_solve(an, "V1", "vo", KEEP12)
    assert e.path == "expand" and e.backend == "direct"
    assert 0 < e.minors < 100
    assert "direct expansion" in str(e)
    monkeypatch.setattr(polydet, "HYBRID_PLAN_MINORS", 3)
    e = est.estimate_solve(an, "V1", "vo", KEEP12)
    assert e.path == "interp" and e.minors is None


def test_progress_can_cancel_the_expansion(monkeypatch):
    class Stop(Exception):
        pass

    def cb(done, total):
        raise Stop

    monkeypatch.setattr(polydet, "TICK_EVERY", 1)
    an = Analyzer.from_cin(RGC)
    with pytest.raises(Stop):
        an.impedance("vo", keep=ALL, progress=cb)


# ------------------------------------------------------------ return ratio
def test_return_ratio_fully_symbolic():
    """The return-difference determinant of the regulated cascode with
    every symbol kept: the fraction-field determinant did not finish it;
    the expansion by minors reads both evaluations off one polynomial."""
    an = Analyzer.from_cin(RGC)
    t0 = time.perf_counter()
    RR = an.return_ratio("gm_T3", keep=ALL)
    assert time.perf_counter() - t0 < 30
    assert len(RR.expr.free_symbols - {S}) >= 14
    f = [1e2, 1e5, 1e7, 3e8]
    ref = an.return_ratio("gm_T3")                   # numeric
    assert RR.numeric(f) == pytest.approx(ref.numeric(f), rel=1e-9)
    hyb = an.return_ratio("gm_T3", keep=["gm_T2", "Roi", "cgd_T2"])
    assert hyb.numeric(f) == pytest.approx(ref.numeric(f), rel=1e-9)


def test_return_ratio_agrees_with_the_field_determinant(monkeypatch):
    an = Analyzer.from_cin(RGC)
    keep = ["gm_T2", "Roi"]
    new = an.return_ratio("gm_T3", keep=keep).expr
    monkeypatch.setattr(polydet, "HYBRID_PLAN_MINORS", 0)
    old = an.return_ratio("gm_T3", keep=keep).expr
    assert _same(new, old)


# ------------------------------------------------------ the hand-over
@pytest.mark.parametrize("keep", [None, ["gm_T2", "Roi", "cgd_T2"], []])
def test_the_fast_hand_over_builds_what_sympy_would(keep):
    """_to_sympy assembles Mul and Add in canonical order without
    sympy's flatten. The result must be the very object flatten gives:
    equal, same hash, same structure -- for integer and rational
    coefficients, a constant term, powers above one and a resistance
    turned back from its conductance."""
    from circuitinsight.engine.mna import _direct_job, hybrid_split

    an = Analyzer.from_cin(RGC)
    sysm = build_mna(an.primitives, an.flat.ground, None)
    k = sysm.node_index["vo"]
    sysm.z[k, 0] += 1
    A = sysm.A if keep is None else sysm.A.xreplace(hybrid_split(sysm, keep)[0])
    job = _direct_job(A, [sysm.z], [k], sysm)
    ring = job.ring
    for poly in (job._den(), job._den() * job._den()):
        (terms,) = job._unflip(ring.terms(poly))
        fast, slow = job._to_sympy(terms), job._to_sympy_flatten(terms)
        assert fast == slow and hash(fast) == hash(slow)
        assert sp.srepr(fast) == sp.srepr(slow)
    assert job._to_sympy([]) == 0
    one = [((0,) * len(job.gens), sp.Integer(1))]
    assert job._to_sympy(one) == 1
