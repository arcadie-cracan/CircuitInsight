"""The direct symbolic path: Cramer's rule by minors over a polynomial
ring (engine/polydet.py).

The field case is the regulated cascode of Sackinger and Guggenbuhl
(JSSC 1990): three transistors, 19 small-signal symbols, a 7x7 MNA
matrix. The fraction-field determinant did not finish it in ten
minutes; the paper's authors had the result from SYNAP in 1990.
"""
import time
import warnings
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
    real = job._to_sympy

    def to_sympy(*args):
        grown[0] = 11                                # the ring phase fitted
        return real(*args)

    monkeypatch.setattr(job, "_to_sympy", to_sympy)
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


def _hand_over_is_flatten(terms, gens):
    fast, factors = polydet.terms_to_sympy(terms, gens)
    slow = polydet._flatten(terms, gens)
    assert fast == slow and hash(fast) == hash(slow)
    assert sp.srepr(fast) == sp.srepr(slow)
    return fast, factors


_X, _Y, _Z = sp.symbols("x y z")
_HALF = sp.Rational(1, 2)


@pytest.mark.parametrize("terms", [
    [],                                              # zero
    [((0, 0, 0), sp.S.One)],                         # constants alone
    [((0, 0, 0), sp.S.NegativeOne)],
    [((0, 0, 0), sp.Rational(-3, 7))],
    [((1, 0, 0), sp.S.One)],                         # one bare factor
    [((2, 0, 0), sp.S.One)],
    [((1, 0, 0), sp.S.NegativeOne)],                 # factor and coefficient
    [((0, 3, 0), _HALF)],
    [((1, 1, 1), sp.S.One)],                         # one product
    [((1, 1, 1), sp.Integer(-2))],
    [((0, 0, 0), sp.S.One), ((1, 0, 0), sp.S.One)],  # constant first
    [((1, 0, 0), sp.S.One), ((0, 0, 0), sp.Integer(5))],
    # a bare symbol, a bare power, products of every length; a coefficient
    # counts as an argument, so 2*x sorts among the two-factor products
    [((1, 0, 0), sp.S.One), ((0, 2, 0), sp.S.One), ((1, 1, 0), sp.S.One),
     ((0, 1, 0), sp.Integer(2)),
     ((0, 1, 1), sp.S.NegativeOne), ((1, 1, 1), _HALF), ((2, 2, 2), _HALF)],
    # negative powers: a reciprocal is a Pow like any other
    [((-1, 0, 0), sp.S.One), ((0, -2, 0), sp.Integer(3)),
     ((1, -1, 0), sp.S.One), ((-1, 1, 2), sp.Integer(-1)),
     ((-1, -1, -1), _HALF), ((0, 0, 0), sp.Integer(2))],
    # coefficients of every kind of Rational, big ones included
    [((1, 0, 0), sp.Integer(10) ** 40), ((0, 1, 0), -sp.Integer(10) ** 40),
     ((0, 0, 1), sp.Rational(1, 10 ** 30)), ((1, 1, 0), sp.Rational(7, 3)),
     ((1, 0, 1), sp.Rational(-7, 3)), ((0, 1, 1), sp.Integer(2))],
])
def test_the_hand_over_on_its_edge_cases(terms):
    _hand_over_is_flatten(terms, [_X, _Y, _Z])


def test_the_hand_over_counts_the_factors_it_builds():
    terms = [((1, 2, 0), sp.S.One), ((0, 0, 0), sp.Integer(3)),
             ((0, 0, 1), sp.Integer(2))]
    assert _hand_over_is_flatten(terms, [_X, _Y, _Z])[1] == 3


@pytest.mark.parametrize("gens", [
    sp.symbols("a10 a2 B _c"),                       # the order of names
    [sp.Symbol("x"), sp.Symbol("x", positive=True),  # one name, three symbols
     sp.Dummy("x"), sp.Dummy("x", positive=True)],
    [sp.Symbol("s"), sp.Dummy("G_R1", positive=True),
     sp.Symbol("R1", positive=True), sp.Symbol("gm_M1")],
])
def test_the_hand_over_ranks_like_compare(gens):
    """Random term lists: the integer keys must give the order of
    Basic.compare for any mix of symbols, powers and coefficients. A
    Dummy sorts after Mul by its class name, the others before it."""
    import random

    rng = random.Random(11)
    coeffs = [sp.S.One, sp.S.NegativeOne, sp.Integer(2), sp.Integer(-3),
              _HALF, sp.Rational(-5, 4), sp.Integer(10) ** 25]
    for _ in range(60):
        monomials = {tuple(rng.choice((0, 0, 1, 1, 2, 3, -1)) for _ in gens)
                     for _ in range(rng.randint(1, 40))}
        _hand_over_is_flatten([(m, rng.choice(coeffs)) for m in monomials],
                              list(gens))


def test_a_generator_that_is_not_a_symbol_is_gathered():
    """x and 1/x as generators: their product is 1, which only sympy's
    constructors find."""
    gens = [_X, 1 / _X, _Y]
    terms = [((1, 1, 0), sp.S.One), ((1, 0, 1), sp.Integer(2))]
    assert _hand_over_is_flatten(terms, gens)[0] == 1 + 2 * _X * _Y


def test_the_hand_over_shares_its_powers_and_reads_the_budget():
    powers, calls = {}, []
    terms = [((n, 1), sp.S.One) for n in range(1, 4)]
    polydet.terms_to_sympy(terms, [_X, _Y], powers, lambda: calls.append(1))
    assert powers[(0, 2)] == _X ** 2 and powers[(1, 1)] == _Y
    assert calls                                     # at least once


@pytest.mark.parametrize("ring_class", ["_FlintRing", "_SympyRing"])
@pytest.mark.parametrize("names, spec", [
    (["x0"], {}),                                    # zero
    (["x0"], {(0,): (1, 1)}),                        # one variable
    (["x0", "x1", "x2"], {(0, 0, 0): (-3, 7)}),      # a constant
    (["x0", "x1", "x2"], {(1, 0, 2): (1, 1), (0, 1, 0): (-1, 1),
                          (0, 0, 0): (5, 2), (3, 3, 3): (10 ** 30, 7)}),
    (["x0", "x1"], {(255, 0): (1, 1), (0, 255): (2, 1)}),    # one byte
    (["x0", "x1"], {(256, 1): (1, 1), (0, 300): (-1, 1)}),   # two bytes
    (["x0", "x1"], {(70000, 1): (1, 3), (2, 65536): (1, 1)}),
    (["x0", "x1"], {(2 ** 33, 1): (1, 1), (0, 5): (1, 1)}),  # eight bytes
])
def test_ring_terms_read_exponents_and_coefficients(ring_class, names, spec):
    """terms() gives plain integers whatever the degree, and every
    monomial with its own coefficient."""
    if ring_class == "_FlintRing":
        pytest.importorskip("flint", minversion="0.7")
    elif any(e > 1000 for m in spec for e in m):
        pytest.skip("a dense-ish degree for the sympy ring")
    ring = getattr(polydet, ring_class)(names)
    want = {m: sp.Rational(*c) for m, c in spec.items()}
    got = ring.terms(ring.from_terms(list(want.items())))
    assert dict(got) == want and len(got) == len(want)
    assert all(type(e) is int for m, _ in got for e in m)
    assert all(isinstance(c, sp.Rational) for _, c in got)


def test_unflip_turns_each_exponent_against_the_largest():
    tn = [((2, 0, 1), 1), ((0, 1, 0), 2)]
    td = [((1, 3, 0), 3)]
    assert polydet.unflip_terms([], tn, td) == [tn, td]
    assert polydet.unflip_terms([0, 1], tn, td) == [
        [((0, 3, 1), 1), ((2, 2, 0), 2)], [((1, 0, 0), 3)]]


def test_scaled_pair_clears_the_coefficients_together():
    one = (1, 0)
    other = (0, 1)
    tn, td = [(one, sp.Integer(1))], [(one, sp.Integer(1)),
                                      (other, sp.Integer(2))]
    assert polydet.scaled_pair(tn, td) == (tn, td)   # nothing to do
    got = polydet.scaled_pair([(one, _HALF)], [(one, sp.Rational(-3, 4)),
                                               (other, sp.Rational(1, 4))])
    assert got == ([(one, sp.Integer(-2))],
                   [(one, sp.Integer(3)), (other, sp.Integer(-1))])
    assert polydet.scaled_pair([(one, sp.Integer(4))],
                               [(one, sp.Integer(6))]) == (
        [(one, sp.Integer(2))], [(one, sp.Integer(3))])


def test_solve_lets_go_of_the_minors_and_can_still_expand():
    a = sp.symbols("a0:9")
    A, z = sp.Matrix(3, 3, a), sp.Matrix([1, 0, 0])
    job = polydet.CramerJob(A, [z], [0])
    (n, d), = job.solve()[0]
    assert not job.minors.memo and job.minors.held == 0
    assert sp.expand(job.det() - A.det(method="berkowitz")) == 0
    assert sp.simplify(n / d - (A.LUsolve(z))[0]) == 0


def test_unit_column_determinants_carry_their_signs():
    """det(A with columns replaced by unit vectors) is one minor of A and
    a sign; the job reads it off its own expansion. Held against sympy's
    determinant of the replaced matrix, for one and two columns, in
    either order, on rows above and below the columns, and for the
    pattern that is zero (two columns on one row)."""
    import random

    from circuitinsight.engine.mna import unit_replaced

    rng = random.Random(7)
    x, y = sp.symbols("x y")
    n = 6
    A = sp.Matrix(n, n, lambda i, j: (rng.randint(-4, 4) if rng.random() < .6
                                      else 0) + (x if i == j else 0)
                  + (y if (i + 2 * j) % 5 == 0 else 0))
    specs = [((0, 3),), ((4, 1),), ((2, 2),), ((1, 4), (3, 0)),
             ((3, 0), (1, 4)), ((5, 2), (0, 5)), ((2, 1), (4, 1))]
    job = polydet.CramerJob(A, unit_columns=specs)
    D = A.det(method="berkowitz")
    for reps in specs:
        (num, den), singular = job.combination([(1, reps)], [(1, ())])
        assert not singular
        want = unit_replaced(A, reps).det(method="berkowitz")
        assert sp.simplify(num / den - want / D) == 0, reps


# ------------------------------------------------- ring form of the answer
_FLINT = isinstance(polydet._make_ring(["x"]), polydet._FlintRing)
needs_flint = pytest.mark.skipif(not _FLINT, reason="fmpq_mpoly needs python-flint 0.7")
OTA5T = Path(__file__).resolve().parent / "fixtures" / "spectre" / "ota5t"


def _ring_cases():
    from circuitinsight.analysis.estimate import _ladder_cin

    yield "rgc", Analyzer.from_cin(RGC), "V1", "vo"
    yield "ladder", Analyzer.from_cin(_ladder_cin(5)), "Vin", "n5"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        from circuitinsight.adapters.spectre import SpectreRun

        an = SpectreRun(OTA5T / "tb_ota5t.cin.json", OTA5T / "psf").analyzer()
    yield "ota5t", an, "VIND", "vout"


@pytest.fixture(scope="module")
def ring_tfs():
    return {name: an.tf(i, o, keep=ALL) for name, an, i, o in _ring_cases()}


def _sympy_read(tf):
    """The same TransferFunction with no ring form: the sympy path."""
    import dataclasses

    return dataclasses.replace(tf, ring=None)


@needs_flint
@pytest.mark.parametrize("name", ["rgc", "ladder", "ota5t"])
def test_the_ring_form_reads_what_sympy_reads(ring_tfs, name):
    """A fully symbolic direct solve keeps its ring polynomials, and the
    exact coefficients, the free symbols and the term count read from
    them equal the sympy path's exactly; the readers built on them agree."""
    import numpy as np

    from circuitinsight.session import _n_terms

    tf = ring_tfs[name]
    assert tf._ring_form() is not None
    ref = _sympy_read(tf)
    assert ref._ring_form() is None
    if name != "ota5t":                                  # resistances
        assert tf.ring.flip
    ec, er = tf._exact_coeffs, ref._exact_coeffs
    assert ec is not None and ec == er
    assert all(isinstance(c, sp.Rational) for c in ec[0] + ec[1])
    assert tf.free_symbols == tf.expr.free_symbols
    assert _n_terms(tf) == _n_terms(ref)
    assert tf.dc_value() == pytest.approx(ref.dc_value(), rel=1e-12)
    assert np.allclose(tf.poles(), ref.poles(), rtol=1e-12, atol=0)
    assert np.allclose(tf.zeros(), ref.zeros(), rtol=1e-12, atol=0)
    f = np.logspace(2, 10, 7)
    assert np.allclose(tf.numeric(f), ref.numeric(f), rtol=1e-12, atol=0)


@needs_flint
def test_a_ring_form_serves_only_its_own_expression(ring_tfs):
    """dataclasses.replace with another expression keeps the field but not
    its use: the copy reads its own expression. New values with the same
    expression still read the ring form, with those values."""
    import dataclasses

    tf = ring_tfs["rgc"]
    neg = dataclasses.replace(tf, expr=-tf.expr)
    assert neg.ring is tf.ring and neg._ring_form() is None
    cn, cd = neg._exact_coeffs
    assert ([-c for c in cn], cd) == tf._exact_coeffs or \
        (cn, [-c for c in cd]) == tf._exact_coeffs
    vals = {k: 2 * v for k, v in tf.values.items()}
    moved = dataclasses.replace(tf, values=vals)
    assert moved._ring_form() is not None
    assert moved._exact_coeffs == _sympy_read(moved)._exact_coeffs
    assert moved._exact_coeffs != tf._exact_coeffs


@needs_flint
def test_a_ring_form_with_a_missing_or_zero_value_reads_as_sympy(ring_tfs):
    """No value for a symbol: no exact coefficients, either way. A
    resistance valued 0 has no conductance to put in, and the read falls
    back to the expression."""
    import dataclasses

    tf = ring_tfs["rgc"]
    vals = dict(tf.values)
    vals.pop("gm_T1")
    gone = dataclasses.replace(tf, values=vals)
    assert gone._ring_form() is not None
    assert gone._exact_coeffs is None and _sympy_read(gone)._exact_coeffs is None
    vals = dict(tf.values, Roi=0.0)
    zero = dataclasses.replace(tf, values=vals)
    assert zero._exact_coeffs == _sympy_read(zero)._exact_coeffs
    assert zero._exact_coeffs is not None


@needs_flint
def test_a_pickled_answer_drops_its_ring_form(ring_tfs):
    import pickle

    tf = ring_tfs["ladder"]
    tf._exact_coeffs                                     # noqa: B018
    back = pickle.loads(pickle.dumps(tf))
    assert tf.ring is not None and back.ring is None
    assert back.expr == tf.expr
    assert back._exact_coeffs == tf._exact_coeffs


@needs_flint
def test_a_hybrid_direct_solve_keeps_its_ring_form_too():
    an = Analyzer.from_cin(RGC)
    tf = an.tf("V1", "vo", keep=["gm_T2", "Roi", "Coi"])
    assert tf._ring_form() is not None
    assert {str(x) for x in tf.free_symbols} == {"s", "gm_T2", "Roi", "Coi"}
    assert tf._exact_coeffs == _sympy_read(tf)._exact_coeffs



@needs_flint
def test_a_resistance_of_higher_degree_reads_as_sympy():
    """One resistance stamped twice enters the answer squared: its value
    goes in as 1/R and the pair is multiplied through by R^2."""
    from circuitinsight.engine.mna import TransferFunction

    R, C = sp.symbols("R C")
    G = 1 / R
    A = sp.Matrix([[2 * G + S * C, -G, 0],
                   [-G, 2 * G + S * C, -G],
                   [0, -G, G + S * C]])
    job = polydet.CramerJob(A, [sp.Matrix([1, 0, 0])], [2], reciprocal=(R,))
    (n, d), = job.solve()[0]
    form = job.forms[0]
    assert form.tops()[form.gens.index(R)] >= 2
    form.expr = expr = n / d
    tf = TransferFunction(expr=expr, values={"R": 3e3, "C": 2e-12},
                          symbols={"R": R, "C": C}, ring=form)
    ec = tf._exact_coeffs
    assert ec is not None and ec == _sympy_read(tf)._exact_coeffs
    assert tf.free_symbols == expr.free_symbols == {S, R, C}
