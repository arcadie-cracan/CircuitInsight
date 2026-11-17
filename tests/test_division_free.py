"""The direct symbolic path: division-free determinants in the conductances.

The result must be the SAME expression the field route (DomainMatrix over
ZZ(s, R, ...), then sp.cancel) gives, not one that merely has as many terms.

Written for the cofactor expansion that engine/mna.py carried until
2026-11-12; the planned expansion of engine/polydet.py is held to the same
expressions since it took that engine's place.
"""
import time
from pathlib import Path

import pytest
import sympy as sp
from sympy.polys.domains import ZZ
from sympy.polys.rings import ring

from circuitinsight import Analyzer
from circuitinsight.engine import interp as I
from circuitinsight.engine import mna, polydet
from circuitinsight.engine.mna import (MnaError, MnaSystem, S, _det,
                                       build_mna, hybrid_split, solve_tf,
                                       solve_tf_batch)
from circuitinsight.engine.polydet import _coprime

ROOT = Path(__file__).resolve().parent.parent
GOLDEN = ROOT / "tests" / "golden" / "circuits"
LDO = ROOT / "tests" / "fixtures" / "ldo_ol.cin.json"


def circuit(*instances):
    return {
        "cin_version": "0.1",
        "top": "main",
        "ground": ["0"],
        "definitions": {"main": {"ports": [], "instances": list(instances)}},
    }


def two(kind, name, p, n, param, value):
    return {"name": name, "device_type": kind, "terminals": {"p": p, "n": n},
            "params": {param: value}}


def vsrc(name, p, n="0"):
    return {"name": name, "device_type": "vsource", "terminals": {"p": p, "n": n}}


def isrc(name, p, n="0"):
    return {"name": name, "device_type": "isource", "terminals": {"p": p, "n": n}}


def res(name, p, n, value="1k"):
    return two("resistor", name, p, n, "r", value)


def cap(name, p, n, value="1p"):
    return two("capacitor", name, p, n, "c", value)


def ind(name, p, n, value="1u"):
    return two("inductor", name, p, n, "l", value)


def vccs(name, p, n, cp, cn, value="1m"):
    return {"name": name, "device_type": "vccs",
            "terminals": {"p": p, "n": n, "cp": cp, "cn": cn},
            "params": {"gm": value}}


def vcvs(name, p, n, cp, cn, value="10"):
    return {"name": name, "device_type": "vcvs",
            "terminals": {"p": p, "n": n, "cp": cp, "cn": cn},
            "params": {"gain": value}}


def field_route(A, z, k):
    """The route this path replaced, written out."""
    Ak = A.copy()
    Ak[:, k] = z
    return sp.cancel(_det(Ak) / _det(A))


CIRCUITS = {
    "floating_elements": circuit(
        vsrc("V1", "a"), res("R1", "a", "b"), cap("C1", "a", "b"),
        res("R2", "b", "c"), cap("C2", "b", "0"), res("R3", "c", "0"),
        cap("C3", "c", "a")),
    "inductor": circuit(
        vsrc("V1", "a"), res("R1", "a", "b"), ind("L1", "b", "c"),
        cap("C1", "c", "0"), res("R2", "c", "0"), ind("L2", "c", "0")),
    "controlled_sources": circuit(
        vsrc("V1", "a"), res("R1", "a", "b"), vccs("G1", "c", "0", "b", "0"),
        res("R2", "c", "0"), cap("C1", "b", "c"),
        vcvs("E1", "d", "0", "c", "0"), res("R3", "d", "0")),
    "current_input": circuit(
        isrc("I1", "a"), res("R1", "a", "0"), res("R2", "a", "b"),
        cap("C1", "b", "0"), ind("L1", "b", "0")),
    "balun_halves": circuit(
        vsrc("V1", "d"),
        {"name": "B0", "device_type": "balun",
         "terminals": {"d": "d", "c": "0", "p": "p", "n": "n"}},
        res("RP", "p", "0"), res("RN", "n", "0"), cap("C1", "p", "n")),
    # a block the output cannot see: det(A) carries it as a common factor
    # with every cofactor, which no monomial removal would take out
    "unseen_block": circuit(
        vsrc("V1", "a"), res("R1", "a", "b"), res("R2", "b", "0"),
        vsrc("V2", "x"), res("R3", "x", "y"), cap("C3", "y", "0"),
        res("R4", "y", "0")),
}


def inputs_of(an):
    return [p.inst for p in an.primitives if p.kind in ("vsrc", "isrc")]


def assert_division_free(system):
    """Without this the comparisons below could pass on the fallback alone."""
    assert mna._direct_job(system.A, [system.z], [0], system) is not None


@pytest.mark.parametrize("name", CIRCUITS)
def test_same_expression_as_the_field_route(name):
    """Every unknown, the branch currents included, from every source."""
    an = Analyzer.from_cin(CIRCUITS[name])
    for inp in inputs_of(an):
        system = an.system(inp)
        assert_division_free(system)
        for k in range(system.A.rows):
            new = solve_tf(system, k).expr
            assert new == field_route(system.A, system.z, k), (inp, k)


@pytest.mark.parametrize("cin", ["cs_amp", "source_follower", "cascode"])
def test_same_expression_on_transistor_circuits(cin):
    an = Analyzer.from_cin(GOLDEN / f"{cin}.cin.json")
    system = an.system(inputs_of(an)[0])
    assert_division_free(system)
    for k in range(system.A.rows):
        assert solve_tf(system, k).expr == \
            field_route(system.A, system.z, k), k


def test_same_expression_when_forced_direct_with_numbers():
    """keep != ALL: Rationals in the matrix, some reciprocals still symbolic,
    none at all for keep=[]. Exact coefficients, so the same route applies."""
    an = Analyzer.from_cin(GOLDEN / "cs_amp.cin.json")
    system = an.system("V1")
    k = system.node_index["vout"]
    for keep in (["RL"], ["M1"], ["M1", "RL", "CL"], []):
        subs, _ = hybrid_split(system, keep)
        new = solve_tf(system, "vout", keep, method="direct").expr
        assert new == field_route(system.A.xreplace(subs), system.z, k), keep


def test_a_repeated_resistor_symbol_clears_its_square():
    # matched devices share one symbol, so G reaches degree 2 in det(A)
    cin = circuit(vsrc("V1", "a"), res("R1", "a", "b"), res("R2", "b", "c"),
                  cap("C1", "c", "0"))
    an = Analyzer.from_cin(cin)
    system = build_mna(an.primitives, an.flat.ground, "V1", {"R2": "R1"})
    R = system.symbols["R1"]
    assert system.stamp_counts["R1"] == 2
    H = solve_tf(system, "c")
    assert sp.simplify(H.expr - 1 / (1 + 2 * S * R * system.symbols["C1"])) == 0
    assert H.expr == field_route(system.A, system.z, system.node_index["c"])


def test_output_the_source_cannot_reach_is_zero():
    an = Analyzer.from_cin(CIRCUITS["unseen_block"])
    system = an.system("V1")
    assert solve_tf(system, "y").expr == 0


def test_singular_matrix_raises_the_same_error():
    # R2 and C1 float: a block with no path to ground
    cin = circuit(vsrc("V1", "a"), res("R1", "a", "0"),
                  res("R2", "x", "y"), cap("C1", "x", "y"))
    an = Analyzer.from_cin(cin)
    system = an.system("V1")
    assert _det(system.A) == 0
    for call in (lambda: solve_tf(system, "a"),
                 lambda: solve_tf(system, "a", ["R1"], method="direct"),
                 lambda: solve_tf_batch([(system, "a")])):
        with pytest.raises(MnaError, match="singular MNA matrix"):
            call()


def test_bad_output_still_reports_the_output():
    an = Analyzer.from_cin(CIRCUITS["inductor"])
    system = an.system("V1")
    with pytest.raises(MnaError, match="not found"):
        solve_tf(system, "nosuch")
    with pytest.raises(MnaError, match="out of range"):
        solve_tf(system, 99)
    with pytest.raises(MnaError, match="not found"):
        solve_tf_batch([(system, "nosuch")])


def hand_system(A, z, reciprocal=()):
    syms = {x.name: x for x in A.free_symbols | z.free_symbols}
    return MnaSystem(A, z, [f"n{i}" for i in range(A.rows)],
                     {f"n{i}": i for i in range(A.rows)}, {}, syms, {},
                     {}, set(reciprocal))


def test_float_entries_take_the_field_route():
    R = sp.Symbol("R", positive=True)
    C = sp.Symbol("C", positive=True)
    A = sp.Matrix([[sp.Float("1.5") + 1 / R, -1 / R],
                   [-1 / R, 1 / R + S * C + sp.Float("0.25")]])
    z = sp.Matrix([1, 0])
    system = hand_system(A, z, {"R"})
    assert mna._direct_job(A, [z], [1], system) is None
    assert solve_tf(system, 1).expr == field_route(A, z, 1)


def test_symbols_outside_reciprocal_still_work():
    x = sp.Symbol("x", real=True)
    R = sp.Symbol("R", positive=True)
    z = sp.Matrix([1, 0])
    # 1/x is not declared reciprocal: the matrix is not polynomial
    A = sp.Matrix([[1 / x + S, -1], [-1, x + 2]])
    assert solve_tf(hand_system(A, z), 1).expr == field_route(A, z, 1)
    # polynomial, but with no 1/R at all
    A = sp.Matrix([[x + S, -1], [-1, x + 2]])
    assert solve_tf(hand_system(A, z), 1).expr == field_route(A, z, 1)
    # R and 1/R in one matrix do not make two independent variables
    A = sp.Matrix([[1 / R + S, -1], [-1, R + 2]])
    assert solve_tf(hand_system(A, z, {"R"}), 1).expr == field_route(A, z, 1)
    # ... and their product can vanish, which G * R could not show
    A = sp.Matrix([[R, 1], [1, 1 / R]])
    with pytest.raises(MnaError, match="singular"):
        solve_tf(hand_system(A, z, {"R"}), 1)


def test_batch_shares_the_route_with_single_solves():
    an = Analyzer.from_cin(CIRCUITS["floating_elements"])
    system = an.system("V1")
    tasks = [(system, "b"), (system, system.branch_index["V1"]), (system, "c")]
    for (sys_, out), tf in zip(tasks, solve_tf_batch(tasks)):
        assert tf.expr == solve_tf(sys_, out).expr


def test_solve_is_recorded_as_direct():
    an = Analyzer.from_cin(CIRCUITS["inductor"])
    I.LAST_SOLVE = None
    t0 = time.perf_counter()
    an.tf("V1", "c")
    wall = time.perf_counter() - t0
    assert I.LAST_SOLVE["backend"] == "direct"
    assert I.LAST_SOLVE["backend_requested"] == "auto"
    assert 0 < I.LAST_SOLVE["wall_s"] <= wall


def test_too_many_minors_takes_the_field_route(monkeypatch):
    an = Analyzer.from_cin(CIRCUITS["floating_elements"])
    system = an.system("V1")
    k = system.node_index["c"]
    solve_tf(system, "c")
    assert I.LAST_SOLVE["minors"] > 0                # the planned expansion
    monkeypatch.setattr(polydet, "MAX_MINORS", 1)
    assert mna._direct_job(system.A, [system.z], [k], system) is None
    I.LAST_SOLVE = None
    assert solve_tf(system, "c").expr == field_route(system.A, system.z, k)
    assert I.LAST_SOLVE["backend"] == "direct"
    assert "minors" not in I.LAST_SOLVE              # no expansion record


def _growing_memory(monkeypatch, step=2 ** 20):
    """Every reading of the process's memory finds `step` more bytes."""
    seen = [0]

    def probe():
        seen[0] += step
        return seen[0]

    monkeypatch.setattr(polydet, "process_memory", probe)
    monkeypatch.setattr(polydet, "MEM_CHECK_TERMS", 1)
    return seen


def test_an_answer_past_the_memory_budget_is_an_error(monkeypatch):
    """The field route is no fallback here: what did not fit as
    polynomials does not fit as fractions either."""
    an = Analyzer.from_cin(CIRCUITS["floating_elements"])
    system = an.system("V1")
    monkeypatch.setattr(I, "direct_memory_budget", lambda: 1)
    _growing_memory(monkeypatch)
    field = []
    monkeypatch.setattr(mna, "_det", lambda M: field.append(1))
    for call in (lambda: solve_tf(system, "c"),
                 lambda: solve_tf(system, "c", ["R1"], method="direct"),
                 lambda: solve_tf_batch([(system, "c")])):
        with pytest.raises(MnaError, match="outgrew the memory"):
            call()
    assert not field


def test_memory_budget_follows_the_cgroup_limit(monkeypatch):
    gib = 2 ** 30
    monkeypatch.setattr(I, "_cgroup_memory", lambda: None)
    assert I.direct_memory_budget() == I._DIRECT_MEMORY
    monkeypatch.setattr(I, "_cgroup_memory", lambda: (64 * gib, 1 * gib))
    assert I.direct_memory_budget() == I._DIRECT_MEMORY
    # a 4 GB Slurm job with 2.5 GB in use: what is left, less the headroom
    monkeypatch.setattr(I, "_cgroup_memory",
                        lambda: (4 * gib, 5 * gib // 2))
    assert I.direct_memory_budget() == 3 * gib // 2 - I._GUI_HEADROOM
    monkeypatch.setattr(I, "_cgroup_memory", lambda: (gib, gib))
    assert I.direct_memory_budget() == I._DIRECT_MEMORY_FLOOR
    # usage unreadable: 1 GB stands in for it, as for the worker pool
    monkeypatch.setattr(I, "_cgroup_memory", lambda: (3 * gib, None))
    assert I.direct_memory_budget() == 3 * gib - 3 * I._GUI_HEADROOM
    # the override raises the request, never the cgroup's answer
    monkeypatch.setenv("CIN_DIRECT_MEMORY_GB", "6")
    assert I.direct_memory_budget() == 3 * gib - 3 * I._GUI_HEADROOM
    monkeypatch.setattr(I, "_cgroup_memory", lambda: None)
    assert I.direct_memory_budget() == 6 * gib
    monkeypatch.setenv("CIN_DIRECT_MEMORY_GB", "nonsense")
    assert I.direct_memory_budget() == I._DIRECT_MEMORY


def test_coprime_only_when_it_can_prove_it():
    _, x, y, z = ring("x, y, z", ZZ)
    p, q = x * y + z + 1, x + y * z + 2
    assert _coprime(p, q)
    assert _coprime(x * y + 1, z + 3)                 # no variable in common
    assert _coprime(3 * p, 6 * q)                     # an integer is not a factor
    assert not _coprime(p * q, q)
    assert not _coprime(p * (z + 5), q * (z + 5))     # in z alone
    assert not _coprime(x * p, x * q)                 # a monomial
    assert not _coprime(p ** 2, p ** 3)


def test_coprime_over_the_rationals():
    """The ring the planned expansion works in: a/b enters as a * b^-1
    mod p, and a denominator the prime divides proves nothing."""
    from sympy.polys.domains import QQ

    _, x, y, z = ring("x, y, z", QQ)
    p, q = x * y / 3 + z + QQ(1, 2), QQ(5, 7) * x + y * z + 2
    assert _coprime(p, q)
    assert _coprime(p / 9, q * QQ(3, 11))             # a number is not a factor
    assert not _coprime(p * q, q / 5)
    assert not _coprime(p * (z + QQ(1, 3)), q * (3 * z + 1))
    assert not _coprime(p / (2 ** 61 - 1), q)         # not proven


def test_sympy_ring_skips_the_gcd_it_can_prove_trivial(monkeypatch):
    from sympy.polys.rings import PolyElement

    calls = []
    real = PolyElement.gcd
    monkeypatch.setattr(PolyElement, "gcd",
                        lambda a, b: calls.append(1) or real(a, b))
    monkeypatch.setattr(polydet, "_make_ring", polydet._SympyRing)
    an = Analyzer.from_cin(CIRCUITS["floating_elements"])
    system = an.system("V1")
    k = system.node_index["c"]
    assert solve_tf(system, "c").expr == field_route(system.A, system.z, k)
    assert not calls                                  # proven coprime
    # a block the output cannot see is a real common factor: the gcd runs
    an = Analyzer.from_cin(CIRCUITS["unseen_block"])
    system = an.system("V1")
    k = system.node_index["b"]
    assert solve_tf(system, "b").expr == field_route(system.A, system.z, k)
    assert calls


def test_common_integer_and_sign_come_out_like_cancel():
    # no shared polynomial: the integer content and the sign are all there
    # is to normalise
    x, y = sp.symbols("x y", positive=True)
    z = sp.Matrix([1, 0])
    for A in (sp.Matrix([[2 * x, 4], [-6, 2 * y]]),
              sp.Matrix([[-3 * x, 9], [3, -3 * y - 3]]),
              sp.Matrix([[S * x + sp.Rational(1, 2), -2],
                         [sp.Rational(3, 4), y]])):
        system = hand_system(A, z)
        assert solve_tf(system, 1).expr == field_route(A, z, 1), A


def test_ldo_solves_in_seconds_and_stays_exact():
    """The case that took 190 s: 8 x 8, 20 symbols, 624 denominator terms.
    The field route is not rerun here; A itself checks the result, exactly,
    at a point with every symbol a distinct rational."""
    an = Analyzer.from_cin(LDO)
    system = an.system("V1")
    assert_division_free(system)
    t0 = time.perf_counter()
    H = an.tf("V1", "vfb")
    assert time.perf_counter() - t0 < 30
    n, d = sp.fraction(H.expr)
    assert len(sp.Add.make_args(d)) == 624
    assert len(sp.Add.make_args(n)) == 12

    syms = sorted(H.expr.free_symbols | system.A.free_symbols, key=str)
    point = {x: sp.Rational(2 * i + 3, 7 + i) for i, x in enumerate(syms)}
    exact = system.A.xreplace(point).LUsolve(system.z)[system.node_index["vfb"]]
    assert H.expr.xreplace(point) == exact
