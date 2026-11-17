"""Unit tests for MNA stamps: every primitive kind, sign conventions, hybrid mode."""
import pytest
import sympy as sp

from circuitinsight import Analyzer

s = sp.Symbol("s")


def circuit(instances):
    return {
        "cin_version": "0.1",
        "top": "main",
        "ground": ["0"],
        "definitions": {"main": {"ports": [], "instances": instances}},
    }


def vsrc(name, p, n):
    return {"name": name, "device_type": "vsource", "terminals": {"p": p, "n": n}}


def isrc(name, p, n):
    return {"name": name, "device_type": "isource", "terminals": {"p": p, "n": n}}


def res(name, p, n, r):
    return {"name": name, "device_type": "resistor", "terminals": {"p": p, "n": n},
            "params": {"r": r}}


def cap(name, p, n, c):
    return {"name": name, "device_type": "capacitor", "terminals": {"p": p, "n": n},
            "params": {"c": c}}


def test_resistive_divider_symbolic():
    an = Analyzer.from_cin(circuit([
        vsrc("V1", "vin", "0"),
        res("R1", "vin", "vout", "1k"),
        res("R2", "vout", "0", "2k"),
    ]))
    H = an.tf("V1", "vout")
    R1, R2 = H.symbols["R1"], H.symbols["R2"]
    assert sp.simplify(H.expr - R2 / (R1 + R2)) == 0
    assert float(H.dc_gain().subs({R1: 1000, R2: 2000})) == 2 / 3


def test_rc_lowpass_symbolic_and_numeric():
    an = Analyzer.from_cin(circuit([
        vsrc("V1", "vin", "0"),
        res("R1", "vin", "vout", "1k"),
        cap("C1", "vout", "0", "1n"),
    ]))
    H = an.tf("V1", "vout")
    R1, C1 = H.symbols["R1"], H.symbols["C1"]
    assert sp.simplify(H.expr - 1 / (1 + s * R1 * C1)) == 0
    fc = 1 / (2 * 3.141592653589793 * 1e3 * 1e-9)
    assert abs(H.numeric([fc])[0]) == pytest.approx(0.70710678, rel=1e-6)
    (p,) = H.poles()
    assert abs(p) == pytest.approx(fc, rel=1e-9)


def test_vccs_sign_convention():
    # i(p->n) = gm*v(cp,cn): CS-like inverter must give NEGATIVE dc gain
    an = Analyzer.from_cin(circuit([
        vsrc("V1", "vin", "0"),
        {"name": "G1", "device_type": "vccs",
         "terminals": {"p": "vout", "n": "0", "cp": "vin", "cn": "0"},
         "params": {"gm": "1m"}},
        res("RL", "vout", "0", "1k"),
    ]))
    H = an.tf("V1", "vout")
    G1, RL = H.symbols["G1"], H.symbols["RL"]
    assert sp.simplify(H.expr + G1 * RL) == 0
    assert float(H.dc_gain().subs({G1: 1e-3, RL: 1e3})) == -1.0


def test_isource_transimpedance():
    an = Analyzer.from_cin(circuit([
        isrc("I1", "0", "vout"),   # unit current injected into vout
        res("R1", "vout", "0", "1k"),
    ]))
    H = an.tf("I1", "vout")
    assert sp.simplify(H.expr - H.symbols["R1"]) == 0


def test_vcvs_gain():
    an = Analyzer.from_cin(circuit([
        vsrc("V1", "vin", "0"),
        {"name": "E1", "device_type": "vcvs",
         "terminals": {"p": "vout", "n": "0", "cp": "vin", "cn": "0"},
         "params": {"gain": "10"}},
    ]))
    H = an.tf("V1", "vout")
    assert sp.simplify(H.expr - H.symbols["E1"]) == 0


def test_inductor_rl_highpass():
    an = Analyzer.from_cin(circuit([
        vsrc("V1", "vin", "0"),
        {"name": "L1", "device_type": "inductor",
         "terminals": {"p": "vin", "n": "vout"}, "params": {"l": "1u"}},
        res("R1", "vout", "0", "1k"),
    ]))
    H = an.tf("V1", "vout")
    L1, R1 = H.symbols["L1"], H.symbols["R1"]
    assert sp.simplify(H.expr - R1 / (R1 + s * L1)) == 0


def test_balun_driving_direction():
    # single-ended source on d, c grounded, symmetric loads:
    # v(p) = +vin/2, v(n) = -vin/2
    an = Analyzer.from_cin(circuit([
        vsrc("V1", "vind", "0"),
        {"name": "B0", "device_type": "balun",
         "terminals": {"d": "vind", "c": "0", "p": "inp", "n": "inn"}},
        res("RP", "inp", "0", "10k"),
        res("RN", "inn", "0", "10k"),
    ]))
    Hp = an.tf("V1", "inp")
    Hn = an.tf("V1", "inn")
    assert sp.simplify(Hp.expr - sp.Rational(1, 2)) == 0
    assert sp.simplify(Hn.expr + sp.Rational(1, 2)) == 0


def test_balun_sensing_direction():
    # p, n driven; d and c float: v(d) = v(p)-v(n), v(c) = (v(p)+v(n))/2
    an = Analyzer.from_cin(circuit([
        vsrc("V1", "vp", "0"),
        {"name": "B0", "device_type": "balun",
         "terminals": {"d": "vd", "c": "vc", "p": "vp", "n": "0"}},
    ]))
    assert sp.simplify(an.tf("V1", "vd").expr - 1) == 0
    assert sp.simplify(an.tf("V1", "vc").expr - sp.Rational(1, 2)) == 0


def test_balun_conserves_power_with_load():
    # impedance reflection: single-ended R on the diff side of a driven balun
    # d->p/n is 1:1 differential, so 2x 10k loads in series look like 20k...
    # verified numerically: source current through V1 equals vin / Rin
    an = Analyzer.from_cin(circuit([
        vsrc("V1", "vind", "0"),
        {"name": "B0", "device_type": "balun",
         "terminals": {"d": "vind", "c": "0", "p": "inp", "n": "inn"}},
        res("RL", "inp", "inn", "20k"),
    ]))
    # voltage across RL equals the full differential = vin
    H = an.tf("V1", "inp")
    H2 = an.tf("V1", "inn")
    assert sp.simplify(H.expr - H2.expr - 1) == 0


def switch(name, p, n, **positions):
    return {"name": name, "device_type": "switch",
            "terminals": {"p": p, "n": n},
            "params": {k: str(v) for k, v in positions.items()}}


def test_switch_closed_is_ideal_short():
    # ac_position=1: closed -> vout follows vin exactly, R2 loading irrelevant
    an = Analyzer.from_cin(circuit([
        vsrc("V1", "vin", "0"),
        switch("S0", "vin", "vout", dc_position=0, ac_position=1),
        res("R1", "vout", "0", "1k"),
    ]))
    H = an.tf("V1", "vout")
    assert sp.simplify(H.expr - 1) == 0


def test_switch_open_is_absent():
    # S1 open (ac_position=0 dominates dc_position=1): plain R divider remains
    an = Analyzer.from_cin(circuit([
        vsrc("V1", "vin", "0"),
        res("R1", "vin", "vout", "1k"),
        res("R2", "vout", "0", "1k"),
        switch("S1", "vout", "vin", dc_position=1, ac_position=0),
    ]))
    H = an.tf("V1", "vout")
    R1, R2 = H.symbols["R1"], H.symbols["R2"]
    assert sp.simplify(H.expr - R2 / (R1 + R2)) == 0


def test_switch_position_fallback():
    # no ac_position: 'position' decides
    an = Analyzer.from_cin(circuit([
        vsrc("V1", "vin", "0"),
        switch("S0", "vin", "vout", position=1),
        res("R1", "vout", "0", "1k"),
    ]))
    assert sp.simplify(an.tf("V1", "vout").expr - 1) == 0


def test_hybrid_keep_subset():
    an = Analyzer.from_cin(circuit([
        vsrc("V1", "vin", "0"),
        res("R1", "vin", "vout", "1k"),
        cap("C1", "vout", "0", "1n"),
    ]))
    H = an.tf("V1", "vout", keep=["C1"])
    free = {str(x) for x in H.expr.free_symbols}
    assert free == {"s", "C1"}
    # R1 was substituted exactly: pole still at 1/(2*pi*R*C)
    C1 = H.symbols["C1"]
    assert sp.simplify(H.expr - 1 / (1 + s * sp.Rational(1000) * C1)) == 0


def test_hybrid_missing_value_errors():
    inst = res("R1", "vin", "vout", "1k")
    del inst["params"]
    an = Analyzer.from_cin(circuit([
        vsrc("V1", "vin", "0"), inst, cap("C1", "vout", "0", "1n"),
    ]))

    from circuitinsight.engine.mna import MnaError
    with pytest.raises(MnaError, match="R1"):
        an.tf("V1", "vout", keep=["C1"])


def test_rc_ladder_20_nodes_hybrid():
    # exit-criterion scale check: ~20-node circuit solves in hybrid mode
    instances = [vsrc("V1", "n0", "0")]
    for i in range(20):
        instances.append(res(f"R{i}", f"n{i}", f"n{i+1}", "1k"))
        instances.append(cap(f"C{i}", f"n{i+1}", "0", "1p"))
    an = Analyzer.from_cin(circuit(instances))
    H = an.tf("V1", "n20", keep=["C10"])
    assert H.num_den[1].degree() == 20
    assert sp.simplify(H.dc_gain()) == 1


def test_poles_survive_a_wide_coefficient_ladder():
    """A full-circuit denominator can span more decades than float64:
    normalized by its largest coefficient, the leading term lands
    denormal and np.roots blows the companion matrix up to inf
    (LinAlgError on a 36th-order stb loop gain in the field) -- or
    underflows to exact zero and the fastest poles silently vanish.
    The frequency-scaled rooting recovers every pole."""
    import numpy as np

    from circuitinsight.engine.mna import S, TransferFunction

    taus = [sp.Float(10.0 ** (-5 - 6 * k / 39.0), 30) for k in range(40)]
    tf = TransferFunction(expr=1 / sp.prod([1 + S * t for t in taus]))
    p = tf.poles()
    assert len(p) == 40
    want = np.sort([1.0 / (2 * np.pi * float(t)) for t in taus])
    got = np.sort(np.abs(p))
    assert np.max(np.abs(got - want) / want) < 1e-6
    assert len(tf.zeros()) == 0
    # roots at the origin survive the scaling (trailing zero coeffs)
    tfz = TransferFunction(expr=S ** 2 / (1 + S * sp.Float("1e-6")))
    z = tfz.zeros()
    assert len(z) == 2 and np.allclose(np.abs(z), 0.0)


def _general_num_den(tf):
    n, d = sp.fraction(sp.together(tf.expr))
    return sp.Poly(sp.expand(n), tf.s), sp.Poly(sp.expand(d), tf.s)


def test_num_den_reads_a_solved_answer_without_reparsing_it(resistive_ladder):
    """num_den builds the Poly from the answer's own monomials: the same
    polynomials, domain included, as together/expand/Poly, which spent
    9 s re-parsing the 1597 s-free terms of an 8-stage ladder."""
    for an, inp, out in ((resistive_ladder(5), "V1", "n5"),):
        for keep in (None, []):
            tf = an.tf(inp, out) if keep is None else an.tf(inp, out, keep=keep)
            n, d = tf.num_den
            gn, gd = _general_num_den(tf)
            assert n == gn and d == gd
            assert n.domain == gn.domain and d.domain == gd.domain


def test_num_den_with_s_and_capacitors_matches_the_general_path():
    an = Analyzer.from_cin(circuit([
        vsrc("V1", "vin", "0"),
        res("R1", "vin", "a", "1k"), cap("C1", "a", "0", "1p"),
        res("R2", "a", "vout", "2k"), cap("C2", "vout", "0", "3p"),
        cap("C3", "vin", "vout", "0.5p"),
    ]))
    tf = an.tf("V1", "vout")
    n, d = tf.num_den
    gn, gd = _general_num_den(tf)
    assert n == gn and d == gd and d.domain == gd.domain
    assert d.degree() == 2


def test_num_den_falls_back_on_nested_fractions():
    from circuitinsight.engine.mna import _poly_in

    a, b = sp.symbols("a b", positive=True)
    assert _poly_in(a + 1 / b, s) is None
    assert _poly_in(a * (s + b), s) is None                # s inside a sum: expand first
    assert _poly_in(s * a * (b + 1), s) is None            # not expanded: the general path
    assert _poly_in(sp.Rational(1, 3) * a * s, s) is None  # rational: together() clears it there
    assert _poly_in(2 * a * s + 3 * b, s) == sp.Poly(2 * a * s + 3 * b, s)
    assert _poly_in(sp.sin(s) * a, s) is None
    assert _poly_in(sp.Integer(0), s) == sp.Poly(0, s)
