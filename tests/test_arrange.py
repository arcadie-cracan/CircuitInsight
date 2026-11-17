"""Formulas printed the way a hand analysis arranges them
(analysis/arrange.py): a parallel combination written as one."""
import sympy as sp

from circuitinsight.analysis.arrange import arranged, parallel_parts

(R1, rp, Rf1, Rf2, Cf2, Gm1, Gm2, Rb, Ro1, Ro2, C1, C2, Gm, R, CL) = sp.symbols(
    "R1 rp Rf1 Rf2 Cf2 Gm1 Gm2 Rb Ro1 Ro2 C1 C2 Gm R CL", positive=True)


def test_a_monomial_over_a_sum_is_a_parallel_combination():
    assert arranged(R1 * rp / (R1 + rp)) == "R1 || rp"
    assert arranged(R1 * Ro1 * Ro2 / (R1 * Ro1 + R1 * Ro2 + Ro1 * Ro2)) == "R1 || Ro1 || Ro2"
    common, branches = parallel_parts(R1 * rp / (R1 + rp))
    assert common == 1 and set(branches) == {R1, rp}


def test_the_common_factor_comes_out():
    # g_m2 (R_b || g_m1 r_o1 r_o2): a gain into a node two resistances share
    e = Gm1 * Gm2 * Rb * Ro1 * Ro2 / (Gm1 * Ro1 * Ro2 + Rb)
    assert arranged(e) == "Gm2*(Rb || Gm1*Ro1*Ro2)"
    common, branches = parallel_parts(e)
    assert common == Gm2 and set(branches) == {Rb, Gm1 * Ro1 * Ro2}
    # the value is the expression's
    v = {Gm1: 1e-4, Gm2: 2e-4, Rb: 1e6, Ro1: 1e5, Ro2: 2e5}
    par = 1 / sum(1 / b.subs(v) for b in branches)
    assert abs(float(common.subs(v) * par / e.subs(v)) - 1) < 1e-12


def test_a_sum_over_a_monomial_is_one_over_a_combination():
    assert arranged((Rf1 + Rf2) / (Cf2 * Rf1 * Rf2)) == "1/(Cf2*(Rf1 || Rf2))"
    assert arranged((Gm1 * Ro1 * Ro2 + Rb) / (CL * Gm1 * Rb * Ro1 * Ro2)) == "1/(CL*(Rb || Gm1*Ro1*Ro2))"


def test_a_branch_that_is_a_ratio_is_bracketed():
    assert arranged(Rb * Ro2 / (Gm1 * Ro1 * Ro2 + Rb)) == "Ro2 || (Rb/(Gm1*Ro1))"


def test_what_does_not_fit_is_left_alone():
    for e in (Gm / (C1 + C2),                   # longer as a combination
              C1 * C2 / (C1 + C2),              # capacitors in series, not in parallel
              Gm * R / (1 + Gm * R),            # a branch of one
              1 / (Gm1 * Gm2 * Ro1),            # no sum
              (Rb + Ro1) / (Gm1 * Ro1 * (Gm2 * Rb + 1)),
              Gm1 * (Ro1 - Ro2) / (Ro1 + Ro2),
              sp.sqrt(Gm1 * Gm2 / (C1 * C2))):
        assert parallel_parts(e) is None or arranged(e) == arranged(sp.sympify(e))
        assert "||" not in arranged(e)


def test_an_inverting_gain_keeps_its_combination():
    e = -Gm1 * Gm2 * Rb * Ro1 * Ro2 / (Gm1 * Ro1 * Ro2 + Rb)
    assert arranged(e) == "-Gm2*(Rb || Gm1*Ro1*Ro2)"
    assert arranged(-R1 * rp / (R1 + rp)) == "-(R1 || rp)"
    assert arranged(-(Rf1 + Rf2) / (Cf2 * Rf1 * Rf2)) == "-1/(Cf2*(Rf1 || Rf2))"
    assert "||" not in arranged(-Gm / (C1 + C2))
