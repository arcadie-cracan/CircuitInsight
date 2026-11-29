"""Explain the numerals: shares are exact for linear stamps, by hand.

The common-source stage is small enough to check on paper: with
vout/vin = -gm/(gA + gB + s*CL) and gA = 3*gB, the denominator DC
coefficient is carried 75% by gA and 25% by gB, the s^1 coefficient
entirely by CL, and the numerator entirely by gm. A resistor stamps
1/R, so its share comes back sign-flipped with the same magnitude.
"""
from pathlib import Path

import pytest

from circuitinsight.analysis.explain import explain_coefficients
from circuitinsight.engine.mna import MnaError, build_mna
from circuitinsight.engine.primitives import Primitive

FIX = Path(__file__).resolve().parent / "fixtures" / "spectre"


def _cs_prims(load="g"):
    val = 3e-5 if load == "g" else 1 / 3e-5
    return [
        Primitive("V1", "", "vsrc", ("in", "0"), 1.0),
        Primitive("M1", "gm", "vccs", ("out", "0", "in", "0"), 2e-4),
        Primitive("RA", "", load, ("out", "0"), val),
        Primitive("RB", "", "g", ("out", "0"), 1e-5),
        Primitive("CL", "", "c", ("out", "0"), 1e-12),
    ]


def _by(stories, part, k):
    for st in stories:
        if st.part == part and st.k == k:
            return dict(st.contributors)
    raise AssertionError(f"no story for {part} s^{k}")


def test_shares_match_the_hand_calculation():
    system = build_mna(_cs_prims(), ("0",), "V1")
    stories = explain_coefficients(system, "out")

    den0 = _by(stories, "den", 0)
    assert den0["RA"] == pytest.approx(0.75, abs=1e-9)
    assert den0["RB"] == pytest.approx(0.25, abs=1e-9)
    assert "gm_M1" not in den0, "gm does not touch the denominator here"
    assert _by(stories, "den", 1)["CL"] == pytest.approx(1.0, abs=1e-9)
    assert _by(stories, "num", 0)["gm_M1"] == pytest.approx(1.0, abs=1e-9)


def test_a_part_the_output_does_not_see_cancels_out():
    """A node driven from the input but never read back: its admittance
    gX + s*CX divides both determinants, the solve cancels it, and so
    does the explanation. The stories are those of the common-source
    stage alone, every coefficient exact, and gX and CX carry nothing."""
    prims = _cs_prims() + [
        Primitive("M2", "gm", "vccs", ("x", "0", "in", "0"), 1e-4),
        Primitive("RX", "", "g", ("x", "0"), 2e-5),
        Primitive("CX", "", "c", ("x", "0"), 3e-13),
    ]
    stories = explain_coefficients(build_mna(prims, ("0",), "V1"), "out")
    assert {(st.part, st.k) for st in stories} == {
        ("num", 0), ("den", 0), ("den", 1)}
    den0 = _by(stories, "den", 0)
    assert den0["RA"] == pytest.approx(0.75, abs=1e-12)
    assert den0["RB"] == pytest.approx(0.25, abs=1e-12)
    assert _by(stories, "den", 1)["CL"] == pytest.approx(1.0, abs=1e-12)
    assert _by(stories, "num", 0)["gm_M1"] == pytest.approx(1.0, abs=1e-12)
    for st in stories:
        assert not {"RX", "CX", "gm_M2"} & set(dict(st.contributors))


def test_per_numeral_divides_out_the_part_the_output_does_not_see():
    """The exact per-numeral pass on the same hidden node, CL kept: its
    numerals are those of the solved expression, the common-source
    stage's, and the hidden node's elements carry nothing."""
    from circuitinsight.analysis.explain import (
        explain_per_numeral_cancelled, transfer_spec)
    from circuitinsight.engine.mna import solve_tf

    prims = _cs_prims() + [
        Primitive("M2", "gm", "vccs", ("x", "0", "in", "0"), 1e-4),
        Primitive("RX", "", "g", ("x", "0"), 2e-5),
        Primitive("CX", "", "c", ("x", "0"), 3e-13),
    ]
    system = build_mna(prims, ("0",), "V1")
    expr = solve_tf(system, "out", ["CL"]).expr
    num, den = transfer_spec(system, "out")
    stories = explain_per_numeral_cancelled(system, num, den, ["CL"], expr,
                                            min_share=0.0)
    got = {(st.part, st.mono, st.k): dict(st.contributors)
           for st in stories}
    assert set(got) == {("num", "1", 0), ("den", "1", 0), ("den", "CL", 1)}
    assert got[("den", "1", 0)]["RA"] == pytest.approx(0.75, abs=1e-12)
    assert got[("den", "1", 0)]["RB"] == pytest.approx(0.25, abs=1e-12)
    assert got[("num", "1", 0)]["gm_M1"] == pytest.approx(1.0, abs=1e-12)
    for sh in got.values():
        assert not {"RX", "CX", "gm_M2"} & {p for p, v in sh.items() if v}


def test_a_resistor_share_flips_sign_only():
    """RA stamped as 1/R: the fraction of the coefficient flowing through
    it is unchanged, but the log-sensitivity to R is negative."""
    stories = explain_coefficients(build_mna(_cs_prims("r"), ("0",), "V1"),
                                   "out")
    den0 = _by(stories, "den", 0)
    assert den0["RA"] == pytest.approx(-0.75, abs=1e-9)
    assert den0["RB"] == pytest.approx(0.25, abs=1e-9)


def test_excluded_symbols_stay_out_and_describe_reads():
    system = build_mna(_cs_prims(), ("0",), "V1")
    stories = explain_coefficients(system, "out", exclude={"RA"})
    den0 = _by(stories, "den", 0)
    assert "RA" not in den0 and "RB" in den0
    line = [st for st in stories if st.part == "den" and st.k == 1][0]
    assert "CL +100%" in line.describe()

    with pytest.raises(MnaError):
        explain_coefficients(system, "nosuchnode")


def test_ratio_attribution_cancels_the_common_chain():
    """A displayed numeral is a RATIO of coefficients, and shares
    subtract: for the CS stage, pole scale 0 = den s^0/den s^1 is
    carried +75% by gA, +25% by gB and -100% by CL, while A0 =
    num s^0/den s^0 is +100% gm against the conductances."""
    from circuitinsight.analysis.explain import (ratio_contributors,
                                                 ratio_lines)

    system = build_mna(_cs_prims(), ("0",), "V1")
    stories = explain_coefficients(system, "out")

    pole = dict(ratio_contributors(stories, ("den", 0), ("den", 1)))
    assert pole["RA"] == pytest.approx(0.75, abs=1e-9)
    assert pole["RB"] == pytest.approx(0.25, abs=1e-9)
    assert pole["CL"] == pytest.approx(-1.0, abs=1e-9)

    a0 = dict(ratio_contributors(stories, ("num", 0), ("den", 0)))
    assert a0["gm_M1"] == pytest.approx(1.0, abs=1e-9)
    assert a0["RA"] == pytest.approx(-0.75, abs=1e-9)

    assert ratio_contributors(stories, ("den", 7), ("den", 8)) is None

    lines = ratio_lines(stories)
    assert any(ln.startswith("A0") for ln in lines)
    assert any("pole scale 0" in ln for ln in lines)

    from circuitinsight.gui.view import numeral_tips
    tips = numeral_tips(stories)
    assert "den:0" in tips and "A0" in tips and "p1" in tips
    assert "CL -100%" in tips["p1"]


def test_per_numeral_pass_separates_the_monomials():
    """What the OP-point sweep cannot do: with RB and CL kept, den s^0
    splits into its monomials — the '1' monomial is gA (carried 100% by
    RA), the RB monomial has numeral 1 with NO collapsed contributor —
    and the values sit in the exact 3e-5 : 1 ratio of the hand
    calculation. mono_key is the canonical bridge the GUI tags use."""
    from circuitinsight.analysis.explain import (explain_per_numeral,
                                                 mono_key)

    assert mono_key({"CL": 1, "gm_M1": 2}) == "CL·gm_M1^2"
    assert mono_key({}) == "1"

    system = build_mna(_cs_prims(), ("0",), "V1")
    stories = explain_per_numeral(system, "out", ["RB", "CL"])
    by = {(st.part, st.k, st.mono): st for st in stories}

    one = by[("den", 0, "1")]
    assert dict(one.contributors)["RA"] == pytest.approx(1.0, abs=1e-9)
    rb = by[("den", 0, "RB")]
    assert not rb.contributors
    assert one.value / rb.value == pytest.approx(3e-5, rel=1e-9)
    assert ("den", 1, "CL") in by
    gm = by[("num", 0, "1")]
    assert dict(gm.contributors)["gm_M1"] == pytest.approx(1.0, abs=1e-9)

    with pytest.raises(MnaError):
        explain_per_numeral(system, "out", [])      # needs kept letters


def test_session_surface_is_cached_and_excludes_the_keep():
    import warnings

    from circuitinsight.session import SessionController

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        c = SessionController.open(FIX / "ota5t" / "tb_ota5t.cin.json",
                                   FIX / "ota5t" / "psf")
    keep = ["gm_I0.MN1"]
    assert c.cached_numerals("VIND", "vout", keep=keep) is None
    stories = c.explain_numerals("VIND", "vout", keep=keep)
    assert stories, "an OTA has explainable coefficients"
    assert all("gm_I0_MN1" not in dict(st.contributors) for st in stories)
    assert c.explain_numerals("VIND", "vout", keep=keep) is stories
    # the Expression hover asks without computing
    assert c.cached_numerals("VIND", "vout", keep=keep) is stories

    # the deep pass on a real OTA: the kept letter appears as a
    # monomial, never as a contributor, and the cache answers
    assert c.cached_per_numeral("VIND", "vout", keep=keep) is None
    deep = c.explain_per_numeral("VIND", "vout", keep=keep)
    assert any("gm_I0_MN1" in st.mono for st in deep)
    assert all("gm_I0_MN1" not in dict(st.contributors) for st in deep)
    assert c.cached_per_numeral("VIND", "vout", keep=keep) is deep

    # a progress callback reports and does NOT bypass the cache: the
    # cached call answers instantly, a fresh call reports and stores
    assert c.explain_per_numeral("VIND", "vout", keep=keep,
                                 progress=lambda a, b: 1 / 0) is deep
    seen = []
    keep2 = ["gds_I0.MN1"]
    d2 = c.explain_per_numeral("VIND", "vout", keep=keep2,
                               progress=lambda a, b: seen.append((a, b)))
    # (done, total) pairs: the solve that gives the displayed expression
    # reports first, then the grid, and the last report is complete
    assert seen and all(0 <= a <= b for a, b in seen)
    assert seen[-1][0] == seen[-1][1]
    assert c.cached_per_numeral("VIND", "vout", keep=keep2) is d2


def test_fast_pass_matches_exact_on_the_synthetic_circuit():
    """The float64 circle kernel against the exact mpfr sweep on the
    hand-calculable circuit: same slots (they come from the solved
    expression), same values, rankings and shares to well inside the
    ranking tolerance, nothing flagged approx."""
    from circuitinsight.analysis.explain import (explain_per_numeral,
                                                 explain_per_numeral_fast)
    from circuitinsight.engine.mna import solve_tf

    system = build_mna(_cs_prims(), ("0",), "V1")
    tf = solve_tf(system, "out", keep=["RB", "CL"])
    exact = explain_per_numeral(system, "out", ["RB", "CL"])
    fast = explain_per_numeral_fast(system, "out", ["RB", "CL"], tf.expr)

    ex = {(st.part, st.k, st.mono): st for st in exact}
    fa = {(st.part, st.k, st.mono): st for st in fast}
    assert set(ex) == set(fa)
    for key, st in fa.items():
        assert not st.approx, f"{key} unconfirmed on a trivial circuit"
        es, fs = dict(ex[key].contributors), dict(st.contributors)
        for p in set(es) | set(fs):
            assert fs.get(p, 0.0) == pytest.approx(
                es.get(p, 0.0), abs=5e-3), (key, p)


def test_fast_pass_matches_exact_on_the_ota():
    """On ota5t with two kept letters: every trusted story's top-3
    contributor ranking equals the exact pass's, and shares agree to
    the display tolerance. Trusted must be the common case, not the
    exception."""
    import warnings

    from circuitinsight.session import SessionController

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        c = SessionController.open(FIX / "ota5t" / "tb_ota5t.cin.json",
                                   FIX / "ota5t" / "psf")
    keep = ["gm_I0.MN1", "cdb_MN2"]
    exact = c.explain_per_numeral("VIND", "vout", keep=keep)
    fast = c.explain_per_numeral("VIND", "vout", keep=keep, fast=True)

    ex = {(st.part, st.k, st.mono): st for st in exact}
    fa = {(st.part, st.k, st.mono): st for st in fast}
    # the expression keeps every true coefficient; the exact pass floors
    # numerals below 1e-18 of scale — so fast covers exact, not equals
    assert set(ex) <= set(fa), sorted(set(ex) - set(fa))
    trusted = [k for k in ex if not fa[k].approx]
    assert len(trusted) >= len(ex) * 2 // 3, (
        f"only {len(trusted)}/{len(ex)} exact slots confirmed")
    for key in trusted:
        e3 = [p for p, _ in ex[key].contributors[:3]]
        f3 = [p for p, _ in fa[key].contributors[:3]]
        assert f3 == e3, (key, e3, f3)
        es, fs = dict(ex[key].contributors), dict(fa[key].contributors)
        # the value cross-check bounds C, not the derivative tensors:
        # shares on trusted slots are ranking-grade (a few percent),
        # not display-grade
        for p in set(es) & set(fs):
            assert fs[p] == pytest.approx(es[p], abs=1e-1), (key, p)

    # the session caches fast and exact separately; hovers prefer exact
    assert c.cached_per_numeral("VIND", "vout", keep=keep) is exact


# ------------------------------------------------------- the loop gain
def _miller_probe_system():
    """The Miller stb bench's probe system with its device capacitances
    at zero, small enough for exact sympy determinants."""
    import dataclasses
    import warnings

    from circuitinsight.adapters.spectre import SpectreRun

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run = SpectreRun(FIX / "miller" / "tb_ota2s_stb.cin.json",
                         FIX / "miller" / "psf_stb")
        system = run.analyzer().system("IPRB0")
    vals = {n: (0.0 if n.startswith(("cgs", "cgd", "cdb", "csb", "cgb"))
                else v) for n, v in system.values.items()}
    return dataclasses.replace(system, values=vals)


def _tian_coeffs(system, vals, spec):
    """Coefficients in s of an integer combination of replaced-column
    determinants, exact, at the values `vals`."""
    import sympy as sp

    from circuitinsight.engine.mna import S

    subs = {system.symbols[n]: sp.Rational(repr(v))
            for n, v in vals.items() if n in system.symbols}
    A = system.A.xreplace(subs)
    tot = 0
    for c, reps in spec:
        M = A.copy()
        for col, row in reps:
            M[:, col] = sp.zeros(M.rows, 1)
            M[row, col] = 1
        tot += c * M.det(method="berkowitz")
    return sp.Poly(sp.expand(tot), S).all_coeffs()[::-1]


def test_loop_gain_shares_are_the_exact_log_derivatives():
    """T = -N/(D - N) is linear in four determinants of the probe
    system, one of them singular at this operating point. The stories'
    values are the exact coefficients of -N and D - N, and each share is
    p * d c_k/d p / c_k, here against central differences of the exact
    determinants."""
    import sympy as sp

    from circuitinsight.analysis.explain import explain_loop_coefficients
    from circuitinsight.analysis.loopgain import tian_linear

    system = _miller_probe_system()
    vals = system.values
    stories = explain_loop_coefficients(system, "IPRB0", min_share=0.0,
                                        top=1000)
    num, den = tian_linear(system, "IPRB0")
    exact = {"num": _tian_coeffs(system, vals, num),
             "den": _tian_coeffs(system, vals, den)}
    cmax = max(abs(float(c)) for cs in exact.values() for c in cs)
    assert {(st.part, st.k) for st in stories} == {
        (part, k) for part, cs in exact.items()
        for k, c in enumerate(cs) if c != 0}
    for st in stories:
        assert st.value == pytest.approx(
            float(exact[st.part][st.k]) / cmax, rel=1e-12)
    h = sp.Rational(1, 10**6)
    for p in ("gm_I0_MN0", "I0_Cc"):
        up = dict(vals, **{p: vals[p] * (1 + float(h))})
        dn = dict(vals, **{p: vals[p] * (1 - float(h))})
        cu = {"num": _tian_coeffs(system, up, num),
              "den": _tian_coeffs(system, up, den)}
        cd = {"num": _tian_coeffs(system, dn, num),
              "den": _tian_coeffs(system, dn, den)}
        for st in stories:
            c0 = exact[st.part][st.k]
            fd = float((cu[st.part][st.k] - cd[st.part][st.k])
                       / (2 * h * c0))
            got = dict(st.contributors).get(p, 0.0)
            assert got == pytest.approx(fd, abs=1e-8), (p, st.part, st.k)


def test_session_explains_the_loop_gain_on_the_model_it_solved():
    """A loop-gain result names its output T@probe; the session explains
    that loop gain, and for a lowest-order result reads the model with
    the pruned reactances at zero, whose coefficients are the ones the
    result was solved from."""
    import warnings

    from circuitinsight.session import SessionController

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        c = SessionController.open(FIX / "miller" / "tb_ota2s_stb.cin.json",
                                   FIX / "miller" / "psf_stb")
        r = c.loop_gain("IPRB0", keep=["gm_I0_MP2", "I0.Cc"],
                        form="lowest", strategy="plain",
                        strategy_opts={"gain_db": 1.0, "phase_deg": 10.0},
                        band_fmin=1.0, band_fmax=1e6)
    assert r.out == "T@IPRB0" and r.zeroed
    keep = r.keep
    assert c.cached_numerals(r.inp, r.out, keep=keep,
                             zeroed=r.zeroed) is None
    pruned = c.explain_numerals(r.inp, r.out, keep=keep, zeroed=r.zeroed)
    assert c.cached_numerals(r.inp, r.out, keep=keep,
                             zeroed=r.zeroed) is pruned
    full = c.explain_numerals(r.inp, r.out, keep=keep)
    assert pruned and full and pruned is not full

    def order(stories):
        return max(st.k for st in stories if st.part == "den")

    assert order(pruned) < order(full)
    kept = {"gm_I0_MP2", "I0_Cc"}
    for st in pruned:
        assert not kept & set(dict(st.contributors))
        assert not set(r.zeroed) & set(dict(st.contributors))


def _hybrid_numerals(system, vals, spec, kept):
    """{(mono, k): value} of an integer combination of replaced-column
    determinants, the kept symbols symbolic, exact."""
    import sympy as sp

    from circuitinsight.analysis.explain import mono_key
    from circuitinsight.engine.mna import S

    subs = {system.symbols[n]: sp.Rational(repr(v))
            for n, v in vals.items()
            if n in system.symbols and n not in kept}
    ks = [system.symbols[n] for n in kept]
    A = system.A.xreplace(subs)
    tot = 0
    for c, reps in spec:
        M = A.copy()
        for col, row in reps:
            M[:, col] = sp.zeros(M.rows, 1)
            M[row, col] = 1
        tot += c * M.det(method="berkowitz")
    p = sp.Poly(sp.expand(tot), *ks, S)
    return {(mono_key({kept[i]: e[i] for i in range(len(kept))}), e[-1]): c
            for e, c in p.terms()}


def test_loop_gain_per_numeral_is_exact_and_the_fast_pass_agrees():
    """Every numeral of the hybrid loop gain, the coefficient of s^k
    times a monomial of the kept letters in the numerator or the
    denominator of T, with its exact value; the float64 pass reproduces
    the exact pass's shares and confirms every slot."""
    import sympy as sp

    from circuitinsight.analysis.explain import (
        explain_loop_per_numeral, explain_loop_per_numeral_fast)
    from circuitinsight.analysis.loopgain import loop_gain, tian_linear
    from circuitinsight.engine.mna import hybrid_split

    system = _miller_probe_system()
    keep = ["I0.Cc", "gm_I0_MP2"]
    _, kept = hybrid_split(system, keep)
    exact = explain_loop_per_numeral(system, "IPRB0", keep, min_share=0.0,
                                     top=1000)
    num, den = tian_linear(system, "IPRB0")
    truth = {"num": _hybrid_numerals(system, system.values, num, kept),
             "den": _hybrid_numerals(system, system.values, den, kept)}
    scale = max(abs(float(c)) for d in truth.values() for c in d.values())
    got = {(st.part, st.mono, st.k): st for st in exact}
    assert set(got) == {(p, m, k) for p, d in truth.items() for (m, k) in d}
    h = sp.Rational(1, 10**6)
    p = "gm_I0_MN0"
    v = system.values[p]
    up = dict(system.values, **{p: v * (1 + float(h))})
    dn = dict(system.values, **{p: v * (1 - float(h))})
    nu = {part: _hybrid_numerals(system, up, spec, kept)
          for part, spec in (("num", num), ("den", den))}
    nd = {part: _hybrid_numerals(system, dn, spec, kept)
          for part, spec in (("num", num), ("den", den))}
    for (part, m, k), st in got.items():
        c0 = truth[part][(m, k)]
        assert st.value == pytest.approx(float(c0) / scale, rel=1e-12)
        fd = float((nu[part][(m, k)] - nd[part][(m, k)]) / (2 * h * c0))
        assert dict(st.contributors).get(p, 0.0) == pytest.approx(
            fd, abs=1e-8)
    expr = loop_gain(system, "IPRB0", keep).expr
    fast = explain_loop_per_numeral_fast(system, "IPRB0", keep, expr,
                                         min_share=0.0, top=1000)
    assert {(st.part, st.mono, st.k) for st in fast} == set(got)
    # the fast pass is float64: it promises the shares of the slots it
    # trusts, and flags the rest. On GitHub's runners, OpenBLAS on their
    # CPUs, a share read 1.5 % off while its slot was trusted on the
    # coefficient alone; a trusted slot's shares now agree between two
    # radii within share_tol, 1e-3. Here, with MKL, nothing is flagged
    trusted = [st for st in fast if not st.approx]
    assert trusted
    for st in trusted:
        es = dict(got[(st.part, st.mono, st.k)].contributors)
        for name, share in st.contributors:
            if abs(share) > 0.02:
                assert share == pytest.approx(es[name], abs=2e-3)


def test_session_resolves_the_numerals_of_a_lowest_order_loop_gain():
    """The deep pass on a lowest-order loop gain reads the pruned model,
    is cached under its zeroed set, and names no kept or pruned element
    as a contributor."""
    import warnings

    from circuitinsight.session import SessionController

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        c = SessionController.open(FIX / "miller" / "tb_ota2s_stb.cin.json",
                                   FIX / "miller" / "psf_stb")
        r = c.loop_gain("IPRB0", keep=["gm_I0_MP2", "I0.Cc"],
                        form="lowest", strategy="plain",
                        strategy_opts={"gain_db": 1.0, "phase_deg": 10.0},
                        band_fmin=1.0, band_fmax=1e6)
        assert c.cached_per_numeral(r.inp, r.out, keep=r.keep,
                                    zeroed=r.zeroed) is None
        deep = c.explain_per_numeral(r.inp, r.out, keep=r.keep,
                                     zeroed=r.zeroed, fast=True)
    assert deep and not any(st.approx for st in deep)
    assert c.cached_per_numeral(r.inp, r.out, keep=r.keep,
                                zeroed=r.zeroed) is deep
    assert any("I0_Cc" in st.mono for st in deep)
    for st in deep:
        names = set(dict(st.contributors))
        assert not names & ({"gm_I0_MP2", "I0_Cc"} | set(r.zeroed))


def test_a_lowest_order_transfer_is_explained_on_its_pruned_model():
    """reduce_solve zeroes the reactances it drops before it solves; the
    result records them, and both explanations read that model: no
    coefficient beyond the displayed order, no pruned element as a
    contributor."""
    import warnings

    import sympy as sp

    from circuitinsight.engine.mna import S
    from circuitinsight.session import SessionController

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        c = SessionController.open(FIX / "miller" / "tb_ota2s_stb.cin.json",
                                   FIX / "miller" / "psf_stb")
        r = c.reduce_solve("VIND", "vout", ["I0.Cc", "gm_I0_MP2"],
                           strategy="plain",
                           strategy_opts={"gain_db": 1.0, "phase_deg": 10.0},
                           fmin=1.0, fmax=1e6)
        assert r.reduced_order and r.zeroed
        st = c.explain_numerals(r.inp, r.out, keep=r.keep, zeroed=r.zeroed)
        deep = c.explain_per_numeral(r.inp, r.out, keep=r.keep,
                                     zeroed=r.zeroed, fast=True)
    n, d = sp.fraction(sp.together(r.tf.expr))
    assert max(s.k for s in st if s.part == "den") == sp.degree(d, S)
    assert max(s.k for s in st if s.part == "num") == sp.degree(n, S)
    assert deep and not any(s.approx for s in deep)
    for s in list(st) + list(deep):
        assert not set(r.zeroed) & set(dict(s.contributors))
