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


def test_the_pole_formula_numerals_reach_their_own_stories():
    """The p1 line is round_expr's form, scaled so one term reads 1: each
    numeral it shows is a numeral of D(s) over that term's. They were
    tagged with the line alone, so the deep pass never reached them and
    their hover read the same before and after it (field report on
    tb_ota2s_stb). Now each is tagged with its own D numeral and the
    normaliser's, and the hover subtracts their per-numeral shares."""
    import re
    import warnings

    from circuitinsight.gui.view import expr_katex, numeral_tips
    from circuitinsight.gui.view.simplify import root_numeral_map
    from circuitinsight.gui.view.format import katex_attr
    from circuitinsight.session import SessionController

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        c = SessionController.open(FIX / "miller" / "tb_ota2s_stb.cin.json",
                                   FIX / "miller" / "psf_stb")
        r = c.loop_gain("IPRB0", keep=["gm_I0_MP2", "I0.Cc"],
                        form="lowest", strategy="plain",
                        strategy_opts={"gain_db": 1.0, "phase_deg": 10.0},
                        band_fmin=1.0, band_fmax=1e6)
        st = c.explain_numerals(r.inp, r.out, keep=r.keep, zeroed=r.zeroed)
        deep = c.explain_per_numeral(r.inp, r.out, keep=r.keep,
                                     zeroed=r.zeroed, fast=True)
    tags = root_numeral_map(r).get("p1")
    assert tags, "the p1 formula maps onto D(s) term by term"
    for tag in tags.values():
        own, _, over = tag.partition("/")
        assert over.startswith("den:") and own.startswith("den:")

    def p1_tags(pay):
        line = next(ln for ln in pay["lines"] if ln.startswith("p_1"))
        return re.findall(r"htmlData\{num=([^,}]*),line=p1\}", line)

    # the page sees the tags and the table keys as the payload spells
    # them (katex_attr), so the test reads the payload, not the tips
    shown = p1_tags(expr_katex(r, numerals={}))
    assert shown and set(shown) <= {katex_attr(t) for t in tags.values()}
    # before the deep pass: only the line's ratio story exists, and the
    # view nudges; after it every tagged numeral has its own hover
    before = expr_katex(r, numerals=numeral_tips(st, result=r))
    assert not set(shown) & set(before["numerals"])
    after = expr_katex(r, numerals=numeral_tips(st, deep, result=r))
    for t in shown:
        assert "divided by the numeral of the" in after["numerals"][t]
        assert "A share is the change of this number" in after["numerals"][t]
    assert "p1" in after["numerals"]      # the line story stays underneath


def test_every_numeral_tag_meets_its_hover_as_the_page_spells_it():
    """KaTeX writes the middle dot of a monomial back as \\cdotp inside an
    \\htmlData value, so a tag 'den:1:CL·gds' reached the page as
    'den:1:CL\\cdotpgds' and missed its table entry: every per-numeral
    hover of a multi-letter monomial showed the run-me prompt after the
    deep pass (field report). Tags and keys are spelled KaTeX-safe;
    after the deep pass every fine tag on every line has its hover."""
    import re
    import warnings

    from circuitinsight.gui.view import expr_katex, numeral_tips
    from circuitinsight.session import SessionController

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        c = SessionController.open(FIX / "miller" / "tb_ota2s_stb.cin.json",
                                   FIX / "miller" / "psf_stb")
        r = c.loop_gain("IPRB0", keep=["gm_I0_MP2", "I0.Cc"],
                        form="lowest", strategy="plain",
                        strategy_opts={"gain_db": 1.0, "phase_deg": 10.0},
                        band_fmin=1.0, band_fmax=1e6)
        st = c.explain_numerals(r.inp, r.out, keep=r.keep, zeroed=r.zeroed)
        deep = c.explain_per_numeral(r.inp, r.out, keep=r.keep,
                                     zeroed=r.zeroed, fast=True)
    pay = expr_katex(r, numerals=numeral_tips(st, deep, result=r))
    tags = [t for ln in pay["lines"]
            for t in re.findall(r"htmlData\{num=([^,}]*)", ln)]
    fine = [t for t in tags if t.count(":") >= 2]
    assert any("*" in t for t in fine), "a multi-letter monomial is tagged"
    assert not any("·" in t or "~" in t for t in tags)
    missing = [t for t in fine if t not in pay["numerals"]]
    assert not missing, missing


def test_katex_keeps_the_tag_spelling_the_view_uses():
    """The assumption behind katex_attr, checked against the bundled
    KaTeX itself where Node is installed: '·' is rewritten in a data
    value, the '*', '|', '/', '^' and '_' the tags use are not."""
    import shutil
    import subprocess

    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is not installed")
    import circuitinsight.gui as gui

    lib = Path(gui.__file__).parent / "assets" / "katex" / "katex.min.js"
    js = ("const k=require(process.argv[1]);const B=String.fromCharCode(92);"
          "for(const t of process.argv.slice(2)){const h=k.renderToString("
          "B+'htmlData{num='+t+',line=p1}{1}',{trust:true,strict:false});"
          "console.log(h.match(/data-num=\"([^\"]*)\"/)[1]);}")
    tags = ["den:1:CL*gds_I0_MN0|den:1:gm_x^2/den:0:1", "den:1:a·b"]
    out = subprocess.run([node, "-e", js, str(lib), *tags],
                         capture_output=True, text=True, check=True,
                         encoding="utf-8").stdout.split("\n")
    assert out[0] == tags[0]
    assert out[1] != tags[1]               # why katex_attr exists


def test_a_pole_formula_with_no_unit_term_still_gets_its_hovers(tmp_path):
    """With the compensation pruned by the simulator (no OP data for Cc
    and Rz, as on the field design), the p1 formula has no term reading
    1: round_expr scaled it by a common factor that is no numeral.
    Its numerals are still tied to their own D numerals and hover with
    their own shares; a numeral whose story is missing is named in the
    hover, never left to the run-me prompt after the deep pass."""
    import re
    import shutil
    import warnings

    from circuitinsight.gui.view import expr_katex, numeral_tips
    from circuitinsight.gui.view.simplify import root_numeral_map
    from circuitinsight.session import SessionController

    src = FIX / "miller"
    shutil.copy(src / "tb_ota2s_stb.cin.json", tmp_path)
    shutil.copytree(src / "psf_stb", tmp_path / "psf_stb")
    op = tmp_path / "psf_stb" / "dcOpInfo.info"
    text = op.read_text()
    for name in ("I0.Cc", "I0.Rz"):
        text, n = re.subn(r'"%s" "\w+" \(\n.*?\) PROP\(\n.*?\n\)\n'
                          % re.escape(name), "", text, flags=re.S)
        assert n == 1
    op.write_text(text)
    keep = ["gm_I0_MN0", "gm_I0_MP2", "CL", "gds_I0_MN0", "gds_I0_MN3",
            "cgs_I0_MP2", "cgd_I0_MP2", "gds_I0_MP2", "gds_I0_MP1",
            "cdb_I0_MP1", "cgb_I0_MP2"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        c = SessionController.open(tmp_path / "tb_ota2s_stb.cin.json",
                                   tmp_path / "psf_stb")
        r = c.loop_gain("IPRB0", keep=keep, form="lowest",
                        strategy="plain",
                        strategy_opts={"gain_db": 1.9, "phase_deg": 30.0},
                        band_fmin=1.0, band_fmax=72.9e6, max_elements=6)
        st = c.explain_numerals(r.inp, r.out, keep=r.keep, zeroed=r.zeroed)
        deep = c.explain_per_numeral(r.inp, r.out, keep=r.keep,
                                     zeroed=r.zeroed, fast=True)
    tags = root_numeral_map(r).get("p1")
    assert tags and not any("/" in t for t in tags.values())
    tips = numeral_tips(st, deep, result=r)
    for t in set(tags.values()):
        assert "the formula divides every numeral" in tips[t]
    # a story the deep pass did not deliver is named, not hidden
    one = next(iter(tags.values())).split("|")[0]
    thin = [s for s in deep if f"{s.part}:{s.k}:{s.mono}" != one]
    gap = numeral_tips(st, thin, result=r)
    hit = next(v for k, v in gap.items() if one in k.split("|"))
    assert "no per-numeral story of this name" in hit
    line = next(ln for ln in expr_katex(r, numerals=tips)["lines"]
                if ln.startswith("p_1"))
    assert ",line=p1}" in line


def test_the_singularities_follow_the_dc_gain():
    """Field request: the DC gain first, then the dominant pole and
    zero formulas with their units, then the transfer function and its
    numerator and denominator, which carry less designer insight."""
    import warnings

    from circuitinsight.gui.view.simplify import _expr_lines
    from circuitinsight.session import SessionController

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        c = SessionController.open(FIX / "miller" / "tb_ota2s_stb.cin.json",
                                   FIX / "miller" / "psf_stb")
        r = c.loop_gain("IPRB0", keep=["gm_I0_MP2", "I0.Cc"],
                        form="lowest", strategy="plain",
                        strategy_opts={"gain_db": 1.0, "phase_deg": 10.0},
                        band_fmin=1.0, band_fmax=1e6)
    labels = [lab.strip() for lab, _ in _expr_lines(r)]
    texts = [tex for _, tex in _expr_lines(r)]
    assert labels[0] == "T_0 ="
    at = {lab: i for i, lab in enumerate(labels) if lab}
    assert at["p_1 ="] < at["T(s) ="] < at["N(s) ="] < at["D(s) ="]
    # each formula's value and error right under it, then the numerals'
    # units, all before T(s)
    assert texts[at["p_1 ="] + 1].startswith(r"f_{p1} =")
    assert texts[at["z_1 ="] + 1].startswith(r"f_{z1} =")
    units = at["z_1 ="] + 2
    assert "numerals" in texts[units] and units < at["T(s) ="]
    assert not any("rad/s" in t for t in texts)


def test_a_shared_monomial_cancelled_from_the_pole_formula_still_maps():
    """With a gm kept that multiplies every term of a0 and a1, the p1
    formula cancels it and its terms no longer match D(s)'s one to one
    (field report: gm_MP1 ticked on tb_ota2s_stb, and the p1 hover fell
    back to the prompt). The shared monomial is put back before the
    match, so each numeral still finds its own D numeral."""
    import sympy as sp

    from circuitinsight.gui.view.simplify import _edge_numerals, _edge_ratio

    s, g, a, b, cl = sp.symbols("s gm_x gds_a gds_b CL")
    f = sp.Float
    d = sp.Poly(g * (f("2.5e-3") * a * b + f("1.0") * b ** 2)
                + s * g * cl * (f("7.0e-6") * a + f("1.0") * b), s)
    tags = _edge_numerals(d, "den", _edge_ratio(d))
    assert tags, "the formula maps once the shared gm_x is put back"
    for tag in tags.values():
        own, _, over = tag.partition("/")
        for key in own.split("|") + ([over] if over else []):
            assert "gm_x" in key


def test_an_empty_ratio_story_is_a_finding_not_a_prompt():
    """When no collapsed parameter moves p1 by 2 % per 1 %, the line's
    ratio story is empty. It was left out of the table, so the hover
    asked to run Explain the numbers after it had run (field report,
    12 kept). Now the hover says the kept letters set the pole."""
    from types import SimpleNamespace as NS

    from circuitinsight.gui.view import numeral_tips

    stories = [NS(part="den", k=0, contributors=[("gds_z", 0.40)]),
               NS(part="den", k=1, contributors=[("gds_z", 0.39)])]
    tips = numeral_tips(stories)
    assert "the kept letters set it" in tips["p1"]
    assert "the kept letters set it" in tips["p1*"]


def test_a_numeral_hover_reads_in_plain_words():
    """Field request: the hover said 'den s^1 · CL·gds_I0_MN0·gm_I0_MP1
    — ≈ gm_MN2 -79%', which a designer could not read. It now names the
    polynomial and the power of s in words, the product of kept letters
    as the formula shows it, marks an unconfirmed share as such, and
    says how to read a share and how to confirm one."""
    from types import SimpleNamespace as NS

    from circuitinsight.gui.view import numeral_tips

    deep = [NS(part="den", k=1, mono="CL·gds_a", value=1.0,
               contributors=[("gm_b", -0.79), ("gmbs_c", 0.19)],
               approx=True)]
    tip = numeral_tips([], deep)["den:1:CL·gds_a"]
    assert "The numeral of D(s)'s s¹ term on CL·gds_a" in tip
    assert "gm_b −79 %" in tip and "gmbs_c +19 %" in tip
    assert "(unconfirmed)" in tip and "keep fewer letters" in tip
    assert "A share is the change of this number" in tip
    assert "den s^" not in tip


def test_the_fast_pass_confirms_a_loop_gain_and_agrees_with_exact(tmp_path):
    """Field report: with Cc and Rz pruned by the simulator and many
    letters kept, the fast pass left nearly every numeral unconfirmed
    (358 of 364). Three causes, each fixed: the kept axes sampled at
    small integers (ill-conditioned across many axes, now a complex
    circle like s); one anchor per polynomial set the scale of a whole
    radius, and the denominator's sat at a power that radius rebuilt
    badly (now the ratio most slots agree on); and three fixed radii
    missed the higher powers of s (now a radius aimed at each). It also
    gave the tail gm_MN2, common to every numeral of both polynomials,
    +99.5 % on each, where the exact pass drops a common share."""
    import dataclasses
    import re
    import shutil
    import warnings

    from circuitinsight.analysis import explain as ex
    from circuitinsight.analysis.loopgain import loop_gain, tian_linear
    from circuitinsight.session import SessionController

    src = FIX / "miller"
    shutil.copy(src / "tb_ota2s_stb.cin.json", tmp_path)
    shutil.copytree(src / "psf_stb", tmp_path / "psf_stb")
    op = tmp_path / "psf_stb" / "dcOpInfo.info"
    text = op.read_text()
    for name in ("I0.Cc", "I0.Rz"):
        text, n = re.subn(r'"%s" "\w+" \(\n.*?\) PROP\(\n.*?\n\)\n'
                          % re.escape(name), "", text, flags=re.S)
        assert n == 1
    op.write_text(text)
    keep = ["gm_I0_MN0", "gm_I0_MP2", "CL", "gds_I0_MN0", "gds_I0_MN3"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        c = SessionController.open(tmp_path / "tb_ota2s_stb.cin.json",
                                   tmp_path / "psf_stb")
        r = c.loop_gain("IPRB0", keep=keep, form="lowest",
                        strategy="plain",
                        strategy_opts={"gain_db": 1.9, "phase_deg": 30.0},
                        band_fmin=1.0, band_fmax=72.9e6, max_elements=6)
        sysm = c._analyzer_for(None).system("IPRB0")
        vals = dict(sysm.values)
        vals.update({n: 0.0 for n in r.zeroed if n in vals})
        sysm = dataclasses.replace(sysm, values=vals)
        expr = loop_gain(sysm, "IPRB0", list(r.keep)).expr
        num, den = tian_linear(sysm, "IPRB0")
        fast = ex.explain_loop_per_numeral_fast(
            sysm, "IPRB0", list(r.keep), expr, top=1000, min_share=0.0)
        exact = ex.explain_per_numeral_cancelled(
            sysm, num, den, list(r.keep), expr, top=1000, min_share=0.0)
    assert fast and not any(s.approx for s in fast)
    want = {(s.part, s.k, s.mono): dict(s.contributors) for s in exact}
    for s in fast:
        got, ref = dict(s.contributors), want[(s.part, s.k, s.mono)]
        assert "gm_MN2" not in got
        for p in set(got) | set(ref):
            assert abs(got.get(p, 0.0) - ref.get(p, 0.0)) < 1e-4, (s, p)


def test_a_numeral_names_the_parameter_a_tick_turns_into_a_letter():
    """Field request: the 78.41 u of a p1 formula was mostly
    gmbs_I0_MN0, found only by searching the keep list. After the deep
    pass every numeral's hover names its largest part and offers it as
    a click, and the payload carries the map as the page spells the
    tags."""
    import warnings

    from circuitinsight.gui.view import (expr_katex, numeral_ticks,
                                         numeral_tips)
    from circuitinsight.gui.view.format import katex_attr
    from circuitinsight.session import SessionController

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        c = SessionController.open(FIX / "miller" / "tb_ota2s_stb.cin.json",
                                   FIX / "miller" / "psf_stb")
        r = c.loop_gain("IPRB0", keep=["gm_I0_MP2", "I0.Cc"],
                        form="lowest", strategy="plain",
                        strategy_opts={"gain_db": 1.0, "phase_deg": 10.0},
                        band_fmin=1.0, band_fmax=1e6)
        st = c.explain_numerals(r.inp, r.out, keep=r.keep, zeroed=r.zeroed)
        deep = c.explain_per_numeral(r.inp, r.out, keep=r.keep,
                                     zeroed=r.zeroed, fast=True)
    ticks = numeral_ticks(deep, result=r)
    by = {f"{s.part}:{s.k}:{s.mono}": s for s in deep}
    for key, s in by.items():
        if s.contributors:
            want = max(s.contributors, key=lambda t: abs(t[1]))[0]
            assert ticks[key] == want
            assert want not in r.keep            # a letter already is none
    assert any("/" in t for t in ticks), "the root formulas offer ticks"
    # a root-formula numeral is a ratio over the term shown as 1: its
    # tick is the largest share of the ratio, the hover's first, never a
    # parameter common to both that cancels in it
    for tag, name in ticks.items():
        own, _, over = tag.partition("/")
        if not over:
            continue
        less = dict(by[over].contributors) if over in by else {}
        acc = {}
        for k in own.split("|"):
            mine = dict(by[k].contributors) if k in by else {}
            for n in set(mine) | set(less):
                acc[n] = acc.get(n, 0.0) + abs(mine.get(n, 0.0)
                                               - less.get(n, 0.0))
        assert name == max(acc, key=acc.get), tag
    tips = numeral_tips(st, deep, result=r)
    some = next(t for t in ticks if t in tips)
    assert f"to tick {ticks[some]}" in tips[some]
    pay = expr_katex(r, numerals=tips, numticks=ticks)
    assert set(pay["numticks"]) == {katex_attr(t) for t in ticks}

