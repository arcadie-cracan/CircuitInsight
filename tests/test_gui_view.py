"""Pure presentation helpers (gui/view.py): no Qt, plain Agg backend."""
import warnings
from pathlib import Path

import pytest

# view.py needs matplotlib (an optional [gui] dep). Guard it, or an install
# without the extra fails at COLLECTION and takes the whole suite down with it.
matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")

from circuitinsight import SessionController
from circuitinsight.gui import view

FIX = Path(__file__).resolve().parent / "fixtures" / "spectre" / "ota5t"
MILLER = Path(__file__).resolve().parent / "fixtures" / "spectre" / "miller"


@pytest.fixture(scope="module")
def session():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return SessionController.open(FIX / "tb_ota5t.cin.json", FIX / "psf")


@pytest.fixture(scope="module")
def result(session):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return session.solve("VIND", "vout", [])


def test_bode_figure(result):
    from matplotlib.figure import Figure

    fig = view.bode_figure(result)
    assert isinstance(fig, Figure)
    assert len(fig.axes) == 2                        # magnitude + phase
    assert len(fig.axes[0].lines) >= 2               # model + AC reference


def test_summary_and_table(result):
    s = view.summary_text(result)
    assert "DC gain" in s and "dB" in s and "poles" in s
    rows = view.poles_table(result)
    assert rows and all(len(r) == 3 for r in rows)


def test_expr_figure_renders(result):
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    fig = view.expr_figure(result)
    FigureCanvasAgg(fig).draw()          # forces mathtext parsing; raises if bad
    assert fig.axes


def test_markdown_report(result):
    md = view.markdown_report(result)
    assert md.startswith("# CircuitInsight")
    assert "A_{V0}" in md and "H(s)" in md


def test_ranking_rows():
    ranking = [("gm_M1", 12.3, 1.2e6), ("Cc", 4.5, 3.8e6)]
    values = {"gm_M1": 3.64e-4, "Cc": 6.38e-14}
    rows = view.ranking_rows(ranking, values)
    # (name, dcOp, score, peaks); eng() uses a thin space, so normalize
    def norm(s):
        return s.replace(" ", " ")
    assert rows[0][0] == "gm_M1"
    assert norm(rows[0][1]) == "364 uS"                    # gm in siemens
    assert norm(rows[1][1]) == "63.8 fF"                   # cap in femtofarad
    assert "M" in rows[0][3]                               # peaks @ 1.2 MHz
    # values optional -> dcOp blank, still 4 columns
    assert view.ranking_rows(ranking)[0][1] == ""


def test_op_unit():
    assert view.op_unit("gm_M1") == "S"
    assert view.op_unit("gds_M2") == "S"
    assert view.op_unit("cdb_M3") == "F"
    assert view.op_unit("Cc") == "F"
    # passive value symbols keyed by a hierarchical instance name: the element
    # type is the leaf, not the I0_ prefix (which used to read as amps)
    assert view.op_unit("I0_Cc") == "F"
    assert view.op_unit("CL") == "F"
    assert view.op_unit("I0_Rz") == "Ω"
    assert view.op_unit("I0.Cc") == "F"


def test_symbol_tex():
    # quantity typeset (g_m, g_ds, c_gd); instance leaf as subscript in base mode
    assert view.symbol_tex("gm_I0_MN1") == r"g_{m,\mathrm{MN1}}"
    assert view.symbol_tex("gds_I0_MP2") == r"g_{ds,\mathrm{MP2}}"
    assert view.symbol_tex("cgd_I0_MP2") == r"c_{gd,\mathrm{MP2}}"
    assert view.symbol_tex("gpi_Q1") == r"g_{\pi,\mathrm{Q1}}"     # greek subscript
    # passive value symbols: plain device name, no I0_ prefix reading as current
    assert view.symbol_tex("I0_Cc") == r"\mathrm{Cc}"
    assert view.symbol_tex("CL") == r"\mathrm{CL}"
    # full mode keeps the hierarchy for disambiguation
    assert view.symbol_tex("gm_I0_MN1", base=False) == r"g_{m,\mathrm{I0.MN1}}"
    assert view.symbol_tex("I0_Cc", base=False) == r"\mathrm{I0.Cc}"


def test_summary_simplified(result):
    import dataclasses

    r2 = dataclasses.replace(result, simplified=True, mag_err_db=0.4,
                             phase_err_deg=1.2, n_terms_full=99)
    s = view.summary_text(r2)
    assert "pruned within" in s and "0.400 dB" in s and "from 99" in s


def test_eng():
    assert view.eng(1235, "Hz").endswith("kHz")
    assert view.eng(12.9e6, "Hz").endswith("MHz")
    assert view.eng(0, "Hz").endswith("Hz")


def test_keep_set_never_changes_accuracy(session):
    """The most misread control in the tool.

    `keep` selects which parameters stay symbolic; the rest become the EXACT
    rationals of their OP values. So every keep set is exact and reproduces the
    same response. Only simplify() trades accuracy. If this ever fails, either
    the hybrid solve stopped being exact, or the keep set started approximating —
    both are serious.
    """
    ranked = [n for n, _, _ in session.rank_symbols("VIND", "vout")]
    fids = []
    for k in (0, 2, 4):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = session.solve("VIND", "vout", ranked[:k])
        fids.append(view.fidelity(r))
        assert r.keep == ranked[:k]

    # identical to well within numerical noise, across a 10x change in term count
    for f in fids[1:]:
        assert f[0] == pytest.approx(fids[0][0], abs=1e-6)
        assert f[1] == pytest.approx(fids[0][1], abs=1e-6)


def test_simplify_is_the_accuracy_knob(session):
    """A bigger budget must actually buy a shorter expression."""
    ranked = [n for n, _, _ in session.rank_symbols("VIND", "vout")][:4]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tight = session.simplify("VIND", "vout", ranked, mag_db=0.1, phase_deg=0.5)
        loose = session.simplify("VIND", "vout", ranked, mag_db=3.0, phase_deg=15.0)
    assert loose.n_terms < tight.n_terms          # brevity bought with error
    assert loose.n_terms < loose.n_terms_full


def test_kept_capacitor_appears_in_dominant_pole(session):
    """A kept capacitance must read as a LETTER somewhere. On a plain
    Solve of a compact circuit the letter lives in the EXACT SYMBOLIC
    N(s)/D(s); the closed-form dominant pole/zero belong to the
    SIMPLIFIED forms only (user decision 2026-08-29: on the exact
    solve the a0/a1 edge is a wall of coefficient terms -- symbolic-
    looking noise; measured count_ops 80 even on this 4-keep case)."""
    session.set_matches(*session.suggest_matches())
    keep = ["gm_I0_MN1", "gds_I0_MN1", "gds_I0_MP1", "cdb_I0_MP1"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = session.solve("VIND", "vout", keep)        # plain solve, no simplify
    assert not r.simplified

    lines = view._expr_lines(r)
    labels = {lbl.strip(): tex for lbl, tex in lines}
    # the closed-form edges are NOT shown on the exact solve
    assert "p_1 =" not in labels and "z_1 =" not in labels
    # and A_{V0}, being H(0), must be cap-free (a cap is open at DC)
    assert "c_{db" not in labels.get("A_{V0} =", "")
    # the full 5th-order solve is too big for the expanded symbolic form -- it
    # must fall back to numeric corners, not print a many-digit-integer ratio
    assert view._raw_tf_lines(r) == []

    # the letter payoff moved to the SIMPLIFIED form: one Simplify and
    # the kept capacitance reads as a letter in the compact p_1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rs = session.simplify("VIND", "vout", keep,
                              mag_db=1.0, phase_deg=5.0)
    labels_s = {lbl.strip(): tex
                for lbl, tex in view._expr_lines(rs)}
    assert "p_1 =" in labels_s
    assert "c_{db" in labels_s["p_1 ="], \
        "kept capacitance absent from the simplified p_1"


@pytest.fixture(scope="module")
def miller_reduced():
    """The paper's reduced 2nd-order two-stage solve, shared across tests."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        c = SessionController.open(MILLER / "tb_ota2s.cin.json", MILLER / "psf")
        c.set_matches(*c.suggest_matches())
        keep = ["gm_I0_MN1", "gm_I0_MP2", "I0_Cc", "CL",
                "gds_I0_MN1", "gds_I0_MP1", "gds_I0_MP2", "gds_I0_MN3"]
        return c.reduce_solve("VIND", "vout", keep, max_elements=2,
                              fmin=1e3, fmax=1e7)


@pytest.mark.slow
def test_reduced_solve_shows_symbolic_eq4_and_signs(miller_reduced):
    """The reduced 2nd-order solve is compact, so the Expression tab shows H(s)
    with SYMBOLIC coefficients -- the paper's eq. (4),
    g_m1(g_m5 - C_C s)/(C_C C_L s^2 + C_C g_m5 s + G_o1 G_o2) -- not numeric
    corners; and the dominant pole/zero carry s-plane signs (LHP pole negative,
    RHP zero positive), matching eq. (6) and the (1 +/- s/w) corner form."""
    r = miller_reduced
    lines = view._expr_lines(r)
    labels = {lbl.strip(): tex for lbl, tex in lines}

    # eq (4): symbolic N(s)/D(s) with the kept caps/conductances as letters,
    # typeset in base form (leaf names, g_m/g_ds, plain passive Cc)
    assert "N(s) =" in labels and "D(s) =" in labels
    assert r"\mathrm{Cc}" in labels["N(s) ="] and "g_{m," in labels["N(s) ="]
    assert "s^{2}" in labels["D(s) ="] and "g_{ds," in labels["D(s) ="]
    # no noise unit coefficients: sp.factor over floats is monic-with-a-
    # Float and used to leave '1 \cdot (...)' wrappers in every D(s) line
    for lbl in ("N(s) =", "D(s) ="):
        assert r"1 \cdot" not in labels[lbl], labels[lbl][:80]
        assert not labels[lbl].startswith("1.0"), labels[lbl][:80]
    assert any("exact\\ symbolic" in tex for _, tex in lines)   # not the corner note

    # eq (6) signs mirror the numeric s-plane roots
    assert r.poles_hz[0].real < 0                     # dominant pole in the LHP
    assert max(z.real for z in r.zeros_hz) > 0        # feedforward zero in the RHP
    def _neg(tex):                       # sign may sit outside or inside a frac
        return "-" in tex[:15]           # p_1 negative, z_1 positive
    assert _neg(labels["p_1 ="])          # -> p_1 shown negative (LHP)
    assert not _neg(labels["z_1 ="])      # -> z_1 shown positive (RHP)


def test_expr_katex_payload(miller_reduced):
    """The web-view payload: every device symbol identity-tagged for hover/click,
    values eng-formatted with the right unit -- while the matplotlib path stays
    tag-free (mathtext would choke on \\htmlData)."""
    p = view.expr_katex(miller_reduced)
    assert any(r"\htmlData{sym=gm_I0_MN1}" in ln for ln in p["lines"])
    assert any(r"\htmlData{sym=I0_Cc}" in ln for ln in p["lines"])
    assert p["values"]["I0_Cc"].endswith("pF")            # 14.7 pF, not pA
    assert p["values"]["gm_I0_MN1"].endswith("uS")
    # full-hierarchy variant still tags with the same raw identity
    pf = view.expr_katex(miller_reduced, base=False)
    assert any(r"\htmlData{sym=gm_I0_MN1}{g_{m,\mathrm{I0.MN1}}}" in ln
               for ln in pf["lines"])
    # and the mathtext path must never see the tags
    assert not any("htmlData" in tex
                   for _, tex in view._expr_lines(miller_reduced))


def test_eng_coeff_tex():
    assert view._eng_coeff_tex(5.936e-5) == r"59.36\,\mathrm{µ}"
    assert view._eng_coeff_tex(2.936e7) == r"29.36\,\mathrm{M}"
    assert view._eng_coeff_tex(-6.38e-14) == r"-63.8\,\mathrm{f}"
    assert view._eng_coeff_tex(0.5) == "0.5"              # comfortable range: plain
    assert view._eng_coeff_tex(1764.0) == r"1.764\,\mathrm{k}"


def test_latex_eng_no_scientific_notation():
    """Coefficients render in engineering prefixes, not sympy's a*10^b."""
    import sympy as sp
    gm, gds = sp.symbols("gm gds")
    e = (gm + sp.Float(5.936e-5)) / (gds + sp.Float(6.38e-14))
    s = view.latex_eng(e)
    assert r"\cdot 10^{" not in s                         # no scientific notation
    assert r"\mathrm{µ}" in s and r"\mathrm{f}" in s             # micro and femto present
    assert "engx" not in s                                # no leftover placeholder


def test_symbol_tex_covers_every_param_family():
    """gmbs once fell through to the passive branch and rendered as a bare
    instance name (A0 showed 'gm_MP0 + MP0'); gii_d/gii_m partitioned at
    the wrong underscore. Every join-key family must produce its
    conventional subscripted symbol."""
    from circuitinsight.gui.view import symbol_tex

    assert symbol_tex("gmbs_I0_MN0") == r"g_{mb,\mathrm{MN0}}"
    assert symbol_tex("gii_d_MN0") == r"g_{ii\,d,\mathrm{MN0}}"
    assert symbol_tex("gii_m_MP0") == r"g_{ii\,m,\mathrm{MP0}}"
    assert symbol_tex("kdg_I0_MN2") == r"k_{dg,\mathrm{MN2}}"
    assert symbol_tex("csub_Q3") == r"c_{sub,\mathrm{Q3}}"
    # passives keep rendering as plain device names
    assert symbol_tex("I0_Cc") == r"\mathrm{Cc}"


def test_latex_eng_coefficient_first_with_cdot():
    """The r2r denominator once rendered as 'RSP445 p': the placeholder
    token sorted after uppercase symbols (so the coefficient printed
    second) and math mode swallowed the lone space between factors. Now
    coefficients sort first and adjacent factors get an explicit cdot;
    the mu prefix no longer glues into micrograms."""
    import sympy as sp

    from circuitinsight.gui import view

    RSP, gm = sp.Symbol("RSP"), sp.Symbol("gm_MP0")
    den = RSP * sp.Float("4.45e-10") + sp.Symbol("gm_MN0")
    out = view.latex_eng(den)
    assert r"445\,\mathrm{p} \cdot \mathrm{RSP}" in out
    prod = sp.Float("2.576e-5") * gm
    out2 = view.latex_eng(prod)
    assert out2 == r"25.76\,\mathrm{µ} \cdot g_{m,\mathrm{MP0}}"


def test_round_expr_strips_a_common_balun_half():
    """A large A_0 where a balun's 0.5 multiplies EVERY term of numerator
    and denominator: sympy's float cancel/factor miss the common float,
    so round_expr strips it explicitly (a common factor is not part of
    the answer). A genuine mixed-coefficient ratio is left untouched."""
    import sympy as sp

    from circuitinsight.gui import view

    RSN, RSP = sp.symbols("RSN RSP")
    gens = sp.symbols("a b c d e f g h")
    half = sp.Float("0.5")
    num = sp.Add(*[half * RSN * RSP * x * y for x in gens
                   for y in gens[:4]][:30], half * sp.Float("5.7e-13") * RSP)
    den = sp.Add(*[half * RSN * RSP * x * y for x in gens
                   for y in gens[:5]][:36], half * sp.Symbol("i"))
    out = str(view.round_expr(num / den, factored=True))
    assert "0.5" not in out

    # a real mixed ratio (no shared scalar) must NOT be rescaled: its
    # coefficients survive (2 and 5 not divided down)
    mixed = (2 * gens[0] + 5 * gens[1]) / (3 * gens[2] + gens[3])
    sub = {g: v for g, v in zip(gens[:4], (3.0, 5.0, 2.0, 7.0))}
    assert float(view.round_expr(mixed).xreplace(sub)) == \
        pytest.approx(float(mixed.xreplace(sub)))
    assert "2" in str(view.round_expr(mixed))       # coeff 2 not stripped


def test_drop_common_scale_preserves_value():
    """Stripping the common factor cannot change what the expression
    evaluates to."""
    import sympy as sp

    from circuitinsight.gui import view

    a, b, c = sp.symbols("a b c")
    e = (sp.Rational(1, 2) * a + sp.Rational(1, 2) * b) / (sp.Rational(1, 2) * c)
    subs = {a: 3.0, b: 5.0, c: 2.0}
    assert float(view.round_expr(e).xreplace(subs)) == \
        pytest.approx(float(e.xreplace(subs)))


def test_mirror_map_pairs_p_and_n_nodes():
    """Trailing and MEDIAL p/n both pair (the fd bench's Miller port is
    outpi/outni); a single-ended design yields no pairs."""
    m = view.mirror_map(["outp", "outn", "outpi", "outni", "n1p", "n1n",
                         "I0.netp", "I0.netn", "vcm_sense", "tail"])
    assert m == {"outp": "outn", "outpi": "outni", "n1p": "n1n",
                 "I0.netp": "I0.netn"}
    assert view.mirror_map(["I0.net1", "vout", "vdd!"]) == {}


def test_mirror_map_drops_ambiguous_names():
    """A name that could mirror onto two partners is dropped, not guessed."""
    assert "pp" not in view.mirror_map(["pp", "pn", "np"])


def test_whatif_survives_overflowing_coefficients():
    """The what-if sliders keep a handful of symbols and freeze the rest as
    the EXACT rationals of the operating point. On a large circuit those
    rationals have hundreds of digits, so the compiled numpy function
    raises "int too large to convert to float" -- the evaluator must fall
    back to extended precision, as the plain TF evaluator already does."""
    import numpy as np
    import sympy as sp

    from circuitinsight.engine.mna import TransferFunction

    s, gm = sp.Symbol("s"), sp.Symbol("gm", positive=True)
    big = sp.Integer(10) ** 320
    tf = TransferFunction(expr=big * gm / (big * sp.Integer(10) ** 12
                                           * (1 + s / sp.Integer(10) ** 3)),
                          values={"gm": 1e-3}, symbols={"gm": gm})

    class _R:                                # the two attributes it reads
        keep, tf_ = ["gm"], tf

    r = _R()
    r.tf = tf
    names, evaluate = view.whatif_fn(r)
    assert names == ["gm"]

    f = np.array([1.0, 1e3, 1e6])
    got = evaluate(f, {"gm": 2.0})
    ref = 2e-3 / (1e12 * (1 + 2j * np.pi * f / 1e3))
    assert np.allclose(got, ref, rtol=1e-9)


def test_factored_display_groups_the_near_common_factor():
    """The cascode A0 denominator: five terms of which four carry
    gm_PM11 — irreducible as a whole, so sp.factor leaves the raw Add.
    collect() by the most-shared symbol exposes the structure; the
    display picks whichever form is more compact, exactly."""
    import sympy as sp

    g1, g2, g3, g4, g5, g6, G = sp.symbols(
        "g1 g2 g3 g4 g5 g6 G", positive=True)
    # the cascode shape: FOUR of five distinct monomials carry G (the
    # gm_PM11 of the field report); the fifth does not, so sp.factor
    # leaves the whole Add irreducible
    den = (sp.Float("1.023e-4") * g1 * g2 * G
           + sp.Float("7.19e-5") * g3 * g4 * G
           + sp.Float("4.13e-5") * g1 * g2 * g5
           + g1 * g2 * g5 * G + g3 * g6 * G)
    e = view.round_expr(sp.Integer(1) / den, factored=True)
    _, dshown = sp.fraction(sp.together(e))
    # round_expr rescales and rounds for display; the grouping claim is
    # about STRUCTURE: the shown form is more compact than its own
    # expansion, and the ratio's value survives to display tolerance
    assert sp.count_ops(dshown) < sp.count_ops(sp.expand(dshown)), \
        "the grouped form must be more compact than the raw Add"
    pt = {s: v for s, v in zip((g1, g2, g3, g4, g5, g6, G),
                               (1e-5, 2e-5, 3e-5, 4e-5, 5e-5, 6e-5,
                                7e-5))}
    got = complex(e.xreplace({k: sp.Float(v) for k, v in pt.items()}))
    ref = 1.0 / complex(den.xreplace(
        {k: sp.Float(v) for k, v in pt.items()}))
    assert abs(got / ref - 1) < 1e-3


def test_legend_survives_deletion_and_short_canvases(result):
    """Field report, twice: the legend vanished without any resize. Two
    killers, both covered — a redraw path that drops the legend must be
    resurrected by the draw hook, and on a shrunken canvas (the
    certificate hint appearing changes the canvas height by itself) the
    anchor must clamp inside the figure instead of clipping below it."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = view.bode_figure(result)
    FigureCanvasAgg(fig).draw()
    assert fig.legends

    # killer 1: the legend is gone; the draw hook must bring it back
    fig.legends[0].remove()
    assert not fig.legends
    view.refresh_legend(fig)
    assert fig.legends, "refresh must resurrect a missing legend"

    # ...and a rebuild at a label-less moment must NOT delete it
    keep = list(fig.legends)
    empty_ax = fig.add_subplot(3, 1, 3)      # no labeled lines here
    view.figure_legend(fig, empty_ax)
    assert fig.legends == keep, "no handles -> leave the legend alone"
    empty_ax.remove()

    # killer 2: a short canvas — the whole legend box stays inside
    small = Figure(figsize=(5.2, 1.6))
    view.bode_figure(result, fig=small)
    FigureCanvasAgg(small).draw()
    assert small.legends
    bb = small.legends[0].get_window_extent(
        renderer=small.canvas.get_renderer())
    assert bb.y0 >= -1.0, f"legend clipped below the figure ({bb.y0:.1f})"


def test_prepare_display_prewarms_the_expression_lines(result):
    """The 3-second freeze at solve completion: _expr_lines runs
    cancel/nsimplify over the whole result and executed on the GUI
    thread in _show. The worker now warms it via prepare_display; the
    GUI call must be a cache lookup — verified by making the expensive
    path impossible after the warm."""
    view.prepare_display(result, base=True, wrap=False)
    first = view._expr_lines(result, base=True, wrap=False)

    # patch at the HOME module: _expr_lines resolves round_expr there,
    # not through the package's re-export
    from circuitinsight.gui.view import simplify as _simplify

    # _wrapped_product renders the corner products on EVERY recompute
    # of a corners-form result (round_expr sites hide inside try/except
    # and the p1/z1 site is simplified-only now)
    real = _simplify._wrapped_product
    def boom(*a, **k):
        raise AssertionError("cache miss: the GUI thread would compute")
    _simplify._wrapped_product = boom
    try:
        again = view._expr_lines(result, base=True, wrap=False)
        assert again is first                    # a lookup, not a compute
        with pytest.raises(AssertionError):
            view._expr_lines(result, base=False, wrap=False)  # other key
    finally:
        _simplify._wrapped_product = real


def test_impedance_dc_renders_as_z0_in_ohms():
    """The DC value wears the ratio's QUANTITY: an impedance is Z_0 in
    ohms with an SI multiple (dB-ohm beside it), a voltage-driven net
    voltage is the voltage gain A_{V0}, and a CURRENT-driven net
    voltage is a transimpedance -- Z_0 in ohms too (field report:
    'A_0 = 5.008e+04 (93.99 dB)' for I0 -> smpl)."""
    d = FIX.parent / "miller"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        c = SessionController.open(d / "tb_ota2s.cin.json", d / "psf")
        rz = c.impedance_result({"node": "vout"})
        rt = c.solve("VIND", "vout", [])
    zl = view._expr_lines(rz)
    assert zl[0][0] == "Z_0 = "
    assert r"\Omega" in zl[0][1]                  # SI-prefixed ohms
    assert r"dB\Omega" in zl[0][1]
    assert any(lab == "Z(s) = " for lab, _ in zl)
    assert "Z0      :" in view.summary_text(rz)
    assert "Ω" in view.summary_text(rz)
    tl = view._expr_lines(rt)
    assert tl[0][0] == "A_{V0} = "
    assert any(lab == "H(s) = " for lab, _ in tl)
    assert rt.qty == "AV" and rz.qty == "Z"


def test_conjugate_pair_factor_reads_q_explicitly():
    """The second-order section is written in canonical form -- one f0
    shared by both terms and the Q numeral explicit in the linear
    term. Folding Q*f0 into a second frequency read as two unrelated
    corners (field request: 107 MHz beside 201 MHz)."""
    from circuitinsight.gui.view.format import _factor_tex

    tex = _factor_tex("pair", complex(-95e6, 177e6))   # |r| ~ 201 MHz
    assert tex.count("201") == 2          # ONE f0, in both denominators
    assert "1.06 \cdot" in tex           # Q, visible as itself
    assert "1 +" in tex                   # LHP pair reads with + signs
