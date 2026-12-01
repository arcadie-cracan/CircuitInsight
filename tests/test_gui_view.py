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


def test_the_display_counts_terms_as_the_expression_would(session):
    """_raw_tf_lines decides "too big to show" from the count of
    Add.make_args(poly.as_expr()) and reads it off the Poly instead."""
    import sympy as sp

    from circuitinsight.gui.view.simplify import _expr_terms

    x, y, s = sp.symbols("x y s")
    polys = [sp.Poly(0, s, domain=sp.ZZ[x]),
             sp.Poly(x + y, s, domain=sp.ZZ[x, y]),
             sp.Poly((x + y) * s ** 2 + x * s + (x * y + 3), s,
                     domain=sp.ZZ[x, y])]
    keep = ["gm_I0_MN1", "gds_I0_MN1", "gds_I0_MP1", "cdb_I0_MP1"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for r in (session.solve("VIND", "vout", keep),
                  session.simplify("VIND", "vout", keep,
                                   mag_db=1.0, phase_deg=5.0)):
            polys += list(r.tf.num_den)
    for p in polys:
        assert p.domain.is_PolynomialRing
        assert _expr_terms(p) == len(sp.Add.make_args(p.as_expr()))


def test_the_display_reads_the_dc_gain_without_simplifying(
        session, monkeypatch):
    """round_expr cancels H(0) to one rational function whatever form it
    is handed, so the display skips the simplify inside dc_gain() and
    prints the same A0."""
    import dataclasses

    from circuitinsight.engine.mna import TransferFunction
    from circuitinsight.gui.view.simplify import _dc_ratio

    keep = ["gm_I0_MN1", "gds_I0_MN1", "gds_I0_MP1"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = session.solve("VIND", "vout", keep, points=7)
    tf = r.tf
    fresh = dataclasses.replace(tf)
    fresh.__dict__.pop("_dc_gain", None)
    assert view.round_expr(_dc_ratio(fresh), factored=True) ==         view.round_expr(tf.dc_gain(), factored=True)

    def refuse(self):
        raise AssertionError("the display simplified the dc gain")

    monkeypatch.setattr(TransferFunction, "_dc_gain_uncached", refuse)
    bare = dataclasses.replace(r, tf=fresh)
    lines = view._expr_lines(bare)
    assert lines[0][0].startswith("A_{V0}") and "g_{m" in lines[0][1]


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
    # the note says how the form was made, never "exact" for a pruned one
    note = [tex for _, tex in lines if tex.startswith(r"\mathrm{N,D:")]
    assert note and r"symbolic\ coefficients" in note[0]   # not the corners
    assert r"lowest\ order" in note[0] and "exact" not in note[0]

    # eq (6) signs mirror the numeric s-plane roots
    assert r.poles_hz[0].real < 0                     # dominant pole in the LHP
    assert max(z.real for z in r.zeros_hz) > 0        # feedforward zero in the RHP
    def _neg(tex):                       # sign may sit outside or inside a frac
        return "-" in tex[:15]           # p_1 negative, z_1 positive
    assert _neg(labels["p_1 ="])          # -> p_1 shown negative (LHP)
    assert not _neg(labels["z_1 ="])      # -> z_1 shown positive (RHP)
    # the LHP pole's minus is factored out in front, not spread over the
    # numerator's terms (user preference)
    assert labels["p_1 ="].startswith("-")
    assert labels["p_1 ="].count("-") == 1, labels["p_1 ="]
    assert not labels["z_1 ="].startswith("-")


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


def test_an_opened_lowest_order_form_has_a_reference_and_its_half():
    """Usability rerun: with the loop opened the run's closed-loop AC
    curve does not apply, and the Error tab stood empty; the result is
    now read against its own exact solution. The 0.5 in its GBW is the
    input balun's, which puts half of VIND on vin_p -- the numerals
    line says so, where it said only "a pure number"."""
    from matplotlib.figure import Figure

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        c = SessionController.open(MILLER / "tb_ota2s_stb.cin.json",
                                   MILLER / "psf_stb", cap_model="matrix")
        c.set_matches(*c.suggest_matches())
        low = c.attach_template(c.reduce_solve(
            "VIND", "vout", ["gm_I0_MP2", "gm_I0_MN0", "I0.Cc", "CL"],
            fmin=1.0, fmax=1e8, strategy="plain", opened="IPRB0",
            strategy_opts={"gain_db": 1.0, "phase_deg": 10.0}))
    assert low.h_ref is not None and low.ref_label == "exact, loop open"
    fig = view.error_figure(low, fig=Figure(figsize=(5.2, 3.0)))
    assert "model − exact, loop open" in fig.axes[0].get_title()
    numerals = next(ln for ln in low.template_text.splitlines()
                    if ln.startswith("numerals:"))
    assert ("is a pure number, from the ideal balun I5, which puts half "
            "of VIND on vin_p") in numerals
    assert c._balun_notes("VSUP") == {}


def test_a_collapsed_canvas_still_takes_a_loop_gain():
    """Field report, emulated study: the Margins pane's full-height
    toggle collapses the plot pane to 0 px; the next solve drew its
    loop gain into a figure 0 px tall, the margin markers raised
    'Singular matrix', and the solve's done-handler stopped there --
    the status never cleared and Solve stayed disabled."""
    from matplotlib.figure import Figure

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        c = SessionController.open(MILLER / "tb_ota2s_stb.cin.json",
                                   MILLER / "psf_stb", cap_model="matrix")
        r = c.loop_gain("IPRB0")
    for size in ((5.2, 0.0), (0.0, 4.0)):
        fig = Figure(figsize=size)
        view.bode_figure(r, fig=fig)
        assert len(fig.axes) == 2
        view.error_figure(r, fig=Figure(figsize=size))
        view.expr_figure(r, fig=Figure(figsize=size))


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
    assert r"1.06 \cdot" in tex          # Q, visible as itself
    assert "1 +" in tex                   # LHP pair reads with + signs


def test_the_summary_leads_with_the_answer():
    """The Summary's first lines are the headline: the loop condition,
    the DC value, the poles and zeros as a designer reads them, and one
    accuracy statement; the designer form follows under "detail"."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        c = SessionController.open(MILLER / "tb_ota2s_stb.cin.json",
                                   MILLER / "psf_stb", cap_model="matrix")
        c.set_matches(*c.suggest_matches())
        exact = c.attach_template(c.solve("VIND", "vout",
                                          ["gm_I0_MP2", "I0.Cc"]))
        low = c.reduce_solve("VIND", "vout", ["gm_I0_MP2", "I0.Cc"],
                             fmin=1.0, fmax=1e8, strategy="plain",
                             strategy_opts={"gain_db": 1.0,
                                            "phase_deg": 10.0})
    lines = view.summary_text(exact).splitlines()
    assert lines[1].strip() == "closed loop through IPRB0"
    assert lines[2].startswith("DC gain")
    assert "pair (ζ 0.77)" in lines[3] and "RHP" in lines[4]
    # the lowest pole of a pair has no formula: one plain line says why
    assert lines[5].startswith("formulas: the lowest pole has no formula")
    assert "complex pair" in lines[5]
    assert lines[6] == "accuracy: exact, no approximation"
    assert lines[8] == "detail"
    acc = view.accuracy_line(low).replace(" ", " ")
    assert acc.startswith("accuracy: lowest order, lowered to ")
    assert "of the full model over 1 Hz–100 MHz" in acc
    # one verdict, then the figure: never "within" and "over" together
    from types import SimpleNamespace

    def line(score):
        r = SimpleNamespace(reduced_order=True, poles_hz=[1.0, 2.0],
                            band_score=score, band_score_unit="x budget",
                            mag_err_db=0.5, band_fmin=1.0, band_fmax=1e8)
        return view.accuracy_line(r).replace(" ", " ")

    assert ("the displayed form within the allowed error of the full "
            "model over 1 Hz–100 MHz: 0.62× of it (0.5 dB)") in line(0.62)
    over = line(3.3)
    assert ("the displayed form NOT within the allowed error of the "
            "full model over 1 Hz–100 MHz: 3.3× of it (0.5 dB)") in over
    assert "over the allowed error" not in over
    # an unstable model leads with the instability and never reads as
    # within the allowed error (usability rerun: "within ... --
    # UNSTABLE MODEL" taken for a validated model)
    r = SimpleNamespace(reduced_order=True, poles_hz=[1.0, 2.0],
                        band_score=0.99, band_score_unit="x budget",
                        mag_err_db=0.99, band_fmin=1.0, band_fmax=1e8,
                        unstable_model=True)
    bad = view.accuracy_line(r).replace(" ", " ")
    assert bad.startswith("accuracy: lowest order, lowered to 2 poles, the "
                          "displayed form: UNSTABLE MODEL")
    assert "within" not in bad
    assert "0.99× of the allowed error, does not make it usable" in bad
    # with the record: a working circuit over the allowed error is named
    # in the same line, and an exact solve no longer says "no
    # approximation" above it
    led = {"circuit_score": 3.55,
           "entries": [{"step": "matches (2 group(s))", "score": 3.55,
                        "exact": False},
                       {"step": "gmb bundle", "score": None,
                        "exact": True}]}
    ex = view.accuracy_line(exact, led)
    assert ex == ("accuracy: the solve is exact; the working circuit is "
                  "NOT within the allowed error of the imported one: "
                  "3.5× of it, from matches (2 group(s)) at 3.5×")
    assert view.accuracy_line(exact, {"circuit_score": 0.4,
                                      "entries": led["entries"]}) == \
        "accuracy: exact, no approximation"
    assert "NOT within the allowed error of the imported one" in \
        view.summary_text(exact, led)
    roots = view.headline_roots([-1e6, complex(-1e7, 1e7),
                                 complex(-1e7, -1e7), 5e8])
    assert roots.replace(" ", " ") == \
        "1 MHz, 14.1 MHz pair (ζ 0.71), 500 MHz RHP"


def test_copy_latex_gives_the_displayed_form():
    """The LaTeX copy is the Expression pane's lines as one align*
    block, signs folded into the operators."""
    import sympy as sp

    from circuitinsight.gui.view.format import latex_eng

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        c = SessionController.open(MILLER / "tb_ota2s_stb.cin.json",
                                   MILLER / "psf_stb", cap_model="matrix")
        c.set_matches(*c.suggest_matches())
        r = c.solve("VIND", "vout", ["gm_I0_MP2", "I0.Cc"])
    tex = view.display_latex(r)
    assert tex.startswith(r"\begin{align*}") and tex.endswith(
        r"\end{align*}")
    assert "&=" in tex and r" \\" in tex
    assert "+ -" not in tex
    g = sp.Symbol("gm_I0_MP2")
    assert latex_eng(sp.Float(-994.7e-15) + g).startswith("- 994.7")
    assert latex_eng(sp.Float(-1.0) * g + sp.Symbol("Cc")) == \
        latex_eng(sp.Symbol("Cc") - g)


def test_the_form_note_says_how_the_form_was_made():
    """The note under a designer form names how it was made, and a
    lowest-order form over its allowed error says so beside the form,
    so the copied LaTeX carries it too."""
    from types import SimpleNamespace

    from circuitinsight.gui.view.simplify import _made_tex, _over_tex

    def res(**kw):
        base = dict(reduced_order=False, simplified=False,
                    poles_hz=[1.0, 2.0], band_score=None,
                    band_score_unit="x budget")
        base.update(kw)
        return SimpleNamespace(**base)

    assert _made_tex(res()) == ""
    assert _made_tex(res(simplified=True)) == \
        r"terms\ pruned,\ all\ poles\ kept"
    low = res(simplified=True, reduced_order=True)
    assert _made_tex(low) == r"lowest\ order,\ 2\ poles"
    assert _over_tex(low) == ""
    assert _over_tex(res(reduced_order=True, band_score=0.8)) == ""
    over = _over_tex(res(reduced_order=True, band_score=3.2))
    assert over.startswith(r"\mathrm{NOT\ within\ the\ allowed\ error")
    assert r"3.2\times\mathrm{\ of\ it.}" in over


@pytest.mark.slow
def test_loop_gain_fidelity_is_judged_where_the_loop_matters():
    """The exact Miller loop gain tracks stb within 1 dB wherever |T| is
    above -30 dB; the lumped model leaves stb only above 1 GHz, where
    |T| is -45 dB. The Summary's vs-sim line quotes the first and gives
    the whole sweep's worst point beside it, not 24.5 dB alone."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        c = SessionController.open(MILLER / "tb_ota2s_stb.cin.json",
                                   MILLER / "psf_stb")
        r = c.loop_gain("IPRB0")
    fw = view.fidelity_window(r, loop=True)
    assert fw["dmag"] < 1.0 and not fw["whole"]
    assert fw["all_dmag"] > 20.0 and fw["f_worst"] > 1e9
    assert fw["hi"] < 1e9
    txt = view.summary_text(r)
    line = next(ln for ln in txt.splitlines() if ln.startswith("vs sim"))
    assert line.startswith(f"vs sim  : {fw['dmag']:.3f} dB")
    assert "where |T| ≥ -30 dB" in line
    assert "over the whole sweep" in txt


def test_the_summary_names_the_reactances_shown_as_numbers():
    """Usability rerun: the Lowest order form leaves the reactances to
    the reduction, and Cc and CL vanished from a student's formula into
    numerals. The kept reactances that are not letters of the formula
    are named."""
    from types import SimpleNamespace

    import sympy as sp

    from circuitinsight.gui.view.report import reactances_as_numbers

    tf = SimpleNamespace(expr=sp.Symbol("gm_I0_MP2") / sp.Symbol("I0_Cc"))
    r = SimpleNamespace(reactances_kept=("I0_Cc", "CL", "kgg_I0_MP1"), tf=tf)
    assert reactances_as_numbers(r) == ["CL", "kgg_I0_MP1"]
    assert reactances_as_numbers(SimpleNamespace(tf=tf)) == []


def test_copied_latex_takes_no_micro_sign_and_an_over_budget_gbw_says_so():
    r"""Usability rerun: the copied block wrote \mathrm{µ}, which pdflatex
    rejects; and on the 5T OTA a lowest-order form 7.4x over its allowed
    error printed its GBW with nothing beside it."""
    from circuitinsight.analysis.template import template_form

    assert view.for_paste(r"80.09\,\mathrm{µ} + g") == r"80.09\,\mu + g"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        c = SessionController.open(MILLER / "tb_ota2s_stb.cin.json",
                                   MILLER / "psf_stb", cap_model="matrix")
        r = c.solve("VIND", "vout", ["gm_I0_MN0", "gm_I0_MP2", "I0_Cc"],
                    opened="IPRB0")
    assert "µ" not in view.display_latex(r)
    form = template_form(r.tf)
    gbw = [ln for ln in form.describe().splitlines() if ln.startswith("GBW")]
    assert gbw and "NOT within" not in gbw[0]
    form.over_budget = True
    gbw = [ln for ln in form.describe().splitlines() if ln.startswith("GBW")]
    assert "from a form NOT within its allowed error" in gbw[0]


def test_a_root_formula_shows_its_value_and_its_error():
    """Under each p1 or z1 formula, the frequency it gives at the
    operating point beside the displayed model's true lowest root, as
    the margin equation sets its named formulas beside the exact PM; no
    footnote naming a root that has no formula (field report: the note
    said p1, z1 where only p1 was written)."""
    import re
    import warnings

    import numpy as np

    from circuitinsight import SessionController
    from circuitinsight.gui.view.simplify import _expr_lines

    fx = (Path(__file__).resolve().parent / "fixtures" / "spectre"
          / "miller")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        c = SessionController.open(fx / "tb_ota2s_stb.cin.json",
                                   fx / "psf_stb")
        c.set_matches(("I0.MN0", "I0.MN1"), ("I0.MP0", "I0.MP1"))
        c.apply_compensation("IPRB0", [], removed=("I0.Cc", "I0.Rz"))
        r = c.loop_gain(
            "IPRB0", keep=["gm_I0_MN0", "gm_I0_MP2", "gds_I0_MN0",
                           "gds_I0_MN3", "gds_I0_MP2", "gds_I0_MP1",
                           "cgd_I0_MP2", "CL", "cgs_I0_MP2"],
            form="lowest", strategy="plain",
            strategy_opts={"gain_db": 1.9, "phase_deg": 30.0, "cap": 6},
            band_fmin=1.0, band_fmax=72.9e6)
    lines = _expr_lines(r)
    labels = [lab for lab, _ in lines]
    texts = [tex for _, tex in lines]
    assert not any("rad/s" in t for t in texts)
    assert any(lab.startswith("p_1") for lab in labels)
    i = next(k for k, lab in enumerate(labels) if lab.startswith("p_1"))
    check = texts[i + 1]
    assert check.startswith(r"f_{p1} = \frac{|p_1|}{2\pi}")
    assert "true" in check
    m = re.search(r"\(([+-]\d+\.\d)", check)
    true = float(np.min(np.abs(np.asarray(r.tf.poles())[
        np.abs(np.asarray(r.tf.poles())) > 0])))
    assert m and true > 0
    # a z1 check appears only where a z1 formula is written
    if not any(lab.startswith("z_1") for lab in labels):
        assert not any(t.startswith("f_{z1}") for t in texts)
