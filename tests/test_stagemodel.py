"""The stage-level model of a transistor circuit (analysis/stagemodel.py):
found from the values, read by the designer form in stage symbols."""
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
import sympy as sp

from circuitinsight import Analyzer
from circuitinsight.adapters.spectre import SpectreRun
from circuitinsight.analysis.stagemodel import StageModelError
from circuitinsight.engine.mna import MnaError

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_design import _c, _cin, _g, _r, three_stage  # noqa: E402

FIX = Path(__file__).resolve().parent / "fixtures" / "spectre"


def _run(name, cin, psf="psf"):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SpectreRun(FIX / name / cin, FIX / name / psf).analyzer(cap_model="matrix")


@pytest.fixture(scope="module")
def miller():
    return _run("miller", "tb_ota2s.cin.json")


@pytest.fixture(scope="module")
def miller_model(miller):
    return miller.stage_model("VIND", "vout")


def _element(model, name):
    return next(e for e in model.elements if e.name == name)


def _worst(model, analyzer, inp, out):
    f = np.logspace(np.log10(model.fmax) - 6, np.log10(model.fmax), 61)
    r = model.tf([]).numeric(f) / analyzer.frequency_response(inp, out, f)
    return np.max(np.abs(20 * np.log10(np.abs(r)))), np.max(np.abs(np.degrees(np.angle(r))))


def test_two_stage_amplifier_reads_as_two_stages(miller, miller_model):
    m = miller_model
    assert [k for k, _ in m.stages] == ["1", "2"]
    assert m.stages[-1][1] == "vout"
    assert len(m.kept) == 2 and m.n_nodes == 11
    assert not m.internal and not m.folded
    # the band is three times the unity-gain frequency, and says so
    assert m.fmax == pytest.approx(3 * m.unity)
    assert m.error[0] <= 1.0 and m.error[1] <= 5.0
    names = {e.name for e in m.elements}
    assert {"Gm1", "Gm2", "Ro1", "Ro2", "CL", "I0_Cc"} <= names
    # the circuit's own capacitors keep their names
    assert _element(m, "I0_Cc").value == pytest.approx(16.1e-12, rel=0.02)
    # and so does a node capacitance that is one device but for its parasitics
    assert _element(m, "CL").value == pytest.approx(5.0e-12, rel=0.1)
    assert _element(m, "CL").made_of.startswith("~ CL")


def test_the_model_is_a_circuit_within_tolerance_of_the_full_one(miller, miller_model):
    db, deg = _worst(miller_model, miller, "VIND", "vout")
    assert db <= 1.0 and deg <= 5.0
    # exact at DC, where nothing was approximated but what pruning dropped
    full = abs(miller.tf("VIND", "vout", keep=[]).dc_value())
    assert abs(miller_model.tf([]).dc_value()) == pytest.approx(full, rel=0.02)


def test_designer_form_prints_the_textbook_two_stage_formulas(miller_model):
    form = miller_model.template_form()
    assert str(form.dc_gain) == "Gm1*Gm2*Ro1*Ro2"
    assert str(form.gbw) == "Gm1/I0_Cc"
    zeros = [str(z.expr) for z in form.zeros]
    assert "Gm2/I0_Cc" in zeros                     # the right half-plane zero
    assert str(form.poles[1].expr) == "Gm2/CL"      # the second pole


def test_each_element_is_traced_to_device_parameters(miller_model):
    assert _element(miller_model, "Gm2").made_of == "= gm_I0_MP2"
    assert _element(miller_model, "Ro2").made_of == "= gds_I0_MN3 + gds_I0_MP2"
    # the first stage's resistance reads as the pair's and the mirror's
    # output conductances with the two ratios that are one when matched
    made = _element(miller_model, "Ro1").made_of
    assert "gds_I0_MN1+gds_I0_MP1" in made and "gm_I0_MP1/gm_I0_MP0" in made
    # where no formula is read, what the element follows is listed
    assert _element(miller_model, "Gm1").made_of.startswith("follows gm_I0_MN")
    text = miller_model.describe()
    assert "stage 1 at I0.net1, stage 2 at vout" in text
    assert "1/Ro2 = gds_I0_MN3 + gds_I0_MP2" in text


def test_a_mirror_node_inside_the_band_folds_into_its_transconductance(miller):
    wide = miller.stage_model("VIND", "vout", fmax=100e6)
    assert wide.folded == [("I0.mirr", "Gm1")]
    assert len(wide.kept) == 3 and not wide.internal
    # the stage keeps one symbol for its DC value: the gain is still the
    # product of the stage gains
    form = wide.template_form()
    assert str(form.dc_gain) == "Gm1*Gm2*Ro1*Ro2"
    assert str(form.gbw) == "Gm1/I0_Cc"
    # the node's part is beside it, with the node's pole
    gx, cx = _element(wide, "Gx1"), _element(wide, "Cx1")
    assert 0.4 < gx.value / _element(wide, "Gm1").value < 0.6
    assert gx.value / cx.value / (2 * np.pi) == pytest.approx(30.6e6, rel=0.05)
    db, deg = _worst(wide, miller, "VIND", "vout")
    assert db <= 1.0 and deg <= 5.0


def test_without_the_fold_the_node_stays_and_the_gain_shows_its_loop(miller):
    plain = miller.stage_model("VIND", "vout", fmax=100e6, fold=False)
    assert plain.internal == [("a", "I0.mirr")] and not plain.folded
    assert "Roa" in str(plain.template_form().dc_gain)
    assert _element(plain, "Roa").made_of == "= gm_I0_MP0"


def test_folded_cascode_is_one_stage_up_to_three_times_its_unity_gain():
    fc = _run("fc", "tb_fc.cin.json")
    m = fc.stage_model("VIND", "vout")
    assert len(m.kept) == 1 and m.n_nodes == 24
    form = m.template_form()
    assert str(form.dc_gain) == "Gm1*Ro1"
    assert str(form.gbw) == "Gm1/CL"
    assert form.gbw_hz == pytest.approx(12.7e6, rel=0.02)
    # the eliminated nodes are left as one delay: a right half-plane zero
    assert str(form.zeros[0].expr) == "Gm1/Cm1"
    # and says whose poles it carries: the mirror and cascode nodes it replaces
    assert "the pole of I0.net8" in _element(m, "Cm1").role
    # a band the first-order elimination cannot cover with few nodes is refused
    with pytest.raises(StageModelError, match="narrow the band"):
        fc.stage_model("VIND", "vout", fmax=300e6, max_nodes=3)


def test_elements_can_be_renamed(miller, miller_model):
    m = miller_model.rename({"I0_Cc": "Cc", "Gm1": "gmI"})
    assert str(m.template_form().gbw) == "gmI/Cc"
    assert miller.stage_model("VIND", "vout", names={"I0_Cc": "Cc"}).tf().symbols.keys() >= {"Cc"}
    with pytest.raises(StageModelError, match="no element"):
        miller_model.rename({"nope": "x"})
    with pytest.raises(StageModelError, match="two elements"):
        miller_model.rename({"Gm1": "Gm2"})


def test_a_hand_model_of_stages_comes_back_as_itself():
    an = Analyzer.from_cin(three_stage("nmc"))
    m = an.stage_model("VI", "vo")
    assert [n for _, n in m.stages] == ["v1", "v2", "vo"]
    got = {e.name: e.value for e in m.elements}
    assert got == pytest.approx({"Gm1": 116e-6, "Gm2": 120e-6, "Gm3": 556e-6, "Ro1": 344e3, "Ro2": 250e3,
                                 "Ro3": 53e3, "CL": 10e-12, "Cc1": 3.7e-12, "Cc2": 2.2e-12}, rel=1e-6)
    assert m.error[0] < 1e-6
    assert all(not e.made_of for e in m.elements)
    assert str(m.template_form().dc_gain) == "-Gm1*Gm2*Gm3*Ro1*Ro2*Ro3"


def test_a_node_without_capacitance_is_absorbed_unless_asked_for():
    an = Analyzer.from_cin(three_stage("nr", rc=5e3))
    absorbed = an.stage_model("VI", "vo")
    assert "v1" not in absorbed.kept
    kept = an.stage_model("VI", "vo", nodes=["v1"])
    assert "v1" in kept.kept
    assert "Rc" in {e.name for e in kept.elements}
    with pytest.raises(StageModelError, match="not a node"):
        an.stage_model("VI", "vo", nodes=["nope"])


def test_what_a_stage_model_refuses(miller):
    with pytest.raises(StageModelError, match="not a node"):
        miller.stage_model("VIND", "nope")
    with pytest.raises(MnaError, match="not a vsource"):
        miller.stage_model("I0.Cc", "vout")
    with pytest.raises(StageModelError, match="cut"):
        miller.stage_model("nope", cut=True)


def test_a_current_source_input_gives_a_transimpedance_model():
    hand = three_stage("nmc")
    hand["definitions"]["main"]["instances"].append(
        {"name": "II", "device_type": "isource", "terminals": {"p": "0", "n": "v1"}})
    an = Analyzer.from_cin(hand)
    narrow = an.stage_model("II", "vo")
    # ohms have no unity gain: the band is from the -3 dB frequency
    assert narrow.unity is None and any("-3 dB" in n for n in narrow.notes)
    m = an.stage_model("II", "vo", fmax=30e6)
    assert m.kept[:2] == ["vo", "v1"]                  # the source's node stays
    # the current enters at v1, which has no voltage gain into it: a node
    # of the model, not a stage, and no transconductance from the input
    assert m.internal == [("a", "v1")]
    assert {e.name for e in m.elements} == {"Gm1", "Gm2", "Ro1", "Ro2", "Ro3", "CL", "Cc1", "Cc2"}
    full = an.tf("II", "vo", keep=[])
    f = np.logspace(0, np.log10(m.fmax), 31)
    assert np.allclose(m.tf([]).numeric(f), full.numeric(f), rtol=1e-6)
    # ohms: the input node's resistance times the gains of the two stages
    assert str(m.template_form().dc_gain) == "-Gm1*Gm2*Ro1*Ro2*Ro3"


def test_a_loop_cut_at_its_probe_is_modelled_as_the_loop():
    stb = _run("miller", "tb_ota2s_stb.cin.json", "psf_stb")
    m = stb.stage_model("IPRB0", cut=True)
    assert m.inp == "IPRB0" and [k for k, _ in m.stages] == ["1", "2"]
    form = m.template_form()
    assert str(form.dc_gain) == "-Gm1*Gm2*Ro1*Ro2"     # v(p)/v(n), as loop_gain() has it
    # the probe sits at a gate, so the cut is the loop gain itself
    T = stb.loop_gain("IPRB0", keep=[])
    f = np.logspace(0, np.log10(m.fmax), 41)
    r = m.tf([]).numeric(f) / T.numeric(f)
    assert np.max(np.abs(20 * np.log10(np.abs(r)))) < 1.0
    assert np.max(np.abs(np.degrees(np.angle(r)))) < 5.0


def test_an_ldo_reads_as_error_amplifier_and_pass_device():
    ldo = _run("fastldo", "tb_fastldo_cl1u.cin.json", "psf_1m_1u")
    m = ldo.stage_model("VREF", "out", opened=["IPRB0"])
    assert [n for _, n in m.stages] == ["gate", "out"]
    assert len(m.kept) == 2 and m.n_nodes == 25
    assert _element(m, "Gm2").made_of == "= gm_MPASS"
    assert _element(m, "Ro2").made_of == "= gds_MPASS"
    assert _element(m, "Co1").made_of.startswith("= kgg_MPASS")
    assert str(m.template_form().dc_gain) == "Gm1*Gm2*Ro1*Ro2"


def test_a_bench_that_closes_the_loop_at_dc_is_read_as_the_band_sees_it():
    # the uA741 bench holds its bias through a large inductor from the
    # output and a large capacitor to ground. The elimination is exact at
    # DC, where that loop is closed; for signals the inductor is open and
    # the capacitor a short, and the model is taken on that circuit.
    ua = _run("ua741", "ua741.cin.json")
    m = ua.stage_model("Vin", "22")
    assert any("open: Lf" in n and "a short: Cf" in n for n in m.notes)
    assert m.error[0] <= 1.0 and m.error[1] <= 5.0
    full = abs(ua.frequency_response("Vin", "22", [0.01])[0])      # below the dominant pole, above the rig
    assert abs(m.tf([]).dc_value()) == pytest.approx(full, rel=0.02)
    assert full > 1e5                                   # the open-loop gain, not the follower's


def test_a_loop_is_modelled_with_its_probe_kept():
    stb = _run("miller", "tb_ota2s_stb.cin.json", "psf_stb")
    m = stb.stage_model("IPRB0", loop=True)
    assert m.loop and m.inp == "IPRB0" and m.out == "vout"
    assert [k for k, _ in m.stages] == ["1", "2"]
    assert "vin_n" in m.kept                           # the probe's n side stays a node
    assert "the loop at IPRB0, from vin_n round to vout" in m.describe()
    # the model's own loop gain, Tian's, against the circuit's
    T = stb.loop_gain("IPRB0", keep=[])
    f = np.logspace(0, np.log10(m.fmax), 41)
    r = m.loop_gain([]).numeric(f) / T.numeric(f)
    assert np.max(np.abs(20 * np.log10(np.abs(r)))) <= 1.0
    assert np.max(np.abs(np.degrees(np.angle(r)))) <= 5.0
    form = m.template_form()
    assert str(form.dc_gain) == "-Gm1*Gm2*Ro1*Ro2"
    assert str(form.gbw) == "Gm1/I0_Cc"
    with pytest.raises(StageModelError, match="loop_gain"):
        m.tf()
    with pytest.raises(StageModelError, match="ask for one"):
        stb.stage_model("IPRB0", loop=True, cut=True)
    with pytest.raises(StageModelError, match="see tf"):
        stb.stage_model("IPRB0", cut=True).loop_gain()


def test_the_loop_model_carries_the_loading_that_a_cut_leaves_out():
    # two stages and a feedback divider that loads the output as much as
    # the second stage's own resistance does, with the probe ahead of it
    gm1, gm2, ro1, ro2, r1, r2 = 100e-6, 1e-3, 1e6, 10e3, 8e3, 2e3
    cin = _cin([_g("Gm1", "v1", "0", "fb", "0", gm1), _r("Ro1", "v1", "0", ro1), _c("C1", "v1", "0", 1e-12),
                _g("Gm2", "0", "vo", "v1", "0", gm2), _r("Ro2", "vo", "0", ro2), _c("CL", "vo", "0", 10e-12),
                {"name": "IPRB", "device_type": "vsource", "terminals": {"p": "vo", "n": "top"}},
                _r("R1", "top", "fb", r1), _r("R2", "fb", "0", r2)])
    an = Analyzer.from_cin(cin)
    exact = gm1 * ro1 * gm2 * (ro2 * (r1 + r2) / (ro2 + r1 + r2)) * r2 / (r1 + r2)
    assert abs(an.loop_gain("IPRB", keep=[]).dc_value()) == pytest.approx(exact, rel=1e-9)
    # cut at the probe, the divider no longer loads the output: 6 dB too much
    cut = an.stage_model("IPRB", cut=True)
    assert abs(cut.tf([]).dc_value()) == pytest.approx(2 * exact, rel=1e-6)
    # with the probe kept the loading is in the model: the divider is the
    # resistance at the probe's n side, and its ratio is in the first stage
    m = an.stage_model("IPRB", loop=True)
    assert abs(m.loop_gain([]).dc_value()) == pytest.approx(exact, rel=1e-6)
    assert m.error[0] < 1e-6
    assert _element(m, "Roi").value == pytest.approx(r1 + r2)
    assert _element(m, "Roi").made_of == "= 1/(R1+R2)"
    assert _element(m, "Gm1").made_of == "= Gm1/(1+R1/R2)"
    assert str(m.template_form().dc_gain) == "-Gm1*Gm2*Ro1*Ro2*Roi/(Ro2 + Roi)"


def _differential(mismatch=1.0):
    """Two stages on each side, a Miller capacitor on each, the input split
    by two controlled sources and the output read by a third."""
    side = []
    for s, k in (("P", 1.0), ("N", mismatch)):
        side += [_g(f"Gm1{s}", f"a{s}", "0", f"i{s}", "0", 200e-6 * k), _r(f"Ro1{s}", f"a{s}", "0", 500e3),
                 _c(f"C1{s}", f"a{s}", "0", 0.2e-12),
                 _g(f"Gm2{s}", f"o{s}", "0", f"a{s}", "0", 1e-3), _r(f"Ro2{s}", f"o{s}", "0", 50e3),
                 _c(f"CL{s}", f"o{s}", "0", 5e-12), _c(f"CC{s}", f"a{s}", f"o{s}", 2e-12)]
    probe = [{"name": "EP", "device_type": "vcvs", "terminals": {"p": "iP", "n": "0", "cp": "vi", "cn": "0"}, "params": {"gain": "0.5"}},
             {"name": "EN", "device_type": "vcvs", "terminals": {"p": "iN", "n": "0", "cp": "vi", "cn": "0"}, "params": {"gain": "-0.5"}},
             {"name": "EOD", "device_type": "vcvs", "terminals": {"p": "vod", "n": "0", "cp": "oP", "cn": "oN"}, "params": {"gain": "1"}}]
    return Analyzer.from_cin(_cin(side + probe))


def test_a_fully_differential_circuit_reads_as_its_half_circuit():
    an = _differential()
    m = an.stage_model("VI", ("oP", "oN"))
    assert m.out == "oP-oN" and [n for _, n in m.stages] == ["aP-aN", "oP-oN"]
    assert any("differential mode" in n and "aP/aN" in n for n in m.notes)
    # one side's elements, under one side's names: the mirrored devices share a symbol
    got = {e.name: e.value for e in m.elements}
    assert got == pytest.approx({"Gm1": 200e-6, "Gm2": 1e-3, "Ro1P": 500e3, "Ro2P": 50e3,
                                 "CLP": 5e-12, "CCP": 2e-12}, rel=1e-9)     # C1 is not needed in the band
    assert _element(m, "Gm1").made_of == "= Gm1P" and _element(m, "Gm2").made_of == "= Gm2P"
    # and the transfer function is the differential one, which the probe reads
    full = an.tf("VI", "vod", keep=[])
    f = np.logspace(0, np.log10(m.fmax), 31)
    r = m.tf([]).numeric(f) / full.numeric(f)
    assert np.max(np.abs(20 * np.log10(np.abs(r)))) <= 1.0
    assert m.tf([]).dc_value().real == pytest.approx(full.dc_value().real, rel=1e-9)
    form = m.template_form()
    assert str(form.dc_gain) == "Gm1*Gm2*Ro1P*Ro2P"
    assert str(form.gbw) == "Gm1/CCP"


def test_a_differential_probe_is_read_as_its_pair():
    an = _differential()
    m = an.stage_model("VI", "vod")
    assert m.out == "oP-oN" and len(m.kept) == 2
    assert str(m.template_form().dc_gain) == "Gm1*Gm2*Ro1P*Ro2P"
    with pytest.raises(StageModelError, match="pair of nodes"):
        an.stage_model("VI", ("oP", "oN", "aP"))
    with pytest.raises(StageModelError, match="not a node"):
        an.stage_model("VI", ("oP", "nope"))
    with pytest.raises(StageModelError, match="differential loop"):
        an.stage_model("VI", cut=True, pairs=[("oP", "oN")])


def test_nothing_rests_on_the_symmetry():
    # one side's first stage 20 % stronger: the two sides no longer share
    # symbols, the model is still within tolerance of the circuit, and the
    # differential gain is the mean of the two sides'
    an = _differential(mismatch=1.2)
    m = an.stage_model("VI", "vod")
    full = an.tf("VI", "vod", keep=[])
    f = np.logspace(0, np.log10(m.fmax), 31)
    r = m.tf([]).numeric(f) / full.numeric(f)
    assert np.max(np.abs(20 * np.log10(np.abs(r)))) <= 1.0
    assert _element(m, "Gm1").value == pytest.approx(220e-6, rel=1e-6)
    assert "Gm1P" in _element(m, "Gm1").made_of and "Gm1N" in _element(m, "Gm1").made_of


def test_fully_differential_fixture_in_closed_loop():
    fd = _run("fd", "tb_fdota_stb.cin.json", "psf_dm")
    m = fd.stage_model("VIND", ("voutp", "voutn"))
    assert len(m.kept) == 3 and m.n_nodes == 24
    assert m.tf([]).dc_value().real == pytest.approx(-1.0, rel=0.01)      # -R2/R1
    # the Miller capacitor joins like sides once the pairs are turned
    cc = next(e for e in m.elements if e.name in ("I0_CCP", "I0_CCN"))
    assert cc.role == "between stage 2 and stage 1" and cc.value == pytest.approx(16e-12, rel=0.02)
    assert _element(m, "Gm2").made_of in ("= gm_I0_MP2N", "= gm_I0_MP2P")
    assert str(m.template_form().zeros[0].expr) == f"Gm2/{cc.name}"


def _cascode(ra=1e6):
    """An input device into the source of a cascode, the cascode into the
    first stage, a second stage, and Ahuja's capacitor from the output
    back to the cascode's source."""
    return Analyzer.from_cin(_cin([
        _g("GIN", "a", "0", "vi", "0", 100e-6), _r("RA", "a", "0", ra), _c("CA", "a", "0", 50e-15),
        _g("GC", "a", "v1", "a", "0", 100e-6), _r("RC", "a", "v1", 1e6),
        _r("RO1", "v1", "0", 10e6), _c("C1", "v1", "0", 0.5e-12),
        _g("G2", "vo", "0", "v1", "0", 1e-3), _r("RO2", "vo", "0", 50e3), _c("CL", "vo", "0", 5e-12),
        _c("CC", "vo", "a", 2e-12)]))


def _denominator_terms(tf):
    return len(sp.Add.make_args(sp.expand(sp.fraction(sp.cancel(tf.dc_gain()))[1])))


def test_the_loop_through_a_cascode_goes_into_the_stage_resistance():
    an = _cascode()
    m = an.stage_model("VI", "vo")
    assert [n for _, n in m.stages] == ["v1", "vo"] and [n for _, n in m.internal] == ["a"]
    # the cascode passes its current on, and its output conductance is no element
    assert _element(m, "Gm1").role == "through node a into stage 1"
    assert not any(e.role == "between stage 1 and node a" for e in m.elements)
    assert not any(e.role == "node a to ground" and e.kind == "r" for e in m.elements)
    # stage 1's resistance holds the loop: RO1 beside the cascode's side
    ro1 = _element(m, "Ro1")
    assert ro1.value == pytest.approx(1 / (1.1e-6 - 101e-6 * 1e-6 / 102e-6), rel=1e-6)
    assert ro1.made_of == "= (1/(RC*RA*GC)+1/RO1)"
    assert any("node a is read less 0.0098 of stage 1" in n for n in m.notes)
    form = m.template_form()
    assert str(form.dc_gain) == "Gm2*Gmai*RO2*Ro1"
    assert str(form.gbw) == "Gmai/CC"
    full = an.tf("VI", "vo", [])
    assert abs(m.tf([]).dc_value() / full.dc_value()) == pytest.approx(1.0, abs=0.012)   # 0.1 dB
    assert m.error[0] <= 1.0 and m.error[1] <= 5.0
    # as eliminated, the gain keeps the loop
    plain = an.stage_model("VI", "vo", local=False)
    assert _element(plain, "Gm1").role == "into stage 1 from node a"
    assert _denominator_terms(plain.tf()) > 1 and _denominator_terms(m.tf()) == 1


def test_a_cascode_node_keeps_what_else_it_has_to_ground_where_the_gain_needs_it():
    an = _cascode(ra=200e3)                 # a twentieth of the current is lost at the source
    m = an.stage_model("VI", "vo")
    assert any("read less" in n for n in m.notes)
    assert _element(m, "Gm1").role == "into stage 1 from node a"
    assert _element(m, "Roa").value == pytest.approx(1 / (100e-6 + 5e-6 + 1e-6), rel=1e-6)
    assert str(m.template_form().dc_gain) == "Gm1*Gm2*Gmai*RO2*Ro1*Roa"
    full = an.tf("VI", "vo", [])
    assert m.tf([]).dc_value().real == pytest.approx(full.dc_value().real, rel=1e-9)


def test_a_cascode_whose_drain_is_the_output_passes_its_current_through():
    # the loop of a flipped voltage follower: M2 into x, M1 a cascode from x to y
    an = Analyzer.from_cin(_cin([
        _g("G2", "x", "0", "vi", "0", 175e-6), _r("R2", "x", "0", 47.4e3),
        _g("G1", "x", "y", "x", "0", 261e-6), _r("R1", "x", "y", 14.3e3),
        _c("CL", "x", "0", 5e-12), _c("CY", "y", "0", 13e-15)]))
    m = an.stage_model("VI", "y")
    assert not m.notes                      # the way back stays: taking it out saves no element
    assert _element(m, "Gm1").role == "through node a into stage 1"
    assert _element(m, "R2").role == "node a to ground"
    form = m.template_form()
    assert str(form.dc_gain) == "-Gmai*R2*(Gm1*R1 + 1)"
    assert str(form.poles[0].expr) == "1/(CL*R2)"
    f = np.logspace(3, 8, 31)
    assert np.allclose(m.tf([]).numeric(f), an.tf("VI", "y", []).numeric(f), rtol=1e-9)
    # read from ground, the node's resistance holds the transconductance and the two cancel
    plain = an.stage_model("VI", "y", local=False)
    assert _element(plain, "Roa").value == pytest.approx(1 / (261e-6 + 1 / 47.4e3), rel=1e-6)
    assert _denominator_terms(plain.tf()) > 1 and _denominator_terms(m.tf()) == 1


def test_a_cascoded_ldo_loop_reads_as_stage_gains():
    an = _run("psrldo", "tb_psrldo_cl100p.cin.json", "psf_1m_100p")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = an.stage_model("IPRB0", loop=True)
        form = m.template_form()
    assert [n for _, n in m.stages] == ["p1", "out"]
    assert _element(m, "Gm1").role == "through node a into stage 1"
    assert _element(m, "Gm1").made_of == "= gm_M15 + gmbs_M15"
    assert str(form.dc_gain) == "-Gm21*Ro1*Ro2*(Gm1b*Gmbi*Rob + Gmai)"
    assert str(form.gbw) == "(Gm1b*Gmbi*Rob + Gmai)/C2"
    assert m.error[0] <= 1.0 and m.error[1] <= 5.0

