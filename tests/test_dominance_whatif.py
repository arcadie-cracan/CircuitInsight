"""TransferFunction.leading() (analysis/dominance.py) and
Analyzer.what_if(): the leading part of a symbolic result under a
stated dominance, and a changed value on the same operating point."""
import warnings
from pathlib import Path

import numpy as np
import pytest
import sympy as sp

from circuitinsight import Analyzer

F = np.logspace(0, 9, 46)


def _r(n, p, q, v):
    return {"name": n, "device_type": "resistor", "terminals": {"p": p, "n": q}, "params": {"r": repr(v)}}


def _c(n, p, q, v):
    return {"name": n, "device_type": "capacitor", "terminals": {"p": p, "n": q}, "params": {"c": repr(v)}}


def _g(n, p, q, cp, cn, v):
    return {"name": n, "device_type": "vccs", "terminals": {"p": p, "n": q, "cp": cp, "cn": cn}, "params": {"gm": repr(v)}}


def miller(cc=1e-12, co1=50e-15):
    """A two-stage Miller amplifier with a nulling resistor."""
    inst = [{"name": "VI", "device_type": "vsource", "terminals": {"p": "vi", "n": "0"}},
            _g("Gm1", "0", "v1", "vi", "0", 60e-6), _r("Ro1", "v1", "0", 1.3e6), _c("Co1", "v1", "0", co1),
            _g("Gm2", "vo", "0", "v1", "0", 200e-6), _r("Ro2", "vo", "0", 380e3), _c("CL", "vo", "0", 1.5e-12),
            _r("Rc", "v1", "y", 5e3), _c("Cc", "y", "vo", cc)]
    return {"cin_version": "0.1", "design": {"name": "miller", "source": {"kind": "hand"}}, "top": "main", "ground": ["0"],
            "definitions": {"main": {"ports": [], "instances": inst}}}


@pytest.fixture(scope="module")
def H():
    return Analyzer.from_cin(miller()).tf("VI", "vo")


def test_leading_terms_of_each_coefficient(H):
    y = {str(x): x for x in H.expr.free_symbols}
    L = H.leading(large=["Ro1", "Ro2"])
    # the DC gain keeps its finite value, and nothing else changed there
    assert sp.simplify(L.dc_gain() - H.dc_gain()) == 0
    n, d = L.num_den
    # the first-order coefficient is the Miller term alone
    assert sp.simplify(d.all_coeffs()[-2] / d.all_coeffs()[-1] - y["Cc"] * y["Gm2"] * y["Ro1"] * y["Ro2"]) == 0
    # close to the exact function everywhere, at these stage gains of about 77
    err = np.abs(20 * np.log10(np.abs(L.numeric(F) / H.numeric(F))))
    assert err.max() < 0.3
    assert len(sp.Add.make_args(sp.expand(d.as_expr()))) < len(sp.Add.make_args(sp.expand(H.num_den[1].as_expr())))


def test_limit_is_the_printed_design_form(H):
    y = {str(x): x for x in H.expr.free_symbols}
    s = H.s
    L = H.leading(large=["Ro1", "Ro2"], limit=True)
    want = sp.limit(sp.limit(H.expr, y["Ro1"], sp.oo), y["Ro2"], sp.oo)
    assert sp.simplify(L.expr - want) == 0
    # the integrator times the second-order factor: GBW = Gm1/Cc
    assert sp.simplify(sp.limit(L.expr * s, s, 0) + y["Gm1"] / y["Cc"]) == 0
    # a parasitic named small drops out of the leading part
    Ls = H.leading(large=["Ro1", "Ro2"], small=["Co1"], limit=True)
    assert y["Co1"] not in Ls.expr.free_symbols
    assert sp.simplify(Ls.expr - want.subs(y["Co1"], 0)) == 0


def test_leading_refusals(H):
    with pytest.raises(ValueError):
        H.leading()
    with pytest.raises(ValueError):
        H.leading(large=["Rx"])
    with pytest.raises(ValueError):
        H.leading(large=["Ro1"], small=["Ro1"])
    with pytest.raises(ValueError):
        H.leading(large=["Gm1"], limit=True)          # the gain grows with Gm1: no finite limit


def test_what_if_equals_the_rebuilt_circuit():
    an = Analyzer.from_cin(miller())
    base = an.tf("VI", "vo", keep=[]).numeric(F)
    twice = an.what_if(scale={"Cc": 2.0})
    assert twice.tf("VI", "vo", keep=[]).numeric(F) == pytest.approx(
        Analyzer.from_cin(miller(cc=2e-12)).tf("VI", "vo", keep=[]).numeric(F), rel=1e-9)
    assert twice.what_if_notes == ["Cc: 1e-12 -> 2e-12"]
    both = an.what_if(scale={"Cc": 2.0}, values={"Co1": 10e-15})
    assert both.tf("VI", "vo", keep=[]).numeric(F) == pytest.approx(
        Analyzer.from_cin(miller(cc=2e-12, co1=10e-15)).tf("VI", "vo", keep=[]).numeric(F), rel=1e-9)
    # the original is untouched, and what-ifs chain
    assert an.tf("VI", "vo", keep=[]).numeric(F) == pytest.approx(base, rel=1e-12)
    chained = twice.what_if(values={"Co1": 10e-15})
    assert len(chained.what_if_notes) == 2
    assert chained.tf("VI", "vo", keep=[]).numeric(F) == pytest.approx(both.tf("VI", "vo", keep=[]).numeric(F), rel=1e-12)
    with pytest.raises(ValueError):
        an.what_if()
    with pytest.raises(ValueError):
        an.what_if(scale={"Cx": 2.0})
    with pytest.raises(ValueError):
        an.what_if(scale={"Cc": 2.0}, values={"Cc": 1e-12})


def test_what_if_removes_a_device_capacitances():
    """On a simulated operating point: every capacitance of one
    transistor scaled to zero, with either capacitance model."""
    from circuitinsight.adapters.spectre import SpectreRun

    fix = Path(__file__).resolve().parent / "fixtures" / "spectre" / "ota5t"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run = SpectreRun(fix / "tb_ota5t.cin.json", fix / "psf")
    for model in ("lumped", "matrix"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            an = run.analyzer(cap_model=model)
        dev = next(p.inst for p in an.primitives if p.kind in ("c", "cx") and p.param)
        off = an.what_if(scale={f"caps:{dev}": 0.0})
        mine = [p for p in off.primitives if p.inst == dev and p.kind in ("c", "cx")]
        assert mine and all(p.value == 0.0 for p in mine)
        assert all(p.value == q.value for p, q in zip(an.primitives, off.primitives) if p.inst != dev)
        same = an.what_if(scale={f"caps:{dev}": 1.0})
        h0 = an.tf("VIND", "vout", keep=[]).numeric(F)
        assert same.tf("VIND", "vout", keep=[]).numeric(F) == pytest.approx(h0, rel=1e-12)
        # one device's capacitances move the response a little, all of
        # them a lot, and the DC gain not at all
        h1 = off.tf("VIND", "vout", keep=[]).numeric(F)
        bare = an.what_if(scale={"caps:*": 0.0})
        h2 = bare.tf("VIND", "vout", keep=[]).numeric(F)
        assert 1e-6 < np.max(np.abs(h1 / h0 - 1)) < np.max(np.abs(h2 / h0 - 1))
        assert np.max(np.abs(h2 / h0 - 1)) > 0.1
        assert h2[0] == pytest.approx(h0[0], rel=1e-6)
