"""A reactance the reduction removes is gone from the result, as a symbol
too; and a coefficient whose every term is worth nothing is pruned whole."""
import warnings

import numpy as np
import sympy as sp

from circuitinsight import Analyzer
from circuitinsight.analysis.simplify import _select_terms, simplify_tf
from circuitinsight.engine.mna import S, TransferFunction
from circuitinsight.keep import ALL


def _r(n, p, q, v):
    return {"name": n, "device_type": "resistor", "terminals": {"p": p, "n": q}, "params": {"r": repr(v)}}


def _c(n, p, q, v):
    return {"name": n, "device_type": "capacitor", "terminals": {"p": p, "n": q}, "params": {"c": repr(v)}}


def _g(n, p, q, cp, cn, v):
    return {"name": n, "device_type": "vccs", "terminals": {"p": p, "n": q, "cp": cp, "cn": cn}, "params": {"gm": repr(v)}}


def miller():
    """Two stages with a Miller capacitor and two parasitics the band
    below 10 MHz does not need."""
    inst = [{"name": "VI", "device_type": "vsource", "terminals": {"p": "vi", "n": "0"}},
            _g("Gm1", "0", "v1", "vi", "0", 60e-6), _r("Ro1", "v1", "0", 1.3e6), _c("Cp1", "v1", "0", 2e-15),
            _g("Gm2", "vo", "0", "v1", "0", 200e-6), _r("Ro2", "vo", "0", 380e3), _c("CL", "vo", "0", 1.5e-12),
            _c("Cc", "v1", "vo", 1e-12), _r("Rx", "vo", "x", 100.0), _c("Cx", "x", "0", 1e-15)]
    return {"cin_version": "0.1", "design": {"name": "m", "source": {"kind": "hand"}}, "top": "main", "ground": ["0"],
            "definitions": {"main": {"ports": [], "instances": inst}}}


def test_reduced_tf_drops_the_symbols_of_the_reactances_it_removes():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        an = Analyzer.from_cin(miller())
        H, red = an.reduced_tf("VI", "vo", keep=ALL, tol_db=1.0, fmin=1e2, fmax=1e7)
    gone = {"Cp1", "Cx"} - set(red.selected)
    assert gone, "the reduction was expected to remove a parasitic"
    names = {str(x) for x in H.expr.free_symbols}
    assert not (gone & names)
    assert {"Cc", "Gm1", "Gm2"} <= names and set(red.selected) <= names
    # and nothing downstream prints them
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        simp = simplify_tf(H, fmin=1e2, fmax=1e7)
    assert not (gone & {str(x) for x in simp.expr.free_symbols})


def test_a_coefficient_worth_nothing_is_pruned_whole():
    assert not _select_terms(np.array([0.0, 0.0]), 0.1).any()
    assert not _select_terms(np.array([0.0]), 0.1).any()
    assert _select_terms(np.array([0.0, 0.0]), 0.0).all()         # the exact rung keeps everything
    assert _select_terms(np.array([1.0, -1.0]), 0.1).all()        # a cancellation is not nothing
    a, b, c = sp.symbols("a b c", positive=True)
    tf = TransferFunction(expr=a / (1 + b * S + b * c * S ** 2),
                          values={"a": 10.0, "b": 1e-6, "c": 0.0}, symbols={"a": a, "b": b, "c": c})
    simp = simplify_tf(tf, fmin=1e2, fmax=1e7)
    assert c not in simp.expr.free_symbols
    assert sp.simplify(simp.expr - a / (1 + b * S)) == 0
