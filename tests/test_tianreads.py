"""The shared numeric Tian kernel, analysis.tianreads.

One kernel serves every float evaluation of the four Tian reads: the
scans, the reduction pursuit, the compensation updater, the margin
ledger's derivatives, the root follower and the stage model. These
tests pin the kernel against the exact loop gain, its derivatives
against finite differences, and the closed-branch check that reading C
on row p rests on.
"""
import dataclasses
import warnings
from pathlib import Path

import numpy as np
import pytest
import sympy as sp

from circuitinsight.adapters.spectre import SpectreRun
from circuitinsight.analysis import tianreads
from circuitinsight.engine.mna import MnaError, S, build_mna, numeric_A

FIX = Path(__file__).resolve().parent / "fixtures" / "spectre" / "miller"
PROBE = "IPRB0"


@pytest.fixture(scope="module")
def bench():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        an = SpectreRun(FIX / "tb_ota2s_stb.cin.json",
                        FIX / "psf_stb").analyzer(cap_model="matrix")
    system = build_mna(an.primitives, an.flat.ground, PROBE, an._alias)
    return an, system


def test_rows_and_the_documented_read_row(bench):
    _an, system = bench
    rows = tianreads.probe_rows(system, PROBE, injected=True)
    assert system.A[rows.p, rows.ib] == 1 and system.A[rows.q, rows.ib] == -1
    assert rows.c == rows.p


def test_reads_match_the_exact_loop_gain(bench):
    an, system = bench
    T = an.loop_gain(PROBE, keep=[])
    fn, _Q, rows = tianreads.numeric_context(system, PROBE)
    freqs = np.geomspace(1e2, 1e9, 15)
    got = np.array([tianreads.loop_gain_at(
        np.linalg.inv(np.asarray(fn(2j * np.pi * f), complex)), rows)
        for f in freqs])
    want = np.asarray(T.numeric_hp(freqs), complex)
    assert np.max(np.abs(got / want - 1)) < 1e-9


def test_row_c_equals_row_q_while_the_branch_is_closed(bench):
    _an, system = bench
    fn, _Q, rows = tianreads.numeric_context(system, PROBE)
    for f in (1e3, 1e6, 1e8):
        M = np.linalg.inv(np.asarray(fn(2j * np.pi * f), complex))
        _xv, xi = tianreads.columns(M, rows)
        assert abs(xi[rows.c] - xi[rows.q]) <= 1e-12 * abs(xi[rows.c])


def test_vectorized_sweep_is_the_scalar_read(bench):
    _an, system = bench
    fn, Q, rows = tianreads.numeric_context(system, PROBE)
    G = np.asarray(fn(0.0), complex).real
    w = 2 * np.pi * np.geomspace(1e3, 1e8, 9)
    swept = tianreads.sweep(G, Q.real, w, rows)
    scalar = [tianreads.loop_gain_at(
        np.linalg.inv(np.asarray(fn(1j * wk), complex)), rows) for wk in w]
    assert np.allclose(swept, scalar, rtol=1e-10, atol=0)


def test_s_derivative_matches_a_finite_difference(bench):
    _an, system = bench
    fn, Q, rows = tianreads.numeric_context(system, PROBE)
    s0, h = 2j * np.pi * 3e6, 2j * np.pi * 3e6 * 1e-6

    def T_at(s):
        return tianreads.loop_gain_at(
            np.linalg.inv(np.asarray(fn(s), complex)), rows)

    M = np.linalg.inv(np.asarray(fn(s0), complex))
    xv, xi = tianreads.columns(M, rows)
    dT = tianreads.combine_dT(*tianreads.reads(xv, xi, rows),
                              *tianreads.s_partials(M, Q, xv, xi, rows))
    fd = (T_at(s0 + h) - T_at(s0 - h)) / (2 * h)
    assert abs(dT / fd - 1) < 1e-6


def test_element_derivative_matches_a_finite_difference(bench):
    an, system = bench
    from circuitinsight.analysis.stamps import collect_stamps

    stamps, vals, _m = collect_stamps(system, an.primitives, an._alias)
    name = "I0_Cc"
    fn, _Q, rows = tianreads.numeric_context(system, PROBE)
    s0 = 2j * np.pi * 3e6
    M = np.linalg.inv(np.asarray(fn(s0), complex))
    xv, xi = tianreads.columns(M, rows)
    dT = tianreads.dT_by_symbol({name: stamps[name]}, vals, s0, M, xv, xi,
                                rows)[name]

    def T_with(v):
        sysv = dataclasses.replace(system, values={**system.values,
                                                   name: v})
        fnv = sp.lambdify(S, numeric_A(sysv), "numpy")
        return tianreads.loop_gain_at(
            np.linalg.inv(np.asarray(fnv(s0), complex)), rows)

    v0, h = vals[name], vals[name] * 1e-5
    fd = (T_with(v0 + h) - T_with(v0 - h)) / (2 * h)
    assert abs(dT / fd - 1) < 1e-5


def test_denominator_derivatives_are_its_product_rule():
    """Dn is quadratic in the reads, so a central difference of it is
    exact up to rounding: the first derivative along u, and the mixed
    second derivative along the curve r + t1 u + t2 v + t1 t2 w."""
    rng = np.random.default_rng(7)

    def cplx(n=4):
        return rng.normal(size=n) + 1j * rng.normal(size=n)

    r, u, v, w = cplx(), cplx(), cplx(), cplx()
    h = 1e-3

    def Dn(t1, t2):
        return tianreads.denominator(*(r + t1 * u + t2 * v + t1 * t2 * w))

    d1 = (Dn(h, 0) - Dn(-h, 0)) / (2 * h)
    assert abs(tianreads.d_denominator(*r, *u) - d1) < 1e-9
    d2 = (Dn(h, h) - Dn(h, -h) - Dn(-h, h) + Dn(-h, -h)) / (4 * h * h)
    assert abs(tianreads.d2_denominator(*r, *u, *v, *w) - d2) < 1e-6


def test_a_branch_that_is_not_closed_is_refused(bench):
    _an, system = bench
    rows = tianreads.probe_rows(system, PROBE)
    A = system.A.copy()
    A[rows.ib, rows.ib] = -sp.Symbol("R_series")
    with pytest.raises(MnaError, match="not a closed 0-V branch"):
        tianreads.probe_rows(dataclasses.replace(system, A=A), PROBE)
    fn, Q, _rows = tianreads.numeric_context(system, PROBE)
    G = np.asarray(fn(0.0), complex).real.copy()
    G[rows.ib, rows.ib] = -1e3
    with pytest.raises(MnaError, match="not closed"):
        tianreads.sweep(G, Q.real, np.array([1.0]), rows)
