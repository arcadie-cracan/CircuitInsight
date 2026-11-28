"""The numeric Tian loop-gain reads: one kernel for every float path.

Eq. 30 of Tian, Visvanathan, Hantgan and Kundert (2001) combines four
reads of two injections on the one system matrix A, the system built
with the probe as its input so that the right-hand side is the unit
series voltage on the probe's branch row b:

- E1, unit series voltage on row b:   B = -i_b,  D = v_p ;
- E2, unit current into node p:       A = -i_b,  C = v_q ;

    T = -(2(AD - BC) - A + D) / (2(BC - AD) + A - D + 1)

in the Spectre stb sign convention. With M = A^-1 the two solves are
columns of the one inverse, x_v = M[:, b] and x_i = M[:, p], so a
frequency costs one factorization and every read is an entry of it.

THE ROW OF READ C. The paper reads C on node q. Every read here takes
it on node p instead, ProbeRows.c. The two are the same number exactly
when the probe's 0-V branch is CLOSED: its row of A is v_p - v_q and
nothing else, so under E2, whose right-hand side is zero on that row,
v_p = v_q. probe_rows checks that row before it hands out the indices,
and check_closed does the same for a bare numeric matrix, so the
equivalence is enforced, not assumed. Row p is the choice because the
derivative paths need only the columns b and p of the inverse, and
because the second-order jets of analysis.secondorder already read the
bilinear form e_p^T M e_p.

What lives here: the probe-row lookup, the reads from one inverse, the
scalar combine, its denominator with that denominator's first and
second derivatives, the s-derivative and per-stamp derivatives of the
reads, and the form vectorized over frequency. The second-order
bilinear forms of the jets stay in analysis.secondorder. The symbolic forms stay with the solver: tian_linear and
tian_combine in analysis.loopgain. The n-probe matrix generalization is
analysis.modes.loop_matrix_at, and the cut-network form is
tearing._split_loop_gain_tian; both spell the same combination over
matrices or expressions and point here.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..engine.mna import MnaError, MnaSystem


@dataclass(frozen=True)
class ProbeRows:
    """Where the Tian reads sit in the unknown vector.

    ib  the probe's branch row, which carries the E1 injection;
    p   the p-side node row: +1 in the branch column, the E2 injection;
    q   the q-side node row: -1 in the branch column, or None when the
        q side is ground, which only the numeric reads accept. A caller
        that was handed only the read rows ib and p also leaves it
        None; the reads never use it.

    `c` is the row read C is taken on, row p, which equals the paper's
    row q only while the branch is closed, as the module docstring
    explains. With q at ground the closed branch holds v_p at zero
    under E2, which is v_q."""

    ib: int
    p: int
    q: int | None = None

    @property
    def c(self) -> int:
        return self.p

    def check_closed(self, G, C=None) -> None:
        """Raise unless row ib of the numeric matrix pair (G, C) is
        exactly v_p - v_q: +1 at p, -1 at q, zero elsewhere, and no
        s-term. The check for a matrix that did not come through
        probe_rows, such as a reduced or rebuilt one."""
        row = np.asarray(G)[self.ib]
        want = np.zeros(row.shape[-1])
        want[self.p] = 1.0
        if self.q is not None:
            want[self.q] = -1.0
        closed = np.array_equal(row, want)
        if C is not None:
            closed = closed and not np.any(np.asarray(C)[self.ib])
        if not closed:
            raise MnaError(
                "the probe's 0-V branch is not closed in this matrix: "
                "its row is not v_p - v_q, so the Tian read C on row p "
                "would differ from the read on row q")


def probe_rows(system: MnaSystem, probe: str, *,
               injected: bool = False,
               grounded_q: bool = False) -> ProbeRows:
    """The rows of `probe`, a 0-V voltage-defined branch of `system`,
    from its incidence column: +1 on the p row, -1 on the q row.

    Checks that the branch is closed -- its own row of A is exactly
    v_p - v_q, with no impedance and no s-term -- since read C is
    taken on row p, as the module docstring explains. With
    `injected`, also checks that the system was built with
    ``input_name=probe``, so that its right-hand side is the unit
    series voltage of E1. With `grounded_q`, a probe whose q side is
    ground is accepted with q None: the numeric reads need only rows
    ib and p, while the symbolic forms need the q column and refuse
    it."""
    if probe not in system.branch_index:
        raise MnaError(
            f"probe {probe!r} is not a voltage-defined branch; map the "
            f"schematic iprobe to a 0 V vsource in the CIN")
    ib = system.branch_index[probe]
    if injected and system.z[ib, 0] != 1:
        raise MnaError(
            f"system was not built with input_name={probe!r}; the probe's "
            f"branch row must carry the unit series-voltage injection")
    p = q = None
    for i in range(len(system.node_index)):
        v = system.A[i, ib]
        if v == 1:
            p = i
        elif v == -1:
            q = i
    if p is None or (q is None and not grounded_q):
        raise MnaError(
            f"probe {probe!r}: could not identify both branch nodes "
            f"(is one side grounded? ground the loop elsewhere)")
    for j in range(system.A.cols):
        want = 1 if j == p else -1 if j == q else 0
        if system.A[ib, j] != want:
            raise MnaError(
                f"probe {probe!r}: its branch row is not v_p - v_q, so it "
                f"is not a closed 0-V branch")
    return ProbeRows(ib, p, q)


# ------------------------------------------------------------ the reads


def columns(M, rows: ProbeRows):
    """The two Tian solves from the inverse M = A^-1: x_v = M e_b
    under E1 and x_i = M e_p under E2, as contiguous copies of the
    columns. Bit for bit the products M @ e_b and M @ e_p."""
    return (np.ascontiguousarray(M[:, rows.ib]),
            np.ascontiguousarray(M[:, rows.p]))


def reads(xv, xi, rows: ProbeRows):
    """(B, D, A, C) from the two solves, C on row c."""
    return -xv[rows.ib], xv[rows.p], -xi[rows.ib], xi[rows.c]


def combine(B, D, A, C):
    """T from the four reads, Eq. 30 in the stb sign convention.
    Elementwise, so arrays of reads give T over frequency."""
    return -(2 * (A * D - B * C) - A + D) / (2 * (B * C - A * D) + A - D + 1)


def denominator(B, D, A, C):
    """Dn = 2(BC - AD) + A - D + 1, Eq. 30's denominator. The numerator
    is 1 - Dn, so T = 1 - 1/Dn and the poles of T are the roots of
    Dn."""
    return 2 * (B * C - A * D) + A - D + 1


def d_denominator(B, D, A, C, dB, dD, dA, dC):
    """The first derivative of Dn from those of the four reads, by the
    product rule."""
    return 2 * (dB * C + B * dC - dA * D - A * dD) + dA - dD


def d2_denominator(B, D, A, C, dB1, dD1, dA1, dC1, dB2, dD2, dA2, dC2,
                   dB12, dD12, dA12, dC12):
    """A second derivative of Dn by the product rule: the reads' first
    derivatives along the two directions, then their mixed second
    derivatives. Dn is quadratic in the reads, so this is the first
    derivative applied to the mixed terms plus the cross products."""
    return (2 * (dB12 * C + dB1 * dC2 + dB2 * dC1 + B * dC12
                 - dA12 * D - dA1 * dD2 - dA2 * dD1 - A * dD12)
            + dA12 - dD12)


def combine_dT(B, D, A, C, dB, dD, dA, dC):
    """dT from the reads and their derivatives: T = 1 - 1/Dn, so
    dT = dDn / Dn^2. dDn is written here gathered per read derivative,
    the same number as d_denominator up to rounding; the margin ledger's
    root and margin sensitivities have always been computed in this
    order, and keeping it keeps them bit for bit."""
    Dn = denominator(B, D, A, C)
    dDn = (1 - 2 * D) * dA + 2 * C * dB + 2 * B * dC - (2 * A + 1) * dD
    return dDn / (Dn * Dn)


def loop_gain_at(M, rows: ProbeRows):
    """T at one frequency from the inverse M."""
    return combine(*reads(*columns(M, rows), rows))


# ------------------------------------------------------- the derivatives


def s_partials(M, Q, xv, xi, rows: ProbeRows):
    """(dB, dD, dA, dC) with respect to s, from dA/ds = Q: each solve
    moves by dx/ds = -M Q x."""
    dxv = -(M @ (Q @ xv))
    dxi = -(M @ (Q @ xi))
    return -dxv[rows.ib], dxv[rows.p], -dxi[rows.ib], dxi[rows.c]


def stamp_partials(M, xv, xi, rows: ProbeRows, k, a, b, acc=None):
    """Accumulate one rank-one stamp k a b^T into `acc`, the changes
    [dxv_ib, dxv_p, dxi_ib, dxi_c] of the four read entries: each solve
    moves by -k (b.x) M a. Returns acc, a new one when None is given;
    partial_reads turns it into (dB, dD, dA, dC)."""
    if acc is None:
        acc = [0j, 0j, 0j, 0j]
    u = M @ a
    cv = k * (b @ xv)
    ci = k * (b @ xi)
    acc[0] -= cv * u[rows.ib]
    acc[1] -= cv * u[rows.p]
    acc[2] -= ci * u[rows.ib]
    acc[3] -= ci * u[rows.c]
    return acc


def partial_reads(acc):
    """(dB, dD, dA, dC) from the accumulated read-entry changes."""
    return -acc[0], acc[1], -acc[2], acc[3]


def dT_by_symbol(stamps, vals, s, M, xv, xi, rows: ProbeRows) -> dict:
    """dT/dtheta per symbol from one solve set at complex s. `stamps`
    and `vals` as analysis.stamps.collect_stamps returns them; a
    matched symbol sums the stamps of its members."""
    from .stamps import stamp_dY

    r = reads(xv, xi, rows)
    out = {}
    for name, ss in stamps.items():
        acc = [0j, 0j, 0j, 0j]
        for kind, a, b, _inst in ss:
            stamp_partials(M, xv, xi, rows, stamp_dY(kind, s, vals[name]),
                           a, b, acc)
        out[name] = combine_dT(*r, *partial_reads(acc))
    return out


# --------------------------------------------------------- vectorized


def sweep(G, C, w, rows: ProbeRows, *, check: bool = True):
    """T over the angular frequencies `w` of the numeric pair A = G + sC,
    the probe kept in the matrix: one batched solve of both injections,
    four reads per frequency. With `check`, the branch row is checked
    closed first by ProbeRows.check_closed."""
    if check:
        rows.check_closed(G, C)
    w = np.asarray(w)
    A = G[None] + 1j * w[:, None, None] * C[None]
    rhs = np.zeros((len(w), G.shape[0], 2), dtype=complex)
    rhs[:, rows.ib, 0] = 1.0
    rhs[:, rows.p, 1] = 1.0
    x = np.linalg.solve(A, rhs)
    return combine(-x[:, rows.ib, 0], x[:, rows.p, 0],
                   -x[:, rows.ib, 1], x[:, rows.c, 1])


# ------------------------------------------------------------ context


def numeric_context(system: MnaSystem, probe: str):
    """(fn, Q, rows): the numeric A(s) as a function of complex s, its
    s-derivative Q and the probe rows -- what evaluating the reads AT a
    complex point, such as a root of T, needs."""
    import sympy as sp

    from ..engine.mna import S, numeric_A

    rows = probe_rows(system, probe, grounded_q=True)
    A_v = numeric_A(system, "Tian reads")
    fn = sp.lambdify(S, A_v, "numpy")
    Q = np.array(A_v.diff(S).tolist(), dtype=complex)
    return fn, Q, rows
