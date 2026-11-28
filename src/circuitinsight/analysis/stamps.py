"""Rank-one element stamps of the MNA matrix, and their derivatives.

Every parameter kind enters the system matrix as k(theta, s) a b^T:
a = b, the incidence of the node pair, for a passive; the output and
control incidences for a vccs or a cx; a branch row for an l or a vcvs.
The derivative of a solve with respect to one element is therefore
-k (b.x) A^-1 a, an inner product against the solve already in hand,
with no new factorization. The first-order root and margin
sensitivities of the margin ledger, the level-two jets of
analysis.secondorder, the rays and the port expression all read the
elements through this one table.

The rank-one form keeps the instance label of each stamp, which a
matched symbol needs: it carries one stamp per member, and the ledger
splits its sensitivity over the members that act.
"""
from __future__ import annotations

import numpy as np

_KINDS = ("r", "g", "c", "vccs", "cx", "l", "vcvs")


def collect_stamps(system, primitives, alias):
    """Per-SYMBOL rank-one stamp patterns (kind, a, b, inst), numeric
    values and metadata. Matched devices share a symbol whose stamps
    sum. Returns (stamps, vals, meta); meta[name] = {"insts", "param",
    "explicit"}, where explicit marks a param-less netlist component
    (R, C, L) -- the OP-INVARIANT knobs, as opposed to device model
    parameters that track bias and geometry."""
    from ..engine.mna import symbol_name

    dim = system.A.rows
    nidx = system.node_index

    def _inc(na, nb):
        v = np.zeros(dim)
        i = nidx.get(na)
        j = nidx.get(nb)
        if i is not None:
            v[i] += 1.0
        if j is not None:
            v[j] -= 1.0
        return v

    stamps: dict[str, list] = {}
    vals: dict[str, float] = {}
    meta: dict[str, dict] = {}
    for p in primitives:
        if p.kind not in _KINDS:
            continue
        name = symbol_name(p, alias)
        val = system.values.get(name)
        if val is None or val == 0:
            continue
        m = meta.setdefault(name, {"insts": set(), "param": p.param})
        m["insts"].add(p.inst)
        if p.kind in ("r", "g", "c"):
            a = _inc(p.nodes[0], p.nodes[1])
            b = a
        elif p.kind in ("vccs", "cx"):
            a = _inc(p.nodes[0], p.nodes[1])       # output pair, rows
            b = _inc(p.nodes[2], p.nodes[3])       # control pair, cols
        else:                                      # l, vcvs: branch row
            a = np.zeros(dim)
            a[system.branch_index[p.inst]] = 1.0
            b = a if p.kind == "l" else _inc(p.nodes[2], p.nodes[3])
        stamps.setdefault(name, []).append((p.kind, a, b, p.inst))
        vals[name] = val
    for m in meta.values():
        m["insts"] = tuple(sorted(m["insts"]))
        m["explicit"] = m["param"] == ""
    return stamps, vals, meta


def stamp_dY(kind: str, s, val):
    """dY/dtheta of one stamp at complex s: the factor k' of
    d(k a b^T)/dtheta = k' a b^T."""
    if kind in ("c", "cx"):
        return s
    if kind in ("g", "vccs"):
        return 1.0
    if kind == "r":
        return -1.0 / (val * val)
    if kind == "l":
        return -s
    return -1.0                                    # vcvs


def stamp_d2Y(kind: str, s, val):
    """d2Y/dtheta2. Zero wherever the stamp is LINEAR in its parameter
    (a conductance, a capacitance, an inductance, a controlled
    source); nonzero only where the parameter is the reciprocal of the
    admittance, i.e. a resistance."""
    if kind == "r":
        return 2.0 / (val ** 3)
    return 0.0
