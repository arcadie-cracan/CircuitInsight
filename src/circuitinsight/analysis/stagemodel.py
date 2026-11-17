"""A stage-level model of a transistor circuit, found from its values.

A paper analyses an amplifier as a few stages: a transconductance g_mi
into a node with an output resistance r_oi and a capacitance C_oi, joined
by the compensation network. The formulas it prints are in those symbols,
and a second set of formulas gives each of them in transistor parameters.
A transistor netlist solved whole gives neither: its formulas are in
dozens of device symbols until someone chooses a reduction by hand.

This module makes that reduction from the numbers. The MNA system of the
circuit is (G + s C) x = b. Its unknowns are split into the nodes that are
kept, k, and everything else, e, and e is eliminated to first order in s:

    G_r = G_kk - G_ke G_ee^-1 G_ek
    C_r = C_kk - C_ke X - Y C_ek + Y C_ee X,   X = G_ee^-1 G_ek,  Y = G_ke G_ee^-1

which is exact at DC and holds while the eliminated nodes are fast against
the band. What is left is a small network among the kept nodes, and its
entries are the stage model:

- an off-diagonal conductance that appears on one side only is a
  transconductance, into its row's node from its column's node;
- one that appears on both sides is a resistor between the two nodes;
- what remains on the diagonal is a resistance to ground, the r_o;
- the same three readings of C_r are a capacitor between two nodes, a
  capacitance to ground, and a one-way capacitance, which is the delay of
  a transconductance: the first-order image of an eliminated pole.

The steps, all decided by the values:

1. the band is up to three times the unity-gain frequency unless given;
2. nodes are kept in ascending order of their own corner g_nn/c_nn until
   the response is within tolerance of the full circuit, then each is
   tried without;
3. the elements the band does not need are dropped, the smallest first;
4. a kept node with a voltage gain into it is a stage, and the stages are
   numbered along the signal path; any other kept node is an internal
   node of the network between them;
5. an internal node that only relays a transconductance, a mirror node,
   is folded into that transconductance as a pole: the stage keeps one
   symbol for its DC value and the node's part appears beside it;
6. a local loop is taken out of the gain. Where an internal node drives
   another and that one answers back more weakly, as the drain of a
   cascode does to its source through the device's output conductance,
   the internal node is read less the part of it that follows the other.
   This is a change of variable and is exact; the loop is then in the
   resistance of the driven node, and the change is kept where the
   network has fewer elements for it. A node whose conductance is the
   transconductance that leaves it, the source of a cascode, is read as
   passing that current through: the element is one symbol, and what else
   the node has to ground stands beside it or is dropped;
7. each element is traced to the device parameters it is made of, by its
   logarithmic sensitivities;
8. the network is rebuilt as an ordinary circuit, so every analysis of
   the tool applies to it.

The model is for one input, one output and one band, and says so.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import numpy as np
import sympy as sp

from ..engine.mna import S, MnaError
from ..engine.primitives import Primitive
from ..keep import ALL

__all__ = ["StageModelError", "StageElement", "StageModel", "stage_model"]

IN = "<input>"

_ZERO = 1e-9             # an entry below this share of the largest is noise
_DIODE = 0.5             # the share of a node's conductance that a transconductance of its own makes
_STAGE_GAIN = 2.0        # transconductance into a node over its conductance
_DOMINANT = 0.3          # an edge of the signal path, against the node's largest
_FORWARD = 2.0           # a local loop: the way forward over the way back
_BAND = 3.0              # the band, in unity-gain frequencies
_BAND_3DB = 3.0          # or in -3 dB frequencies where the gain is below one
_PEAK = 10.0             # dB above the low-frequency value before a response is not low-pass
_MOVER = 0.03            # a sensitivity below this is not named
_PURE = 1e-3             # a direct path this small beside the relayed one is none
_PRUNE = 1.0             # the share of the tolerance that pruning may add
_DC_DB = 0.1             # but this is all it may move the low-frequency value
_OWNED = 0.1             # an element is a device's when the rest of it is within this
_STEP = 0.005            # relative step of the sensitivities
_STEP2 = 0.02            # and of the second derivatives
_HESSIAN = 10            # the most movers a formula is read among
_READ = 0.005            # a sensitivity below this is not in a formula


class StageModelError(MnaError):
    pass


# ---------------------------------------------------------------- numerics
class _Numeric:
    """G, C and b of an MNA system as functions of its values."""

    def __init__(self, system):
        names = sorted(system.symbols)
        missing = [n for n in names if system.values.get(n) is None]
        if missing:
            raise StageModelError(
                "a stage model is found from the values, and these have none: "
                + ", ".join(missing[:8]) + (" ..." if len(missing) > 8 else ""))
        syms = [system.symbols[n] for n in names]
        dA = system.A.diff(S)
        if any(S in e.free_symbols for e in dA) or any(S in e.free_symbols for e in system.z):
            raise StageModelError("the system is not linear in s")
        self.names = names
        self.base = np.array([float(system.values[n]) for n in names])
        self._g = sp.lambdify(syms, system.A.xreplace({S: sp.Integer(0)}), "numpy")
        self._c = sp.lambdify(syms, dA, "numpy")
        self._b = sp.lambdify(syms, system.z, "numpy")
        self.nodes = dict(system.node_index)

    def at(self, v):
        with np.errstate(divide="ignore", invalid="ignore"):
            return (np.array(self._g(*v), dtype=float), np.array(self._c(*v), dtype=float),
                    np.array(self._b(*v), dtype=float).ravel())


class _Paired:
    """A numeric system with some node pairs (p, n) read as their
    difference d = v_p - v_n and their mean c = (v_p + v_n)/2. This is a
    change of variables and nothing else: x = T y on the unknowns and
    T^-1 on the equations, the d equation being the p node's current
    balance minus the n node's. On a circuit with a mirror symmetry the d
    unknowns are the differential-mode half circuit, with one side's
    elements between them, and the c unknowns the common-mode one; the two
    do not couple, and the elimination that follows drops the half that
    the input does not drive. Nothing rests on the symmetry: where it is
    broken the coupling stays in the matrix, and a mean that matters is
    kept like any other node.

    d takes the p node's place in the matrix under the name "p-n", and c
    the n node's under "p+n"."""

    def __init__(self, num, pairs):
        self.num = num
        self.names, self.base = num.names, num.base
        self.pairs = [(a, b) for a, b in pairs if a in num.nodes and b in num.nodes]
        self.turned = set()                # the pairs read as n - p
        self._name()

    def _name(self):
        self.nodes = dict(self.num.nodes)
        self.orig = {}
        for a, b in self.pairs:
            d = f"{b}-{a}" if (a, b) in self.turned else f"{a}-{b}"
            for name, node in ((d, a), (f"{a}+{b}", b)):
                self.nodes[name] = self.nodes.pop(node)
                self.orig[name] = node
        self._T = self._R = None

    def turn(self, names):
        """Read these differences the other way round. Returns {old name: new name}."""
        before = {i: n for n, i in self.nodes.items()}
        for a, b in self.pairs:
            if (f"{b}-{a}" if (a, b) in self.turned else f"{a}-{b}") in names:
                self.turned ^= {(a, b)}
        self._name()
        return {before[i]: n for n, i in self.nodes.items() if before[i] != n}

    def _transform(self, n):
        T, R = np.eye(n), np.eye(n)
        for a, b in self.pairs:
            i, j = self.num.nodes[a], self.num.nodes[b]
            s = -1.0 if (a, b) in self.turned else 1.0
            T[i, i], T[j, i] = 0.5 * s, -0.5 * s  # v_p = c + d/2, v_n = c - d/2
            T[i, j], T[j, j] = 1.0, 1.0
            R[i, i], R[i, j] = s, -s              # the d equation: p's minus n's
            R[j, i], R[j, j] = 0.5, 0.5
        self._T, self._R = T, R

    def at(self, v):
        G, C, b = self.num.at(v)
        if self._T is None:
            self._transform(G.shape[0])
        return self._R @ G @ self._T, self._R @ C @ self._T, self._R @ b


def _mirror(G, C, nodes, seed):
    """The node pairs of a mirror symmetry, grown from one pair: a node
    that is tied to a paired node as some other node is tied to its
    partner, with the same conductances and capacitances, is that node's
    partner. A node tied alike to both is on the axis and stays as it is.
    Returns [(p, n)], each with the side of its seed first."""
    name = {i: n for n, i in nodes.items()}
    nn = len(nodes)
    gz = 1e-12 * (np.abs(G[:nn, :nn]).max() or 1.0)
    cz = 1e-12 * (np.abs(C[:nn, :nn]).max() or 1.0)

    def ties(a, i):
        return (G[a, i], G[i, a], C[a, i], C[i, a])

    def same(x, y):
        return all(abs(u - v) <= max(1e-3 * max(abs(u), abs(v)), z)
                   for u, v, z in zip(x, y, (gz, gz, cz, cz)))

    def tied(x):
        return abs(x[0]) > gz or abs(x[1]) > gz or abs(x[2]) > cz or abs(x[3]) > cz

    partner = {nodes[seed[0]]: nodes[seed[1]], nodes[seed[1]]: nodes[seed[0]]}
    axis = set()
    order = [(nodes[seed[0]], nodes[seed[1]])]
    queue = list(order)
    while queue:
        a, a2 = queue.pop(0)
        for i in range(nn):
            if i in partner or i in axis or not tied(ties(a, i)):
                continue
            if same(ties(a, i), ties(a2, i)):
                axis.add(i)
                continue
            cands = [j for j in range(nn) if j != i and j not in partner and j not in axis
                     and same(ties(a, i), ties(a2, j))
                     and same((G[i, i], G[i, i], C[i, i], C[i, i]), (G[j, j], G[j, j], C[j, j], C[j, j]))]
            if len(cands) == 1:
                j = cands[0]
                partner[i], partner[j] = j, i
                order.append((i, j))
                queue.append((i, j))
    return [(name[i], name[j]) for i, j in order]


def _twins(prims, pairs, alias):
    """{instance: its mirror image} for the devices that the symmetry maps
    onto each other with the same values: every primitive of one has a
    primitive of the other of the same kind, parameter and value on the
    mirrored nodes. The image is the one on the side of each pair's first
    node, and its symbols then stand for both."""
    image = {}
    for a, b in pairs:
        image[a], image[b] = b, a
    first = {a for a, _ in pairs}
    kinds = ("r", "g", "c", "l", "vccs", "cx")
    by_inst = {}
    for p in prims:
        if p.kind in kinds and p.value is not None:
            by_inst.setdefault(p.inst, []).append(p)

    def mirrored(p):
        return tuple(image.get(n, n) for n in p.nodes)

    def match(p, q):
        if p.kind != q.kind or p.param != q.param:
            return False
        if abs(p.value - q.value) > 1e-6 * max(abs(p.value), abs(q.value)):
            return False
        m = mirrored(p)
        return q.nodes == m or (p.kind in ("r", "g", "c", "l") and q.nodes == m[::-1])

    where = {}
    for inst, ps in by_inst.items():
        for p in ps:
            if mirrored(p) != p.nodes:
                where.setdefault((p.kind, p.param), []).append(inst)
    out = {}
    for inst, ps in by_inst.items():
        if inst in out or inst in out.values() or inst in alias or inst in alias.values():
            continue
        if all(mirrored(p) == p.nodes for p in ps):
            continue                        # on the axis
        for other in dict.fromkeys(where.get((ps[0].kind, ps[0].param), ())):
            qs = by_inst[other]
            if other == inst or other in out or other in out.values() or other in alias \
                    or len(qs) != len(ps):
                continue
            if all(any(match(p, q) for q in qs) for p in ps):
                near = sum(n in first for p in ps for n in p.nodes)
                far = sum(n in first for q in qs for n in q.nodes)
                keep, drop = (inst, other) if near >= far else (other, inst)
                out[drop] = keep
                break
    return out


def _to_turn(Gr, Cr, kept, out, differences):
    """The kept differences to read the other way round, so that the
    two-terminal elements of the reduced network join like sides. Which
    node of a pair comes first is free, and a fully differential circuit
    crosses its sides: a capacitor from one pair's first node to
    another's second reads as a negative one until one of the two is
    turned. The output is not turned; the others follow from it, the
    most strongly tied first."""
    n = len(kept)

    def part(M, i, j):
        x, y = M[i, j], M[j, i]
        return math.copysign(min(abs(x), abs(y)), x) if x * y > 0 else 0.0

    gs = max((abs(part(Gr, i, j)) for i in range(n) for j in range(i)), default=0.0) or 1.0
    cs = max((abs(part(Cr, i, j)) for i in range(n) for j in range(i)), default=0.0) or 1.0
    sign = {i: 1.0 for i, k in enumerate(kept) if k == out or k not in differences}
    while len(sign) < n:
        score = {i: sum(s * (part(Gr, i, j) / gs + part(Cr, i, j) / cs) for j, s in sign.items())
                 for i in range(n) if i not in sign}
        i = max(score, key=lambda k: abs(score[k]))
        sign[i] = -1.0 if score[i] > 1e-9 else 1.0   # like sides joined give a negative entry
    return {kept[i] for i, s in sign.items() if s < 0}


def _read_by(prims, out, gnd):
    """The two nodes whose difference a unity-gain source puts on `out`:
    a differential probe. None when `out` is not set that way."""
    for p in prims:
        if p.kind == "vcvs" and p.nodes[0] == out and p.nodes[1] in gnd and p.value is not None \
                and abs(abs(p.value) - 1.0) < 1e-9 and p.nodes[2] not in gnd and p.nodes[3] not in gnd:
            return (p.nodes[2], p.nodes[3]) if p.value > 0 else (p.nodes[3], p.nodes[2])
    return None


def _solve(G, C, b0, b1, w, k):
    A = G[None] + 1j * w[:, None, None] * C[None]
    rhs = np.broadcast_to(b0[None, :], (len(w), len(b0))).astype(complex)
    if b1 is not None:
        rhs = rhs + 1j * w[:, None] * b1[None, :]
    return np.linalg.solve(A, rhs[..., None])[:, k, 0]


def _err(h, h0):
    with np.errstate(divide="ignore", invalid="ignore"):
        r = h / h0
        if not np.all(np.isfinite(r)) or np.any(r == 0):
            return math.inf, math.inf
        return (float(np.max(np.abs(20 * np.log10(np.abs(r))))),
                float(np.max(np.abs(np.degrees(np.angle(r))))))


def _score(e, tol):
    return max(e[0] / tol[0], e[1] / tol[1])


def _reduce(G, C, b, keep):
    n = len(b)
    k = list(keep)
    e = [i for i in range(n) if i not in set(k)]
    Gi = np.linalg.inv(G[np.ix_(e, e)])
    X = Gi @ G[np.ix_(e, k)]
    Y = G[np.ix_(k, e)] @ Gi
    Gr = G[np.ix_(k, k)] - G[np.ix_(k, e)] @ X
    Cr = C[np.ix_(k, k)] - C[np.ix_(k, e)] @ X - Y @ C[np.ix_(e, k)] + Y @ C[np.ix_(e, e)] @ X
    be = Gi @ b[e]
    b0 = b[k] - G[np.ix_(k, e)] @ be
    b1 = -C[np.ix_(k, e)] @ be + Y @ C[np.ix_(e, e)] @ be
    return Gr, Cr, b0, b1


def _delay_origins(G, C, b, keep, kept, names):
    """Where each one-way capacitance of the reduced network comes from:
    C_r = C_kk - C_ke X - Y C_ek + Y C_ee X is a sum over the eliminated
    nodes e of -C_ke[i,e] X[e,j] - Y[i,e] C_ek[e,j] + Y[i,e] (C_ee X)[e,j],
    and a delay that one or two of them make up is the first-order image
    of their poles. {(row node, column node): [eliminated node names]},
    for the column of the input as well (IN), with the nodes that give at
    least a third of the entry, the largest first."""
    n = len(b)
    e = [i for i in range(n) if i not in set(keep)]
    if not e:
        return {}
    Gi = np.linalg.inv(G[np.ix_(e, e)])
    X = Gi @ G[np.ix_(e, keep)]
    Y = G[np.ix_(keep, e)] @ Gi
    CeeX = C[np.ix_(e, e)] @ X
    be = Gi @ b[e]
    Ceeb = C[np.ix_(e, e)] @ be
    Cke, Cek = C[np.ix_(keep, e)], C[np.ix_(e, keep)]
    out = {}
    for r, i in enumerate(kept):
        cols = [(c, kept[c]) for c in range(len(kept)) if c != r] + [(None, IN)]
        for c, j in cols:
            if c is None:
                parts = -Cke[r] * be + Y[r] * Ceeb
            else:
                parts = -Cke[r] * X[:, c] - Y[r] * Cek[:, c] + Y[r] * CeeX[:, c]
            total = parts.sum()
            if total == 0:
                continue
            share = parts / total
            big = [k for k in np.argsort(-np.abs(share)) if share[k] >= 1 / 3][:2]
            if big:
                out[(i, j)] = [names[e[k]] for k in big]
    return out


def _one_way(red, pairs):
    """The reduced network with node a read less the part of it that
    follows node s, for each (a, s) by index: v(a) = u(a) - k v(s) with
    k = G[a, s]/G[a, a], which is column s less k times column a in both
    matrices. Row a then has no conductance from s: the way back is gone,
    and its DC effect is in column s of the other rows. Every other
    node's voltage is what it was, at every frequency."""
    if not pairs:
        return red
    G, C = red[0].copy(), red[1].copy()
    for a, s in pairs:
        if G[a, a] == 0 or G[a, s] == 0:
            continue
        k = G[a, s] / G[a, a]
        C[:, s] -= k * C[:, a]
        G[:, s] -= k * G[:, a]
        G[a, s] = 0.0
    return (G, C) + tuple(red[2:])


def _tian(G, C, w, p, q, ib):
    """Tian's loop gain at a probe kept in the matrix: the 0 V branch ib
    between nodes p and q. Two injections on the one matrix, a unit
    voltage in series with the branch and a unit current into p, and four
    reads; the combination and the sign are those of analysis.loopgain,
    so that the result is what loop_gain() returns."""
    A = G[None] + 1j * w[:, None, None] * C[None]
    rhs = np.zeros((len(w), G.shape[0], 2), dtype=complex)
    rhs[:, ib, 0] = 1.0
    rhs[:, p, 1] = 1.0
    x = np.linalg.solve(A, rhs)
    B, D = -x[:, ib, 0], x[:, p, 0]
    A_, Cq = -x[:, ib, 1], x[:, q, 1]
    return -(2.0 * (A_ * D - B * Cq) - A_ + D) / (2.0 * (B * Cq - A_ * D) + A_ - D + 1.0)


def _respond(G, C, b0, b1, w, at):
    """The response read off a matrix pair: a transfer to the node
    at["out"], or the loop gain at the probe at["p"], at["q"], at["ib"]."""
    if "ib" in at:
        return _tian(G, C, w, at["p"], at["q"], at["ib"])
    return _solve(G, C, b0, b1, w, at["out"])


def _band(G, C, b, at):
    """(unity-gain frequency or None, -3 dB frequency or None), in Hz. The
    -3 dB frequency is None as well when the response first rises more
    than a peak would above its low-frequency value: it is then not a
    low-pass one, and its band is not ours to choose."""
    f = np.logspace(-3, 12, 601)
    try:
        h = np.abs(_respond(G, C, b, None, 2 * np.pi * f, at))
    except np.linalg.LinAlgError:
        return None, None

    def crossing(level):
        below = np.nonzero(h < level)[0]
        if not len(below) or below[0] == 0:
            return None
        i = below[0]
        x = (math.log(h[i - 1] / level)) / math.log(h[i - 1] / h[i])
        return float(f[i - 1] * (f[i] / f[i - 1]) ** x)

    f3 = crossing(h[0] / math.sqrt(2.0))
    above = np.nonzero(h > h[0] * 10 ** (_PEAK / 20))[0]
    if f3 is not None and len(above) and f[above[0]] < f3:
        f3 = None
    return (crossing(1.0) if h[0] > 1.0 else None), f3


def _bench(prims, ground, inp, alias, locate, G, w, h0, tol, numeric=_Numeric):
    """The explicit inductors and capacitors that a bench uses to set the
    bias, taken as the band sees them: an inductor that can be opened, and
    a capacitor above every conductance at the bottom of the band that
    can be shorted, with the response staying within a tenth of the
    tolerance over the whole band. The first-order elimination is exact at
    DC and would take them the other way. Returns (primitives, opened,
    shorted), the primitives unchanged when there is nothing to take."""
    from dataclasses import replace

    from ..engine.mna import build_mna

    d = np.abs(np.diag(G))
    d = d[d > 0]
    big = (d.max() if len(d) else 1.0) / w[0]
    cands = [("short", p.inst) for p in prims if p.kind == "c" and not p.param and p.value
             and p.value >= big]
    cands += [("open", p.inst) for p in prims if p.kind == "l" and not p.param]
    done = {"open": [], "short": []}
    for how, name in cands:
        if how == "open":
            trial = [p for p in prims if not (p.inst == name and p.kind == "l")]
        else:
            trial = [replace(p, kind="vsrc", value=0.0) if p.inst == name and p.kind == "c" else p
                     for p in prims]
        try:
            system = build_mna(trial, ground, inp, alias)
            num = numeric(system)
            at = locate(system, num)
            if at is None:
                continue
            Gt, Ct, bt = num.at(num.base)
            h = _respond(Gt, Ct, bt, None, w, at)
        except (MnaError, np.linalg.LinAlgError):
            continue
        if _score(_err(h, h0), tol) <= 0.1:
            prims = trial
            done[how].append(name)
    return prims, done["open"], done["short"]


def _held(G, nodes, keep, labels=(), extra=()):
    """The nodes that cannot be eliminated at DC: those the rest of the
    circuit reaches through capacitors only. With them eliminated the
    block G_ee is singular, and its null space says which they are."""
    name = {i: n for n, i in nodes.items()}
    held = []
    for _ in range(len(nodes)):
        k = {nodes[n] for n in list(keep) + held} | set(extra)
        e = [i for i in range(G.shape[0]) if i not in k]
        if not e:
            break
        _, sv, vt = np.linalg.svd(G[np.ix_(e, e)])
        null = vt[sv <= 1e-13 * sv.max()]
        if not len(null):
            break
        weight = (np.abs(null) ** 2).sum(axis=0)
        ranked = sorted(((wt, e[j]) for j, wt in enumerate(weight) if e[j] in name), reverse=True)
        if not ranked or ranked[0][0] <= 1e-6:
            who = [labels[e[j]] for j in np.argsort(-weight)[:2] if weight[j] > 0.1 and e[j] < len(labels)]
            raise StageModelError(
                "the circuit has no DC solution with its nodes eliminated: "
                + (f"the branch of {' and '.join(who)} is left without its equation, which is what "
                   f"an output or a kept node set by a source does; take the model at a node the "
                   f"source reads" if who else
                   "a loop of voltage sources and inductors, or a cut of current sources, stands in the way"))
        held.append(name[ranked[0][1]])
    return held


def _choose(G, C, b, nodes, out, w, h0, tol, max_nodes, forced=(), labels=(), loop=None):
    """The nodes to keep: by ascending corner until within tolerance, then
    each tried without. `forced` are kept whatever the band needs. `loop`
    is (p, q, the probe's branch row) for the model of a loop: the branch
    stays in the matrix beside the kept nodes."""
    extra = [loop[2]] if loop else []

    def error(keep, upto=None):
        try:
            red = _reduce(G, C, b, [nodes[n] for n in keep] + extra)
            at = {"p": keep.index(loop[0]), "q": keep.index(loop[1]), "ib": len(keep)} if loop \
                else {"out": 0}
            return _err(_respond(*red, w[:upto], at), h0[:upto])
        except np.linalg.LinAlgError:
            return math.inf, math.inf

    corner = {n: G[i, i] / C[i, i] for n, i in nodes.items()
              if n != out and n not in forced and G[i, i] > 0 and C[i, i] > 0}
    keep = [out] + [n for n in forced if n != out]
    keep += _held(G, nodes, keep, labels, extra)
    fixed = len(keep)
    max_nodes = max(max_nodes, fixed + 1)
    e = error(keep)
    for n in sorted(corner, key=corner.get):
        if _score(e, tol) <= 1.0 or len(keep) >= max_nodes:
            break
        e2 = error(keep + [n])
        if not math.isfinite(e2[0]) and math.isfinite(e[0]):
            continue        # kept, it would leave a source or an inductor without its equation
        keep.append(n)
        e = e2
    if _score(e, tol) > 1.0:
        low = error(keep, 3)
        why = ("the model is exact at DC and is already off at the bottom of the band, which is "
               "what a testbench that closes the loop at DC through a large inductor or capacitor "
               "does: open the loop with opened= instead"
               if _score(low, tol) > 1.0 else "narrow the band with fmax, or raise max_nodes")
        raise StageModelError(
            f"no stage model of {len(keep)} nodes is within {tol[0]:g} dB and {tol[1]:g} deg "
            f"up to {w[-1] / (2 * np.pi):.3g} Hz (reached {e[0]:.3g} dB, {e[1]:.3g} deg): {why}")
    for n in list(reversed(keep[fixed:])):
        trial = [x for x in keep if x != n]
        e2 = error(trial)
        if _score(e2, tol) <= 1.0 and _score(e2, tol) <= max(1.25 * _score(e, tol), 0.25):
            keep, e = trial, e2
    return keep, e


# ---------------------------------------------------------------- elements
@dataclass
class _El:
    """One stamp of the reduced network. kind "g" or "c": a two-terminal
    element between a and b, b None for ground. kind "gm" or "cm": the
    matrix entry in row a, column b, signed; b may be IN. Stamps with one
    key carry one symbol."""
    kind: str
    a: str
    b: str | None
    value: float
    key: tuple


def _decompose(Gr, Cr, b0, b1, kept, recip=None, current=False):
    """The reduced matrices as {key: value}; `recip` freezes which pairs
    are read as two-terminal elements. With a current source as the input
    its nodes are kept, so the right-hand side is the source itself: it is
    carried under "src" keys, which are stamps and not elements."""
    vals = {}
    found = {"g": set(), "c": set()}
    n = len(kept)
    for two, one, M, bb in (("g", "gm", Gr, b0), ("c", "cm", Cr, b1)):
        # the floor is set by the typical entry: a bench's 1 F capacitor must not hide the rest
        mags = np.abs(np.concatenate([M.ravel(), [] if current else bb]))
        mags = mags[mags > 0]
        scale = float(np.median(mags)) if len(mags) else 1.0
        pairs = set()
        for i in range(n):
            for j in range(i + 1, n):
                a, c = M[i, j], M[j, i]
                if recip is not None:
                    if (i, j) in recip[two]:
                        pairs.add((i, j))
                elif a < 0 and c < 0 and min(abs(a), abs(c)) > _ZERO * scale:
                    pairs.add((i, j))
        found[two] = pairs
        # the part both sides share is the two-terminal element; what one
        # side has beyond it stays, one-way: a compensation capacitor with
        # a device's gate-drain capacitance beside it, a g_ds with its g_m
        between = {p: min(-M[p[0], p[1]], -M[p[1], p[0]]) for p in pairs}
        for (i, j), v in between.items():
            if v <= _ZERO * scale:
                between[(i, j)] = 0.0
                v = 0.0
            else:
                vals[(two, kept[i], kept[j])] = v
            for a_, b_ in ((i, j), (j, i)):
                rest = M[a_, b_] + v
                if abs(rest) > max(_ZERO * scale, 1e-9 * v):
                    vals[(one, kept[a_], kept[b_])] = rest
        for i in range(n):
            rest = M[i, i] - sum(v for p, v in between.items() if i in p)
            if abs(rest) > _ZERO * scale:
                vals[(two, kept[i], None)] = rest
            for j in range(n):
                if j != i and (min(i, j), max(i, j)) not in pairs and abs(M[i, j]) > _ZERO * scale:
                    vals[(one, kept[i], kept[j])] = M[i, j]
            if current:
                if two == "g" and bb[i] != 0:
                    vals[("src", kept[i], IN)] = -bb[i]
            elif abs(bb[i]) > _ZERO * scale:
                vals[(one, kept[i], IN)] = -bb[i]
    return vals, found


@dataclass(frozen=True)
class _Fold:
    """Node m relays a transconductance into i0; x is its image in the
    model, scaled so that its conductance is the relayed part itself."""
    m: str
    i0: str
    j0: str
    sigma: float
    pure: frozenset
    x: str


def _plan_fold(vals, m, x, gone):
    """How node m folds into a transconductance, or None when it is more
    than a relay. `gone` are the nodes already folded."""
    touching = [k for k in vals if m in k[1:]]
    outs = {k[1] for k in touching if k[0] in ("gm", "cm") and k[2] == m and k[1] != m}
    if len(outs) != 1:
        return None
    i0 = next(iter(outs))
    if i0 in gone or ("gm", i0, m) not in vals:
        return None
    ins = {}
    for k in touching:
        if k[0] in ("g", "c") and k[2] is None and k[1] == m:
            if vals[k] <= 0:
                return None
        elif k[0] in ("gm", "cm") and k[1] == m and k[2] != m:
            if k[2] in gone:
                return None
            if k[0] == "gm":
                ins[k[2]] = vals[k]
        elif k[0] in ("gm", "cm") and k[2] == m and k[1] == i0:
            pass
        else:
            return None
    if ("g", m, None) not in vals or ("c", m, None) not in vals:
        return None
    gout, gm_ = vals[("gm", i0, m)], vals[("g", m, None)]
    a = {j: gout * y / gm_ for j, y in ins.items()}
    forward = {j: v for j, v in a.items() if j != i0}
    if not forward:
        return None
    j0 = max(forward, key=lambda j: abs(forward[j]))
    pure = frozenset(j for j, v in forward.items()
                     if abs(vals.get(("gm", i0, j), 0.0)) <= _PURE * abs(v))
    return _Fold(m, i0, j0, math.copysign(1.0, a[j0]), pure, x)


@dataclass(frozen=True)
class _Through:
    """Node a passes the current of its own transconductance on into s:
    the source of a cascode. bare: the node has nothing else to ground
    that the band needs."""
    a: str
    s: str
    bare: bool


def _local_loops(vals, stages, fixed):
    """[(a, s)]: the internal node a drives s, and s answers back through
    a two-terminal conductance between them, the way forward _FORWARD
    times the way back or more. The strongest way forward first."""
    out = []
    for key, v in vals.items():
        if key[0] != "g" or key[2] is None or v <= 0:
            continue
        for a, s in ((key[1], key[2]), (key[2], key[1])):
            if a in stages or a in fixed:
                continue
            forward = abs(vals.get(("gm", s, a), 0.0)) + v
            if forward >= _FORWARD * v:
                out.append((forward / v, a, s))
    return [(a, s) for _, a, s in sorted(out, reverse=True)]


def _passing(vals, kept, stages, selfgm, folded, targets):
    """[(a, s)]: the internal node a sends at least _DIODE of its
    conductance to ground on into s as a non-inverting transconductance,
    and a device's transconductance controlled by the node itself is at
    least that share of it: the source of a cascode."""
    out = []
    for a in kept:
        if a in stages or a in folded or a in targets:
            continue
        own = vals.get(("g", a, None), 0.0)
        if selfgm.get(a, 0.0) < _DIODE * own:
            continue
        best = None
        for key, v in vals.items():
            if key[0] != "gm" or key[2] != a or key[1] in (a, IN) or key[1] in folded:
                continue
            g = -v
            if g > 0 and own - g >= -1e-6 * g and g >= _DIODE * own and (best is None or g > best[0]):
                best = (g, key[1])
        if best:
            out.append((a, best[1]))
    return out


def _elements(vals, folds=(), through=()):
    """The stamps of the model: the folds applied in order, the currents
    passed through a node, then the rest as they are."""
    vals = dict(vals)
    els = []
    for f in folds:
        m, i0 = f.m, f.i0
        gout = vals.pop(("gm", i0, m), 0.0)
        gm_ = vals.pop(("g", m, None), 0.0)
        cm_ = vals.pop(("c", m, None), 0.0)
        cout = vals.pop(("cm", i0, m), 0.0)
        ins = {k[2]: vals.pop(k) for k in [k for k in vals if k[0] == "gm" and k[1] == m]}
        cins = {k[2]: vals.pop(k) for k in [k for k in vals if k[0] == "cm" and k[1] == m]}
        if not gm_ or not gout:
            continue
        xkey = ("gm", i0, f.j0) if f.j0 in f.pure else ("gx", m)
        amp = abs(gout * ins.get(f.j0, 0.0) / gm_)
        for j, y in ins.items():
            a = gout * y / gm_
            if j == i0:
                vals[("g", i0, None)] = vals.get(("g", i0, None), 0.0) - a
                key = ("gx", m, j)
            elif j in f.pure:
                vals.pop(("gm", i0, j), None)
                key = ("gm", i0, j)
            else:
                vals[("gm", i0, j)] = vals.get(("gm", i0, j), 0.0) - a
                key = xkey if j == f.j0 else ("gx", m, j)
            els.append(_El("gm", f.x, j, -f.sigma * a, key))
            if j == i0 or j not in f.pure:
                els.append(_El("gm", i0, j, a, key))
        els.append(_El("g", f.x, None, amp, xkey))
        if cm_:
            els.append(_El("c", f.x, None, amp * cm_ / gm_, ("cx", m)))
        els.append(_El("gm", i0, f.x, -f.sigma * amp, xkey))
        if cout:
            els.append(_El("cm", i0, f.x, -f.sigma * amp * cout / gout, ("cxo", m)))
        for j, yc in cins.items():
            els.append(_El("cm", f.x, j, -f.sigma * gout * yc / gm_, ("cxi", m, j)))
    for t in through:
        g = -vals.get(("gm", t.s, t.a), 0.0)
        if g <= 0:
            continue
        del vals[("gm", t.s, t.a)]
        rest = vals.pop(("g", t.a, None), 0.0) - g
        key = ("gt", t.s, t.a)
        els.append(_El("gm", t.s, t.a, -g, key))     # the current enters s
        els.append(_El("gm", t.a, t.a, g, key))      # and it is taken from a
        if not t.bare and rest != 0:
            vals[("g", t.a, None)] = rest
    for key, v in vals.items():
        kind, a, b = key
        if kind == "src":
            els.append(_El("gm", a, b, v, key))
        elif kind in ("g", "c") and b is None and v < 0:
            els.append(_El("gm" if kind == "g" else "cm", a, a, v, (kind + "n", a, a)))
        elif v != 0:
            els.append(_El(kind, a, b, v, key))
    return els


def _model_nodes(kept, folds):
    gone = {f.m for f in folds}
    return [n for n in kept if n not in gone] + [f.x for f in folds]


def _stamp(els, nodes):
    idx = {n: i for i, n in enumerate(nodes)}
    n = len(nodes)
    G, C = np.zeros((n, n)), np.zeros((n, n))
    b0, b1 = np.zeros(n), np.zeros(n)
    for e in els:
        M, bb = (G, b0) if e.kind in ("g", "gm") else (C, b1)
        i = idx[e.a]
        if e.kind in ("g", "c"):
            M[i, i] += e.value
            if e.b is not None:
                j = idx[e.b]
                M[j, j] += e.value
                M[i, j] -= e.value
                M[j, i] -= e.value
        elif e.b == IN:
            bb[i] -= e.value
        else:
            M[i, idx[e.b]] += e.value
    return G, C, b0, b1


def _model_error(els, nodes, out, w, h0, loop=None):
    """The model's response against the full circuit's. For a loop the
    probe is put back between its two nodes, as it is in the circuit."""
    try:
        G, C, b0, b1 = _stamp(els, nodes)
        if loop is None:
            return _err(_solve(G, C, b0, b1, w, nodes.index(out)), h0)
        n = len(nodes)
        ip, iq = nodes.index(loop[0]), nodes.index(loop[1])
        Ga, Ca = np.zeros((n + 1, n + 1)), np.zeros((n + 1, n + 1))
        Ga[:n, :n], Ca[:n, :n] = G, C
        Ga[ip, n] = Ga[n, ip] = 1.0
        Ga[iq, n] = Ga[n, iq] = -1.0
        return _err(_tian(Ga, Ca, w, ip, iq, n), h0)
    except np.linalg.LinAlgError:
        return math.inf, math.inf


def _prune(vals, kept, out, w, h0, tol, limit, loop=None):
    """Drop what the band does not need, the smallest first. `limit` is
    the error the model may reach, as a share of the tolerance: the
    elimination has used part of it, and pruning may add _PRUNE. At 1 the
    model is the fewest elements the band needs, which is what a paper's
    model is; a smaller share keeps the small delays as well."""
    scale = max((abs(v) for k, v in vals.items() if k[0] in ("g", "gm")), default=1.0)
    wref = w[-1]

    def rank(item):
        k, v = item
        return abs(v) / scale if k[0] in ("g", "gm") else abs(v) * wref / scale

    vals = dict(vals)
    for key, _ in sorted(vals.items(), key=rank):
        if key[0] == "src":
            continue
        trial = {k: v for k, v in vals.items() if k != key}
        els = _elements(trial)
        if _score(_model_error(els, kept, out, w, h0, loop), tol) > limit:
            continue
        # the elimination is exact at DC and the gain is read as a product
        # of stage gains: pruning may not move it
        if key[0] in ("g", "gm") and _model_error(els, kept, out, w[:1], h0[:1], loop)[0] > _DC_DB:
            continue
        vals = trial
    return vals


# ---------------------------------------------------------------- reading
def _diodes(system, prims, alias, kept, orig=None):
    """The kept nodes whose own conductance is mostly a transconductance
    controlled by the node itself: a diode-connected device, the source of
    a cascode. Such a node relays a current; it is not a stage, whatever
    the ratio of the mirror."""
    from .marginledger import _collect_stamps

    stamps, vals, _ = _collect_stamps(system, prims, alias)
    out, selfgm = set(), {}
    for n in kept:
        i = system.node_index[(orig or {}).get(n, n)]
        total = own = 0.0
        for name, sts in stamps.items():
            for kind, a, b, _inst in sts:
                if kind not in ("g", "r", "vccs"):
                    continue
                x = (1.0 / vals[name] if kind == "r" else vals[name]) * a[i] * b[i]
                total += x
                if kind == "vccs":
                    own += x
        selfgm[n] = own
        if total > 0 and own >= _DIODE * total:
            out.add(n)
    return out, selfgm


def _stages(vals, kept, out, diodes=()):
    """The kept nodes with a voltage gain into them, and the output. The
    gain is the transconductance into the node times the resistance the
    node sees through the resistors of the model, so that a node behind a
    series resistor is judged by what is behind it. A diode's node is not
    a stage."""
    idx = {n: i for i, n in enumerate(kept)}
    P = np.zeros((len(kept), len(kept)))
    for k, v in vals.items():
        if k[0] == "g":
            i = idx[k[1]]
            P[i, i] += v
            if k[2] is not None:
                j = idx[k[2]]
                P[j, j] += v
                P[i, j] -= v
                P[j, i] -= v
    try:
        seen = np.diag(np.linalg.inv(P + 1e-9 * (np.abs(np.diag(P)).max() or 1.0) * np.eye(len(kept))))
    except np.linalg.LinAlgError:
        seen = np.array([1.0 / P[i, i] if P[i, i] > 0 else math.inf for i in range(len(kept))])
    stages = []
    for n in kept:
        gin = sum(abs(v) for k, v in vals.items() if k[0] == "gm" and k[1] == n and k[2] != n)
        if n == out or (n not in diodes and gin > 0 and gin * abs(seen[idx[n]]) >= _STAGE_GAIN):
            stages.append(n)
    return stages


def _depths(edges, stages, dominant=_DOMINANT, start=IN):
    """The number of stages on the longest path from the input to each
    node, along the dominant transconductances and those from the input.
    `start` is where the signal enters: the input, or for a loop the
    probe's n side."""
    succ = {}
    for i in {i for i, _ in edges}:
        top = max(abs(v) for (a, _), v in edges.items() if a == i)
        for (a, j), v in edges.items():
            if a == i and (j == start or abs(v) >= dominant * top):
                succ.setdefault(j, []).append(i)
    best = {}

    def walk(node, depth, seen):
        for i in succ.get(node, ()):
            if i in seen:
                continue
            d = depth + (1 if i in stages else 0)
            if d > best.get(i, -1):
                best[i] = d
            walk(i, d, seen | {i})

    walk(start, 0, frozenset({start}))
    return best


def _letters():
    for c in "abcdefghjkmnpqrtuvwyz":
        yield c
    i = 1
    while True:
        yield f"n{i}"
        i += 1


def _monomial(powers) -> str:
    up = "*".join(n if p == 1 else f"{n}**{p}" for n, p in powers if p > 0) or "1"
    dn = [n if p == -1 else f"{n}**{-p}" for n, p in powers if p < 0]
    return up + ("/" + (dn[0] if len(dn) == 1 else "(" + "*".join(dn) + ")") if dn else "")


_UNIT = "UNIT_"


def _read_formula(value, sens, pvals, stamps, reactive, hess):
    """An element's formula in device parameters, read from its first and
    second logarithmic derivatives by analysis.reconstruct: sums of
    products, a series combination, a factor (1 + ratio). That reader
    balances a dimensionless quantity, so the element is divided by a unit
    of its own kind, which is taken out of the text again."""
    from .reconstruct import reconstruct

    names = [n for n, s in sorted(sens.items(), key=lambda x: -abs(x[1])) if abs(s) >= _READ]
    if not 2 <= len(names) <= _HESSIAN:
        return None
    H = hess(names)
    if H is None:
        return None
    g = {n: sens[n] for n in names}
    g[_UNIT] = -1.0
    for n in names + [_UNIT]:
        H[n, _UNIT] = H[_UNIT, n] = 0.0
    vals = {n: pvals[n] for n in names}
    vals[_UNIT] = 1.0
    st = {n: stamps[n] for n in names if n in stamps}
    st[_UNIT] = [("c" if reactive else "g", None, None, _UNIT)]
    try:
        rec = reconstruct(g, H, vals, st, value, two_pi=False, floor=_READ, lump=True)
    except Exception:                      # noqa: BLE001  a reading, never a failure
        return None
    if rec.verdict != "formula" or not rec.value or abs(rec.value / value - 1) > 0.05 \
            or rec.residue or _UNIT not in rec.text:
        return None
    txt = rec.text
    for old, new in ((f"/({_UNIT})", ""), (f"{_UNIT}*", ""), (f"*{_UNIT}", ""), (f"/{_UNIT}", "")):
        txt = txt.replace(old, new)
    if _UNIT in txt:
        return None
    txt = re.sub(r"\(\(([^()]*)\)\)", r"(\1)", txt).replace("^", "**")
    if re.fullmatch(r"\([^()]*\)", txt):
        txt = txt[1:-1]
    return ("= " if abs(rec.value / value - 1) <= 0.02 else "~ ") + txt


def _made_of(value, sens, pvals, reciprocal, hess=None):
    """What an element is made of, from its logarithmic sensitivities:
    one parameter, a sum, a product, what `hess` reads from the second
    derivatives, or the list of what moves it."""
    movers = sorted(((s, n) for n, s in sens.items() if abs(s) >= _MOVER), key=lambda t: -abs(t[0]))
    if not movers:
        return "", ()
    shown = tuple((n, round(s, 2)) for s, n in movers[:6])

    def term(n, s):
        v = pvals[n]
        if s < 0 and n in reciprocal:
            return 1.0 / v, f"1/{n}"
        return math.copysign(abs(v), s), n

    parts = [term(n, s) for s, n in movers]
    total = sum(t for t, _ in parts)
    if all(abs(s - t / value) <= 0.04 for (s, _), (t, _) in zip(movers, parts)) \
            and abs(total / value - 1) <= 0.06:
        txt = parts[0][1] if parts[0][0] > 0 else "-" + parts[0][1]
        for v, name in parts[1:]:
            txt += (" + " if v > 0 else " - ") + name
        return ("= " if abs(total / value - 1) <= 0.02 else "~ ") + txt, shown
    powers = [(n, round(s)) for s, n in movers]
    if all(p != 0 and abs(p) <= 2 and abs(s - p) <= 0.08 for (s, _), (_, p) in zip(movers, powers)):
        prod = math.prod(pvals[n] ** p for n, p in powers)
        ratio = value / prod
        const = next((c for c in (1.0, 0.5, 2.0, 0.25, 4.0) if abs(ratio / c - 1) <= 0.05), None)
        if const is not None:
            txt = _monomial(powers)
            if const != 1.0:
                txt = f"{const:g}*{txt}" if const > 1 else f"({txt})/{1 / const:g}"
            return "= " + txt, shown
    if hess is not None:
        got = hess()
        if got:
            return got, shown
    return "follows " + ", ".join(f"{n} ({s:+.2f})" for s, n in movers[:5]), shown


# ---------------------------------------------------------------- the model
@dataclass
class StageElement:
    name: str
    kind: str                 # "r", "c", "gm", "cm", "g"
    value: float              # the symbol's value: ohms for "r"
    role: str
    made_of: str = ""         # in device parameters; for "r", of 1/name
    movers: tuple = ()        # (parameter, sensitivity), the largest first

    @property
    def unit(self) -> str:
        return {"r": "Ω", "c": "F", "cm": "F"}.get(self.kind, "S")

    def describe(self) -> str:
        from ..units import eng

        lhs = f"1/{self.name} " if self.kind == "r" and self.made_of else ""
        made = f"   {lhs}{self.made_of}" if self.made_of else ""
        return f"{self.name} = {eng(self.value, self.unit)}   {self.role}{made}"


@dataclass
class StageModel:
    """The stage-level model of one transfer function, or of one loop.
    `analyzer` is the model as a circuit: tf(), loop_gain() and the
    designer form apply to it as to any other."""
    inp: str
    out: str
    analyzer: object
    elements: list
    stages: list                       # [(number, node)]
    internal: list                     # [(letter, node)]
    folded: list                       # [(node, into which element)]
    kept: list
    n_nodes: int
    fmax: float
    unity: float | None
    error: tuple                       # (dB, deg) against the full circuit
    notes: list = field(default_factory=list)
    loop: bool = False                 # the model of a loop: inp is its probe
    _plan: dict = field(default_factory=dict, repr=False)

    def tf(self, keep=ALL, **kw):
        """The model's transfer function, every element a symbol by default."""
        if self.loop:
            raise StageModelError("this is the model of a loop: its function is loop_gain()")
        return self.analyzer.tf(self.inp, self.out, keep, **kw)

    def loop_gain(self, keep=ALL, **kw):
        """The loop gain at the probe, on the model: Tian's, as
        Analyzer.loop_gain() gives it on the circuit."""
        if not self.loop:
            raise StageModelError("this is the model of a transfer function: see tf()")
        return self.analyzer.loop_gain(self.inp, keep, **kw)

    def function(self, keep=ALL, **kw):
        """What the model is of: loop_gain() for a loop, tf() otherwise."""
        return self.loop_gain(keep, **kw) if self.loop else self.tf(keep, **kw)

    def template_form(self, **kw):
        from .template import template_form

        return template_form(self.function(), **kw)

    def rename(self, names: dict) -> "StageModel":
        """The same model with some elements renamed, {present name: new name}."""
        unknown = sorted(set(names) - {e.name for e in self.elements})
        if unknown:
            raise StageModelError(f"rename(): no element named {', '.join(unknown)}")
        plan = dict(self._plan)
        plan["names"] = {k: names.get(n, n) for k, n in plan["names"].items()}
        return _assemble(plan)

    def describe(self) -> str:
        from ..units import eng

        band = f"up to {eng(self.fmax, 'Hz')}"
        if self.unity:
            band += f", {self.fmax / self.unity:.3g} times the unity-gain frequency {eng(self.unity, 'Hz')}"
        what = (f"the loop at {self.inp}, from {self._plan['loop'][1]} round to {self.out}" if self.loop
                else f"{self.inp} -> {self.out}")
        lines = [f"stage model of {what}: {len(self.kept)} of {self.n_nodes} nodes, "
                 f"within {self.error[0]:.2g} dB and {self.error[1]:.2g} deg of the full circuit {band}"]
        where = [f"stage {k} at {n}" for k, n in self.stages]
        where += [f"node {k} at {n}" for k, n in self.internal]
        where += [f"{n} folded into {name}" for n, name in self.folded]
        lines.append("  " + ", ".join(where))
        width = max(len(e.name) for e in self.elements)
        for e in self.elements:
            name, rest = e.describe().split(" = ", 1)
            lines.append(f"  {name:<{width}} = {rest}")
        lines += ["  " + n for n in self.notes]
        return "\n".join(lines)


def _where(n, tags, stages):
    if n == IN or tags.get(n) == "i":
        return "the input"
    return f"stage {tags[n]}" if n in stages else f"node {tags[n]}"


def _auto_names(els, tags, main, folds):
    """{key: name} for every symbol of the model."""
    q = {f.m: i for i, f in enumerate(folds, 1)}
    names = {}
    for e in els:
        key = e.key
        if key in names or key[0] == "src":
            continue
        kind = key[0]
        if kind in ("g", "c"):
            head = ("Ro", "R") if kind == "g" else ("Co", "C")
            names[key] = head[0] + tags[key[1]] if key[2] is None \
                else head[1] + "".join(sorted((tags[key[1]], tags[key[2]])))
        elif kind in ("gn", "cn"):
            names[key] = ("Gn" if kind == "gn" else "Cn") + tags[key[1]]
        elif kind in ("gm", "cm", "gt"):
            head = "Cm" if kind == "cm" else "Gm"
            names[key] = head + tags[key[1]] + ("" if main.get(key[1]) == key[2] else tags[key[2]])
        elif kind == "gx":
            names[key] = f"Gx{q[key[1]]}" + (tags[key[2]] if len(key) > 2 else "")
        elif kind == "cx":
            names[key] = f"Cx{q[key[1]]}"
        elif kind == "cxo":
            names[key] = f"Cxo{q[key[1]]}"
        else:
            names[key] = f"Cxi{q[key[1]]}{tags[key[2]]}"
    return names


def _roles(els, tags, stages, folds, names):
    fold_of = {f.m: f for f in folds}
    roles = {}
    for e in els:
        key = e.key
        if key in roles or key[0] == "src":
            continue
        kind = key[0]
        if kind in ("g", "c"):
            roles[key] = f"{_where(key[1], tags, stages)} to ground" if key[2] is None else \
                f"between {_where(key[1], tags, stages)} and {_where(key[2], tags, stages)}"
        elif kind in ("gn", "cn"):
            roles[key] = f"{_where(key[1], tags, stages)} to ground, negative"
        elif kind == "gt":
            roles[key] = f"through {_where(key[2], tags, stages)} into {_where(key[1], tags, stages)}"
        elif kind in ("gm", "cm"):
            sign = e.value if (e.a, e.b) == (key[1], key[2]) else next(
                (x.value for x in els if x.key == key and (x.a, x.b) == (key[1], key[2])), None)
            relay = next((f for f in folds if f.i0 == key[1] and key[2] in f.pure), None)
            if sign is None and relay is not None:
                x = next(x for x in els if x.key == key and x.a == relay.x and x.b == key[2])
                sign = -relay.sigma * x.value
            what = "" if kind == "gm" else "delay, "
            roles[key] = (f"{what}into {_where(key[1], tags, stages)} from {_where(key[2], tags, stages)}"
                          + (", inverting" if sign is not None and sign > 0 else "")
                          + (f", through {relay.m}" if relay is not None else ""))
        else:
            f = fold_of[key[1]]
            target = names.get(("gm", f.i0, f.j0), "the transconductance")
            roles[key] = {
                "gx": (f"the part of {target} through {f.m}" if len(key) == 2 else
                       f"the part through {f.m} from {_where(key[2], tags, stages) if len(key) > 2 else ''}"),
                "cx": f"the capacitance of {f.m}, scaled: its pole is at "
                      f"{names.get(('gm', f.i0, f.j0) if f.j0 in f.pure else ('gx', f.m), '?')}/{names[key]}",
                "cxo": f"delay out of {f.m}",
                "cxi": f"delay into {f.m}",
            }[kind]
    return roles


def _build(plan):
    """The model's circuit: an Analyzer on the named elements."""
    from ..adapters.cin import FlatCircuit, FlatDevice
    from ..analyzer import Analyzer

    els, names, gnd, inp = plan["els"], plan["names"], plan["ground"], plan["inp"]
    nodes = plan["nodes"]
    node_in = "in"
    while node_in in nodes:
        node_in += "_"
    shared = {}
    for e in els:
        shared[e.key] = shared.get(e.key, 0) + 1

    def net(n):
        return node_in if n == IN else (gnd if n is None else n)

    if plan.get("loop"):
        a, b = plan["loop"]                 # the probe, back between its two nodes
        devices = [FlatDevice(inp, inp, "vsource", {"p": a, "n": b})]
    elif plan.get("source"):
        a, b = plan["source"]
        devices = [FlatDevice(inp, inp, "isource", {"p": a, "n": b})]
    else:
        devices = [FlatDevice(inp, inp, "vsource", {"p": node_in, "n": gnd})]
    extra = []
    for e in els:
        if e.key[0] == "src":
            continue
        name = names[e.key]
        v = float(abs(e.value))
        one = shared[e.key] == 1
        if e.kind == "g" and one:
            devices.append(FlatDevice(name, name, "resistor", {"p": net(e.a), "n": net(e.b)},
                                      {"r": 1.0 / v}))
        elif e.kind == "g":
            extra.append(Primitive(name, "", "g", (net(e.a), net(e.b)), v))
        elif e.kind == "c":
            devices.append(FlatDevice(name, name, "capacitor", {"p": net(e.a), "n": net(e.b)},
                                      {"c": v}))
        else:
            out = (net(e.a), gnd) if e.value > 0 else (gnd, net(e.a))
            if e.kind == "gm" and one:
                devices.append(FlatDevice(name, name, "vccs", {
                    "p": out[0], "n": out[1], "cp": net(e.b), "cn": gnd}, {"gm": v}))
            else:
                extra.append(Primitive(name, "", "vccs" if e.kind == "gm" else "cx",
                                       (out[0], out[1], net(e.b), gnd), v))
    flat = FlatCircuit(tuple(devices), frozenset(nodes) | {node_in, gnd}, (gnd,))
    an = Analyzer(flat)
    an.primitives = list(an.primitives) + extra
    return an


def _assemble(plan):
    els, names = plan["els"], plan["names"]
    seen = {}
    for key, n in names.items():
        if n in seen:
            raise StageModelError(f"two elements would be named {n}")
        seen[n] = key
    shared = {}
    for e in els:
        shared[e.key] = shared.get(e.key, 0) + 1
    elements, done = [], set()
    for e in els:
        if e.key in done or e.key[0] == "src":
            continue
        done.add(e.key)
        kind = e.kind
        v = float(abs(e.value))
        if kind == "g" and shared[e.key] == 1:
            kind, v = "r", 1.0 / v
        made, movers = plan["made"].get(e.key, ("", ()))
        if made in (f"= {names[e.key]}", f"= 1/{names[e.key]}"):
            made = ""
        elements.append(StageElement(names[e.key], kind, v, plan["roles"][e.key], made, movers))
    order = {"gm": 0, "r": 1, "c": 2, "g": 3, "cm": 4}
    elements.sort(key=lambda x: (order[x.kind], x.name))
    folded = [(f.m, names[("gm", f.i0, f.j0)] if ("gm", f.i0, f.j0) in names else names[("gx", f.m)])
              for f in plan["folds"]]
    return StageModel(
        inp=plan["inp"], out=plan["out"], analyzer=_build(plan), elements=elements,
        stages=plan["stages"], internal=plan["internal"], folded=folded, kept=plan["kept"],
        n_nodes=plan["n_nodes"], fmax=plan["fmax"], unity=plan["unity"], error=plan["error"],
        notes=list(plan["notes"]), loop=bool(plan.get("loop")), _plan=plan)


def stage_model(analyzer, inp: str, out=None, *, opened=None,
                fmax: float | None = None, tol_db: float = 1.0, tol_deg: float = 5.0,
                max_nodes: int = 8, fold: bool = True, names: dict | None = None,
                nodes=(), cut: bool = False, loop: bool = False, pairs=(),
                local: bool = True) -> StageModel:
    """The stage-level model of tf(inp, out): see the module text.

    out may be a pair of nodes, (p, n): the output is then v(p) - v(n)
    and the circuit is read in its differential mode. The pairs of its
    mirror symmetry are found from that one, each is replaced by its
    difference "p-n" and its mean "p+n", and the model that comes out is
    the differential half circuit, with one side's elements, while the
    transfer function is the differential one. A node that a unity-gain
    source sets to the difference of two others, a differential probe, is
    read as that pair. pairs adds pairs that the search does not find.

    With loop=True, inp is a 0 V source in a feedback wire, the probe of
    loop_gain(), and the model is that of the loop: the probe and its two
    nodes are kept, everything else is eliminated as for a transfer
    function, and the response held within tolerance is Tian's loop gain,
    with the loading across the probe in it. model.loop_gain() is then the
    loop gain in stage symbols. The stages are numbered from the probe's n
    side round to its p side.

    inp is a voltage source, or a current source, whose node is then kept
    and the model is that of a transimpedance. With cut=True, inp is a 0 V
    source in a feedback wire: the wire is cut there, the source drives
    its n side and the output is its p side unless given, so the model is
    that of the loop, v(p)/v(n), which is what loop_gain() returns. A
    plain cut does not carry the loading across it, which a probe at a
    gate does not have; loop_gain() is the exact loop gain to compare with.

    fmax: the top of the band in Hz; by default three times the unity-gain
    frequency, or ten times the -3 dB frequency where the gain is below one.
    tol_db, tol_deg: how far the model's response may be from the full
    circuit's over the band. max_nodes: the most nodes a model may keep.
    fold: fold relay nodes into their transconductance. local: take the
    local loops out of the gain, a cascode's node read as passing its
    current through and the way back to it taken into the resistance of
    the node it drives; False leaves the network as eliminated. names: {name the
    model would give: name wanted}. nodes: nodes to keep whatever the band
    needs; a node without capacitance is otherwise eliminated, exactly,
    which on an ideal hand model merges a stage into the next. opened: as
    for tf()."""
    from ..engine.mna import build_mna
    from .marginledger import _collect_stamps

    gnd = set(analyzer.flat.ground)
    alias = dict(analyzer._alias)
    if loop and cut:
        raise StageModelError("loop and cut are two models of a loop: ask for one")
    if cut:
        probe = next((p for p in analyzer.primitives if p.inst == inp and p.kind == "vsrc"), None)
        if probe is None:
            raise StageModelError(f"cut: {inp!r} is not a voltage source of this circuit")
        hold = dict(opened) if isinstance(opened, dict) else \
            {n: None for n in ([opened] if isinstance(opened, str) else (opened or []))}
        hold.setdefault(inp, None)
        analyzer._guard_lumped_input(inp)
        prims = analyzer._open(hold, None)
        system = build_mna(prims, analyzer.flat.ground, inp, alias)
        out = out or probe.nodes[0]
    else:
        system = analyzer.system(inp, opened)
        prims = analyzer._open(opened, inp) if opened else analyzer.primitives
    source = next((p for p in prims if p.inst == inp), None)
    if source is None or source.kind not in ("vsrc", "isrc"):
        raise StageModelError(f"a stage model needs a voltage or current source as its input; {inp!r} is not one")
    current = source.kind == "isrc"
    if loop and source.kind != "vsrc":
        raise StageModelError(f"loop: {inp!r} is not a 0 V source in a wire")
    num = _Numeric(system)
    seed = None
    if isinstance(out, (tuple, list)):
        if len(out) != 2:
            raise StageModelError("a differential output is a pair of nodes, (p, n)")
        seed = (out[0], out[1])
    elif out is not None and out in num.nodes:
        seed = _read_by(prims, out, gnd)
    found = [tuple(x) for x in pairs]
    if (seed or found) and (loop or cut):
        raise StageModelError("a differential loop needs both of its wires cut: not modelled yet")
    for a in [n for pair in found + ([seed] if seed else []) for n in pair]:
        if a not in num.nodes:
            raise StageModelError(f"{a!r} is not a node of this circuit")
    notes = []
    if seed:
        G0, C0, _ = num.at(num.base)
        have = {n for pair in found for n in pair}
        found += [pair for pair in _mirror(G0, C0, num.nodes, seed) if not have & set(pair)]
        out = f"{seed[0]}-{seed[1]}"
    if found:
        notes.append("differential mode: a-b is v(a) - v(b), a+b their mean, and the elements are "
                     "one side's; paired: " + ", ".join(f"{a}/{b}" for a, b in found))

    def numeric(system_):
        plain = _Numeric(system_)
        return _Paired(plain, found) if found else plain

    if found:
        twins = _twins(prims, found, alias)
        if twins:                          # one symbol for the two sides of a matched device
            alias.update(twins)
            system = build_mna(prims, analyzer.flat.ground, inp, alias)
        num = numeric(system)
    ends = None
    if loop:
        from .loopgain import _probe_nodes

        try:
            pi_, qi_ = _probe_nodes(system, inp)
        except MnaError as ex:
            raise StageModelError(str(ex)) from None
        ends = (system.unknowns[pi_], system.unknowns[qi_])
        out = ends[0]

    def locate(system_, num_):
        """Where the response is read in a system: None when it cannot be."""
        if ends is None:
            return {"out": num_.nodes[out]} if out in num_.nodes else None
        if ends[0] not in num_.nodes or ends[1] not in num_.nodes:
            return None
        return {"p": num_.nodes[ends[0]], "q": num_.nodes[ends[1]], "ib": system_.branch_index[inp]}

    if out is None or out not in num.nodes:
        raise StageModelError(f"{out!r} is not a node of this circuit")
    G, C, b = num.at(num.base)
    at = locate(system, num)
    unity, f3 = _band(G, C, b, at)
    if current:
        unity = None                       # ohms have no unity gain
    if fmax is None:
        if unity:
            fmax = _BAND * unity
        elif f3:
            fmax = _BAND_3DB * f3
            notes.append(f"the band is {_BAND_3DB:g} times the -3 dB frequency: "
                         + ("the input is a current" if current else "the gain is below one"))
        else:
            raise StageModelError(
                "the response has no unity-gain frequency and is not a low-pass one from "
                "its low-frequency value: give fmax")
    # from well inside the flat part below the first corner, where the
    # model is exact anyway, to the top of the band
    low = min(f3 / 1e3 if f3 else fmax / 1e6, fmax / 1e3)
    w = 2 * np.pi * np.logspace(math.log10(low), math.log10(fmax), 181)
    tol = (tol_db, tol_deg)
    try:
        h0 = _respond(G, C, b, None, w, at)
    except np.linalg.LinAlgError as ex:
        raise StageModelError(f"the circuit has no response on the band: {ex}") from None
    prims, chokes, blocks = _bench(prims, analyzer.flat.ground, inp, alias, locate,
                                   G, w, h0, tol, numeric)
    if chokes or blocks:
        # the model is of the circuit the band sees; the error stays against the whole one
        system = build_mna(prims, analyzer.flat.ground, inp, alias)
        num = numeric(system)
        G, C, b = num.at(num.base)
        notes.append("for signals, " + " and ".join(x for x in (
            ("open: " + ", ".join(chokes)) if chokes else "",
            ("a short: " + ", ".join(blocks)) if blocks else "") if x))
    nodes = [nodes] if isinstance(nodes, str) else list(nodes)
    unknown = sorted(set(nodes) - set(num.nodes))
    if unknown:
        raise StageModelError(f"nodes: not a node of this circuit: {', '.join(unknown)}")
    if current:                            # the source's own nodes stay: it is rebuilt on them
        nodes += [n for n in source.nodes if n not in gnd and n not in nodes]
    probe_at = None
    if ends:                               # the probe's other node stays, and its branch
        nodes += [ends[1]] if ends[1] not in nodes else []
        probe_at = (ends[0], ends[1], system.branch_index[inp])
    kept, e_kept = _choose(G, C, b, num.nodes, out, w, h0, tol, max(max_nodes, len(nodes) + 1),
                           forced=nodes, labels=system.unknowns, loop=probe_at)
    idx = [num.nodes[n] for n in kept] + ([probe_at[2]] if ends else [])
    nk = len(kept)

    def nodal(red):
        """The node block of a reduction; for a loop there is no source,
        and the probe's row and column are the incidence it had."""
        if not ends:
            return red
        return red[0][:nk, :nk], red[1][:nk, :nk], np.zeros(nk), np.zeros(nk)

    if found:
        red = _reduce(G, C, b, idx)
        differences = {n for n in num.orig if "-" in n and num.nodes[n] == num.num.nodes.get(num.orig[n])}
        renamed = num.turn(_to_turn(red[0], red[1], kept, out, differences))
        if renamed:
            kept = [renamed.get(n, n) for n in kept]
            G, C, b = num.at(num.base)
    red = nodal(_reduce(G, C, b, idx))
    at_index = {v: k for k, v in num.nodes.items()}
    try:
        origins = _delay_origins(G, C, b, idx, kept, at_index)
    except (np.linalg.LinAlgError, KeyError):       # a name only, never a failure
        origins = {}
    raw, recip = _decompose(*red, kept, current=current)
    limit = min(1.0, _score(e_kept, tol) + _PRUNE)
    vals = _prune(raw, kept, out, w, h0, tol, limit, ends)
    diodes, selfgm = _diodes(system, prims, alias, kept, getattr(num, "orig", None))

    def staged(v):
        return [n for n in _stages(v, kept, out, diodes) if not ends or n != ends[1]]

    stages = staged(vals)
    lumps = []                             # the ways back taken out: (a, s) by index
    if local:
        for a, s in _local_loops(vals, set(stages), {out} | set(ends or ())):
            trial = lumps + [(kept.index(a), kept.index(s))]
            raw2, recip2 = _decompose(*_one_way(red, trial), kept, current=current)
            vals2 = _prune(raw2, kept, out, w, h0, tol, limit, ends)
            if len(vals2) < len(vals) and _score(
                    _model_error(_elements(vals2), kept, out, w, h0, ends), tol) <= 1.0:
                lumps, recip, vals = trial, recip2, vals2
        if lumps:
            stages = staged(vals)
    live = set(vals)
    start = ends[1] if ends else IN
    folds = []
    if fold:
        gone, pinned = set(), set(stages) | ({ends[1]} if ends else set())
        for m in [n for n in kept if n not in stages]:
            if m in pinned:
                continue
            plan = _plan_fold(vals, m, f"{m}~", gone)
            if plan is None:
                continue
            trial = folds + [plan]
            if _score(_model_error(_elements(vals, trial), _model_nodes(kept, trial), out, w, h0,
                                   ends), tol) <= 1.0:
                folds = trial
                gone.add(m)
                pinned |= {plan.i0} | {key[2] for key in vals if key[0] in ("gm", "cm")
                                       and key[1] == m}
    through = []
    if local:
        nodes = _model_nodes(kept, folds)
        for a, s in _passing(vals, kept, set(stages), selfgm, {f.m for f in folds},
                             {f.i0 for f in folds}):
            beside = ("g", a, s) in vals or ("g", s, a) in vals
            if ends and a in ends and not beside:
                continue                   # the probe joins this node's conductance to the other side's
            one = _Through(a, s, True)
            if vals[("g", a, None)] + vals[("gm", s, a)] > _ZERO * abs(vals[("gm", s, a)]):
                trial = _elements(vals, folds, through + [one])
                if _score(_model_error(trial, nodes, out, w, h0, ends), tol) > 1.0 or \
                        _model_error(trial, nodes, out, w[:1], h0[:1], ends)[0] > _DC_DB:
                    # what else the node has to ground is needed: the reading
                    # is worth it only beside the device's output conductance
                    if not beside:
                        continue
                    one = _Through(a, s, False)
            through.append(one)
    els = _elements(vals, folds, through)
    nodes = _model_nodes(kept, folds)
    error = _model_error(els, nodes, out, w, h0, ends)
    if _score(error, tol) > 1.0 + 1e-6:
        raise StageModelError(
            f"the elements read from the eliminated circuit are {error[0]:.3g} dB and "
            f"{error[1]:.3g} deg from the full circuit, outside the tolerance: no model is given")

    # the signal path, on the model's own transconductances
    edges = {}
    for e in els:
        if e.kind == "gm" and e.key[0] in ("gm", "gt", "src") and e.a != e.b:
            edges[(e.key[1], e.key[2])] = max(abs(e.value), abs(edges.get((e.key[1], e.key[2]), 0.0)))
    relays = {f.m for f in folds}
    depth = _depths(edges, set(stages), start=start)
    if any(n not in depth for n in stages):
        depth = _depths(edges, set(stages), 0.0, start)
    stages.sort(key=lambda n: (depth.get(n, len(kept) + 1), n == out, n))
    tags = {IN: "i", start: "i"}
    for i, n in enumerate(stages, 1):
        tags[n] = str(i)
    letters = _letters()
    internal = []
    for n in kept:
        if n not in tags and n not in relays:
            tags[n] = next(letters)
            internal.append((tags[n], n))
    for f in folds:
        tags[f.m] = f"x{len([t for t in tags.values() if t.startswith('x')]) + 1}"
    main = {}
    for i in stages:
        cand = {j: v for (a, j), v in edges.items()
                if a == i and (j == start or depth.get(j, len(kept) + 1) < depth.get(i, 0)
                               or (j not in stages and depth.get(j, len(kept) + 1) <= depth.get(i, 0) - 1))}
        if cand:
            main[i] = max(cand, key=lambda j: abs(cand[j]))
    auto = _auto_names(els, tags, main, folds)

    # what each element is made of
    def element_values(v):
        Gp, Cp, bp = num.at(v)
        got, _ = _decompose(*_one_way(nodal(_reduce(Gp, Cp, bp, idx)), lumps), kept, recip,
                            current=current)
        out_ = {}
        for e in _elements({key: x for key, x in got.items() if key in live}, folds, through):
            out_.setdefault(e.key, abs(e.value))
        return out_

    base = {}
    for e in els:
        if e.key[0] != "src":
            base.setdefault(e.key, abs(e.value))
    sens = {key: {} for key in base}
    for j, pname in enumerate(num.names):
        if num.base[j] == 0:
            continue
        up, dn = num.base.copy(), num.base.copy()
        up[j] *= 1 + _STEP
        dn[j] /= 1 + _STEP
        try:
            eu, ed = element_values(up), element_values(dn)
        except np.linalg.LinAlgError:
            continue
        for key in base:
            a, c = eu.get(key, 0.0), ed.get(key, 0.0)
            if a > 0 and c > 0:
                sj = math.log(a / c) / (2 * math.log(1 + _STEP))
                if abs(sj) >= _READ / 2:
                    sens[key][pname] = sj
    pvals = dict(zip(num.names, num.base))
    where = {n: j for j, n in enumerate(num.names)}

    def hessian(key):
        """The second logarithmic derivatives of one element, among the
        parameters named; None when a step loses the element."""
        def run(names):
            h = math.log(1 + _STEP2)

            def at(steps):
                v = num.base.copy()
                for n, k in steps:
                    v[where[n]] *= (1 + _STEP2) ** k
                x = element_values(v).get(key, 0.0)
                if x <= 0:
                    raise ValueError
                return math.log(x)

            try:
                f0 = math.log(base[key])
                one = {(n, k): at([(n, k)]) for n in names for k in (1, -1)}
                H = {}
                for i, a in enumerate(names):
                    H[a, a] = (one[a, 1] - 2 * f0 + one[a, -1]) / h ** 2
                    for c in names[i + 1:]:
                        H[a, c] = H[c, a] = (at([(a, 1), (c, 1)]) - at([(a, 1), (c, -1)])
                                             - at([(a, -1), (c, 1)]) + at([(a, -1), (c, -1)])) / (4 * h ** 2)
                return H
            except (ValueError, np.linalg.LinAlgError):
                return None
        return run

    stamps, _, meta = _collect_stamps(system, prims, alias)
    made = {}
    for key in base:
        reactive = key[0].startswith("c")

        def read(key=key, reactive=reactive):
            return _read_formula(base[key], sens[key], pvals, stamps, reactive, hessian(key))

        made[key] = _made_of(base[key], sens[key], pvals, system.reciprocal, read)

    # a capacitor or resistor that is one device of the circuit keeps its name
    count = {}
    for e in els:
        count[e.key] = count.get(e.key, 0) + 1
    adopt = {}
    holds = {("g", kept[s], None) for _, s in lumps}    # a loop is in it: not one device's
    for key in base:
        if key[0] not in ("g", "c") or count[key] != 1 or key in holds:
            continue
        movers = sorted(((n, s) for n, s in sens[key].items() if abs(s) >= _MOVER),
                        key=lambda x: -abs(x[1]))
        if not movers:
            continue
        pname, s = movers[0]
        if not meta.get(pname, {}).get("explicit") or pname in adopt.values():
            continue
        # a resistor's or a capacitor's name, not that of a controlled source
        if {st[0] for st in stamps.get(pname, ())} - ({"g", "r"} if key[0] == "g" else {"c"}):
            continue
        want = -1.0 if (key[0] == "g" and pname in system.reciprocal) else 1.0
        value = 1.0 / pvals[pname] if want < 0 else pvals[pname]
        if abs(s - want) <= _OWNED and abs(value / base[key] - 1) <= _OWNED:
            adopt[key] = pname
            if len(movers) == 1 and abs(value / base[key] - 1) <= 0.03:
                made[key] = ("", made[key][1])
    auto.update(adopt)
    taken = set(adopt.values())
    for key in auto:                       # a name the model gave that a device now has
        if key not in adopt:
            while auto[key] in taken:
                auto[key] += "_"
            taken.add(auto[key])
    if names:
        unknown = sorted(set(names) - set(auto.values()))
        if unknown:
            raise StageModelError(f"names: the model has no element {', '.join(unknown)}")
        auto = {key: names.get(n, n) for key, n in auto.items()}
    roles = _roles(els, tags, set(stages), folds, auto)
    for key in list(roles):
        # a delay is the image of an eliminated node's pole: say whose, as the
        # value is no capacitance of the circuit
        if key[0] == "cm" and (key[1], key[2]) in origins:
            roles[key] += f", the pole of {' and '.join(origins[(key[1], key[2])])}"
    for a, s in lumps:
        k = red[0][a, s] / red[0][a, a]
        notes.append(f"{_where(kept[a], tags, set(stages))} is read less {abs(k):.2g} of "
                     f"{_where(kept[s], tags, set(stages))}, the part of it that follows that node: the "
                     f"loop between the two is then in the resistance of {_where(kept[s], tags, set(stages))}")

    return _assemble({
        "els": els, "names": auto, "roles": roles, "made": made, "folds": folds,
        "source": tuple(source.nodes) if current else None, "loop": ends,
        "ground": analyzer.flat.ground[0], "inp": inp, "out": out, "nodes": nodes,
        "stages": [(tags[n], n) for n in stages], "internal": internal, "kept": kept,
        "n_nodes": len(num.nodes), "fmax": float(fmax), "unity": unity, "error": error,
        "notes": notes,
    })
