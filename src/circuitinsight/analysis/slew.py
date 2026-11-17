"""Slew balance from the operating point: a large-signal estimate.

Everything else in this package is small-signal. A loop gain, its
margins and its step response say nothing about what an amplifier does
once a stage runs out of current, and a sound phase margin does not
mean it recovers from a large step: a SKY130 class-A three-stage
amplifier with 58.5 degrees and a clean 1 mV step had an output that,
after a 200 mV step, swung over most of the supply and did not
settle. Its output stage carried half the current that the first
stage's slew rate asks of it.

The numbers that decide this are in the operating point and the
netlist. While the output slews at a rate S, a capacitor C between the
output and an inner node k carries C S into that node, and the output
node itself must supply S times everything hanging on it:

    S <= I(k) / C(k, out)          for every inner node k
    S <= I(out) / [C_load + sum_k C(k, out)]

I is the current the devices at a node can deliver in the direction
needed, read from the quiescent currents by the role of each device:

- a current source, gate and source on nets that do not move, gives
  its quiescent current and no more;
- a common-source device driven by a signal can turn on hard or off:
  no upper limit, zero as the lower one;
- a device whose source sits on a shared moving net, a differential
  pair on its tail, can take all the current that net carries or none;
- a mirror output follows what can be pushed into its diode;
- a cascode passes what the device under it delivers.

The estimate counts explicit capacitors only. It sees through 0 V
probes and through a resistor in series with a capacitor, so the far
plate of a compensation capacitor behind its nulling resistor is the
output; a node with capacitors and no device current on it, the
summing node of a capacitive feedback network, passes its capacitors
on in series. It knows nothing of device capacitances, of the time a
stage takes to come out of cutoff, or of what happens between small
signal and full slewing. It is a check on the balance between stages,
not a slew-rate simulation.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

__all__ = ["NodeSlew", "SlewReport", "SlewError", "slew_report"]

_INF = math.inf


class SlewError(ValueError):
    """The circuit gives the slew estimate nothing to work with."""


@dataclass
class NodeSlew:
    node: str
    is_output: bool
    cap_f: float          # what the node charges when the output moves
    i_up: float           # net current available into the node, A
    i_down: float         # net current available out of the node, A

    @property
    def rise(self) -> float:
        """The output's rising rate this node allows, V/s."""
        i = self.i_up if self.is_output else self.i_down
        return _INF if self.cap_f == 0 else i / self.cap_f

    @property
    def fall(self) -> float:
        i = self.i_down if self.is_output else self.i_up
        return _INF if self.cap_f == 0 else i / self.cap_f


@dataclass
class SlewReport:
    out: str
    nodes: list[NodeSlew]
    notes: list[str] = field(default_factory=list)
    balance: float = 0.8      # the output may be this fraction of an inner node's rate

    def _limit(self, which: str) -> tuple[float, NodeSlew | None]:
        best = min(self.nodes, key=lambda n: getattr(n, which))
        rate = getattr(best, which)
        return rate, (best if math.isfinite(rate) else None)

    @property
    def rise(self) -> float:
        return self._limit("rise")[0]

    @property
    def fall(self) -> float:
        return self._limit("fall")[0]

    @property
    def output(self) -> NodeSlew:
        return next(n for n in self.nodes if n.is_output)

    def warnings(self) -> list[str]:
        """One line per direction in which the output node supports
        less than `balance` times what an inner node can command."""
        from ..units import eng

        out = []
        for which, word in (("rise", "rising"), ("fall", "falling")):
            own = getattr(self.output, which)
            inner = [n for n in self.nodes if not n.is_output and math.isfinite(getattr(n, which))]
            if not inner or not math.isfinite(own):
                continue
            first = min(inner, key=lambda n: getattr(n, which))
            lead = getattr(first, which)
            if own < self.balance * lead:
                out.append(
                    f"slew imbalance, output {word}: the output node {self.out} supports "
                    f"{eng(own * 1e-6, 'V/µs')} where node {first.node} commands "
                    f"{eng(lead * 1e-6, 'V/µs')}: the stages before it overdrive it "
                    f"during a large step")
        return out

    def describe(self) -> list[str]:
        from ..units import eng

        def rate(x):
            return "no limit" if not math.isfinite(x) else eng(x * 1e-6, "V/µs")

        def cur(x):
            return "no limit" if not math.isfinite(x) else eng(x, "A")

        lines = ["slew, from the quiescent currents and the explicit capacitors (an estimate):"]
        for which, word in (("rise", "rising "), ("fall", "falling")):
            r, node = self._limit(which)
            lines.append(f"  output {word}: {rate(r)}"
                         + (f", set by {'the output node' if node.is_output else 'node'} {node.node}" if node else ""))
        for n in self.nodes:
            what = (f"output {n.node}: {eng(n.cap_f, 'F')} to charge" if n.is_output
                    else f"node {n.node}: {eng(n.cap_f, 'F')} to the output")
            lines.append(f"  {what}; up {cur(n.i_up)}, down {cur(n.i_down)}; "
                         f"allows {rate(n.rise)} rising, {rate(n.fall)} falling")
        lines += [f"  {w}" for w in self.warnings()]
        lines += [f"  note: {n}" for n in self.notes]
        return lines


@dataclass
class _Dev:
    name: str
    d: str
    g: str
    s: str
    up: bool              # sources current into its drain node (PMOS, PNP)
    iq: float


def _transistors(flat, op_data, notes) -> list[_Dev]:
    out = []
    for dev in flat.devices:
        t = dev.terminals
        op = (op_data or {}).get(dev.sim_name) or (op_data or {}).get(dev.name) or {}
        if dev.device_type == "mosfet":
            d, g, s, key = t["d"], t["g"], t["s"], "ids"
        elif dev.device_type == "bjt":
            d, g, s, key = t["c"], t["b"], t["e"], "ic"
        else:
            continue
        try:
            iq = abs(float(op.get(key)))
        except (TypeError, ValueError):
            notes.append(f"{dev.name} has no {key} in the operating point and is left out")
            continue
        pol = str(dev.params.get("polarity", "n")).lower()
        out.append(_Dev(dev.name, d, g, s, pol in ("p", "pnp"), iq))
    return out


def _static_nets(flat, devs, inp) -> set:
    """Nets that do not move with the signal: ground and what DC
    sources pin, bias nets set by a diode-connected device that only
    current sources feed, and buffers of those."""
    nets = set(flat.ground)
    grew = True
    while grew:
        grew = False
        for d in flat.devices:
            if d.device_type != "vsource" or d.name == inp:
                continue
            p, n = d.terminals["p"], d.terminals["n"]
            if (p in nets) != (n in nets):
                nets |= {p, n}
                grew = True
    by_drain: dict[str, list[_Dev]] = {}
    for x in devs:
        by_drain.setdefault(x.d, []).append(x)
    grew = True
    while grew:
        grew = False
        for d in flat.devices:
            if d.device_type == "vcvs":
                t = d.terminals
                if t["cp"] in nets and t["cn"] in nets and (t["p"] in nets) != (t["n"] in nets):
                    nets |= {t["p"], t["n"]}
                    grew = True
        for net, here in by_drain.items():
            if net in nets or not any(x.g == net for x in here):
                continue
            if all(x.g == net or (x.g in nets and x.s in nets) for x in here):
                nets.add(net)
                grew = True
    return nets


def _limits(devs, static):
    """(least, most) current of each transistor, by its role."""
    by_drain: dict[str, list[_Dev]] = {}
    by_source: dict[str, list[_Dev]] = {}
    for x in devs:
        by_drain.setdefault(x.d, []).append(x)
        by_source.setdefault(x.s, []).append(x)
    memo: dict[str, tuple[float, float]] = {}
    busy: set[str] = set()

    def total(xs):
        lo = hi = 0.0
        for x in xs:
            a, b = lim(x)
            lo, hi = lo + a, hi + b
        return lo, hi

    def lim(x: _Dev) -> tuple[float, float]:
        if x.name in memo:
            return memo[x.name]
        if x.name in busy:                      # a loop of dependencies: no information
            return 0.0, _INF
        busy.add(x.name)
        if x.g in static and x.s in static:
            out = (x.iq, x.iq)                   # a current source
        elif x.s in static:
            ref = next((r for r in by_drain.get(x.g, ())
                        if r.g == x.g and r.up == x.up and r is not x and r.iq > 0), None)
            if ref is None:
                out = (0.0, _INF)                # common source, driven by a signal
            else:                                # a mirror output: what the diode can be fed
                lo, hi = total([f for f in by_drain[x.g] if f.g != x.g])
                k = x.iq / ref.iq
                out = (k * lo, k * hi)
        else:
            feeders = [f for f in by_drain.get(x.s, ()) if f is not x]
            siblings = [f for f in by_source.get(x.s, ()) if f is not x]
            if feeders:
                lo, hi = total(feeders)
            else:                                # an ideal source or a resistor under it
                lo = hi = x.iq + sum(f.iq for f in siblings)
            out = (0.0 if siblings else lo, hi)
        busy.discard(x.name)
        memo[x.name] = out
        return out

    return {x.name: lim(x) for x in devs}


def _value(dev, op_data, key) -> float | None:
    from ..values import parse_value

    op = (op_data or {}).get(dev.sim_name) or (op_data or {}).get(dev.name) or {}
    v = op.get(key, dev.params.get(key))
    try:
        return None if v is None else float(parse_value(v))
    except (TypeError, ValueError):
        return None


def slew_report(flat, op_data, out: str, inp: str | None = None,
                balance: float = 0.8) -> SlewReport:
    """The slew limits of the amplifier whose output net is `out`.

    flat: the flattened circuit; op_data: the operating point by device
    (drain or collector currents, and passive values where the netlist
    has none); inp: the signal source, so that the net it drives is not
    taken for a bias net."""
    notes: list[str] = []
    devs = _transistors(flat, op_data, notes)
    if not devs:
        raise SlewError("no transistor with a quiescent current: nothing to estimate from")
    static = _static_nets(flat, devs, inp)
    if out in static:
        raise SlewError(f"the output net {out!r} does not move with the signal")
    lims = _limits(devs, static)

    # the nets the input source pins are stiff as well: a capacitor to
    # them is a load, not a path to another stage
    stiff = _static_nets(flat, devs, None)

    # nets joined by 0 V sources, and by a resistor or inductor one end
    # of which carries passives only, a capacitor among them: the far
    # plate of a compensation capacitor behind its nulling resistor is
    # the output
    active = {n for x in devs for n in (x.d, x.g, x.s)}
    on_net: dict[str, list[str]] = {}
    for d in flat.devices:
        if d.device_type in ("isource", "vcvs", "vccs", "cccs", "ccvs"):
            active |= set(d.terminals.values())
        for n in set(d.terminals.values()):
            on_net.setdefault(n, []).append(d.device_type)

    def series_end(n):
        kinds = on_net.get(n, [])
        return n not in active and "capacitor" in kinds and all(
            k in ("capacitor", "resistor", "inductor") for k in kinds)

    parent: dict[str, str] = {}

    def find(n):
        parent.setdefault(n, n)
        while parent[n] != n:
            parent[n] = parent[parent[n]]
            n = parent[n]
        return n

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            # keep a net with devices on it as the cluster's name
            if ra in active and rb not in active:
                ra, rb = rb, ra
            parent[ra] = rb

    for d in flat.devices:
        t = d.terminals
        if d.device_type == "vsource" and d.name != inp:
            if t["p"] not in stiff and t["n"] not in stiff:
                union(t["p"], t["n"])
        elif d.device_type in ("resistor", "inductor"):
            p, n = t["p"], t["n"]
            if p in stiff or n in stiff:
                continue
            if series_end(p) or series_end(n):
                union(p, n)
    o = find(out)

    c_load = 0.0
    c_inner: dict[str, float] = {}       # cluster -> capacitance to the output
    c_rest: dict[str, float] = {}        # cluster -> capacitance to stiff nets
    skipped = 0
    for d in flat.devices:
        if d.device_type != "capacitor":
            continue
        c = _value(d, op_data, "c")
        if c is None or c <= 0:
            continue
        a, b = d.terminals["p"], d.terminals["n"]
        fa = None if a in stiff else find(a)
        fb = None if b in stiff else find(b)
        if fa == fb:
            continue
        if o in (fa, fb):
            other = fb if fa == o else fa
            if other is None:
                c_load += c
            else:
                c_inner[other] = c_inner.get(other, 0.0) + c
        elif fa is None or fb is None:
            k = fb if fa is None else fa
            c_rest[k] = c_rest.get(k, 0.0) + c
        else:
            skipped += 1
    # a node with capacitors and no device current, the summing node of
    # a capacitive feedback network: its capacitor to the output loads
    # the output in series with what ties the node down
    drains = {find(x.d) for x in devs if x.d not in stiff}
    for k in [k for k in c_inner if k not in drains]:
        cs, cr = c_inner.pop(k), c_rest.get(k, 0.0)
        c_load += cs * cr / (cs + cr) if cr > 0 else 0.0
    if c_load == 0.0 and not c_inner:
        raise SlewError(f"no capacitor on the output net {out!r}")
    if skipped:
        notes.append(f"{skipped} capacitor(s) between inner nodes are not counted")
    notes.append("device capacitances are not counted")

    def currents(cluster):
        up_hi = up_lo = dn_hi = dn_lo = 0.0
        for x in devs:
            if x.d in stiff or find(x.d) != cluster:
                continue
            lo, hi = lims[x.name]
            if x.up:
                up_lo, up_hi = up_lo + lo, up_hi + hi
            else:
                dn_lo, dn_hi = dn_lo + lo, dn_hi + hi
        return max(up_hi - dn_lo, 0.0), max(dn_hi - up_lo, 0.0)

    nodes = [NodeSlew(out, True, c_load + sum(c_inner.values()), *currents(o))]
    for k in sorted(c_inner):
        nodes.append(NodeSlew(k, False, c_inner[k], *currents(k)))
    return SlewReport(out=out, nodes=nodes, notes=notes, balance=balance)
