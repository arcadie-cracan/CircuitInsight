"""High-level API: CIN circuit -> symbolic transfer functions.

    from circuitinsight import Analyzer

    an = Analyzer.from_cin("ota.cin.json")
    an.match("M1", "M2")                       # share symbols (matched pair)
    H = an.tf(inp="VIN", out="vout")           # fully symbolic
    H = an.tf(inp="VIN", out="vout", keep=["M1", "CL"])   # hybrid
    H.expr, H.dc_gain(), H.poles(), H.numeric([1e3, 1e6])
    H.step_response().settling_time(1e-3)      # seconds, to 0.1 %
    T = an.loop_gain("IPRB")                   # at a 0 V source in the loop
    Ti = an.loop_gain("IP1", opened=["IPRB"])  # an inner loop, the outer one open
    an.slew_report("vout", inp="VIN").describe()
    H.leading(large=["gm_M1", "gm_M2"])        # the hand analyst's leading terms
    an2 = an.what_if(scale={"caps:M5": 0})     # the same operating point, altered
"""
from __future__ import annotations

from pathlib import Path

from dataclasses import dataclass

import sympy as sp

from .adapters.cin import CinDoc, FlatCircuit, flatten, load_cin, parse_cin
from .engine.mna import MnaError, MnaSystem, TransferFunction, build_mna, solve_tf
from .keep import ALL, is_all, norm_keep, norm_keep_list  # noqa: F401
from .models import expand_circuit


@dataclass
class PortEquivalent:
    """Thevenin/Norton equivalent of the circuit seen at a port, per unit
    excitation: v_oc = vth, i_sc = isc, and zth = vth/isc."""
    vth: TransferFunction    # open-circuit (Thevenin) voltage
    zth: TransferFunction    # Thevenin/Norton impedance (sources zeroed)
    isc: TransferFunction    # short-circuit (Norton) current


class Analyzer:
    def __init__(self, flat: FlatCircuit, op_data: dict[str, dict] | None = None,
                 cap_model: str = "lumped", bjt_model: str = "intrinsic",
                 mos_model: str = "separate"):
        self.flat = flat
        self.op_data = op_data
        self.mos_model = mos_model
        #: device -> "lumped" | "dropped (...)" when mos_model bundles gmb
        self.lumped_gmb: dict[str, str] = {}
        self.primitives = expand_circuit(flat, op_data, cap_model, bjt_model,
                                         mos_model=mos_model,
                                         lump_info=self.lumped_gmb)
        self._alias: dict[str, str] = {}
        #: the last estimate_solve_time(), keyed by the solve it priced:
        #: the tf() that follows learns from it (analysis.estimate.
        #: learn_from_solve), so plain scripts refine the machine's
        #: calibration exactly as the GUI does
        self._priced: tuple | None = None

    # -------------------------------------------------- constructors
    @classmethod
    def from_cin(cls, source: str | Path | dict | CinDoc,
                 op_data: dict[str, dict] | None = None,
                 cap_model: str = "lumped",
                 bjt_model: str = "intrinsic",
                 mos_model: str = "separate") -> "Analyzer":
        if isinstance(source, CinDoc):
            doc = source
        elif isinstance(source, dict):
            doc = parse_cin(source)
        else:
            doc = load_cin(source)
        return cls(flatten(doc), op_data, cap_model=cap_model,
                   bjt_model=bjt_model, mos_model=mos_model)

    # -------------------------------------------------- symbol matching
    def match(self, *instances: str) -> None:
        """Declare instances matched: they share one set of symbols (the first
        instance's names). Enables textbook cancellations for matched pairs."""
        if len(instances) < 2:
            raise ValueError("match() needs at least two instance names")
        known = {p.inst for p in self.primitives}
        for inst in instances:
            if inst not in known:
                raise ValueError(f"match(): unknown instance {inst!r}")
        target = self._alias.get(instances[0], instances[0])
        for inst in instances[1:]:
            self._alias[inst] = target
        self._priced = None                # a different system now

    # -------------------------------------------------- analyses
    def _guard_lumped_input(self, inp: str | None) -> None:
        """The ĝ bundle (mos_model='lumped-gmb') is exact only while the
        justifying gate/bulk nets stay at AC ground. Choosing one of the
        DC sources of that closure as the INPUT un-grounds them -- so
        re-derive the closure without the input source and refuse the
        solve if any lumped device loses its justification, instead of
        silently returning a wrong answer."""
        lumped = [n for n, how in self.lumped_gmb.items() if how == "lumped"]
        if not lumped or inp is None:
            return
        from dataclasses import replace

        from .models.small_signal import dc_nets

        flat = replace(self.flat, devices=tuple(
            d for d in self.flat.devices if d.name != inp))
        dcn = dc_nets(flat)
        bad = []
        for dev in self.flat.devices:
            if dev.name not in lumped:
                continue
            t = dev.terminals
            if t["g"] != t["b"] and not (t["g"] in dcn and t["b"] in dcn):
                bad.append(dev.name)
        if bad:
            raise MnaError(
                f"input {inp!r} drives a net that justified the "
                f"ĝm = gm+gmb bundle on {', '.join(sorted(bad))}; "
                f"switch mos_model back to 'separate' for this input")

    def system(self, inp: str, opened=None) -> MnaSystem:
        self._guard_lumped_input(inp)
        prims = self.primitives
        if opened:
            prims = self._open(opened, inp)
        return build_mna(prims, self.flat.ground, inp, self._alias)

    def _open(self, opened, inp: str | None) -> list:
        """The primitives with the named 0 V sources opened for signals.

        Each is a vsource in a wire, such as the CIN image of an
        iprobe. Opening it holds the side at the amplifier's input at
        signal ground and leaves the other side loose, which is what
        cutting a feedback wire at an amplifier's input does. The input
        side is found from the circuit, _input_side, since stb reads a
        probe placed either way round: the order of its terminals
        cannot say (a folded cascode with its probe placed (input,
        output) held its output at ground, and its open-loop gain read
        zero). A dict {name: net} names the side to hold instead. The
        operating point is not touched: this is the small-signal
        circuit only."""
        from dataclasses import replace

        if isinstance(opened, str):
            opened = [opened]
        hold = dict(opened) if isinstance(opened, dict) else {n: None for n in opened}
        if inp in hold:
            raise MnaError(f"{inp!r} is the input or the probe of this solve and cannot be opened")
        gnd = self.flat.ground[0]
        out, seen = [], set()
        for p in self.primitives:
            if p.kind == "vsrc" and p.inst in hold:
                a, b = p.nodes
                keep = hold[p.inst] or self._input_side(p)
                if keep not in (a, b):
                    raise MnaError(f"opened: {keep!r} is not a terminal net of {p.inst!r} ({a!r}, {b!r})")
                out.append(replace(p, nodes=(keep, gnd)))
                seen.add(p.inst)
            else:
                out.append(p)
        missing = sorted(set(hold) - seen)
        if missing:
            raise MnaError(f"opened: not a vsource in this circuit: {', '.join(missing)}")
        return out

    #: a side whose DC conductance is below this share of the other
    #: side's is the amplifier's input
    INPUT_SIDE_RATIO = 1e-3

    def _input_side(self, p) -> str:
        """The net of a probe vsource to hold at signal ground when it
        is cut: the amplifier's input. At DC nothing conducts into an
        input, a gate, while the side the output drives carries the
        output stage's conductances; so the side whose DC self-
        conductance, the diagonal of the admittance matrix at s = 0, is
        the smaller by INPUT_SIDE_RATIO is the input. The probe stamps
        only its branch row and column, not that diagonal. When the two
        sides cannot be told apart this way, the n side: the
        convention of a probe placed (output, input)."""
        from .engine.mna import S

        a, b = p.nodes
        ground = set(self.flat.ground)
        if a in ground or b in ground:
            return b if a in ground else a
        try:
            system = build_mna(self.primitives, self.flat.ground, p.inst,
                               self._alias)
            subs = {sym: sp.Float(system.values[name])
                    for name, sym in system.symbols.items()
                    if system.values.get(name) is not None}

            def g(node):
                i = system.node_index[node]
                v = system.A[i, i].xreplace(subs).xreplace({S: 0})
                return abs(complex(v))

            ga, gb = g(a), g(b)
        except Exception:                        # noqa: BLE001
            return b
        if ga < self.INPUT_SIDE_RATIO * gb:
            return a
        return b

    def what_if(self, scale: dict | None = None, values: dict | None = None) -> "Analyzer":
        """A copy of this analyzer with some small-signal values
        changed, on the same operating point: which capacitance makes
        that pole, what a larger compensation capacitor would do.

        scale: {selector: factor}; values: {selector: new value}. A
        selector is a symbol name as the keep table shows it, such as
        "CC1", "gm_M1" or "cgs_M5", or "caps:M5" for every capacitance
        of one instance, lumped or matrix; the instance may be a
        wildcard, "caps:M*". Nothing is re-simulated: a value that
        would move the bias, a resistor in a DC path, changes only its
        small-signal role here. The changes are listed in
        `what_if_notes` of the copy."""
        import copy
        from dataclasses import replace
        from fnmatch import fnmatchcase

        from .engine.mna import sanitize, symbol_name

        scale, values = dict(scale or {}), dict(values or {})
        if not scale and not values:
            raise ValueError("what_if() needs a scale or a value")
        if set(scale) & set(values):
            raise ValueError("a selector cannot be both scaled and set")
        hit = dict.fromkeys(list(scale) + list(values), 0)

        def selected(p):
            name = symbol_name(p, self._alias)
            for sel in hit:
                if sel.startswith("caps:"):
                    if p.kind in ("c", "cx") and p.param and fnmatchcase(p.inst, sel[5:]):
                        return sel
                elif sel == name or sanitize(sel) == name:
                    return sel
            return None

        prims, notes = [], []
        for p in self.primitives:
            sel = selected(p)
            if sel is None or p.value is None:
                prims.append(p)
                continue
            new = float(values[sel]) if sel in values else p.value * float(scale[sel])
            hit[sel] += 1
            notes.append(f"{symbol_name(p, self._alias)}: {p.value:g} -> {new:g}")
            prims.append(replace(p, value=new))
        missing = sorted(k for k, n in hit.items() if not n)
        if missing:
            raise ValueError(f"what_if(): nothing with a value matches {', '.join(missing)}")
        out = copy.copy(self)
        out.primitives = prims
        out._alias = dict(self._alias)
        out._priced = None
        out.what_if_notes = list(getattr(self, "what_if_notes", [])) + notes
        return out

    def slew_report(self, out: str, inp: str | None = None, balance: float = 0.8):
        """The slew limits of the amplifier whose output net is `out`,
        from the quiescent currents and the explicit capacitors: the
        rate each compensated node allows, and a warning when the
        output node is the slow one. A large-signal estimate, the only
        one here; see analysis/slew.py. `inp` names the signal source,
        so that the net it drives is not taken for a bias net."""
        from .analysis.slew import slew_report as _slew

        return _slew(self.flat, self.op_data, out, inp=inp, balance=balance)

    def frequency_response(self, inp: str, out: str, freqs) -> "np.ndarray":
        """Numeric v(out)/excitation(inp) over freqs (Hz) by solving the MNA
        system directly at each frequency — no symbolic determinant.

        The fast path for large circuits (e.g. the extrinsic-BJT uA741,
        ~120 nodes) where the exact symbolic solve is impractical, and for
        validation. Returns a complex ndarray; use tf() when you want the
        symbolic transfer function itself."""
        import numpy as np

        from .engine.mna import S

        sysm = self.system(inp)
        subs = {sysm.symbols[n]: sp.Float(v) for n, v in sysm.values.items()
                if n in sysm.symbols}
        free = set(sysm.symbols.values()) - {S} - set(subs)
        if free:
            raise MnaError(
                f"frequency_response needs all values numeric; missing "
                f"{sorted(str(s) for s in free)}")
        if out not in sysm.node_index:
            raise MnaError(f"output node {out!r} not found (or it is ground)")
        k = sysm.node_index[out]
        A_of_s = sp.lambdify(S, sysm.A.xreplace(subs), "numpy")
        z = np.array(sysm.z.T.tolist()[0], dtype=complex)
        w = 2j * np.pi * np.atleast_1d(np.asarray(freqs, dtype=float))
        out_v = np.empty(w.shape, dtype=complex)
        for i, wi in enumerate(w):
            out_v[i] = np.linalg.solve(
                np.asarray(A_of_s(wi), dtype=complex), z)[k]
        return out_v

    def tf(self, inp: str, out: str, keep=ALL,
           method: str = "auto", progress=None, opened=None) -> TransferFunction:
        """Transfer function v(out)/excitation(inp).

        inp: name of a vsource (voltage gain) or isource (transimpedance).
        out: net name.

        keep:
          ALL (the default) -- fully symbolic: every device symbol is
              retained. This is the point of the tool, and also the only mode
              whose cost is unbounded: on a big circuit it can run for hours.
              `estimate_solve_time()` will tell you before you commit.
          [] (or None, its alias) -- fully numeric: no symbols retained
              (cheap).
          [names] -- hybrid: only these instances/symbols stay symbolic, the
              rest become exact numerics.

        Note [] and ALL are opposites; do not test `keep` for truthiness.
        Fully symbolic must be spelled ALL -- None means numeric.

        method: 'auto' (multilinear interpolation for hybrid solves),
        'interp', or 'direct'.

        opened: names of 0 V sources to open for signals, each with its
        n side held at signal ground, or {name: net to hold}. With the
        probe in an amplifier's feedback wire this gives the open-loop
        gain on the closed loop's own operating point.
        """
        priced = getattr(self, "_priced", None)
        key = (inp, out, norm_keep(keep))
        keep = norm_keep_list(keep)
        if (opened or priced is None or priced[0] != key
                or method not in ("auto", "interp")):
            return solve_tf(self.system(inp, opened), out, keep, method=method,
                            progress=progress)
        import time

        from .analysis.estimate import learn_from_solve
        from .engine import interp

        self._priced = None
        interp.LAST_SOLVE = None           # learn only from THIS solve
        t0 = time.perf_counter()
        tf = solve_tf(self.system(inp), out, keep, method=method,
                      progress=progress)
        try:
            learn_from_solve(priced[1], time.perf_counter() - t0)
        except Exception:                  # noqa: BLE001
            pass                           # learning never fails a solve
        return tf

    def loop_gain(self, probe: str, keep=(), progress=None,
                  note=None, opened=None) -> TransferFunction:
        """Loop gain T(s) at a designated probe (Tian double-injection on the
        MNA system; see analysis/loopgain.py). `probe` is a 0-V vsource
        branch inside the loop -- the CIN image of a schematic iprobe.
        Sign convention matches Spectre stb: arg T = +180 deg at DC, phase
        margin is arg T at |T| = 1.

        keep follows tf()'s convention -- [] (the default; None is its
        alias) numeric, [names] hybrid-symbolic, ALL fully symbolic -- so
        pole-splitting keep sets give symbolic phase-margin structure
        directly on T.

        opened: names of other 0 V sources to open for signals, each
        with its n side held at signal ground, or {name: net to hold}.
        A nested-loop design sets an inner amplifier's margin with the
        outer loop open; with the outer loop closed the same probe
        reads another function, which can have right-half-plane poles
        of its own."""
        from .analysis.loopgain import loop_gain as _loop_gain

        keep = norm_keep_list(keep)
        return _loop_gain(self.system(probe, opened), probe, keep,
                          progress=progress, note=note)

    def gft(self, probe: str, inp: str, out: str, error_ref: str, keep=()):
        """Middlebrook's GFT quartet {H, Hinf, T, Tn, H0} at the designated
        probe, with the error signal u_y = v(error_ref) - v(probe p side).
        Exact rationals; identity self-checked. See analysis/gft.py.

        keep follows the tf()/loop_gain() convention: [] (default) numeric,
        [names] keeps those symbols symbolic across the whole quartet, ALL
        fully symbolic."""
        from .analysis.gft import gft as _gft

        return _gft(self.system(inp), self.system(probe), probe, out,
                    error_ref, keep=keep)

    def nested_gft(self, probe1: str, probe2: str, inp: str, out: str,
                   error1, error2, **kw):
        """Nested (MIMO) GFT: dissect H against loop 1, then Hinf1
        against loop 2 on the loop-1-nulled system. Exact at both
        levels for any designation; see analysis/nested_gft.py."""
        from .analysis.nested_gft import nested_gft as _nested

        return _nested(self.system(inp), self.system(probe1),
                       self.system(probe2), probe1, probe2, out,
                       error1, error2, **kw)

    def nested_gft_deep(self, probes, inp: str, out: str, errors, **kw):
        """N-level nested (MIMO) GFT: dissect H against loop 1, then the
        running ideal gain against loops 2..N in turn, each on the
        higher-nulled system. `probes` and `errors` are equal-length lists
        (errors[k] = (ref_node, c)); exact at every level for any
        designation. See analysis/nested_gft.py (DeepNestedGft)."""
        from .analysis.nested_gft import nested_gft_deep as _deep

        systems_p = [self.system(pr) for pr in probes]
        return _deep(self.system(inp), systems_p, probes, out, errors, **kw)

    def mode_loop(self, probe_a: str, probe_b: str, **kw):
        """2x2 mode loop matrix at a probe pair (e.g. the DM and CM
        iprobes of an fd_probe): eigenloci, per-locus margins, cross-
        mode coupling, and the per-branch scalar loop gains, with a
        Schur self-certificate. `scale={"gm_...": factor}` applies a
        deliberate mismatch. See analysis/modes.py."""
        from .analysis.modes import mode_loop as _mode_loop

        return _mode_loop(self.system(None), probe_a, probe_b, **kw)

    def template_form(self, inp: str, out: str, keep=(), *,
                      budget: float = 0.05, **kw):
        """Render tf(inp, out, keep) in the standard multistage form: DC
        gain, GBW, and a short symbolic formula per pole/zero, each
        checked against the exact numeric root and reported with its
        displacement. See analysis/template.py."""
        from .analysis.template import template_form as _tpl

        return _tpl(self.tf(inp, out, keep, **kw), budget=budget)

    def lump_report(self, *, nodes=None, kinds=("c", "g", "r")):
        """Which parallel ground-referred passives could be folded into one
        symbol each (C_node and friends), and how many symbols that saves.
        Exact -- parallel same-kind elements add. Pairs with
        scan_ac_grounds: grounding is what MAKES elements ground-referred.
        See analysis/lumping.py."""
        from .analysis.lumping import lump_report as _rep

        return _rep(self.primitives, self.flat.ground, nodes=nodes,
                    kinds=kinds)

    def scan_ac_grounds(self, inp: str, out: str, *,
                        budget_db: float = 0.1, **kw):
        """Which nodes are really AC grounds for tf(inp -> out), and what
        does assuming so cost? Nominates the mirror/bias nodes
        structurally and scores EVERY candidate exactly (Sherman-Morrison
        on one inverse per frequency), then recommends the largest set
        within the budget. See analysis/acground.py."""
        from .analysis.acground import scan_ac_grounds as _scan

        return _scan(self.primitives, self.flat.ground, inp, out,
                     budget_db=budget_db, alias=self._alias, **kw)

    def advise_split(self, inp: str, out: str, keep=(), **kw):
        """Should this circuit be TORN for the solve, and where? Ranks the
        vertex cuts by whether tearing actually pays (balance of the two
        halves and how the keep-set splits), and when none pays, proposes
        AC-ground designations that would fix the balance -- each with the
        dB/degree error it introduces, measured. See analysis/tearing.py."""
        from .analysis.tearing import advise_split as _advise

        return _advise(self.primitives, self.flat.ground, inp, out,
                       keep=keep, alias=self._alias, **kw)

    def assess_probe(self, probe: str, gft=None, **kw):
        """Grade a designated stb probe against the exact closed loop:
        margins-vs-pole-damping consistency plus a per-device visibility
        scan naming loops the probe cannot see. Optional
        gft={"inp": src, "out": node, "error": (ref, c)} adds the
        design-meaningfulness check (Hinf flatness, feedthrough
        crossover, exact identity). See analysis/probeadequacy.py."""
        from .analysis.probeadequacy import assess_probe as _assess

        if gft is not None:
            gft = {**gft, "z_in": self.system(gft.pop("inp")).z}
        return _assess(self.system(probe), probe, gft=gft, **kw)

    def return_ratio(self, source: str, keep=()) -> TransferFunction:
        """Bode return ratio of a controlled source (e.g. ``gm_I0.MP2``) --
        the textbook loop gain 'of the gain device'. Positive real at DC for
        negative feedback; the stb-convention loop gain is ~ -RR wherever
        the loop signal flows through the source. See analysis/loopgain.py."""
        from .analysis.loopgain import return_ratio as _return_ratio

        keep = norm_keep_list(keep)
        return _return_ratio(self.system(None), source, keep)

    def reduced_tf(self, inp: str, out: str, keep=ALL, *, tol_db: float = 0.5,
                   fmin: float | None = None, fmax: float | None = None,
                   metric: str = "complex", exclude: tuple[str, ...] = (),
                   max_elements: int | None = None, floor_db: float = 60.0,
                   floor_abs_db: float | None = None,
                   phase_tol_deg: float | None = None,
                   eps: float | None = None,
                   strategy: str | None = None,
                   strategy_opts: dict | None = None,
                   progress=None, note=None):
        """Transfer function of the REDUCED-ORDER model: keep only the reactances
        that actually shape H(s) over the band, zero the rest, then solve keeping
        `keep` symbolic. This is what produces the textbook 2nd-order Miller form
        -- Simplify prunes coefficient terms but never lowers the pole count; this
        does, by dropping the parasitic caps the response doesn't need.

        Returns (TransferFunction, ReactanceReduction). The reduction's
        errors_db[-1] is the *honest* band error of the reduced model -- report
        it; a lower-order model is an approximation, not a free lunch.
        """
        from dataclasses import replace

        from .analysis.sensitivity import _reactive_symbols

        keep = norm_keep_list(keep)
        keep_set = set(() if is_all(keep) else keep)
        reactive = _reactive_symbols(self)
        # the ticked reactances start in the model the reduction judges,
        # so the model solved below is the one it judged
        red = self.dominant_reactances(inp, out, tol_db, fmin, fmax, metric,
                                       exclude=exclude,
                                       max_elements=max_elements,
                                       floor_db=floor_db,
                                       floor_abs_db=floor_abs_db,
                                       phase_tol_deg=phase_tol_deg,
                                       eps=eps,
                                       strategy=strategy,
                                       strategy_opts=dict(
                                           strategy_opts or {},
                                           ticked=sorted(keep_set
                                                         & set(reactive))),
                                       progress=progress, note=note)
        sysm = self.system(inp)
        # drop every reactance that is neither dominant (selected) nor explicitly
        # kept symbolic; zero its value so the substitution folds it out.
        dropped = {n for n in reactive if n in sysm.values} \
            - set(red.selected) - keep_set
        red.zeroed = sorted(dropped)    # the model the solve below reads
        vals = dict(sysm.values)
        for n in dropped:
            vals[n] = 0.0
        if is_all(keep) and dropped:
            # every symbol but the ones the reduction removed: kept, a
            # removed reactance would stay in the expression as a symbol
            # worth zero, and every reader after this one would print it
            keep = [n for n in sysm.symbols if n not in dropped]
        from .phases import SOLVING, announce

        announce(note, SOLVING)
        H = solve_tf(replace(sysm, values=vals), out, keep,
                     progress=progress)
        return H, red

    def _port_nets(self, port: str) -> tuple[str, str | None, bool]:
        """Resolve a port-marker instance to (node, ref, series).

        Two marker types, both electrically invisible in the schematic:
        a 0 A isource in parallel is a *parallel* port (its terminals are
        the port; natively open, so it measures open-circuit quantities);
        a 0 V vsource in series with a branch is a *series* port (the
        marker is removed to open the branch and the port is the gap;
        natively a short, so the intact circuit carries its short-circuit
        current). series=True means callers must disable the marker.

        The reference test is AC ground, not DC ground: a marker
        hanging from a supply rail held by ideal vsources (I0 from
        vdd! into a bias node) is a ground-referenced port -- in the
        zeroed small-signal system the rail IS ground (field report:
        Z at such a port refused to rank and silently fell back to
        the transfer ranking)."""
        gnd = self._ac_ground_nets(exclude=port)
        for d in self.flat.devices:
            if d.name == port:
                if d.device_type not in ("isource", "vsource"):
                    raise ValueError(
                        f"port {port!r}: must be an isource (parallel port) "
                        f"or vsource (series port), not {d.device_type!r}")
                t = d.terminals
                p, n = t["p"], t["n"]
                if p in gnd and n in gnd:
                    raise MnaError(
                        f"port {port!r}: both terminals sit at AC ground")
                if p in gnd:              # grounded terminal is the reference
                    p, n = n, p
                return p, (None if n in gnd else n), \
                    d.device_type == "vsource"
        raise ValueError(f"unknown port instance {port!r}")

    def _ac_ground_nets(self, exclude: str | None = None) -> set:
        """Nets at AC ground: the DC grounds plus every net tied to
        one through independent vsources (all zeroed to shorts in the
        small-signal system, so a vdd! rail held by an ideal supply
        is AC ground). `exclude` leaves one marker instance out of
        the walk -- a series 0 V port marker must not earth the very
        branch it cuts."""
        gnd = set(self.flat.ground)
        grew = True
        while grew:
            grew = False
            for d in self.flat.devices:
                if d.device_type != "vsource" or d.name == exclude:
                    continue
                t = d.terminals
                p, n = t.get("p"), t.get("n")
                if p in gnd and n is not None and n not in gnd:
                    gnd.add(n)
                    grew = True
                elif n in gnd and p is not None and p not in gnd:
                    gnd.add(p)
                    grew = True
        return gnd

    def impedance(self, node: str | None = None, ref: str | None = None,
                  keep=ALL, method: str = "auto",
                  disable: tuple[str, ...] = (),
                  port: str | None = None,
                  progress=None) -> TransferFunction:
        """Driving-point impedance Z(s) looking into `node` (referenced to
        `ref`, default ground): a unit test current is injected into the
        port and Z = v(port). All independent sources are zeroed (vsources
        become shorts, isources opens), so a vsource sitting directly across
        the port shorts it — pass its instance name in `disable` to remove
        it first (e.g. the driving source, for input impedance).

        keep/method: as in tf(). A differential port (ref not ground) costs
        two numerator solves. Instead of node/ref, `port` names a marker
        instance (see _port_nets): a parallel port (isource) gives the
        shunt driving-point impedance; a series port (vsource) is opened
        automatically and gives the loop impedance through its branch.
        """
        if (node is None) == (port is None):
            raise ValueError("impedance(): give exactly one of node or port")
        if port is not None:
            node, ref, series = self._port_nets(port)
            if series and port not in disable:
                disable = (*disable, port)
        known = {p.inst for p in self.primitives}
        missing = [i for i in disable if i not in known]
        if missing:
            raise ValueError(f"impedance(): unknown instance(s) {missing}")
        off = set(disable)
        prims = [p for p in self.primitives if p.inst not in off]
        system = build_mna(prims, self.flat.ground, None, self._alias)

        gnd = set(self.flat.ground)

        def port_index(n: str | None) -> int | None:
            if n is None or n in gnd:
                return None
            if n not in system.node_index:
                raise MnaError(f"impedance(): node {n!r} not found")
            return system.node_index[n]

        ip = port_index(node)
        if ip is None:
            raise MnaError("impedance(): port node is ground")
        system.z[ip, 0] += 1
        iref = port_index(ref)
        if iref is not None:
            system.z[iref, 0] -= 1

        zp = solve_tf(system, node, keep, method=method,
                      progress=progress)
        if iref is None:
            return zp
        zn = solve_tf(system, ref, keep, method=method,
                      progress=progress)
        return TransferFunction(expr=sp.cancel(zp.expr - zn.expr),
                                values=zp.values, symbols=zp.symbols)

    def equivalent(self, inp: str, node: str | None = None,
                   ref: str | None = None, keep=ALL,
                   method: str = "auto", disable: tuple[str, ...] = (),
                   port: str | None = None) -> PortEquivalent:
        """Thevenin/Norton equivalent seen at a port, per unit excitation
        of `inp`: vth is the open-circuit voltage (a plain transfer
        function), zth the impedance with sources zeroed, and
        isc = vth/zth the short-circuit (Norton) current — vth and zth
        share the network determinant, so isc cancels to a compact
        rational.

        Ports can be marked in the schematic with invisible elements
        (both accepted as `port`): a 0 A isource in parallel is a
        parallel port — natively open, the Thevenin probe; a 0 V vsource
        in series is a series port — the branch is opened for vth/zth,
        and isc is the current that branch carries in the intact circuit
        (the Norton probe). `disable` separately excludes instances from
        the equivalent (choosing the boundary, not the measurement).
        """
        if (node is None) == (port is None):
            raise ValueError("equivalent(): give exactly one of node or port")
        if port is not None:
            if port == inp:
                raise ValueError("equivalent(): port cannot be the input")
            node, ref, series = self._port_nets(port)
            if series and port not in disable:
                disable = (*disable, port)

        known = {p.inst for p in self.primitives}
        missing = [i for i in disable if i not in known]
        if missing:
            raise ValueError(f"equivalent(): unknown instance(s) {missing}")
        off = set(disable)
        prims = [p for p in self.primitives if p.inst not in off]
        sys_v = build_mna(prims, self.flat.ground, inp, self._alias)
        vth = solve_tf(sys_v, node, keep, method=method)
        if ref is not None and ref not in self.flat.ground:
            vn = solve_tf(sys_v, ref, keep, method=method)
            vth = TransferFunction(expr=sp.cancel(vth.expr - vn.expr),
                                   values=vth.values, symbols=vth.symbols)
        zth = self.impedance(node, ref, keep=keep, method=method,
                             disable=disable)
        if zth.expr == 0:
            raise MnaError("equivalent(): port is shorted (zth = 0); "
                           "disable the shorting element?")
        isc = TransferFunction(expr=sp.cancel(vth.expr / zth.expr),
                               values=vth.values, symbols=vth.symbols)
        return PortEquivalent(vth=vth, zth=zth, isc=isc)

    def sensitivities(self, inp: str, out: str, n_poles: int = 3):
        """OP-point sensitivity ranking of every parameter w.r.t. dc gain and
        the first poles; .suggest_keep() proposes symbolic keep-sets.

        For keep-set selection prefer band_sensitivities(): it ranks over
        the whole frequency band (not just s=0) and is far cheaper (no
        symbolic characteristic polynomial)."""
        from .analysis.sensitivity import sensitivities

        return sensitivities(self, inp, out, n_poles)

    def band_sensitivities(self, inp: str, out: str, metric: str = "complex",
                           fmin: float | None = None,
                           fmax: float | None = None):
        """Band-sampled parameter ranking for keep-set selection: how much
        each element moves the transfer function across the frequency band,
        via Jacobi's formula at feature-aligned (pole/zero) sample points --
        all numeric, no symbolic determinant. metric='complex' (default)
        ranks by the whole complex TF (magnitude and phase);
        'magnitude' ranks by |H|-in-dB alone. Returns a BandSensitivity
        with .suggest_keep(top) and .report()."""
        from .analysis.sensitivity import band_sensitivity

        return band_sensitivity(self, inp, out, metric, fmin, fmax)

    def dominant_reactances(self, inp: str, out: str, tol_db: float = 1.0,
                            fmin: float | None = None,
                            fmax: float | None = None, metric: str = "complex",
                            exclude: tuple[str, ...] = (),
                            max_elements: int | None = None,
                            floor_db: float = 60.0,
                            floor_abs_db: float | None = None,
                            phase_tol_deg: float | None = None,
                            eps: float | None = None,
                            strategy: str | None = None,
                            strategy_opts: dict | None = None,
                            progress=None, note=None):
        """The minimal set of capacitors/inductors that reproduces the
        transfer function over the band, by EXACT greedy selection:
        remove every reactance, then add back the one whose restoration
        most reduces the band error -- every candidate re-solved
        numerically each round -- until the criterion is met. Answers
        'which caps actually shape this response?'. `exclude` names
        reactances kept always-on (e.g. a measurement rig). Returns a
        ReactanceReduction (.selected, .errors_db, .report())."""
        from .analysis.sensitivity import dominant_reactances

        return dominant_reactances(self, inp, out, tol_db, fmin, fmax, metric,
                                   exclude=exclude, max_elements=max_elements,
                                   floor_db=floor_db,
                                   floor_abs_db=floor_abs_db,
                                   phase_tol_deg=phase_tol_deg,
                                   eps=eps, strategy=strategy,
                                   **(strategy_opts or {}),
                                   progress=progress, note=note)

    def estimate_solve_time(self, inp: str, out: str, keep=ALL):
        """Estimate the interpolation solver's wall-clock for tf(inp, out,
        keep) from the grid size (∏ stamp_count+1 over kept symbols), the
        s-degree, and a cheap numeric-determinant timing probe. Returns a
        SolveEstimate. See analysis/estimate.py.

        keep=ALL (fully symbolic) is costed over EVERY symbol -- that is the only
        mode whose cost is unbounded, so it is the one worth estimating. It used
        to be silently costed as `[]` (the cheapest case), which meant the
        estimator reported milliseconds for a solve that would run for hours.

        Priced with this machine's cached calibration (loaded on first use).
        A tf() of the same (inp, out, keep) that follows feeds its measured
        wall-clock back into that calibration. `.seconds` is the solve
        itself; `.startup_s` the one-time worker-pool startup the first
        parallel solve of a process pays on top. Scripts on Windows need an
        ``if __name__ == "__main__":`` guard (the solver spawns workers).
        """
        from .analysis.estimate import estimate_solve

        est = estimate_solve(self, inp, out, norm_keep(keep))
        self._priced = ((inp, out, norm_keep(keep)), est)
        return est

    def plan_keep(self, inp: str, out: str, budget_s: float,
                  metric: str = "complex", fmin: float | None = None,
                  fmax: float | None = None, max_keep: int = 16,
                  max_terms: int | None = None, price=None,
                  ranked=None):
        """Pick the largest band-ranked keep-set whose estimated symbolic
        solve fits `budget_s` seconds: rank symbols by band_sensitivities(),
        add them most-impactful-first while the time estimate stays within
        budget, and within `max_terms` of answer when given. `price` maps
        a keep list to the SolveEstimate of another solve than the
        transfer. Returns a KeepPlan (.keep, .dropped, .estimate)."""
        from .analysis.estimate import plan_keep

        return plan_keep(self, inp, out, budget_s, metric, fmin, fmax,
                         max_keep, max_terms, price=price, ranked=ranked)

    def time_constants(self, inp: str, out: str, *, budget: float = 0.05):
        """The time and transfer constants of tf(inp, out) as formulas:
        tau = C times the resistance the capacitor sees, the transfer
        constants H^i and the second-order constants tau_j^i, each pruned
        within `budget` and printed with parallel combinations written as
        such. bandwidth_report() has the same quantities as exact numbers
        and needs no symbolic solve; this one solves the function with
        every element a symbol. See analysis/timeconstants.py."""
        from .analysis.sensitivity import _reactive_symbols
        from .analysis.timeconstants import time_constant_formulas

        H = self.tf(inp, out, ALL)
        return time_constant_formulas(H, sorted(_reactive_symbols(self)),
                                      budget=budget)

    def stage_model(self, inp: str, out=None, **kw):
        """The stage-level model of tf(inp, out), found from the values:
        the few nodes the band needs, with a transconductance, an output
        resistance and a capacitance each, the network between them, and
        what each of those is made of in device parameters. The model is
        a circuit of its own, `model.analyzer`, so `model.tf()` and the
        designer form give the formulas a hand analysis writes, in stage
        symbols. inp may be a current source. With loop=True, inp is
        the probe of loop_gain(), a 0 V source in a feedback wire: the
        model keeps it, and model.loop_gain() is the loop gain in stage
        symbols. cut=True cuts the wire there instead, which is the loop
        gain only where nothing loads the cut. out may be a pair of
        nodes, (p, n), or the node a differential probe sets: the circuit
        is then read in its differential mode, as its half circuit.
        A cascode's node is read as passing its current through, and the
        loop through its output conductance is taken into the resistance
        of the stage it drives; local=False leaves the network as
        eliminated. Keywords: opened, fmax, tol_db, tol_deg, max_nodes,
        fold, names, nodes, cut, loop, pairs, local. See
        analysis/stagemodel.py."""
        from .analysis.stagemodel import stage_model

        return stage_model(self, inp, out, **kw)

    def bandwidth_report(self, inp: str | None = None, out: str | None = None):
        """Per-capacitor/inductor bandwidth attribution via time and transfer
        constants (Hajimiri, TCAS-I 2010), exact and with no symbolic solve.

        With no arguments: zero-value time constants tau_i^0, the second-order
        constants tau_j^i, b2, Q and f_n, which need only the network
        denominator. With an input and output (as for tf()): also H^0, the
        transfer constants H^i and the modified ZVT estimate of eqs. (41)-(42).
        See analysis/bandwidth.py."""
        from .analysis.bandwidth import bandwidth_contributions

        return bandwidth_contributions(self, inp, out)
