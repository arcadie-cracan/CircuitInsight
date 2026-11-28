"""Symbolic Modified Nodal Analysis over sympy.

Builds A(s)·x = z from primitives and extracts a transfer function via
Cramer's rule with division-free determinants (well-suited to symbolic
matrices): the direct path expands them by minors over a polynomial
ring (engine/polydet.py), and a matrix that expansion declines takes
the fraction field. Hybrid numeric-symbolic mode substitutes exact
Rationals for all symbols not explicitly kept, before the determinants
are taken.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
import sympy as sp

from ..keep import ALL, is_all

from .primitives import Primitive

S = sp.Symbol("s")


class MnaError(ValueError):
    pass


def sanitize(name: str) -> str:
    out = re.sub(r"[^0-9A-Za-z_]", "_", name)
    return out + "_" if out == "s" else out


def symbol_name(prim: Primitive, alias: dict[str, str] | None = None) -> str:
    inst = (alias or {}).get(prim.inst, prim.inst)
    return sanitize(f"{prim.param}_{inst}" if prim.param else inst)


@dataclass
class MnaSystem:
    A: sp.Matrix
    z: sp.Matrix
    unknowns: list[str]            # node names then branch labels, row order
    node_index: dict[str, int]
    branch_index: dict[str, int]   # instance name of V-defined element -> row
    symbols: dict[str, sp.Symbol]
    values: dict[str, float]       # symbol name -> numeric value (if known)
    stamp_counts: dict[str, int] = field(default_factory=dict)
    reciprocal: set[str] = field(default_factory=set)  # stamped as 1/sym ('r')


def build_mna(
    primitives: list[Primitive],
    ground: tuple[str, ...],
    input_name: str | None = None,
    alias: dict[str, str] | None = None,
) -> MnaSystem:
    """Assemble the MNA system. All independent sources are zeroed except
    `input_name`, whose value is set to exactly 1 (unit excitation)."""
    gnd = set(ground)
    nodes = sorted({n for p in primitives for n in p.nodes if n not in gnd})
    nidx = {n: i for i, n in enumerate(nodes)}
    n_nodes = len(nodes)

    # branch-current unknowns; balun consumes two rows
    bidx: dict[str, int] = {}
    branch_labels: list[str] = []
    nxt = n_nodes
    for p in primitives:
        if p.kind in ("vsrc", "vcvs", "l"):
            bidx[p.inst] = nxt
            branch_labels.append(p.inst)
            nxt += 1
        elif p.kind == "balun":
            bidx[p.inst] = nxt
            branch_labels.extend([p.inst, p.inst + "#2"])
            nxt += 2
    dim = nxt
    if dim == 0:
        raise MnaError("empty circuit")

    A = sp.zeros(dim, dim)
    z = sp.zeros(dim, 1)
    symbols: dict[str, sp.Symbol] = {}
    values: dict[str, float] = {}
    stamp_counts: dict[str, int] = {}
    reciprocal: set[str] = set()

    def sym(prim: Primitive) -> sp.Symbol:
        name = symbol_name(prim, alias)
        stamp_counts[name] = stamp_counts.get(name, 0) + 1
        if prim.kind == "r":
            reciprocal.add(name)
        if name not in symbols:
            symbols[name] = sp.Symbol(name, positive=True) if prim.is_positive \
                else sp.Symbol(name, real=True)
            if prim.value is not None:
                values[name] = prim.value
        elif prim.value is not None:
            prev = values.get(name)
            if prev is None:
                values[name] = prim.value
            elif prev != 0 and abs(prim.value - prev) > 0.05 * abs(prev):
                import warnings
                warnings.warn(
                    f"matched symbol {name}: values differ by >5% "
                    f"({prev:g} vs {prim.value:g}); keeping {prev:g}"
                )
        return symbols[name]

    def idx(node: str) -> int | None:
        return None if node in gnd else nidx[node]

    def add(i: int | None, j: int | None, val) -> None:
        if i is not None and j is not None:
            A[i, j] += val

    seen_input = False
    for p in primitives:
        ni = [idx(n) for n in p.nodes]
        if p.kind == "r":
            g = 1 / sym(p)
            a, b = ni
            add(a, a, g); add(b, b, g); add(a, b, -g); add(b, a, -g)
        elif p.kind == "g":
            g = sym(p)
            a, b = ni
            add(a, a, g); add(b, b, g); add(a, b, -g); add(b, a, -g)
        elif p.kind == "c":
            g = S * sym(p)
            a, b = ni
            add(a, a, g); add(b, b, g); add(a, b, -g); add(b, a, -g)
        elif p.kind == "vccs":
            gm = sym(p)
            a, b, c, d = ni
            add(a, c, gm); add(a, d, -gm); add(b, c, -gm); add(b, d, gm)
        elif p.kind == "cx":
            # trans-capacitance: a VCCS with gain s*C (C signed; used for the
            # exact charge-matrix MOS model)
            gm = S * sym(p)
            a, b, c, d = ni
            add(a, c, gm); add(a, d, -gm); add(b, c, -gm); add(b, d, gm)
        elif p.kind == "l":
            br = bidx[p.inst]
            a, b = ni
            add(a, br, 1); add(b, br, -1)
            add(br, a, 1); add(br, b, -1)
            A[br, br] -= S * sym(p)
        elif p.kind == "vcvs":
            br = bidx[p.inst]
            a, b, c, d = ni
            mu = sym(p)
            add(a, br, 1); add(b, br, -1)
            add(br, a, 1); add(br, b, -1)
            add(br, c, -mu); add(br, d, mu)
        elif p.kind == "balun":
            # ideal balun, nodes (d, c, p, n):
            #   v(p) = v(c) + v(d)/2 ; v(n) = v(c) - v(d)/2
            # symmetric (reciprocal) stamp: current incidence is the
            # transpose of the constraint rows -> power-conserving
            half = sp.Rational(1, 2)
            d, c, a, b = ni           # d, c, p, n
            r1, r2 = bidx[p.inst], bidx[p.inst] + 1
            for row, node, coef in (
                (r1, a, 1), (r1, c, -1), (r1, d, -half),
                (r2, b, 1), (r2, c, -1), (r2, d, half),
            ):
                add(row, node, coef)
                add(node, row, coef)
        elif p.kind == "vsrc":
            br = bidx[p.inst]
            a, b = ni
            add(a, br, 1); add(b, br, -1)
            add(br, a, 1); add(br, b, -1)
            if p.inst == input_name:
                z[br, 0] = 1
                seen_input = True
        elif p.kind == "isrc":
            a, b = ni
            if p.inst == input_name:
                # unit current flowing p->n inside the source: extracts from
                # p, injects into n
                if a is not None:
                    z[a, 0] += -1
                if b is not None:
                    z[b, 0] += 1
                seen_input = True

    if input_name is not None and not seen_input:
        raise MnaError(
            f"input {input_name!r} is not a vsource/isource instance in this circuit"
        )

    unknowns = nodes + branch_labels
    return MnaSystem(A, z, unknowns, nidx, bidx, symbols, values,
                     stamp_counts, reciprocal)


def _monomials(expr: sp.Expr):
    """The terms of `expr` as (integer, {symbol: power}) when each is an
    integer times a product of positive integer powers of symbols, the
    form a symbolic solve returns; None otherwise."""
    out = []
    for t in sp.Add.make_args(expr):
        c, pw = 1, {}
        for f in sp.Mul.make_args(t):
            if f.is_Symbol:
                pw[f] = pw.get(f, 0) + 1
            elif f.is_Integer:
                c *= int(f)
            elif (f.is_Pow and f.base.is_Symbol and f.exp.is_Integer
                  and f.exp > 0):
                pw[f.base] = pw.get(f.base, 0) + int(f.exp)
            else:
                return None
        out.append((c, pw))
    return out


def _poly_in(expr: sp.Expr, s: sp.Symbol) -> sp.Poly | None:
    """The expanded `expr` as a Poly in s, the Poly that
    sp.Poly(sp.expand(expr), s) gives, domain included, when `expr` is a
    sum of integer monomials -- what a symbolic solve returns. It is read
    term by term into ZZ[s, gens] with the generators in sympy's own
    order, and the gens are ejected into the domain: no re-expansion and
    no domain search, which were 9 s of a 9.2 s Poly() on an 8-stage
    ladder. None for anything else -- rational or float coefficients
    included: there together() clears the denominators into integer
    polynomials that the minimal-root extraction relies on, and the
    caller takes that general path."""
    mons = _monomials(expr)
    if mons is not None:
        from sympy.polys.polyutils import _sort_gens

        gens = _sort_gens([x for x in set().union(*(p for _c, p in mons))
                           if x != s])
        acc: dict[tuple, int] = {}
        for c, p in mons:
            key = (p.get(s, 0),) + tuple(p.get(g, 0) for g in gens)
            acc[key] = acc.get(key, 0) + c
        acc = {k: v for k, v in acc.items() if v}
        if not acc:
            return sp.Poly(0, s)
        if not gens:
            return sp.Poly.from_dict(acc, s, domain=sp.ZZ)
        return sp.Poly.from_dict(acc, s, *gens, domain=sp.ZZ).eject(*gens)
    return None


@dataclass
class TransferFunction:
    expr: sp.Expr                  # N(s)/D(s), cancelled
    values: dict[str, float] = field(default_factory=dict)
    symbols: dict[str, sp.Symbol] = field(default_factory=dict)
    s: sp.Symbol = S
    #: the ring polynomials a direct solve built `expr` from
    #: (polydet.RingForm). The numeric readers, the term count and the
    #: free symbols read them instead of the expression while `expr` is
    #: still the expression they belong to; a copy with another
    #: expression (dataclasses.replace) falls back to it. Not pickled.
    ring: object = field(default=None, repr=False, compare=False)

    def _ring_form(self):
        """The ring form, when it still belongs to `expr`."""
        form = self.ring
        return form if form is not None and form.expr is self.expr else None

    @property
    def free_symbols(self) -> set:
        """expr.free_symbols, read from the ring form when there is one:
        the walk over a large expression took 1.2 s on the 129 362
        terms of the Miller fixture's answer."""
        form = self._ring_form()
        if form is None:
            return self.expr.free_symbols
        return form.free_symbols()

    def n_terms(self) -> int | None:
        """Terms of the expanded numerator and denominator when the ring
        form holds them, else None (count num_den instead)."""
        form = self._ring_form()
        return None if form is None else form.n_terms()

    @cached_property
    def num_den(self) -> tuple[sp.Poly, sp.Poly]:
        # A solve returns its answer as polynomial over polynomial already;
        # there sympy's together() and Poly(expr, s) are the cost, not the
        # answer: Poly parses every term to find its generators and took
        # 9 s for the 1597 s-free terms of an 8-stage ladder (624 s at 10
        # stages) after a 0.08 s solve. Splitting the expanded terms by
        # their power of s and building from the dict is the same Poly,
        # domain included, in a tenth of the time. Anything not in that
        # form takes the general path.
        s = self.s
        n, d = sp.fraction(self.expr)
        pn, pd = _poly_in(n, s), _poly_in(d, s)
        if pn is None or pd is None:              # not yet expanded
            n, d = sp.expand(n), sp.expand(d)
            pn, pd = _poly_in(n, s), _poly_in(d, s)
        if pn is None or pd is None:
            n, d = sp.fraction(sp.together(self.expr))
            return sp.Poly(sp.expand(n), s), sp.Poly(sp.expand(d), s)
        return pn, pd

    def __getstate__(self):
        # derived caches (expanded polynomials, exact coefficients,
        # rooted spectra) can dwarf the expression itself -- the engine
        # ships Results holding a tf across the process pipe, so strip
        # what any receiver can recompute
        # The ring form is dropped too: FLINT polynomials do not pickle,
        # and sent as term data they cost the receiver a rebuild about
        # as long as the read they would save. It reads from `expr`.
        d = dict(self.__dict__)
        for k in ("num_den", "_exact_coeffs", "_minimal_pz",
                  "_minimal_exact", "_closed_loop_roots", "_dc_gain",
                  "_step_responses", "ring"):
            d.pop(k, None)
        return d

    def dc_gain(self) -> sp.Expr:
        """H(0) as an expression in the kept symbols, simplified once and
        cached: a solve reads it for its value, its LaTeX and its
        designer form, and on a hybrid result the simplify is the cost.
        A ratio with no symbol left is already in lowest terms and is
        returned as it is. For the number alone use dc_value(), which
        never simplifies."""
        got = self.__dict__.get("_dc_gain")
        if got is None:
            got = self.__dict__["_dc_gain"] = self._dc_gain_uncached()
        return got

    def _dc_gain_uncached(self) -> sp.Expr:
        n, d = self.num_den
        if d.eval(0) == 0:
            return sp.zoo
        try:
            r = n.eval(0) / d.eval(0)
            if not (sp.sympify(r).free_symbols - {self.s}):
                return r
            return sp.simplify(r)
        except ZeroDivisionError:
            # a denormal float DC coefficient passes the != 0 guard
            # but still divides as zero in mpmath (seen on a reduced
            # series-port impedance whose DC path is truly open)
            return sp.zoo
        except OverflowError:
            # without python-flint, sympy's simplify walks factorint
            # over the giant exact integers of a full-circuit DC
            # ratio and overflows converting an mpz to float; the
            # unsimplified quotient is exact and serves every caller
            return n.eval(0) / d.eval(0)

    def dc_value(self) -> complex:
        """H(0) at the operating point as a number, NaN when the
        response has no DC value. n(0) and d(0) are substituted and
        divided in exact arithmetic, then converted: no simplify, and no
        overflow when both are integers past float range."""
        nan = complex(float("nan"), float("nan"))
        ec = self._exact_coeffs if self._ring_form() is not None else None
        if ec is not None:
            # the ring form's exact coefficients, which poles() reads
            # too: H(0) is their ratio, rounded once
            n0, d0 = ec[0][-1], ec[1][-1]
            if d0 == 0:
                return nan
            try:
                v = complex(float(n0 / d0))
            except (OverflowError, ValueError):
                return nan
            return v if np.isfinite(v) else nan
        n, d = self.num_den
        subs = self._subs_map()
        n0 = sp.sympify(n.eval(0)).xreplace(subs)
        d0 = sp.sympify(d.eval(0)).xreplace(subs)
        try:
            if sp.N(d0, 30) == 0:
                return nan
            v = complex(sp.N(n0 / d0, 30))
        except (TypeError, ValueError, ZeroDivisionError):
            return nan
        return v if np.isfinite(v) else nan

    def _subs_map(self) -> dict:
        return {
            self.symbols[name]: sp.Float(val)
            for name, val in self.values.items()
            if name in self.symbols
        }

    def numeric_expr(self) -> sp.Expr:
        """The TF with every known symbol replaced by its numeric value."""
        e = self.expr.xreplace(self._subs_map())
        free = e.free_symbols - {self.s}
        if free:
            raise MnaError(f"no numeric value for symbols: {sorted(map(str, free))}")
        return e

    def numeric(self, f):
        """Evaluate the TF at frequency array f (Hz) -> complex ndarray.

        Reads the minimal factored form whenever the exact route can
        serve, and the assembled expression (numeric_direct) only when
        it cannot: a symbol without a value, a degree over the rooting
        cap, coefficients that refuse exact conversion. The factored
        read is well conditioned everywhere; the direct one cancels
        catastrophically once |H| is small against its own terms
        (an LDO's numeric loop gain read up to 25 dB wrong
        where |T| was 60 dB below 0 dB). The first call roots the
        polynomials, which poles()/zeros() share and cache; later calls
        are a numpy pass."""
        out = self._numeric_factored(f)
        return self.numeric_direct(f) if out is None else out

    def numeric_direct(self, f):
        """float64 evaluation of the assembled expression at f (Hz): no
        rooting, so it is the cheap read for an inner loop over many
        small candidate forms (simplify), and the raw arithmetic a test
        can probe. Not safe on a big assembled rational where |H| is
        small against its terms; numeric() is."""
        return numeric_eval(self.numeric_expr(), self.s, f)

    def _float_coeffs(self, poly: sp.Poly) -> list[complex]:
        # normalize by the largest-magnitude coefficient so conversion to
        # float64 is safe even when the raw integers have hundreds of digits;
        # polynomial roots are invariant to an overall scale factor
        subs = self._subs_map()
        coeffs = [c.xreplace(subs) for c in poly.all_coeffs()]
        mags = [abs(c) for c in coeffs if c != 0]
        if not mags:
            return [complex(c) for c in coeffs]
        scale = max(mags)
        return [complex((c / scale).evalf()) for c in coeffs]

    def _roots_rad(self, poly: sp.Poly) -> np.ndarray:
        """Roots of an exact-coefficient polynomial, in rad/s: values
        substituted, then the shared frequency-scaled rooting."""
        subs = self._subs_map()
        return scaled_roots([c.xreplace(subs) for c in poly.all_coeffs()])

    @cached_property
    def _exact_coeffs(self):
        """Exact-Rational coefficient lists (num, den) of the assembled
        rational -- the float values substituted as their own binary
        rationals, so hybrid and numeric routes see the SAME
        polynomial. None when a symbol has no value or a coefficient
        refuses exact conversion; every consumer then falls back to
        the float path. A direct solve's ring form gives the same lists
        through FLINT, without reading the expression."""
        form = self._ring_form()
        if form is not None:
            try:
                values = {self.symbols[name]: sp.Rational(val)
                          for name, val in self.values.items()
                          if name in self.symbols}
                got = form.coeffs(self.s, values)
            except Exception:                     # noqa: BLE001
                return None
            if got is not NotImplemented:
                return got
        try:
            num, den = self.num_den
            subs = {self.symbols[name]: sp.Rational(val)
                    for name, val in self.values.items()
                    if name in self.symbols}
            cn = [sp.nsimplify(c.xreplace(subs), rational=True)
                  for c in num.all_coeffs()]
            cd = [sp.nsimplify(c.xreplace(subs), rational=True)
                  for c in den.all_coeffs()]
            if not all(isinstance(c, sp.Rational) for c in cn + cd):
                return None
            return cn, cd
        except Exception:                         # noqa: BLE001
            return None

    @cached_property
    def _minimal_pz(self) -> tuple[np.ndarray, np.ndarray]:
        """(zeros, poles) of the MINIMAL form, in rad/s.

        The assembled rational is not minimal: the Tian/Eq.30 loop
        gain carries pole/zero pairs that cancel to 1e-57 relative --
        assembly artifacts, not circuit singularities -- and they
        surfaced as GHOST roots in the ledger and the sensitivity
        maps, sending the designer to investigate nothing (field
        case: a p/z/p triple at one frequency, '100% one node').
        Both exact polynomials root at high precision, and any pair
        closer than 1e-9 relative is cancelled. Falls back to the
        float rooting uncancelled when the exact path cannot serve;
        `_minimal_exact` records which route served."""
        ec = self._exact_coeffs
        if ec is not None:
            try:
                out = minimal_pz(*ec)
                self._minimal_exact = True
                return out
            except Exception:                     # noqa: BLE001
                pass
        self._minimal_exact = False
        num, den = self.num_den
        return (self._roots_rad(num), self._roots_rad(den))

    def numeric_hp(self, f, dps: int | None = None):
        """High-precision direct read: exact-coefficient Horner on the
        expanded rational, per point. Independent of the rooting, so
        the margin ledger's certificate residual stays a REAL check
        of roots + cancellation + bookkeeping. Falls back to
        numeric() when the exact coefficients cannot serve. Meant for
        a handful of points, not a plot grid."""
        import mpmath as mp

        ec = self._exact_coeffs
        if ec is None:
            return self.numeric(f)
        cn, cd = ec
        if dps is None:
            dps = max(50, 2 * (len(cd) - 1))
        out = []
        with mp.workdps(dps):
            for fhz in np.atleast_1d(np.asarray(f, dtype=float)):
                sval = mp.mpc(0, 2 * mp.pi * fhz)
                nv = mp.mpc(0)
                for c in cn:
                    nv = nv * sval + mp.mpf(c.p) / mp.mpf(c.q)
                dv = mp.mpc(0)
                for c in cd:
                    dv = dv * sval + mp.mpf(c.p) / mp.mpf(c.q)
                out.append(complex(nv / dv) if dv != 0
                           else complex("nan"))
        return np.asarray(out, dtype=complex)

    def numeric_min(self, f):
        """The factored read under its first name; numeric() is the
        same read now. Kept for the callers that asked for it by name."""
        return self.numeric(f)

    def _numeric_factored(self, f):
        """Evaluate from the minimal factored form, in log space --
        well conditioned everywhere, where float64 evaluation of the
        assembled expression cancels catastrophically once the
        function value is small against its own terms (field case:
        the folded-cascode loop gain read up to 25 dB and 179 deg
        wrong wherever |T| < 0 dB, and the ledger anchor absorbed
        the error into PM/GM). Reuses the cached exact roots, so
        after poles()/zeros() this costs a numpy pass. Returns None
        when the exact route cannot serve; the caller then reads the
        assembled expression."""
        import mpmath as mp

        ec = self._exact_coeffs
        if ec is None:
            return None
        try:
            zs, ps = self._minimal_pz
        except Exception:                         # noqa: BLE001
            return None
        if not getattr(self, "_minimal_exact", False):
            return None
        cn, cd = ec
        if cn[0] == 0 or cd[0] == 0:
            return None
        k = cn[0] / cd[0]
        lk10 = float(mp.log(mp.mpf(abs(k.p)) / mp.mpf(k.q), 10))
        kang = 0.0 if k > 0 else 180.0
        fvec = np.atleast_1d(np.asarray(f, dtype=float))
        w = 2j * np.pi * fvec
        lm = np.full(fvec.shape, lk10)
        ang = np.full(fvec.shape, kang)
        with np.errstate(divide="ignore", invalid="ignore"):
            for r in np.asarray(zs, dtype=complex):
                d = w - r
                lm += np.log10(np.abs(d))
                ang += np.degrees(np.angle(d))
            for r in np.asarray(ps, dtype=complex):
                d = w - r
                lm -= np.log10(np.abs(d))
                ang -= np.degrees(np.angle(d))
        lm = np.clip(lm, -300.0, 300.0)
        return 10.0 ** lm * np.exp(1j * np.radians(ang))

    def poles(self) -> np.ndarray:
        """Numeric poles in Hz (complex), sorted by magnitude — of the
        MINIMAL form: assembly-artifact pole/zero pairs cancelled."""
        r = self._minimal_pz[1] / (2 * np.pi)
        return r[np.argsort(np.abs(r))]

    def zeros(self) -> np.ndarray:
        r = self._minimal_pz[0] / (2 * np.pi)
        return r[np.argsort(np.abs(r))]

    def step_response(self, fmin: float | None = None):
        """The response to a unit step as the sum of the natural modes,
        each with its amplitude: y(t), the settling error, the settling
        time and the mode that sets it; see analysis/stepresponse.py.
        fmin (Hz) freezes the roots below it, for a response with no DC
        value of its own. Returns a StepResponse."""
        from ..analysis.stepresponse import step_response

        cache = self.__dict__.setdefault("_step_responses", {})
        if fmin not in cache:
            cache[fmin] = step_response(self, fmin=fmin)
        return cache[fmin]

    def step(self, t, fmin: float | None = None) -> np.ndarray:
        """y(t) for a unit step at t = 0, t in seconds."""
        return self.step_response(fmin=fmin).y(t)

    def settling_time(self, eps: float = 1e-3,
                      fmin: float | None = None) -> float:
        """The time after which the step response stays within eps of
        its final value, relative to the step it makes."""
        return self.step_response(fmin=fmin).settling_time(eps)

    def drop(self, poles=(), zeros=()):
        """The function without these poles and zeros, Hz or designer-form
        lines such as "pole 1": a doublet dropped as a hand analysis drops
        it, each side read as the product of its runs of coefficients. See
        analysis/reduction.py. Returns a Reduction, whose .tf is the
        function."""
        from ..analysis.reduction import drop_roots

        return drop_roots(self, poles=poles, zeros=zeros)

    def leading(self, large=(), small=(), limit: bool = False):
        """The leading part under a stated dominance: the symbols named
        `large` large and those named `small` small. By default each
        coefficient of each power of s keeps its leading terms, the
        hand analyst's "g_m r_o >> 1"; limit=True takes the limit of
        the whole function, which must be finite. See
        analysis/dominance.py. Returns a TransferFunction."""
        from ..analysis.dominance import leading_part

        return leading_part(self, large=large, small=small, limit=limit)

    def dominance(self, **kwargs):
        """The dominance a hand analysis would state, found from the
        values: which symbols may be taken large or small with the leading
        part still within tolerance, and the limit of the whole function
        under it. See analysis/dominance.py. Returns a Dominance."""
        from ..analysis.dominance import find_dominance

        return find_dominance(self, **kwargs)

    def in_terms(self, defs: dict | None = None, **kw):
        """The function in named quantities, H.in_terms(f1="Gm1/Cm1"): each
        name replaces one symbol of its definition, a transconductance
        first; a value (expression, symbol) says which. See
        analysis/design.py. Returns a TransferFunction."""
        from ..analysis.design import in_terms

        return in_terms(self, {**(defs or {}), **kw})

    def constrain(self, relations: dict, values: dict | None = None):
        """Relations between symbols put in, such as {"Rc": "1/Gm2"} or
        {"Gm3": "K*Gm2"} with K a new parameter: the form a design
        equation is written in. See analysis/design.py. Returns a
        TransferFunction."""
        from ..analysis.design import constrain

        return constrain(self, relations, values)

    def simplify(self, **kwargs):
        """Numeric-guided pruning within an error budget; see
        analysis/simplify.py. Returns a SimplifiedTF."""
        from ..analysis.simplify import simplify_tf

        return simplify_tf(self, **kwargs)


def tf_free_symbols(tf) -> set:
    """The free symbols of a TransferFunction's expression, read from
    its ring form when it has one (TransferFunction.free_symbols); any
    other TF-like object (a SimplifiedTF) through its expression."""
    if isinstance(tf, TransferFunction):
        return tf.free_symbols
    return tf.expr.free_symbols


def scaled_roots(coeffs) -> np.ndarray:
    """Roots of the polynomial with sympy-number `coeffs` (highest power
    first), via FREQUENCY SCALING. A full-circuit polynomial can span
    more decades than float64 holds: normalized by its largest
    coefficient, the leading term lands denormal (np.roots then divides
    the companion matrix by it -- LinAlgError on a 36th-order stb loop
    gain) or underflows to exact zero (np.roots strips it: the fastest
    or SLOWEST roots silently lost -- pole_participation dropped the fc
    dominant pole this way and proposed shunt compensation at the wrong
    nodes). Rooting in sigma = s/w0 with w0 = (|c_0|/|c_N|)^(1/N)
    balances the ladder's ends; the middle never overflows, and terms
    below 1e-308 of the max are genuinely negligible. ONE rooting for
    every consumer: TransferFunction.poles()/zeros() and the analysis
    screens."""
    coeffs = [c if isinstance(c, sp.Basic) else sp.sympify(c)
              for c in coeffs]
    # is_zero, not == 0: sympy's Float(0.0) compares UNEQUAL to the
    # exact zero (a simplified numerator's pruned coefficient), and
    # a missed zero sends log to zoo below
    while coeffs and coeffs[0].is_zero:           # zero leading
        coeffs.pop(0)
    n_origin = 0
    while coeffs and coeffs[-1].is_zero:          # roots at s = 0
        coeffs.pop()
        n_origin += 1
    deg = len(coeffs) - 1
    if deg < 1:
        return np.zeros(n_origin, dtype=complex)
    if any(not c.is_real for c in coeffs):        # not a real circuit:
        mags = [sp.Abs(c) for c in coeffs if not c.is_zero]
        scale = max(mags)                          # the legacy path
        r = np.roots([complex((c / scale).evalf()) for c in coeffs])
        return np.concatenate([r, np.zeros(n_origin)])
    # FAST BULK PATH -- sympy logs are only NEEDED when a coefficient
    # cannot survive float64 (paying log.evalf per coefficient of
    # every rooting doubled the compensation screen: ~400 sizing
    # rootings per candidate, ~40 coefficients each). When every
    # coefficient converts faithfully, the whole scaling is numpy;
    # a nonzero coefficient underflowing to 0.0 falls through.
    try:
        arr = np.array([float(c) for c in coeffs], dtype=float)
    except (OverflowError, TypeError):
        arr = None
    if arr is not None and np.all(np.isfinite(arr)) and \
            all(coeffs[i].is_zero for i in np.nonzero(arr == 0.0)[0]) and \
            np.all((arr == 0.0) | (np.abs(arr) >= np.finfo(float).tiny)):
        # NORMAL floats only: a denormal (the 40-pole ladder's leading
        # coefficient) keeps a handful of mantissa bits and cost 6e-4
        # relative error on the fast poles -- those go the exact way
        mask = arr != 0.0
        logs_v = np.full(len(arr), -np.inf)
        logs_v[mask] = np.log10(np.abs(arr[mask]))
        log_w0 = (logs_v[-1] - logs_v[0]) / deg
        sc = logs_v + (deg - np.arange(len(arr))) * log_w0
        top = sc[mask].max()
        vals_v = np.zeros(len(arr))
        vals_v[mask] = (np.sign(arr[mask])
                        * 10.0 ** np.minimum(sc[mask] - top, 0.0))
        r = np.roots(vals_v) * 10.0 ** log_w0
        return np.concatenate([r, np.zeros(n_origin, dtype=complex)])

    # arbitrary-precision path: the exact values may not convert to
    # float64 at all (interior zeros stay zeros)
    logs = [None if c.is_zero
            else float(sp.log(sp.Abs(c), 10).evalf(15)) for c in coeffs]
    log_w0 = (logs[-1] - logs[0]) / deg
    scaled = [None if lg is None else lg + (deg - i) * log_w0
              for i, lg in enumerate(logs)]
    top = max(lg for lg in scaled if lg is not None)
    vals = [0.0 if lg is None
            else (1.0 if c > 0 else -1.0) * 10.0 ** min(lg - top, 0.0)
            for c, lg in zip(coeffs, scaled)]
    sigma = np.roots(np.asarray(vals, dtype=float))
    r = sigma * 10.0 ** log_w0
    return np.concatenate([r, np.zeros(n_origin, dtype=complex)])


def _mp_scaled_polyroots(coeffs, dps: int = 50) -> np.ndarray:
    """High-precision roots of an EXACT-rational-coefficient polynomial
    (highest power first), frequency-scaled like scaled_roots so a
    many-decade ladder conditions well. Verified against 60-digit
    ground truth on the miller stb loop (float64 was ~7 digits there;
    the point of this path is the CANCELLATION test in minimal_pz,
    which float noise would blur)."""
    import mpmath as mp

    coeffs = [sp.nsimplify(c, rational=True) for c in coeffs]
    while coeffs and coeffs[0] == 0:              # zero leading
        coeffs.pop(0)
    n_origin = 0
    while coeffs and coeffs[-1] == 0:             # roots at s = 0
        coeffs.pop()
        n_origin += 1
    deg = len(coeffs) - 1
    if deg < 1:
        return np.zeros(n_origin, dtype=complex)
    if deg > 80:
        raise ValueError(f"degree {deg} over the mp rooting cap")
    with mp.workdps(dps):
        vals = [mp.mpf(c.p) / mp.mpf(c.q) for c in
                (sp.Rational(c) for c in coeffs)]
        log_w0 = (mp.log(abs(vals[-1]), 10)
                  - mp.log(abs(vals[0]), 10)) / deg
        w0 = mp.mpf(10) ** log_w0
        sig = [v * w0 ** (deg - i) for i, v in enumerate(vals)]
        top = max(abs(v) for v in sig)
        r = mp.polyroots([v / top for v in sig],
                         maxsteps=200, extraprec=300)
        out = np.array([complex(x * w0) for x in r], dtype=complex)
    return np.concatenate([out, np.zeros(n_origin, dtype=complex)])


def minimal_pz(num_coeffs, den_coeffs, *,
               cancel_rtol: float = 1e-9) -> tuple[np.ndarray, np.ndarray]:
    """(zeros, poles) in rad/s of the MINIMAL rational: both exact
    polynomials rooted at high precision, then every zero/pole pair
    closer than `cancel_rtol` RELATIVE removed as one -- an assembly
    artifact, not a circuit singularity. The two populations are
    decades apart: exact cancellations measure ~1e-57 relative,
    genuine doublets ~5e-3, so the threshold cannot misfire."""
    zs = list(_mp_scaled_polyroots(num_coeffs))
    ps = list(_mp_scaled_polyroots(den_coeffs))
    pairs = []
    for i, z in enumerate(zs):
        for j, p in enumerate(ps):
            rel = abs(z - p) / max(abs(z), abs(p), 1.0)
            if rel < cancel_rtol:
                pairs.append((rel, i, j))
    pairs.sort()
    zi_used, pj_used = set(), set()
    for _rel, i, j in pairs:                      # greedy nearest-first
        if i in zi_used or j in pj_used:
            continue
        zi_used.add(i)
        pj_used.add(j)
    zeros = np.array([z for i, z in enumerate(zs) if i not in zi_used],
                     dtype=complex)
    poles = np.array([p for j, p in enumerate(ps) if j not in pj_used],
                     dtype=complex)
    return zeros, poles


def numeric_eval(expr: sp.Expr, s: sp.Symbol, f) -> np.ndarray:
    """Evaluate a frequency-domain expression at f (Hz) -> complex ndarray.

    Fast numpy evaluation; for large circuits whose exact integer
    coefficients overflow float64 (a 40-device amplifier's determinant has
    coefficients with hundreds of digits), falls back to
    arbitrary-precision mpmath per point -- the RATIO is O(gain) and fits
    even when the numerator and denominator separately do not. Shared, so
    every consumer inherits the fallback instead of rediscovering the
    overflow."""
    fvec = np.atleast_1d(np.asarray(f, dtype=float))
    w = 2j * np.pi * fvec

    def _shape(o):                           # broadcast s-independent TFs
        o = np.asarray(o, dtype=complex)
        return o if o.shape == w.shape else np.full(w.shape, complex(o))

    # a degenerate expression (zoo/nan from e.g. an over-aggressive prune
    # candidate whose denominator collapsed) is a BAD VALUE, not a crash:
    # NaNs make every caller's error metric infinite, so the candidate is
    # rejected and the caller backs off. Lambdify would instead die with
    # KeyError('ComplexInfinity') deep in its printer.
    if expr.has(sp.zoo, sp.nan, sp.oo, -sp.oo):
        return np.full(w.shape, complex("nan"))

    try:
        fn = sp.lambdify(s, expr, "numpy")
        out = _shape(fn(w))
        mask = fvec != 0
        if mask.any() and not np.all(np.isfinite(out[mask])):
            raise OverflowError
    except (OverflowError, TypeError, ValueError, KeyError):
        import mpmath

        fn = sp.lambdify(s, expr, "mpmath")
        with mpmath.workdps(50):
            out = _shape([complex(fn(mpmath.mpc(0, wi.imag))) for wi in w])
    return out


def _det(M: sp.Matrix) -> sp.Expr:
    """Determinant via DomainMatrix (fast structured-domain arithmetic, e.g.
    QQ[s, gm_M1, ...]); falls back to Berkowitz on exotic entries."""
    try:
        from sympy.polys.matrices import DomainMatrix

        dM = DomainMatrix.from_Matrix(M)
        if not dM.domain.is_Field:
            dM = dM.to_field()
        return dM.domain.to_sympy(dM.det())
    except Exception:
        return M.det(method="berkowitz")


def _direct_job(A: sp.Matrix, rhs: list, outputs: list[int],
                system: MnaSystem, max_minors: int | None = None,
                unit_columns: list = ()):
    """The planned expansion by minors for A x = rhs (engine/polydet.py),
    or None when the matrix does not fit it: entries that are not
    polynomials, or a plan past the budget."""
    from .polydet import CramerJob, PolyDetUnsupported

    recip = tuple(system.symbols[n] for n in system.reciprocal
                  if n in system.symbols)
    try:
        return CramerJob(A, rhs, outputs, recip, max_minors,
                         unit_columns)
    except PolyDetUnsupported:
        return None


def _job_exprs(job, progress=None) -> list[sp.Expr] | None:
    """The job's answers, or None when the expansion outgrew the memory
    a direct solve may add to this process (interp.direct_memory_budget:
    2 GB, or what a cgroup limit leaves)."""
    from .interp import direct_memory_budget
    from .polydet import PolyDetMemory

    job.mem_budget = direct_memory_budget()
    try:
        pairs, singular = job.solve(progress)
    except PolyDetMemory:
        return None
    if singular:
        raise MnaError("singular MNA matrix: floating node or short loop?")
    exprs = [n / d for n, d in pairs]
    # each ring form is bound to its expression when that expression
    # splits back into the pair it was built from, the pair num_den
    # would read: then both routes read the same polynomials. Equal, not
    # always the same object: sympy's cache can return an earlier
    # 1/D, whose D is an equal copy
    for e, (n, d), form in zip(exprs, pairs, job.forms or ()):
        if form is not None:
            fn, fd = sp.fraction(e)
            if (fn is n or fn == n) and (fd is d or fd == d):
                form.expr = e
    return exprs


def _job_forms(job, exprs) -> list:
    """The job's ring form for each of `exprs`, or None where there is
    none bound to it (polydet.RingForm)."""
    forms = list(getattr(job, "forms", None) or ())
    forms += [None] * (len(exprs) - len(forms))
    return [f if f is not None and f.expr is e else None
            for e, f in zip(exprs, forms)]


def _cramer_direct(A: sp.Matrix, rhs: list, outputs: list[int],
                   system: MnaSystem, progress=None
                   ) -> tuple[list, dict, list]:
    """(exprs, record, forms): x_k = N_k/D for each (rhs, output) pair
    over one matrix, cancelled, the expansion's record -- empty when the
    fraction-field fallback served -- and the ring form of each answer
    (polydet.RingForm, None where there is none).

    The solve runs over the polynomial ring QQ[s, symbols] (engine/
    polydet.py): expansion by minors along the sparsest line, one GCD at
    the end. The fraction-field determinant it replaces paid a
    multivariate GCD per operation and did not finish a 3-node circuit
    with 19 symbols in ten minutes; it stays as the fallback for
    matrices the expansion declines (a plan past polydet.MAX_MINORS, or
    entries that are not polynomials).

    An expansion that outgrows its memory budget is an error, not a
    fallback: the answer is then too large for this process whatever
    computes it, and the field route would only take longer to fail."""
    job = _direct_job(A, rhs, outputs, system)
    if job is not None:
        exprs = _job_exprs(job, progress)
        if exprs is None:
            raise MnaError(
                f"the symbolic answer outgrew the memory a direct solve "
                f"may use ({job.mem_budget / 2 ** 30:.2g} GB; "
                f"CIN_DIRECT_MEMORY_GB sets it): keep fewer symbols "
                f"symbolic")
        return exprs, _job_record(job), _job_forms(job, exprs)
    den = _det(A)
    if den == 0:
        raise MnaError("singular MNA matrix: floating node or short loop?")
    out = []
    for z, k in zip(rhs, outputs):
        Ak = A.copy()
        Ak[:, k] = z
        out.append(sp.cancel(_det(Ak) / den))
    return out, {}, [None] * len(out)


def _job_record(job) -> dict:
    """What a finished expansion adds to the solve record: its sizes and
    the seconds of each phase, the observations the direct-path time
    model learns from (analysis/direct_cost.py)."""
    return dict(job.stats, minors=job.n_minors, n_eff=job.n_eff,
                products=job.n_products)


def cheap_direct_job(system: MnaSystem, keep, rhs: list,
                     outputs: list[int], unit_columns: list = ()):
    """The auto selector for hybrid solves, the single source of truth
    that analysis.estimate mirrors: the planned direct expansion when
    its plan fits the budget, else None and the interpolation solver
    runs.

    The interpolation solver evaluates a dense grid of numeric
    determinants, PROD (stamp count + 1) points over the kept symbols,
    and pays for a worker pool; the expansion by minors pays per
    distinct minor of the sparse matrix, whatever the number of
    symbols. The plan is walked on the sparsity pattern with a budget
    of HYBRID_PLAN_MINORS before any arithmetic, is shared by every
    solve and estimate of the same circuit, and a pattern that passed
    the budget is remembered, so asking costs little.

    A forced probe backend (interp.PROBE_BACKEND, CIN_PROBE_BACKEND) is
    a request for the interpolation solver and is honoured."""
    from .interp import _probe_backend
    from .polydet import HYBRID_PLAN_MINORS

    if is_all(keep) or _probe_backend() != "auto":
        return None
    subs, kept_names = hybrid_split(system, keep)
    if not kept_names:
        return None                  # all-numeric: the s-sweep path
    return _direct_job(system.A.xreplace(subs), rhs, outputs, system,
                       max_minors=HYBRID_PLAN_MINORS,
                       unit_columns=unit_columns)


def _unknown_index(system: MnaSystem, output) -> int:
    if isinstance(output, int):                 # raw unknown index: node OR
        k = output                              # branch current (loop gain)
        if not 0 <= k < system.A.rows:
            raise MnaError(f"output index {k} out of range")
        return k
    if output not in system.node_index:
        raise MnaError(f"output node {output!r} not found (or it is ground)")
    return system.node_index[output]


def _record_direct(method: str, t0: float, batch: int = 1, **extra) -> None:
    """Timed and RECORDED, so the GUI's backend note can never attach a
    stale solver time to a run the direct path served."""
    import time as _time

    try:
        from .interp import _record_solve

        _record_solve(backend="direct", backend_requested=method,
                      fell_back=False, reduced=False, batch=batch,
                      grid_K=0, L=0, n_dense_dets=0,
                      wall_s=_time.perf_counter() - t0, **extra)
    except Exception:                            # noqa: BLE001
        pass                     # telemetry, never a reason to fail


def hybrid_split(
    system: MnaSystem, keep: list[str]
) -> tuple[dict, list[str]]:
    """Split symbols for hybrid mode: exact-Rational substitutions for
    non-kept symbols, plus the list of kept symbol names.

    Every `keep` entry (raw or sanitize()d) must match at least one symbol by
    exact name or owning-instance suffix; unmatched entries raise MnaError
    rather than being silently substituted away."""
    forms = {k: {k, sanitize(k)} for k in keep}
    subs: dict = {}
    kept_names: list[str] = []
    missing = []
    matched: set[str] = set()
    for name, symb in system.symbols.items():
        hit = False
        for k, fs in forms.items():
            if name in fs or any(name.endswith("_" + f) for f in fs):
                matched.add(k)
                hit = True
        if hit:
            kept_names.append(name)
            continue
        if name in system.values:
            subs[symb] = sp.Rational(repr(system.values[name]))
        else:
            missing.append(name)
    unmatched = [k for k in keep if k not in matched]
    if unmatched:
        parts = {p for k in unmatched for p in sanitize(k).split("_") if p}
        cands = sorted((n for n in system.symbols
                        if any(p in n for p in parts)),
                       key=lambda n: (-sum(p in n for p in parts), n))
        raise MnaError(
            f"keep entries matched no symbol: {unmatched}. Symbols are named "
            f"param_instance (e.g. 'gm_MN0', not 'MN0.gm'); an instance name "
            f"alone keeps all its symbols. Close matches: {cands[:6]}")
    if missing:
        raise MnaError(f"hybrid mode: no numeric value for {sorted(missing)}")
    return subs, kept_names


def numeric_subs(system: MnaSystem, what: str = "numeric matrix") -> dict:
    """Every symbol of `system` to its value as an exact Rational.

    The one value conversion of the numeric system matrix:
    sp.Rational(repr(v)), the shortest decimal that round-trips the
    float, so the matrix is exact and its float64 image is the value
    itself. hybrid_split(system, []) converts the same way, which is
    what lets the probe of the solve estimate and the solve share their
    determinant cache. `what` names the caller in the error raised for
    a symbol without a value."""
    subs: dict = {}
    missing = []
    for name, symb in system.symbols.items():
        v = system.values.get(name)
        if v is None:
            missing.append(name)
        else:
            subs[symb] = sp.Rational(repr(v))
    if missing:
        raise MnaError(f"{what}: no numeric value for {sorted(missing)}")
    return subs


def numeric_A(system: MnaSystem, what: str = "numeric matrix") -> sp.Matrix:
    """The system matrix with every element at its value: exact
    Rationals and s, through numeric_subs. The one builder behind the
    numeric loop-gain reads, the compensation screens and the solve
    estimate."""
    return system.A.xreplace(numeric_subs(system, what))


def _names_every_symbol(system: MnaSystem, keep) -> bool:
    """True when a keep list leaves nothing to substitute: the solve it
    asks for is the fully symbolic one, spelled by name. It then belongs
    on the direct path like keep=ALL -- the interpolation grid doubles
    with every kept symbol (5.2e5 points for the 19 symbols of a
    three-transistor hand model) while the expansion by minors does not
    care how many symbols the entries carry."""
    if is_all(keep) or not system.symbols:
        return False
    subs, kept_names = hybrid_split(system, keep)
    return bool(kept_names) and not subs


def unit_replaced(A: sp.Matrix, reps) -> sp.Matrix:
    """A with column c replaced by the unit vector e_r, for each (c, r)
    in reps."""
    Ak = A.copy()
    for c, r in reps:
        Ak[:, c] = sp.zeros(A.rows, 1)
        Ak[r, c] = 1
    return Ak


def _zero_den() -> MnaError:
    return MnaError("the denominator of the determinant ratio is "
                    "identically zero")


def _job_ratio(job, num, den, progress=None, note=None):
    """N/D from a planned expansion, or None when it outgrew the memory a
    direct solve may add to the process."""
    from .interp import direct_memory_budget
    from .polydet import PolyDetMemory
    from ..phases import COMBINING, announce

    job.mem_budget = direct_memory_budget()
    try:
        pair, singular = job.combination(
            num, den, progress, combining=lambda: announce(note, COMBINING))
    except PolyDetMemory:
        return None
    except ValueError:
        raise _zero_den() from None
    if singular:
        raise MnaError("singular MNA matrix: floating node or short loop?")
    return pair[0] / pair[1]


def _rep_ratio(system: MnaSystem, kept: list[str], gens: list,
               reps: dict, num, den) -> sp.Expr:
    """N/D from the interpolated determinants (interp.interp_dets), in
    the ring of engine/polydet: the linear combination, one gcd, and the
    kept resistances turned back from u = 1/R."""
    from .polydet import (_make_ring, cancelled_terms, linear_ratio,
                          scaled_pair, terms_to_sympy, unflip_terms)

    ring = _make_ring([f"x{i}" for i in range(len(gens))])
    values = {k: ring.from_terms(list(rep.items()))
              for k, rep in reps.items()}
    nd = linear_ratio(ring, values, num, den)
    if nd is None:
        raise _zero_den()
    tn, td = cancelled_terms(ring, *nd)
    if not tn:
        return sp.Integer(0)
    flip = [1 + i for i, n in enumerate(kept) if n in system.reciprocal]
    tn, td = scaled_pair(*unflip_terms(flip, tn, td))
    out_gens = [S] + [system.symbols[n] for n in kept]
    powers: dict = {}
    return (terms_to_sympy(tn, out_gens, powers)[0]
            / terms_to_sympy(td, out_gens, powers)[0])


def solve_det_ratio(system: MnaSystem, num, den, keep=ALL,
                    method: str = "auto", progress=None,
                    note=None) -> sp.Expr:
    """N/D as one exact expression, cancelled, where N and D are integer
    combinations [(coefficient, reps), ...] of determinants of the
    system matrix with columns replaced by unit vectors: reps is a tuple
    of (column, row) pairs, each putting e_row in that column, and ()
    is the matrix itself.

    A quantity read from several solves of one matrix and combined
    through their products, as the Tian loop gain is, can often be
    written over the one det A as such a linear combination (a Jacobi
    identity turns the product of two solves into a second-order
    minor). Then nothing is multiplied: the determinants come from one
    job and the combination costs one gcd, where the products were the
    size of the answer before it cancels.

    keep, method and progress route as for solve_tf: the planned
    expansion by minors (one job; a cofactor or a second-order minor
    adds only the minors det A did not visit), the multilinear
    interpolation (one grid walk, det A once per point), or the s-sweep
    when nothing is kept. The stage COMBINING is announced through
    `note` before the gcd."""
    import time as _time

    from ..phases import COMBINING, announce

    if method not in ("auto", "direct", "interp"):
        raise MnaError(f"unknown method {method!r}")
    if not is_all(keep):
        keep = [] if keep is None else list(keep)
    if method == "auto" and _names_every_symbol(system, keep):
        keep = ALL
    others = sorted({tuple(r) for _c, r in list(num) + list(den) if r})

    if method != "direct" and not is_all(keep):
        subs, kept = hybrid_split(system, keep)
        A = system.A.xreplace(subs)
        if not kept:
            from .interp import numeric_s_dets

            Dt, vals = numeric_s_dets(
                A, [unit_replaced(A, r) for r in others], progress)
            if Dt == 0:
                raise MnaError(
                    "singular MNA matrix: floating node or short loop?")
            values = {(): Dt, **dict(zip(others, vals))}
            announce(note, COMBINING)
            N = sp.expand(sp.Add(*[c * values[r] for c, r in num]))
            Dn = sp.expand(sp.Add(*[c * values[r] for c, r in den]))
            if Dn == 0:
                raise _zero_den()
            return sp.cancel(N / Dn)
        if method == "auto":
            _t0 = _time.perf_counter()
            job = cheap_direct_job(system, keep, [], [], unit_columns=others)
            expr = (None if job is None
                    else _job_ratio(job, num, den, progress, note))
            if expr is not None:
                _record_direct(method, _t0, **_job_record(job))
                return expr
        from .interp import interp_dets

        gens, d_rep, n_reps = interp_dets(
            system, kept, A, [unit_replaced(A, r) for r in others],
            progress, reduced=False)
        announce(note, COMBINING)
        return _rep_ratio(system, kept, gens,
                          {(): d_rep, **dict(zip(others, n_reps))},
                          num, den)

    A = system.A
    if not is_all(keep):
        A = A.xreplace(hybrid_split(system, keep)[0])
    _t0 = _time.perf_counter()
    job = _direct_job(A, [], [], system, unit_columns=others)
    if job is not None:
        expr = _job_ratio(job, num, den, progress, note)
        if expr is None:
            raise MnaError(
                f"the symbolic answer outgrew the memory a direct solve "
                f"may use ({job.mem_budget / 2 ** 30:.2g} GB; "
                f"CIN_DIRECT_MEMORY_GB sets it): keep fewer symbols "
                f"symbolic")
        _record_direct(method, _t0, **_job_record(job))
        return expr
    # the fraction-field fallback, for matrices the expansion declines
    Dt = _det(A)
    if Dt == 0:
        raise MnaError("singular MNA matrix: floating node or short loop?")
    values = {(): Dt, **{r: _det(unit_replaced(A, r)) for r in others}}
    announce(note, COMBINING)
    Dn = sp.Add(*[c * values[r] for c, r in den])
    if sp.expand(Dn) == 0:
        raise _zero_den()
    return sp.cancel(sp.Add(*[c * values[r] for c, r in num]) / Dn)


def solve_tf_batch(
    tasks: list,
    keep=ALL,
    method: str = "auto",
    progress=None,
) -> list:
    """Multi-output transfer functions over ONE shared matrix.

    `tasks` is a list of (system, output) pairs whose systems must all
    share the same matrix A — only the excitation vector z (chosen by
    build_mna's input_name) and the output unknown differ. This is the
    Tan-Shi hierarchical-suppression shape (several cofactors over one
    determinant): the denominator work is paid once for the whole batch,
    so m outputs cost roughly (1+m)/(2m) of m separate solves. The
    tearing sub-solves are the intended caller.

    keep/method follow solve_tf; outputs may be node names or raw
    unknown indices (branch currents)."""
    if not tasks:
        return []
    sys0 = tasks[0][0]
    for system, _ in tasks[1:]:
        if system.A != sys0.A:
            raise MnaError(
                "solve_tf_batch: all systems must share the same matrix "
                "(same primitives; only input_name may differ)")
    if method not in ("auto", "direct", "interp"):
        raise MnaError(f"unknown method {method!r}")
    if not is_all(keep):
        keep = [] if keep is None else list(keep)
    if method == "auto" and _names_every_symbol(sys0, keep):
        keep = ALL
    import time as _time

    ks = [_unknown_index(system, output) for system, output in tasks]
    zs = [system.z for system, _ in tasks]

    def results(exprs, forms):
        return [TransferFunction(expr=e, values=dict(system.values),
                                 symbols=dict(system.symbols), ring=f)
                for e, f, (system, _) in zip(exprs, forms, tasks)]

    if method != "direct" and not is_all(keep):
        _, kept_names = hybrid_split(sys0, keep)
        if not kept_names:
            # ALL-NUMERIC: sample s and reconstruct, rather than carry
            # polynomial arithmetic through a symbolic QQ[s] elimination.
            # Exact (the s-degree bound is structural), an order of
            # magnitude faster on real circuits, and -- unlike sympy's
            # det() -- it reports progress and can be cancelled.
            from .interp import solve_tf_interp_batch

            return solve_tf_interp_batch(tasks, keep, progress=progress)
        grid = 1
        for n in kept_names:
            grid *= max(1, sys0.stamp_counts.get(n, 1)) + 1
        if method == "auto":
            _t0 = _time.perf_counter()
            job = cheap_direct_job(sys0, keep, zs, ks)
            exprs = None if job is None else _job_exprs(job, progress)
            if exprs is not None:    # a small plan: the expansion wins
                _record_direct(method, _t0, batch=len(tasks),
                               **_job_record(job))
                return results(exprs, _job_forms(job, exprs))
        if method == "interp" or grid > 4:
            from .interp import solve_tf_interp_batch

            return solve_tf_interp_batch(tasks, keep, progress=progress)

    # direct path: substitutions and the denominator paid once
    A = sys0.A
    if not is_all(keep):
        subs, _ = hybrid_split(sys0, keep)
        A = A.xreplace(subs)
    _t0 = _time.perf_counter()
    exprs, rec, forms = _cramer_direct(A, zs, ks, sys0, progress)
    _record_direct(method, _t0, batch=len(tasks), **rec)
    return results(exprs, forms)


def solve_tf(
    system: MnaSystem,
    output: str,
    keep=ALL,
    method: str = "auto",
    progress=None,
) -> TransferFunction:
    """Cramer's-rule transfer function from the (unit-excited) system to the
    voltage at node `output`.

    keep=ALL (the default): fully symbolic. keep=[...] hybrid — only symbols
    whose name or owning-instance suffix matches an entry stay symbolic; the
    rest are replaced by exact Rationals of their numeric values. keep=None
    is an alias of [] (fully numeric).

    method: 'auto' takes the direct expansion by minors (engine/polydet.py)
    for a fully symbolic solve and for a hybrid one whose plan is small
    (cheap_direct_job), and the multilinear-interpolation solver for the
    other hybrid solves (docs/multilinear-solver-plan.md); 'interp' /
    'direct' force a path.

    progress(done, total) is called by either solver; an exception it
    raises cancels the solve.
    """
    if method not in ("auto", "direct", "interp"):
        raise MnaError(f"unknown method {method!r}")
    if not is_all(keep):
        keep = [] if keep is None else list(keep)
    import time as _time

    if method == "auto" and _names_every_symbol(system, keep):
        keep = ALL
    if method != "direct" and not is_all(keep):
        _, kept_names = hybrid_split(system, keep)
        if not kept_names:
            # ALL-NUMERIC: sample s and reconstruct instead of carrying
            # polynomial arithmetic through a symbolic QQ[s] elimination.
            # Exact, an order of magnitude faster on real circuits, and it
            # reports progress and can be cancelled -- sympy's det() can
            # do neither.
            from .interp import solve_tf_interp

            return solve_tf_interp(system, output, keep, progress=progress)
        # A hybrid solve goes to the interpolation machinery unless the
        # expansion by minors is small (cheap_direct_job). The old
        # tiny-grid shortcut to a fraction-field QQ(s) elimination is
        # gone: its cost exploded with s-degree -- measured 37.5 s
        # direct vs 9.9 s interp at grid 4, s-deg 18 (field report:
        # 45 s delivered on a ~3 s quote). The expansion that replaced
        # that elimination is planned before it runs, so only a plan
        # known to be small leaves the solver that is modelled,
        # progress-reporting and cancellable.
        if method == "auto":
            k = _unknown_index(system, output)
            _t0 = _time.perf_counter()
            job = cheap_direct_job(system, keep, [system.z], [k])
            exprs = None if job is None else _job_exprs(job, progress)
            if exprs is not None:
                expr = exprs[0]
                _record_direct(method, _t0, **_job_record(job))
                return TransferFunction(expr=expr,
                                        values=dict(system.values),
                                        symbols=dict(system.symbols),
                                        ring=_job_forms(job, exprs)[0])
        from .interp import solve_tf_interp

        return solve_tf_interp(system, output, keep,
                               progress=progress)

    k = _unknown_index(system, output)
    A, z = system.A, system.z
    if not is_all(keep):
        subs, _ = hybrid_split(system, keep)
        A = A.xreplace(subs)

    # the direct symbolic path (keep=ALL, or forced)
    _t0 = _time.perf_counter()
    exprs, rec, forms = _cramer_direct(A, [z], [k], system, progress)
    expr = exprs[0]
    _record_direct(method, _t0, **rec)
    return TransferFunction(
        expr=expr, values=dict(system.values), symbols=dict(system.symbols),
        ring=forms[0])
