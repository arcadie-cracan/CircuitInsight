"""Direct symbolic Cramer solve over a polynomial ring.

The direct path used to take the determinant in the fraction field
QQ(s, p1, ..., pn): one multivariate GCD per arithmetic operation, and
sympy's heuristic GCD over twenty generators made a 3-node circuit with
19 symbols run for more than ten minutes (a regulated cascode).
Nothing in the problem needs a field:

* every MNA entry is a polynomial in s and the element symbols once a
  resistor's 1/R is carried as a conductance generator, so the
  determinant and every cofactor are polynomials too;
* a memoised expansion by minors along the sparsest row or column needs
  only ring additions and multiplications, and it removes the
  voltage-source rows first for free, because a branch row with a
  single +-1 is the sparsest line there is;
* the numerators are cofactor sums over the same minors, so they share
  the memo with the denominator;
* one GCD at the very end cancels N against D.

Arithmetic is python-flint's fmpq_mpoly when it is importable and
sympy's PolyRing over QQ otherwise; both are exact.
"""
from __future__ import annotations

import struct
import time

import sympy as sp

#: distinct minors a FULLY SYMBOLIC expansion may visit. Its minors
#: grow without bound, so the plan is not the cost, and what stops a
#: solve whose answer is too large is the memory budget, not this cap:
#: it only keeps the fraction-field path for the matrices that path
#: still serves (a 2^n plan is a dense matrix, not a circuit). A sparse
#: circuit matrix stays far below it: a ladder needs two minors per
#: node, the largest fixture plan is the folded cascode's 56 157. At
#: 30 000, the value until 2026-11-12, that circuit went to the
#: fraction field and did not finish; here it stops at the memory
#: budget in seconds
MAX_MINORS = 100_000

#: a hybrid solve leaves the interpolation solver for this path when
#: its plan fits this many minors (mna.cheap_direct_job). The minors of
#: a hybrid solve are small polynomials, so the plan's size is its
#: cost: measured 20 us per minor to walk and 25 to 30 us per product
#: to form, two products per minor, on circuits of 30 unknowns with the
#: charge-matrix capacitance model. The budget is a ten-second solve;
#: the interpolation solver needed from 40 s to more than 150 s on
#: every fixture whose plan passed 5 000 minors.
HYBRID_PLAN_MINORS = 100_000

#: the expansion recurses once per unknown
MAX_DIM = 300

#: terms the memo and the running sum gain between two readings of the
#: process's memory, when the expansion has a memory budget
MEM_CHECK_TERMS = 20_000

#: minors between two progress reports
TICK_EVERY = 256


class PolyDetUnsupported(Exception):
    """The matrix cannot be carried over a polynomial ring (an entry is
    not rational in the symbols, or the system is too large for the
    expansion by minors). The caller falls back to the field path."""


class PolyDetMemory(PolyDetUnsupported):
    """The expansion outgrew its memory budget while the minors were
    computed. No other exact route would hold the answer either."""


# ----------------------------------------------------------------- memory
_PROBE = None


def _make_probe():
    import sys

    if sys.platform == "win32":
        import ctypes
        import ctypes.wintypes as wt

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wt.DWORD), ("faults", wt.DWORD)] + [
                (n, ctypes.c_size_t) for n in (
                    "peak_wss", "wss", "qpp", "qp", "qpnp", "qnp",
                    "pagefile", "peak_pagefile")]

        k32, psapi = ctypes.windll.kernel32, ctypes.windll.psapi
        k32.GetCurrentProcess.restype = wt.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [
            wt.HANDLE, ctypes.POINTER(Counters), wt.DWORD]
        me, c = k32.GetCurrentProcess(), Counters()
        c.cb = ctypes.sizeof(c)

        def probe():
            # the commit charge: a working set shrinks when it is trimmed
            ok = psapi.GetProcessMemoryInfo(me, ctypes.byref(c), c.cb)
            return int(c.pagefile) if ok else None
        return probe
    if sys.platform.startswith("linux"):
        import os

        page = os.sysconf("SC_PAGE_SIZE")

        def probe():
            try:
                with open("/proc/self/statm", encoding="ascii") as f:
                    return int(f.read().split()[1]) * page
            except (OSError, ValueError, IndexError):
                return None
        return probe
    if sys.platform == "darwin":
        import resource

        # the peak, in bytes here: it only rises, which is what a budget
        # on growth needs
        return lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return lambda: None


def process_memory() -> int | None:
    """Bytes of memory this process holds now; None where it cannot be
    read, and a memory budget is then not enforced."""
    global _PROBE
    if _PROBE is None:
        try:
            _PROBE = _make_probe()
        except Exception:                         # noqa: BLE001
            _PROBE = lambda: None                 # noqa: E731
    return _PROBE()


# -------------------------------------------------------------- coprimality
def _coprime(f, g) -> bool:
    """True only if f and g (nonzero sympy ring elements over ZZ or QQ)
    share no factor of positive degree. For each variable the others are
    set to one fixed point mod a prime: a common factor of positive degree
    in x survives that as a common factor in x as long as f keeps its
    degree (the factor's leading coefficient divides f's), so a constant
    univariate gcd excludes it. A rational coefficient a/b enters as
    a * b^-1 mod p, the image of the polynomial cleared of denominators
    times a unit. False means not proven: the caller then runs the gcd.

    Exists for the sympy ring, whose gcd is the cost once the determinants
    are cheap, while a real common factor is the rare case: on the 25 010 /
    9 430 term pair of a 27-symbol transimpedance amplifier the gcd takes
    150 s and this test 0.4 s. python-flint's gcd takes 0.01 s there, less
    than listing the terms for this test, so the flint ring does not use
    it."""
    import random

    from sympy.polys.domains import ZZ
    from sympy.polys.galoistools import gf_degree, gf_gcd, gf_strip

    p = 2 ** 61 - 1
    fdeg, gdeg = f.degrees(), g.degrees()
    shared = [i for i, (a, b) in enumerate(zip(fdeg, gdeg)) if a > 0 and b > 0]
    if not shared:
        return True
    rng = random.Random(0)
    degs = [int(max(a, b, 0)) for a, b in zip(fdeg, gdeg)]
    vals = [rng.randrange(2, p) for _ in degs]

    def powers(v, d):
        out = [1]
        for _ in range(d):
            out.append(out[-1] * v % p)
        return out

    up = [powers(v, d) for v, d in zip(vals, degs)]
    down = {i: powers(pow(vals[i], -1, p), degs[i]) for i in shared}

    def by_variable(poly):
        out = {i: [0] * (degs[i] + 1) for i in shared}
        for mono, c in poly.items():
            w, d = int(c.numerator) % p, int(c.denominator)
            if d != 1:
                w = w * pow(d, -1, p) % p    # ValueError if p divides d
            for tab, e in zip(up, mono):
                if e:
                    w = w * tab[e] % p
            for i in shared:
                e = mono[i]
                out[i][e] += w * down[i][e] if e else w
        return {i: gf_strip([ZZ(c % p) for c in reversed(b)])
                for i, b in out.items()}

    try:
        fs, gs = by_variable(f), by_variable(g)
    except ValueError:                            # a denominator p divides
        return False
    return all(gf_degree(fs[i]) == fdeg[i]
               and gf_degree(gf_gcd(fs[i], gs[i], p, ZZ)) == 0
               for i in shared)


# ------------------------------------------------------------------ rings
#: bytes per exponent -> struct code, for reading packed monomials
_EXPONENT_CODE = {1: "B", 2: "H", 4: "I", 8: "Q"}


class _FlintRing:
    """fmpq_mpoly: sparse multivariate polynomials over QQ in C."""

    def __init__(self, names: list[str]):
        import flint

        self._fmpq = flint.fmpq
        # fmpq_mpoly arrived in python-flint 0.7; an older flint raises
        # here and _make_ring takes the sympy ring instead
        self.ctx = flint.fmpq_mpoly_ctx.get(tuple(names), "lex")
        self.zero = self.ctx.from_dict({})
        self._line = flint.fmpq_mpoly_ctx.get(("t",), "lex")
        self._packings = {}                      # bytes per exponent

    def from_terms(self, terms):
        return self.ctx.from_dict(
            {m: self._fmpq(int(c.p), int(c.q)) for m, c in terms})

    def _packing(self, width: int):
        """x_i -> t^(B^(n-1-i)), B = 256^width, and the struct that reads
        the base-B digits of an exponent of t."""
        got = self._packings.get(width)
        if got is None:
            n = self.ctx.nvars()
            base = 256 ** width
            line = self._line
            got = self._packings[width] = (
                [line.from_dict({(base ** (n - 1 - i),): 1})
                 for i in range(n)],
                struct.Struct(f">{n}{_EXPONENT_CODE[width]}"))
        return got

    def terms(self, p):
        """p as [(exponents, Rational)], the exponents plain integers.

        to_dict hands every exponent over as its own fmpz object: on a
        53-generator ring 12 us and 2 kB per term, the peak memory of a
        large solve. Sending each generator to a power of one variable,
        with a base above every degree, packs a monomial into a single
        exponent whose digits are the original ones, so one big integer
        crosses into Python per term and struct splits it."""
        if not p:
            return []
        top = max(int(d) for d in p.degrees())
        width = next(w for w in _EXPONENT_CODE if top < 256 ** w)
        images, layout = self._packing(width)
        packed = p.compose(*images, ctx=self._line)
        unpack, size = layout.unpack, layout.size
        one, minus_one = self._fmpq(1), self._fmpq(-1)
        rational = sp.Rational
        return [(unpack(int(m[0]).to_bytes(size, "big")),
                 sp.S.One if c == one else
                 sp.S.NegativeOne if c == minus_one else
                 rational(int(c.p), int(c.q)))
                for m, c in zip(packed.monoms(), packed.coeffs())]

    @staticmethod
    def gcd(a, b):
        return a.gcd(b)

    @staticmethod
    def exquo(a, b):
        q, r = divmod(a, b)
        if r:
            raise ArithmeticError("inexact polynomial division")
        return q


class _SympyRing:
    """sympy PolyRing over QQ: the same algorithm in pure Python."""

    def __init__(self, names: list[str]):
        from sympy.polys.domains import QQ
        from sympy.polys.rings import ring

        self._QQ = QQ
        self.R = ring(names, QQ, order="lex")[0]
        self.zero = self.R.zero

    def from_terms(self, terms):
        return self.R.from_dict(
            {m: self._QQ(int(c.p), int(c.q)) for m, c in terms})

    def terms(self, p):
        return [(m, sp.Rational(int(c.numerator), int(c.denominator)))
                for m, c in p.terms()]

    @staticmethod
    def gcd(a, b):
        # sympy's multivariate gcd is the cost of a solve on this ring;
        # most pairs share nothing, and _coprime proves that cheaply
        if a and b and _coprime(a, b):
            return a.ring.one
        return a.gcd(b)

    @staticmethod
    def exquo(a, b):
        return a.exquo(b)


def _make_ring(names: list[str]):
    try:
        return _FlintRing(names)
    except Exception:                             # noqa: BLE001
        return _SympyRing(names)                  # flint absent or < 0.7


# --------------------------------------------------------- back to sympy
#: stands for "a product" among the objects terms_to_sympy ranks: compare
#: puts every Mul on the same side of an object of another class
_MUL_MARK = sp.Mul(2, sp.Symbol("x"))


def unflip_terms(flip, *term_lists):
    """G = 1/R back to R in term lists over one set of generators: every
    list is multiplied through by R^m, m the largest degree in G among
    them, which turns exponent e into m - e. `flip` lists the positions
    that stand for a conductance."""
    if not flip:
        return list(term_lists)
    tops = [(i, max((mm[i] for t in term_lists for mm, _ in t), default=0))
            for i in flip]

    def back(mm):
        out = list(mm)
        for i, top in tops:
            out[i] = top - out[i]
        return tuple(out)

    return [[(back(mm), c) for mm, c in t] for t in term_lists]


def linear_ratio(ring, values: dict, num, den):
    """(N, D) as ring polynomials, each an integer combination
    [(coefficient, key), ...] of the polynomials in `values`; None when D
    is zero. Sums and integer multiples only: no product of two
    polynomials is formed."""
    def comb(spec):
        out = ring.zero
        for c, key in spec:
            v = values[key]
            if c and v:
                out = out + v * int(c)
        return out

    d = comb(den)
    if not d:
        return None
    return comb(num), d


def cancelled_terms(ring, n, d):
    """n/d, d a nonzero ring polynomial, reduced by one gcd: the two term
    lists, numerator first."""
    if not n:
        return [], ring.terms(d)
    g = ring.gcd(n, d)                       # monic over QQ
    return ring.terms(ring.exquo(n, g)), ring.terms(ring.exquo(d, g))


def pair_scale(tn, td) -> sp.Rational:
    """The factor scaled_pair multiplies both term lists by."""
    coeffs = {c for _, c in tn} | {c for _, c in td}
    scale = sp.Rational(sp.ilcm(1, *[c.q for c in coeffs]),
                        sp.igcd(0, *[c.p for c in coeffs]))
    return -scale if max(td)[1] < 0 else scale


def scaled_pair(tn, td, scale=None):
    """Two term lists [(monomial, Rational)] of a numerator and a
    denominator, scaled together to coprime integers with a positive
    leading denominator term: the form sympy's cancel returns. A fully
    symbolic answer holds a handful of distinct coefficients and most
    often needs no scaling at all. `scale`, when given, is
    pair_scale(tn, td)."""
    if scale is None:
        scale = pair_scale(tn, td)
    if scale == 1:
        return tn, td
    coeffs = {c for _, c in tn} | {c for _, c in td}
    scaled = {c: c * scale for c in coeffs}
    return ([(mm, scaled[c]) for mm, c in tn],
            [(mm, scaled[c]) for mm, c in td])


class RingForm:
    """The ring polynomials a direct solve's N/D was built from, kept so
    that the numeric readers need not parse the sympy expression.

    num, den  coprime fmpq_mpoly polynomials over the job's generators,
              each resistance carried as its conductance G = 1/R
    gens      the sympy symbol of each generator (R itself for a flipped
              one)
    flip      the positions that stand for a conductance
    scale     the factor scaled_pair applied

    The sympy pair is scale * R^m * (num, den)(G = 1/R), m per flipped
    generator its largest degree in num and den (unflip_terms). `expr`
    is the sympy N/D the form belongs to: TransferFunction serves its
    reads from the form only while its expression is that object.

    Reading the 129 362 terms of the Miller fixture's answer through
    sympy (num_den, then the coefficients with the values in) took
    40 s; FLINT's subs gives the same exact coefficients in about 1 s.
    """

    __slots__ = ("num", "den", "gens", "flip", "scale", "expr")

    def __init__(self, num, den, gens, flip, scale, expr=None):
        self.num, self.den = num, den
        self.gens, self.flip = list(gens), tuple(flip)
        self.scale, self.expr = scale, expr

    def n_terms(self) -> int:
        """Terms of the expanded numerator and denominator."""
        return len(self.num) + len(self.den)

    def tops(self) -> list[int]:
        """Per generator, its largest degree in num and den."""
        return [max(int(a), int(b)) for a, b in
                zip(self.num.degrees(), self.den.degrees())]

    def free_symbols(self) -> set:
        """The symbols of the sympy N/D: a generator with a positive
        degree. A flipped one appears there too, since a coprime pair
        cannot hold the same power of it in every term."""
        return {g for g, top in zip(self.gens, self.tops()) if top > 0}

    def coeffs(self, s, values: dict):
        """(num, den) coefficient lists in s, highest power first, as
        sympy Rationals: the sympy pair with `values` ({symbol: Rational})
        substituted, padded to the symbolic degree in s as Poly.
        all_coeffs pads it. None when a generator other than s with a
        positive degree has no value; NotImplemented for a resistance
        valued 0, which has no conductance to put in."""
        import flint

        tops = self.tops()
        si = self.gens.index(s) if s in self.gens else None
        names = self.num.context().names()
        sub, factor = {}, flint.fmpq(int(self.scale.p), int(self.scale.q))
        for i, (g, top) in enumerate(zip(self.gens, tops)):
            if i == si or top == 0:
                continue
            v = values.get(g)
            if v is None:
                return None
            v = flint.fmpq(int(v.p), int(v.q))
            if i in self.flip:
                if not v:                       # R = 0: no conductance
                    return NotImplemented
                factor *= v ** top
                v = 1 / v
            sub[names[i]] = v

        def read(p):
            deg = 0 if si is None else int(p.degrees()[si])
            out = [flint.fmpq(0)] * (deg + 1)
            q = p.subs(sub) if sub else p
            for mm, c in zip(q.monoms(), q.coeffs()):
                out[deg - (0 if si is None else mm[si])] = c * factor
            return [sp.Rational(int(c.p), int(c.q)) for c in out]

        return read(self.num), read(self.den)


def terms_to_sympy(terms, gens, powers=None, check=None):
    """A term list [(monomial, coefficient)] over `gens` as an expanded
    sympy expression; returns (expression, number of factors built).

    The hand-over is where a direct solve spends its time: two orders of
    magnitude more per term than the ring arithmetic. Add(*[c * Mul(*f)])
    sends every term through sympy's flatten, which gathers powers and
    coefficients that the ring already guarantees are gathered: the
    monomials are distinct and each generator appears once. So the
    canonical objects are built directly, and come out equal to the
    flattened ones, hash included (tests/test_polydet.py holds the two
    equal).

    Canonical order is Basic.compare: the class first, then the number
    of arguments, then the arguments one by one. One compare per pair of
    factors and of terms was the larger part of the hand-over, and the
    terms are made of few distinct objects, so those are ranked once,
    with compare itself. A term is then a tuple of small integers: its
    rank alone for a bare factor, otherwise (rank of Mul, number of
    arguments, rank of each argument). Python orders these tuples as
    compare orders the terms, and they say what to build each term from.

    `powers` caches gens[i] ** e across calls; `check()` runs every 4096
    terms (the memory budget)."""
    try:
        from sympy.core.basic import _args_sortkey
    except ImportError:                           # pragma: no cover
        return _flatten(terms, gens), 0
    if not all(g.is_Symbol for g in gens):
        # a generator that is a power or a product has to be gathered
        # with the others, which only flatten does
        return _flatten(terms, gens), 0
    if powers is None:
        powers = {}

    # the distinct objects: the powers that occur and the coefficients
    slots = [(i, e)
             for i, column in enumerate(zip(*[m for m, _ in terms]))
             for e in set(column) if e]
    for slot in slots:
        if slot not in powers:
            powers[slot] = gens[slot[0]] ** slot[1]
    coefficients = list({c for _, c in terms} - {sp.S.One})
    objects = [_MUL_MARK, *(powers[slot] for slot in slots), *coefficients]
    order = sorted(range(len(objects)),
                   key=lambda k: _args_sortkey(objects[k]))
    rank = [0] * len(objects)
    for r, k in enumerate(order):
        rank[k] = r
    ranked = [objects[k] for k in order]
    product = rank[0]
    of_power = [{} for _ in gens]
    for k, (i, e) in enumerate(slots, 1):
        of_power[i][e] = rank[k]
    of_coefficient = {c: rank[k]
                      for k, c in enumerate(coefficients, 1 + len(slots))}

    keys, const, factors = [], None, 0
    for n, (m, c) in enumerate(terms):
        if check is not None and not n & 0xFFF:
            check()
        f = [of_power[i][e] for i, e in enumerate(m) if e]
        size = len(f)
        factors += size
        if not size:
            const = c
            continue
        if size > 1:
            f.sort()
        r = of_coefficient.get(c)
        if r is not None:
            keys.append((product, size + 1, r, *f))
        elif size > 1:
            keys.append((product, size, *f))
        else:
            keys.append((f[0],))
    keys.sort()

    # each term takes the place of its key, which is freed at once
    pick = ranked.__getitem__
    for n, key in enumerate(keys):
        if check is not None and not n & 0xFFF:
            check()
        keys[n] = (ranked[key[0]] if len(key) == 1 else
                   sp.Mul._from_args(tuple(map(pick, key[2:])),
                                     is_commutative=True))
    if const is not None:
        keys.insert(0, const)
    if not keys:
        return sp.Integer(0), factors
    if len(keys) == 1:
        return keys[0], factors
    return sp.Add._from_args(tuple(keys), is_commutative=True), factors


def _flatten(terms, gens):
    """The same expression through sympy's constructors: the reference
    terms_to_sympy is held to."""
    return sp.Add(*[c * sp.Mul(*[g ** e for g, e in zip(gens, m) if e])
                    for m, c in terms])


# ------------------------------------------------------------- conversion
def _matrix_terms(M: sp.Matrix, gens: list[sp.Symbol]):
    """Sparse {(i, j): [(monomial, Rational)]} of a sympy matrix whose
    entries are polynomials in `gens` with rational coefficients."""
    out = {}
    for i in range(M.rows):
        for j in range(M.cols):
            e = M[i, j]
            if e == 0:
                continue
            if e.has(sp.Float):
                # a Float is not an exact coefficient: turned into a
                # rational here it would come back as one, and the
                # answer would change its form. The field route's job
                raise PolyDetUnsupported("Float entry")
            try:
                p = sp.Poly(e, *gens, domain="QQ")
            except Exception as exc:              # noqa: BLE001
                # not a polynomial over QQ in the symbols (a zoo from a
                # zero-valued resistance, a function of s, ...)
                raise PolyDetUnsupported(str(exc)) from None
            terms = [(m, sp.Rational(c)) for m, c in p.terms() if c != 0]
            if terms:
                out[(i, j)] = terms
    return out


def _poly_entries(A: sp.Matrix, rhs: list, reciprocal: tuple):
    """The matrix and its right-hand sides as sparse term lists over one
    set of generators: (gens, flip, a_terms, z_terms).

    A resistance R enters as 1/R: the conductance G = 1/R is carried as
    the generator in its place, so the entries stay polynomials and the
    determinant stays multilinear in it. `gens` are the caller's symbols,
    s first; `flip` lists the positions that stand for a conductance."""
    free = set(A.free_symbols)
    for z in rhs:
        free |= z.free_symbols
    conduct = {r: sp.Dummy("G_" + r.name, positive=True)
               for r in reciprocal if r in free}
    if conduct:
        inv = {r: 1 / g for r, g in conduct.items()}
        A = A.xreplace(inv)
        rhs = [z.xreplace(inv) for z in rhs]
    gens = sorted(free, key=lambda x: (x.name != "s", x.name)) \
        or [sp.Symbol("s")]
    ring_gens = [conduct.get(x, x) for x in gens]
    flip = [i for i, x in enumerate(gens) if x in conduct]
    return (gens, flip, _matrix_terms(A, ring_gens),
            [_matrix_terms(z, ring_gens) for z in rhs])


# -------------------------------------------------------------- expansion
#: Plans of recent sparsity patterns. A plan is a pure function of the
#: pattern -- which entries are nonzero -- so the solves and estimates
#: of one circuit share it whatever their keep set: the walk is paid
#: once per circuit and process. A pattern whose walk passed a budget
#: is remembered too, with that budget, so the next ask is free.
_PLANS: dict = {}
_PLANS_KEPT = 4


def _plan_for(row_mask: tuple) -> dict:
    """The cached record of a pattern: {"plan": {...}, "declined": n}."""
    rec = _PLANS.pop(row_mask, None)
    if rec is None:
        rec = {"plan": {}, "declined": 0}
        while len(_PLANS) >= _PLANS_KEPT:
            _PLANS.pop(next(iter(_PLANS)))        # the least recently used
    _PLANS[row_mask] = rec                        # most recent last
    return rec


class _Minors:
    """Memoised minors of one sparse polynomial matrix, expanded along
    the sparsest line of each submatrix.

    A submatrix is a pair of bit masks, the rows and the columns it
    keeps; the line choices live in the pattern's shared plan, the
    minors themselves, which depend on the values, in this object."""

    def __init__(self, entries: dict, n: int, zero,
                 max_minors: int | None = None):
        self.max_minors = MAX_MINORS if max_minors is None else max_minors
        #: bytes the expansion may add to the process before it raises
        #: PolyDetMemory; None, the default, is no bound. The memory is
        #: read from the process, not counted in terms: a term costs a
        #: few bytes in flint and hundreds in sympy, and the long
        #: rationals of a hybrid solve cost more than either
        self.mem_budget: int | None = None
        self.held = 0                            # terms in the memo
        self._mem0 = None                        # the reading of begin()
        self._next_check = MEM_CHECK_TERMS
        self.a = entries
        self.zero = zero
        row_mask, col_mask = [0] * n, [0] * n
        for (i, j) in entries:
            row_mask[i] |= 1 << j
            col_mask[j] |= 1 << i
        self.row_mask, self.col_mask = row_mask, col_mask
        self._rec = _plan_for(tuple(row_mask))
        self.plan: dict = self._rec["plan"]      # (rows, cols) -> steps
        self.memo: dict = {}                     # (rows, cols) -> minor
        #: called as tick(done, total) every TICK_EVERY minors; an
        #: exception it raises cancels the expansion
        self.tick = None

    def _line(self, rows: int, cols: int) -> list:
        """The expansion of one submatrix along its sparsest row or
        column: rows before columns, the low index first. A function of
        the sparsity pattern alone, so the plan can be shared and the
        memo is sound. A voltage-source branch row holds a single +-1
        and is always taken first: those rows cost nothing.

        Returns [((i, j), parity, (rows', cols'))], one step per live
        entry of the line."""
        row_mask, col_mask = self.row_mask, self.col_mask
        best, best_n, is_row = -1, 1 << 30, True
        m = rows
        while m:
            bit = m & -m
            m ^= bit
            r = bit.bit_length() - 1
            cnt = (row_mask[r] & cols).bit_count()
            if cnt < best_n:
                best, best_n = r, cnt
                if cnt == 0:
                    return []                    # an empty line: zero
        m = cols
        while m:
            bit = m & -m
            m ^= bit
            c = bit.bit_length() - 1
            cnt = (col_mask[c] & rows).bit_count()
            if cnt < best_n:
                best, best_n, is_row = c, cnt, False
                if cnt == 0:
                    return []
        steps = []
        if is_row:
            rbit = 1 << best
            pos = (rows & (rbit - 1)).bit_count()
            rest = rows ^ rbit
            m = row_mask[best] & cols
            while m:
                bit = m & -m
                m ^= bit
                steps.append(((best, bit.bit_length() - 1),
                              pos + (cols & (bit - 1)).bit_count(),
                              (rest, cols ^ bit)))
        else:
            cbit = 1 << best
            pos = (cols & (cbit - 1)).bit_count()
            rest = cols ^ cbit
            m = col_mask[best] & rows
            while m:
                bit = m & -m
                m ^= bit
                steps.append(((bit.bit_length() - 1, best),
                              pos + (rows & (bit - 1)).bit_count(),
                              (rows ^ bit, rest)))
        return steps

    def reserve(self, rows: int, cols: int) -> None:
        """Walk the expansion of one minor on the sparsity pattern alone
        and fix every line choice, before any polynomial is multiplied.
        Raises PolyDetUnsupported once the plan passes the budget; the
        pattern then keeps no plan, only the budget it failed."""
        plan, budget = self.plan, self.max_minors
        if self._rec["declined"] >= budget or len(plan) > budget:
            raise PolyDetUnsupported(
                f"expansion by minors passes {budget} minors")
        stack = [(rows, cols)]
        while stack:
            key = stack.pop()
            if not key[0] or key in plan:
                continue
            if len(plan) >= budget:
                # a half-walked plan holds minors whose sub-minors are
                # missing: drop it, remember only that this budget fails
                plan.clear()
                self._rec["declined"] = max(self._rec["declined"], budget)
                raise PolyDetUnsupported(
                    f"expansion by minors passes {budget} minors")
            steps = self._line(*key)
            plan[key] = steps
            stack.extend(sub for _, _, sub in steps)

    def minor(self, rows: int, cols: int):
        """Determinant of the submatrix on the row and column masks;
        None stands for the empty minor, which is 1."""
        if not rows:
            return None
        key = (rows, cols)
        hit = self.memo.get(key, self)
        if hit is not self:
            return hit
        total = self.zero
        bounded = self._mem0 is not None
        for ij, parity, sub in self.plan[key]:
            entry, m = self.a[ij], self.minor(*sub)
            if bounded:
                # before the product, not after it: one product of two
                # large polynomials adds gigabytes, and it stands beside
                # the old sum and the new one for a moment
                n = len(total)
                gain = len(entry) * (1 if m is None else len(m))
                if self.held + n + gain >= self._next_check:
                    self.check_memory(self.held + n, 2 * gain + n)
                    self._next_check = self.held + n + gain + MEM_CHECK_TERMS
            total = self.acc(total, entry, m, parity)
        self.memo[key] = total
        self.held += len(total)
        if self.tick is not None and len(self.memo) % TICK_EVERY == 0:
            self.tick(len(self.memo), len(self.plan))
        return total

    def release(self) -> None:
        """Forget the computed minors; the plan stays, and a later
        request computes them again."""
        self.memo.clear()
        self.held = 0
        self._next_check = MEM_CHECK_TERMS

    def begin(self) -> None:
        """Take the reading the memory budget is measured from. Without
        a budget, or where the process's memory cannot be read, nothing
        is checked afterwards."""
        if self.mem_budget is not None and self._mem0 is None:
            self._mem0 = process_memory()

    def check_memory(self, counted: int = 0, gain: int = 0) -> None:
        """Raise PolyDetMemory when the process has grown past the budget
        since begin(), or would with `gain` more terms at the bytes per
        term seen so far (the growth over the `counted` terms held)."""
        if self._mem0 is None:
            return
        now = process_memory()
        if now is None:
            return
        used = now - self._mem0
        ahead = used / counted * gain if gain and counted > 0 < used else 0
        if used + ahead > self.mem_budget:
            self.memo.clear()
            raise PolyDetMemory(
                f"expansion by minors would add more than "
                f"{self.mem_budget / 2 ** 30:.2g} GB to the process")

    @staticmethod
    def acc(total, entry, sub, parity):
        """total +- entry * sub."""
        if sub is None:
            term = entry
        elif not sub:
            return total
        else:
            term = entry * sub
        return total - term if parity & 1 else total + term


# ------------------------------------------------------------------ solve
class CramerJob:
    """One matrix, its right-hand sides, and the fixed plan of the
    expansion. Building the job costs a conversion of the entries and a
    walk over the sparsity pattern; no polynomial is multiplied until
    solve() or det(). The plan's size is known at once:

    n_minors    distinct minors the expansion visits
    n_products  entry-times-minor products it forms

    A: square sympy matrix; rhs: one sympy column per task; outputs: the
    unknown index of each task. `reciprocal` lists the symbols that enter
    only as 1/symbol (resistances): each is carried as its conductance
    and turned back when a result is assembled. `max_minors` lowers the
    plan budget below MAX_MINORS, for a caller that wants the direct
    path only when it is cheap.

    Raises PolyDetUnsupported when the matrix does not fit the method.
    With `mem_budget` set, solve(), det() and det_ratio() raise
    PolyDetMemory once the job has added that many bytes to the process,
    or is about to: the memory is read before each large product and
    while the answer is handed to sympy.
    """

    def __init__(self, A: sp.Matrix, rhs: list = (), outputs: list = (),
                 reciprocal: tuple = (), max_minors: int | None = None,
                 unit_columns: list = ()):
        n = A.rows
        if n != A.cols:
            raise PolyDetUnsupported("matrix is not square")
        if n > MAX_DIM:
            raise PolyDetUnsupported(f"{n} unknowns")
        t0 = time.perf_counter()
        self.gens, self.flip, a_terms, z_terms = _poly_entries(
            A, list(rhs), reciprocal)
        self.ring = _make_ring([f"x{i}" for i in range(len(self.gens))])
        self.minors = _Minors(
            {ij: self.ring.from_terms(t) for ij, t in a_terms.items()},
            n, self.ring.zero, max_minors)
        t1 = time.perf_counter()
        self.full = full = (1 << n) - 1          # every row, every column
        # every line choice is fixed, and the size of the job known,
        # before the first multiplication
        self.minors.reserve(full, full)
        self.cofactors = []                     # per task: (i, terms, key)
        for zt, k in zip(z_terms, outputs):
            cols_k = full ^ (1 << k)
            task = [(i, terms, (full ^ (1 << i), cols_k), i + k)
                    for (i, _), terms in zt.items()]
            for _, _, key, _ in task:
                self.minors.reserve(*key)
            self.cofactors.append(task)
        #: per unit_columns entry: the minor and its sign, or None for a
        #: determinant that is zero by its pattern
        self.unit = {}
        for reps in unit_columns:
            hit = self._unit_minor(tuple(reps))
            if hit is not None:
                self.minors.reserve(*hit[0])
            self.unit[tuple(reps)] = hit
        #: what the job measured about itself, the raw material of the
        #: direct-path time model (analysis.estimate): the sizes that
        #: drive each phase and the seconds each phase took. solve()
        #: adds t_ring, t_sympy, terms and factors.
        self.stats = {
            "dim": n,
            "entry_terms": sum(len(v) for v in a_terms.values())
            + sum(len(v) for zt in z_terms for v in zt.values()),
            "t_conv": t1 - t0,
            "t_walk": time.perf_counter() - t1,
        }
        self._factors = 0
        self._powers: dict = {}                  # (generator, exponent)
        #: per task of the last solve(): its RingForm, None for a zero
        #: answer or on the sympy ring
        self.forms: list = []

    @property
    def mem_budget(self) -> int | None:
        """Bytes the expansion may add to the process (None: no bound)."""
        return self.minors.mem_budget

    @mem_budget.setter
    def mem_budget(self, value: int | None) -> None:
        self.minors.mem_budget = value

    @property
    def n_minors(self) -> int:
        return len(self.minors.plan)

    @property
    def n_eff(self) -> int:
        """Unknowns left once the forced expansions are followed: the
        lines with a single entry, the voltage-source branch rows among
        them, cost nothing. A term of the determinant is a product of
        this many entries."""
        key = (self.full, self.full)
        while key[0]:
            steps = self.minors.plan.get(key, ())
            if len(steps) != 1:
                break
            key = steps[0][2]
        return key[0].bit_count()

    @property
    def n_products(self) -> int:
        return sum(len(steps) for steps in self.minors.plan.values())

    # ---------------------------------------------------------- results
    def _den(self):
        self.minors.begin()
        den = self.minors.minor(self.full, self.full)
        if den is None:                          # the empty matrix
            den = self.ring.from_terms(
                [((0,) * len(self.gens), sp.Integer(1))])
        return den

    def _to_sympy(self, terms):
        """A term list as an expanded sympy expression (terms_to_sympy)."""
        # the sympy objects weigh more than the polynomials they come
        # from: the memory budget covers them too
        check = (self.minors.check_memory
                 if self.minors._mem0 is not None else None)
        expr, factors = terms_to_sympy(terms, self.gens, self._powers, check)
        self._factors += factors
        return expr

    def _to_sympy_flatten(self, terms):
        """The same expression through sympy's constructors: the
        reference _to_sympy is held to."""
        return _flatten(terms, self.gens)

    def _unflip(self, *term_lists):
        """G = 1/R back to R: multiply every list through by R^m, m the
        largest degree in G among them, which turns exponent e into
        m - e."""
        return unflip_terms(self.flip, *term_lists)

    def _unit_minor(self, reps: tuple):
        """((rows, cols), parity) of det(A with column c replaced by the
        unit vector e_r for each (c, r) in reps): a Laplace expansion
        along each replaced column, which holds a single 1, leaves one
        minor of A and a sign. None when the determinant is zero by its
        pattern (two replaced columns on one row)."""
        rows = cols = self.full
        parity = 0
        if len({c for c, _r in reps}) != len(reps):
            raise ValueError(f"a column is replaced twice: {reps}")
        for c, r in reps:
            if not rows >> r & 1:
                return None
            parity += ((rows & ((1 << r) - 1)).bit_count()
                       + (cols & ((1 << c) - 1)).bit_count())
            rows ^= 1 << r
            cols ^= 1 << c
        return (rows, cols), parity

    def _one(self):
        return self.ring.from_terms([((0,) * len(self.gens), sp.Integer(1))])

    def det(self) -> sp.Expr:
        """The determinant as an expanded sympy polynomial, multiplied
        by the power of each resistance that clears its denominators.
        A ratio of two evaluations of it is exact."""
        (terms,) = self._unflip(self.ring.terms(self._den()))
        return self._to_sympy(terms)

    def _scaled(self, tn, td):
        """(tn, td, scale): two coprime term lists over the ring with
        the resistances restored and the coefficients scaled to coprime
        integers -- the form sympy's cancel returned -- with a positive
        leading denominator; scale is the factor applied."""
        tn, td = self._unflip(tn, td)
        scale = pair_scale(tn, td)
        return (*scaled_pair(tn, td, scale), scale)

    def _pair(self, tn, td):
        """Two term lists over the ring, already coprime, as a sympy
        (numerator, denominator) in the form _scaled gives."""
        tn, td, _ = self._scaled(tn, td)
        return self._to_sympy(tn), self._to_sympy(td)

    def _cancelled(self, num, den):
        """num/den, both nonzero ring polynomials, as a sympy pair."""
        ring = self.ring
        g = ring.gcd(num, den)                   # monic over QQ
        return self._pair(ring.terms(ring.exquo(num, g)),
                          ring.terms(ring.exquo(den, g)))

    def solve(self, progress=None):
        """(pairs, den_is_zero): one sympy (numerator, denominator) per
        task, cancelled against each other, both expanded polynomials
        with coprime integer coefficients. The ring polynomials behind
        each pair are left in self.forms (RingForm).

        `progress(done, total)` is called as the minors are computed,
        total being the plan's minor count, and once more with
        done == total when the results are assembled. An exception it
        raises cancels the solve, the convention of the interpolation
        solver."""
        ring = self.ring
        self.minors.tick = progress
        t0 = time.perf_counter()
        den = self._den()
        if not den:
            return [], True
        reduced = []                             # ring work, GCD included
        for task in self.cofactors:
            num = ring.zero
            for _, terms, key, parity in task:
                num = self.minors.acc(num, ring.from_terms(terms),
                                      self.minors.minor(*key), parity)
            if not num:
                reduced.append(None)
            else:
                g = ring.gcd(num, den)           # monic over QQ
                reduced.append((ring.exquo(num, g), ring.exquo(den, g)))
        # the answer is in hand: the minors would only stand beside its
        # terms and sympy objects, at the memory peak of the solve
        den = num = g = None
        self.minors.release()
        polys = reduced
        reduced = [r and (ring.terms(r[0]), ring.terms(r[1]))
                   for r in reduced]
        t1 = time.perf_counter()
        self._factors = 0
        # the ring pairs stay beside their sympy pairs (self.forms): a
        # few bytes a term in C, against the sympy objects' hundreds
        keep = isinstance(ring, _FlintRing)
        pairs, self.forms = [], []
        for p, r in zip(polys, reduced):
            if r is None:
                pairs.append((sp.Integer(0), sp.Integer(1)))
                self.forms.append(None)
                continue
            tn, td, scale = self._scaled(*r)     # _pair, keeping the scale
            pairs.append((self._to_sympy(tn), self._to_sympy(td)))
            tn = td = None
            self.forms.append(RingForm(p[0], p[1], self.gens, self.flip,
                                       scale) if keep else None)
        polys = None
        n_terms = sum(len(r[0]) + len(r[1]) for r in reduced if r)
        self.stats.update(
            t_ring=t1 - t0, t_sympy=time.perf_counter() - t1,
            terms=n_terms,
            factors=self._factors / n_terms if n_terms else 0.0)
        if progress is not None:
            progress(max(self.n_minors, 1), max(self.n_minors, 1))
        return pairs, False

    def combination(self, num, den, progress=None, combining=None):
        """(pair, singular) for N/D, each an integer combination
        [(coefficient, reps), ...] of determinants of A with columns
        replaced by unit vectors, every reps one of the job's
        unit_columns (() is A itself). pair is the sympy (numerator,
        denominator), cancelled by one gcd, both expanded polynomials
        with coprime integer coefficients; singular is True when det A
        is zero, and the pair is then None. A zero D raises ValueError.

        The minors share the memo of one expansion, so a cofactor or a
        second-order minor costs the few minors det A did not already
        visit. `progress` as for solve(); `combining()`, when given,
        is called once the determinants are in, before the gcd."""
        ring = self.ring
        self.minors.tick = progress
        t0 = time.perf_counter()
        D = self._den()
        if not D:
            return None, True
        values = {}
        for reps in {r for _c, r in list(num) + list(den)}:
            if not reps:
                values[reps] = D
                continue
            hit = self.unit[tuple(reps)]
            if hit is None:
                values[reps] = ring.zero
                continue
            key, parity = hit
            m = self.minors.minor(*key)
            m = self._one() if m is None else m
            values[reps] = -m if parity & 1 else m
        if combining is not None:
            combining()
        nd = linear_ratio(ring, values, num, den)
        if nd is None:
            raise ValueError("the denominator combination is zero")
        tn, td = cancelled_terms(ring, *nd)
        t1 = time.perf_counter()
        self._factors = 0
        pair = (self._pair(tn, td) if tn
                else (sp.Integer(0), sp.Integer(1)))
        n_terms = len(tn) + len(td)
        self.stats.update(
            t_ring=t1 - t0, t_sympy=time.perf_counter() - t1,
            terms=n_terms,
            factors=self._factors / n_terms if n_terms else 0.0)
        if progress is not None:
            progress(max(self.n_minors, 1), max(self.n_minors, 1))
        return pair, False

    def det_ratio(self, x: sp.Symbol, val):
        """(D(x=val) - D(x=0)) / D(x=0) for the determinant D, as a
        cancelled sympy pair: the return ratio of a controlled source
        with gain symbol x. None when D(x=0) is zero. The split is read
        off the determinant's terms by their power of x, so the
        determinant is expanded once."""
        ring = self.ring
        terms = ring.terms(self._den())
        if x not in self.gens:
            return (sp.Integer(0), sp.Integer(1)) if terms else None
        i = self.gens.index(x)
        if i in self.flip:                       # a resistance is no gain
            return None
        val = sp.Rational(val)
        at0, rest = [], {}
        for mm, c in terms:
            if mm[i] == 0:
                at0.append((mm, c))
            else:
                key = mm[:i] + (0,) + mm[i + 1:]
                rest[key] = rest.get(key, 0) + c * val ** mm[i]
        if not at0:
            return None
        rest = [(mm, c) for mm, c in rest.items() if c != 0]
        if not rest:
            return sp.Integer(0), sp.Integer(1)
        return self._cancelled(ring.from_terms(rest), ring.from_terms(at0))


def cramer_poly(A: sp.Matrix, rhs: list, outputs: list[int],
                reciprocal: tuple = ()):
    """Cramer's rule over a polynomial ring: CramerJob(...).solve()."""
    return CramerJob(A, rhs, outputs, reciprocal).solve()


# --------------------------------------------------------- size estimate
def estimate_terms(A: sp.Matrix, rhs: list, outputs: list[int],
                   reciprocal: tuple = (), draws: int = 256,
                   seed: int = 0xC1AC):
    """Estimated number of terms of det(A) and of each Cramer numerator,
    from numeric determinants alone: (den, [num per task]).

    Parseval: for a polynomial D = SUM c_m x^m the mean of |D|^2 over
    independent random points x_i = exp(j theta_i) on the unit circles
    is SUM |c_m|^2. The coefficients of a fully symbolic MNA determinant
    are +-1, rarely +-2, so the mean of |det A(x)|^2 over a few hundred
    draws estimates its number of terms -- before any polynomial is
    multiplied, in a fraction of a second. Measured within a factor of
    two from 128 terms to 132 000.

    The count is that of the matrix as given. For a hybrid solve pass
    the fully symbolic matrix: the count is then an upper bound, since
    numeric values merge terms.

    Raises PolyDetUnsupported for entries that are not polynomials."""
    import numpy as np

    n = A.rows
    gens, _, a_terms, z_terms = _poly_entries(A, list(rhs), reciprocal)

    def pack(terms, width):
        idx, exps, cof = [], [], []
        for (i, j), tl in terms.items():
            for m, c in tl:
                idx.append(i * width + j)
                exps.append(m)
                cof.append(float(c))
        return (np.asarray(idx, dtype=np.intp),
                np.asarray(exps, dtype=float).reshape(len(idx), len(gens)),
                np.asarray(cof, dtype=complex))

    rng = np.random.default_rng(seed)
    theta = 2j * np.pi * rng.random((draws, len(gens)))
    row = np.arange(draws)[:, None]

    def evaluate(packed, size):
        idx, exps, cof = packed
        M = np.zeros((draws, size), dtype=complex)
        if len(idx):
            np.add.at(M, (row, idx[None, :]),
                      cof[None, :] * np.exp(theta @ exps.T))
        return M

    def count(M):
        with np.errstate(over="ignore", invalid="ignore"):
            d2 = np.abs(np.linalg.det(M)) ** 2
        d2 = d2[np.isfinite(d2)]
        return float(d2.mean()) if len(d2) else float("inf")

    M = evaluate(pack(a_terms, n), n * n).reshape(draws, n, n)
    den = count(M)
    nums = []
    for zt, k in zip(z_terms, outputs):
        Mk = M.copy()
        Mk[:, :, k] = evaluate(pack(zt, 1), n)
        nums.append(count(Mk))
    return den, nums
