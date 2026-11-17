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
class _FlintRing:
    """fmpq_mpoly: sparse multivariate polynomials over QQ in C."""

    def __init__(self, names: list[str]):
        import flint

        self._fmpq = flint.fmpq
        # fmpq_mpoly arrived in python-flint 0.7; an older flint raises
        # here and _make_ring takes the sympy ring instead
        self.ctx = flint.fmpq_mpoly_ctx.get(tuple(names), "lex")
        self.zero = self.ctx.from_dict({})

    def from_terms(self, terms):
        return self.ctx.from_dict(
            {m: self._fmpq(int(c.p), int(c.q)) for m, c in terms})

    @staticmethod
    def terms(p):
        return [(m, sp.Rational(int(c.p), int(c.q)))
                for m, c in p.to_dict().items()]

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
                 reciprocal: tuple = (), max_minors: int | None = None):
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
        """A term list as an expanded sympy expression.

        The hand-over is where a direct solve spends its time: two
        orders of magnitude more per term than the ring arithmetic.
        Add(*[c * Mul(*factors)]) sends every term through sympy's
        flatten, which gathers powers and coefficients that the ring
        already guarantees are gathered: the monomials are distinct and
        each generator appears once. So the canonical objects are built
        directly -- factors in sympy's own order with the coefficient
        first, terms in sympy's own order with the constant first --
        and come out equal to the flattened ones, hash included, in a
        fifth of the time (tests/test_polydet.py holds the two equal)."""
        try:
            from sympy.core.add import _addsort
            from sympy.core.mul import _mulsort
        except ImportError:                       # pragma: no cover
            return self._to_sympy_flatten(terms)
        gens, powers = self.gens, self._powers
        out, const = [], None
        # the sympy objects weigh more than the polynomials they come
        # from: the memory budget covers them too
        check = (self.minors.check_memory
                 if self.minors._mem0 is not None else None)
        for n, (m, c) in enumerate(terms):
            if check is not None and not n & 0xFFF:
                check()
            f = []
            for i, e in enumerate(m):
                if e:
                    pw = powers.get((i, e))
                    if pw is None:
                        pw = powers[(i, e)] = gens[i] ** e
                    f.append(pw)
            self._factors += len(f)
            if not f:
                const = c
                continue
            if len(f) > 1:
                _mulsort(f)
            if c != 1:
                f.insert(0, c)
            out.append(f[0] if len(f) == 1
                       else sp.Mul._from_args(tuple(f), is_commutative=True))
        _addsort(out)
        if const is not None:
            out.insert(0, const)
        if not out:
            return sp.Integer(0)
        if len(out) == 1:
            return out[0]
        return sp.Add._from_args(tuple(out), is_commutative=True)

    def _to_sympy_flatten(self, terms):
        """The same expression through sympy's constructors: the
        reference _to_sympy is held to."""
        gens = self.gens
        return sp.Add(*[c * sp.Mul(*[g ** e for g, e in zip(gens, m) if e])
                        for m, c in terms])

    def _unflip(self, *term_lists):
        """G = 1/R back to R: multiply every list through by R^m, m the
        largest degree in G among them, which turns exponent e into
        m - e."""
        out = [list(t) for t in term_lists]
        for i in self.flip:
            m = max((mm[i] for t in out for mm, _ in t), default=0)
            out = [[(mm[:i] + (m - mm[i],) + mm[i + 1:], c) for mm, c in t]
                   for t in out]
        return out

    def det(self) -> sp.Expr:
        """The determinant as an expanded sympy polynomial, multiplied
        by the power of each resistance that clears its denominators.
        A ratio of two evaluations of it is exact."""
        (terms,) = self._unflip(self.ring.terms(self._den()))
        return self._to_sympy(terms)

    def _pair(self, tn, td):
        """Two term lists over the ring, already coprime, as a sympy
        (numerator, denominator): resistances restored, coefficients
        scaled to coprime integers -- the form sympy's cancel returned
        -- with a positive leading denominator."""
        tn, td = self._unflip(tn, td)
        coeffs = [c for _, c in tn + td]
        scale = sp.Rational(sp.ilcm(1, *[c.q for c in coeffs]),
                            sp.igcd(0, *[c.p for c in coeffs]))
        if max(td)[1] < 0:
            scale = -scale
        return (self._to_sympy([(mm, c * scale) for mm, c in tn]),
                self._to_sympy([(mm, c * scale) for mm, c in td]))

    def _cancelled(self, num, den):
        """num/den, both nonzero ring polynomials, as a sympy pair."""
        ring = self.ring
        g = ring.gcd(num, den)                   # monic over QQ
        return self._pair(ring.terms(ring.exquo(num, g)),
                          ring.terms(ring.exquo(den, g)))

    def solve(self, progress=None):
        """(pairs, den_is_zero): one sympy (numerator, denominator) per
        task, cancelled against each other, both expanded polynomials
        with coprime integer coefficients.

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
                reduced.append((ring.terms(ring.exquo(num, g)),
                                ring.terms(ring.exquo(den, g))))
        t1 = time.perf_counter()
        self._factors = 0
        pairs = [(sp.Integer(0), sp.Integer(1)) if r is None
                 else self._pair(*r) for r in reduced]
        n_terms = sum(len(r[0]) + len(r[1]) for r in reduced if r)
        self.stats.update(
            t_ring=t1 - t0, t_sympy=time.perf_counter() - t1,
            terms=n_terms,
            factors=self._factors / n_terms if n_terms else 0.0)
        if progress is not None:
            progress(max(self.n_minors, 1), max(self.n_minors, 1))
        return pairs, False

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
