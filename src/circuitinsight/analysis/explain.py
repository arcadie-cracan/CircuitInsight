"""Explain the numerals: which parameters a collapsed coefficient is made of.

A hybrid solve substitutes every unkept parameter before solving, so the
numbers in a simplified expression -- the 4.832e-5 multiplying gds in a
lowest-order denominator -- are sums of products of parameters whose
names are gone by the time anyone can ask. This module ranks the
contributors without re-solving anything symbolically.

The mathematics that makes it cheap and mostly exact: det A is
MULTILINEAR in the stamp values (every stamp is rank-one), so for a
parameter that stamps linearly the quantity

    share(p) = p * (d c_k / d p) / c_k

is not a heuristic: it is exactly the fraction of coefficient c_k
carried by the Leibniz terms that contain p. Shares of different
parameters overlap -- a term g1*g2*CL counts fully toward g1, g2 and CL
-- so they do not sum to one; each answers "how much of this number
flows through that parameter". Resistors stamp as 1/r and matched
groups stamp several times; their shares are first-order log-
sensitivities instead, which still rank correctly.

All derivatives for ALL parameters come from one inverse per s-sample:

    d det/d p (s_j) = det(s_j) * tr(A(s_j)^-1 dA/dp)

with dA/dp a sparse constant pattern (times s for reactances), and the
per-coefficient derivatives recovered through the same inverse
Vandermonde the all-numeric solver uses. That reconstruction is
hopeless in float64 -- at 18 integer points its condition number eats
all 16 digits -- so the coefficient pass runs in exact rationals
(python-flint), as the engine itself does, and the per-numeral pass in
mpfr at `dps` digits or, self-checked, in float64 on complex circles.

A transfer or a loop gain is a ratio of combinations of such
determinants, A with columns replaced. By Cramer's rule each is det A
times a small determinant of entries of A^-1, so one inverse per sample
serves all of them. Where the solve divides out a common factor of
numerator and denominator, a part of the circuit the output does not
see or a factor held by matched values, the coefficient pass divides it
out too, with each polynomial's derivative following its own roots, so
it explains the coefficients on screen.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import mpmath as mp
import sympy as sp

from ..engine.interp import _s_degree_bound, _vinv_rows
from ..engine.mna import S, MnaError, MnaSystem

__all__ = ["CoefficientStory", "NumeralStory", "explain_coefficients",
           "explain_loop_coefficients", "explain_loop_per_numeral",
           "explain_per_numeral_cancelled",
           "explain_loop_per_numeral_fast", "explain_per_numeral", "explain_per_numeral_fast", "mono_key",
           "ratio_contributors", "ratio_lines"]


def mono_key(powers: dict) -> str:
    """Canonical name of a kept-monomial: 'CL·gm_I0_NM3', '1' for the
    constant term. Keys are symbol names (or Symbols), values integer
    exponents. The GUI derives the same key from the displayed
    expression's terms, so a numeral on screen and its NumeralStory
    meet on this string."""
    items = sorted((str(n), int(e)) for n, e in powers.items() if e)
    return "·".join(f"{n}^{e}" if e > 1 else n for n, e in items) or "1"


@dataclass
class NumeralStory:
    """One collapsed numeral of the hybrid expression: the coefficient
    of s^k · monomial(kept letters) in N or D, and who builds it."""
    part: str                      # "num" | "den"
    k: int                         # power of s
    mono: str                      # kept-monomial key (mono_key), '1' = none
    value: float                   # the numeral, on a shared N/D scale
    contributors: list = field(default_factory=list)   # (name, share) desc.
    approx: bool = False           # fast pass could not confirm this slot

    def describe(self, top: int = 6) -> str:
        who = ", ".join(f"{n} {s:+.0%}"
                        for n, s in self.contributors[:top])
        m = "" if self.mono == "1" else f" · {self.mono}"
        mark = "≈ " if self.approx else ""
        return (f"{self.part} s^{self.k}{m}: "
                f"{mark}{who or '(no single contributor)'}")


@dataclass
class CoefficientStory:
    """One power of s in one polynomial: its value and who builds it."""
    part: str                      # "num" | "den"
    k: int                         # power of s
    value: float                   # coefficient, on a shared N/D scale
    contributors: list = field(default_factory=list)   # (name, share) desc.

    def describe(self, top: int = 3) -> str:
        """Grouped by parameter family (gm, gds, gmbs, caps ...): the gm
        chain is the shared scaffolding of every coefficient, while the
        families that DIFFER between coefficients -- the gds pair behind
        a DC term, the cap behind an s term -- are what the numeral is
        about. A share near 100% means the parameter multiplies
        essentially every term; above 100% means cancellation or a
        repeated appearance (matched groups stamp their symbol twice)."""
        fams: dict[str, list] = {}
        for n, s in self.contributors:
            fams.setdefault(n.split("_", 1)[0], []).append((n, s))
        bits = []
        for items in sorted(fams.values(), key=lambda it: -abs(it[0][1])):
            head = ", ".join(f"{n} {s:+.0%}" for n, s in items[:top])
            if len(items) > top:
                head += f" (+{len(items) - top} more)"
            bits.append(head)
        if not bits:
            bits = ["no single parameter reaches the share floor"]
        return f"{self.part} s^{self.k}: " + "; ".join(bits)


def _to_mpf(x) -> mp.mpf:
    r = sp.Rational(x)
    return mp.mpf(int(r.p)) / mp.mpf(int(r.q))


def ratio_contributors(stories, a, b, *, top: int = 8,
                       min_share: float = 0.02):
    """Attribution of a DISPLAYED numeral, which is never one coefficient
    but a ratio of two: log-sensitivities SUBTRACT in a ratio, so a
    parameter with the same share in both coefficients -- the gm chain
    that scales every term -- cancels and contributes nothing. What
    remains is what actually shapes the numeral. `a` and `b` are
    (part, k) pairs; returns [(name, diff_share)] ranked by magnitude,
    or None when either coefficient has no story."""
    def find(pk):
        for st in stories:
            if (st.part, st.k) == pk:
                return dict(st.contributors)
        return None

    A, B = find(a), find(b)
    if A is None or B is None:
        return None
    out = [(n, A.get(n, 0.0) - B.get(n, 0.0)) for n in set(A) | set(B)]
    out = [(n, d) for n, d in out if abs(d) >= min_share]
    out.sort(key=lambda t: -abs(t[1]))
    return out[:top]


def ratio_lines(stories, top: int = 6, shown=None) -> list[str]:
    """The displayed numerals, attributed: A0 (lowest num over lowest
    den coefficient) and each adjacent same-part pair -- the pole/zero
    scale ratios the factored form and the root formulas are built
    from (exact for well-separated real roots).

    Each line carries its NUMBERS: the operating-point value of the
    ratio (A0 as a gain, pole/zero scales as frequencies) and, via
    `shown` ((part, k) -> string), the collapsed numeral the expression
    displays for that coefficient -- the bridge from the number on
    screen to its contributors."""
    import math

    from ..units import eng

    shown = shown or {}
    vals = {(st.part, st.k): st.value for st in stories}
    ks = {p: sorted(st.k for st in stories if st.part == p)
          for p in ("num", "den")}

    def value(a, b, kind):
        va, vb = vals.get(a), vals.get(b)
        if not va or not vb:
            return ""
        r = va / vb
        if kind == "hz":
            return f" = {eng(abs(r) / (2 * math.pi), 'Hz')}"
        return f" = {eng(r, sig=4)}"

    def seen(a):
        return f" — the {shown[a]} numeral" if a in shown else ""

    entries = []
    if ks["num"] and ks["den"]:
        a, b = ("num", ks["num"][0]), ("den", ks["den"][0])
        entries.append((f"A0{value(a, b, 'gain')}  "
                        f"(num s^{a[1]} / den s^{b[1]}{seen(a)})", a, b))
    for part, label in (("den", "pole scale"), ("num", "zero scale")):
        kk = ks[part]
        for i in range(len(kk) - 1):
            a, b = (part, kk[i]), (part, kk[i + 1])
            entries.append(
                (f"{label} {i}{value(a, b, 'hz')}  "
                 f"({part} s^{kk[i]} / s^{kk[i + 1]}{seen(a)})", a, b))
    lines = []
    for label, a, b in entries:
        rc = ratio_contributors(stories, a, b, top=top)
        if rc:
            lines.append(label + ": " + ", ".join(
                f"{n} {d:+.0%}" for n, d in rc))
    return lines


def explain_coefficients(system: MnaSystem, out: str, *, exclude=(),
                         top: int = 24, min_share: float = 0.02,
                         dps: int = 60,
                         progress=None) -> list[CoefficientStory]:
    """Rank, for every coefficient of N(s) and D(s) at the operating
    point, the parameters that carry its value.

    `exclude` names the KEPT symbols -- they are already letters in the
    expression, so the question is only about what collapsed. Shares
    below `min_share` are dropped as noise."""
    if out not in system.node_index:
        raise MnaError(f"output node {out!r} not found (or it is ground)")
    col = system.node_index[out]
    z = sp.ImmutableMatrix(system.z)
    return _explain_dets(system, [(1, ((col, z),))], [(1, ())],
                         exclude=exclude, top=top, min_share=min_share,
                         dps=dps, progress=progress)


def explain_loop_coefficients(system: MnaSystem, probe: str, *,
                              exclude=(), top: int = 24,
                              min_share: float = 0.02, dps: int = 60,
                              progress=None) -> list[CoefficientStory]:
    """explain_coefficients for the Tian loop gain at `probe`.

    T = -N/(D - N) is linear in four determinants of the probe system,
    det A, two cofactors and a second-order minor, each a determinant of
    A with one or two columns replaced by unit vectors
    (loopgain.tian_linear). Each has its parameter derivatives from one
    inverse per s-sample, as det A has, and the coefficients of the
    numerator -N and the denominator D - N take the same integer
    combination of them. The stories read like a transfer's: "num" is
    the numerator of T, "den" its denominator."""
    from .loopgain import tian_linear

    num, den = tian_linear(system, probe)
    return _explain_dets(system, num, den, exclude=exclude, top=top,
                         min_share=min_share, dps=dps, progress=progress)


def _rep_vectors(reps, subs, conv=None):
    """The replacements of one determinant as [(column, vector)], the
    vector either a row index for the unit vector e_row or a sparse
    {row: (v0, v1)}, v(s) = v0 + s*v1, its numbers converted by `conv`
    (mpmath by default)."""
    conv = conv or _to_mpf
    out = []
    for c, v in reps:
        if isinstance(v, int):
            out.append((c, v))
            continue
        vec = {}
        for i, e in enumerate(sp.Matrix(v).xreplace(subs)):
            if e == 0:
                continue
            if e.free_symbols - {S}:
                raise MnaError("a replaced column holds symbols: "
                               f"{sorted(map(str, e.free_symbols))}")
            e1 = sp.diff(e, S)
            vec[i] = (conv(sp.Rational(e.xreplace({S: sp.Integer(0)}))),
                      conv(sp.Rational(e1)))
        out.append((c, vec))
    return tuple(out)


def _small_det(G, one=None):
    """Determinant of a k x k list matrix, k small; `one` for k = 0.
    Entries may be numbers or arrays of them."""
    k = len(G)
    if k == 0:
        return mp.mpf(1) if one is None else one
    if k == 1:
        return G[0][0]
    if k == 2:
        return G[0][0] * G[1][1] - G[0][1] * G[1][0]
    acc = 0
    for j in range(k):
        minor = [[G[a][b] for b in range(k) if b != j]
                 for a in range(1, k)]
        acc = acc + (-1) ** j * G[0][j] * _small_det(minor, one)
    return acc


def _cofactors(G, one=None):
    """Cofactor matrix of a small list matrix: d det G = sum dG * cof."""
    k = len(G)
    return [[(-1) ** (i + j)
             * _small_det([[G[a][b] for b in range(k) if b != j]
                           for a in range(k) if a != i], one)
             for j in range(k)] for i in range(k)]


def _cramer_at(inv, n, det_a, pv, s, vecs, num, den, zero):
    """num and den and their parameter derivatives at one sample, from
    one inverse of A as a list of rows (the Cramer form of _sweep).
    pv maps a parameter to its entries (i, j, d0, d1), dA/dp = d0 +
    s*d1 at (i, j); vecs maps each replacement set to _rep_vectors."""
    one = zero + 1
    dvs = {p: [(i, j, d0 + s * d1) for (i, j, d0, d1) in entries]
           for p, entries in pv.items()}
    tr = {}
    for p, lst in dvs.items():
        t = zero
        for i, j, d in lst:
            t = t + d * inv[j][i]
        tr[p] = t
    cache = {}

    def rep(reps):
        xs = []
        for _c, v in vecs[reps]:
            if isinstance(v, int):
                xs.append([inv[r][v] for r in range(n)])
            else:
                xs.append([sum((inv[r][i] * (v0 + s * v1)
                                for i, (v0, v1) in v.items()), zero)
                           for r in range(n)])
        cols = [c for c, _v in vecs[reps]]
        k = len(cols)
        G = [[xs[j][cols[i]] for j in range(k)] for i in range(k)]
        dg = _small_det(G, one)
        cof = _cofactors(G, one)
        dd = {}
        for p, lst in dvs.items():
            dsum = zero
            for i in range(k):
                row = inv[cols[i]]
                for j in range(k):
                    xj = xs[j]
                    acc = zero
                    for a, b, d in lst:
                        acc = acc + row[a] * d * xj[b]
                    dsum = dsum - acc * cof[i][j]
            dd[p] = tr[p] * dg + dsum
        return dg, dd

    val, der = {}, {}
    for part, spec in (("num", num), ("den", den)):
        v = zero
        dp = {p: zero for p in dvs}
        for c, reps in spec:
            if reps not in cache:
                cache[reps] = rep(reps)
            dg, dd = cache[reps]
            v = v + c * dg
            for p in dvs:
                dp[p] = dp[p] + c * dd[p]
        val[part] = det_a * v
        der[part] = {p: det_a * dp[p] for p in dvs}
    return val, der


def _cramer_batch(inv, s_pts, dvs, vecs, num, den):
    """_cramer_at over a batch of samples, inv shaped (m, L, n, n) and
    the results RELATIVE to det A, which the caller carries as a sign
    and a logarithm. dvs maps a parameter to [(i, j, dA_ij/dp)], each
    value an (m, L) array."""
    import numpy as np

    one = np.ones(inv.shape[:2], dtype=complex)
    tr = {}
    for p, lst in dvs.items():
        t = 0 * one
        for i, j, d in lst:
            t = t + d * inv[:, :, j, i]
        tr[p] = t
    cache = {}

    def rep(reps):
        xs = []
        for _c, v in vecs[reps]:
            if isinstance(v, int):
                xs.append(inv[:, :, :, v])
            else:
                x = 0
                for i, (v0, v1) in v.items():
                    x = x + inv[:, :, :, i] * (v0 + v1 * s_pts)[None, :,
                                                                 None]
                xs.append(x)
        cols = [c for c, _v in vecs[reps]]
        k = len(cols)
        G = [[xs[j][:, :, cols[i]] for j in range(k)] for i in range(k)]
        dg = _small_det(G, one)
        cof = _cofactors(G, one)
        dd = {}
        for p, lst in dvs.items():
            dsum = 0 * one
            for i in range(k):
                for j in range(k):
                    acc = 0 * one
                    for a, b, d in lst:
                        acc = acc + inv[:, :, cols[i], a] * d \
                            * xs[j][:, :, b]
                    dsum = dsum - acc * cof[i][j]
            dd[p] = tr[p] * dg + dsum
        return dg, dd

    val, der = {}, {}
    for part, spec in (("num", num), ("den", den)):
        v = 0 * one
        dp = {p: 0 * one for p in dvs}
        for c, reps in spec:
            if reps not in cache:
                cache[reps] = rep(reps)
            dg, dd = cache[reps]
            v = v + c * dg
            for p in dvs:
                dp[p] = dp[p] + c * dd[p]
        val[part], der[part] = v, dp
    return val, der


def _fq(x):
    """An exact rational as a python-flint fmpq."""
    import flint

    r = sp.Rational(x)
    return flint.fmpq(int(r.p), int(r.q))


def _explain_dets(system: MnaSystem, num, den, *, exclude, top,
                  min_share, dps, progress) -> list[CoefficientStory]:
    """The coefficient stories of num/den, each an integer combination
    [(coefficient, reps), ...] of determinants of A with the columns of
    `reps` replaced; () is det A itself.

    Exact throughout, in python-flint rationals: num, den and every
    parameter derivative of them are sampled at integer s through one
    exact inverse of A per point (_cramer_at) and interpolated, so every
    coefficient is exact, the highest included. The common factor
    g = gcd(num, den), which the solve divides out, is then divided out
    here too (_reduce_common), so the coefficients explained are those of
    the expression on screen. `dps` is not used: nothing is rounded."""
    import flint

    subs = {system.symbols[n]: sp.Rational(repr(v))
            for n, v in system.values.items() if n in system.symbols}
    A_num = system.A.xreplace(subs)
    free = set(A_num.free_symbols) - {S}
    if free:
        raise MnaError("explain_coefficients needs numeric values; "
                       f"missing {sorted(map(str, free))}")

    # per-symbol stamp patterns from a single pass over the nonzero
    # ENTRIES (the attribution.py lesson: per-symbol matrix diffs on a
    # 30x30 sympy matrix cost 20 s; per-entry scalar diffs are micro-ops)
    by_name = {s_: n_ for n_, s_ in system.symbols.items()}
    excl = set(exclude)
    patterns: dict[str, list] = {}
    for i in range(system.A.rows):
        for j in range(system.A.cols):
            e = system.A[i, j]
            if e == 0 or getattr(e, "is_Number", False):
                continue
            for sym in e.free_symbols - {S}:
                name = by_name.get(sym)
                if (name is None or name in excl
                        or name not in system.values):
                    continue
                d = sp.diff(e, sym).xreplace(subs)
                d1 = d.coeff(S)
                d0 = d - S * d1
                patterns.setdefault(name, []).append(
                    (i, j, _fq(d0), _fq(d1)))

    n = A_num.rows
    A0s = A_num.xreplace({S: sp.Integer(0)})
    A1s = A_num.diff(S)
    A0 = flint.fmpq_mat(n, n, [_fq(A0s[i, j]) for i in range(n)
                               for j in range(n)])
    A1 = flint.fmpq_mat(n, n, [_fq(A1s[i, j]) for i in range(n)
                               for j in range(n)])
    vecs = {r: _rep_vectors(r, subs, _fq)
            for _c, r in list(num) + list(den)}
    zero = flint.fmpq(0)
    pnames = list(patterns)
    L = _s_degree_bound(A_num) + 1
    pn, pd, dn, dd = _exact_polys(A0, A1, patterns, vecs, num, den, L,
                                  progress)
    if pn == 0 or pd == 0:
        raise MnaError("explain_coefficients: zero transfer function")
    rn, rdn = _reduce_common(pn, pd, dn)
    rd, rdd = _reduce_common(pd, pn, dd)

    cmax = max(abs(c) for P_ in (rn, rd) for c in P_.coeffs())
    raw = []                                 # (part, k, c, {p: share})
    for part, P_, D_ in (("num", rn, rdn), ("den", rd, rdd)):
        for k, c in enumerate(P_.coeffs()):
            if c == 0:
                continue
            sh = {}
            for p in pnames:
                dpk = D_[p].coeffs()
                dc = dpk[k] if k < len(dpk) else zero
                sh[p] = _fq(repr(system.values[p])) * dc / c
            raw.append((part, k, c, sh))
    # A parameter with the same share in every coefficient of both
    # polynomials multiplies num and den alike and leaves T unchanged:
    # the scale of a cancelled factor (monic here, so its leading
    # coefficient stays behind) or a constant common factor the
    # polynomial gcd cannot see. Its share says nothing and is dropped.
    common = _common_shares([sh for _pt, _k, _c, sh in raw])
    stories = []
    for part, k, c, sh in raw:
        shares = [(p, float(v)) for p, v in sh.items()
                  if p not in common and abs(float(v)) >= min_share]
        shares.sort(key=lambda t: -abs(t[1]))
        stories.append(CoefficientStory(
            part=part, k=k, value=float(c / cmax),
            contributors=shares[:top]))
    return stories


def _reduce_common(P, Q, dP):
    """P with the common factor g = gcd(P, Q) divided out, and the
    parameter derivatives of the quotient, all exact (fmpq_poly).

    As a parameter moves, P = g_P * P' with g_P the factor whose roots
    continue those of g, monic like g. Differentiating,
    dP = dg_P * P' + g * dP', so dg_P = dP / P' mod g, the unique
    polynomial of degree below deg g, and dP' = (dP - P' dg_P) / g is
    an exact division. The same holds whether g is structural, a part of
    the circuit the output does not see, or held by matched values that
    the parameter breaks: each polynomial follows its own roots. A root
    of g that is also a root of P' leaves dP / P' undefined mod g; that
    is reported as an error, not guessed."""
    g = P.gcd(Q)
    if g.degree() <= 0:
        return P, dP
    P1, r = divmod(P, g)
    assert r == 0
    return P1, _reduce_by(P1, g, dP)


def _reduce_by(P1, g, dP):
    """The derivatives of P1 = P / g, given dP: dg = dP / P1 mod g, of
    degree below deg g, so g's leading coefficient is held, and
    dP1 = (dP - P1 dg) / g, an exact division (_reduce_common)."""
    import flint

    if g.degree() <= 0:
        c = g.coeffs()[0]
        return {p: d * flint.fmpq_poly([1 / c]) for p, d in dP.items()}
    h, u, _v = (P1 % g).xgcd(g)
    if h.degree() > 0:
        raise MnaError("explain: a root of the cancelled factor is a "
                       "multiple root of the polynomial; its shares are "
                       "not defined")
    inv = u * flint.fmpq_poly([1 / h.coeffs()[0]])
    out = {}
    for p, d in dP.items():
        dg = (d * inv) % g
        q, r = divmod(d - P1 * dg, g)
        assert r == 0, "the division by the common factor is exact"
        out[p] = q
    return out


def _exact_polys(A0, A1, patterns, vecs, num, den, L, progress=None):
    """num, den and their derivative per parameter as exact polynomials
    in s (fmpq_poly), from one exact inverse of A = A0 + s*A1 at each of
    L integer points (_cramer_at) and one matrix solve that
    interpolates every sequence at once. Returns (pn, pd, dn, dd), the
    last two {parameter: polynomial}."""
    import flint

    n = A0.nrows()
    zero = flint.fmpq(0)
    pnames = list(patterns)
    for base in (0, L, 7 * L):              # shift past a singular sample
        pts = list(range(base + 1, base + L + 1))
        cols = []                           # per point: num, den, d/dp ...
        try:
            for js, s in enumerate(pts):
                if progress is not None:
                    progress(js, L)
                M = A0 + A1 * s
                dA = M.det()
                if dA == 0:
                    raise ZeroDivisionError
                inv = M.inv().tolist()
                val, der = _cramer_at(inv, n, dA, patterns, flint.fmpq(s),
                                      vecs, num, den, zero)
                cols.append([val["num"], val["den"]]
                            + [der["num"][p] for p in pnames]
                            + [der["den"][p] for p in pnames])
            break
        except ZeroDivisionError:
            continue
    else:
        raise MnaError("explain: singular sample matrices")
    V = flint.fmpq_mat(L, L, [flint.fmpq(s) ** k for s in pts
                              for k in range(L)])
    m = 2 + 2 * len(pnames)
    Y = flint.fmpq_mat(L, m, [cols[i][c] for i in range(L)
                              for c in range(m)])
    C = V.solve(Y)
    polys = [flint.fmpq_poly([C[k, c] for k in range(L)]) for c in range(m)]
    return (polys[0], polys[1],
            dict(zip(pnames, polys[2:2 + len(pnames)])),
            dict(zip(pnames, polys[2 + len(pnames):])))


def transfer_spec(system: MnaSystem, out: str):
    """The transfer to `out` as the (num, den) determinant combinations
    the explanations take: det A with the output column replaced by the
    source vector, over det A."""
    if out not in system.node_index:
        raise MnaError(f"output node {out!r} not found (or it is ground)")
    z = sp.ImmutableMatrix(system.z)
    return [(1, ((system.node_index[out], z),))], [(1, ())]


def _common_shares(raw):
    """The parameters whose share is the same in every coefficient of
    both polynomials: they multiply num and den alike and leave the
    ratio unchanged (_explain_dets). raw holds one {parameter: share}
    per coefficient."""
    if not raw:
        return set()
    names = set().union(*raw)
    return {p for p in names if len({sh.get(p, 0) for sh in raw}) == 1}


def explain_per_numeral_cancelled(system: MnaSystem, num, den, keep,
                                  expr, *, top: int = 8,
                                  min_share: float = 0.02,
                                  max_grid: int | None = None,
                                  progress=None) -> list[NumeralStory]:
    """Per-numeral attribution of the solved hybrid expression `expr`,
    exact, with the common factor of num and den divided out.

    num and den are integer combinations of replaced-column determinants
    (explain_loop_coefficients, explain_coefficients), and `expr` their
    ratio as the solve returned it, a common factor G of numerator and
    denominator divided out. At each point of the kept symbols' integer
    grid, num, den and their parameter derivatives are exact polynomials
    in s (_exact_polys); G at that point is num over the numerator of
    `expr`, so the numerals reconstructed are exactly the ones `expr`
    displays, and the derivatives are carried through the division with
    G's leading coefficient held (_reduce_by). The kept axes are then
    interpolated exactly. One exact pass over the grid: max_grid bounds
    the number of grid points, an error past it."""
    import itertools

    import flint
    import numpy as np

    from ..engine.mna import hybrid_split

    subs, kept = hybrid_split(system, list(keep))
    if not kept:
        raise MnaError("per-numeral attribution needs a symbolic keep set")
    rec = [n for n in kept if n in system.reciprocal]
    if rec:
        raise MnaError(f"kept resistances (1/r stamps) not supported "
                       f"yet: {rec}")
    ksyms = [system.symbols[n] for n in kept]
    A = system.A.xreplace(subs)
    free = set(A.free_symbols) - {S} - set(ksyms)
    if free:
        raise MnaError("explain_per_numeral_cancelled needs numeric "
                       f"values; missing {sorted(map(str, free))}")
    degs = [max(1, int(system.stamp_counts.get(n, 1))) for n in kept]
    n_grid = 1
    for d in degs:
        n_grid *= d + 1
    if max_grid is not None and n_grid > max_grid:
        raise MnaError(f"the exact per-numeral pass needs {n_grid} grid "
                       f"points, over the limit of {max_grid}: keep fewer "
                       f"symbols")
    L = _s_degree_bound(A) + 1
    n = A.rows

    def terms(e):
        """[(fmpq coefficient, exponents over the kept)] of e."""
        if e == 0:
            return []
        p = sp.Poly(sp.expand(e), *ksyms, domain="QQ")
        return [(_fq(c), tuple(int(x) for x in ex)) for ex, c in p.terms()]

    adesc = []
    for i in range(n):
        for j in range(n):
            e = A[i, j]
            if e == 0:
                continue
            e1 = e.coeff(S)
            adesc.append((i, j, terms(sp.expand(e - S * e1)), terms(e1)))
    by_name = {s_: n_ for n_, s_ in system.symbols.items()}
    kept_set = set(kept)
    pdesc: dict[str, list] = {}
    for i in range(system.A.rows):
        for j in range(system.A.cols):
            e = system.A[i, j]
            if e == 0 or getattr(e, "is_Number", False):
                continue
            for sym in e.free_symbols - {S}:
                name = by_name.get(sym)
                if (name is None or name in kept_set
                        or name not in system.values):
                    continue
                d = sp.diff(e, sym).xreplace(subs)
                d1 = d.coeff(S)
                pdesc.setdefault(name, []).append(
                    (i, j, terms(sp.expand(d - S * d1)), terms(d1)))
    pnames = list(pdesc)
    vecs = {r: _rep_vectors(r, subs, _fq)
            for _c, r in list(num) + list(den)}
    num_e, den_e = sp.fraction(sp.together(expr))
    expr_poly = {part: sp.Poly(sp.expand(e), *ksyms, S, domain="QQ")
                 for part, e in (("num", num_e), ("den", den_e))}

    axes_pts = [list(range(1, d + 2)) for d in degs]
    shape_k = tuple(d + 1 for d in degs)
    zero = flint.fmpq(0)
    vals = {part: np.empty(shape_k + (L,), dtype=object)
            for part in ("num", "den")}
    ders = {part: {p: np.empty(shape_k + (L,), dtype=object)
                   for p in pnames} for part in ("num", "den")}
    for done, kidx in enumerate(itertools.product(
            *[range(d + 1) for d in degs])):
        kv = [axes_pts[a][kidx[a]] for a in range(len(degs))]

        def ev(tl):
            acc = zero
            for c, ex in tl:
                m = c
                for x, e in zip(kv, ex):
                    if e:
                        m = m * x ** e
                acc = acc + m
            return acc

        A0 = flint.fmpq_mat(n, n)
        A1 = flint.fmpq_mat(n, n)
        for (i, j, t0, t1) in adesc:
            if t0:
                A0[i, j] = ev(t0)
            if t1:
                A1[i, j] = ev(t1)
        pv = {p: [(i, j, ev(t0), ev(t1)) for (i, j, t0, t1) in ents]
              for p, ents in pdesc.items()}
        pn, pd, dn, dd = _exact_polys(A0, A1, pv, vecs, num, den, L)
        point = dict(zip(ksyms, kv))
        shown = {}
        for part in ("num", "den"):
            e = expr_poly[part].as_expr().xreplace(point)
            cs = sp.Poly(e, S).all_coeffs()[::-1] if e != 0 else [0]
            shown[part] = flint.fmpq_poly([_fq(c) for c in cs])
        G, r = divmod(pn, shown["num"])
        G2, r2 = divmod(pd, shown["den"])
        # the expression's numerator and denominator may carry
        # different constants: the factors need only be proportional
        if (r != 0 or r2 != 0 or G == 0 or G2 == 0
                or G * G2.coeffs()[-1] != G2 * G.coeffs()[-1]):
            raise MnaError("the solved expression is not the ratio of "
                           "these determinants with a common factor "
                           "divided out")
        for part, P1, Gp, dP in (("num", shown["num"], G, dn),
                                 ("den", shown["den"], G2, dd)):
            dP1 = _reduce_by(P1, Gp, dP)
            cs = P1.coeffs()
            for k in range(L):
                vals[part][kidx + (k,)] = cs[k] if k < len(cs) else zero
            for p in pnames:
                dc = dP1[p].coeffs()
                for k in range(L):
                    ders[part][p][kidx + (k,)] = (dc[k] if k < len(dc)
                                                  else zero)
        if progress is not None:
            progress(done + 1, n_grid)

    rows = [np.array([[_fq(sp.Rational(int(q.numerator),
                                       int(q.denominator)))
                        for q in row] for row in
                      _vinv_rows([sp.Rational(v) for v in pts])],
                     dtype=object) for pts in axes_pts]

    def recon(t):
        cur = t
        for ax, R in enumerate(rows):
            cur = np.moveaxis(np.tensordot(R, cur, axes=([1], [ax])), 0, ax)
        return cur

    C = {part: recon(vals[part]) for part in ("num", "den")}
    DC = {part: {p: recon(ders[part][p]) for p in pnames}
          for part in ("num", "den")}
    raw = []
    for part in ("num", "den"):
        for idx in np.ndindex(*C[part].shape):
            v = C[part][idx]
            if v == 0:
                continue
            sh = {p: _fq(repr(system.values[p])) * DC[part][p][idx] / v
                  for p in pnames}
            raw.append((part, idx, v, sh))
    common = _common_shares([sh for *_x, sh in raw])
    scale = max(abs(v) for _p, _i, v, _s in raw)
    stories = []
    for part, idx, v, sh in raw:
        contr = [(p, float(x)) for p, x in sh.items()
                 if p not in common and abs(float(x)) >= min_share]
        contr.sort(key=lambda t: -abs(t[1]))
        stories.append(NumeralStory(
            part=part, k=int(idx[-1]),
            mono=mono_key({kept[i]: idx[i] for i in range(len(kept))}),
            value=float(v / scale), contributors=contr[:top]))
    return stories


def explain_per_numeral(system: MnaSystem, out: str, keep, *,
                        top: int = 8, min_share: float = 0.02,
                        dps: int = 60, progress=None) -> list[NumeralStory]:
    """Every collapsed numeral of the hybrid transfer to `out`, with
    its contributors (_per_numeral_exact)."""
    if out not in system.node_index:
        raise MnaError(f"output node {out!r} not found (or it is ground)")
    col = system.node_index[out]
    z = sp.ImmutableMatrix(system.z)
    return _per_numeral_exact(system, [(1, ((col, z),))], [(1, ())], keep,
                              top=top, min_share=min_share, dps=dps,
                              progress=progress)


def explain_loop_per_numeral(system: MnaSystem, probe: str, keep, *,
                             top: int = 8, min_share: float = 0.02,
                             dps: int = 60,
                             progress=None) -> list[NumeralStory]:
    """explain_per_numeral for the Tian loop gain at `probe`: the
    numerals of the numerator and denominator of T = -N/(D - N)."""
    from .loopgain import tian_linear

    num, den = tian_linear(system, probe)
    return _per_numeral_exact(system, num, den, keep, top=top,
                              min_share=min_share, dps=dps,
                              progress=progress)


def _per_numeral_exact(system: MnaSystem, num, den, keep, *,
                       top: int = 8, min_share: float = 0.02,
                       dps: int = 60,
                       progress=None) -> list[NumeralStory]:
    """Attribution of EVERY collapsed numeral of the hybrid expression:
    the coefficient n_{k,m} of s^k · monomial_m(kept letters), with the
    parameters that carry it.

    The operating-point sweep cannot separate the monomials -- keeps at
    their values arrive pre-summed -- so this pass varies the KEPT
    symbols over the same small integer grid the hybrid solver uses
    (degree = stamp count per axis) and reconstructs both the numeral
    tensor and its derivative tensors per unkept parameter through
    inverse-Vandermonde contractions along every axis. One matrix
    inverse per (grid point, s-sample) serves all parameters via
    tr(A^-1 dA/dp). Shares are exact for linear stamps, per numeral.
    Measured on the 413-primitive fc: 3.6 s at 2 keeps, 108 s for the
    5-keep story set -- on demand and cached."""
    import itertools

    import numpy as np

    from ..engine.mna import hybrid_split

    subs, kept = hybrid_split(system, list(keep))
    if not kept:
        raise MnaError("per-numeral attribution needs a symbolic keep set")
    rec = [n for n in kept if n in system.reciprocal]
    if rec:
        raise MnaError(f"kept resistances (1/r stamps) not supported "
                       f"yet: {rec}")
    ksyms = [system.symbols[n] for n in kept]
    A = system.A.xreplace(subs)
    free = set(A.free_symbols) - {S} - set(ksyms)
    if free:
        raise MnaError("explain_per_numeral needs numeric values; "
                       f"missing {sorted(map(str, free))}")

    degs = [max(1, int(system.stamp_counts.get(n, 1))) for n in kept]
    L = _s_degree_bound(A) + 1

    # everything numeric runs on gmpy2 mpfr scalars in plain Python
    # lists: mpmath's dict-backed matrix paid ~2 s per grid point on a
    # 30x30 system (det and inverse each re-decomposing), which turned
    # the fc-scale pass into hours. C-speed scalars + one Gauss-Jordan
    # per matrix (det and inverse from the same elimination) bring the
    # same computation to tens of milliseconds per point.
    import gmpy2

    bits = int(dps * 3.4) + 34
    n = A.rows
    by_name = {s_: n_ for n_, s_ in system.symbols.items()}
    kept_set = set(kept)

    with gmpy2.context(precision=bits):
        g0 = gmpy2.mpfr(0)

        def desc(matrix):
            # per nonzero entry: (i, j, terms0, terms1) with each terms
            # list [(mpfr coeff, exps over kept)] -- EXACT conversion of
            # the substituted rationals (a lambdify float literal would
            # truncate them to 16 digits and poison the reconstruction)
            out = []
            for i in range(n):
                for j in range(n):
                    e = matrix[i, j]
                    if e == 0:
                        continue
                    e1 = e.coeff(S)
                    e0 = sp.expand(e - S * e1)
                    t0 = _g_terms(e0, ksyms)
                    t1 = _g_terms(e1, ksyms)
                    if t0 or t1:
                        out.append((i, j, t0, t1))
            return out

        adesc = desc(A)

        patterns: dict[str, list] = {}
        for i in range(system.A.rows):
            for j in range(system.A.cols):
                e = system.A[i, j]
                if e == 0 or getattr(e, "is_Number", False):
                    continue
                for sym in e.free_symbols - {S}:
                    name = by_name.get(sym)
                    if (name is None or name in kept_set
                            or name not in system.values):
                        continue
                    d = sp.diff(e, sym).xreplace(subs)
                    d1 = d.coeff(S)
                    d0 = sp.expand(d - S * d1)
                    patterns.setdefault(name, []).append(
                        (i, j, _g_terms(d0, ksyms), _g_terms(d1, ksyms)))

        def mpfr_of(r):
            return gmpy2.mpfr(gmpy2.mpq(int(r.p), int(r.q)))

        vecs = {r: _rep_vectors(r, subs, mpfr_of)
                for _c, r in list(num) + list(den)}

        axes_pts = [list(range(1, d + 2)) for d in degs]
        shape_k = tuple(d + 1 for d in degs)
        n_grid = 1
        for d in degs:
            n_grid *= d + 1

        for s_base in (0, L, 7 * L):        # shift past singular samples
            s_pts = list(range(s_base + 1, s_base + L + 1))
            try:
                T = {p: np.empty(shape_k + (L,), dtype=object)
                     for p in ("num", "den")}
                D = {part: {p: np.empty(shape_k + (L,), dtype=object)
                            for p in patterns} for part in ("num", "den")}
                done = 0
                for kidx in itertools.product(
                        *[range(d + 1) for d in degs]):
                    kv = [axes_pts[ax][kidx[ax]]
                          for ax in range(len(degs))]

                    def ev(terms):
                        acc = g0
                        for c, exps in terms:
                            m = c
                            for x, e in zip(kv, exps):
                                if e:
                                    m = m * x ** e     # int power, exact
                            acc = acc + m
                        return acc

                    def build(dsc):
                        M0 = [[g0] * n for _ in range(n)]
                        M1 = [[g0] * n for _ in range(n)]
                        for (i, j, t0, t1) in dsc:
                            if t0:
                                M0[i][j] = ev(t0)
                            if t1:
                                M1[i][j] = ev(t1)
                        return M0, M1

                    A0, A1 = build(adesc)
                    pv = {p: [(i, j, ev(t0), ev(t1))
                              for (i, j, t0, t1) in entries]
                          for p, entries in patterns.items()}
                    for js, sv in enumerate(s_pts):
                        MA = [[A0[r][c2] + sv * A1[r][c2]
                               for c2 in range(n)] for r in range(n)]
                        dA, Ainv = _gj_det_inv(MA, n, g0)
                        val, der = _cramer_at(Ainv, n, dA, pv, sv, vecs,
                                              num, den, g0)
                        for part in ("num", "den"):
                            T[part][kidx + (js,)] = val[part]
                            for p in patterns:
                                D[part][p][kidx + (js,)] = der[part][p]
                    done += 1
                    if progress is not None:
                        progress(done, n_grid)
                break
            except ZeroDivisionError:
                continue
        else:
            raise MnaError("explain_per_numeral: singular sample matrices")

        rows_axes = [_rows_g(pts) for pts in axes_pts]
        rows_axes.append(_rows_g(s_pts))

        def recon(tensor):
            cur = tensor
            for ax, R in enumerate(rows_axes):
                cur = np.moveaxis(
                    np.tensordot(R, cur, axes=([1], [ax])), 0, ax)
            return cur

        C = {part: recon(T[part]) for part in ("num", "den")}
        DC = {part: {p: recon(D[part][p]) for p in patterns}
              for part in ("num", "den")}

        scale = max(abs(v) for part in ("num", "den")
                    for v in C[part].flat if v != 0)
        floor = scale * gmpy2.mpfr("1e-18")
        stories = []
        for part in ("num", "den"):
            for idx in np.ndindex(*C[part].shape):
                v = C[part][idx]
                if abs(v) <= floor:
                    continue
                mono = mono_key({kept[i]: idx[i]
                                 for i in range(len(kept))})
                contr = []
                for p in patterns:
                    share = float(gmpy2.mpfr(repr(system.values[p]))
                                  * DC[part][p][idx] / v)
                    if abs(share) >= min_share:
                        contr.append((p, share))
                contr.sort(key=lambda t: -abs(t[1]))
                stories.append(NumeralStory(
                    part=part, k=int(idx[-1]), mono=mono,
                    value=float(v / scale), contributors=contr[:top]))
    return stories


def _rows_g(pts):
    """Inverse-Vandermonde rows for integer points as mpfr (object
    ndarray) -- the exact QQ rows of the engine, converted once at the
    working precision for the tensor contractions."""
    import gmpy2
    import numpy as np

    rows = _vinv_rows([sp.Rational(v) for v in pts])
    m = len(rows)
    out = np.empty((m, m), dtype=object)
    for i in range(m):
        for j in range(m):
            q = rows[i][j]
            out[i, j] = gmpy2.mpfr(gmpy2.mpq(int(q.numerator),
                                             int(q.denominator)))
    return out


def _g_terms(expr, ksyms):
    """Polynomial expr in the kept symbols as [(mpfr coeff, exps)] --
    the exact-rational coefficients converted once at working
    precision."""
    import gmpy2

    if expr == 0:
        return []
    p = sp.Poly(expr, *ksyms, domain="QQ")
    out = []
    for exps, c in p.terms():
        out.append((gmpy2.mpfr(gmpy2.mpq(int(c.numerator),
                                         int(c.denominator))),
                    tuple(int(e) for e in exps)))
    return out


def _gj_det_inv(M, n, zero):
    """Gauss-Jordan with partial pivoting on [M | I]: determinant and
    inverse from ONE elimination. M is a list of row lists (consumed).
    Raises ZeroDivisionError on a singular pivot -- the caller shifts
    the sample points."""
    one = zero + 1
    for i in range(n):
        M[i] = M[i] + [one if j == i else zero for j in range(n)]
    det = one
    for cp in range(n):
        piv = max(range(cp, n), key=lambda r: abs(M[r][cp]))
        if M[piv][cp] == 0:
            raise ZeroDivisionError
        if piv != cp:
            M[cp], M[piv] = M[piv], M[cp]
            det = -det
        prow = M[cp]
        pval = prow[cp]
        det = det * pval
        inv_p = 1 / pval
        for j in range(cp, 2 * n):
            prow[j] = prow[j] * inv_p
        for r in range(n):
            if r == cp:
                continue
            f = M[r][cp]
            if f == 0:
                continue
            rr = M[r]
            for j in range(cp, 2 * n):
                rr[j] = rr[j] - f * prow[j]
    return det, [row[n:] for row in M]


def explain_per_numeral_fast(system: MnaSystem, out: str, keep, expr,
                             *, top: int = 8, min_share: float = 0.02,
                             rel_tol: float = 1e-2,
                             progress=None) -> list[NumeralStory]:
    """The float64 deep pass for the hybrid transfer to `out`, whose
    solved expression is `expr` (_per_numeral_fast)."""
    if out not in system.node_index:
        raise MnaError(f"output node {out!r} not found (or it is ground)")
    col = system.node_index[out]
    z = sp.ImmutableMatrix(system.z)
    return _per_numeral_fast(system, [(1, ((col, z),))], [(1, ())], keep,
                             expr, top=top, min_share=min_share,
                             rel_tol=rel_tol, progress=progress)


def explain_loop_per_numeral_fast(system: MnaSystem, probe: str, keep,
                                  expr, *, top: int = 8,
                                  min_share: float = 0.02,
                                  rel_tol: float = 1e-2,
                                  progress=None) -> list[NumeralStory]:
    """The float64 deep pass for the Tian loop gain at `probe`, whose
    solved hybrid expression is `expr`."""
    from .loopgain import tian_linear

    num, den = tian_linear(system, probe)
    return _per_numeral_fast(system, num, den, keep, expr, top=top,
                             min_share=min_share, rel_tol=rel_tol,
                             progress=progress)


def _common_shares_float(raw, parts, tol: float = 1e-4):
    """_common_shares for float shares: the parameters whose share is
    the same, within `tol`, in every numeral of `raw`. Empty unless the
    numerals cover both polynomials, the condition under which a common
    share cancels in the ratio. The tolerance sits above the float noise
    of a confirmed share (measured 2e-6 on a loop gain) and far below
    any share a designer reads."""
    if not raw or not {"num", "den"} <= set(parts):
        return set()
    names = set().union(*raw)
    out = set()
    for p in names:
        vals = [sh.get(p, 0.0) for sh in raw]
        if max(vals) - min(vals) <= tol * max(1.0, max(map(abs, vals))):
            out.add(p)
    return out


def _power_radii(exact, vscale, L) -> list:
    """Circle radii aimed at each power of s: from the roots of the
    displayed numerator and denominator at the operating point, the
    geometric mean of each pair of consecutive root magnitudes, a decade
    below the smallest and above the largest. Empty when no roots."""
    import numpy as np

    out = []
    for part in ("num", "den"):
        coef = np.zeros(L)
        for key, v in exact.items():
            if key[0] != part:
                continue
            idx = key[1:]
            coef[idx[-1]] += v * float(np.prod(vscale ** np.array(idx[:-1])))
        nz = np.flatnonzero(coef)
        if len(nz) < 2:
            continue
        c = coef[: nz[-1] + 1]
        lo = nz[0]
        with np.errstate(all="ignore"):
            roots = np.roots(c[lo:][::-1])
        mags = np.sort(np.abs(roots[np.isfinite(roots)]))
        mags = mags[mags > 0]
        if not len(mags):
            continue
        out.append(mags[0] / 10.0)
        out += [float(np.sqrt(a * b)) for a, b in zip(mags[:-1], mags[1:])]
        out.append(mags[-1] * 10.0)
    return sorted(r for r in out if np.isfinite(r) and r > 0)


def _consensus_scale(Cp, exact, part, anchor, tol: float = 1e-6):
    """The kernel's scale for one polynomial at one radius: the ratio
    kernel/exact on which the most slots agree, within `tol`.

    It was the ratio at the largest exact coefficient alone. A radius
    rebuilds only a band of powers of s, and the largest coefficient can
    lie outside it: on a twelve-letter loop gain the denominator's
    anchor sat at s^2, rebuilt badly at every radius, and its error was
    passed to every slot, so the s^0 and s^1 numerals the radius did
    rebuild were all flagged (198 of 199). The slots a radius rebuilds
    agree on one ratio; the ones it does not scatter. Ties go to the
    anchor's cluster, then to the larger coefficients."""
    import numpy as np

    keys = [k for k in exact if k[0] == part and exact[k] != 0]
    if not keys:
        return Cp[anchor[1:]] / exact[anchor]
    r = np.array([Cp[k[1:]] / exact[k] for k in keys])
    w = np.array([abs(exact[k]) for k in keys])
    ok = np.isfinite(r) & (r != 0)
    if not ok.any():
        return Cp[anchor[1:]] / exact[anchor]
    rr, ww = r[ok], w[ok]
    close = np.abs(rr[:, None] - rr[None, :]) <= tol * np.abs(rr[:, None])
    count = close.sum(axis=1)
    best = count.max()
    pick = np.flatnonzero(count == best)
    at = [i for i, k in enumerate(np.array(keys, dtype=object)[ok])
          if tuple(k) == tuple(anchor)]
    if at and at[0] in pick:
        return rr[at[0]]
    return rr[pick[np.argmax(ww[pick])]]


def _per_numeral_fast(system: MnaSystem, num, den, keep, expr, *,
                      top: int = 8, min_share: float = 0.02,
                      rel_tol: float = 1e-2,
                      share_tol: float = 1e-3,
                      strict_tol: float = 1e-6,
                      progress=None) -> list[NumeralStory]:
    """The float64 deep pass: same stories as explain_per_numeral at a
    measured ~20x (fc 5-keep: 108.6 s exact vs 5.5 s), imprecise but
    self-validating.

    Three measured facts shape the design (spike, 2026-08-02):
      * s samples live on a scaled COMPLEX CIRCLE, so the s-axis
        inverse Vandermonde is a unitary DFT -- the 1e13-conditioned
        integer grid ate all of float64 (shares off by O(1)); on the
        circle the surviving shares matched exact to 4e-8.
      * The numeral SLOTS and displayed values come from the solved
        expression `expr` (exact, already computed) -- float64 cannot
        classify which coefficients exist (kept-axis cancellation
        deposits real-valued noise into zero slots).
      * Each slot's kernel coefficient is cross-checked against the
        exact one; a slot off by more than rel_tol at every radius is
        delivered with approx=True instead of being silently wrong.
      * The coefficient does not vouch for the shares, so a slot is
        trusted only when the shares of its two best radii agree within
        share_tol, or, with one radius left, when its coefficient is
        within strict_tol of exact. Measured 2026-11-29: on the Miller
        transfer two radii disagreed on a share by 2e-3 under a
        coefficient within 1 %, and on GitHub's runners a loop-gain
        share read 1.5 % off, both trusted by the coefficient alone.

    Shares are kernel-ratio DC/C, so the arbitrary display scaling of
    `expr` (sp.cancel may divide a constant through) never enters.
    """
    import itertools

    import gmpy2
    import numpy as np

    from ..engine.mna import hybrid_split

    subs, kept = hybrid_split(system, list(keep))
    if not kept:
        raise MnaError("per-numeral attribution needs a symbolic keep set")
    rec = [n for n in kept if n in system.reciprocal]
    if rec:
        raise MnaError(f"kept resistances (1/r stamps) not supported "
                       f"yet: {rec}")
    ksyms = [system.symbols[n] for n in kept]
    A = system.A.xreplace(subs)
    free = set(A.free_symbols) - {S} - set(ksyms)
    if free:
        raise MnaError("explain_per_numeral_fast needs numeric values; "
                       f"missing {sorted(map(str, free))}")
    vecs = {r: _rep_vectors(r, subs, float)
            for _c, r in list(num) + list(den)}

    degs = [max(1, int(system.stamp_counts.get(n, 1))) for n in kept]
    L = _s_degree_bound(A) + 1
    n = A.rows
    by_name = {s_: n_ for n_, s_ in system.symbols.items()}
    kept_set = set(kept)

    # ---- exact slots from the solved expression -------------------------
    # normalize BEFORE any float conversion: fc-scale coefficients are
    # thousands of bits and float(c) is inf, which poisoned sigma and
    # flagged every slot. Exact division by the largest coefficient
    # first keeps every representable slot in float range.
    num_e, den_e = sp.fraction(sp.together(expr))
    raw: dict[tuple, object] = {}
    for part, e in (("num", num_e), ("den", den_e)):
        try:
            poly = sp.Poly(sp.expand(e), *ksyms, S)
        except sp.PolynomialError as exc:
            raise MnaError(f"expr is not polynomial in the kept "
                           f"symbols: {exc}") from None
        for mexps, c in poly.terms():
            ex = tuple(int(x) for x in mexps)
            if any(x > d for x, d in zip(ex[:-1], degs)) or ex[-1] >= L:
                raise MnaError("expr degrees exceed the stamp-count "
                               "bounds: not the hybrid solve of this "
                               "system/keep")
            raw[(part,) + ex] = c
    if not raw:
        raise MnaError("expr has no terms")
    cmax = abs(max(raw.values(), key=lambda c: abs(c)))
    exact = {k: float(c / cmax) for k, c in raw.items()}

    # ---- descriptors: float coefficients of every entry and pattern ----
    with gmpy2.context(precision=238):
        def desc(matrix):
            o = []
            for i in range(n):
                for j in range(n):
                    e = matrix[i, j]
                    if e == 0:
                        continue
                    e1 = e.coeff(S)
                    e0 = sp.expand(e - S * e1)
                    t0 = [(float(c), x) for c, x in _g_terms(e0, ksyms)]
                    t1 = [(float(c), x) for c, x in _g_terms(e1, ksyms)]
                    if t0 or t1:
                        o.append((i, j, t0, t1))
            return o

        adesc = desc(A)
        patterns: dict[str, list] = {}
        for i in range(system.A.rows):
            for j in range(system.A.cols):
                e = system.A[i, j]
                if e == 0 or getattr(e, "is_Number", False):
                    continue
                for sym in e.free_symbols - {S}:
                    name = by_name.get(sym)
                    if (name is None or name in kept_set
                            or name not in system.values):
                        continue
                    d = sp.diff(e, sym).xreplace(subs)
                    d1 = d.coeff(S)
                    d0 = sp.expand(d - S * d1)
                    patterns.setdefault(name, []).append(
                        (i, j,
                         [(float(c), x) for c, x in _g_terms(d0, ksyms)],
                         [(float(c), x) for c, x in _g_terms(d1, ksyms)]))
    pnames = list(patterns)

    # ---- the kernel -----------------------------------------------------
    # each kept axis samples at the symbol's PHYSICAL value times the
    # small integers: the recovered products c_m * v^m are the
    # physically balanced quantities (they sum to the same det), so the
    # tensor's dynamic range collapses to the physical spread instead
    # of the raw coefficients' -- measured on fc: integer grids left
    # only the top ~13 decades of slots inside float64. The exact v^m
    # is divided back out after reconstruction, losing nothing.
    vscale = np.array([float(system.values.get(nm, 1.0)) or 1.0
                       for nm in kept])
    # each kept axis samples on a COMPLEX CIRCLE too, like s: its
    # inverse Vandermonde is then a unitary DFT. Small integers 1..d+1
    # were ill-conditioned per axis, and the conditioning compounds
    # across axes -- measured on a twelve-letter loop gain: the best
    # radius rebuilt s^0 and s^1 to 1e-3 only and no radius rebuilt the
    # higher powers, so 198 of 199 numerals came back unconfirmed
    axes_pts = [np.exp(2j * np.pi * np.arange(d + 1) / (d + 1))
                for d in degs]
    shape_k = tuple(d + 1 for d in degs)
    grid_idx = np.array(list(itertools.product(
        *[range(d + 1) for d in degs])), dtype=int)
    G = len(grid_idx)
    KV = np.stack([axes_pts[a][grid_idx[:, a]] * vscale[a]
                   for a in range(len(degs))], axis=1)

    def ev_chunk(terms, kvc):
        acc = np.zeros(len(kvc), dtype=complex)
        for c, exps in terms:
            t = np.full(len(kvc), c, dtype=complex)
            for a, e in enumerate(exps):
                if e:
                    t *= kvc[:, a] ** e
            acc += t
        return acc

    a0m = sum(abs(v) for (_, _, t0, _) in adesc for v, _ in t0)
    a1m = sum(abs(v) for (_, _, _, t1) in adesc for v, _ in t1)
    base_s0 = a0m / a1m if a1m else 1.0

    def eq_det_inv(M):
        # row/column equilibration: MNA entries span ~10 decades and a
        # raw float64 LU loses the small pivots outright
        r = np.abs(M).max(axis=2)
        r[r == 0.0] = 1.0
        M1 = M / r[:, :, None]
        c = np.abs(M1).max(axis=1)
        c[c == 0.0] = 1.0
        sg, ld = np.linalg.slogdet(M1 / c[:, None, :])
        ld = ld + np.log(r).sum(axis=1) + np.log(c).sum(axis=1)
        inv = np.linalg.inv(M1 / c[:, None, :]) / c[:, :, None] \
            / r[:, None, :]
        return sg, ld, inv

    CH = 64
    # inverse of V[j, m] = w^(j m) on the unit circle: w^(-j m) / (d+1)
    rows = [np.conj(np.vander(pts, increasing=True)).T / len(pts)
            for pts in axes_pts]

    def sweep(radius, pass_ix, n_pass):
        """One full grid sweep at one circle radius. Returns (C, DC) or
        None when a sample circle hits a singularity."""
        s_pts = radius * np.exp(2j * np.pi * np.arange(L) / L)
        SGv = np.empty((G, L), dtype=complex)
        LDv = np.empty((G, L))
        VAL = {p: np.empty((G, L), dtype=complex) for p in ("num", "den")}
        TR = {part: {p: np.empty((G, L), dtype=complex) for p in pnames}
              for part in ("num", "den")}
        for lo in range(0, G, CH):
            hi = min(lo + CH, G)
            kvc = KV[lo:hi]
            m = hi - lo

            def build(dsc):
                M0 = np.zeros((m, n, n), dtype=complex)
                M1 = np.zeros((m, n, n), dtype=complex)
                for (i, j, t0, t1) in dsc:
                    if t0:
                        M0[:, i, j] = ev_chunk(t0, kvc)
                    if t1:
                        M1[:, i, j] = ev_chunk(t1, kvc)
                return M0, M1

            A0c, A1c = build(adesc)
            MA = (A0c[:, None] + s_pts[None, :, None, None]
                  * A1c[:, None]).reshape(m * L, n, n)
            sgA, ldA, Ainv = eq_det_inv(MA)
            if not np.isfinite(ldA).all():
                return None
            SGv[lo:hi] = sgA.reshape(m, L)
            LDv[lo:hi] = ldA.reshape(m, L)
            Ainv = Ainv.reshape(m, L, n, n)
            # every determinant of the combination is det A times a
            # small determinant of entries of A^-1 (_cramer_batch), so
            # they share det A's sign-and-logarithm scale
            dvs = {p: [(i, j, ev_chunk(t0, kvc)[:, None]
                        + s_pts[None, :] * ev_chunk(t1, kvc)[:, None])
                       for (i, j, t0, t1) in patterns[p]]
                   for p in pnames}
            val, der = _cramer_batch(Ainv, s_pts, dvs, vecs, num, den)
            for part in ("num", "den"):
                VAL[part][lo:hi] = val[part]
                for p in pnames:
                    TR[part][p][lo:hi] = der[part][p]
            if progress is not None:
                progress(pass_ix * G + hi, n_pass * G)

        s0_pow = radius ** np.arange(L)

        def recon(t):
            # samples sit at r*w^j with w = exp(+2j*pi/L): the coeff of
            # s^k is the FORWARD DFT bin over L (ifft returns the bins
            # index-reversed -- measured: every non-symmetric slot wrong)
            cur = (np.fft.fft(t.reshape(shape_k + (L,)), axis=-1)
                   / (L * s0_pow))
            for ax, R in enumerate(rows):
                cur = np.moveaxis(np.tensordot(R, cur, axes=([1], [ax])),
                                  0, ax)
                # undo the physical axis scaling: recovered c_m * v^m
                sh = [1] * cur.ndim
                sh[ax] = -1
                cur = cur / (vscale[ax]
                             ** np.arange(shape_k[ax])).reshape(sh)
            return cur

        C = {}
        DC = {}
        det = SGv * np.exp(LDv - LDv.mean())
        for part in ("num", "den"):
            C[part] = recon(det * VAL[part])
            DC[part] = {p: recon(det * TR[part][p]) for p in pnames}
        return C, DC

    # one radius balances only a band of s-orders: on fc the pole spread
    # is ~6 decades, so a single circle confirmed k<=2 and lost the rest.
    # Three radii two decades apart cover the spread; a slot is trusted
    # when ANY radius reproduces its exact coefficient.
    radii = [base_s0, base_s0 * 1e-2, base_s0 * 1e2]
    # ... and one circle aimed at each power of s: the s^k term
    # dominates between the k-th and (k+1)-th root magnitudes, so a
    # radius at their geometric mean rebuilds that power's numerals.
    # The three fixed radii left every s^2..s^4 numeral of a twelve-
    # letter loop gain unconfirmed (127 of 199)
    for r_ in _power_radii(exact, vscale, L):
        if all(abs(np.log10(r_ / q)) > 0.3 for q in radii):
            radii.append(r_)
    passes = []
    for ix, base_r in enumerate(radii):
        for r_ in (base_r, base_r * 1.37):    # dodge singular circles
            got = sweep(r_, ix, len(radii))
            if got is not None:
                passes.append(got)
                break
    if not passes:
        raise MnaError("explain_per_numeral_fast: singular samples at "
                       "every radius")

    # ---- stories: exact slots, kernel shares, per-slot cross-check -----
    anchor = {}
    for key, v in exact.items():
        part = key[0]
        if part not in anchor or abs(v) > abs(exact[anchor[part]]):
            anchor[part] = key
    aligned = []
    for C, DC in passes:
        sigma = {part: _consensus_scale(C[part], exact, part,
                                        anchor[part])
                 for part in anchor}
        aligned.append((C, DC, sigma))

    def shares_at(C, DC, part, idx):
        c_k = C[part][idx]
        if c_k == 0:
            return {}
        return {p: float((system.values[p] * DC[part][p][idx] / c_k).real)
                for p in pnames}

    rows = []
    for key, v_ex in sorted(exact.items(),
                            key=lambda kv: (kv[0][0], kv[0][-1])):
        part, idx = key[0], key[1:]
        # every radius's coefficient against the exact one, best first:
        # the first radius within rel_tol was taken before, and a slot
        # 0.5 % off was used where another radius had it exact
        cands = []
        for C, DC, sigma in aligned:
            if sigma[part] == 0 or v_ex == 0:
                continue
            err = abs(C[part][idx] / sigma[part] - v_ex) / abs(v_ex)
            cands.append((float(err), C, DC))
        cands.sort(key=lambda t: t[0])
        good = [c for c in cands if c[0] <= rel_tol]
        if good:
            _e0, C, DC = good[0]
            shares = shares_at(C, DC, part, idx)
            # the coefficient alone does not vouch for the shares: on
            # GitHub's runners a coefficient within 1 % carried a share
            # 1.5 % off, unflagged. Two radii are two independent
            # samplings; their shares must agree. With one radius left,
            # its coefficient must be close to exact.
            if len(good) >= 2:
                other = shares_at(good[1][1], good[1][2], part, idx)
                gap = max((abs(v - other.get(p, 0.0))
                           for p, v in shares.items()), default=0.0)
                trusted = gap <= share_tol
            else:
                trusted = _e0 <= strict_tol
        else:
            C, DC = (cands[0][1], cands[0][2]) if cands \
                else aligned[0][:2]
            shares = shares_at(C, DC, part, idx)
            trusted = False
        rows.append((part, idx, v_ex, shares, trusted))
    # a parameter with the same share in every numeral of both
    # polynomials multiplies num and den alike and leaves the ratio
    # unchanged: the exact passes drop it (_common_shares), and this
    # one gave it to every numeral instead -- measured: the tail gm_MN2
    # at +99.5 % on each denominator s^0 numeral of a loop gain, where
    # the exact pass has none. Judged on the confirmed numerals, which
    # must cover both polynomials, within a float tolerance
    common = _common_shares_float(
        [sh for part, _i, _v, sh, ok in rows if ok],
        {part for part, _i, _v, _sh, ok in rows if ok})
    stories = []
    for part, idx, v_ex, shares, trusted in rows:
        contr = [(p, s) for p, s in shares.items()
                 if p not in common and abs(s) >= min_share]
        contr.sort(key=lambda t2: -abs(t2[1]))
        stories.append(NumeralStory(
            part=part, k=int(idx[-1]),
            mono=mono_key({kept[i]: idx[i] for i in range(len(kept))}),
            value=float(v_ex), contributors=contr[:top],
            approx=not trusted))
    return stories
