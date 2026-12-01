"""Sympy display transforms: rounding/factoring for presentation, the
memoized expression lines, KaTeX and clipboard LaTeX. Depends on
format only."""
from __future__ import annotations
import math
from ...units import eng  # noqa: E402,F401  (re-exported: view.eng)
from .format import SIG, _wrapped_product, latex_eng, op_unit


def round_expr(expr, sig: int = SIG, factored: bool = False):
    """Numbers to `sig` significant digits; symbols and integer exponents intact.

    The engine solves in exact rational arithmetic, so a fully-numeric result is
    a ratio of 60-digit integers — correct and unreadable. sympy's N() rounds the
    coefficients while leaving s**4 an integer power and any kept symbols alone.

    Rounding alone is not enough for a SYMBOLIC ratio. Numerator and denominator
    routinely carry an enormous common factor (exact rationals over big
    denominators), so A_0 prints as
        gm*(2.4e109*gm + 1.4e105) / (2.4e109*gds*gm + 1.4e105*gds + ...)
    Divide both by their polynomial content and the same expression is `gm/gds` --
    the textbook 5T gain. The formula was always there, buried under a factor
    nobody cancelled.

    Finally, N() leaves unit coefficients as `1.0` (`1.0*gds_MN1 + 1.0*gds_MP1`).
    Note sympy's Float(1.0) == 1 is False, so the fold must compare in floats.
    """
    import sympy as sp

    e = sp.cancel(sp.together(expr))

    # 1. Round, then cancel in an EXACT domain.
    # A common factor like (gm + eps) carries an eps differing in the 15th digit
    # between numerator and denominator, so cancel() cannot see it. Rounding makes
    # the two identical -- but cancel() will not do polynomial GCD over floats, so
    # feed it the rounded values as exact rationals. A_0 then collapses from a
    # four-term ratio to gm/(gds_n + gds_p): the textbook 5T gain. A display
    # transform within the rounding tolerance; the exact value is shown alongside.
    try:
        e = sp.cancel(sp.nsimplify(sp.N(e, sig), rational=True))
    except (sp.PolynomialError, ValueError, TypeError):
        pass

    # 2. THEN scale. Cancelling re-derives the coefficients, so normalizing before
    # this step is undone by it -- the scale must be the last thing applied.
    # Divide both sides by the denominator's largest coefficient: polynomial
    # *content* (their GCD) does not help, because the denominator carries extra
    # terms and nothing cancels exactly. Scaling leaves the ratio untouched and
    # brings 1e25-size coefficients onto a human range.
    num, den = sp.fraction(sp.together(e))
    syms = sorted(e.free_symbols, key=str)
    if syms and den != 1:
        try:
            coeffs = [abs(c) for c in sp.Poly(den, *syms).coeffs()]
            scale = max(coeffs) if coeffs else sp.Integer(1)
            if scale not in (0, 1):
                e = sp.expand(num / scale) / sp.expand(den / scale)
        except (sp.PolynomialError, ZeroDivisionError):
            pass

    e = sp.N(e, sig)

    # 3. Factor, if asked. Numerator and denominator can't cancel exactly (a
    # small term blocks the common factor -- that is what Simplify would prune),
    # but factoring each side EXPOSES the near-common factor, so you can see what
    # relaxing the budget would buy: A_0 -> gm*(gm + eps) / (gds_n*(gm+eps) + ...)
    # makes it obvious the (gm+eps) almost cancels. Exact, no accuracy traded.
    if factored:
        try:
            num, den = sp.fraction(sp.together(e))
            # factoring a huge polynomial is slow and the result is unreadable
            # anyway (that is the un-simplified case); only factor tidy ones.
            nterms = len(sp.Add.make_args(num)) + len(sp.Add.make_args(den))
            if nterms <= 40:
                # fold factor's monic 1.0*(...) wrapper FIRST, or the
                # grouping sees a Mul where the Add hides
                e = (_best_grouping(_fold_unit_floats(sp.factor(num)))
                     / _best_grouping(_fold_unit_floats(sp.factor(den))))
        except (sp.PolynomialError, sp.GeneratorsNeeded):
            pass

    e = _drop_common_scale(e, sig)
    return _fold_unit_floats(e)

def _best_grouping(side):
    """Partial structure sp.factor cannot see: when a side stays a raw
    Add (irreducible as a whole), collect() by the symbol shared by
    most terms exposes the near-common factor — the gm carried by four
    of five denominator terms in a cascode A0. Tries the few most-shared
    symbols and keeps the most compact form by count_ops; exact
    rearrangement, no value change."""
    from collections import Counter

    import sympy as sp

    terms = sp.Add.make_args(side)
    if len(terms) < 4:
        return side
    best, score = side, sp.count_ops(side)
    cnt = Counter(s for t in terms for s in t.free_symbols)
    for sym, n in cnt.most_common(6):
        if n < 2:
            break
        try:
            c = sp.collect(side, sym)
        except Exception:
            continue
        sc = sp.count_ops(c)
        if sc < score:
            best, score = c, sc
    return best

def _fold_unit_floats(e):
    """Float(±1.0) coefficients become Integers so sympy drops them as
    factors. Two producers: N() leaves unit coefficients as 1.0, and
    sp.factor over float coefficients is monic-with-a-Float — its RR
    content extraction wraps the result in an explicit 1.0*(...). Both
    rendered as a noise '1 ·' in the expression view."""
    import sympy as sp

    m = {}
    for a in e.atoms(sp.Float):
        if float(a) == 1.0:
            m[a] = sp.Integer(1)
        elif float(a) == -1.0:
            m[a] = sp.Integer(-1)
    return e.xreplace(m) if m else e

def _rgcd(a, b):
    """True rational GCD (sympy's gcd treats rationals as units over QQ and
    returns 1). gcd of numerators over lcm of denominators."""
    import sympy as sp

    a, b = sp.Rational(a), sp.Rational(b)
    if a == 0:
        return b
    if b == 0:
        return a
    return sp.Rational(sp.igcd(a.p, b.p), sp.ilcm(a.q, b.q))

def _dominant_scale(p, rel: float = 1e-6):
    """The GCD of a polynomial's numeric coefficients, taken only over the
    terms within `rel` of the largest |coeff| so a tiny parasitic term can
    not shrink it. None when there is nothing numeric."""
    import sympy as sp
    from functools import reduce

    cs = [abs(t.as_coeff_Mul()[0]) for t in sp.Add.make_args(sp.expand(p))
          if t.as_coeff_Mul()[0].is_number and t.as_coeff_Mul()[0] != 0]
    if not cs:
        return None
    top = max(float(c) for c in cs)
    keep = [sp.nsimplify(c, rational=True) for c in cs if float(c) >= rel * top]
    return reduce(_rgcd, keep) if keep else None

def _drop_common_scale(e, sig: int):
    """Remove a common numeric factor shared by numerator and denominator
    that sympy's float cancel()/factor() miss -- e.g. a balun's 0.5 on
    every term of a large A_0. Conservative: acts ONLY when both sides
    carry the SAME dominant scalar (gn == gd != 1), which the uniform
    balun factor satisfies but a genuine mixed-coefficient ratio does not,
    so no working expression is rescaled."""
    import sympy as sp

    try:
        num, den = sp.fraction(sp.together(e))
        gn, gd = _dominant_scale(num), _dominant_scale(den)
        if gn is None or gd is None or gn != gd or gn in (0, 1):
            return e
        return sp.N(sp.expand(num / gn) / sp.expand(den / gn), sig)
    except Exception:
        return e

def _expr_terms(poly) -> int:
    """len(Add.make_args(poly.as_expr())) of a Poly in s over a polynomial
    domain, without building the expression: thousands of terms on a full
    solve, built only to be found too many. as_expr keeps the coefficient
    of each s^k, k > 0, as one product, and spreads the constant one."""
    coeffs = poly.rep.to_list()
    if not coeffs:
        return 1
    return len(coeffs[-1]) + sum(1 for c in coeffs[:-1] if c)

def _numeral_tags(poly, part) -> dict:
    """Float -> 'part:power:monomial' for the numerals of a Poly in s:
    each numeral at its FINEST identity, the one the per-numeral pass
    resolves; a kept-monomial-free coefficient's numerals carry mono
    '1'. Floats are matched by VALUE (sympy Floats hash by value), so
    the tags survive a factored rendering wherever it kept the rounded
    coefficients intact."""
    import sympy as sp

    from ...analysis.explain import mono_key

    tags = {}
    for pw_s, coeff in poly.as_dict().items():
        rc = sp.expand(round_expr(coeff))
        for term in sp.Add.make_args(rc):
            c, rest = term.as_coeff_Mul()
            fl = ([c] if isinstance(c, sp.Float)
                  else list(term.atoms(sp.Float)))
            if not fl:
                continue
            pw = rest.as_powers_dict() if rest != 1 else {}
            key = mono_key({str(y): int(e) for y, e in pw.items()
                            if str(y) != "s"})
            for fa in fl:
                tags[fa] = f"{part}:{pw_s[0]}:{key}"
    return tags


def _edge_numerals(poly, part, edge) -> dict:
    """Float -> tag for the numerals of a root formula a0/a1 (edge).

    The formula is round_expr's form, scaled so one term reads 1, so
    each numeral it shows is a numeral of a0 or a1 DIVIDED BY that
    term's numeral (the normaliser). A numeral is matched to its own
    one by its kept-letter product, not by value: a monomial of the
    formula's numerator is one of a0's, of its denominator one of
    a1's. The tag is 'own/over', own = part:k:monomial, over the
    normaliser's; a value standing for several numerals (factoring
    groups equal ones) lists them, 'own1|own2/over'. A formula with no
    term reading 1 is scaled by a factor that is no numeral: its tags
    carry no '/over'. round_expr cancels what a0 and a1 share; a
    shared MONOMIAL (a kept gm in every term, field report: gm_MP1)
    is put back on each formula term before the match. Empty when the
    formula is still not a uniform rescale of a0 and a1 (a shared
    polynomial factor was cancelled), so the line keeps its own tag."""
    import sympy as sp

    from ...analysis.explain import mono_key

    def powers(rest):
        pw = rest.as_powers_dict() if rest != 1 else {}
        return {str(y): int(e) for y, e in pw.items() if str(y) != "s"}

    coeffs = dict(poly.as_dict())
    dval, dpow = {}, []                        # (k, mono) -> a_k numeral
    for k in (0, 1):
        for term in sp.Add.make_args(sp.expand(coeffs.get((k,), 0))):
            c, rest = term.as_coeff_Mul()
            if c != 0:
                pw = powers(rest)
                dval[(k, mono_key(pw))] = float(c)
                dpow.append(pw)
    if not dpow:
        return {}
    # the monomial every term of a0 and a1 shares: round_expr has
    # cancelled it from the formula
    common = {n: min(pw.get(n, 0) for pw in dpow) for n in dpow[0]}
    common = {n: e for n, e in common.items() if e > 0}
    shown = round_expr(edge, factored=True)
    fn, fd = sp.fraction(sp.together(shown))
    terms, unit = [], []                       # (k, mono, coeff)
    for k, side in ((0, fn), (1, fd)):
        for term in sp.Add.make_args(sp.expand(side)):
            c, rest = term.as_coeff_Mul()
            pw = powers(rest)
            m = mono_key(pw)
            if (k, m) not in dval:
                pw = {n: pw.get(n, 0) + common.get(n, 0)
                      for n in set(pw) | set(common)}
                m = mono_key(pw)
            if (k, m) not in dval or c == 0:
                return {}
            if (abs(abs(float(c)) - 1.0) < 1e-12
                    and not isinstance(c, sp.Float)):
                unit.append((k, m))
            terms.append((k, m, c))
    # the scale: the numeral of the term that reads 1, or, with no
    # such term, a common factor with no numeral of its own (tagged
    # without '/over': the hover gives the numerals' own shares)
    unit.sort()
    k0, m0, c0 = (unit[0] + (1,)) if unit else terms[0]
    kappa = dval[(k0, m0)] / float(c0)
    for k, m, c in terms:                      # one scale, or no match
        if abs(dval[(k, m)] / float(c) / kappa - 1.0) > 5e-3:
            return {}
    over = "/" + f"{part}:{k0}:{m0}" if unit else ""
    owns = {}
    for k, m, c in terms:
        if isinstance(c, sp.Float):
            owns.setdefault(abs(c), []).append(f"{part}:{k}:{m}")
    return {f: "|".join(sorted(v)) + over for f, v in owns.items()}


def root_numeral_map(result) -> dict:
    """{'p1': {Float: tag}, 'z1': {...}} -- each numeral of the root
    formula lines tied to its own numeral of D(s) or N(s) (see
    _edge_numerals). The Expression view tags with it and numeral_tips
    writes the hovers for the same tags. Memoized per result."""
    cache = getattr(result, "_root_numeral_cache", None)
    if cache is not None:
        return cache
    out = {}
    try:
        if getattr(result, "simplified", False):
            n, d = _num_den(result.tf)
            for tag, poly, part in (("p1", d, "den"), ("z1", n, "num")):
                edge = _edge_ratio(poly)
                if edge is not None:
                    m = _edge_numerals(poly, part, edge)
                    if m:
                        out[tag] = m
    except Exception:                          # noqa: BLE001
        out = {}
    try:
        object.__setattr__(result, "_root_numeral_cache", out)
    except Exception:                          # noqa: BLE001
        pass
    return out


def _raw_tf_lines(result, max_terms: int = 14, base: bool = True,
                  wrap: bool = False, aliases: dict | None = None):
    """H(s) = N(s)/D(s) with SYMBOLIC coefficients — the expanded textbook form
    (paper eq. 4), returned only when the expansion is compact enough to read.

    The reduced / low-order solve has clean coefficients (products like
    C_C C_L, C_C g_m, G_o1 G_o2); the full solve is a ratio of many-digit
    integers, so past ``max_terms`` this returns [] and the caller falls back to
    the numeric-root corners. Each denominator coefficient is factored on its own,
    so a sum of output conductances groups back into G_o1 G_o2 as written by hand.
    Returns a list of (label, latex) pairs, or [] when not applicable."""
    import sympy as sp

    try:
        npoly, dpoly = result.tf.num_den
    except Exception:
        return []
    s = result.tf.s
    if (npoly.domain.is_PolynomialRing and dpoly.domain.is_PolynomialRing
            and _expr_terms(npoly) + _expr_terms(dpoly) > max_terms):
        return []
    ne, de = npoly.as_expr(), dpoly.as_expr()
    if not ((ne.free_symbols | de.free_symbols) - {s}):
        return []                                     # nothing symbolic to show
    if len(sp.Add.make_args(ne)) + len(sp.Add.make_args(de)) > max_terms:
        return []                                     # too big -> numeric corners

    _term_tags = _numeral_tags

    def _per_coeff_factored(poly, part):
        # factor each s-power coefficient separately so a conductance sum groups
        # into a product (G_o1 G_o2) instead of expanding across the polynomial;
        # factor over floats is monic-with-a-Float, so fold its 1.0's out
        expr = sp.Integer(0)
        for powers, coeff in poly.as_dict().items():
            expr += (_fold_unit_floats(sp.factor(round_expr(coeff)))
                     * s ** powers[0])
        return latex_eng(expr, base, wrap, aliases,
                         num_tags=_term_tags(poly, part))

    n_tex = latex_eng(round_expr(sp.factor(ne), factored=True), base, wrap,
                      aliases, num_tags=_term_tags(npoly, "num"))
    return [("N(s) = ", n_tex), ("D(s) = ", _per_coeff_factored(dpoly, "den"))]

def prepare_display(result, base: bool = True, wrap: bool = False,
                    aliases: dict | None = None) -> None:
    """Warm the expensive display transforms OFF the GUI thread.

    The expression lines run round_expr — cancel/nsimplify over the
    full result, measured 3 s at a mere 1040 terms and tens of seconds
    on big hybrids — and used to freeze the app the moment a solve
    delivered. The worker calls this before emitting done; the GUI's
    own _expr_lines call then hits the per-result cache."""
    if getattr(result, "tf", None) is None:
        return
    try:
        _expr_lines(result, base=base, wrap=wrap, aliases=aliases)
    except Exception:
        pass

# head symbol, transfer label, SI unit and dB unit per quantity class
# (Result.qty): the common IEEE/textbook vocabulary -- A_V voltage
# gain, A_I current gain, transimpedance Z [ohm], transadmittance
# Y [S], loop gain T
_QTY_FORM = {
    "AV": (r"A_{V0}", "H(s) = ", "", "dB"),
    "AI": (r"A_{I0}", "H(s) = ", "", "dB"),
    "Z": ("Z_0", "Z(s) = ", "Ω", r"dB\Omega"),
    "Y": ("Y_0", "Y(s) = ", "S", "dBS"),
    "T": ("T_0", "T(s) = ", "", "dB"),
}


def _result_qty(result) -> str:
    """The Result's quantity class, with the pre-qty fallback (an old
    pickled result): an impedance out is 'Z', anything else 'AV'."""
    q = getattr(result, "qty", None)
    if q in _QTY_FORM:
        return q
    return ("Z" if str(getattr(result, "out", "") or "").startswith("Z")
            else "AV")


def _expr_lines(result, base: bool = True, wrap: bool = False,
                aliases: dict | None = None):
    """(label, latex) pairs — the readable form, not the raw expression.

    H(s) is given in factored pole/zero form: A0 times a product of corner-
    frequency factors. That is the textbook form the tool exists to produce, and
    it stays readable where the expanded polynomial — a ratio of 60-digit exact
    integers — does not. A right-half-plane root shows up as (1 - s/...), so its
    excess phase lag is visible in the form itself.

    Memoized per result: the transform is pure (same result, same
    flags, same lines) and expensive, and the worker pre-warms it so
    the GUI-thread call after a solve is a dictionary lookup.
    """

    key = (base, wrap, tuple(sorted((aliases or {}).items())))
    cache = getattr(result, "_expr_lines_cache", None)
    if cache is not None and key in cache:
        return cache[key]

    def _memo(lines):
        try:
            c = getattr(result, "_expr_lines_cache", None)
            if c is None:
                c = {}
                object.__setattr__(result, "_expr_lines_cache", c)
            c[key] = lines
        except Exception:
            pass
        return lines

    a0 = result.dc_gain.real if hasattr(result.dc_gain, "real") else result.dc_gain
    # the ratio's QUANTITY picks the symbol and unit (field report:
    # 'A_0 = 5.008e+04 (93.99 dB)' for a current-driven output voltage
    # -- that is a transimpedance, Z_0 in ohms): v/v A_{V0}, i/i
    # A_{I0}, v/i Z_0 [ohm], i/v Y_0 [S], loop gain T_0; and the DC
    # value prints in engineering notation like every other numeral
    head, hs, unit, dbu = _QTY_FORM.get(_result_qty(result),
                                        _QTY_FORM["AV"])
    from ...units import eng as _eng
    from .report import mid_gain

    # a band-pass result: the gain a designer quotes is the flat one in
    # the band, a_m / b_m, not H(0) = 0 (analysis/flatgain.py)
    fg = mid_gain(result)
    gain_db = result.dc_gain_db
    if fg is not None:
        a0, gain_db = fg.value, fg.db
        head = _MID_HEAD.get(_result_qty(result), r"A_{V,\mathrm{mid}}")

    raw = _eng(abs(float(a0)), unit, sig=4)
    num_s, _, unit_s = raw.rpartition("\u2009")
    if not num_s:
        num_s, unit_s = raw, ""
    unit_l = (r"\,\mathrm{" + unit_s.replace("Ω", r"\Omega") + "}"
              if unit_s else "")
    sign = "-" if float(a0) < 0 else ""
    numeric_a0 = (rf"{sign}{num_s}{unit_l}\quad"
                  rf"({gain_db:.2f}\,\mathrm{{{dbu}}})")
    if fg is not None:
        from ...units import eng as _e2

        numeric_a0 += (r"\quad\text{mid-band, flat "
                       + _e2(fg.f_lo, "Hz").replace("\u2009", " ")
                       + " to "
                       + _e2(fg.f_hi, "Hz").replace("\u2009", " ")
                       + "}")
    if not math.isfinite(float(a0)):
        # Z_in ~ 1/(s C_gs): no s = 0 value, which printed as nan
        numeric_a0 = r"\text{no DC value}"
    if wrap:
        numeric_a0 = rf"\htmlData{{num=A0}}{{{numeric_a0}}}"

    # When symbols are kept, A_0 IS the point — a ratio in gm/gds, not a number.
    # Round it (the exact form carries 40-digit integer coefficients), but do not
    # replace it with its value: that would throw away the answer the user asked
    # for. Fall back to the number only when nothing symbolic survives.
    lines = []
    a0_sym = None
    try:
        e = round_expr(_mid_ratio(result.tf, fg.m) if fg is not None
                       else _dc_ratio(result.tf), factored=True)
        if e.free_symbols:
            a0_sym = latex_eng(e, base, wrap, aliases, num_tags="A0")
    except Exception:
        a0_sym = None

    if a0_sym:
        lines.append((f"{head} = ", a0_sym))
        lines.append(("", rf"= {numeric_a0}"))
    else:
        lines.append((f"{head} = ", numeric_a0))

    # Dominant pole/zero as closed-form s-plane ROOTS in rad/s (paper eq. 6). The
    # root of a first-order edge is -a0/a1, so p1,z1 = -edge: an LHP pole comes out
    # negative and an RHP zero positive, matching the factored corners and
    # _fmt_root. Left in rad/s -- angular frequency is the natural home of an
    # s-plane root and drops the 1/2pi clutter. SIMPLIFIED forms only
    # (user decision 2026-08-29): there a0/a1 is the compact textbook
    # formula where a kept capacitance reads as a letter; on the EXACT
    # solve the same ratio is a wall of coefficient terms -- symbolic-
    # looking noise below an already-complete factored form.
    tf = result.tf
    shown_symbolic = False
    shown_roots = []                       # the root lines actually written
    numerals = []
    edge_pairs = (((r"p_1 = ", _num_den(tf)[1]),
                   (r"z_1 = ", _num_den(tf)[0]))
                  if getattr(result, "simplified", False) else ())
    for label, poly in edge_pairs:
        edge = _edge_ratio(poly)
        if edge is None:
            continue
        e = round_expr(-edge, factored=True)         # -edge = s-plane root (rad/s)
        if getattr(e, "free_symbols", set()):        # symbolic => worth showing
            tag = "p1" if label.startswith(r"p_") else "z1"
            # a numeral of a0 or a1 shown in the formula keeps its own
            # identity in N or D, so the per-numeral pass reaches it
            # here too, not only on the N(s), D(s) lines (field report:
            # the deep pass changed nothing on a p1 hover)
            own = (root_numeral_map(result).get(tag, {})
                   if wrap else {})
            lines.append((label, _root_tex(e, edge, tf, base, wrap, aliases,
                                           (tag, own) if own else tag)))
            check = _root_check_tex(tag, edge, tf)
            if check:
                lines.append(("", check))
            shown_symbolic = True
            shown_roots.append(label.split("=")[0].strip())
            numerals += _numeral_units(e)
    # the singularities come straight after the DC gain: they carry the
    # designer's insight, the polynomials behind them less so (field
    # request). Their units line follows them.
    if shown_symbolic and numerals:
        # what the numerals in the formulas are made of; each formula's
        # value and its error are on the line under it
        lines.append(("", _numerals_tex(numerals)))

    # Then H(s). When the expanded H(s) is compact -- the reduced /
    # low-order solve -- show it with SYMBOLIC coefficients: that IS the
    # textbook expression (paper eq. 4),
    # g_m1(g_m5 - C_C s)/(C_C C_L s^2 + C_C g_m5 s + G_o1 G_o2). For the full solve
    # the expansion is a ratio of many-digit integers, so fall back to the
    # numeric-root factored corners instead.
    raw = _raw_tf_lines(result, base=base, wrap=wrap, aliases=aliases)
    poles, zeros = list(result.poles_hz), list(result.zeros_hz)
    if raw:
        lines.append((hs, r"\dfrac{N(s)}{D(s)}"))
        lines += raw
    elif poles:
        lines.append((hs, head + r"\,\frac{N(s)}{D(s)}"))
        lines += _wrapped_product("N(s) = ", zeros)
        lines += _wrapped_product("D(s) = ", poles)

    # the note says HOW the form was made: "N,D: exact symbolic" once
    # closed a pruned lowest-order form, and the copied LaTeX of a form
    # over its tolerance read as final
    made = _made_tex(result)
    if shown_symbolic or made:
        coef = (r"symbolic\ coefficients" if raw
                else r"numeric\ corners")
        note = (r"\mathrm{N,D:\ " + (made + r",\ " if made else "")
                + coef + r".}")
        lines.append(("", note))
        over = _over_tex(result)
        if over:
            lines.append(("", over))
    return _memo(lines)


def _root_check_tex(tag: str, edge, tf) -> str:
    """The frequency a p1 or z1 formula gives at the operating point,
    beside the true lowest root of the displayed model, as the margin
    equation sets its named formulas beside the exact PM:
    f_p1 = |p_1|/2pi = 110 kHz, true 112 kHz (-1.5 %). Empty when the
    formula or the model has no value to compare."""
    import math

    import numpy as np
    import sympy as sp

    from ...units import eng

    try:
        w = complex(sp.N((-edge).xreplace(tf._subs_map())))
        roots = np.asarray(tf.poles() if tag == "p1" else tf.zeros(),
                           complex)
    except Exception:                             # noqa: BLE001
        return ""
    roots = roots[np.abs(roots) > 0]
    if not roots.size or not math.isfinite(abs(w)) or w == 0:
        return ""
    f_formula = abs(w) / (2 * math.pi)
    true = roots[np.argmin(np.abs(roots))]
    f_true = float(abs(true))
    err = f_formula / f_true - 1.0
    sym = r"p_1" if tag == "p1" else r"z_1"
    side = r",\ \mathrm{RHP}" if true.real > 0 else ""
    return (rf"f_{{{tag[0]}1}} = \frac{{|{sym}|}}{{2\pi}} = "
            rf"\text{{{eng(f_formula, 'Hz', sig=4)}}}\quad"
            rf"\text{{true {eng(f_true, 'Hz', sig=4)}}}{side}"
            rf"\ ({100 * err:+.1f}\,\%)")


def _numeral_units(e) -> list:
    """The numerals of a root formula with their units (dimensions.py):
    the lecturer of the usability rerun read "19.82 p" as picofarads and
    the pole failed their unit check; it is in S^2."""
    try:
        from ...dimensions import RAD_S, numeral_units

        return numeral_units(e, RAD_S)
    except Exception:                             # noqa: BLE001
        return []


def _numerals_tex(items) -> str:
    """One \\mathrm line: each numeral and its unit."""
    from ...dimensions import PURE, numeral_text, unit_tex

    seen, parts = set(), []
    for v, u in items:
        key = numeral_text(v)
        if key in seen:
            continue
        seen.add(key)
        if key[-2:] in (" u", " u"):
            key = key[:-1] + "µ"              # as latex_eng prints it
        num = key.replace(" ", r"\,").replace(" ", r"\,")
        num = r"\mathrm{" + num + "}"
        if u is None:
            parts.append(num + r"\mathrm{\ of\ no\ fixed\ unit}")
        elif u == PURE:
            parts.append(num + r"\mathrm{\ a\ pure\ number}")
        else:
            parts.append(num + r"\mathrm{\ in\ }" + unit_tex(u))
    return r"\mathrm{numerals:\ }" + r",\ ".join(parts)


def _made_tex(result) -> str:
    """How a form was made, as \\mathrm text, or "" for the exact solve."""
    if getattr(result, "reduced_order", False):
        poles = getattr(result, "poles_hz", None)
        n = 0 if poles is None else len(poles)
        return (rf"lowest\ order,\ {n}\ pole" + ("s" if n != 1 else ""))
    if getattr(result, "simplified", False):
        return r"terms\ pruned,\ all\ poles\ kept"
    return ""


def _over_tex(result) -> str:
    """A lowest-order form over its allowed error, said beside the form
    itself, or "" when it is within it or not judged that way."""
    if not getattr(result, "reduced_order", False):
        return ""
    score = getattr(result, "band_score", None)
    if (score is None or getattr(result, "band_score_unit", "") != "x budget"
            or score <= 1.0):
        return ""
    return (r"\mathrm{NOT\ within\ the\ allowed\ error\ of\ the\ full"
            rf"\ model:\ }}{score:.2g}\times\mathrm{{\ of\ it.}}")

def _root_tex(e, edge, tf, base, wrap, aliases, tag) -> str:
    """An s-plane root e = -edge in LaTeX. A root in the left half plane,
    negative at the operating point, is written as minus its positive
    form, -(2 g_a g_b + g_c g_d)/(C g_e), not with a minus on every
    numerator term (user preference); a right-half-plane root keeps its
    own sign."""
    from .format import latex_eng

    try:
        vals = getattr(tf, "values", {}) or {}
        point = {x: vals[str(x)] for x in e.free_symbols}
        lhp = complex(e.xreplace(point)).real < 0
    except Exception:                             # noqa: BLE001
        lhp = False
    if not lhp:
        return latex_eng(e, base, wrap, aliases, num_tags=tag)
    pos = round_expr(edge, factored=True)
    tex = latex_eng(pos, base, wrap, aliases, num_tags=tag)
    if pos.is_Add:
        tex = rf"\left({tex}\right)"
    return "-" + tex


def _num_den(tf):
    """(numerator, denominator) Polys in s of a TransferFunction."""
    return tf.num_den

#: the in-band gain's symbol per quantity (the DC ones: _QTY_FORM)
_MID_HEAD = {
    "AV": r"A_{V,\mathrm{mid}}",
    "AI": r"A_{I,\mathrm{mid}}",
    "Z": r"Z_{\mathrm{mid}}",
    "Y": r"Y_{\mathrm{mid}}",
    "T": r"T_{\mathrm{mid}}",
}


def _mid_ratio(tf, m: int):
    """The in-band gain a_m / b_m: the ratio of the s^m coefficients of
    N and D, kept letters and all (analysis/flatgain.py)."""
    n, d = tf.num_den
    return n.as_dict().get((m,), 0) / d.as_dict().get((m,), 1)


def _dc_ratio(tf):
    """H(0) as n(0)/d(0), for round_expr. tf.dc_gain() simplifies the same
    ratio, which was most of the time of a display; round_expr cancels it
    to the same rational function either way, so the lines do not change.
    A dc gain already computed is used as it is."""
    import sympy as sp

    got = tf.__dict__.get("_dc_gain")
    if got is not None:
        return got
    try:
        n, d = tf.num_den
    except Exception:                             # noqa: BLE001
        return tf.dc_gain()
    d0 = d.eval(0)
    return sp.zoo if d0 == 0 else n.eval(0) / d0

def _edge_ratio(poly):
    """a0/a1 of a Poly in s -- the dominant root's magnitude (rad/s) when the
    roots are well separated. This is what makes a kept capacitance appear: a0 is
    the DC coefficient (caps open at DC, so C-free), a1 is the first-order one
    (built FROM the caps), so a0/a1 is a ratio with the kept C in the bottom."""
    a = list(reversed(poly.all_coeffs()))            # ascending powers of s
    if len(a) >= 2 and a[0] != 0 and a[1] != 0:
        return a[0] / a[1]
    return None

def expr_value_map(result) -> dict:
    """Operating-point value of every symbol that appears in H(s), formatted for
    the hover tooltip: name -> '360 uS'. Names are the raw join keys -- the same
    identity the web view's \\htmlData tags carry."""
    vals = getattr(result.tf, "values", {}) or {}
    from ...engine.mna import tf_free_symbols

    present = {str(x) for x in tf_free_symbols(result.tf)}
    return {n: eng(v, op_unit(n)) for n, v in vals.items() if n in present}

def equivalent_lines(defs, base: bool = True, wrap: bool = False,
                     aliases: dict | None = None) -> list:
    """(label, latex) lines defining each lumped equivalent in its
    member symbols, with its value: G_{eq,net8} = g_{ds,NM6} + g_{ds,PM6}
    = 1.21 uS. Appended to the Expression view so the equivalent that
    appears in A0 is a definition the reader can look up."""
    from .format import eng, latex_eng, op_unit, symbol_tex

    lines = []
    for name, expr, val in defs:
        head = symbol_tex(name, base, aliases) + " = "
        body = latex_eng(expr, base, wrap, aliases)
        if val is not None:
            num = eng(val, op_unit(name)).replace(" ", " ").replace(
                "µ", "u")
            body += r"\quad= " + r"\,".join(
                rf"\mathrm{{{part}}}" for part in num.split())
        lines.append((head, body))
    return lines


def expr_katex(result, base: bool = True, aliases: dict | None = None,
               numerals: dict | None = None, numhint: str = "",
               equivalents=None, numticks: dict | None = None) -> dict:
    """Payload for the KaTeX web view: the readable expression lines with every
    device symbol identity-tagged (hover/click handles), plus the value map.
    ``numerals`` maps a numeral tag (num:k / den:k / A0 / p1 / z1) to its
    hover text from Explain the numbers; ``numhint`` is what a numeral
    hover shows when the explanation has not been computed yet.

    ``{"lines": [...], "values": {...}, "numerals": {...}, "numhint": ...}``"""
    lines = [f"{label}{tex}"
             for label, tex in _expr_lines(result, base=base, wrap=True,
                                           aliases=aliases)]
    if equivalents:
        lines += [f"{label}{tex}" for label, tex in equivalent_lines(
            equivalents, base=base, wrap=True, aliases=aliases)]
    from .format import katex_attr

    # the table's keys spelled as the tags ride in the page
    return {"lines": lines, "values": expr_value_map(result),
            "numerals": {katex_attr(k): v
                         for k, v in (numerals or {}).items()},
            "numticks": {katex_attr(k): v
                         for k, v in (numticks or {}).items()},
            "numhint": numhint}

def numeral_ticks(deep, result=None) -> dict:
    """tag -> the parameter that makes up most of the numeral: the one a
    tick turns into a letter, so the next solve writes the numeral in
    symbols (field request: the 78.41 u of a p1 formula was mostly
    gmbs_I0_MN0, found only by searching the list). For the numerals of
    the N(s) and D(s) lines, part:k:monomial, and of the root formulas,
    root_numeral_map's tags; a value standing for several numerals
    takes the parameter largest across them."""
    by = {f"{st.part}:{st.k}:{st.mono}": st for st in deep or []}

    def top(keys, over=""):
        """The largest share across `keys`; a root-formula numeral is a
        ratio over the term shown as 1, `over`, so its shares are those
        of each key minus over's, as the hover lists them. Raw shares
        let a parameter common to both win, though it cancels: the
        78.41 u of a p1 formula offered gm_I0_MP1 while its hover named
        gmbs_I0_MN0 at +94 %."""
        less = dict(by[over].contributors) if over in by else {}
        acc: dict = {}
        for k in keys:
            st = by.get(k)
            if st is None:
                continue
            own = dict(st.contributors)
            for n in set(own) | set(less):
                acc[n] = acc.get(n, 0.0) + abs(own.get(n, 0.0)
                                               - less.get(n, 0.0))
        acc = {n: v for n, v in acc.items() if v > 0}
        return max(acc, key=acc.get) if acc else None

    out = {}
    for key in by:
        name = top([key])
        if name:
            out[key] = name
    if result is not None:
        for tags in root_numeral_map(result).values():
            for tag in set(tags.values()):
                own, _, over = tag.partition("/")
                name = top(own.split("|"), over)
                if name:
                    out[tag] = name
    return out


#: what a numeral's hover says about the click
_TICK_NOTE = ("<br><b>Click</b> to tick {name}, the largest part of this "
              "numeral; Solve again to make it a letter.")


def numeral_tips(stories, deep=None, top: int = 5,
                 result=None) -> dict:
    """tag -> hover text for the Expression view's numerals, from the
    Explain-the-numbers stories. Plain coefficients get their top
    shares; the displayed ratios (A0, p1, z1) get the DIFFERENCE
    attribution -- shares subtract in a ratio, so the common gm chain
    cancels and what remains is what shapes the numeral. `deep` adds
    the per-numeral stories (part:k:monomial tags), which resolve each
    numeral individually. With `result`, each numeral of its p1 and z1
    formulas gets its own hover too: the formula is scaled so one term
    reads 1, so a numeral there is its N or D numeral over that term's,
    and shares subtract (root_numeral_map)."""
    from ...analysis.explain import ratio_contributors

    def fmt(pairs):
        return ", ".join(f"{n} {d:+.0%}" for n, d in pairs[:top])

    tips = {}
    for st in stories:
        tips[f"{st.part}:{st.k}"] = (f"<b>{st.part} s^{st.k}</b> — "
                                     + fmt(st.contributors))
    for st in deep or []:
        key = f"{st.part}:{st.k}:{st.mono}"
        poly, sk, mtext = _numeral_words(key)
        on = f" on {mtext}" if mtext else ""
        approx = getattr(st, "approx", False)
        notes = SHARE_NOTE + (f"<br>{UNCONFIRMED_NOTE}" if approx else "")
        tips[key] = (f"<b>The numeral of {poly}'s {sk} term{on}</b> — "
                     + (_share_list(st.contributors)
                        or "no collapsed parameter moves it by 2 % or "
                           "more")
                     + (" <i>(unconfirmed)</i>" if approx else "")
                     + f"<br><i>{notes}</i>")
    if result is not None and deep:
        tips.update(_root_numeral_tips(result, deep, fmt))
    for tag, name in numeral_ticks(deep, result).items():
        if tag in tips:
            tips[tag] += _TICK_NOTE.format(name=name)
    ks = {p: sorted(st.k for st in stories if st.part == p)
          for p in ("num", "den")}
    # a band-pass result's gain is the ratio of its s^m coefficients,
    # not of its lowest ones (analysis/flatgain.py)
    from .report import mid_gain

    fg = mid_gain(result) if result is not None else None
    gain = ((("num", fg.m), ("den", fg.m), "A mid") if fg is not None else
            (("num", ks["num"][0]) if ks["num"] else None,
             ("den", ks["den"][0]) if ks["den"] else None, "A0"))
    for tag, label, a, b in (
        ("A0", gain[2], gain[0], gain[1]),
        ("p1", "p1 (den ratio)",
         ("den", ks["den"][0]) if len(ks["den"]) > 1 else None,
         ("den", ks["den"][1]) if len(ks["den"]) > 1 else None),
        ("z1", "z1 (num ratio)",
         ("num", ks["num"][0]) if len(ks["num"]) > 1 else None,
         ("num", ks["num"][1]) if len(ks["num"]) > 1 else None),
    ):
        if a is None or b is None:
            continue
        rc = ratio_contributors(stories, a, b, top=top)
        if rc is not None:
            # an EMPTY attribution is a finding: no collapsed parameter
            # moves the ratio by 2 % per 1 %, the kept letters set it.
            # Leaving it out showed the run-me prompt after the run
            # (field report, 12 kept on tb_ota2s_stb)
            found = (fmt(rc) if rc else
                     "no collapsed parameter moves it by 2 % or more "
                     "per 1 %: the kept letters set it")
            tips[tag] = (f"<b>{label}</b> — {found}"
                         "<br>ratio attribution: common factors cancel")
            # the starred variant marks a line with SEVERAL numerals:
            # they share this line-level attribution, the split between
            # them is not resolved at the operating point
            tips[tag + "*"] = (tips[tag]
                               + "<br><i>this line's numerals share one "
                                 "attribution; the per-numeral split is "
                                 "not resolved</i>")
    return tips

_SUP = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")

#: the reading key every per-numeral hover ends with
SHARE_NOTE = ("A share is the change of this number per 1 % change of "
              "the parameter.")
#: and the one an unconfirmed share adds
UNCONFIRMED_NOTE = ("Unconfirmed: the fast pass could not vouch for "
                    "these shares, and the exact pass runs on its own "
                    "only for a few kept letters; keep fewer letters "
                    "to confirm them.")


def _share_list(pairs, top: int = 5) -> str:
    """'gm_MN2 −79 %, gmbs_MN0 +19 %' -- spaced percent, true minus."""
    return ", ".join(f"{n} {d:+.0%}".replace("-", "−").replace("%", " %")
                     for n, d in pairs[:top])


def _numeral_words(key: str, drop: dict | None = None) -> tuple:
    """('D(s)', 's¹', 'CL·gds_I0_MN0') for 'den:1:CL·gds_I0_MN0·gm_x',
    with the letters in `drop` (a cancelled common monomial) removed
    as the formula shows them; '' for the constant monomial."""
    part, k, mono = key.split(":", 2)
    poly = "D(s)" if part == "den" else "N(s)"
    letters = [] if mono == "1" else mono.split("·")
    if drop:
        kept = []
        for x in letters:
            n, _, e = x.partition("^")
            e = int(e or 1) - drop.get(n, 0)
            if e > 0:
                kept.append(n if e == 1 else f"{n}^{e}")
        letters = kept
    return poly, f"s{int(k)}".translate(_SUP), "·".join(letters)


def _edge_common(poly) -> dict:
    """The monomial every term of a0 and a1 shares, as {letter: power}:
    what round_expr cancels from a root formula a0/a1."""
    import sympy as sp

    coeffs = dict(poly.as_dict())
    pws = []
    for k in (0, 1):
        for term in sp.Add.make_args(sp.expand(coeffs.get((k,), 0))):
            c, rest = term.as_coeff_Mul()
            if c != 0:
                pw = rest.as_powers_dict() if rest != 1 else {}
                pws.append({str(y): int(e) for y, e in pw.items()
                            if str(y) != "s"})
    if not pws:
        return {}
    common = {n: min(pw.get(n, 0) for pw in pws) for n in pws[0]}
    return {n: e for n, e in common.items() if e > 0}


def _root_numeral_tips(result, deep, fmt) -> dict:
    """tag -> hover for the root-formula numerals root_numeral_map
    tags, in plain words: the value; which numerals of D(s) or N(s) it
    stands for, each on its product of kept letters as the formula
    shows it; each one's shares, minus those of the term the formula
    shows as 1; then how to read a share. Every tag gets a hover once
    the deep pass has run, and a numeral or scaling term with no story
    of that name is said, not left to the run-me prompt."""
    from ...units import eng

    by = {f"{st.part}:{st.k}:{st.mono}": st for st in deep}
    n_, d_ = _num_den(result.tf)
    common = {"p1": _edge_common(d_), "z1": _edge_common(n_)}
    out = {}
    for line, tags in root_numeral_map(result).items():
        drop = common.get(line) or {}
        gone = ("·".join(n if e == 1 else f"{n}^{e}"
                         for n, e in sorted(drop.items())))
        value_of = {}
        for f, tag in tags.items():
            value_of.setdefault(tag, f)
        for tag, f in value_of.items():
            own, _, over = tag.partition("/")
            keys = own.split("|")
            B = dict(by[over].contributors) if over in by else {}
            approx = any(getattr(by[k], "approx", False)
                         for k in keys + [over] if k in by)
            poly, sk, _ = _numeral_words(keys[0], drop)
            many = len(keys) > 1
            # numerals of several powers of s name the power per row
            mixed = len({k.split(":")[1] for k in keys}) > 1
            what = (f"{len(keys)} numerals of {poly} that round to the "
                    "same value" if mixed else
                    f"{len(keys)} numerals of {poly}'s {sk} term that "
                    "round to the same value" if many else
                    f"the numeral of {poly}'s {sk} term")
            if over:
                where = ("numerator" if over.split(":")[1] == "0"
                         else "denominator")
                _, _, otext = _numeral_words(over, drop)
                what += (f", {'each ' if many else ''}divided by the "
                         f"numeral of the {where} term"
                         + (f" {otext}" if otext else "")
                         + ", shown as 1")
                if over not in by:
                    what += (" (that term has no per-numeral story, so "
                             "these are the numeral's own shares)")
            else:
                what += ("; the formula divides every numeral by one "
                         "common factor, so compare the numerals with "
                         "each other")
            if gone:
                what += f" ({gone} is cancelled from the formula)"
            rows = []
            for k in keys[:4]:
                _, ks, mtext = _numeral_words(k, drop)
                on = f"on {mtext}" if mtext else "the constant"
                if mixed:
                    on = f"{ks} term, {on}"
                if k not in by:
                    rows.append(f"• {on} — no per-numeral story of this "
                                "name from the deep pass")
                    continue
                A = dict(by[k].contributors)
                d = [(n, A.get(n, 0.0) - B.get(n, 0.0))
                     for n in set(A) | set(B)]
                d = [(n, v) for n, v in d if abs(v) >= 0.02]
                d.sort(key=lambda t: -abs(t[1]))
                un = (" <i>(unconfirmed)</i>"
                      if getattr(by[k], "approx", False) else "")
                rows.append(f"• {on} — "
                            + (_share_list(d) or "no collapsed parameter "
                               "moves it by 2 % or more")
                            + un)
            if len(keys) > 4:
                rows.append(f"• and {len(keys) - 4} more of this value")
            notes = SHARE_NOTE + (f"<br>{UNCONFIRMED_NOTE}" if approx
                                  else "")
            out[tag] = (f"<b>{eng(float(f), sig=4)}</b> — {what}.<br>"
                        + "<br>".join(rows) + f"<br><i>{notes}</i>")
    return out


def for_paste(tex: str) -> str:
    """LaTeX as it goes into a document. The renderers on screen take
    the upright micro sign inside \\mathrm (format._ENG_PREFIX_TEX), but
    pdflatex rejects the character: a lecturer's pasted block needed
    hand repair (usability rerun). \\mu is italic and needs no package;
    \\upmu would need upgreek."""
    return tex.replace("\\mathrm{µ}", "\\mu").replace("µ", "\\mu ")


def display_latex(result, base: bool = True,
                  aliases: dict | None = None) -> str:
    """The Expression pane's lines as one LaTeX align* block, each
    aligned at its first '=': what the pane shows, ready for a paper."""
    rows = []
    for label, tex in _expr_lines(result, base=base, wrap=False,
                                  aliases=aliases):
        line = f"{label}{tex}".strip()
        if "=" in line:
            left, right = line.split("=", 1)
            line = f"{left.strip()} &= {right.strip()}"
        rows.append(line)
    return for_paste("\\begin{align*}\n" + " \\\\\n".join(rows)
                     + "\n\\end{align*}")


def tf_latex(result, sig: int = SIG) -> str:
    """The expanded H(s): normalized, with coefficients rounded to `sig` digits.

    `result.tf_latex` is the exact expression — a ratio of 60-digit integers once
    everything is numeric. Keep it for provenance; never show it.

    Rounding alone is not enough: the raw coefficients span 10^65..10^101, which
    is just as unreadable in scientific notation. Normalizing so the denominator's
    constant term is 1 puts H(0) = A_0 in plain sight and brings the rest onto a
    human scale.
    """
    import sympy as sp

    s = sp.Symbol("s")
    num, den = sp.fraction(sp.cancel(result.tf.expr))
    d0 = den.subs(s, 0)
    if d0 != 0:
        num, den = sp.expand(num / d0), sp.expand(den / d0)
    return sp.latex(round_expr(num / den, sig))
