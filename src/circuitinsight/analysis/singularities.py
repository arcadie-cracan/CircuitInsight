"""Which parameters set each singularity of a solved transfer or loop gain.

A designer reads a result by its singularities: the DC (or in-band) gain,
the dominant pole, the zeros, the pair near crossover. The keep ranking
answers which parameters move the whole response over the band; this
module answers, per singularity, which parameters set it, so the keep
table can be read section by section (field request, 2026-11-30).

The input is the coefficient stories of Explain the numbers
(explain.CoefficientStory): every coefficient a_k of N(s) and D(s), on a
shared scale, with every parameter's log-share in it, exact at the
operating point and after the common factor of N and D is divided out.
For a root p of P(s) = sum_k a_k s^k, a parameter x moves it by

    d ln p / d ln x = - sum_k share_k(x) a_k p^k / (p P'(p))

since x da_k/dx = share_k(x) a_k. For a real root this is the relative
movement of the root per relative change of x; for a complex pair, its
real part is the relative movement of the natural frequency |p| and the
magnitude is what ranks it. The DC gain is the ratio a0(N)/a0(D), whose
shares subtract.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = ["Singularity", "singularity_sections"]


@dataclass
class Singularity:
    """One section of the keep table: the DC gain or one root."""
    kind: str                      # "dc" | "pole" | "zero"
    label: str                     # "A0" / "T0", "p1", "z2", ...
    f_hz: float | None = None      # |root| / 2 pi; None for the DC gain
    zeta: float | None = None      # damping of a complex pair, else None
    rhp: bool = False              # a right-half-plane root
    contributors: list = field(default_factory=list)  # (name, share)
    #: for the gain section of a band-pass result: where it is flat
    note: str = ""

    def heading(self) -> str:
        """'p1 · 12.3 kHz', 'z1 · RHP · 210 MHz', 'p2,3 · 36 MHz,
        ζ 0.41', 'T0 · DC gain'."""
        from ..units import eng

        if self.kind == "dc":
            return f"{self.label} · {self.note or 'DC gain'}"
        bits = [self.label]
        if self.rhp:
            bits.append("RHP")
        f = eng(self.f_hz, "Hz") if self.f_hz is not None else "?"
        if self.zeta is not None:
            f += f", ζ {self.zeta:.2g}"
        bits.append(f)
        return " · ".join(bits)


def _poly(stories, part):
    """(coefficients ascending, {k: {name: share}}) of one polynomial."""
    ks = [st for st in stories if st.part == part]
    if not ks:
        return None, {}
    deg = max(st.k for st in ks)
    a = np.zeros(deg + 1)
    sh = {}
    for st in ks:
        a[st.k] = float(st.value)
        sh[st.k] = dict(st.contributors)
    return a, sh


def _roots(a: np.ndarray) -> np.ndarray:
    """Roots of sum a_k s^k (a ascending), frequency-scaled."""
    import sympy as sp

    from ..engine.mna import scaled_roots

    nz = np.flatnonzero(a)
    if len(nz) < 2:
        return np.array([], dtype=complex)
    lo, hi = nz[0], nz[-1]
    c = [sp.Float(float(x), 30) for x in a[lo:hi + 1][::-1]]
    r = np.asarray(scaled_roots(c), dtype=complex)
    return r[np.abs(r) > 0]


def _root_shares(a, sh, p) -> dict:
    """{name: d ln p / d ln x} at the root p of sum a_k s^k."""
    ks = np.arange(len(a))
    dP = np.sum(ks[1:] * a[1:] * p ** (ks[1:] - 1))
    if dP == 0:
        return {}
    out: dict[str, complex] = {}
    for k, shares in sh.items():
        term = a[k] * p ** k
        for name, s in shares.items():
            out[name] = out.get(name, 0.0) - s * term
    return {n: v / (p * dP) for n, v in out.items()}


#: a contributor whose share is at least this always gets a row: a 1 %
#: change of it moves the root or the gain by 0.1 % or more. A count
#: alone hid such a parameter when six stronger ones set the same root,
#: and the parameter was listed only under a root it moved less
STRONG_SHARE = 0.1


def _ranked(shares: dict, top: int, min_share: float,
            strong: float = STRONG_SHARE) -> list:
    """[(name, share)] by magnitude: every contributor with a share of
    at least `strong`, then weaker ones down to `min_share` until there
    are `top` rows. A real root's share is real; a complex pair's is
    reported as its natural frequency's (the real part) and ranked by
    its full magnitude."""
    rows = [(n, float(np.real(v)), float(abs(v))) for n, v in shares.items()]
    rows = [r for r in rows if r[2] >= min_share]
    rows.sort(key=lambda r: -r[2])
    n_strong = sum(1 for r in rows if r[2] >= strong)
    return [(n, s) for n, s, _m in rows[:max(top, n_strong)]]


def singularity_sections(stories, *, dc_label: str = "A0", top: int = 6,
                         min_share: float = 0.02,
                         max_roots: int = 8, gain_power: int = 0,
                         gain_note: str = "") -> list[Singularity]:
    """The DC gain and each pole and zero of the polynomials the stories
    describe, lowest frequency first, each with its top contributors:
    every one whose share is at least STRONG_SHARE, then weaker ones up
    to `top`. A parameter that sets several singularities is listed
    under each; the keep table gives it one checkbox, under the first,
    and a reference row under the others.
    Complex pairs are one section. Roots past `max_roots` per polynomial
    are left out: a lowest-order model keeps only the ones the band
    needs. `gain_power` m > 0 makes the gain section a band-pass
    result's in-band gain, a_m / b_m (analysis/flatgain.py), described
    by `gain_note`."""
    out: list[Singularity] = []
    an, shn = _poly(stories, "num")
    ad, shd = _poly(stories, "den")
    if ad is None:
        return out
    m = gain_power
    if an is not None and len(an) > m and len(ad) > m             and an[m] != 0 and ad[m] != 0:
        names = set(shn.get(m, {})) | set(shd.get(m, {}))
        dc = {n: shn.get(m, {}).get(n, 0.0) - shd.get(m, {}).get(n, 0.0)
              for n in names}
        out.append(Singularity(kind="dc", label=dc_label, note=gain_note,
                               contributors=_ranked(dc, top, min_share)))
    for kind, a, sh, pref in (("pole", ad, shd, "p"),
                              ("zero", an, shn, "z")):
        if a is None:
            continue
        roots = _roots(a)
        roots = roots[np.argsort(np.abs(roots))]
        n = 0
        used = np.zeros(len(roots), dtype=bool)
        for i, p in enumerate(roots):
            if used[i] or n >= max_roots:
                continue
            used[i] = True
            zeta = None
            label = f"{pref}{n + 1}"
            if abs(p.imag) > 1e-9 * abs(p):
                for j in range(i + 1, len(roots)):
                    if not used[j] and abs(roots[j] - np.conj(p)) \
                            <= 1e-6 * abs(p):
                        used[j] = True
                        label = f"{pref}{n + 1},{n + 2}"
                        n += 1
                        break
                zeta = float(-p.real / abs(p))
                if p.imag < 0:
                    p = np.conj(p)
            n += 1
            out.append(Singularity(
                kind=kind, label=label, f_hz=float(abs(p) / (2 * np.pi)),
                zeta=zeta, rhp=bool(p.real > 0),
                contributors=_ranked(_root_shares(a, sh, p), top,
                                     min_share)))
    poles = [s for s in out if s.kind == "pole"]
    zeros = [s for s in out if s.kind == "zero"]
    dcs = [s for s in out if s.kind == "dc"]
    return dcs + sorted(poles + zeros,
                        key=lambda s: (s.f_hz, s.kind != "pole"))
