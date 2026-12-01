"""The gain a designer quotes: the flat gain in the band, not H(0).

A low-pass stage's gain is its DC gain. A band-pass one -- an AC-coupled
amplifier, a stage with a coupling capacitor or an inductive load -- has
H(0) = 0, and an integrator-like response has no finite H(0); the number
a designer quotes there is the gain where |H| is flat in the band.

Where the dominant term of N(s), the largest |a_k| w^k, and the dominant
term of D(s) have the same power m of s, H ~ a_m s^m / b_m s^m = a_m / b_m,
frequency-independent. The flat gain is that ratio over the widest such
stretch of the band. With m = 0 reaching the bottom of the band it is
the DC gain and nothing changes; otherwise it is the in-band gain, and
its formula is the ratio of the s^m coefficients.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

__all__ = ["FlatGain", "flat_gain", "flat_gain_of"]


@dataclass
class FlatGain:
    kind: str                      # "dc" | "mid"
    m: int                         # the power of s whose ratio it is
    value: float                   # a_m / b_m, signed
    f_lo: float                    # Hz, the flat stretch in the band
    f_hi: float

    @property
    def db(self) -> float:
        return 20 * math.log10(abs(self.value)) if self.value else -math.inf

    def describe(self) -> str:
        """'mid-band, flat 1.6 Hz – 1.6 MHz' or 'DC'."""
        from ..units import eng

        if self.kind == "dc":
            return "DC"
        return (f"mid-band, flat {eng(self.f_lo, 'Hz')} – "
                f"{eng(self.f_hi, 'Hz')}")


def _log10(c) -> float | None:
    """log10 |c| of an exact rational or a float; None for zero."""
    try:
        if c == 0:
            return None
        p, q = getattr(c, "p", None), getattr(c, "q", None)
        if p is not None and q is not None:
            return math.log10(abs(int(p))) - math.log10(abs(int(q)))
        return math.log10(abs(complex(c)))
    except (ValueError, OverflowError, TypeError):
        return None


def flat_gain(num, den, fmin: float, fmax: float, *, points: int = 400,
              min_decades: float = 0.3,
              dc_margin_db: float | None = 20.0) -> FlatGain | None:
    """The flat gain of N/D over [fmin, fmax] Hz. `num` and `den` are
    the coefficients, HIGHEST power first (sympy exact rationals or
    numbers). None when no stretch at least `min_decades` wide is flat:
    the response has no flat gain in the band. A response flat at DC
    reads its DC value unless a plateau stands more than `dc_margin_db`
    above it; None keeps the DC value whenever it is flat there."""
    import sympy as sp

    if not (fmin > 0 and fmax > fmin):
        return None
    ln = [_log10(c) for c in reversed(list(num))]      # ascending k
    ld = [_log10(c) for c in reversed(list(den))]
    if not any(x is not None for x in ln) or \
            not any(x is not None for x in ld):
        return None
    lf = np.linspace(math.log10(fmin), math.log10(fmax), points)
    lw = lf + math.log10(2 * math.pi)

    def dominant(lc):
        best = np.full(points, -np.inf)
        arg = np.zeros(points, dtype=int)
        for k, v in enumerate(lc):
            if v is None:
                continue
            t = v + k * lw
            take = t > best
            best[take], arg[take] = t[take], k
        return arg

    kn, kd = dominant(ln), dominant(ld)
    flat = kn == kd
    runs, i = [], 0
    while i < points:
        if flat[i]:
            j = i
            while j + 1 < points and flat[j + 1] and kn[j + 1] == kn[i]:
                j += 1
            runs.append((i, j))
            i = j + 1
        else:
            i += 1
    if not runs:
        return None
    nums, dens = list(reversed(list(num))), list(reversed(list(den)))

    def ratio(m):
        a, b = nums[m], dens[m]
        try:
            if hasattr(a, "p") or hasattr(b, "p"):
                return float(sp.nsimplify(a) / sp.nsimplify(b))
            return float((complex(a) / complex(b)).real)
        except Exception:                          # noqa: BLE001
            return float((complex(a) / complex(b)).real)

    def gain(run):
        m = int(kn[run[0]])
        kind = "dc" if (m == 0 and run[0] == 0) else "mid"
        return FlatGain(kind=kind, m=m, value=ratio(m),
                        f_lo=float(10 ** lf[run[0]]),
                        f_hi=float(10 ** lf[run[1]]))

    wide = [r for r in runs if lf[r[1]] - lf[r[0]] >= min_decades
            or (r[0] == 0 and r[1] == points - 1)]
    if not wide:
        return None
    best = gain(max(wide, key=lambda r: (r[1] - r[0], -r[0])))
    # a response flat at DC keeps its DC value, unless a later plateau
    # stands more than dc_margin_db above it: a leaky coupling, whose
    # tiny DC gain is not what anyone quotes. The Miller OTA's
    # closed-loop output impedance, flat at DC with a wider plateau
    # higher up, read as a mid-band value before this rule
    low = runs[0]
    if low[0] == 0 and int(kn[0]) == 0:
        dc = gain(low)
        if (best.kind == "dc" or dc_margin_db is None or not dc.value
                or abs(best.value)
                <= abs(dc.value) * 10 ** (dc_margin_db / 20)):
            return dc
    return best


def flat_gain_of(tf, fmin: float, fmax: float, *,
                 dc_margin_db: float | None = 20.0) -> FlatGain | None:
    """flat_gain of a solved TransferFunction, from its exact
    coefficients at the operating point (the float path when the exact
    one is unavailable)."""
    got = getattr(tf, "_exact_coeffs", None)
    if got:
        num, den = got
    else:
        try:
            # values substituted, NOT normalized per polynomial
            # (_float_coeffs scales N and D apart, which breaks a_m/b_m)
            n, d = tf.num_den
            subs = tf._subs_map()
            num = [c.xreplace(subs) for c in n.all_coeffs()]
            den = [c.xreplace(subs) for c in d.all_coeffs()]
        except Exception:                          # noqa: BLE001
            return None
    try:
        return flat_gain(num, den, fmin, fmax, dc_margin_db=dc_margin_db)
    except Exception:                              # noqa: BLE001
        return None
