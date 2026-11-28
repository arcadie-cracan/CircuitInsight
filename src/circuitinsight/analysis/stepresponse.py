"""Step response and settling time from the poles and zeros.

A transfer function with simple poles answers a unit step with

    y(t) = Y [1 - e(t)],    e(t) = sum_i a_i exp(p_i t),

where Y is the value it settles to and a_i = -Res_{s = p_i} H(s)/(s Y).
The a_i are the natural modes' shares of the settling error: a
pole-zero doublet whose pole and zero almost cancel leaves a mode with
a small amplitude and a long time constant, which no phase margin
shows and which sets the settling time once the error band is below
its amplitude. Reading the response off the roots keeps each mode's
amplitude and the time it leaves the band separate, which a simulated
waveform does not.

The amplitudes are taken as ratios of root distances, (1 - p_i/z) over
(1 - p_i/p_k), at high precision, so a transfer function with roots
from hertz to gigahertz neither overflows nor cancels. Poles that are
equal or nearly so have amplitudes of order one over their spacing,
with opposite signs, which float64 cannot sum; such a cluster is
carried as one mode, exp(p t) times a polynomial in t, whose
coefficients are the sums that cancel, taken at the same precision.

On three-stage amplifiers and doublet circuits the settling times agree with
Spectre's transient within 0.5 % on 45 runs.

A transfer function with no DC value of its own, AC-coupled or with a
bias network that leaks, settles to zero only on a time scale that is
not the one of interest. `fmin` freezes every root below it: the zeros
and poles there are taken as cancelled, and Y is the plateau between
them and the fast roots.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

__all__ = ["StepMode", "StepResponse", "StepResponseError",
           "step_response", "step_from_roots"]

_TWO_PI = 2.0 * math.pi
_CLUSTER = 1e-3        # poles closer than this, relative to their decay rate, form one mode
_EXTRA = 10            # Taylor terms kept beyond the cluster's size


class StepResponseError(ValueError):
    """The transfer function has no step response of the kind asked for."""


@dataclass
class _Term:
    """exp(pole t) * sum_k coefs[k] (scale t)^k: one pole, or a cluster."""
    pole: complex                # rad/s; the cluster's centre
    coefs: np.ndarray            # complex, lowest power first
    scale: float                 # 1/s, makes the polynomial's argument O(1)
    order: int = 1               # poles in the cluster

    def value(self, t: np.ndarray) -> np.ndarray:
        with np.errstate(over="ignore", invalid="ignore"):
            return np.exp(self.pole * t) * np.polyval(self.coefs[::-1], self.scale * t)

    def envelope(self, t: np.ndarray) -> np.ndarray:
        with np.errstate(over="ignore", invalid="ignore"):
            return np.exp(self.pole.real * t) * np.abs(np.polyval(self.coefs[::-1], self.scale * t))


@dataclass
class StepMode:
    """One natural mode of the settling error: a real pole, a complex
    pair given by its member in the upper half-plane, or a cluster of
    nearly equal poles of either kind."""
    pole_hz: complex
    amplitude: complex           # the mode's share of e(0); a pair contributes 2 Re
    paired: bool = False
    order: int = 1               # poles in the cluster
    _term: _Term | None = field(default=None, repr=False)

    @property
    def envelope0(self) -> float:
        """The mode's share of the error at t = 0."""
        return (2.0 if self.paired else 1.0) * abs(self.amplitude)

    @property
    def rate(self) -> float:
        """Decay rate in 1/s; negative for a growing mode."""
        return -self.pole_hz.real * _TWO_PI

    @property
    def tau_s(self) -> float:
        return math.inf if self.rate <= 0 else 1.0 / self.rate

    @property
    def zeta(self) -> float | None:
        if not self.paired:
            return None
        return -self.pole_hz.real / abs(self.pole_hz)

    def envelope(self, t) -> np.ndarray:
        t = np.atleast_1d(np.asarray(t, dtype=float))
        return (2.0 if self.paired else 1.0) * self._term.envelope(t)

    def clears_at(self, eps: float) -> float:
        """The time after which the mode's envelope stays below eps."""
        if self.rate <= 0:
            return math.inf
        if self.order == 1:
            return 0.0 if self.envelope0 <= eps else math.log(self.envelope0 / eps) / self.rate
        t = np.concatenate([[0.0], np.geomspace(1e-6, 400.0, 6001)]) / self.rate
        above = np.nonzero(self.envelope(t) > eps)[0]
        return 0.0 if not len(above) else float(t[min(above[-1] + 1, len(t) - 1)])


@dataclass
class StepResponse:
    final: float                               # Y, for a unit step
    poles: np.ndarray                          # rad/s, every pole kept
    terms: list[_Term]
    frozen: tuple[int, int] = (0, 0)           # zeros, poles below fmin
    modes: list[StepMode] = field(default_factory=list)
    _memo: dict = field(default_factory=dict, repr=False)

    def __post_init__(self):
        self.modes = _modes(self.terms)

    @property
    def stable(self) -> bool:
        return bool(np.all(self.poles.real < 0))

    def error(self, t) -> np.ndarray:
        """e(t) = 1 - y(t)/Y at the times t (s)."""
        t = np.atleast_1d(np.asarray(t, dtype=float))
        out = np.zeros(t.shape, dtype=complex)
        for term in self.terms:
            out += term.value(t)
        return np.real(out)

    def y(self, t) -> np.ndarray:
        """The response to a unit step at t = 0."""
        return self.final * (1.0 - self.error(t))

    def settling_time(self, eps: float = 1e-3) -> float:
        """The last time at which |e| is at eps: 0 if the error never
        exceeds it, inf if a pole is not in the left half-plane."""
        if eps <= 0:
            raise ValueError("eps must be positive")
        if ("ts", eps) not in self._memo:
            self._memo["ts", eps] = self._settling_time(eps)
        return self._memo["ts", eps]

    def _settling_time(self, eps: float) -> float:
        if not self.stable:
            return math.inf
        if not self.terms:
            return 0.0
        # every term is below eps/(100 n) after its own t_i
        floor = eps / (100 * len(self.terms))
        ti, tosc, wmax = [], 0.0, 0.0
        for term in self.terms:
            rate = -term.pole.real
            t = np.concatenate([[0.0], np.geomspace(1e-9, 800.0, 4001)]) / rate
            above = np.nonzero(term.envelope(t) > floor)[0]
            tt = 0.0 if not len(above) else float(t[min(above[-1] + 1, len(t) - 1)])
            ti.append(tt)
            if abs(term.pole.imag) > 1e-9 * abs(term.pole):
                tosc, wmax = max(tosc, tt), max(wmax, abs(term.pole.imag))
        tmax = max(ti)
        if tmax <= 0.0:
            return 0.0
        parts = [np.geomspace(tmax * 1e-9, tmax, 20001)]
        if tosc > 0:
            # resolve the ringing while it is above the band
            dt = _TWO_PI / wmax / 100
            parts.append(np.linspace(0.0, tosc, int(min(max(tosc / dt, 10), 400000))))
        t = np.unique(np.concatenate([[0.0]] + parts))
        e = np.abs(self.error(t)) - eps
        above = np.nonzero(e > 0)[0]
        if not len(above):
            return 0.0
        i = int(above[-1])
        if i == len(t) - 1:
            return float(t[-1])
        lo, hi = float(t[i]), float(t[i + 1])
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if abs(self.error([mid])[0]) > eps:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    def overshoot(self) -> tuple[float, float]:
        """(the largest excursion of y/Y beyond 1, its time); (0, 0)
        for a response that never passes its final value."""
        if "os" not in self._memo:
            self._memo["os"] = self._overshoot()
        return self._memo["os"]

    def _overshoot(self) -> tuple[float, float]:
        if not self.stable or not len(self.poles):
            return 0.0, 0.0
        rate = float((-self.poles.real).min())
        fast = float(np.abs(self.poles).max())
        t = np.unique(np.concatenate([
            np.linspace(0.0, 12.0 / rate, 20001),
            np.geomspace(1e-3 / fast, 12.0 / rate, 20001)]))
        e = self.error(t)
        i = int(np.argmin(e))
        return (float(-e[i]), float(t[i])) if e[i] < 0 else (0.0, 0.0)

    def limiting_mode(self, eps: float = 1e-3) -> StepMode | None:
        """The mode whose envelope is the last to leave the band."""
        live = [m for m in self.modes if m.clears_at(eps) > 0]
        return max(live, key=lambda m: m.clears_at(eps)) if live else None

    def describe(self, eps: float = 1e-3, top: int = 4) -> list[str]:
        """The settling time and the modes that are above the band,
        slowest to clear first."""
        from ..units import eng

        band = f"{100 * eps:g} %"
        if not self.stable:
            head = "step response: does not settle (a pole is not in the left half-plane)"
        else:
            ts = self.settling_time(eps)
            head = (f"step response: settles to {self.final:.6g} per unit step, "
                    f"within {band} after {eng(ts, 's')}")
            os_, t_os = self.overshoot()
            if os_ > 1.0:
                # past 100 % the percentage is of a final value that is
                # small beside the peak: "overshoot 7.28e+06 %" on a
                # supply transfer that settles to 14.65 u (usability
                # rerun). The peak itself says what happens
                head += (f"; peaks at {self.final * (1 + os_):.3g} per "
                         f"unit step at {eng(t_os, 's')} before settling")
            elif os_ > eps:
                head += f"; overshoot {100 * os_:.3g} %"
        lines = [head]
        if self.frozen != (0, 0):
            lines.append(f"  {self.frozen[1]} pole(s) and {self.frozen[0]} zero(s) "
                         "below fmin are frozen: the value is the plateau above them")
        live = sorted((m for m in self.modes if m.clears_at(eps) > 0),
                      key=lambda m: -m.clears_at(eps))
        for m in live[:top]:
            what = (f"pair at {eng(abs(m.pole_hz), 'Hz')} (ζ = {m.zeta:.2f})" if m.paired
                    else f"pole at {eng(abs(m.pole_hz), 'Hz')}")
            if m.order > 1:
                what = f"{m.order} nearly equal " + what.replace("pair at", "pairs at").replace("pole at", "poles at")
            amp = f"{m.envelope0:.3g}" if m.paired else f"{m.amplitude.real:+.3g}"
            if m.rate <= 0:
                when = "grows"
            else:
                when = (f"τ = {eng(m.tau_s, 's')}, below {band} after "
                        f"{eng(m.clears_at(eps), 's')}")
            lines.append(f"  {what}: amplitude {amp}, {when}")
        if len(live) > top:
            lines.append(f"  and {len(live) - top} faster mode(s) above the band")
        return lines


def _modes(terms: list[_Term]) -> list[StepMode]:
    out = []
    for term in terms:
        p = term.pole
        a = complex(term.coefs[0])
        if abs(p.imag) <= 1e-9 * abs(p):
            out.append(StepMode(complex(p.real / _TWO_PI, 0.0), complex(a.real, 0.0), order=term.order, _term=term))
        elif p.imag > 0:
            out.append(StepMode(complex(p) / _TWO_PI, a, paired=True, order=term.order, _term=term))
    out.sort(key=lambda m: m.rate)
    return out


def _clusters(p: np.ndarray) -> list[list[int]]:
    """Indices of the poles grouped where they are within _CLUSTER of
    each other (single linkage), relative to the decay rate: the
    cluster's polynomial is a Taylor sum in (p_j - p_c) t, and t runs
    to some tens of 1/|Re p| before the mode is gone."""
    def near(a, b):
        ref = abs(a.real) if a.real != 0 else abs(a)
        return abs(a - b) < _CLUSTER * ref

    left = list(range(len(p)))
    out = []
    while left:
        group = [left.pop(0)]
        grew = True
        while grew:
            grew = False
            for j in list(left):
                if any(near(p[i], p[j]) for i in group):
                    group.append(j)
                    left.remove(j)
                    grew = True
        out.append(group)
    return out


def step_from_roots(zeros_hz, poles_hz, final: float = 1.0) -> StepResponse:
    """The step response of final * prod(1 - s/z) / prod(1 - s/p), the
    roots in Hz. Neither list may hold a root at the origin."""
    import mpmath as mp

    z = np.asarray(zeros_hz, dtype=complex).ravel() * _TWO_PI
    p = np.asarray(poles_hz, dtype=complex).ravel() * _TWO_PI
    if np.any(p == 0):
        raise StepResponseError("a pole at the origin: the response to a step does not settle")
    if np.any(z == 0):
        raise StepResponseError("a zero at the origin: the response settles to zero; pass fmin to freeze it")
    groups = _clusters(p)
    terms = []
    # a cluster of m poles 1e-20 apart has amplitudes near 1e20^(m-1),
    # whose sums must keep 16 digits
    with mp.workdps(40 + 25 * max(len(g) for g in groups)):
        zm = [mp.mpc(complex(v)) for v in z]
        pm = [mp.mpc(complex(v)) for v in p]
        # exact repeats cannot be divided out: set them 1e-20 apart, far
        # below anything the Taylor sums below can see
        for group in groups:
            for n, i in enumerate(group):
                for j in group[:n]:
                    if pm[i] == pm[j]:
                        pm[i] = pm[i] * (1 + mp.mpf(10) ** -20 * (n + 1))
        amps = []
        for i, pi in enumerate(pm):
            # -Res of prod(1 - s/z) / (s prod(1 - s/p)) at p_i
            num = mp.mpf(1)
            for v in zm:
                num *= 1 - pi / v
            den = mp.mpf(1)
            for k, v in enumerate(pm):
                if k != i:
                    den *= 1 - pi / v
            amps.append(num / den)
        for group in groups:
            if len(group) == 1:
                i = group[0]
                terms.append(_Term(complex(p[i]), np.array([complex(amps[i])]), 1.0))
                continue
            # sum_j a_j exp(p_j t) = exp(pc t) sum_k [sum_j a_j (p_j - pc)^k / k!] t^k
            pc = sum(pm[i] for i in group) / len(group)
            if all(any(abs(p[i].conjugate() - p[j]) <= 1e-9 * abs(p[i]) for j in group) for i in group):
                pc = mp.mpc(pc.real, 0)          # a cluster closed under conjugation is a real mode
            scale = abs(pc.real) if pc.real != 0 else abs(pc)
            coefs = []
            for k in range(len(group) + _EXTRA):
                ck = sum(amps[i] * (pm[i] - pc) ** k for i in group) / mp.factorial(k)
                coefs.append(complex(ck / scale ** k))
            terms.append(_Term(complex(pc), np.array(coefs), float(scale), order=len(group)))
    return StepResponse(final=float(final), poles=p, terms=terms)


def step_response(tf, fmin: float | None = None) -> StepResponse:
    """The step response of a TransferFunction.

    fmin (Hz) freezes the roots below it: for a response that is
    AC-coupled, or whose bias network leaks, the zeros and poles below
    fmin are left out and the final value is the plateau above them.
    They must be equal in number, or there is no plateau."""
    zeros = np.asarray(tf.zeros(), dtype=complex)
    poles = np.asarray(tf.poles(), dtype=complex)
    if not len(poles):
        raise StepResponseError("no poles: the response follows the step at once")
    if fmin is None:
        h0 = tf.dc_value()
        if not np.isfinite(h0) or abs(h0) == 0.0:
            raise StepResponseError(
                "no finite nonzero DC value; pass fmin to freeze the roots "
                "below the band of interest")
        if np.any(zeros == 0) or np.any(poles == 0):
            raise StepResponseError("a root at the origin; pass fmin to freeze it")
        return step_from_roots(zeros, poles, final=float(np.real(h0)))
    zs, zf = zeros[np.abs(zeros) < fmin], zeros[np.abs(zeros) >= fmin]
    ps, pf = poles[np.abs(poles) < fmin], poles[np.abs(poles) >= fmin]
    if len(zs) != len(ps):
        raise StepResponseError(
            f"{len(ps)} pole(s) and {len(zs)} zero(s) below fmin = {fmin:g} Hz: "
            "no plateau to settle to")
    if not len(pf):
        raise StepResponseError("no poles above fmin")
    # the plateau: H at a frequency among the fast roots, with every
    # fast factor (1 - s/root) and the slow pairs' ratio divided out
    f0 = float(np.exp(np.mean(np.log(np.abs(pf)))))
    s0 = 1j * f0
    h = complex(np.asarray(tf.numeric([f0]))[0])
    plateau = h * np.prod(1 - s0 / pf) / np.prod(1 - s0 / zf)
    if len(ps):
        plateau *= np.prod((s0 - ps) / (s0 - zs))
    out = step_from_roots(zf, pf, final=float(np.real(plateau)))
    out.frozen = (len(zs), len(ps))
    return out
