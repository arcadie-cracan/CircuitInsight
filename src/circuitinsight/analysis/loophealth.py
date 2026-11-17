"""What the phase margin does not say: closed-loop peaking, repeated
unity crossings, the crossover's distance from GBW and open-loop
right-half-plane poles, read beside the margins wherever a loop gain is
reported.

Hand analyses of published circuits missed each of these. A 60 deg design
peaked 23 dB in closed loop because its crossover sat on the steep edge
of a margin jump over a resonant pair; NMC rows crossed unity 25-37 %
past GBW, which is exactly the error of every hand formula that sets
f_u = GBW; and a loop with an open-loop right-half-plane pole can read
80-90 deg and still be unstable. None of these needs a second
stability test: the closed-loop verdict and the open-loop RHP count come
from the ledger's stability certificate, the roots of D - N.

Convention: the stb one used across the package, arg T(0) = 180 deg and
the critical point at T = +1, so the closed-loop gain normalized to its
ideal value is T/(T - 1) -- the A/(1 + A) of unity feedback with
A = -T.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = ["LoopReadout", "closed_loop_peak", "unity_crossings",
           "vector_margin", "delay_margin", "loop_gbw", "loop_readout",
           "margin_warnings"]

#: closed-loop peaking above this, in dB, gets a warning: a two-pole loop
#: with a 45 deg margin peaks about 2.3 dB, so more than 3 dB means the
#: margin is not describing the closed loop
PEAK_WARN_DB = 3.0
#: |f_u / GBW - 1| above this gets a warning: hand formulas that set
#: f_u = GBW misread the margin by roughly the phase of the roots the
#: shift comes from
SHIFT_WARN = 0.2
#: a vector margin below this, with PM >= 45 deg and GM >= 6 dB, gets a
#: warning: Ms above 8 dB, where the usual guideline stops at 6 dB
VM_WARN = 0.4


def closed_loop_peak(freqs, h) -> tuple[float | None, float | None]:
    """(peak_db, f_peak_hz): max over the sweep of 20 log |T/(T - 1)|,
    the closed-loop gain relative to its ideal 1/beta, and where it
    sits. None when the sweep holds no finite sample."""
    f = np.asarray(freqs, float)
    T = np.asarray(h, complex)
    with np.errstate(divide="ignore", invalid="ignore"):
        cl = np.abs(T / (T - 1.0))
    ok = np.isfinite(cl) & (cl > 0)
    if not ok.any():
        return None, None
    k = int(np.argmax(np.where(ok, cl, -np.inf)))
    return float(20.0 * np.log10(cl[k])), float(f[k])


def _crossings(freqs, h) -> list[tuple[float, float]]:
    """(f_u, phase) at every 0 dB crossing of |T|, ascending: f_u
    log-interpolated, phase the stb margin there, interpolated on the
    unwrapped phase and folded to (-pi, pi] radians. The same
    sign-change rule as sensitivity.loop_margins, except that a sample
    exactly on 0 dB counts as above: one crossing, not a step down to
    zero and another out of it."""
    f = np.asarray(freqs, float)
    T = np.asarray(h, complex)
    with np.errstate(divide="ignore"):
        m = 20.0 * np.log10(np.abs(T))
    ph = np.unwrap(np.angle(T))
    x = np.log10(f)
    out = []
    for k in np.where(np.diff(m >= 0.0) != 0)[0]:
        if not (np.isfinite(m[k]) and np.isfinite(m[k + 1])):
            continue
        t = m[k] / (m[k] - m[k + 1])
        fu = float(10.0 ** (x[k] + t * (x[k + 1] - x[k])))
        p = ph[k] + t * (ph[k + 1] - ph[k])
        out.append((fu, float((p + np.pi) % (2.0 * np.pi) - np.pi)))
    return out


def unity_crossings(freqs, h) -> list[float]:
    """Frequencies where |T| crosses 0 dB, log-interpolated, ascending."""
    return [fu for fu, _ in _crossings(freqs, h)]


def vector_margin(freqs, h) -> tuple[float | None, float | None]:
    """(vm, f_vm_hz): min over the sweep of |1 - T|, the distance of the
    Nyquist curve from the critical point +1, and where it is closest.
    One number for gain and phase together: vm = 1/Ms, Ms the peak of
    the sensitivity 1/(1 - T). A loop can keep a large PM and a large
    GM and still pass close to the critical point between the two
    crossings; vm sees that, the two margins do not."""
    f = np.asarray(freqs, float)
    d = np.abs(1.0 - np.asarray(h, complex))
    ok = np.isfinite(d)
    if not ok.any():
        return None, None
    k = int(np.argmin(np.where(ok, d, np.inf)))
    return float(d[k]), float(f[k])


def delay_margin(freqs, h) -> float | None:
    """The smallest extra loop delay that brings a unity crossing onto
    the critical phase: min over crossings of PM_i/omega_i, in seconds.
    A delay tau rotates T by -omega tau and leaves |T| alone, so a
    crossing with a positive margin tolerates PM_i/omega_i. 0.0 when any
    crossing already has PM_i <= 0: that crossing is at or past the
    critical phase with no delay added. None when |T| never crosses
    0 dB, where the delay margin is not defined."""
    xs = _crossings(freqs, h)
    if not xs:
        return None
    if any(p <= 0.0 for _, p in xs):
        return 0.0
    return min(p / (2.0 * np.pi * fu) for fu, p in xs)


def loop_gbw(poles_hz, t0, zeros_hz=(), *,
             isolation: float = 2.0) -> float | None:
    """|T(0)| times the dominant pole, the unity crossing a one-pole
    loop would have. None when there is no such pole to extrapolate
    from: no finite DC gain, |T(0)| <= 1, a pole at the origin, a
    dominant pair rather than a real pole, or another pole or a zero
    within `isolation` times the dominant pole, where the one-pole
    slope never forms."""
    if t0 is None:
        return None
    a0 = abs(complex(t0))
    if not np.isfinite(a0) or a0 <= 1.0:
        return None
    p = np.asarray(poles_hz, complex)
    if p.size == 0:
        return None
    p = p[np.argsort(np.abs(p))]
    big = float(np.abs(p[-1]))
    p1 = p[0]
    if (abs(p1) <= 1e-12 * big or abs(p1.imag) > 0.01 * abs(p1)
            or p1.real > 0):
        return None
    others = np.concatenate([np.abs(p[1:]),
                             np.abs(np.asarray(zeros_hz, complex))])
    if others.size and float(others.min()) < isolation * abs(p1):
        return None
    return float(a0 * abs(p1))


def _rhp_groups(poles_hz) -> list[tuple[float, float | None]]:
    """Open-loop RHP poles as (f0_hz, zeta), a conjugate pair counted
    once with its damping, a real pole with zeta None."""
    p = np.asarray(poles_hz, complex)
    if p.size == 0:
        return []
    big = float(np.max(np.abs(p)))
    out = []
    for r in p:
        if r.real <= 1e-7 * max(abs(r), 1e-12 * big):
            continue
        if abs(r.imag) > 1e-6 * abs(r):
            if r.imag < 0:
                continue                       # its partner speaks
            out.append((float(abs(r)), float(-r.real / abs(r))))
        else:
            out.append((float(abs(r)), None))
    return sorted(out)


@dataclass
class LoopReadout:
    """The margins and the numbers that say whether to trust them."""
    pm_deg: float | None
    f_unity_hz: float | None
    gm_db: float | None
    f_180_hz: float | None
    crossings_hz: list = field(default_factory=list)
    peak_db: float | None = None
    f_peak_hz: float | None = None
    vector_margin: float | None = None    # min |1 - T|; 1/Ms
    f_vm_hz: float | None = None
    delay_margin_s: float | None = None   # min PM_i / omega_i
    gbw_hz: float | None = None
    open_loop_rhp: list = field(default_factory=list)   # [(f0, zeta)]
    verdict: str | None = None            # certificate: stable / unstable
    closed_loop_rhp_hz: list = field(default_factory=list)
    warnings: list = field(default_factory=list)

    @property
    def unity_crossings(self) -> int:
        return len(self.crossings_hz)

    @property
    def crossover_shift(self) -> float | None:
        """f_u / GBW - 1: +0.25 means the crossover sits 25 % past GBW."""
        if self.gbw_hz is None or self.f_unity_hz is None:
            return None
        return self.f_unity_hz / self.gbw_hz - 1.0

    def margin_line(self, *, margins: bool = True) -> str:
        """PM, GM and beside them the closed-loop peak, the vector and
        delay margins and the crossover against GBW, in one line.
        margins=False leaves PM and GM out, for a surface that already
        prints them."""
        from ..units import eng

        bits = []
        if margins:
            if self.pm_deg is not None:
                bits.append(f"PM {self.pm_deg:.1f}° at "
                            f"{eng(self.f_unity_hz, 'Hz')}")
            else:
                bits.append("no unity crossing")
            if self.gm_db is not None:
                bits.append(f"GM {self.gm_db:.1f} dB at "
                            f"{eng(self.f_180_hz, 'Hz')}")
        if self.peak_db is not None:
            if self.verdict == "unstable":
                bits.append("closed-loop peak not applicable: the loop "
                            "is unstable")
            else:
                bits.append(f"closed-loop peak {self.peak_db:+.1f} dB at "
                            f"{eng(self.f_peak_hz, 'Hz')}")
        vm = self.vector_margin
        if vm is not None and self.verdict != "unstable":
            if vm <= 0.0:
                bits.append(f"vector margin 0: the Nyquist curve passes "
                            f"through the critical point at "
                            f"{eng(self.f_vm_hz, 'Hz')}")
            else:
                bits.append(f"vector margin {vm:.2f} "
                            f"(Ms {-20.0 * np.log10(vm):.1f} dB) at "
                            f"{eng(self.f_vm_hz, 'Hz')}")
        dm = self.delay_margin_s
        if dm is not None and self.verdict != "unstable":
            bits.append("delay margin 0: a crossing is already at or "
                        "past the critical phase" if dm <= 0.0 else
                        f"delay margin {eng(dm, 's')}")
        sh = self.crossover_shift
        if sh is not None:
            side = "past" if sh > 0 else "below"
            bits.append(f"f_u {abs(sh):.0%} {side} GBW "
                        f"{eng(self.gbw_hz, 'Hz')}")
        return ", ".join(bits)


def margin_warnings(pm, verdict) -> list[str]:
    """The phase margin's own warnings, never contradicting the
    certificate. `verdict` is the certificate's 'stable' / 'unstable',
    or None when there is none; then the margin speaks alone. A loop the
    certificate finds stable with PM <= 0, as a loop with open-loop RHP
    poles can be, is told so rather than called unstable; a positive
    margin on an unstable loop is loop_readout's warning."""
    if pm is None:
        return ["no unity-gain crossing of |T| in the band: margins "
                "undefined here"]
    if pm <= 0 and verdict == "stable":
        return [f"the phase margin reads {pm:.1f} deg, but the closed "
                f"loop is stable: the Bode margin does not apply to this "
                f"loop, see the certificate"]
    if pm <= 0:
        return [f"UNSTABLE: phase margin {pm:.1f} deg"]
    if pm < 45:
        return [f"low phase margin: {pm:.1f} deg"]
    return []


def loop_readout(freqs, h, *, tf=None, certificate=None,
                 margins=None) -> LoopReadout:
    """Margins, peaking, crossings and warnings from a loop-gain sweep
    in the stb convention. `tf` (the solved loop gain) adds GBW and,
    through the stability certificate, the closed-loop verdict and the
    open-loop RHP poles; pass the ledger's `certificate` when it is
    already computed. `margins` is a precomputed (pm, fu, gm, fgm) from
    sensitivity.loop_margins on the same sweep. A curve alone, such as
    an stb reference, gets the peaking and crossing readout only."""
    from ..units import eng
    from .sensitivity import loop_margins

    f = np.asarray(freqs, float)
    T = np.asarray(h, complex)
    pm, fu, gm, fgm = margins if margins is not None else loop_margins(f, T)
    ro = LoopReadout(pm_deg=pm, f_unity_hz=fu, gm_db=gm, f_180_hz=fgm,
                     crossings_hz=unity_crossings(f, T))
    ro.peak_db, ro.f_peak_hz = closed_loop_peak(f, T)
    ro.vector_margin, ro.f_vm_hz = vector_margin(f, T)
    ro.delay_margin_s = delay_margin(f, T)

    if tf is not None:
        poles = np.asarray(tf.poles(), complex)
        try:
            ro.gbw_hz = loop_gbw(poles, _dc_value(tf),
                                 np.asarray(tf.zeros(), complex))
        except Exception:                          # noqa: BLE001
            ro.gbw_hz = None
        ro.open_loop_rhp = _rhp_groups(poles)
        if certificate is None:
            try:
                from .marginledger import stability_certificate
                certificate = stability_certificate(tf)
            except Exception:                      # noqa: BLE001
                certificate = None
    if certificate:
        ro.verdict = certificate.get("verdict")
        ro.closed_loop_rhp_hz = list(certificate.get("closed_loop_rhp_hz")
                                     or [])

    w = ro.warnings
    if ro.verdict == "unstable" and pm is not None and pm > 0:
        where = _roots_text(ro.closed_loop_rhp_hz)
        w.append(f"UNSTABLE although the phase margin reads {pm:.1f}°: "
                 f"the closed loop has right-half-plane poles{where}")
    if ro.open_loop_rhp:
        parts = []
        for f0, z in ro.open_loop_rhp:
            parts.append(f"a pair at {eng(f0, 'Hz')} (ζ = {z:.3f})"
                         if z is not None else
                         f"a real pole at {eng(f0, 'Hz')}")
        verdict = (f"; the closed loop is {ro.verdict}"
                   if ro.verdict else "")
        w.append("the open loop has right-half-plane poles, "
                 + ", ".join(parts)
                 + ": the Bode margins do not decide stability" + verdict)
    if ro.unity_crossings > 1:
        at = ", ".join(eng(x, "Hz") for x in ro.crossings_hz[:6])
        w.append(f"|T| crosses 0 dB {ro.unity_crossings} times ({at}): "
                 f"the phase margin is the worst of "
                 f"{ro.unity_crossings} readings, and a small gain change "
                 f"can move the crossover between them")
    if (ro.peak_db is not None and ro.peak_db > PEAK_WARN_DB
            and ro.verdict != "unstable"):
        pm_s = f"a {pm:.1f}° margin" if pm is not None else "the margin"
        w.append(f"closed-loop peak {ro.peak_db:.1f} dB at "
                 f"{eng(ro.f_peak_hz, 'Hz')}: {pm_s} understates how "
                 f"close the loop is to oscillating")
    vm = ro.vector_margin
    if (vm is not None and vm < VM_WARN and ro.verdict != "unstable"
            and pm is not None and pm >= 45.0
            and (gm is None or gm >= 6.0)):
        w.append(f"vector margin {vm:.2f} at {eng(ro.f_vm_hz, 'Hz')}: "
                 f"the phase and gain margins both look healthy, but "
                 f"the Nyquist curve passes within {vm:.2f} of the "
                 f"critical point between their crossings")
    sh = ro.crossover_shift
    if sh is not None and abs(sh) > SHIFT_WARN:
        w.append(f"the crossover {eng(fu, 'Hz')} is {abs(sh):.0%} "
                 f"{'past' if sh > 0 else 'below'} GBW "
                 f"{eng(ro.gbw_hz, 'Hz')}: a hand formula that sets "
                 f"f_u = GBW misreads the margin")
    return ro


def _dc_value(tf) -> complex | None:
    """T(0) at the operating point, None when it is not finite; see
    TransferFunction.dc_value, which never simplifies."""
    v = tf.dc_value() if hasattr(tf, "dc_value") else complex("nan")
    return v if np.isfinite(v) else None


def _roots_text(roots_hz) -> str:
    from ..units import eng

    if not roots_hz:
        return ""
    seen = []
    for r in roots_hz:
        r = complex(r)
        if r.imag < -1e-9 * abs(r):
            continue
        seen.append(eng(abs(r), "Hz"))
    return " at " + ", ".join(seen[:4]) if seen else ""
