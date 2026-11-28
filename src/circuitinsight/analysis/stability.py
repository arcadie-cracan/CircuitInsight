"""The closed-loop verdict of a solved loop gain.

A loop gain T = N/D in the ledger's convention, arg T(0) = 180 deg with
the critical point at +1, closes into a network whose natural
frequencies are the roots of D - N. stability_certificate roots that
polynomial once per TransferFunction instance and reads the verdict, the
Nyquist count and the Bode diagnostics from it. The loop-gain readout
of analysis.loophealth, the symbolic boundary of analysis.hurwitz and
the margin ledger all ask it, so it lives below all three.
"""
from __future__ import annotations

import numpy as np


def _closed_loop_roots(tf, raw_n, raw_d) -> np.ndarray:
    """Roots of D - N (rad/s), the closed-loop poles in the ledger's
    convention, from the MINIMAL form of T.

    loop_gain solves Eq. 30 in its linear form -N/(Dt - N) as one job
    cancelled by one gcd, so D - N of the solved T is det A divided by
    that gcd: the closed-loop network determinant, once, without the
    modes the probe cannot see, which the gcd removes. The same D - N
    is therefore what every closed-loop transfer of the bench roots.
    A T assembled from the five determinants through tian_combine, the
    quadratic form, is not minimal: det A divides its numerator and
    its denominator, and D - N of that raw rational is det A SQUARED
    up to artifact factors, every closed-loop pole counted twice. A
    26-node LDO read 4 right-half-plane poles that way where its
    supply-to-output transfer, rooted exactly, has one pair. Converting
    the raw coefficients to float64 first is worse still: the ladder's
    far ends underflow and the truncated difference grows spurious
    right-half-plane roots on a stable loop.

    The minimal form serves both kinds of T: take the minimal zeros and
    poles -- exact rooting, common factors cancelled -- work in
    sigma = s/w0 with w0 the geometric mean of the poles so no product
    overflows, fix the minimal numerator's gain by matching T at
    sigma = j, an exact-coefficient read independent of the rooting,
    and root prod(sigma - p) - k prod(sigma - z). Falls back to the raw
    D - N, formed in sympy and rooted with scaled_roots, when the exact
    minimal route is not available; for a linear-form T that raw
    difference is already the determinant once."""
    import sympy as sp

    from ..engine.mna import scaled_roots

    zeros, poles = tf._minimal_pz
    if getattr(tf, "_minimal_exact", False) and len(poles):
        poles = np.asarray(poles, complex)
        zeros = np.asarray(zeros, complex)
        w0 = float(np.exp(np.mean(np.log(np.abs(poles[np.abs(poles) > 0])))))
        ps, zs = poles / w0, zeros / w0
        t_j = complex(np.asarray(tf.numeric_hp([w0 / (2 * np.pi)]))[0])
        k = t_j * np.prod(1j - ps) / np.prod(1j - zs)
        if abs(k.imag) <= 1e-6 * abs(k):
            k = k.real
        pd = np.atleast_1d(np.poly(ps))
        pn = k * np.atleast_1d(np.poly(zs) if len(zs) else np.ones(1))
        pn = np.concatenate([np.zeros(len(pd) - len(pn)), pn])
        return np.roots(pd - pn) * w0
    cn = [sp.sympify(c) for c in raw_n]
    cd = [sp.sympify(c) for c in raw_d]
    width = max(len(cn), len(cd))
    cn = [sp.Integer(0)] * (width - len(cn)) + cn
    cd = [sp.Integer(0)] * (width - len(cd)) + cd
    return np.asarray(scaled_roots([a - b for a, b in zip(cd, cn)]))


def stability_certificate(tf, *, f=None, m=None, acc=None, fu=None,
                          rel_tol: float = 1e-7) -> dict:
    """L-J: is the loop stable, and do its margins say so?

    The Bode margins answer a question only a loop with one unity
    crossing, one critical-phase crossing and no right-half-plane pole
    is asking. Beleca, Plesa, Onet and Neag (ROMJIST 2022) show the
    rest: a conditionally stable loop reads a negative gain margin and
    a healthy phase margin and is stable; a loop with a pole at the
    origin or in the right half-plane reads a positive phase margin
    and is unstable. Their criteria -- the phase crosses the critical
    line an EVEN number of times below f_u, the gain margin is
    undefined when the Nyquist curve cuts the critical axis more than
    once, and otherwise the encirclement count against the open-loop
    RHP poles -- are what this certificate reports. The verdict itself
    does not need the Nyquist plot: the loop gain is a known rational,
    so the closed-loop poles are the roots of D(s) - N(s) -- the
    ledger's convention has arg T(0) = 180 and the critical point at
    +1 -- and the loop is stable exactly when none sits in the right
    half-plane. The Nyquist count then follows as Z - P, and the Bode
    diagnostics say why the margins did or did not mislead.

    `f`, `m`, `acc`, `fu` are the ledger's own grid, magnitude in dB,
    continuous phase in degrees and refined unity crossing; without
    them only the exact verdict and the encirclement count are given.
    Returns {verdict, closed_loop_rhp, closed_loop_rhp_hz (the offending
    closed-loop poles, Hz), rhp_poles, origin_poles, encirclements_cw,
    unity_crossings, axis_cuts, cuts_before_fu, parity, gm_defined,
    bode_applies, reason}."""
    # N and D on ONE scale: the tf's own float path normalizes each
    # polynomial by its largest coefficient, which is fine for roots
    # of either and loses exactly the gain that D - N depends on

    # the roots are the cost; cached on the TransferFunction so the
    # loop-gain readout and the ledger root the same T once
    # (dataclasses.replace with new values makes a new instance)
    closed = getattr(tf, "__dict__", {}).get("_closed_loop_roots")
    if closed is None:
        ex = tf._exact_coeffs
        if ex is not None:
            raw_n, raw_d = ex
        else:
            n, d = tf.num_den
            subs = tf._subs_map()
            raw_n = [c.xreplace(subs) for c in n.all_coeffs()]
            raw_d = [c.xreplace(subs) for c in d.all_coeffs()]
        closed = _closed_loop_roots(tf, raw_n, raw_d)
        try:
            tf.__dict__["_closed_loop_roots"] = closed
        except AttributeError:                       # no instance dict
            pass
    big = float(np.max(np.abs(closed))) if len(closed) else 1.0
    z = int(np.sum(closed.real > rel_tol * np.maximum(np.abs(closed),
                                                       1e-12 * big)))
    poles = np.asarray(tf.poles(), complex)
    big_p = float(np.max(np.abs(poles))) if len(poles) else 1.0
    origin = int(np.sum(np.abs(poles) <= 1e-12 * big_p))
    p = int(np.sum(poles.real > rel_tol * np.maximum(np.abs(poles),
                                                     1e-12 * big_p)))
    rhp_hz = [complex(r) / (2 * np.pi) for r in closed
              if r.real > rel_tol * max(abs(r), 1e-12 * big)]
    out = {"verdict": "stable" if z == 0 else "unstable",
           "closed_loop_rhp": z, "closed_loop_rhp_hz": rhp_hz,
           "rhp_poles": p, "origin_poles": origin,
           "encirclements_cw": z - p,
           "unity_crossings": None, "axis_cuts": None,
           "cuts_before_fu": None, "parity": None,
           "gm_defined": None, "bode_applies": None}
    why = []
    if z:
        why.append(f"the closed loop has {z} right-half-plane "
                   f"pole{'s' if z > 1 else ''}")
    else:
        why.append("the closed loop has no right-half-plane pole")
    if p or origin:
        turns = p - z
        why.append(f"T has {p} right-half-plane and {origin} origin "
                   f"pole{'s' if p + origin > 1 else ''}, so the Bode "
                   f"margins do not decide; by Nyquist the critical point "
                   f"is encircled {abs(turns)} time"
                   f"{'s' if abs(turns) != 1 else ''} "
                   f"{'counter-clockwise' if turns > 0 else 'clockwise'} "
                   f"against {p} required")
    if f is not None and m is not None and acc is not None:
        m = np.asarray(m, float)
        acc = np.asarray(acc, float)
        n_u = int(np.sum(np.diff(np.sign(m)) != 0))
        phf = ((acc + 180.0) % 360.0) - 180.0
        cut = np.where((np.diff(np.sign(phf)) != 0)
                       & (np.abs(np.diff(phf)) < 180.0))[0]
        cuts = int(len(cut))
        before = (int(np.sum(np.asarray(f)[cut] < fu))
                  if fu is not None else None)
        parity = (None if before is None
                  else "even" if before % 2 == 0 else "odd")
        applies = (p == 0 and origin == 0 and n_u == 1)
        out.update({"unity_crossings": n_u, "axis_cuts": cuts,
                    "cuts_before_fu": before, "parity": parity,
                    "gm_defined": cuts <= 1, "bode_applies": applies})
        if applies and before is not None:
            why.append(f"the phase crosses the critical line {before} "
                       f"time{'s' if before != 1 else ''} below f_u "
                       f"({parity}), so the phase margin "
                       f"{'holds' if before % 2 == 0 else 'misleads'}")
        elif n_u != 1 and not (p or origin):
            why.append(f"|T| crosses unity {n_u} times, so the phase "
                       f"margin is the worst of {n_u} readings")
        if cuts > 1:
            why.append(f"the Nyquist curve cuts the critical axis {cuts} "
                       f"times, so the gain margin is undefined and the "
                       f"ledger's GM is the worst of them")
    out["reason"] = "; ".join(why)
    return out
