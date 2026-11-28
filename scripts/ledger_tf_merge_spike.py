"""Spike for docs/ledger-tf-merge-study.md: three checks on the seam
between the loop-gain Result and the margin ledger.

1. margins: SessionController.loop_gain reads PM and GM from a 4001-point
   grid of the factored T; margin_ledger reads them from its root-sum
   reconstruction refined by bisection. Same T object, two extractors.
2. det A: the stability certificate roots D - N of the Tian loop gain.
   With the linear Tian form, D - N is det A up to the solve's gcd, so
   its roots should be the poles of any closed-loop transfer.
3. ghosts: whether merge_doublets still finds coincident couples, and
   whether attribute_ledger names any pole.

Run from the repository root:

    PYTHONPATH=src python scripts/ledger_tf_merge_spike.py miller
    PYTHONPATH=src python scripts/ledger_tf_merge_spike.py fc --fc DIR

DIR holds the folded-cascode capture: tb_ota_folded_cascode__schematic
.cin.json and psfa/, probe VPRB. Not part of the test suite.
"""
from __future__ import annotations

import argparse
import time
import warnings
from collections import Counter
from pathlib import Path

import numpy as np

from circuitinsight.analysis.marginledger import (margin_ledger,
                                                  stability_certificate)
from circuitinsight.analysis.tearing import _fingerprint
from circuitinsight.session import SessionController

MILLER = Path("tests/fixtures/spectre/miller")


def _open(cin, psf):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SessionController.open(cin, psf, cap_model="matrix")


def margins(s, probe):
    t = time.perf_counter()
    r = s.loop_gain(probe, [])
    t_lg = time.perf_counter() - t
    t = time.perf_counter()
    led = s.margin_ledger(probe)["ledger"]
    t_ml = time.perf_counter() - t
    an = s._analyzer_ready()
    t0 = s._tear_cache.get(("suggest_T0",
                            _fingerprint(an.primitives, an.flat.ground),
                            probe))
    print(f"  loop_gain {t_lg:.2f} s, margin_ledger {t_ml:.2f} s, "
          f"same T object: {r.tf is t0}")
    print(f"  Result  PM {r.pm_deg:.4f} deg at {r.pm_freq_hz:.6g} Hz, "
          f"GM {r.gm_db:.6f} dB at {r.gm_freq_hz:.6g} Hz")
    print(f"  Ledger  PM {led.pm_deg:.4f} deg at {led.f_unity_hz:.6g} Hz, "
          f"GM {led.gm_db:.6f} dB at {led.f_180_hz:.6g} Hz")
    ref = s.loop_reference()
    if ref is not None:
        m = ref[3]
        print(f"  stb     PM {m.pm_deg:.4f} deg at {m.pm_freq_hz:.6g} Hz, "
              f"GM {m.gm_db:.6f} dB at {m.gm_freq_hz:.6g} Hz")
    print(f"  verdict Result {r.stability_verdict}, ledger "
          f"{(led.stability or {}).get('verdict')}")
    return r, led


def det_a(s, probe):
    T = s.loop_gain(probe, []).tf
    stability_certificate(T)
    cl = np.asarray(T.__dict__["_closed_loop_roots"]) / (2 * np.pi)
    inp, out = s.suggested_input(), s.suggested_output()
    hp = np.asarray(s.solve(inp, out, [], reference=False).poles_hz)
    worst = max((float(np.min(np.abs(hp - r)) / abs(r)) for r in cl),
                default=float("nan"))
    print(f"  certificate roots {len(cl)}, poles of {inp}->{out} "
          f"{len(hp)}, worst relative distance {worst:.2e}")


def ghosts(led, T):
    kinds = Counter(e.kind for e in led.entries)
    named = [(e.kind, f"{e.f0_hz:.4g} Hz", e.node)
             for e in led.entries if e.node]
    print(f"  entries {dict(kinds)}, named {named}, T poles "
          f"{len(T.poles())}, zeros {len(T.zeros())}")


def lowest(s, probe, led):
    t = time.perf_counter()
    rl = s.loop_gain(probe, [], form="lowest", tol_db=0.5,
                     band_fmin=1e3, band_fmax=1e9)
    dt = time.perf_counter() - t
    led_lo = margin_ledger(rl.tf)
    print(f"  lowest order: {len(rl.poles_hz)} poles in {dt:.2f} s, "
          f"Result PM {rl.pm_deg:.4f}, ledger on it PM "
          f"{led_lo.pm_deg:.4f}, folded rows {len(led_lo.fold())} "
          f"against {len(led.fold())} on the full T")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case", choices=("miller", "fc"))
    ap.add_argument("--fc", type=Path, help="folded-cascode capture folder")
    ap.add_argument("--lowest", action="store_true",
                    help="also feed a lowest-order T to the ledger")
    a = ap.parse_args()
    if a.case == "miller":
        s = _open(MILLER / "tb_ota2s_stb.cin.json", MILLER / "psf_stb")
        probe = "IPRB0"
    else:
        if a.fc is None:
            ap.error("fc needs --fc DIR")
        s = _open(a.fc / "tb_ota_folded_cascode__schematic.cin.json",
                  a.fc / "psfa")
        probe = "VPRB"
    print(f"== {a.case} ({probe})")
    r, led = margins(s, probe)
    if a.case == "miller":
        det_a(s, probe)
    ghosts(led, r.tf)
    if a.lowest:
        lowest(s, probe, led)


if __name__ == "__main__":
    main()
