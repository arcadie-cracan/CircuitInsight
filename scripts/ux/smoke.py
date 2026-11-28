"""Scripted runs of the UX emulation host: the checks of the usability
plan's phase 4, run the way an emulated user runs the GUI -- through
host.py's command folder, one command at a time, with the engine in its
own process as in the app.

    python scripts/ux/smoke.py first-click miller [--bound 60]
    python scripts/ux/smoke.py walk [S1 S2 ...]

first-click: one fresh open of the fixture, then for every tool in the
tool selector, Solve with the defaults. A dialog that opens is answered
with its first safe button ("Continue this once", "OK", "Close") and
recorded. Each tool must finish within the bound, without an error and
without the GUI thread stalling. The exit code is the number of tools
that failed.

walk: the shortest path of each scenario of docs/ux-study/scenarios.md,
as the walkthrough of gui-analysis.md found it, each ending in a check
that its result shows: a number in the Summary, a file written, LaTeX
on the clipboard. Whether a person reads the result right is the
emulated study's question, not this one's.

`Host` is the importable part: tests/test_ux_smoke.py drives the same
checks.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
HOST = Path(__file__).resolve().parent / "host.py"

#: buttons that answer a dialog without changing the circuit, in order
SAFE_ANSWERS = ("Continue this once", "OK", "Close", "Yes")

#: the button that runs a tool, where it is not Solve
ACTION = {"Compensate": "Suggest compensation",
          "Reduce circuit": "Scan AC grounds"}


class HostDown(RuntimeError):
    """The host process exited or stopped answering."""


class Host:
    """One host.py process on a fixture, driven through its folder."""

    def __init__(self, fixture: str, workdir: str | Path | None = None,
                 env: dict | None = None, ready_timeout: float = 240.0):
        self.wd = Path(workdir or tempfile.mkdtemp(prefix="ux-smoke-"))
        self.wd.mkdir(parents=True, exist_ok=True)
        self.n = 0
        e = dict(os.environ)
        e.update({"PYTHONIOENCODING": "utf-8",
                  "MKL_THREADING_LAYER": "SEQUENTIAL",
                  "PYTHONPATH": str(REPO / "src")
                  + os.pathsep + e.get("PYTHONPATH", "")})
        e.update(env or {})
        self.log_path = self.wd.parent / f"{self.wd.name}.log"
        self._log = open(self.log_path, "w", encoding="utf-8")
        flags = (subprocess.CREATE_NEW_PROCESS_GROUP
                 if sys.platform == "win32" else 0)
        self.proc = subprocess.Popen(
            [sys.executable, str(HOST), str(self.wd), fixture],
            cwd=str(REPO), env=e, stdout=self._log,
            stderr=subprocess.STDOUT, creationflags=flags,
            start_new_session=(sys.platform != "win32"))
        t0 = time.time()
        while not (self.wd / "ready").exists():
            if self.proc.poll() is not None:
                raise HostDown(f"host exited with {self.proc.returncode} "
                               f"before it was ready; see {self.log_path}")
            if time.time() - t0 > ready_timeout:
                self.close()
                raise HostDown(f"host not ready after {ready_timeout:.0f} s")
            time.sleep(0.2)
        self.open_seconds = time.time() - t0

    # ---------------------------------------------------------- commands
    def send(self, cmd: dict, timeout: float = 300.0) -> dict:
        """Send one command and return the reply. A reply never comes
        when the GUI thread is blocked; the host then writes `stalled`
        and its log holds every thread's stack."""
        self.n += 1
        n = self.n
        tmp = self.wd / f"cmd_{n}.tmp"
        tmp.write_text(json.dumps(cmd), encoding="utf-8")
        tmp.replace(self.wd / f"cmd_{n}.json")
        resp = self.wd / f"resp_{n}.json"
        t0 = time.time()
        while not resp.exists():
            if self.proc.poll() is not None:
                raise HostDown(f"host exited with {self.proc.returncode}")
            if time.time() - t0 > timeout:
                raise HostDown(f"no reply to {cmd} after {timeout:.0f} s"
                               + ("; the GUI thread stalled"
                                  if self.stalled() else ""))
            time.sleep(0.1)
        time.sleep(0.05)
        return json.loads(resp.read_text(encoding="utf-8"))

    def stalled(self) -> bool:
        try:
            return "not polled" in self.log_path.read_text(
                encoding="utf-8", errors="replace")
        except OSError:
            return False

    def controls(self) -> list[dict]:
        return self.send({"do": "controls"}).get("controls", [])

    def find(self, kind: str, label: str | None = None, *,
             items: str | None = None, prefix: bool = True):
        """The first visible control of `kind` whose label is `label`
        (or starts with it), or whose combo entries include `items`."""
        for c in self.controls():
            if c["kind"] != kind:
                continue
            lab = c.get("label", "")
            if label is not None and not (
                    lab == label or (prefix and lab.startswith(label))):
                continue
            if items is not None and items not in c.get("items", []):
                continue
            return c
        return None

    def answer_dialogs(self, reply: dict, limit: int = 4):
        """Answer every dialog the reply shows with a safe button; the
        dialogs met and the last reply."""
        met = []
        while reply.get("dialog") and len(met) < limit:
            d = reply["dialog"]
            ctl = self.controls()
            btn = next((c for a in SAFE_ANSWERS for c in ctl
                        if c["kind"] == "button" and c.get("label") == a
                        and not c.get("disabled")), None)
            met.append({"title": d.get("title", ""),
                        "text": d.get("text", ""),
                        "answer": btn.get("label") if btn else None})
            if btn is None:
                break
            reply = self.send({"do": "click", "id": btn["id"]})
        return met, reply

    def close(self):
        """Quit the host and, whatever it does, end its process tree:
        the engine child must not outlive a test."""
        if self.proc.poll() is None:
            try:
                self.send({"do": "quit"}, timeout=10)
                self.proc.wait(10)
            except Exception:                     # noqa: BLE001
                pass
        if self.proc.poll() is None:
            if sys.platform == "win32":
                subprocess.run(["taskkill", "/F", "/T", "/PID",
                                str(self.proc.pid)],
                               capture_output=True)
            else:
                import signal
                os.killpg(self.proc.pid, signal.SIGKILL)
            self.proc.wait(10)
        self._log.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


# ------------------------------------------------------------ the checks
def first_click(host: Host, bound_s: float = 60.0) -> list[dict]:
    """Solve with the defaults on every tool of the selector, in order,
    on one fresh open. One row per tool: seconds, status, error, the
    dialogs met, and `ok`."""
    rows = []
    sel = host.find("combo", items="Transfer")
    if sel is None:
        raise RuntimeError("no tool selector on screen")
    for tool in sel["items"]:
        row = {"tool": tool, "dialogs": [], "error": None}
        t0 = time.time()
        try:
            r = host.send({"do": "set", "id": sel["id"], "value": tool},
                          timeout=bound_s + 60)
            met, r = host.answer_dialogs(r)
            row["dialogs"] += met
            action = ACTION.get(tool, "Solve")
            btn = host.find("button", action)
            if btn is None or btn.get("disabled"):
                row["error"] = (f"no {action} button" if btn is None
                                else f"{action} is disabled")
            else:
                r = host.send({"do": "click", "id": btn["id"]},
                              timeout=bound_s + 60)
                met, r = host.answer_dialogs(r)
                row["dialogs"] += met
            row["error"] = row["error"] or r.get("error")
            row["status"] = r.get("status", "")
            if row["error"] is None and "failed" in row["status"]:
                row["error"] = row["status"]
            row["busy"] = r.get("busy", False)
        except HostDown as exc:
            row["error"] = str(exc)
            row["status"] = ""
            row["busy"] = True
        row["seconds"] = round(time.time() - t0, 1)
        row["ok"] = (row["error"] is None and not row["busy"]
                     and row["seconds"] <= bound_s)
        rows.append(row)
        if isinstance(row["error"], str) and "host exited" in row["error"]:
            break
    return rows


# ------------------------------------------------- the walkthrough paths
class StepFailed(RuntimeError):
    """A walkthrough step met an error, a missing control or a result
    that does not show."""


class Walk:
    """A scripted walkthrough on a host: each step sends one command,
    answers dialogs, and stops the walk on an error. Records the
    commands, the seconds and the dialogs met."""

    def __init__(self, host: Host, name: str, timeout: float = 300.0):
        self.h, self.name, self.timeout = host, name, timeout
        self.commands, self.dialogs = 0, []
        self.t0 = time.time()
        self.last: dict = {}

    def do(self, cmd: dict) -> dict:
        self.commands += 1
        r = self.h.send(cmd, timeout=self.timeout)
        met, r = self.h.answer_dialogs(r)
        self.dialogs += met
        if r.get("error"):
            raise StepFailed(f"{cmd}: {r['error']}")
        if "failed" in (r.get("status") or ""):
            raise StepFailed(f"{cmd}: {r['status']}")
        self.last = r
        return r

    def control(self, kind, label=None, **kw) -> dict:
        c = self.h.find(kind, label, **kw)
        if c is None:
            raise StepFailed(f"no {kind} {label or kw} on screen")
        if c.get("disabled"):
            raise StepFailed(f"{kind} {label or kw} is disabled")
        return c

    def click(self, label) -> dict:
        return self.do({"do": "click",
                        "id": self.control("button", label)["id"]})

    def choose(self, combo_items: str, value: str) -> dict:
        c = self.control("combo", items=combo_items)
        return self.do({"do": "set", "id": c["id"], "value": value})

    def tool(self, name: str) -> dict:
        return self.choose("Transfer", name)

    def form(self, name: str) -> dict:
        return self.choose("Exact", name)

    def menu(self, path: str) -> dict:
        return self.do({"do": "menu", "path": path})

    def read_pane(self, tab: str, kind: str = "text") -> str:
        """The longest text (or table) on screen after selecting a tab."""
        self.do({"do": "tab", "name": tab})
        best = ""
        for c in self.h.controls():
            if c["kind"] != kind:
                continue
            t = self.h.send({"do": "read", "id": c["id"]}).get(
                "result", "") or ""
            if len(t) > len(best):
                best = t
        return best

    def expect(self, cond: bool, what: str):
        if not cond:
            raise StepFailed(what)


def _summary(w: Walk) -> str:
    return w.read_pane("Summary")


def s1_first_look(w: Walk):
    """ota5t: Transfer, Solve, read the Summary; lowest order."""
    w.tool("Transfer")
    w.click("Solve")
    t = _summary(w)
    w.expect("DC gain" in t and "poles" in t, "no DC gain or poles")
    w.form("Simplified · lowest order")
    w.click("Solve")
    w.expect("lowest order" in _summary(w), "no lowest-order accuracy")


def s2_stability(w: Walk):
    """miller: Loop gain, Solve, Explain the margins, the Margins tab."""
    w.tool("Loop gain")
    w.click("Solve")
    w.click("Explain the margins")
    w.expect("PM" in w.read_pane("Margins") or "PM" in _summary(w),
             "no phase margin on the Margins tab")


def s3_compensation(w: Walk):
    """miller: Compensate, Suggest compensation."""
    w.tool("Compensate")
    r = w.click("Suggest compensation")
    w.expect("suggestion" in r.get("status", ""), "no suggestions")


def s4_hand_analysis(w: Walk):
    """miller: Transfer, lowest order, Solve, Explain the numbers."""
    w.tool("Transfer")
    w.form("Simplified · lowest order")
    w.click("Solve")
    w.menu("Analysis>Explain the numbers")
    w.expect("lowest order" in _summary(w), "no lowest-order accuracy")


def s5_output_impedance(w: Walk):
    """miller: Impedance, right-click vout in Nets, Set as impedance
    target, Solve."""
    w.tool("Impedance")
    w.form("Exact")
    w.do({"do": "tab", "name": "Nets"})
    tree = w.control("tree", None)
    r = w.do({"do": "rightclick", "id": tree["id"], "item": "vout"})
    items = [i["text"] for i in r.get("context_menu", [])
             if i.get("enabled")]
    pick = next((t for t in items if "impedance" in t.lower()), None)
    w.expect(pick is not None, f"no impedance entry in {items}")
    w.do({"do": "rightclick", "id": tree["id"], "item": "vout"})
    w.do({"do": "choose", "text": pick})
    w.click("Solve")
    w.expect("Z0" in _summary(w), "no Z0 in the Summary")


def s6_supply_rejection(w: Walk):
    """miller: Transfer, in = VSUP, Exact, Solve."""
    w.tool("Transfer")
    w.form("Exact")
    w.choose("VSUP", "VSUP")
    w.click("Solve")
    w.expect("VSUP" in _summary(w), "no VSUP result")


def s7_design_review(w: Walk, report: Path):
    """miller: Transfer, Solve, Copy expression as LaTeX, Export
    report through the file dialog."""
    w.tool("Transfer")
    w.form("Exact")
    w.choose("VSUP", "VIND")
    w.click("Solve")
    w.menu("File>Copy expression as LaTeX")
    clip = w.h.send({"do": "clipboard"}).get("result", "") or ""
    w.expect("\\" in clip, "the clipboard holds no LaTeX")
    w.menu("File>Export report…")
    name = w.control("textfield", "circuitinsight_report")
    w.do({"do": "type", "id": name["id"], "text": str(report)})
    w.click("Save")
    w.expect(report.exists() and report.stat().st_size > 1000,
             f"no report at {report}")


def s8_poor_margin(w: Walk):
    """fc: Loop gain, Solve, Explain the margins."""
    s2_stability(w)


#: scenario -> (fixture, function); S8 needs the local fc fixture
WALKS = {
    "S1": ("ota5t", s1_first_look),
    "S2": ("miller", s2_stability),
    "S3": ("miller", s3_compensation),
    "S4": ("miller", s4_hand_analysis),
    "S5": ("miller", s5_output_impedance),
    "S6": ("miller", s6_supply_rejection),
    "S7": ("miller", s7_design_review),
    "S8": ("fc", s8_poor_margin),
}


def walkthroughs(names=None, workroot=None, timeout: float = 300.0):
    """Run the walkthrough paths, one fresh host per fixture, the
    scenarios on a fixture in order. One row per scenario."""
    names = list(names or WALKS)
    root = Path(workroot or tempfile.mkdtemp(prefix="ux-walk-"))
    rows = []
    by_fix: dict[str, list[str]] = {}
    for n in names:
        by_fix.setdefault(WALKS[n][0], []).append(n)
    for fix, ns in by_fix.items():
        try:
            host = Host(fix, root / fix)
        except HostDown as exc:
            rows += [{"scenario": n, "ok": False, "error": str(exc),
                      "commands": 0, "seconds": 0.0, "dialogs": []}
                     for n in ns]
            continue
        with host:
            for n in ns:
                w = Walk(host, n, timeout)
                fn = WALKS[n][1]
                err = None
                try:
                    if fn is s7_design_review:
                        fn(w, root / "s7_report.html")
                    else:
                        fn(w)
                except (StepFailed, HostDown) as exc:
                    err = str(exc)
                rows.append({"scenario": n, "ok": err is None,
                             "error": err, "commands": w.commands,
                             "seconds": round(time.time() - w.t0, 1),
                             "dialogs": w.dialogs,
                             "status": w.last.get("status", "")})
    return rows


def _print_rows(rows):
    key = "tool" if rows and "tool" in rows[0] else "scenario"
    print(f"{key} | ok | seconds | status | dialogs | error")
    for r in rows:
        dl = "; ".join(f"{d['title']} -> {d['answer']}"
                       for d in r["dialogs"]) or "-"
        print(f"{r[key]} | {'yes' if r['ok'] else 'NO'} | "
              f"{r['seconds']} | {(r.get('status') or '')[:70]} | {dl} | "
              f"{r['error'] or '-'}")


def main(argv=None):
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("check", choices=("first-click", "walk"))
    ap.add_argument("what", nargs="*",
                    help="first-click: the fixture; walk: scenarios "
                         "S1..S8 (default all)")
    ap.add_argument("--bound", type=float, default=60.0,
                    help="seconds each tool may take (default 60)")
    ap.add_argument("--workdir", default=None)
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if args.check == "walk":
        rows = walkthroughs(args.what or None, args.workdir)
    else:
        fixture = args.what[0] if args.what else "miller"
        with Host(fixture, args.workdir) as h:
            print(f"opened {fixture} in {h.open_seconds:.1f} s ({h.wd})")
            rows = first_click(h, args.bound)
    _print_rows(rows)
    return sum(not r["ok"] for r in rows)


if __name__ == "__main__":
    sys.exit(main())
