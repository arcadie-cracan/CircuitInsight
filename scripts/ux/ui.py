"""Talk to a UX emulation host: send one command, print the reply.

    python ui.py <workdir> look
    python ui.py <workdir> click 12
    python ui.py <workdir> click_at 300 48
    python ui.py <workdir> set 7 "Simplified · lowest order"
    python ui.py <workdir> type 31 gm_
    python ui.py <workdir> check 40 gm_I0_MP2 [off]
    python ui.py <workdir> rightclick 40 [item text]
    python ui.py <workdir> rightclick_at 300 400
    python ui.py <workdir> choose "Set as impedance target"
    python ui.py <workdir> menu "Analysis>Explain the numbers"
    python ui.py <workdir> tab Margins
    python ui.py <workdir> read 55
    python ui.py <workdir> wait 60
    python ui.py <workdir> status
    python ui.py <workdir> clipboard

The reply names a screenshot file: open it to see the window.
"""
import json
import sys
import time
from pathlib import Path


def build(args):
    do = args[0]
    a = args[1:]
    if do in ("look", "controls", "status", "quit", "clipboard"):
        return {"do": do}
    if do == "click":
        return {"do": do, "id": int(a[0])}
    if do in ("click_at", "rightclick_at", "double_click_at"):
        return {"do": do, "x": float(a[0]), "y": float(a[1])}
    if do == "rightclick":
        d = {"do": do, "id": int(a[0])}
        if len(a) > 1:
            d["item"] = " ".join(a[1:])
        return d
    if do == "choose":
        return {"do": do, "text": " ".join(a)}
    if do == "set":
        v = " ".join(a[1:])
        if v.lower() in ("true", "on", "yes"):
            v = True
        elif v.lower() in ("false", "off", "no"):
            v = False
        return {"do": do, "id": int(a[0]), "value": v}
    if do == "type":
        enter = a[-1] == "--enter"
        if enter:
            a = a[:-1]
        return {"do": do, "id": int(a[0]), "text": " ".join(a[1:]),
                "enter": enter}
    if do == "check":
        on = True
        if a[-1].lower() in ("off", "untick", "false"):
            on, a = False, a[:-1]
        return {"do": do, "id": int(a[0]), "item": " ".join(a[1:]),
                "on": on}
    if do == "menu":
        return {"do": do, "path": " ".join(a)}
    if do == "tab":
        return {"do": do, "name": " ".join(a)}
    if do == "read":
        return {"do": do, "id": int(a[0])}
    if do == "wait":
        return {"do": do, "seconds": float(a[0]) if a else 30.0}
    raise SystemExit(f"unknown command {do!r}")


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    wd = Path(sys.argv[1])
    cmd = build([a for a in sys.argv[2:] if a != "--controls"])
    if "--controls" in sys.argv:
        cmd["with_controls"] = True
    seq = wd / "seq"
    n = int(seq.read_text()) + 1 if seq.exists() else 1
    seq.write_text(str(n))
    tmp = wd / f"cmd_{n}.tmp"
    tmp.write_text(json.dumps(cmd), encoding="utf-8")
    tmp.replace(wd / f"cmd_{n}.json")
    resp = wd / f"resp_{n}.json"
    t0 = time.time()
    while not resp.exists():
        if time.time() - t0 > 300:
            raise SystemExit("no reply after 300 s: the host may be down")
        time.sleep(0.2)
    time.sleep(0.05)
    d = json.loads(resp.read_text(encoding="utf-8"))
    # compact printing: controls one per line
    ctl = d.pop("controls", None)
    menus = d.pop("menus", None)
    print(json.dumps(d, indent=1, ensure_ascii=False))
    if ctl is not None:
        print("controls (id kind at=[x,y,w,h] label / extra):")
        for c in ctl:
            extra = {k: v for k, v in c.items()
                     if k not in ("id", "kind", "at", "label")}
            print(f"  {c['id']:>4} {c['kind']:<9} at={c['at']} "
                  f"{c.get('label', '')!r} "
                  + (json.dumps(extra, ensure_ascii=False) if extra else ""))
    if menus is not None:
        print("menu bar:")
        for path, st in menus.items():
            print(f"  {path}{'  (disabled)' if st else ''}")


if __name__ == "__main__":
    main()
