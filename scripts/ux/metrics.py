"""Per emulated session: commands by kind, seconds spent waiting on the
tool, failed commands, dialogs met, from the host's reply files."""
import json
import sys
from pathlib import Path


def main(root):
    rows = []
    for d in sorted(Path(root).iterdir()):
        if not d.is_dir():
            continue
        resp = sorted(d.glob("resp_*.json"),
                      key=lambda p: int(p.stem.split("_")[1]))
        if not resp:
            continue
        secs, errs, dialogs, long_waits = 0.0, [], 0, 0
        for p in resp:
            r = json.loads(p.read_text(encoding="utf-8"))
            secs += r.get("seconds", 0.0)
            if r.get("seconds", 0) > 5:
                long_waits += 1
            if r.get("error"):
                errs.append(r["error"][:90])
            if r.get("dialog"):
                dialogs += 1
        # the commands themselves are gone (consumed); count from replies
        n = len(resp)
        rows.append((d.name, n, round(secs, 1), long_waits, len(errs),
                     dialogs, errs[:4]))
    print("session | commands | seconds waiting | waits > 5 s | errors | "
          "replies with a dialog")
    for name, n, s, lw, ne, dl, ex in rows:
        print(f"{name} | {n} | {s} | {lw} | {ne} | {dl}")
        for e in ex:
            print("    ", e)


if __name__ == "__main__":
    main(sys.argv[1])
