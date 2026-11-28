"""The first-click check of the usability plan's phase 4: a fresh open of
the Miller stb bench, then every tool's Solve with the defaults, driven
through the UX emulation host the way an emulated user drives it, with
the engine in its own process as in the app.

The 2026-11-22 study met a first Solve that ran for twenty minutes; on
2026-11-25 this check met GFT failing on its default reference."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

pytest.importorskip("PySide6")
try:
    import PySide6.QtWidgets  # noqa: F401
except Exception as exc:                          # noqa: BLE001
    pytest.skip(f"PySide6.QtWidgets not loadable: {exc}",
                allow_module_level=True)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"
                       / "ux"))
import smoke  # noqa: E402

#: seconds one tool's first Solve may take, with its dialogs answered;
#: the slowest, Transfer, took 19 s on 2026-11-25, 13 s of it the
#: designer form
BOUND_S = 60.0

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def rows(tmp_path_factory):
    wd = tmp_path_factory.mktemp("ux") / "miller"
    with smoke.Host("miller", wd) as h:
        out = smoke.first_click(h, BOUND_S)
    return out


def test_every_tool_runs_on_a_first_click(rows):
    tools = [r["tool"] for r in rows]
    assert tools == ["Transfer", "Loop gain", "Compensate", "GFT",
                     "Impedance", "Reduce circuit"]
    bad = [r for r in rows if not r["ok"]]
    assert not bad, bad


def test_gft_first_click_uses_the_suggested_reference(rows):
    gft = next(r for r in rows if r["tool"] == "GFT")
    assert "error v(vin_p)" in gft["status"]


def test_a_first_click_opens_no_dialog(rows):
    """The default ticks of a session opened on its stb probe were
    priced as a transfer, and the first Loop gain Solve, twice the
    cost, opened the over-the-budget dialog."""
    met = [(r["tool"], d["title"]) for r in rows for d in r["dialogs"]]
    assert not met, met


#: the local folded cascode of S8 is not in the public tree
_FC = Path(__file__).resolve().parents[1] / "fc_local"


def test_the_walkthrough_paths_reach_their_results(tmp_path):
    """The shortest path of each scenario of docs/ux-study, as the
    expert walkthrough found it, reaches the result it is for: numbers
    in the Summary, the Margins tab, suggestions, LaTeX on the
    clipboard and a report written through the file dialog."""
    names = [n for n in smoke.WALKS if n != "S8" or _FC.is_dir()]
    rows = smoke.walkthroughs(names, tmp_path)
    bad = [(r["scenario"], r["error"]) for r in rows if not r["ok"]]
    assert not bad, bad
    assert (tmp_path / "s7_report.html").exists()
