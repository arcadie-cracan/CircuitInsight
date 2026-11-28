"""UX emulation host: one offscreen CircuitInsight window driven through a
command folder, so an agent can use the GUI the way a person would --
look at it, find a control, click, type, choose from menus and context
menus, read what it says -- and nothing else.

    python host.py <workdir> <fixture>

The harness of docs/ux-study. Solves run in the engine process, as in
the app's launcher (CIN_ENGINE=inproc keeps them in this process, as the
2026-11-22 study had them); the GUI process gets the launcher's one BLAS
thread and 1 ms GIL slices. The web views are off (CIN_NO_WEBENGINE).
File dialogs are Qt's own widgets, not the platform's, so they can be
driven: 'controls' lists them while one is open.

A command is <workdir>/cmd_<n>.json; the reply is <workdir>/resp_<n>.json
with a screenshot <workdir>/shot_<n>.png (and modal_<n>.png when a dialog
is open). client.py writes commands and waits for replies.

Commands ({"do": ..., ...}):
  look                       screenshot + the visible controls
  controls                   the visible controls only
  click      id              press a button / toggle a checkbox / trigger
  click_at   x y             a left click at screenshot coordinates
  rightclick id [item]       open a widget's context menu (on an item)
  rightclick_at x y          open the context menu under a point
  choose     text            pick an entry of the open context menu
  set        id value        combo text, spin value, checkbox state
  type       id text         replace a text field's content
  check      id item [on]    tick / untick an item of a list or table
  menu       path            menu bar, e.g. "Analysis>Explain the numbers"
  tab        name            select a tab by its label
  read       id              the full text of a widget (table, tree, text)
  wait       [seconds]       let a running job continue
  status                     the status bar, the strip, the busy flag
  clipboard                  what a paste would insert
"""
from __future__ import annotations

import json
import os
import sys
import time
import traceback
import warnings
from pathlib import Path

os.environ.setdefault("CIN_NO_WEBENGINE", "1")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QPA_FONTDIR", "C:/Windows/Fonts")
# what launch.py sets for the real app: the engine in its own process,
# one BLAS thread in the GUI process
os.environ.setdefault("CIN_ENGINE", "proc")
for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
             "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")


FIXTURES = {
    "miller": ("tests/fixtures/spectre/miller/tb_ota2s_stb.cin.json",
               "tests/fixtures/spectre/miller/psf_stb"),
    "ota5t": ("tests/fixtures/spectre/ota5t/tb_ota5t.cin.json",
              "tests/fixtures/spectre/ota5t/psf"),
    "fc": ("fc_local/tb_ota_folded_cascode__schematic.cin.json",
           "fc_local/psfa"),
}
SETTLE_MAX = 240.0          # seconds a command waits for jobs to finish
STALL_DUMP = 60.0           # seconds without a poll before stacks are dumped


def main(workdir: str, fixture: str):
    from PySide6.QtCore import QPoint, Qt, QTimer
    from PySide6.QtGui import QContextMenuEvent
    from PySide6.QtWidgets import (
        QAbstractButton, QAbstractItemView, QAbstractSpinBox, QApplication,
        QCheckBox, QComboBox, QDoubleSpinBox, QLabel, QLineEdit, QMenu,
        QPlainTextEdit, QSpinBox, QTabBar, QTabWidget, QTableWidget,
        QTextEdit, QTreeWidget, QListWidget, QWidget)
    from PySide6.QtTest import QTest

    import circuitinsight.gui.exprweb  # noqa: F401
    from circuitinsight.gui.app import MainWindow

    wd = Path(workdir)
    wd.mkdir(parents=True, exist_ok=True)
    sys.setswitchinterval(0.001)              # as launch.py
    # the static QFileDialog functions open the platform's dialog, which
    # has no Qt widgets to address; Qt's own dialog has
    QApplication.setAttribute(Qt.AA_DontUseNativeDialogs, True)
    app = QApplication.instance() or QApplication([])
    MainWindow.settings_path = str(wd / "gui.ini")
    w = MainWindow()
    w.resize(1600, 900)
    w.show()

    # ---- context menus: captured instead of blocking ------------------
    menu_state = {"invoker": None, "items": [], "choice": None}

    # a context menu that shows is read and closed at once -- or, when an
    # entry was chosen, that entry is activated with the keyboard, so
    # exec() returns it exactly as a person's click would
    from PySide6.QtCore import QEvent, QObject

    class MenuSpy(QObject):
        def eventFilter(self, obj, ev):
            if isinstance(obj, QMenu) and ev.type() == QEvent.Show \
                    and obj.parentWidget() is not w.menuBar():
                items = [a for a in obj.actions() if not a.isSeparator()]
                menu_state["items"] = [
                    {"text": a.text().replace("&", ""),
                     "enabled": a.isEnabled(),
                     **({"checked": a.isChecked()} if a.isCheckable()
                        else {}),
                     **({"tip": a.toolTip()} if a.toolTip()
                        and a.toolTip() != a.text() else {})}
                    for a in items]
                choice = menu_state["choice"]

                def finish(m=obj, items=items, choice=choice):
                    hit = None
                    if choice is not None:
                        hit = next((a for a in items
                                    if a.text().replace("&", "") == choice
                                    and a.isEnabled()), None)
                    if hit is not None:
                        m.setActiveAction(hit)
                        QTest.keyClick(m, Qt.Key_Return)
                    else:
                        m.close()
                QTimer.singleShot(0, finish)
            return False

    spy = MenuSpy()
    app.installEventFilter(spy)

    # ---- stable ids for widgets ---------------------------------------
    registry: dict[int, QWidget] = {}
    counter = [0]

    def wid(x) -> int:
        v = x.property("uxid")
        if v is not None and registry.get(int(v)) is not x:
            import shiboken6
            old = registry.get(int(v))
            if old is not None and shiboken6.isValid(old) and old is not x:
                v = None                  # a copied property: new id
        if v is None:
            counter[0] += 1
            v = counter[0]
            x.setProperty("uxid", v)
        registry[int(v)] = x
        return int(v)

    def by_id(i):
        import shiboken6
        x = registry.get(int(i))
        if x is None or not shiboken6.isValid(x):
            controls()                    # re-register what is on screen
            x = registry.get(int(i))
        if x is None or not shiboken6.isValid(x):
            raise KeyError(f"no control with id {i}; run 'controls'")
        return x

    def open_modal():
        """The open modal dialog, active or not: offscreen, a dialog is
        not activated at once and activeModalWidget() misses it."""
        m = app.activeModalWidget()
        if m is not None:
            return m
        for tl in app.topLevelWidgets():
            if tl is not w and tl.isVisible() and tl.isModal():
                return tl
        return None

    def busy() -> bool:
        """A job runs while any tracked worker thread runs, or while
        the Cancel button shows: every launch shows it, and every way
        a job ends hides it in the window's queued handlers, after the
        worker thread itself has finished. The Solve button is no
        sign: tools disable it for reasons of their own."""
        ths = list(getattr(w, "_live_threads", []))
        ths += list(getattr(w, "_bg_workers", []))
        if any(getattr(t, "isRunning", lambda: False)() for t in ths):
            return True
        btn = getattr(w, "cancel_btn", None)
        return btn is not None and btn.isVisibleTo(w)

    def visible(x) -> bool:
        return x.isVisibleTo(w.window()) or x.isVisible()

    def label_of(x) -> str:
        if isinstance(x, QAbstractButton):
            return x.text().replace("&", "")
        if isinstance(x, QComboBox):
            return x.currentText()
        if isinstance(x, QAbstractSpinBox):
            return x.text()
        if isinstance(x, QLineEdit):
            return x.text() or f"[placeholder: {x.placeholderText()}]"
        if isinstance(x, QLabel):
            return x.text()[:160]
        return ""

    def geom(x):
        r = x.rect()
        tl = x.mapTo(w, r.topLeft())
        return [tl.x(), tl.y(), r.width(), r.height()]

    def controls(root=None):
        out = []
        roots = [root] if root is not None else [w]
        modal = open_modal()
        if modal is not None and modal is not w:
            roots = [modal]
        for rt in roots:
            for x in rt.findChildren(QWidget):
                if not x.isVisible() or x.width() < 4 or x.height() < 4:
                    continue
                kind = None
                if isinstance(x, QCheckBox):
                    kind = "checkbox"
                elif isinstance(x, QAbstractButton):
                    kind = "button"
                elif isinstance(x, QComboBox):
                    kind = "combo"
                elif isinstance(x, QAbstractSpinBox):
                    kind = "spin"
                elif isinstance(x, QLineEdit):
                    if isinstance(x.parent(), (QComboBox, QAbstractSpinBox)):
                        continue
                    kind = "textfield"
                elif isinstance(x, QTabBar):
                    kind = "tabs"
                elif isinstance(x, (QTableWidget, QTreeWidget,
                                    QListWidget)):
                    kind = "table" if isinstance(x, QTableWidget) else (
                        "tree" if isinstance(x, QTreeWidget) else "list")
                elif isinstance(x, (QTextEdit, QPlainTextEdit)):
                    kind = "text"
                elif isinstance(x, QLabel) and rt is not w and x.text():
                    kind = "label"
                if kind is None:
                    continue
                if x.window() is not rt.window():
                    continue                  # a separate top-level window
                d = {"id": wid(x), "kind": kind, "at": geom(x)}
                lab = label_of(x)
                if lab:
                    d["label"] = lab
                if x.toolTip():
                    d["tip"] = x.toolTip()[:240]
                if not x.isEnabled():
                    d["disabled"] = True
                if isinstance(x, QCheckBox):
                    d["checked"] = x.isChecked()
                elif isinstance(x, QAbstractButton) and x.isCheckable():
                    d["checked"] = x.isChecked()
                if isinstance(x, QComboBox):
                    d["items"] = [x.itemText(i) for i in range(x.count())]
                if isinstance(x, QTabBar):
                    d["tabs"] = [x.tabText(i) for i in range(x.count())
                                 if x.isTabVisible(i)]
                    d["current"] = x.tabText(x.currentIndex())
                if kind in ("table", "tree", "list"):
                    d["rows"] = (x.rowCount() if kind == "table" else
                                 x.topLevelItemCount() if kind == "tree"
                                 else x.count())
                    if kind in ("table", "tree"):
                        hdr = (x.horizontalHeaderItem if kind == "table"
                               else None)
                        if kind == "table":
                            d["columns"] = [
                                (hdr(c).text() if hdr(c) else "")
                                for c in range(x.columnCount())]
                        else:
                            hi = x.headerItem()
                            d["columns"] = [hi.text(c) for c in
                                            range(x.columnCount())]
                if kind == "text":
                    t = x.toPlainText()
                    d["chars"] = len(t)
                    d["start"] = t[:160]
                out.append(d)
        # menu bar entries, as paths
        menus = {path: ("" if a.isEnabled() else "disabled")
                 for path, a in menu_paths().items()}
        return out, menus

    def submenus(parent):
        """{action: QMenu} for the submenus directly under a menu bar or
        menu. QAction.menu() is never called: PySide takes ownership of
        the menu it returns and deletes it, actions and all, when the
        wrapper goes."""
        return {m.menuAction(): m for m in parent.findChildren(QMenu)
                if m.parentWidget() is parent}

    def menu_paths():
        out = {}

        def walk(menu, prefix):
            subs = submenus(menu)
            for a in menu.actions():
                if a.isSeparator():
                    continue
                t = a.text().replace("&", "")
                if a in subs:
                    walk(subs[a], prefix + t + ">")
                else:
                    out[prefix + t] = a
        mb = w.menuBar()
        tops = submenus(mb)
        for a in mb.actions():
            if a in tops:
                walk(tops[a], a.text().replace("&", "") + ">")
        return out

    def item_pos(x, item):
        """Viewport point of an item of a table / tree / list by text."""
        if isinstance(x, QTableWidget):
            for r in range(x.rowCount()):
                for c in range(x.columnCount()):
                    it = x.item(r, c)
                    if it is not None and item.lower() in it.text().lower():
                        x.scrollToItem(it)
                        return x.visualItemRect(it).center(), it
        elif isinstance(x, QTreeWidget):
            from PySide6.QtWidgets import QTreeWidgetItemIterator
            itr = QTreeWidgetItemIterator(x)
            while itr.value():
                it = itr.value()
                for c in range(x.columnCount()):
                    if item.lower() == it.text(c).strip().lower() or (
                            item.lower() in it.text(c).lower()
                            and len(item) > 3):
                        x.scrollToItem(it)
                        return x.visualItemRect(it).center(), it
                itr += 1
        elif isinstance(x, QListWidget):
            for i in range(x.count()):
                it = x.item(i)
                if item.lower() in it.text().lower():
                    x.scrollToItem(it)
                    return x.visualItemRect(it).center(), it
        raise KeyError(f"no item {item!r} in that control")

    def open_context(x, pos):
        menu_state["items"] = []
        target = x.viewport() if isinstance(x, QAbstractItemView) else x
        owner = x
        if owner.contextMenuPolicy() == Qt.CustomContextMenu:
            owner.customContextMenuRequested.emit(pos)
        elif isinstance(x, QAbstractItemView) and \
                x.contextMenuPolicy() == Qt.CustomContextMenu:
            x.customContextMenuRequested.emit(pos)
        else:
            ev = QContextMenuEvent(QContextMenuEvent.Mouse, pos,
                                   target.mapToGlobal(pos))
            QApplication.sendEvent(target, ev)

    def widget_at(xp, yp):
        child = w.childAt(QPoint(int(xp), int(yp)))
        if child is None:
            raise KeyError("nothing at that point")
        return child, child.mapFrom(w, QPoint(int(xp), int(yp)))

    def text_of(x):
        if isinstance(x, (QTextEdit, QPlainTextEdit)):
            return x.toPlainText()
        if isinstance(x, QTableWidget):
            rows = []
            hdr = [(x.horizontalHeaderItem(c).text()
                    if x.horizontalHeaderItem(c) else "")
                   for c in range(x.columnCount())]
            rows.append(" | ".join(hdr))
            for r in range(x.rowCount()):
                if x.isRowHidden(r):
                    continue
                cells = []
                for c in range(x.columnCount()):
                    if x.isColumnHidden(c):
                        continue
                    it = x.item(r, c)
                    t = it.text() if it is not None else ""
                    if it is not None and it.data(Qt.CheckStateRole) is not None:
                        t = ("[x] " if it.checkState() == Qt.Checked
                             else "[ ] ") + t
                    cells.append(t)
                rows.append(" | ".join(cells))
            return "\n".join(rows)
        if isinstance(x, QTreeWidget):
            from PySide6.QtWidgets import QTreeWidgetItemIterator
            lines = []
            itr = QTreeWidgetItemIterator(x)
            while itr.value():
                it = itr.value()
                depth, p = 0, it.parent()
                while p is not None:
                    depth, p = depth + 1, p.parent()
                cells = [it.text(c) for c in range(x.columnCount())]
                lines.append("  " * depth + " | ".join(cells).rstrip(" |"))
                itr += 1
            return "\n".join(lines)
        if isinstance(x, QListWidget):
            return "\n".join(x.item(i).text() for i in range(x.count()))
        return label_of(x)

    def strip_text():
        for name in ("msg_strip",):
            s = getattr(w, name, None)
            if isinstance(s, QLabel) and s.isVisible():
                return s.text()
        return ""

    # ---- the command loop ----------------------------------------------
    state = {"n": None, "t0": None, "cmd": None, "error": None,
             "result": None, "phase": "idle", "deadline": 0.0}

    def respond():
        n = state["n"]
        shot = wd / f"shot_{n}.png"
        w.grab().save(str(shot))
        modal = open_modal()
        resp = {"n": n, "seconds": round(time.time() - state["t0"], 2),
                "busy": busy(), "status": w.statusBar().currentMessage(),
                "strip": strip_text(), "screenshot": str(shot)}
        if modal is not None and modal is not w:
            mshot = wd / f"modal_{n}.png"
            modal.grab().save(str(mshot))
            resp["dialog"] = {"title": modal.windowTitle(),
                              "text": getattr(modal, "text",
                                              lambda: "")(),
                              "screenshot": str(mshot)}
        others = [tl for tl in app.topLevelWidgets()
                  if tl.isVisible() and tl is not w and tl is not modal
                  and not isinstance(tl, QMenu) and tl.isWindow()
                  and tl.width() > 40]
        if others:
            resp["other_windows"] = []
            for k, tl in enumerate(others):
                p = wd / f"window_{n}_{k}.png"
                tl.grab().save(str(p))
                resp["other_windows"].append(
                    {"title": tl.windowTitle(), "screenshot": str(p)})
        if menu_state["items"] and state["cmd"].get("do") in (
                "rightclick", "rightclick_at"):
            resp["context_menu"] = menu_state["items"]
        if state["error"]:
            resp["error"] = state["error"]
        if state["result"] is not None:
            resp["result"] = state["result"]
        if state["cmd"].get("do") in ("look", "controls") or \
                state["cmd"].get("with_controls"):
            ctl, menus = controls()
            resp["controls"] = ctl
            if state["cmd"].get("do") in ("look", "controls"):
                resp["menus"] = menus
        tmp = wd / f"resp_{n}.tmp"
        tmp.write_text(json.dumps(resp, indent=1, ensure_ascii=False),
                       encoding="utf-8")
        tmp.replace(wd / f"resp_{n}.json")
        state["phase"] = "idle"

    def run(cmd):
        do = cmd.get("do")
        state["result"] = None
        if do in ("look", "controls", "status"):
            return
        if do == "clipboard":
            state["result"] = QApplication.clipboard().text()[:20000]
            return
        if do == "quit":
            QTimer.singleShot(2500, app.quit)
            return
        if do == "wait":
            state["deadline"] = time.time() + float(cmd.get("seconds", 30))
            return
        modal = open_modal()
        if modal is not None and modal is not w and do in (
                "click", "set", "type", "check", "rightclick", "menu",
                "tab", "click_at", "rightclick_at", "double_click_at"):
            # by_id, not the registry: PySide drops the wrappers of a
            # dialog's widgets between commands while the widgets live
            # on (the export dialog's "already deleted" of 2026-11-22);
            # by_id re-registers them from the screen
            try:
                tgt = by_id(cmd["id"]) if "id" in cmd else None
            except KeyError:
                tgt = None
            if tgt is None or not modal.isAncestorOf(tgt):
                raise RuntimeError(
                    f"the dialog {modal.windowTitle()!r} is open: answer "
                    f"it first (its controls are listed by 'controls')")
        if do == "click":
            x = by_id(cmd["id"])
            if isinstance(x, QAbstractButton):
                x.click()
            else:
                QTest.mouseClick(x, Qt.LeftButton)
            return
        if do == "click_at":
            child, p = widget_at(cmd["x"], cmd["y"])
            QTest.mouseClick(child, Qt.LeftButton, Qt.NoModifier, p)
            state["result"] = f"clicked {type(child).__name__}"
            return
        if do == "double_click_at":
            child, p = widget_at(cmd["x"], cmd["y"])
            QTest.mouseDClick(child, Qt.LeftButton, Qt.NoModifier, p)
            return
        if do == "rightclick":
            x = by_id(cmd["id"])
            if cmd.get("item"):
                pos, _it = item_pos(x, cmd["item"])
            else:
                pos = x.rect().center()
            menu_state["choice"] = None
            menu_state["invoker"] = (lambda x=x, pos=pos:
                                     open_context(x, pos))
            menu_state["invoker"]()
            if not menu_state["items"]:
                state["result"] = "no context menu opened"
            return
        if do == "rightclick_at":
            child, p = widget_at(cmd["x"], cmd["y"])
            # climb to the widget that owns a context menu
            x, pos = child, p
            while x is not None and x is not w:
                if x.contextMenuPolicy() == Qt.CustomContextMenu or \
                        type(x).contextMenuEvent is not \
                        QWidget.contextMenuEvent:
                    break
                pos = x.mapToParent(pos)
                x = x.parentWidget()
            menu_state["choice"] = None
            menu_state["invoker"] = (lambda c=child, p=p:
                                     open_context(c, p))
            menu_state["invoker"]()
            if not menu_state["items"]:
                state["result"] = "no context menu opened"
            return
        if do == "choose":
            if menu_state["invoker"] is None:
                raise RuntimeError("no context menu is open")
            menu_state["choice"] = cmd["text"]
            try:
                menu_state["invoker"]()
            finally:
                menu_state["choice"] = None
                menu_state["invoker"] = None
                menu_state["items"] = []
            return
        if do == "set":
            x = by_id(cmd["id"])
            v = cmd["value"]
            if isinstance(x, QComboBox):
                i = x.findText(str(v))
                if i < 0:
                    raise ValueError(f"{v!r} is not an entry")
                x.setCurrentIndex(i)
                x.activated.emit(i)
            elif isinstance(x, (QSpinBox, QDoubleSpinBox)):
                x.setValue(float(v) if isinstance(x, QDoubleSpinBox)
                           else int(v))
            elif isinstance(x, QCheckBox):
                if x.isChecked() != bool(v):
                    QTest.mouseClick(x, Qt.LeftButton)
            elif isinstance(x, QAbstractButton) and x.isCheckable():
                if x.isChecked() != bool(v):
                    x.click()
            else:
                raise TypeError("set works on combos, spins, checkboxes")
            return
        if do == "type":
            x = by_id(cmd["id"])
            x.setFocus()
            if isinstance(x, QLineEdit):
                x.setText(str(cmd["text"]))
                x.textEdited.emit(x.text())
            else:
                if hasattr(x, "clear"):
                    x.clear()
                QTest.keyClicks(x, str(cmd["text"]))
            if cmd.get("enter"):
                QTest.keyClick(x, Qt.Key_Return)
            return
        if do == "check":
            x = by_id(cmd["id"])
            _pos, it = item_pos(x, cmd["item"])
            on = cmd.get("on", True)
            st = Qt.Checked if on else Qt.Unchecked
            if isinstance(x, QTreeWidget):
                it.setCheckState(0, st)
            else:
                it.setCheckState(st)
            return
        if do == "menu":
            path = ">".join(p.strip() for p in cmd["path"].split(">"))
            act = menu_paths().get(path)
            if act is None:
                raise KeyError(f"no menu entry {path!r}; see 'controls'")
            if not act.isEnabled():
                raise RuntimeError(f"{cmd['path']!r} is disabled")
            act.trigger()
            return
        if do == "tab":
            name = cmd["name"]
            for tw in w.findChildren(QTabWidget):
                for i in range(tw.count()):
                    if tw.tabText(i).replace("&", "") == name and \
                            tw.isTabVisible(i):
                        tw.setCurrentIndex(i)
                        return
            raise KeyError(f"no visible tab {name!r}")
        if do == "read":
            state["result"] = text_of(by_id(cmd["id"]))[:20000]
            return
        raise ValueError(f"unknown command {do!r}")

    def poll():
        if state["phase"] == "settling":
            if busy() and time.time() < state["t0"] + SETTLE_MAX:
                state["idle_polls"] = 0
                return
            if time.time() < state["deadline"]:
                return
            # idle on two polls in a row: a job's done handler may
            # launch the next pass (an advisor, a re-render) in between
            state["idle_polls"] = state.get("idle_polls", 0) + 1
            if state["idle_polls"] < 2 and                     time.time() < state["t0"] + SETTLE_MAX:
                return
            state["idle_polls"] = 0
            respond()
            return
        cmds = sorted(wd.glob("cmd_*.json"),
                      key=lambda p: int(p.stem.split("_")[1]))
        if not cmds:
            return
        p = cmds[0]
        try:
            cmd = json.loads(p.read_text(encoding="utf-8"))
        except Exception:                         # noqa: BLE001
            return                                # still being written
        p.unlink()
        state.update(n=int(p.stem.split("_")[1]), t0=time.time(), cmd=cmd,
                     error=None, deadline=time.time() + 0.6,
                     phase="settling")

        def act():
            try:
                run(cmd)
            except Exception as exc:              # noqa: BLE001
                state["error"] = f"{type(exc).__name__}: {exc}"
                traceback.print_exc()
        QTimer.singleShot(0, act)

    # the watchdog: a GUI thread that stops polling is blocked, not busy
    # (a busy window still polls). faulthandler's own C thread dumps
    # every thread's stack to the log when the poll has not re-armed it
    # for STALL_DUMP seconds -- a Python watchdog thread cannot, since a
    # GUI thread blocked inside Qt may hold the GIL
    import faulthandler

    def poll_beat():
        faulthandler.dump_traceback_later(STALL_DUMP, repeat=False,
                                          file=sys.stderr)
        poll()

    timer = QTimer()
    timer.timeout.connect(poll_beat)
    timer.start(100)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cin, psf = FIXTURES[fixture]
        w.open_session(str(private_cin(REPO_ROOT / cin, wd)),
                       str(REPO_ROOT / psf))
    (wd / "ready").write_text("ok", encoding="utf-8")
    app.exec()


REPO_ROOT = Path(os.environ.get("CIN_REPO", Path(__file__).resolve().parents[2]))


def private_cin(cin: Path, wd: Path) -> Path:
    """A copy of the CIN and its sibling files (hints, symbols) in the
    host's own folder. The GUI autosaves its ticks beside the CIN and
    restores them at the next open, so hosts opened on the fixture
    itself restored each other's ticks instead of the default plan, and
    wrote into tests/fixtures."""
    import shutil

    stem = cin.name.split(".")[0]
    dst = wd / "cin"
    dst.mkdir(exist_ok=True)
    for f in cin.parent.glob(stem + ".*"):
        if f.is_file() and f.suffix != ".cistate":
            shutil.copy2(f, dst / f.name)
    return dst / cin.name

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
