"""The schematic's ink floor: zoomed far out, a stroke keeps a minimum
on-screen width -- the SVG page through a non-scaling-stroke copy,
the overlay items through pens re-set on a zoom change -- and zoomed
in, nothing changes (docs/schematic-zoom-legibility.md)."""
import os
import re

import pytest

pytest.importorskip("PySide6")
try:
    import PySide6.QtWidgets  # noqa: F401
except Exception as exc:                                  # pragma: no cover
    pytest.skip(f"PySide6.QtWidgets not loadable: {exc}",
                allow_module_level=True)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

#: one horizontal wire across a 100-unit page, 0.15 units wide, a
#: junction dot as compose emits it, and a device group with the id
#: the hit-test looks up
PAGE = ('<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100" '
        'viewBox="0 0 100 100">'
        '<rect x="0" y="0" width="100" height="100" fill="white" '
        'stroke="none"/>'
        '<circle cx="20.000" cy="20.000" r="0.53" fill="black"/>'
        '<g id="inst:M1" class="device">'
        '<path d="M 0 50 H 100" fill="none" stroke="#000000" '
        'stroke-width="0.15"/>'
        '<text x="10" y="40">M1</text></g></svg>')


@pytest.fixture(scope="module")
def qapp():
    import circuitinsight.gui.exprweb  # noqa: F401
    from PySide6.QtWidgets import QApplication
    yield QApplication.instance() or QApplication([])


def test_floor_layer_is_strokes_only_on_the_same_page():
    from circuitinsight.gui.benches.schematic import _svg_ink_floor

    out = _svg_ink_floor(PAGE, 1.5)
    # its own document on the page's root: same size and viewBox
    assert out.startswith(PAGE[:PAGE.index(">") + 1])
    assert 'id="inst:M1"' not in out               # hit-test ids stay
    assert out.count("vector-effect=\"non-scaling-stroke\"") == 1
    assert "<text" not in out                      # no doubled labels
    assert 'fill="white"' not in out               # never covers a fill
    assert re.findall(r'stroke-width="([^"]*)"', out) == ["1.5", "1.5"]
    assert _svg_ink_floor(PAGE, 0) is None         # 0 turns it off


def _wire_ink(view, scale):
    """Ink of the wire across one viewport column, in pixels of full
    black: a 1 px line reads 1.0 however antialiasing spreads it."""
    import numpy as np
    from PySide6.QtGui import QImage, QTransform

    view.setTransform(QTransform.fromScale(scale, scale))
    view.centerOn(50, 50)
    img = QImage(view.viewport().size(), QImage.Format_ARGB32)
    view.viewport().render(img)
    a = np.frombuffer(bytes(img.constBits()), np.uint8).reshape(
        img.height(), img.width(), 4)[:, :, 0].astype(float)
    return float(((255.0 - a) / 255.0)[:, img.width() // 2].sum())


def test_floor_keeps_a_far_out_wire_visible_and_a_near_one_unchanged(qapp):
    from PySide6.QtGui import QBrush, QColor

    from circuitinsight.gui.benches.schematic import SchematicView

    def view(floor):
        v = SchematicView()
        v.ink_floor_px = floor
        v.setBackgroundBrush(QBrush(QColor("#ffffff")))
        v.resize(300, 300)
        v.show()
        qapp.processEvents()
        v.load_svg(PAGE, {"M1": "device"})
        return v

    plain, floored = view(0.0), view(1.5)
    try:
        # far out: 0.15 units at 0.5 px/unit is 0.075 px nominal --
        # the bare page all but vanishes, the floored one holds 1.5 px
        far_plain = _wire_ink(plain, 0.5)
        far_floor = _wire_ink(floored, 0.5)
        assert far_plain < 0.5
        assert 1.3 < far_floor < 1.7
        assert floored._floor_item.isVisible()
        # near: 0.15 units at 20 px/unit is 3 px, wider than the
        # floor -- the layer is hidden, the page draws once, exactly
        # what the bare one does
        near_floor = _wire_ink(floored, 20.0)
        assert not floored._floor_item.isVisible()
        assert abs(near_floor - _wire_ink(plain, 20.0)) < 0.05
        # the crossover: the layer shows only while the line is
        # thinner than the floor (0.15 units x 10 px/unit = 1.5 px)
        _wire_ink(floored, 9.9)
        assert floored._floor_item.isVisible()
        _wire_ink(floored, 10.1)
        assert not floored._floor_item.isVisible()
        # the hit-test still finds the device through the unique id
        assert floored.bounds_of("M1") is not None
    finally:
        plain.close()
        floored.close()


def test_overlay_pens_follow_the_zoom(qapp):
    from PySide6.QtGui import QTransform

    from circuitinsight.gui.benches.schematic import SchematicView

    v = SchematicView()
    v.ink_floor_px = 1.5
    v.resize(300, 300)
    try:
        v.load_svg(PAGE, {"M1": "device"},
                   net_wires={"n1": [[(0.0, 50.0), (100.0, 50.0)]]})
        v.highlight_net("n1")
        v.highlight("M1")
        net, box = v._net_hl, v._hl
        # far out, through every zoom path: setTransform, scale, fit
        v.setTransform(QTransform.fromScale(0.1, 0.1))
        assert net.pen().widthF() == pytest.approx(15.0)    # 1.5 px
        assert box.pen().widthF() == pytest.approx(15.0)
        v.scale(100.0, 100.0)                               # 10 px/unit
        assert net.pen().widthF() == pytest.approx(1.0)     # nominal
        assert box.pen().widthF() == pytest.approx(0.6)
        v.fit()
        ppu = v.transform().m11()
        assert net.pen().widthF() == pytest.approx(max(1.0, 1.5 / ppu))
        # a re-highlight replaces the item; the dead one is dropped
        v.highlight_net("n1")
        v.scale(0.5, 0.5)
        assert v._net_hl in v._floored and net not in v._floored
    finally:
        v.close()


def _ink_near(view, x, y, half=6):
    """Ink in a box around a scene point, in pixels of full black."""
    import numpy as np
    from PySide6.QtCore import QPointF
    from PySide6.QtGui import QImage

    img = QImage(view.viewport().size(), QImage.Format_ARGB32)
    view.viewport().render(img)
    a = np.frombuffer(bytes(img.constBits()), np.uint8).reshape(
        img.height(), img.width(), 4)[:, :, 0].astype(float)
    p = view.mapFromScene(QPointF(x, y))
    box = a[p.y() - half:p.y() + half, p.x() - half:p.x() + half]
    return float(((255.0 - box) / 255.0).sum())


def test_junction_dot_keeps_a_floor_diameter(qapp):
    from PySide6.QtGui import QBrush, QColor, QTransform

    from circuitinsight.gui.benches.schematic import (INK_DOT_FLOOR_PX,
                                                      SchematicView)

    inks = {}
    for floor in (0.0, 1.5):
        v = SchematicView()
        v.ink_floor_px = floor
        v.setBackgroundBrush(QBrush(QColor("#ffffff")))
        v.resize(300, 300)
        v.show()
        qapp.processEvents()
        try:
            v.load_svg(PAGE, {"M1": "device"})
            v.setTransform(QTransform.fromScale(0.5, 0.5))
            v.centerOn(50, 50)
            inks[floor] = _ink_near(v, 20, 20)
        finally:
            v.close()
    # 1.06 units across at 0.5 px/unit: a 0.5 px speck bare; floored,
    # a disc of INK_DOT_FLOOR_PX: area pi d^2 / 4
    disc = 3.14159 * INK_DOT_FLOOR_PX ** 2 / 4
    assert inks[0.0] < 0.5
    assert 0.75 * disc < inks[1.5] < 1.3 * disc


def test_layer_rebuilds_for_a_new_pixel_ratio(qapp):
    from PySide6.QtCore import QEvent
    from PySide6.QtGui import QBrush, QColor

    from circuitinsight.gui.benches.schematic import SchematicView

    v = SchematicView()
    v.ink_floor_px = 1.5
    v.setBackgroundBrush(QBrush(QColor("#ffffff")))
    v.resize(300, 300)
    v.show()
    qapp.processEvents()
    try:
        v.load_svg(PAGE, {"M1": "device"})
        assert 1.3 < _wire_ink(v, 0.5) < 1.7
        first = v._floor_item
        # the window lands on a 2x screen: Qt sends the change event
        v.devicePixelRatioF = lambda: 2.0
        qapp.sendEvent(v, QEvent(QEvent.DevicePixelRatioChange))
        assert v._floor_dpr == 2.0 and v._floor_item is not first
        assert first.scene() is None             # the old one is gone
        # rendered into a 1x image, the 2x layer draws twice as wide
        assert 2.7 < _wire_ink(v, 0.5) < 3.3
    finally:
        v.close()


#: a library arrowhead (style-form, fill-only), a library plate in the
#: paper color, and a compose label (attribute-form fill)
ART = ('<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100" '
       'viewBox="0 0 100 100">'
       '<path d="M 20 20 l 1 0.4 l -1 0.4 z" '
       'style="fill:#000000;fill-opacity:1;stroke:none;'
       'stroke-width:0.0377952"/>'
       '<path d="M 60 60 h 2 v 2 h -2 z" style="fill:#ffffff;stroke:none"/>'
       '<path d="M 80 80 h 2 v 2 h -2 z" fill="#8a8a8a" stroke="none"/>'
       '</svg>')


def test_fill_only_artwork_is_outlined_in_its_own_ink():
    from circuitinsight.gui.benches.schematic import _svg_ink_floor

    out = _svg_ink_floor(ART, 1.5, 4.0, 3.0, paper="#ffffff")
    styles = re.findall(r'style="([^"]*)"', out)
    arrow = dict(p.split(":", 1) for p in styles[0].split(";"))
    assert arrow["stroke"] == "#000000"            # its own ink
    assert arrow["stroke-width"] == "3"
    assert arrow["fill"] == "none"                 # outline only
    # mitred corners keep the arrow pointed: a round join drew
    # every zoomed-out arrowhead as a rounded blob (field report)
    assert arrow["stroke-linejoin"] == "miter"
    assert float(arrow["stroke-miterlimit"]) >= 4
    plate = dict(p.split(":", 1) for p in styles[1].split(";"))
    assert plate["stroke"] == "none"               # paper: not ink
    # compose's attribute-form label stays a label: no outline
    assert out.count('stroke="none"') == 1
    # on the dark paper the same white plate IS ink and gets a line
    dark = _svg_ink_floor(ART, 1.5, 4.0, 3.0, paper="#000000")
    assert re.findall(r'style="([^"]*)"', dark)[1].count("stroke:#ffffff")
    # fill_px 0 leaves the artwork alone
    off = _svg_ink_floor(ART, 1.5, 4.0, 0.0)
    assert "stroke:#000000" not in off


def test_arrowhead_keeps_a_blob_far_out(qapp):
    from PySide6.QtGui import QBrush, QColor, QTransform

    from circuitinsight.gui.benches.schematic import (INK_FILL_FLOOR_PX,
                                                      SchematicView)

    inks = {}
    for floor in (0.0, 1.5):
        v = SchematicView()
        v.ink_floor_px = floor
        v.setBackgroundBrush(QBrush(QColor("#ffffff")))
        v.resize(300, 300)
        v.show()
        qapp.processEvents()
        try:
            v.load_svg(ART, {})
            v.setTransform(QTransform.fromScale(0.5, 0.5))
            v.centerOn(50, 50)
            inks[floor] = _ink_near(v, 20.5, 20.4)
        finally:
            v.close()
    # a 1 x 0.8 unit triangle at 0.5 px/unit: 0.1 px of ink bare;
    # outlined 3 px wide it covers at least a 3 px disc's worth
    blob = 3.14159 * INK_FILL_FLOOR_PX ** 2 / 4
    assert inks[0.0] < 0.5
    assert inks[1.5] > 0.75 * blob
