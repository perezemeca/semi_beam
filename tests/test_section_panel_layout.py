"""Presentation regressions for the shared section editor, without new calculations."""
import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QPalette, QColor
from PySide6.QtTest import QTest, QSignalSpy
from PySide6.QtWidgets import QApplication, QScrollArea, QLabel

from semi_beam.ui.section_check_panel import SectionCheckPanel


@pytest.fixture
def panel():
    app = QApplication.instance() or QApplication([])
    host = QScrollArea()
    host.setWidgetResizable(True)
    panel = SectionCheckPanel()
    host.setWidget(panel)
    yield app, host, panel
    host.close()
    host.deleteLater()
    app.processEvents()


def controls(panel):
    return [(panel.cmb_mat_top, panel.cmb_mat_bot), (panel.cmb_t_top, panel.cmb_t_bot),
            (panel.cmb_mat_web, panel.cmb_mat_piso), (panel.chk_piso, panel.chk_chapon),
            (panel.n_piso_width, panel.n_chapon_length),
            (panel.cmb_espesor_piso, panel.cmb_espesor_chapon),
            (panel.chk_bastidor_lateral, panel.chk_frame_reinforcement),
            (panel.n_bastidor_lateral_altura, panel.cmb_frame_reinforcement_thickness),
            (panel.n_min,)]


@pytest.mark.parametrize('width', [380, 900])
@pytest.mark.parametrize('dark', [False, True])
def test_two_columns_labels_preview_and_all_table_columns(panel, width, dark):
    app, host, editor = panel
    palette = QPalette(editor.palette())
    for role, color in ((QPalette.Window, '#202020' if dark else '#fafafa'),
                        (QPalette.WindowText, '#ffffff' if dark else '#111111')):
        palette.setColor(role, QColor(color))
    editor.setPalette(palette)
    before = editor.export_state()
    host.resize(width, 950)
    host.show()
    QTest.qWait(100)
    previous_bottom = -1
    for row in controls(editor):
        assert row[0].geometry().top() > previous_bottom
        if len(row) == 2:
            assert row[0].geometry().right() < row[1].geometry().left()
            assert abs(row[0].geometry().center().y() - row[1].geometry().center().y()) <= 1
        for widget in row:
            assert editor.rect().contains(widget.geometry())
            assert widget.isVisible()
        previous_bottom = max(w.geometry().bottom() for w in row)
    for label in editor.findChildren(QLabel):
        if label.buddy():
            assert label.geometry().bottom() < label.buddy().geometry().top()
            assert label.height() >= label.heightForWidth(label.width())
    assert editor.canvas.y() > previous_bottom
    assert editor.lbl_info.y() > editor.canvas.geometry().bottom()
    assert editor.tbl.y() > editor.lbl_info.geometry().bottom()
    assert editor.canvas.width() == editor.tbl.width() == editor.width()
    editor.canvas.draw()
    origin, x_unit, y_unit = editor.ax.transData.transform([(0, 0), (1, 0), (0, 1)])
    assert x_unit[0]-origin[0] == pytest.approx(y_unit[1]-origin[1])
    assert editor.tbl.columnCount() == 12
    assert all(not editor.tbl.isColumnHidden(c) for c in range(12))
    editor.tbl.scrollToItem(editor.tbl.item(0, editor.COL_SIGMAX))
    app.processEvents()
    assert editor.tbl.viewport().rect().intersects(editor.tbl.visualItemRect(editor.tbl.item(0, editor.COL_SIGMAX)))
    assert editor.export_state() == before


def test_keyboard_order_follows_rows_and_enabled_components(panel):
    app, host, editor = panel
    for checkbox in (editor.chk_piso, editor.chk_chapon, editor.chk_bastidor_lateral,
                     editor.chk_frame_reinforcement):
        checkbox.setChecked(True)
    host.resize(700, 1000)
    host.show()
    host.activateWindow()
    QTest.qWait(100)
    ordered = [w for row in controls(editor) for w in row] + [editor.tbl]
    ordered[0].setFocus()
    for previous, following in zip(ordered, ordered[1:]):
        assert app.focusWidget() is previous
        QTest.keyClick(previous, Qt.Key_Tab)
        assert app.focusWidget() is following
    for checkbox in (editor.chk_piso, editor.chk_chapon, editor.chk_bastidor_lateral):
        checkbox.setChecked(False)
    enabled = [widget for widget in ordered if widget.isEnabled()]
    enabled[0].setFocus()
    for previous, following in zip(enabled, enabled[1:]):
        QTest.keyClick(previous, Qt.Key_Tab)
        assert app.focusWidget() is following


def test_extra_height_goes_to_table_without_editing_state_or_emitting_inputs(panel):
    app, host, editor = panel
    host.resize(800, 1000)
    host.show()
    QTest.qWait(200)
    before = editor.export_state()
    old_height = editor.tbl.height()
    spy = QSignalSpy(editor.inertia_inputs_changed)
    host.resize(1000, 1250)
    QTest.qWait(100)
    assert editor.tbl.height() > old_height
    assert editor.export_state() == before
    assert spy.count() == 0
