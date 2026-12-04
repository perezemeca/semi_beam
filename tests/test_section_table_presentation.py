"""Section-table presentation; numeric checks and study contracts stay intact."""
import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPalette
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QPushButton

from semi_beam.ui.numeric_delegate import TABLE_ERROR_BG, TABLE_READONLY_BG, table_color
from test_reliability_stage1_ui import ui, export_capture
from test_editing_maintenance import edit_cell, show_table
from test_material_thickness_diagnostic import configure, reference


def configure_mixed(panel, flange_fs):
    configure(panel, material="F36", thickness="3/4", material_web="F24")
    # Independent rectangular-section reference: two beams; kgf cm and cm4.
    inertia, c, _ = reference(.75 * 25.4, 1.)
    moment = (345. / .0980665) * inertia / c / flange_fs
    panel.set_moment_provider(lambda x: moment)
    panel._recompute_all()
    return moment


@pytest.mark.parametrize("flange_fs,expected_ok", [(2.56, False), (3.3, False)])
def test_fs_cell_uses_lowest_component_without_provenance_filter(ui, flange_fs, expected_ok):
    _, window = ui
    panel = window.tab_reactions.section_panel
    configure_mixed(panel, flange_fs)
    card = panel._collect_section_export_cards()[1]
    assert card["ok"] is expected_ok
    assert card["assessment"]["complete"]
    checks = card["component_checks"]
    wings = [c for c in checks if "ala " in c["component"]]
    assert all(c["verified_fs"] == pytest.approx(flange_fs, rel=2e-13) for c in wings)
    assert min(c["fs"] for c in checks) < flange_fs
    cell = panel.tbl.item(1, panel.COL_FS)
    if expected_ok is False:
        assert float(cell.text()) == pytest.approx(min(c["fs"] for c in checks), abs=.005)
        assert cell.background().color() == QColor(table_color(TABLE_ERROR_BG))
    for col in (panel.COL_JX, panel.COL_YBAR, panel.COL_CMAX, panel.COL_WCRIT,
                panel.COL_WREQ, panel.COL_SIGMAX, panel.COL_M):
        assert panel.tbl.item(1, col).background().color() == QColor(table_color(TABLE_READONLY_BG))
    assert not card["assessment"]["diagnostics"]
    assert all(not panel.tbl.item(1, col).toolTip() for col in range(panel.tbl.columnCount()))


def test_x_is_first_column_and_second_row_remains_its_station_after_edit_save_reopen(ui, monkeypatch, tmp_path):
    app, window = ui
    tab = window.tab_reactions
    tab.import_state({"mode_index": 0, "L": 8000., "x_a": 0., "x_b": 8000.,
        "loads": [{"type": "Puntual", "magnitude": "1000", "position": "4000", "length": ""}]})
    panel = tab.section_panel
    configure(panel, material="F36", thickness="3/4", material_web="F24")
    tab.recompute_now()
    assert panel.COL_X == 0
    assert panel.tbl.horizontalHeaderItem(0).text() == "x [mm]"
    assert panel.tbl.model().headerData(1, Qt.Vertical) in (2, "2")
    assert "Sección" not in [panel.tbl.horizontalHeaderItem(c).text() for c in range(panel.tbl.columnCount())]
    show_table(window, tab, "Verificación de sección a flexión")
    editor = edit_cell(panel.tbl, 1, panel.COL_X)
    QTest.keyClicks(editor, "3000")
    QTest.keyClick(editor, Qt.Key_Return)
    QTest.qWait(350)
    editor = edit_cell(panel.tbl, 1, panel.COL_HWEB)
    QTest.keyClicks(editor, "461")
    QTest.keyClick(editor, Qt.Key_Tab)
    QTest.qWait(350)
    tab.recompute_now()
    cards = panel._collect_section_export_cards()
    assert [float(c["x_mm"]) for c in cards] == [0., 3000., 8000.]
    assert cards[1]["h_web_mm"] == 461
    assert cards[0]["h_web_mm"] == cards[2]["h_web_mm"] == 450.
    assert cards[1]["moment_kgcm"] == pytest.approx(500 * 3000 / 10)
    headers, rows, _ = panel._collect_table_export_data()
    assert headers[0] == "x [mm]" and rows[1][0] == "3000"
    saved = panel.export_state()
    path = tmp_path / "stations.sbeam"
    monkeypatch.setattr("semi_beam.ui.main_window.QFileDialog.getSaveFileName", lambda *a: (str(path), ""))
    window.btn_save_study.click()
    panel.tbl.item(1, panel.COL_X).setText("2000")
    monkeypatch.setattr("semi_beam.ui.main_window.QFileDialog.getOpenFileName", lambda *a: (str(path), ""))
    window.btn_load_study.click()
    tab.recompute_now()
    assert panel.export_state() == saved
    assert panel._collect_section_export_cards()[1]["moment_kgcm"] == cards[1]["moment_kgcm"]


@pytest.mark.parametrize("tab_name", ["tab_acoplado", "tab_semi", "tab_bitren"])
@pytest.mark.parametrize("mode", ["Cargas reales", "Carga distribuida equivalente"])
def test_unit_solve_edit_solve_without_removed_commands(ui, tab_name, mode):
    _, window = ui
    tab = getattr(window, tab_name)
    window.tabs.setCurrentWidget(tab)
    tab.Lc.setValue(12000)
    tab.x_front_or_kp.setValue(0)
    tab.R_front_or_kp.setValue(15000)
    tab.Rt.setValue(22200)
    if tab.is_bitren:
        tab.Rp2.setValue(0)
        tab.x_rp2_rel.setValue(0)
    tab.cmb_load_mode.setCurrentText(mode)
    tab._add_load_row(load_type="Puntual")
    tab.tbl.item(0, tab.COL_MAG).setText("5000")
    tab.tbl.item(0, tab.COL_POS).setText("3000")
    assert not any(b.text() in ("Volver a entradas", "Reset") for b in tab.findChildren(QPushButton))
    assert not hasattr(tab, "reset_tab_inputs") and not hasattr(window, "_reset_tab")
    tab.btn_solve.click()
    assert tab.get_cache() is not None
    before = tab.export_state()
    show_table(window, tab, "Cargas")
    editor = edit_cell(tab.tbl, 0, tab.COL_MAG)
    QTest.keyClicks(editor, "6000")
    assert tab.get_cache() is None
    tab.btn_solve.click()  # Real connection commits the still-visible editor.
    assert tab.get_cache() is not None
    assert next(p.value_user for p in tab.get_cache().points if p.label == "P1") == 6000.
    after = tab.export_state()
    before["loads"][0]["magnitude"] = "6000"
    before["tbl_points"][0][2] = "6000"
    if mode == tab.LOAD_MODE_EQUIVALENT:
        # The explicit button requests a new suggestion, now persisted as the
        # working position. Independent force/moment balance of the new base.
        before["working_xt_mm"] = ((15000+22200-6000)*6000 + 6000*3000)/22200
    assert after == before


@pytest.mark.parametrize("flange_fs", [2.56, 3.3])
def test_simplified_cell_keeps_full_docx_assessment(ui, monkeypatch, tmp_path, flange_fs):
    _, window = ui
    tab = window.tab_reactions
    window.tabs.setCurrentWidget(tab)
    moment = configure_mixed(tab.section_panel, flange_fs)
    tab.import_state({"mode_index": 0, "L": 8000., "x_a": 0., "x_b": 8000.,
        "loads": [{"type": "Puntual", "magnitude": repr(moment/200), "position": "4000", "length": ""}]})
    tab.recompute_now()
    captured = export_capture(window, tab, monkeypatch, tmp_path)
    card = captured["verification"]["cards"][1]
    # DOCX retains its section identifiers without reading a removed UI column.
    assert captured["verification"]["headers"][:3] == ["Sección", "x [mm]", "h_viga [mm]"]
    report_row = captured["verification"]["data"][1]
    assert report_row[0] == "2"
    assert [float(v) for v in report_row[1:3]] == [4000., 450.]
    assert any(row[:3] == tuple(report_row[:3]) for row in captured["doc_rows"])
    assert card["assessment"]["complete"] is True
    assert card["ok"] is False
    text = "\n".join(captured["doc_paragraphs"] + [" ".join(r) for r in captured["doc_rows"]])
    assert "F24" in text and "indicativo" not in text
    conclusions = [p for p in captured["doc_paragraphs"] if p.startswith("Conclusión: la sección 2:")]
    assert len(conclusions) == 1
    assert "NO CUMPLE" in conclusions[0]
    assert "Gobierna: Viga principal - alma (F24)" in conclusions[0]


@pytest.mark.parametrize("dark", [False, True])
def test_selection_colour_remains_distinct_from_failure(ui, dark):
    app, _ = ui
    from semi_beam.ui.section_check_panel import SectionCheckPanel
    original = app.palette()
    palette = QPalette(original)
    for role, color in ((QPalette.Window, "#202020" if dark else "#f3f3f3"),
                        (QPalette.Base, "#202020" if dark else "#ffffff"),
                        (QPalette.Text, "#ffffff" if dark else "#111111"),
                        (QPalette.Highlight, "#743ea5"), (QPalette.HighlightedText, "#ffffff")):
        palette.setColor(role, QColor(color))
    app.setPalette(palette)
    panel = SectionCheckPanel()
    try:
        configure_mixed(panel, 2.56)
        panel.tbl.setCurrentCell(1, panel.COL_HWEB)
        assert panel.tbl.item(1, panel.COL_HWEB).isSelected()
        assert panel.tbl.palette().color(QPalette.Highlight) == palette.color(QPalette.Highlight)
        assert panel.tbl.item(1, panel.COL_FS).background().color() != palette.color(QPalette.Highlight)
        assert "palette(highlight)" in panel.tbl.styleSheet()
    finally:
        panel.close()
        panel.deleteLater()
        app.setPalette(original)
