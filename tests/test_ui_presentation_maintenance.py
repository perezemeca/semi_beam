"""Presentation changes preserve material IDs, metadata and resistant checks."""
import pytest
from PySide6.QtGui import QPalette, QColor
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest

from test_reliability_stage1_ui import ui, prepare_semi, export_capture
from test_transfer_capacity import configure_bitren, import_context
from test_editing_maintenance import show_table, edit_cell
from semi_beam.services.study_storage import load_study_file
from semi_beam.services.weight_traceability import TRACE_FIELDS


def test_verbose_blocks_stay_out_of_forms_after_solving(ui):
    app, window = ui
    tab = prepare_semi(window, real=True)
    window.show()
    tab.btn_solve.click()
    assert tab.get_cache() is not None
    for current in (window.tab_acoplado, window.tab_semi, window.tab_bitren, window.tab_reactions):
        window.tabs.setCurrentWidget(current)
        for box in current._all_boxes:
            box.set_collapsed(False)
        app.processEvents()
        assert all(box._btn.text() != "Notas" for box in current._all_boxes)
        assert not current.note_label.isVisible()
        assert not current.section_panel.lbl_longitudinal.isVisible()
    window.tabs.setCurrentWidget(tab)
    tab.btn_solve.click()
    app.processEvents()
    assert not tab.lbl_reaction_limits.isVisible()


def test_hidden_longitudinal_details_still_export_current_result(ui, monkeypatch, tmp_path):
    from test_longitudinal_check_ui import configure
    app, window = ui
    tab, panel = configure(window, force=100000.)
    window.show()
    for box in tab._all_boxes:
        box.set_collapsed(False)
    app.processEvents()
    result = panel.longitudinal_result()
    assert result.status == "No cumple longitudinalmente"
    assert not panel.lbl_longitudinal.isVisible()
    assert not tab.note_label.isVisible()
    captured = export_capture(window, tab, monkeypatch, tmp_path)
    assert captured["verification"]["longitudinal"] == result.to_dict()
    assert any("No cumple longitudinalmente" in p for p in captured["doc_paragraphs"])


@pytest.mark.parametrize("size,fy", [("1/2",355),("5/8",355),("3/4",345)])
def test_material_popup_and_selected_label_use_effective_yield(ui, size, fy):
    _, window = ui
    panel = window.tab_semi.section_panel
    before = panel.cmb_mat_top.currentData()
    panel.cmb_t_top.setCurrentIndex(panel.cmb_t_top.findData(size))
    panel.cmb_t_bot.setCurrentIndex(panel.cmb_t_bot.findData("1/2"))
    assert panel.cmb_mat_top.currentText() == f"F36 · fy {fy} MPa"
    assert panel.cmb_mat_bot.currentText() == "F36 · fy 355 MPa"
    assert panel.cmb_mat_top.itemText(panel.cmb_mat_top.findData("F36")) == panel.cmb_mat_top.currentText()
    assert panel.cmb_mat_top.currentData() == before == "F36"
    for combo in (panel.cmb_mat_top, panel.cmb_mat_bot, panel.cmb_mat_web, panel.cmb_mat_piso):
        assert combo.toolTip() == combo.currentText()
    assert panel.export_state()["material_top"] == "F36"
    assert panel.cmb_mat_web.itemText(panel.cmb_mat_web.findData("SAE1010")) == "SAE1010 · fy 180 MPa"
    # The catalogue's stored kgf/cm2 conversion is slightly above 355 MPa;
    # strict ceiling must not silently snap it back to the nominal grade.
    assert panel.cmb_mat_piso.itemText(panel.cmb_mat_piso.findData("F36")) == "F36 · fy 356 MPa"


def test_manual_metadata_hidden_but_roundtrips_and_exports(ui, monkeypatch, tmp_path):
    _, window = ui
    tab = configure_bitren(window)
    old = tab.export_state()
    old["design_context"] = dict(tare_source="Tara 8500 kg, dato previo", reference_geometry="Plano A",
        included_weights="Tara incluye grupo 3300 kg", net_limits="25500 menos 3300: 22200 kgf",
        hitch_maximum="2000", hitch_unit="Unidad primera", hitch_source="Ficha declarada A",
        hitch_condition="Vertical descendente")
    tab.import_state(old)
    show_table(window, tab, "Cálculo de equilibrio y posición de tándem")
    assert not any("Trazabilidad" in b._btn.text() for b in tab._all_boxes)
    for key in TRACE_FIELDS:
        assert tab.design_context_fields[key].isHidden()
    for key in ("hitch_maximum", "hitch_unit", "hitch_source", "hitch_condition"):
        assert key not in tab.design_context_fields
        assert tab.design_context()[key] == old["design_context"][key]
    assert tab.Rp2.isVisible()
    path = tmp_path / "copy_v5.sbeam"
    monkeypatch.setattr("semi_beam.ui.main_window.QFileDialog.getSaveFileName", lambda *a: (str(path), ""))
    window.btn_save_study.click()
    payload = load_study_file(path)
    assert payload["version"] == 5
    assert payload["tabs"]["bitren"]["design_context"] == old["design_context"]
    window._apply_study_state(payload)
    tab.btn_solve.click()
    before = tab.get_cache().points
    captured = export_capture(window, tab, monkeypatch, tmp_path)
    assert captured["caso"].transfer_check.ok is True
    for key in TRACE_FIELDS:
        assert any(old["design_context"][key] in line for line in captured["doc_paragraphs"])
    # Another study's independent maximum affects its check, not forces.
    import_context(tab, hitch_maximum="1000")
    tab.btn_solve.click()
    assert tab.get_cache().points == before
    assert tab.transfer_check(before).ok is False
    for other in (window.tab_acoplado, window.tab_semi):
        assert not any(key.startswith("hitch_") for key in other.design_context_fields)


def test_new_study_needs_no_tare_annotations(ui):
    _, window = ui
    tab = prepare_semi(window, real=True)
    assert all(not tab.design_context_fields[key].text() for key in TRACE_FIELDS)
    tab.btn_solve.click()
    assert tab.get_cache() is not None


def luminance(color):
    def linear(c):
        c /= 255
        return c / 12.92 if c <= .04045 else ((c + .055) / 1.055) ** 2.4
    return sum(w * linear(c) for w,c in zip((.2126,.7152,.0722),color.getRgb()[:3]))


def contrast(a,b):
    lo,hi = sorted((luminance(a),luminance(b)))
    return (hi+.05)/(lo+.05)


@pytest.mark.parametrize("dark", [False,True])
def test_editor_popup_and_readonly_colors_are_paired(ui, dark):
    from semi_beam.ui.main_window import FBDApp
    app, _fixture_window = ui
    original = app.palette()
    palette = QPalette(original)
    for role,color in ((QPalette.Window,"#1e1e1e" if dark else "#f3f3f3"),
                       (QPalette.Base,"#202020" if dark else "#ffffff"),
                       (QPalette.Button,"#303030" if dark else "#eeeeee"),
                       (QPalette.Text,"#ffffff" if dark else "#111111"),
                       (QPalette.WindowText,"#ffffff" if dark else "#111111"),
                       (QPalette.ButtonText,"#ffffff" if dark else "#111111"),
                       (QPalette.Highlight,"#285a9e"),(QPalette.HighlightedText,"#ffffff")):
        palette.setColor(role,QColor(color))
    app.setPalette(palette)
    # Construct under the chosen system palette, as on application startup.
    # Comparing an already styled widget with a different application's palette
    # does not measure the actual foreground/background pair of that widget.
    window = FBDApp()
    try:
        tab = prepare_semi(window)
        panel = tab.section_panel
        show_table(window,tab,"Verificación de sección a flexión")
        panel.refresh_results_from_context()
        editor = edit_cell(panel.tbl,0,panel.COL_HWEB)
        QTest.keyClicks(editor,"123,")
        QTest.qWait(200)
        assert contrast(editor.palette().color(QPalette.Text),editor.palette().color(QPalette.Base)) >= 4.5
        assert contrast(editor.palette().color(QPalette.HighlightedText),editor.palette().color(QPalette.Highlight)) >= 4.5
        readonly = panel.tbl.item(0,panel.COL_M)
        assert contrast(readonly.foreground().color(),readonly.background().color()) >= 4.5
        QTest.keyClick(editor,Qt.Key_Escape)
        combo = panel.cmb_mat_top
        combo.showPopup(); QTest.qWait(80)
        view = combo.view()
        assert contrast(view.palette().color(QPalette.Text),view.palette().color(QPalette.Base)) >= 4.5
        # Preserve the system selection pair (Qt's native default is 3.69:1),
        # rather than replacing it with a separate application colour theme.
        assert contrast(view.palette().color(QPalette.HighlightedText),view.palette().color(QPalette.Highlight)) >= 3
        assert view.textElideMode() == Qt.ElideNone
        assert view.minimumWidth() > max(combo.fontMetrics().horizontalAdvance(combo.itemText(i))
                                         for i in range(combo.count()))
        combo.hidePopup()
        box = next(b for b in tab._all_boxes if b._btn.text()=="Verificación de sección a flexión")
        assert contrast(box._btn.palette().color(QPalette.ButtonText),palette.color(QPalette.Window)) >= 4.5
    finally:
        window.close()
        window.deleteLater()
        app.setPalette(original)
