"""F14: independent declared limit; forces/search remain the original solution."""
import pytest
from semi_beam.services.transfer_check import evaluate_transfer
from semi_beam.services.study_storage import save_study_file, load_study_file
from test_reliability_stage1_ui import ui, export_capture


@pytest.mark.parametrize("demand,maximum,ok", [
    (0, None, None), (2000, None, None), (0, 0, True), (1, 0, False),
    (1999.999999, 2000, True), (2000, 2000, True), (2000.000001, 2000, False),
    (float("nan"), 2000, None), (2000, float("inf"), None), (-1, 2000, None), (1, -1, None),
])
def test_transfer_limits_without_force_changes(demand, maximum, ok):
    result = evaluate_transfer(demand, maximum, unit="Bitren 1, enganche A", source="Ficha A rev 1 p2",
                              condition="Carga vertical descendente, montaje A")
    assert result.ok is ok
    assert result.maximum_kgf == maximum
    if demand == 0:
        assert "Transferencia nula" in result.status


def test_excess_remains_visible_without_source():
    assert evaluate_transfer(2001, 2000).ok is False
    assert evaluate_transfer(2000, 2000).ok is None


def configure_bitren(window):
    tab = window.tab_bitren
    window.tabs.setCurrentWidget(tab)
    tab.Lc.setValue(12000)
    tab.x_front_or_kp.setValue(1500)
    tab.R_front_or_kp.setValue(10000)
    tab.Rt.setValue(20000)
    tab.x_rp2_rel.setValue(1000)
    tab.Rp2.setValue(2000)
    tab.cmb_load_mode.setCurrentText("Cargas reales")
    tab._set_load_rows([dict(type="Puntual", magnitude="6000", position="7000", length=""),
                        dict(type="Puntual", magnitude="4000", position="9000", length="")])
    for row,x in enumerate((0,16000)):
        tab.section_panel.tbl.item(row,tab.section_panel.COL_X).setText(str(x))
        tab.section_panel.tbl.item(row,tab.section_panel.COL_HWEB).setText("450")
    return tab


def import_context(tab, **values):
    """Coupling metadata now comes from saved studies, not editable widgets."""
    state = tab.export_state()
    state["design_context"].update(values)
    tab.import_state(state)


def test_ui_docx_import_and_roundtrip_preserve_transfer_once(ui, monkeypatch, tmp_path):
    _, window = ui
    tab = configure_bitren(window)
    tab.btn_solve.click()
    baseline = tab.get_cache()
    import_context(tab, hitch_unit="Primera unidad, enganche ensayo A", hitch_source="Ficha de ensayo A p2",
                   hitch_condition="Vertical descendente, montaje definido A")
    # Each export is immediate after importing, from its own validated snapshot.
    for maximum,expected in (("2500",True),("2000",True),("1000",False),("",None)):
        import_context(tab, hitch_maximum=maximum)
        assert tab.get_cache() is None
        exported = export_capture(window,tab,monkeypatch,tmp_path)
        check = exported["caso"].transfer_check
        assert check.ok is expected
        assert check.demand_kgf == 2000
        assert any(check.status in p for p in exported["doc_paragraphs"])
        tab.btn_solve.click()
        assert check.status in tab.note_label.text()
        current = tab.get_cache()
        assert current.points == baseline.points and current.dists == baseline.dists
        assert sum(p.label=="Rp2" for p in current.points)==1
        assert {s.label for s in current.admissibility.supports}=={"Rp1","Rt"}
    import_context(tab, hitch_maximum="2000")
    path=tmp_path/"independent_limit.sbeam"
    save_study_file(path,window._export_study_state())
    payload=load_study_file(path)
    assert payload["version"]==5  # Includes position and integer web counts.
    window._apply_study_state(payload)
    tab.btn_solve.click()
    assert tab.transfer_check(tab.get_cache().points).ok is True
    # v1/v2 studies lack metadata; do not inherit fields from the last study.
    old=tab.export_state();old.pop("design_context")
    tab.import_state(old)
    assert not any(tab.design_context().values())
    tab.btn_solve.click()
    assert tab.transfer_check(tab.get_cache().points).ok is None
    import_context(tab, hitch_source="Dato de otro estudio")
    tab.import_state(None)
    assert not any(tab.design_context().values())
    assert tab.get_cache() is None


def test_export_freezes_transfer_and_inventory_before_dialog(ui, monkeypatch, tmp_path):
    _, window = ui
    tab = configure_bitren(window)
    original = dict(hitch_maximum="2500", hitch_unit="Enganche A", hitch_source="Ficha A",
                    hitch_condition="Vertical descendente", tare_source="Tara original declarada")
    import_context(tab, **original)
    tab.btn_solve.click()

    def edit_during_dialog():
        import_context(tab, hitch_maximum="1000", tare_source="Tara de revisión posterior")
        assert tab.get_cache() is None

    exported = export_capture(window, tab, monkeypatch, tmp_path, during_save=edit_during_dialog)
    check = exported["caso"].transfer_check
    assert check.maximum_kgf == 2500 and check.ok is True
    text = "\n".join(exported["doc_paragraphs"])
    assert check.status in text
    assert "Tara original declarada" in text
    assert "Tara de revisión posterior" not in text
    tab.btn_solve.click()
    assert tab.transfer_check(tab.get_cache().points).ok is False
    assert "Tara de revisión posterior" in tab.note_label.text()


@pytest.mark.parametrize("bad", ["1e3", "-1", "NaN", "1.000,50"])
def test_invalid_limit_withdraws_diagnosis_and_blocks_export(ui, monkeypatch, tmp_path, bad):
    _,window=ui;tab=configure_bitren(window);tab.btn_solve.click()
    import_context(tab, hitch_maximum=bad)
    assert tab.get_cache() is None
    assert any("Máximo vertical" in e for e in tab._validate_required_inputs())
    calls=[]
    monkeypatch.setattr("semi_beam.ui.main_window.QMessageBox.warning",lambda *a:calls.append(a))
    monkeypatch.setattr("semi_beam.ui.main_window.QFileDialog.getSaveFileName",lambda *a:pytest.fail("invalid export"))
    window._export_memoria_docx()
    assert calls and "Máximo vertical" in str(calls)
    import_context(tab, hitch_maximum="2500")
    tab.btn_solve.click()
    assert tab.get_cache() is not None


@pytest.mark.parametrize("mode", ["Cargas reales", "Carga distribuida equivalente"])
def test_bitren_form_keeps_rp2_buttons_then_position_and_exports_without_maximum(ui, monkeypatch, tmp_path, mode):
    from PySide6.QtWidgets import QFormLayout, QLabel, QLineEdit
    app, window = ui
    tab = configure_bitren(window)
    tab.cmb_load_mode.setCurrentText(mode)
    window.show()
    for box in tab._all_boxes:
        box.set_collapsed(False)
    app.processEvents()
    form = tab.Rp2.parentWidget().layout()
    x_row, _ = form.getWidgetPosition(tab.x_rp2_rel)
    rp2_row, _ = form.getWidgetPosition(tab.Rp2)
    assert rp2_row == x_row + 1
    assert form.rowCount() == rp2_row + 3
    buttons = form.itemAt(rp2_row + 1, QFormLayout.SpanningRole).layout()
    assert buttons.count() == 2  # Solve button and the existing stretch.
    assert buttons.itemAt(0).widget() is tab.btn_solve
    assert buttons.itemAt(1).spacerItem() is not None
    assert form.itemAt(rp2_row + 2, QFormLayout.SpanningRole).widget() is tab.tandem_position
    assert tab.Rp2.isVisible() and tab.btn_solve.isVisible()
    for label in tab.findChildren(QLabel):
        assert not any(phrase in label.text() for phrase in (
            "Máximo vertical del enganche", "Unidad y modelo/identificación",
            "Fuente del máximo", "Condición de aplicación del máximo"))
    assert not any(e.placeholderText() == "Sin especificar" for e in tab.findChildren(QLineEdit))
    assert tab.design_context()["hitch_maximum"] == ""
    tab.btn_solve.click()
    assert tab.get_cache() is not None
    check = tab.transfer_check(tab.get_cache().points)
    assert check.maximum_kgf is None and check.ok is None
    exported = export_capture(window, tab, monkeypatch, tmp_path)
    assert exported["caso"].transfer_check == check
    assert any(check.status in p for p in exported["doc_paragraphs"])


@pytest.mark.parametrize("mode", ["Cargas reales", "Carga distribuida equivalente"])
@pytest.mark.parametrize("maximum,expected", [("", None), ("0", False), ("2500", True)])
def test_hidden_coupling_data_survives_open_save_reopen_and_docx(ui, monkeypatch, tmp_path, mode, maximum, expected):
    _, window = ui
    tab = configure_bitren(window)
    tab.cmb_load_mode.setCurrentText(mode)
    context = dict(tab.design_context(), hitch_maximum=maximum,
        hitch_unit="Unidad previa A", hitch_source="Ficha previa A, página 2",
        hitch_condition="Montaje anterior definido")
    state = window._export_study_state()
    state["tabs"]["bitren"]["design_context"] = context
    # Build an actual v3 fixture, before per-row integer web counts existed.
    for saved_tab in state["tabs"].values():
        for row in saved_tab.get("section_panel", {}).get("rows", []):
            row.pop("web_count", None)
    original, copy = tmp_path / "previous_v3.sbeam", tmp_path / "copy_v5.sbeam"
    save_study_file(original, state)
    assert load_study_file(original)["version"] == 3
    original_bytes = original.read_bytes()
    monkeypatch.setattr("semi_beam.ui.main_window.QFileDialog.getOpenFileName", lambda *a: (str(original), ""))
    window.btn_load_study.click()
    assert tab.design_context() == context
    tab.btn_solve.click()
    before = tab.get_cache().points
    monkeypatch.setattr("semi_beam.ui.main_window.QFileDialog.getSaveFileName", lambda *a: (str(copy), ""))
    window.btn_save_study.click()
    payload = load_study_file(copy)
    assert payload["version"] == 5
    assert payload["tabs"]["bitren"]["design_context"] == context
    # The manual Reset command was removed. Loading an absent tab still clears
    # inherited metadata; opening the saved study restores its original values.
    tab.import_state(None)
    assert tab.design_context()["hitch_maximum"] == ""
    monkeypatch.setattr("semi_beam.ui.main_window.QFileDialog.getOpenFileName", lambda *a: (str(copy), ""))
    window.btn_load_study.click()
    tab.btn_solve.click()
    assert tab.design_context() == context
    assert tab.get_cache().points == before
    check = tab.transfer_check(before)
    assert check.maximum_kgf == (None if maximum == "" else float(maximum))
    assert check.ok is expected
    exported = export_capture(window, tab, monkeypatch, tmp_path)
    assert exported["caso"].transfer_check == check
    assert any(check.status in p for p in exported["doc_paragraphs"])
    assert original.read_bytes() == original_bytes
