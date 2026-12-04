"""Field semantics select presentation; numeric models retain full precision."""
from copy import deepcopy
from decimal import Decimal

import pytest
from PySide6.QtCore import Qt, QEvent
from PySide6.QtGui import QFocusEvent
from PySide6.QtTest import QTest, QSignalSpy
from PySide6.QtWidgets import QApplication, QTableWidget, QTableWidgetItem

from semi_beam.ui.number_presentation import fixed_text, ceil_text
from semi_beam.ui.numeric_delegate import (
    FlexibleDoubleSpinBox, SpinBoxDelegate, ensure_no_rejected_edits, read_numeric_cell,
)
from semi_beam.ui.section_check_panel import SectionCheckPanel
from semi_beam.services.study_storage import save_study_file, load_study_file
from test_integer_presentation import paste, displayed
from test_reliability_stage1_ui import ui, prepare_semi


@pytest.fixture
def app():
    return QApplication.instance() or QApplication([])


@pytest.mark.parametrize('value,text', [
    (.82, '0.82'), (1.236, '1.24'), (6.35, '6.35'), (6, '6.00'),
    (180, '180.00'), (1234.567, '1234.57'), (-12.736, '-12.74'),
    (Decimal('6.354'), '6.35'), ('6,354', '6.35'), (None, '-'),
    (float('inf'), 'inf'), (float('nan'), 'nan'), ('ERR', 'ERR'),
])
def test_nearest_fixed_two_decimals(value, text):
    assert fixed_text(value) == text


@pytest.mark.parametrize('value', [6.354, 1.236, .999, 180.001])
def test_decimal_spin_focus_and_programmatic_update_are_not_edits(app, value):
    spin = FlexibleDoubleSpinBox(input_decimals=2)
    spin.setRange(0, 1000)
    spin.setDecimals(2)
    spin.setValue(value)
    changed, edited = QSignalSpy(spin.valueChanged), QSignalSpy(spin.inputEdited)
    assert spin.text() == fixed_text(value)
    spin.focusInEvent(QFocusEvent(QEvent.FocusIn))
    spin.interpretText()
    QTest.keyClick(spin, Qt.Key_Return)
    spin.focusOutEvent(QFocusEvent(QEvent.FocusOut))
    assert spin.value() == spin.input_value() == value
    assert changed.count() == edited.count() == 0
    assert spin.singleStep() == .01


@pytest.mark.parametrize('token,value', [('6,35', 6.35), ('6.35', 6.35), ('6', 6.), ('1.23', 1.23)])
def test_decimal_spin_commits_and_passes_save_validation(app, token, value):
    parent = QTableWidget()
    spin = FlexibleDoubleSpinBox(parent, input_decimals=2)
    spin.setRange(1, 100)
    spin.setValue(6.354)
    paste(spin.lineEdit(), token)
    QTest.keyClick(spin, Qt.Key_Return)
    ensure_no_rejected_edits(parent)
    assert spin.value() == value
    assert not spin.lineEdit().property('numericInputInvalid')
    assert 'entero' not in spin.lineEdit().toolTip()
    assert spin.text() == fixed_text(value)


@pytest.mark.parametrize('token', ['6.354', '6,354', 'invalid', '1e1', '-1', '101'])
def test_decimal_spin_rejects_excess_precision_or_invalid_range(app, token):
    parent = QTableWidget()
    spin = FlexibleDoubleSpinBox(parent, input_decimals=2)
    spin.setRange(1, 100)
    spin.setValue(6.354)
    paste(spin.lineEdit(), token)
    QTest.keyClick(spin, Qt.Key_Return)
    spin.focusOutEvent(QFocusEvent(QEvent.FocusOut))
    assert spin.value() == 6.354
    assert spin.input_value() is None
    with pytest.raises(ValueError, match='hasta 2 decimales'):
        ensure_no_rejected_edits(parent)


def test_decimal_steps_and_explicit_retyping_adopt_only_confirmed_precision(app):
    spin = FlexibleDoubleSpinBox(input_decimals=2)
    spin.setValue(6.354)
    spin.stepUp()
    assert spin.value() == 6.36
    spin.stepDown()
    assert spin.value() == 6.35
    spin.setValue(6.354)
    paste(spin.lineEdit(), '6.35')
    spin.interpretText()
    assert spin.value() == 6.35


def test_decimal_delegate_retains_raw_value_and_rejects_third_decimal(app):
    table = QTableWidget(1, 1)
    table.setItem(0, 0, QTableWidgetItem('180.004'))
    delegate = SpinBoxDelegate(table, input_decimals=2, minv=0, maxv=5000)
    table.setItemDelegateForColumn(0, delegate)
    index = table.model().index(0, 0)
    editor = delegate.createEditor(table, None, index)
    delegate.setEditorData(editor, index)
    changed = QSignalSpy(table.itemChanged)
    assert editor.text() == '180.00'
    delegate.setModelData(editor, table.model(), index)
    assert read_numeric_cell(table, 0, 0) == 180.004
    assert changed.count() == 0
    for token in ('180,25', '180.25'):
        paste(editor, token)
        delegate.setModelData(editor, table.model(), index)
        assert read_numeric_cell(table, 0, 0) == 180.25
    paste(editor, '180.251')
    delegate.setModelData(editor, table.model(), index)
    assert read_numeric_cell(table, 0, 0) is None


def test_section_field_classification_and_preview_geometry(app):
    panel = SectionCheckPanel()
    try:
        for col, raw, text in (
            (panel.COL_X, '1200.2', '1201'), (panel.COL_HWEB, '180', '180.00'),
            (panel.COL_M, '-12.7', '-12'), (panel.COL_FS, '1.236', '1.24'),
            (panel.COL_JX, '1234.567', '1234.57'), (panel.COL_YBAR, '6', '6.00'),
            (panel.COL_CMAX, '6.354', '6.35'), (panel.COL_WCRIT, '1234.567', '1234.57'),
            (panel.COL_WREQ, '1234.567', '1234.57'), (panel.COL_SIGMAX, '1200.2', '1201'),
        ):
            delegate = panel.tbl.itemDelegateForIndex(panel.tbl.model().index(0, col))
            assert delegate.displayText(raw, panel.locale()) == text
        assert panel.n_min.input_decimals == panel.n_piso_width.input_decimals == 2
        assert panel.n_bastidor_lateral_altura.input_decimals == 2
        assert panel.n_chapon_length.input_decimals == 0
        combo = panel._tweb_widgets[0]
        assert panel.tbl.columnWidth(panel.COL_TWEB) >= max(
            combo.fontMetrics().horizontalAdvance(combo.itemText(i)) for i in range(combo.count())) + 40
        panel._web_count_widgets[0].setValue(2)
        assert panel._web_count_widgets[0].text() == '2'
        section = panel._make_base_section(180.004, .25)
        panel._draw_section_preview_on(panel.ax, section)
        assert any(t.get_text() == '180.00' for t in panel.ax.texts)
        assert panel.ax.patches[1].get_height() == 180.004
        assert panel.ax.xaxis.get_major_formatter()(123.456) == '123.46'
    finally:
        panel._timer.stop()
        panel.deleteLater()


def test_open_save_preserves_hidden_precision_and_commercial_edit(ui, tmp_path):
    _, window = ui
    tab = prepare_semi(window)
    state = window._export_study_state()
    section = state['tabs']['semirremolque']['section_panel']
    section.update(fs_min=1.2367, piso_width_mm=2430.354, bastidor_lateral_height_mm=150.354,
                   espesor_chapon=7.9375)
    section['rows'][0]['h_web_mm'] = '450.354'
    source, saved = tmp_path/'source.sbeam', tmp_path/'saved.sbeam'
    save_study_file(source, state)
    window._apply_study_state(load_study_file(source))
    panel = tab.section_panel
    assert panel.n_min.text() == '1.24'
    assert panel.cmb_espesor_chapon.currentText() == '5/16" - 7.94 mm'
    assert displayed(panel.tbl, 0, panel.COL_HWEB) == '450.35'
    for spin in (panel.n_min, panel.n_piso_width, panel.n_bastidor_lateral_altura):
        spin.focusInEvent(QFocusEvent(QEvent.FocusIn))
        spin.focusOutEvent(QFocusEvent(QEvent.FocusOut))
    window._solve_for_tab(tab, interactive=False)
    save_study_file(saved, window._export_study_state())
    restored = load_study_file(saved)['tabs']['semirremolque']['section_panel']
    for key in ('fs_min', 'piso_width_mm', 'bastidor_lateral_height_mm', 'espesor_chapon', 'rows'):
        assert restored[key] == section[key]
    # Thicknesses are commercial selectors in this checkout, not free text.
    panel.chk_chapon.setChecked(True)
    combo = panel.cmb_espesor_chapon
    combo.setCurrentIndex(1)
    QTest.keyClick(combo, Qt.Key_Home)
    assert combo.currentData() == 6.35
    assert combo.currentText() == '1/4" - 6.35 mm'
    paste(panel.n_min.lineEdit(), '1,23')
    QTest.keyClick(panel.n_min, Qt.Key_Return)
    window._solve_for_tab(tab, interactive=False)
    save_study_file(saved, window._export_study_state())
    window._apply_study_state(load_study_file(saved))
    assert panel.n_min.value() == 1.23
    assert panel.cmb_espesor_chapon.currentData() == 6.35


def test_fs_rounding_to_threshold_does_not_change_classification(app):
    from test_section_demand_precision import configure, reference, SIGMA_ADM
    panel = SectionCheckPanel()
    try:
        configure(panel)
        panel.n_min.setValue(1)
        inertia, c, _, _ = reference(450., 1.)
        panel.set_moment_provider(lambda x: SIGMA_ADM*inertia/c/.999)
        panel.refresh_results_from_context()
        card = panel._collect_section_export_cards()[0]
        assert card['governing_component']['fs'] == pytest.approx(.999, rel=1e-13)
        assert displayed(panel.tbl, 0, panel.COL_FS) == '1.00'
        assert panel._row_flex_ok[0] is False and card['ok'] is False
    finally:
        panel._timer.stop()
        panel.deleteLater()


def test_longitudinal_summary_separates_fs_positions_and_document_format():
    from semi_beam.sections.longitudinal_check import summary_lines
    data = dict(status='No cumple', complete=True, domain_mm=(0., 1200.2), fs_required=1.236,
                critical=dict(x_mm=600.2, side='izquierdo', component='alma', material='F24', fs=.999, utilization=1.001))
    original = deepcopy(data)
    ui_text = '\n'.join(summary_lines(data, fmt=ceil_text, fs_fmt=fixed_text))
    doc_text = '\n'.join(summary_lines(data))
    assert 'FS=1.00' in ui_text and 'FS exigido: 1.24' in ui_text
    assert 'x=601 mm' in ui_text and '[0, 1201]' in ui_text
    assert 'FS=0.999' in doc_text and 'FS exigido: 1.236' in doc_text
    assert data == original


def test_laboratory_comparison_fs_and_governing_case_use_raw_values(app):
    from semi_beam.ui.laboratory_verification import LaboratoryVerification
    from semi_beam.laboratory.verification import summarize
    verifier = LaboratoryVerification()
    try:
        results = []
        for case_id, fs in ((1, .999), (2, .998)):
            point = dict(check='Flexion', component='Alma', material='F24',
                         x_mm=600.2, side='izquierdo', moment_kgf_cm=1200.2,
                         shear_kgf=-12.7, fs=fs, required=1., utilization=1/fs)
            results.append(dict(id=case_id, name=f'Caso {case_id}', status='No cumple',
                                complete=True, ok=False, governing=(point,), diagnostics=()))
        original = deepcopy(results)
        before = summarize(results)
        verifier._finished(verifier._revision, results, {})
        assert verifier.table.item(0, 5).text() == '1.00 / 1.00'
        assert verifier.table.item(1, 5).text() == '1.00 / 1.00'
        assert verifier.table.item(0, 2).text() == '601 · izquierdo'
        assert verifier.table.item(0, 3).text() == '1201'
        assert verifier.table.item(0, 4).text() == '-12'
        assert 'No cumple' in verifier.summary.text()
        assert {p['case_id'] for p in before['governing']} == {2}
        assert summarize(results) == before
        assert results == original
    finally:
        verifier.shutdown()
        verifier.deleteLater()


def test_laboratory_save_accepts_decimal_fs_and_preserves_section_precision(app, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QFileDialog
    from semi_beam.ui.laboratory_tab import LaboratoryTab
    from semi_beam.laboratory.study import read_study
    from test_laboratory_verification import configured
    lab = LaboratoryTab()
    try:
        panel = lab.verification.editor
        configured(panel, end=12400)
        panel.tbl.item(0, panel.COL_HWEB).setText('450.354')
        paste(panel.n_min.lineEdit(), '1,23')
        target = tmp_path/'decimal.dcl.json'
        monkeypatch.setattr(QFileDialog, 'getSaveFileName', lambda *a, **k: (str(target), ''))
        lab.save_dialog()
        saved = read_study(target, [])
        section = saved['beam']['section']
        assert section['fs_min'] == 1.23
        assert section['rows'][0]['h_web_mm'] == '450.354'
        assert not panel.numeric_input_errors()
    finally:
        lab.shutdown()
        lab.results_widget.close()
        lab.deleteLater()
