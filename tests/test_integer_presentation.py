"""UI ceiling and integer edits must never quantize imported mechanical data."""
import math
from decimal import Decimal

import pytest
from PySide6.QtCore import Qt, QEvent
from PySide6.QtGui import QFocusEvent
from PySide6.QtTest import QTest, QSignalSpy
from PySide6.QtWidgets import QApplication, QTableWidget, QTableWidgetItem

from semi_beam.ui.number_presentation import ceil_text, integer_axes, reaction_notes_ui
from semi_beam.ui.numeric_delegate import FlexibleDoubleSpinBox, NullableFloatDelegate, read_numeric_cell
from semi_beam.ui.laboratory_tab import NumericField
from semi_beam.services.study_storage import save_study_file, load_study_file
from test_reliability_stage1_ui import ui, prepare_semi


@pytest.fixture
def app():
    return QApplication.instance() or QApplication([])


def paste(editor, text):
    QApplication.clipboard().setText(text)
    editor.selectAll()
    QTest.keyClick(editor, Qt.Key_V, Qt.ControlModifier)


def displayed(table, row, column):
    delegate = table.itemDelegateForColumn(column) or table.itemDelegate()
    return delegate.displayText(table.item(row, column).text(), table.locale())


@pytest.mark.parametrize('value,expected', [
    (12.01, '13'), (12.99, '13'), (12, '12'), (-12.7, '-12'),
    (-.2, '0'), (0, '0'), (math.nextafter(12., math.inf), '13'),
    (Decimal('12.000000000000000000000000001'), '13'),
    (float('inf'), 'inf'), (float('-inf'), '-inf'), (float('nan'), 'nan'), (None, '-'),
])
def test_ceiling_without_tolerance_or_invalid_coercion(value, expected):
    assert ceil_text(value) == expected


@pytest.mark.parametrize('value', [6.35, -12.7, -.2, 1e-10, 12.000000000000002])
def test_programmatic_spin_retains_exact_value_through_focus_and_enter(app, value):
    spin = FlexibleDoubleSpinBox()
    spin.setRange(-100, 100)
    spin.setDecimals(1)
    spin.setValue(value)
    changed = QSignalSpy(spin.valueChanged)
    edited = QSignalSpy(spin.inputEdited)
    assert spin.text() == str(math.ceil(value))
    assert spin.input_value() == value
    spin.focusInEvent(QFocusEvent(QEvent.FocusIn))
    spin.interpretText()
    QTest.keyClick(spin, Qt.Key_Return)
    spin.focusOutEvent(QFocusEvent(QEvent.FocusOut))
    assert spin.value() == value
    assert spin.input_value() == value
    assert changed.count() == edited.count() == 0
    assert spin.singleStep() == 1
    spin.deleteLater()


@pytest.mark.parametrize('token', ['6.35', '6,35', '-.2', 'bad', '1e3', '101'])
def test_spin_rejects_pasted_fraction_and_recovers_with_integer(app, token):
    spin = FlexibleDoubleSpinBox()
    spin.setRange(-100, 100)
    spin.setValue(6.35)
    paste(spin.lineEdit(), token)
    QTest.keyClick(spin, Qt.Key_Return)
    spin.focusOutEvent(QFocusEvent(QEvent.FocusOut))
    assert spin.value() == 6.35
    assert spin.input_value() is None
    assert spin.lineEdit().property('numericInputInvalid')
    paste(spin.lineEdit(), '8')
    QTest.keyClick(spin, Qt.Key_Return)
    assert spin.input_value() == spin.value() == 8
    spin.deleteLater()


def test_replacing_visible_ceiling_is_an_explicit_edit(app):
    spin = FlexibleDoubleSpinBox()
    spin.setValue(6.35)
    paste(spin.lineEdit(), '7')
    spin.interpretText()
    assert spin.value() == 7
    spin.setValue(6.35)
    spin.stepBy(1)
    assert spin.value() == 8


def test_fractional_bounds_keep_imported_value_without_inventing_valid_integer(app):
    spin = FlexibleDoubleSpinBox()
    spin.setRange(6.2, 6.5)
    spin.setValue(6.35)
    assert spin.text() == '7'
    spin.focusInEvent(QFocusEvent(QEvent.FocusIn))
    spin.focusOutEvent(QFocusEvent(QEvent.FocusOut))
    spin.stepBy(1)
    assert spin.value() == spin.input_value() == 6.35
    assert 'no admite valores enteros' in spin.lineEdit().toolTip()
    paste(spin.lineEdit(), '7')
    QTest.keyClick(spin, Qt.Key_Return)
    assert spin.input_value() is None
    assert spin.value() == 6.35


@pytest.mark.parametrize('target', ['spin', 'table'])
def test_save_cannot_reimport_rejected_fraction_as_valid_data(ui, target):
    _, window = ui
    tab = prepare_semi(window)
    if target == 'spin':
        paste(tab.Lc.lineEdit(), '12000.5')
        QTest.keyClick(tab.Lc, Qt.Key_Return)
    else:
        delegate = tab.tbl.itemDelegateForColumn(tab.COL_MAG)
        index = tab.tbl.model().index(0, tab.COL_MAG)
        editor = delegate.createEditor(tab.tbl, None, index)
        delegate.setEditorData(editor, index)
        paste(editor, '12000.5')
        delegate.setModelData(editor, tab.tbl.model(), index)
    with pytest.raises(ValueError, match='entero'):
        window._export_study_state()


def test_save_commits_explicit_integer_section_spin_without_focus_loss(ui):
    _, window = ui
    tab = prepare_semi(window)
    spin = tab.section_panel.n_min
    spin.setValue(2.9)
    paste(spin.lineEdit(), '4')
    saved = window._export_study_state()['tabs']['semirremolque']['section_panel']
    assert spin.value() == 4
    assert saved['fs_min'] == 4


def test_save_commits_reactions_spin_without_focus_loss(ui):
    _, window = ui
    tab = window.tab_reactions
    window.tabs.setCurrentWidget(tab)
    tab.L.setValue(12000.25)
    paste(tab.L.lineEdit(), '13000')
    saved = window._export_study_state()['tabs']['reacciones']
    assert tab.L.value() == saved['L'] == 13000


def test_table_focus_fraction_and_real_edit(app):
    table = QTableWidget(1, 1)
    table.setItem(0, 0, QTableWidgetItem('6.35'))
    delegate = NullableFloatDelegate(table, minv=0, maxv=100)
    table.setItemDelegateForColumn(0, delegate)
    index = table.model().index(0, 0)
    editor = delegate.createEditor(table, None, index)
    delegate.setEditorData(editor, index)
    changed = QSignalSpy(table.itemChanged)
    assert editor.text() == displayed(table, 0, 0) == '7'
    delegate.setModelData(editor, table.model(), index)
    assert read_numeric_cell(table, 0, 0) == 6.35
    assert changed.count() == 0
    paste(editor, '8.2')
    delegate.setModelData(editor, table.model(), index)
    assert read_numeric_cell(table, 0, 0) is None
    reopened = delegate.createEditor(table, None, index)
    delegate.setEditorData(reopened, index)
    assert reopened.text() == '8.2'
    assert reopened.property('numericInputInvalid')
    delegate.setModelData(reopened, table.model(), index)
    assert read_numeric_cell(table, 0, 0) is None
    paste(editor, '8')
    delegate.setModelData(editor, table.model(), index)
    assert read_numeric_cell(table, 0, 0) == 8
    table.deleteLater()


def test_laboratory_field_keeps_programmatic_fraction_and_rejects_edit(app):
    field = NumericField('Fuerza', 6.35, -100, 100, 'kgf')
    changed = QSignalSpy(field.changed)
    field.set_value(12.01)
    assert field.edit.text() == '13'
    assert changed.count() == 0
    paste(field.edit, '8.2')
    assert field._value == 12.01
    assert field.edit.property('numericInputInvalid')
    paste(field.edit, '8')
    QTest.keyClick(field.edit, Qt.Key_Return)
    assert field._value == 8
    assert changed.at(changed.count()-1) == [8.]
    field.deleteLater()


def test_real_open_save_preserves_fractional_study_and_solver(ui, tmp_path):
    _, window = ui
    tab = prepare_semi(window)
    state = window._export_study_state()
    unit = state['tabs']['semirremolque']
    unit['motor_inputs']['Lc'] = '13000.123456789'
    unit['loads'][0]['magnitude'] = '100.123456789'
    unit['section_panel']['rows'][0].update(x_mm='1000.123456789', h_web_mm='450.123456789')
    first, second = tmp_path/'before.sbeam', tmp_path/'after.sbeam'
    save_study_file(first, state)
    window._apply_study_state(load_study_file(first))
    before = tab.parse_inputs()
    tab.Lc.focusInEvent(QFocusEvent(QEvent.FocusIn))
    tab.Lc.focusOutEvent(QFocusEvent(QEvent.FocusOut))
    assert tab.Lc.text() == '13001'
    assert tab.Lc.value() == 13000.123456789
    assert displayed(tab.tbl, 0, tab.COL_MAG) == '101'
    assert tab.section_panel.cmb_espesor_chapon.currentData() == 6.35
    assert tab.section_panel.cmb_espesor_chapon.currentText() == '1/4" - 6.35 mm'
    window._solve_for_tab(tab, interactive=False)
    cache = tab.get_cache()
    save_study_file(second, window._export_study_state())
    saved = load_study_file(second)['tabs']['semirremolque']
    assert float(saved['motor_inputs']['Lc']) == 13000.123456789
    assert float(saved['loads'][0]['magnitude']) == 100.123456789
    assert saved['section_panel']['rows'][0]['h_web_mm'] == '450.123456789'
    assert saved['section_panel']['espesor_chapon'] == 6.35
    assert tab.parse_inputs() == before
    assert tab.get_cache() is cache


def test_commercial_fraction_is_identity_and_mm_have_two_decimals(app):
    from semi_beam.ui.section_check_panel import SectionCheckPanel
    panel = SectionCheckPanel()
    panel.cmb_t_top.setCurrentIndex(panel.cmb_t_top.findData('3/8'))
    panel.cmb_espesor_piso.setCurrentIndex(panel.cmb_espesor_piso.findData(3.175))
    assert panel.cmb_t_top.currentData() == '3/8'
    assert panel.cmb_t_top.currentText() == '3/8 - 9.52 mm'
    assert panel.cmb_espesor_piso.currentData() == 3.175
    assert panel.cmb_espesor_piso.currentText() == '1/8" - 3.18 mm'
    assert panel.export_state()['t_top_in'] == '3/8'
    assert panel.export_state()['espesor_piso'] == 3.175
    panel._timer.stop()
    panel.deleteLater()


def test_fs_below_one_keeps_two_decimals_and_stays_failed(app):
    from semi_beam.ui.section_check_panel import SectionCheckPanel
    from test_section_demand_precision import configure, reference, SIGMA_ADM
    panel = SectionCheckPanel()
    configure(panel)
    panel.n_min.setValue(1)
    inertia, c, _, _ = reference(450., 1.)
    moment = SIGMA_ADM*inertia/c/.82
    panel.set_moment_provider(lambda x: moment)
    panel.refresh_results_from_context()
    card = panel._collect_section_export_cards()[0]
    assert card['governing_component']['fs'] == pytest.approx(.82, rel=1e-13)
    assert displayed(panel.tbl, 0, panel.COL_FS) == '0.82'
    assert panel._row_flex_ok[0] is False
    assert card['ok'] is False
    panel._timer.stop()
    panel.deleteLater()


def test_axis_labels_do_not_change_geometry():
    from matplotlib.figure import Figure
    ax = Figure().subplots()
    line, = ax.plot([.2, 12.01], [-12.7, .82])
    integer_axes(ax)
    assert ax.xaxis.get_major_formatter()(12.01) == '13'
    assert ax.yaxis.get_major_formatter()(-12.7) == '-12'
    assert list(line.get_xdata()) == [.2, 12.01]
    assert list(line.get_ydata()) == [-12.7, .82]


def test_solver_warning_uses_raw_value_and_keeps_identifiers_and_original_notes():
    raw = -12.000001
    notes = [f'Advertencia: la reacción R_A resultó negativa ({raw:g} kg).',
             'Caso 12.7: dato ausente en archivo v2.1']
    original = list(notes)
    assert reaction_notes_ui(notes, {'R_A': raw}) == [
        'Advertencia: la reacción R_A resultó negativa (-12 kg).', notes[1]]
    assert notes == original


def test_rendering_does_not_change_governing_case_or_negative_reaction():
    from copy import deepcopy
    from matplotlib.figure import Figure
    from semi_beam.laboratory.compare import evaluate_cases, envelope_at
    from semi_beam.laboratory.study import initial_study
    from semi_beam.view.laboratory import draw_figure
    from semi_beam.engine.reaction_admissibility import evaluate_reactions

    study = initial_study()
    cases = study['cases'][:2]
    for case, force in zip(cases, [1000.1, 1000.2]):
        case['state'].update(L=10000, a=0, b=10000, mode='3',
                             points=[dict(x=5000.25, f=force)], udls=[])
    original = deepcopy(cases)
    rows = evaluate_cases(cases)
    before = envelope_at(rows, 'M', 5000.25)
    draw_figure(Figure(), rows, 10000, comparing=True)
    after = envelope_at(rows, 'M', 5000.25)
    assert before == after
    assert cases == original
    assert [row['id'] for row in after['upper']] == [cases[1]['id']]
    reaction = evaluate_reactions({'R': -.2}, {'R': 100}).supports[0]
    assert reaction.direction == 'downward'
    assert 'R=0 kgf' in reaction.description(fmt=ceil_text)
    assert 'incompatible' in reaction.description(fmt=ceil_text)
