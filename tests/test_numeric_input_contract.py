"""F09 manual-token contract; expected values are literal decimal references.

Clipboard events exercise real Qt editors, not synthesized textEdited signals.
Study tests use the unchanged storage service and an external pytest temp path.
"""
import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QFocusEvent
from PySide6.QtCore import QEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QTableWidget, QTableWidgetItem, QWidget, QVBoxLayout, QPushButton

from semi_beam.ui.number_parsing import normalize_decimal_text, try_parse_user_float, numeric_text
from semi_beam.ui.numeric_delegate import FlexibleDoubleSpinBox, NullableFloatDelegate, SpinBoxDelegate, read_numeric_cell
from semi_beam.ui.main_window import UnitTab
from semi_beam.ui.reactions_tab import SemiTrailerReactionsTab
from semi_beam.ui.section_check_panel import SectionCheckPanel
from semi_beam.services.study_storage import save_study_file, load_study_file
from test_reliability_stage1_ui import ui, prepare_semi


@pytest.fixture
def app():
    return QApplication.instance() or QApplication([])


def paste(editor, text):
    QApplication.clipboard().setText(text)
    editor.selectAll()
    QTest.keyClick(editor, Qt.Key_V, Qt.ControlModifier)


@pytest.mark.parametrize("text,expected", [
    ("  +12,5  ", 12.5), ("\t12.5\n", 12.5), ("0,0", 0),
    ("-0", 0), ("+.5", .5), ("12,", 12), ("1.000", 1), ("1,000", 1),
])
def test_valid_complete_tokens(text, expected):
    assert try_parse_user_float(text) == expected


@pytest.mark.parametrize("text", [
    "1.000,50", "1,000.50", "12..5", "50,,,", "1e3", "1e-10",
    "1 000", "1\t2", "1\n2", "12mm", "++1", "+-1", "1-", "NaN",
    "infinito", "Infinity", "9" * 400, "\N{MINUS SIGN}12", "1_000",
])
def test_invalid_token_is_never_repaired(text):
    assert try_parse_user_float(text) is None
    assert normalize_decimal_text(text) == text


@pytest.mark.parametrize("delegate_class", [NullableFloatDelegate, SpinBoxDelegate])
@pytest.mark.parametrize("text", ["1e3", "12..5", "-12", "10001", "-", "."])
def test_table_clipboard_retains_invalid_token_and_range(app, delegate_class, text):
    table = QTableWidget(1, 1)
    table.setItem(0, 0, QTableWidgetItem("25"))
    delegate = delegate_class(table, minv=0, maxv=10000)
    table.setItemDelegateForColumn(0, delegate)
    index = table.model().index(0, 0)
    editor = delegate.createEditor(table, None, index)
    delegate.setEditorData(editor, index)
    paste(editor, text)
    assert editor.text() == text
    assert editor.property("numericInputInvalid")
    delegate.setModelData(editor, table.model(), index)
    assert table.item(0, 0).text() == text
    assert read_numeric_cell(table, 0, 0) is None
    assert "sin separadores de miles" in table.item(0, 0).toolTip()
    table.deleteLater()


@pytest.mark.parametrize("text", ["1e3", "1.000,50", "-12", "10001", "", "-", "12.5", "12,5"])
def test_spin_clipboard_focus_return_and_steps_do_not_restore_old_number(app, text):
    spin = FlexibleDoubleSpinBox()
    spin.setRange(0, 10000)
    spin.setValue(25)
    paste(spin.lineEdit(), text)
    assert spin.input_value() is None
    spin.interpretText()
    QTest.keyClick(spin, Qt.Key_Return)
    spin.focusOutEvent(QFocusEvent(QEvent.FocusOut))
    spin.stepBy(1)
    assert spin.lineEdit().text() == text
    assert spin.input_value() is None
    assert spin.lineEdit().property("numericInputInvalid")
    paste(spin.lineEdit(), "12")
    spin.interpretText()
    assert spin.value() == 12
    assert not spin.lineEdit().property("numericInputInvalid")
    spin.deleteLater()


def test_signed_fields_zero_and_optional_cells(app):
    tab = UnitTab("F09")
    tab.Lc.setValue(12000)
    tab.tbl.setRowCount(0)
    tab._add_load_row(load_type="Momento")
    tab.tbl.item(0, tab.COL_MAG).setText("-12,5")
    tab.tbl.item(0, tab.COL_POS).setText("0")
    _, points, dists, moments, notes = tab.parse_inputs()
    assert not points and not dists and not notes
    assert moments[0].M_user_kgmm == -12.5
    assert moments[0].x_mm == 0
    assert tab.tbl.item(0, tab.COL_LEN).text() == ""  # Inactive length remains optional.
    tab.tbl.item(0, tab.COL_MAG).setText("0")
    assert tab.parse_inputs()[3][0].M_user_kgmm == 0
    tab.tbl.item(0, tab.COL_MAG).setText("")
    with pytest.raises(ValueError, match="fila 1"):
        tab.parse_inputs()
    tab.deleteLater()


def test_real_focus_change_to_button_keeps_invalid_spin_text(app):
    host = QWidget()
    layout = QVBoxLayout(host)
    spin = FlexibleDoubleSpinBox()
    spin.setRange(0, 10000)
    spin.setValue(25)
    button = QPushButton("Calcular")
    layout.addWidget(spin)
    layout.addWidget(button)
    observed = []
    button.clicked.connect(lambda: observed.append(spin.input_value()))
    host.show()
    spin.setFocus()
    app.processEvents()
    paste(spin.lineEdit(), "1e3")
    QTest.mouseClick(button, Qt.LeftButton)
    assert observed == [None]
    assert spin.lineEdit().text() == "1e3"
    host.close()
    host.deleteLater()


def test_widget_owned_suffix_and_signed_range(app):
    spin = FlexibleDoubleSpinBox()
    spin.setRange(-20, 20)
    spin.setSuffix(" mm")
    spin.setValue(5)
    paste(spin.lineEdit(), "-12")
    spin.interpretText()
    assert spin.value() == -12
    assert spin.input_value() == -12
    paste(spin.lineEdit(), "12kg")
    assert spin.input_value() is None
    spin.interpretText()
    assert "12kg" in spin.lineEdit().text()
    spin.deleteLater()


def test_section_optional_fields_and_empty_rows_remain_optional(app):
    panel = SectionCheckPanel()
    panel.n_piso_width.lineEdit().setText("bad")
    assert not panel.chk_piso.isChecked()
    assert panel.numeric_input_errors() == []
    panel.chk_piso.setChecked(True)
    assert any("Ancho piso" in error for error in panel.numeric_input_errors())
    panel.n_piso_width.setValue(2430)
    assert panel.numeric_input_errors() == []
    panel._timer.stop()
    panel.deleteLater()


def test_reactions_numeric_json_is_not_manual_exponent_text(app):
    tab = SemiTrailerReactionsTab()
    state = tab.export_state()
    state['loads'] = [{'type': 'Puntual', 'magnitude': 1e-10, 'position': 3000., 'length': ''}]
    tab.import_state(state)
    loads, errors, _ = tab._build_loads()
    assert errors == []
    assert loads[0].value_user == 1e-10
    assert tab.current_plot_state() is not None
    tab._timer.stop()
    tab.section_panel._timer.stop()
    tab.deleteLater()


@pytest.mark.parametrize("target", ["spin", "table"])
def test_invalid_input_blocks_solver_and_invalidates_previous_result(ui, monkeypatch, target):
    _, window = ui
    tab = prepare_semi(window)
    window._solve_for_tab(tab)
    assert tab.get_cache() is not None
    if target == "spin":
        paste(tab.Lc.lineEdit(), "1e3")
    else:
        index = tab.tbl.model().index(0, tab.COL_MAG)
        delegate = tab.tbl.itemDelegateForColumn(tab.COL_MAG)
        editor = delegate.createEditor(tab.tbl, None, index)
        paste(editor, "1e3")
        delegate.setModelData(editor, tab.tbl.model(), index)
        editor.deleteLater()
    import semi_beam.ui.main_window as mw
    calls = []
    monkeypatch.setattr(window, "_solve_final_equilibrium_with_axis_lift", lambda *a, **kw: calls.append((a, kw)))
    warnings = []
    monkeypatch.setattr(mw.QMessageBox, "warning", lambda *a: warnings.append(a[-1]))
    window._solve_for_tab(tab)
    assert calls == []
    assert warnings and "corrija" in warnings[0]
    assert tab.get_cache() is None and tab.get_diag() is None
    assert "Entrada inválida" in window.ax_fbd.texts[0].get_text()


def test_reactions_and_section_do_not_use_old_values(app):
    tab = SemiTrailerReactionsTab()
    tab.tbl.setRowCount(0)
    tab._add_load_row(load_type="Puntual")
    tab.tbl.item(0, tab.COL_MAG).setText("100")
    tab.tbl.item(0, tab.COL_POS).setText("3000")
    tab.recompute_now()
    assert tab.current_plot_state() is not None
    paste(tab.L.lineEdit(), "1e3")
    tab.recompute_now()
    assert tab.current_plot_state() is None
    assert "corrija L" in tab.note_label.text()
    panel = tab.section_panel
    panel.set_moment_provider(lambda x: 100000)
    panel.tbl.item(0, panel.COL_X).setText("1000")
    panel.tbl.item(0, panel.COL_HWEB).setText("450")
    panel._recompute_all()
    assert panel.tbl.item(0, panel.COL_FS).text()
    paste(panel.n_min.lineEdit(), "1e3")
    panel._recompute_all()
    assert panel.tbl.item(0, panel.COL_FS).text() == "ERR ENTRADA"
    assert panel.build_inertia_profile_mm4([1000]) is None
    panel.n_min.setValue(2.9)
    panel.tbl.item(0, panel.COL_HWEB).setText("450mm")
    panel._recompute_all()
    assert panel.tbl.item(0, panel.COL_FS).text() == "ERR ENTRADA"
    assert panel.build_inertia_profile_mm4([1000]) is None
    tab._timer.stop()
    panel._timer.stop()
    tab.deleteLater()


def test_numeric_json_values_and_valid_study_roundtrip(ui, tmp_path):
    _, window = ui
    tab = prepare_semi(window)
    state = window._export_study_state()
    # JSON numbers may legitimately use scientific representation. Manual text may not.
    state['tabs']['semirremolque']['loads'][0]['magnitude'] = 1e-10
    path = tmp_path / 'f09.sbeam'
    save_study_file(path, state)
    loaded = load_study_file(path)
    assert loaded == {**state, 'version': 5}
    tab.import_state(loaded['tabs']['semirremolque'])
    assert tab.parse_inputs()[1][0].value_user == 1e-10
    assert tab.tbl.item(0, tab.COL_MAG).text() == "0.0000000001"
    saved = tab.export_state()
    tab.import_state(saved)
    assert tab.export_state() == saved
    assert numeric_text(1e-10) == "0.0000000001"
    assert numeric_text("1e-10") == "1e-10"
    assert try_parse_user_float("1e-10") is None
