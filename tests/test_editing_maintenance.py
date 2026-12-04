"""Keyboard regressions for editing while the existing refresh timers run."""
import pytest
from PySide6.QtCore import Qt, QElapsedTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLineEdit

from test_reliability_stage1_ui import ui, prepare_semi


def show_table(window, tab, title):
    window.tabs.setCurrentWidget(tab)
    for box in tab._all_boxes:
        box.set_collapsed(box._btn.text() != title)
    window.show()
    window.activateWindow()
    QTest.qWait(220)


def edit_cell(table, row, col):
    table.setCurrentCell(row, col)
    table.scrollToItem(table.item(row, col))
    table.setFocus()
    QTest.keyClick(table, Qt.Key_F2)
    editor = QApplication.focusWidget()
    assert isinstance(editor, QLineEdit)
    QTest.keyClick(editor, Qt.Key_A, Qt.ControlModifier)
    return editor


@pytest.mark.parametrize("route", ["section", "unit_load", "reactions_load"])
@pytest.mark.parametrize("confirm", ["enter", "tab", "click"])
def test_keyboard_value_survives_pause_refresh_and_confirmation(ui, route, confirm):
    _, window = ui
    tab = prepare_semi(window)
    if route == "section":
        table, col = tab.section_panel.tbl, tab.section_panel.COL_HWEB
        title = "Verificación de sección a flexión"
    elif route == "unit_load":
        table, col = tab.tbl, tab.COL_MAG
        title = "Cargas"
    else:
        tab = window.tab_reactions
        table, col = tab.tbl, tab.COL_MAG
        table.item(0, col).setText("500")
        title = "Cargas"
    show_table(window, tab, title)
    editor = edit_cell(table, 0, col)
    QTest.keyClicks(editor, "123")
    position = editor.cursorPosition()
    QTest.qWait(350)
    assert QApplication.focusWidget() is editor
    assert editor.text() == "123"
    assert editor.cursorPosition() == position
    QTest.keyClicks(editor, "5")
    if confirm == "click":
        other = table.visualItemRect(table.item(0, col + 1)).center()
        QTest.mouseClick(table.viewport(), Qt.LeftButton, pos=other)
    else:
        QTest.keyClick(editor, Qt.Key_Return if confirm == "enter" else Qt.Key_Tab)
    QTest.qWait(350)
    assert table.item(0, col).text() == "1235"


@pytest.mark.parametrize("route", ["section", "unit_load", "reactions_load"])
def test_metadata_refresh_preserves_cursor_and_escape(ui, route):
    _, window = ui
    tab = prepare_semi(window)
    title = "Cargas"
    if route == "section":
        table, col = tab.section_panel.tbl, tab.section_panel.COL_HWEB
        title = "Verificación de sección a flexión"
    else:
        if route == "reactions_load":
            tab = window.tab_reactions
        table, col = tab.tbl, tab.COL_MAG
    show_table(window, tab, title)
    original = table.item(0, col).text()
    editor = edit_cell(table, 0, col)
    QTest.keyClicks(editor, "123,")
    QTest.keyClick(editor, Qt.Key_Left)
    # Real model notification on the active index, as styling/diagnostics do.
    table.item(0, col).setToolTip("Refresco de diagnóstico")
    QTest.qWait(350)
    assert editor.text() == "123," and editor.cursorPosition() == 3
    assert (table.currentRow(), table.currentColumn()) == (0, col)
    QTest.keyClick(editor, Qt.Key_End)
    QTest.keyClicks(editor, "75")
    QTest.keyClick(editor, Qt.Key_Escape)
    QTest.qWait(250)
    assert table.item(0, col).text() == original


@pytest.mark.parametrize("route", ["section", "unit_load", "reactions_load"])
def test_confirmation_publishes_numeric_value_once(ui, route):
    _, window = ui
    tab = prepare_semi(window)
    if route == "section":
        table, col, title = tab.section_panel.tbl, tab.section_panel.COL_HWEB, "Verificación de sección a flexión"
    else:
        if route == "reactions_load":
            tab = window.tab_reactions
        table, col, title = tab.tbl, tab.COL_MAG, "Cargas"
    show_table(window, tab, title)
    writes = []
    table.itemChanged.connect(lambda item: writes.append(item.text())
        if item.row() == 0 and item.column() == col else None)
    editor = edit_cell(table, 0, col)
    QTest.keyClicks(editor, "1235")
    assert writes == []
    QTest.keyClick(editor, Qt.Key_Return)
    QTest.qWait(350)
    assert writes == ["1235"]


@pytest.mark.parametrize("token", ["1234", "1234,5", "1e3"])
def test_direct_resolve_uses_open_editor_or_rejects_it(ui, monkeypatch, token):
    _, window = ui
    tab = prepare_semi(window, real=True)
    tab.btn_solve.click()
    assert tab.get_cache() is not None
    show_table(window, tab, "Cargas")
    editor = edit_cell(tab.tbl, 0, tab.COL_MAG)
    QTest.keyClicks(editor, token)
    assert tab.get_cache() is None  # Before the redraw timer and focus loss.
    messages = []
    monkeypatch.setattr("semi_beam.ui.main_window.QMessageBox.warning", lambda *a: messages.append(a))
    # The button's real connection also works if invoked without changing focus.
    tab.btn_solve.click()
    if token != "1234":
        assert messages and tab.get_cache() is None
        assert tab.tbl.item(0, tab.COL_MAG).text() == token
    else:
        assert not messages
        assert next(p.value_user for p in tab.get_cache().points if p.label == "P1") == 1234


@pytest.mark.parametrize("route", ["section", "unit_load", "reactions_load"])
def test_keyboard_edit_saved_and_reopened_from_buttons(ui, monkeypatch, tmp_path, route):
    _, window = ui
    tab = prepare_semi(window, real=True)
    if route == "section":
        table, col, title, expected = tab.section_panel.tbl, tab.section_panel.COL_HWEB, "Verificación de sección a flexión", "457"
    else:
        if route == "reactions_load":
            tab = window.tab_reactions
        table, col, title, expected = tab.tbl, tab.COL_MAG, "Cargas", "457"
    show_table(window, tab, title)
    editor = edit_cell(table, 0, col)
    QTest.keyClicks(editor, expected.replace(".", ","))
    path = tmp_path / "keyboard.sbeam"
    monkeypatch.setattr("semi_beam.ui.main_window.QFileDialog.getSaveFileName", lambda *a: (str(path), ""))
    monkeypatch.setattr("semi_beam.ui.main_window.QFileDialog.getOpenFileName", lambda *a: (str(path), ""))
    window.btn_save_study.click()
    assert path.exists()
    table.item(0, col).setText("1")
    window.btn_load_study.click()
    assert table.item(0, col).text() == expected
    if route == "reactions_load":
        tab.recompute_now()
    else:
        tab.btn_solve.click()
    assert table.item(0, col).text() == expected


@pytest.mark.parametrize("route", ["section", "reactions_load"])
def test_keyboard_input_withdraws_summary_until_valid_confirmation(ui, route):
    from test_longitudinal_check_ui import configure
    _, window = ui
    tab, panel = configure(window, force=1000.)
    assert panel.longitudinal_result().status == "Cumple longitudinalmente"

    table, col, title = (panel.tbl, panel.COL_HWEB, "Verificación de sección a flexión") if route == "section" else (
        tab.tbl, tab.COL_MAG, "Cargas")
    show_table(window, tab, title)
    editor = edit_cell(table, 0, col)
    QTest.keyClicks(editor, "1e3")
    assert panel.longitudinal_result() is None
    QTest.qWait(350)
    assert panel.longitudinal_result() is None
    assert editor.text() == "1e3"
    QTest.keyClick(editor, Qt.Key_Return)
    QTest.qWait(350)
    assert table.item(0, col).text() == "1e3"
    result = panel.longitudinal_result()
    assert result is None or result.status != "Cumple longitudinalmente"
    editor = edit_cell(table, 0, col)
    QTest.keyClicks(editor, "450" if route == "section" else "1000")
    QTest.keyClick(editor, Qt.Key_Return)
    QTest.qWait(350)
    assert panel.longitudinal_result().status == "Cumple longitudinalmente"


@pytest.mark.parametrize("variable", [False, True])
@pytest.mark.parametrize("finish", [Qt.Key_Return, Qt.Key_Escape])
def test_section_editor_prevents_old_deformation_republication(ui, variable, finish):
    from test_variable_ei_ui import prepare
    _, window = ui
    tab = prepare(window) if variable else prepare_semi(window, real=True)
    if not variable:
        tab.btn_solve.click()
    show_table(window, tab, "Verificación de sección a flexión")
    panel = tab.section_panel
    editor = edit_cell(panel.tbl, 0, panel.COL_HWEB)
    QTest.keyClicks(editor, "461")
    assert panel._deflection_context is None
    if variable:
        assert tab.current_plot_state() is None
    QTest.qWait(350)
    window._replot_active_tab()  # Same callback as a delayed resize.
    assert panel._deflection_context is None
    assert panel.longitudinal_result() is None
    if variable:
        assert tab.current_plot_state() is None
    assert editor.text() == "461"
    QTest.keyClick(editor, finish)
    # Enter commits asynchronously, then EI recalculation (180 ms debounce)
    # queues the plot (60 ms). qWait(400) can return with that plot still due.
    # Wait for publication, not elapsed wall time; 2 s bounds a missing update
    # while allowing the observed ~523 ms edit-to-publication sequence.
    deadline = QElapsedTimer()
    deadline.start()
    while (panel._deflection_context is None
           or (variable and tab.current_plot_state() is None)) and deadline.elapsed() < 2000:
        QTest.qWait(10)
    assert panel.tbl.item(0, panel.COL_HWEB).text() == ("461" if finish == Qt.Key_Return else "450")
    assert panel._deflection_context is not None
    if variable:
        assert tab.current_plot_state() is not None
        assert tab.current_plot_state().section_profile.stations[0].h_web_mm == (
            461 if finish == Qt.Key_Return else 450)
