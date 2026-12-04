from copy import deepcopy
from types import SimpleNamespace
import json
import time
import math
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QFileDialog
from PySide6.QtTest import QTest

from semi_beam.ui.laboratory_tab import LaboratoryTab
from semi_beam.laboratory.study import initial_study, serialize_study


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def lab(app):
    tab = LaboratoryTab()
    yield tab
    tab.shutdown()
    tab.results_widget.close()
    tab.close()
    tab.deleteLater()
    app.processEvents()


def settle(app, tab, timeout=10):
    deadline = time.monotonic()+timeout
    while time.monotonic() < deadline:
        app.processEvents()
        if not tab._timer.isActive() and tab._worker is None:
            return
        QTest.qWait(10)
    pytest.fail('Laboratory calculation did not settle')


def test_live_slider_decimal_invalid_and_recovery(app, lab):
    field = lab.fields['points.0.x']
    field.slider.setSliderDown(True)
    field.slider.setValue(4000)
    settle(app, lab)
    assert field.slider.isSliderDown()
    assert lab.study.active['state']['points'][0]['x'] == 4000
    assert lab.rows[0]['result'].Rp != pytest.approx(14304.57894736842)
    field.slider.setSliderDown(False)
    field.edit.setText('4000,25')
    settle(app, lab)
    assert lab.study.active['state']['points'][0]['x'] == 4000
    assert field.edit.property('numericInputInvalid')
    field.edit.selectAll()
    QTest.keyClicks(field.edit, '4001')
    QTest.keyClick(field.edit, Qt.Key_Return)
    settle(app, lab)
    assert lab.study.active['state']['points'][0]['x'] == 4001
    lab.fields['a'].edit.setText('no')
    settle(app, lab)
    assert lab.rows == []
    assert not lab.summary.text()
    assert 'entero' in lab.status.text()
    lab.fields['a'].edit.selectAll()
    QTest.keyClicks(lab.fields['a'].edit, '800')
    QTest.keyClick(lab.fields['a'].edit, Qt.Key_Return)
    settle(app, lab)
    assert lab.rows[0]['result'] is not None


def test_auto_fractional_link_disable_and_stale(app, lab):
    s = lab.study.active['state']
    s.update(L=10000,a=0,b=8000,d=5500,points=[],udls=[dict(a=0,b=10000,total=30000)],priority='capacity')
    lab.study.length(10000)
    lab._rebuild()
    lab.auto.setChecked(True)
    settle(app, lab)
    assert not lab.fields['b'].isEnabled()
    exact = 150000000/22200
    assert s['b'] == pytest.approx(exact)
    assert lab.fields['b'].edit.text() == str(math.ceil(exact))
    assert lab.fields['b']._value == pytest.approx(exact)
    snapshot = deepcopy(lab.rows)
    old = s['b']
    lab._revision += 1
    snapshot[0]['state']['b'] = 1234
    lab._completed(lab._revision-1, snapshot, {})
    assert s['b'] == old
    settle(app, lab)
    lab.auto.setChecked(False)
    settle(app, lab)
    assert lab.fields['b'].isEnabled() and s['b'] == old
    lab.mode.setCurrentIndex(lab.mode.findData('12'))
    lab.fields['b'].slider.setValue(7800)
    settle(app, lab)
    assert s['d'] == 5300


def test_cases_comparison_cursor_and_no_selected(app, lab):
    lab._model_action(lambda: lab.study.add(True))
    lab.fields['points.0.f'].slider.setValue(1000)
    settle(app, lab)
    assert lab.study.data['cases'][0]['state']['points'][0]['f'] == 15500
    lab.comparing.setChecked(True)
    settle(app, lab)
    lab._cursor(SimpleNamespace(inaxes=lab.axes[0], xdata=3583.1))
    assert '3583 mm' in lab.probe.text() and 'superior' in lab.probe.text()
    assert all(line.get_visible() for line in lab._cursor_lines)
    assert lab.table.rowCount() == 4
    for i in range(lab.case_list.count()):
        lab.case_list.item(i).setCheckState(Qt.Unchecked)
    settle(app, lab)
    assert 'Seleccioná' in lab.status.text()


def test_auto_rapid_changes_finish_at_latest_inputs(app, lab):
    lab.study.active['state'].update(vehicle='scaled', priority='capacity')
    lab._rebuild()
    lab.auto.setChecked(True)
    lab._timer.stop()
    lab._calculate()
    field = lab.fields['points.0.x']
    field.slider.setSliderDown(True)
    for x in range(3800, 4601, 100):
        field.slider.setValue(x)
        QTest.qWait(15)
    settle(app, lab)
    assert field.slider.isSliderDown()
    assert lab.study.active['state']['points'][0]['x'] == 4600
    from semi_beam.laboratory.tandem import resolve_case
    oracle = resolve_case(deepcopy(lab.study.active['state']))
    assert lab.rows[0]['result'].Rp == pytest.approx(oracle.Rp)
    assert lab.study.active['state']['b'] == pytest.approx(oracle.auto['b'])
    assert 'provisional' not in lab.status.text()
    field.slider.setSliderDown(False)


def test_import_ranges_preserved_and_file_cancel_invalid_undo(app, lab, tmp_path, monkeypatch):
    data = initial_study()
    data['cases'][0]['state']['points'][0]['f'] = 90000
    path = tmp_path/'valid.dcl.json'
    path.write_text(serialize_study(data), encoding='utf-8')
    original = deepcopy(lab.study.data)
    monkeypatch.setattr(QFileDialog, 'getOpenFileName', lambda *a, **kw: (str(path), ''))
    lab.load_dialog()
    settle(app, lab)
    assert lab.study.active['state']['points'][0]['f'] == 90000
    assert lab.fields['points.0.f'].edit.text() == '90000'
    assert lab.fields['points.0.f'].slider.maximum() == 40000
    current = deepcopy(lab.study.data)
    path.write_text('{}', encoding='utf-8')
    with pytest.raises(ValueError):
        lab.load_dialog()
    assert lab.study.data == current
    monkeypatch.setattr(QFileDialog, 'getOpenFileName', lambda *a, **kw: ('', ''))
    lab.load_dialog()
    assert lab.study.data == current
    lab._model_action(lab.study.undo_load)
    settle(app, lab)
    assert lab.study.data == original
    output = tmp_path/'saved.dcl.json'
    monkeypatch.setattr(QFileDialog, 'getSaveFileName', lambda *a, **kw: (str(output), ''))
    lab.save_dialog()
    assert json.loads(output.read_text(encoding='utf-8'))['version'] == 2


def test_main_window_tab_routing_and_existing_state(app):
    from semi_beam.ui.main_window import FBDApp
    window = FBDApp()
    before = window._export_study_state()['tabs']
    window.tabs.setCurrentWidget(window.tab_laboratory)
    app.processEvents()
    assert window.laboratory is not None
    assert window._results_stack.currentWidget() is window.laboratory.results_widget
    window._replot_active_tab()
    window.tabs.setCurrentWidget(window.tab_acoplado)
    app.processEvents()
    assert window._results_stack.currentIndex() == 0
    assert window._export_study_state()['tabs'] == before
    window.laboratory.shutdown()
    for timer in window.findChildren(__import__('PySide6.QtCore', fromlist=['QTimer']).QTimer):
        timer.stop()
    window.close()
    window.deleteLater()
    app.processEvents()
