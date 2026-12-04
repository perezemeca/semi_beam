"""Integration contracts: independent demands, existing checks and complete studies."""
from copy import deepcopy
from dataclasses import replace
from math import sqrt
import json
import time

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog, QPushButton

from semi_beam.laboratory.compare import evaluate_cases, warning
from semi_beam.laboratory.study import Study, initial_study, parse_study, serialize_study
from semi_beam.laboratory.verification import BeamDefinition, vehicle_diagram, verify_case, summarize
from semi_beam.sections.longitudinal_check import evaluate_longitudinal
from semi_beam.sections.longitudinal_profile import SectionStation, LongitudinalSectionProfile
from semi_beam.ui.section_check_panel import SectionCheckPanel
from semi_beam.ui.laboratory_tab import LaboratoryTab


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


def configured(panel, end=8000, composite=False):
    state = panel.export_state()
    for part in ('top', 'bot', 'web', 'piso'):
        state['material_'+part] = 'STR900MC'
    state.update(t_top_in='3/8', t_bot_in='3/8', include_bastidor_lateral=composite,
                 include_piso=composite, include_chapon=composite,
                 frame_reinforcement_enabled=composite)
    for row, x in zip(state['rows'], (0, end)):
        row.update(x_mm=str(x), h_web_mm='450', web_count=2 if composite else 1)
    panel.import_state(state)
    return state


def snapshot(panel):
    ids, adms = panel._flex_materials()
    return BeamDefinition(panel.section_profile_snapshot(), ids, adms, panel._material_records(), panel.n_min.value())


def simple_row(force=1000, *, x=4000, end=8000):
    case = initial_study()['cases'][0]
    case['state'].update(L=end, a=0, b=end, points=[dict(x=x, f=force)], udls=[], mode='3')
    if force < 0:
        # A positive load on the front overhang produces hogging. Negative
        # applied weights are invalid laboratory input, so never synthesize one.
        case['state'].update(a=end/2, points=[dict(x=0,f=abs(force)/2)])
    return evaluate_cases([case])[0]


@pytest.fixture
def panel(app):
    panel = SectionCheckPanel()
    configured(panel)
    yield panel
    panel._timer.stop()
    panel.close()
    panel.deleteLater()
    app.processEvents()


@pytest.mark.parametrize('force', [-1000, 1000])
def test_adapter_independent_equilibrium_signs_units_and_jump_sides(force):
    row = simple_row(force)
    diagram = vehicle_diagram(row['result'])
    for x in (0, 1000, 3999, 4000, 5000, 8000):
        expected_m = force/2 * min(x, 8000-x)
        assert diagram.eval_M(x) == pytest.approx(expected_m)
        assert row['result'].M(x)/10 == pytest.approx(expected_m/10)
    assert diagram.eval_V(np.nextafter(4000., 0.)) == pytest.approx(force/2)
    assert diagram.eval_V(4000) == pytest.approx(-force/2)
    row['state'].update(a=0, points=[], udls=[dict(a=0, b=8000, total=abs(force))])
    diagram = vehicle_diagram(evaluate_cases([row])[0]['result'])
    assert diagram.eval_M(4000) == pytest.approx(abs(force)*8000/8)
    assert diagram.eval_V(2000) == pytest.approx(abs(force)/4)


@pytest.mark.parametrize('composite', [False, True])
@pytest.mark.parametrize('force', [-1000, 1000])
def test_original_verifier_equivalence_components_and_no_duplicate_repartition(panel, composite, force):
    configured(panel, composite=composite)
    definition, row = snapshot(panel), simple_row(force)
    actual = verify_case(row, definition)
    expected = evaluate_longitudinal(definition.profile, vehicle_diagram(row['result']), (0,8000),
        definition.material_ids, definition.admissibles, definition.fs_required,
        material_records=definition.material_records)
    assert actual['flexure'] == expected  # Observer must not change the existing search.
    critical = actual['flexure'].critical
    legacy = panel._compute_section_row_result(hweb=450, tweb_in=.25, x_value=critical.x_mm,
        m_value=critical.moment_kgf_cm, round_up_decimals=2, row_index=0)
    assert critical.fs == pytest.approx(legacy['fs_final'])
    assert critical.moment_kgf_cm == pytest.approx(row['result'].M(critical.x_mm)/10)
    for point in actual['shear']:
        sample = np.nextafter(point['x_mm'], -np.inf if point['side']=='izquierdo' else np.inf)
        expected_shear = panel._compute_shear_check_data(definition.profile.section_at(sample),
            point['shear_kgf'], definition.admissibles[definition.material_ids['web']])
        assert point['fs'] == pytest.approx(expected_shear['fs_shear'])
        assert point['assessment'] == expected_shear['assessment']
    if not composite:
        # Two identical I beams. Independent rectangle inertia and shear Q.
        b, tf, h, tw = 127., 9.525, 450., 6.35
        inertia = 2*(2*(b*tf**3/12+b*tf*(h/2+tf/2)**2)+tw*h**3/12)/1e4
        c = (h/2+tf)/10
        strength = definition.admissibles['STR900MC']
        assert critical.fs == pytest.approx(strength*inertia/(abs(force)*200*c))
        q = (b*tf*(h/2+tf/2)+(tw*h/2)*(h/4))/1e3
        shear = strength/sqrt(3)/(abs(force)/2*q/(inertia*(tw/10)))
        assert min(p['fs'] for p in actual['shear']) == pytest.approx(shear)


def test_governing_cases_components_ties_and_invalid_selection(panel):
    definition = snapshot(panel)
    results = [verify_case(dict(simple_row(f), id=i, name=f'Caso {i}'), definition)
               for i, f in enumerate((1000, 2000, -2000), 1)]
    combined = summarize(results)
    assert combined['complete']
    assert {p['case_id'] for p in combined['governing']} == {2, 3}
    assert {p['component'] for p in combined['governing']} == {'Viga principal - ala superior', 'Viga principal - ala inferior'}
    assert {p['x_mm'] for p in combined['governing']} == {4000}
    assert {p['case_id'] for p in summarize(results[:1])['governing']} == {1}
    invalid = verify_case(dict(simple_row(), result=None, error='Perno inválido'), definition)
    assert invalid['status'] == 'No calculable'
    assert not summarize([results[0], invalid])['complete']
    assert summarize([results[0], invalid])['status'] == 'Verificación incompleta'
    assert not summarize([])['complete']


def test_multiple_equal_positions_and_variable_section_not_global_moment(panel):
    row = simple_row()
    row['state']['points'] = [dict(x=2000, f=1000), dict(x=6000, f=1000)]
    row = evaluate_cases([row])[0]
    checked = verify_case(row, snapshot(panel))
    assert {2000., 6000.} <= {p['x_mm'] for p in checked['governing']}
    definition = snapshot(panel)
    definition = replace(definition, profile=LongitudinalSectionProfile(definition.profile.geometry,
        (SectionStation(0,150,.25), SectionStation(8000,900,.25))))
    row['state'].update(points=[], udls=[dict(a=0,b=8000,total=1000)])
    checked = verify_case(evaluate_cases([row])[0], definition)
    assert checked['complete']
    assert checked['flexure'].critical.x_mm != pytest.approx(4000, abs=100)
    x = checked['flexure'].critical.x_mm
    assert checked['flexure'].critical.moment_kgf_cm == pytest.approx((500*x-.0625*x*x)/10)


def test_missing_section_invalid_material_and_exterior_domain_cannot_pass(panel):
    definition = snapshot(panel)
    empty = replace(definition, profile=LongitudinalSectionProfile(definition.profile.geometry, ()))
    assert verify_case(simple_row(), empty)['status'] == 'Sección no definida'
    row = simple_row(1000)
    row['state'].update(vehicle='bitren1', b=10000, points=[dict(x=12000,f=1000)])
    row = evaluate_cases([row])[0]
    checked = verify_case(row, definition)
    assert not checked['complete'] and checked['ok'] is None
    assert 'no se extrapola' in ' '.join(checked['diagnostics'])
    assert all(p['x_mm'] <= 8000 for p in checked['shear'])
    configured(panel, end=12000)
    assert verify_case(row, snapshot(panel))['complete']
    bad = replace(snapshot(panel), admissibles={})
    assert verify_case(row, bad)['ok'] is None


def test_support_warning_does_not_replace_section_check(panel):
    row = simple_row(20000)
    for i in (0, 1):
        panel.tbl.item(i,panel.COL_HWEB).setText('900')
    assert warning(row)
    checked = verify_case(row, snapshot(panel))
    assert checked['complete'] and checked['ok'] is True


def test_v4_roundtrip_old_no_section_and_atomic_load_undo(panel):
    study = Study()
    original = deepcopy(study.data)
    study.data.update(version=4, beam=dict(n_beams=2, section=panel.export_state()))
    configured_data = deepcopy(study.data)
    assert parse_study(serialize_study(configured_data)) == configured_data
    study.load(original)
    assert 'beam' not in study.data
    study.undo_load()
    assert study.data == configured_data
    for mutate in (lambda d: d['beam'].update(n_beams=1),
                   lambda d: d['beam']['section'].update(material_top='desconocido'),
                   lambda d: d['beam']['section'].update(fs_min=float('nan')),
                   lambda d: d['beam']['section'].update(t_top_in='9/8')):
        invalid = deepcopy(configured_data)
        mutate(invalid)
        with pytest.raises(ValueError):
            study.load(invalid)
        assert study.data == configured_data
    legacy = deepcopy(original)
    legacy.pop('format'); legacy.pop('view'); legacy['version'] = 1
    assert 'beam' not in parse_study(json.dumps(legacy))


@pytest.fixture
def lab(app):
    tab = LaboratoryTab()
    yield tab
    tab.shutdown(); tab.results_widget.close(); tab.close(); tab.deleteLater()
    app.processEvents()


def settle(app, lab):
    deadline = time.monotonic()+15
    while time.monotonic() < deadline:
        app.processEvents()
        verifier = lab.verification
        if (not lab._timer.isActive() and lab._worker is None and not verifier._timer.isActive()
                and verifier._worker is None and not verifier.editor._timer.isActive()):
            return
        QTest.qWait(10)
    pytest.fail('Calculation/verification did not settle')


def test_ui_selection_material_geometry_and_rapid_inputs(app, lab):
    configured(lab.verification.editor, end=12400)
    settle(app, lab)
    assert len(lab.verification.results) == 1 and lab.verification.results[0]['complete']
    lab.comparing.setChecked(True)
    settle(app,lab)
    assert len(lab.verification.results) == 3
    previous = lab.verification.results[0]['flexure'].critical.fs
    editor = lab.verification.editor
    editor.tbl.item(0,editor.COL_HWEB).setText('500')
    assert not lab.verification.results
    settle(app,lab)
    assert lab.verification.results[0]['flexure'].critical.fs != previous
    editor.cmb_mat_top.setCurrentIndex(editor.cmb_mat_top.findData('F36'))
    settle(app,lab)
    assert lab.study.data['beam']['section']['material_top'] == 'F36'
    lab.case_list.item(0).setCheckState(Qt.Unchecked)
    lab.fields['points.0.x'].slider.setSliderDown(True)
    for x in (4000,4200,4500):
        lab.fields['points.0.x'].slider.setValue(x)
        QTest.qWait(20)
    settle(app,lab)
    assert {r['id'] for r in lab.verification.results} == {2,3}
    lab.case_list.item(0).setCheckState(Qt.Checked)
    settle(app,lab)
    actual = next(r for r in lab.verification.results if r['id']==1)
    assert actual['flexure'] == verify_case(lab.rows[0], snapshot(editor))['flexure']
    lab.fields['points.0.x'].slider.setSliderDown(False)
    lab.fields['a'].edit.setText('inválido')
    settle(app,lab)
    assert not lab.verification.results
    assert 'Pendiente' in lab.verification.summary.text()
    assert 'entero' in lab.status.text()


def test_ui_save_load_undo_resistant_definition_and_retired_actions(app,lab,tmp_path,monkeypatch):
    texts = [b.text() for b in lab.results_widget.findChildren(QPushButton)]
    assert 'Guardar estudio' in texts
    assert not any(t in texts for t in ('Caso · SVG','Caso · JSON','Comparación · SVG','Comparación · JSON'))
    assert not hasattr(lab,'export_dialog')
    configured(lab.verification.editor,end=12400,composite=True)
    settle(app,lab)
    original = deepcopy(lab.study.data)
    path = tmp_path/'resistencia.dcl.json'
    monkeypatch.setattr(QFileDialog,'getSaveFileName',lambda *a,**k:(str(path),''))
    lab.save_dialog()
    assert parse_study(path.read_text(encoding='utf-8')) == original
    path.write_text(serialize_study(initial_study()),encoding='utf-8')
    monkeypatch.setattr(QFileDialog,'getOpenFileName',lambda *a,**k:(str(path),''))
    lab.load_dialog(); settle(app,lab)
    assert 'Sección no definida' in lab.verification.summary.text()
    lab._model_action(lab.study.undo_load); settle(app,lab)
    assert lab.study.data == original
    assert lab.verification.definition() == original['beam']
    assert lab.verification.results
    path.write_text('{}',encoding='utf-8')
    with pytest.raises(ValueError): lab.load_dialog()
    assert lab.study.data == original
    assert lab.verification.definition() == original['beam']


def test_details_initially_collapsed_keyboard_space_and_updated_without_recalculation(app,lab):
    lab.results_widget.show()
    lab.comparing.setChecked(True)
    settle(app,lab)
    assert lab.details._content.isHidden()
    assert lab.details._btn.focusPolicy() == Qt.StrongFocus
    small = lab.details.sizeHint().height()
    revision = lab._revision
    lab.details._btn.setFocus()
    QTest.keyClick(lab.details._btn, Qt.Key_Space)
    app.processEvents()
    assert not lab.details._content.isHidden()
    assert lab.details.sizeHint().height() > small+100
    assert lab._revision == revision
    lab.fields['points.0.f'].slider.setValue(1000)
    settle(app,lab)
    assert lab.details._btn.isChecked()
    before = lab.table.item(0,3).text()
    QTest.keyClick(lab.details._btn, Qt.Key_Space)
    lab.fields['points.0.f'].slider.setValue(2000)
    settle(app,lab)
    assert lab.details._content.isHidden()
    assert lab.table.item(0,3).text() != before
    revision = lab._revision
    lab.details._btn.click()
    assert lab._revision == revision and not lab.details._content.isHidden()


def test_old_worker_result_cannot_restore_approval(app,lab):
    configured(lab.verification.editor,end=12400)
    settle(app,lab)
    verifier = lab.verification
    revision, results = verifier._revision, deepcopy(verifier.results)
    lab.fields['points.0.f'].edit.setText('incompleto')
    verifier._finished(revision,results,{})
    assert not verifier.results
    settle(app,lab)
    assert not verifier.results
    assert 'Pendiente' in verifier.summary.text()
    assert 'entero' in lab.status.text()


def test_auto_tandem_verifies_final_position_and_manual_retains_it(app,lab):
    configured(lab.verification.editor,end=12400)
    lab.auto.setChecked(True)
    lab.priority.setCurrentIndex(lab.priority.findData('capacity'))
    settle(app,lab)
    position = lab.study.active['state']['b']
    checked = deepcopy(lab.verification.results)
    assert checked[0]['flexure'] == verify_case(lab.rows[0],snapshot(lab.verification.editor))['flexure']
    lab.auto.setChecked(False)
    settle(app,lab)
    assert lab.study.active['state']['b'] == position
    assert lab.verification.results[0]['flexure'] == checked[0]['flexure']


def test_zero_chapon_length_is_not_replaced_when_saving(app,lab):
    configured(lab.verification.editor,end=12400)
    editor = lab.verification.editor
    editor.chk_chapon.setChecked(True)
    editor.n_chapon_length.setValue(0)
    settle(app,lab)
    assert not lab.verification.results[0]['complete']
    encoded = serialize_study(lab.study.data)
    assert parse_study(encoded)['beam']['section']['chapon_length_mm'] == 0


def test_independent_editor_and_main_save_load_routing(app,monkeypatch,tmp_path):
    from semi_beam.ui.main_window import FBDApp
    from PySide6.QtCore import QTimer
    window = FBDApp()
    try:
        before = deepcopy(window._export_study_state()['tabs'])
        window.tabs.setCurrentWidget(window.tab_laboratory)
        app.processEvents()
        configured(window.laboratory.verification.editor,end=12400,composite=True)
        settle(app,window.laboratory)
        assert window._export_study_state()['tabs'] == before
        saved = tmp_path/'laboratorio.dcl.json'
        monkeypatch.setattr(QFileDialog,'getSaveFileName',lambda *a,**k:(str(saved),''))
        window._save_study()
        assert parse_study(saved.read_text(encoding='utf-8'))['beam'] == window.laboratory.study.data['beam']
        monkeypatch.setattr(QFileDialog,'getOpenFileName',lambda *a,**k:(str(saved),''))
        window._load_study()
        settle(app,window.laboratory)
        window.tabs.setCurrentWidget(window.tab_acoplado)
        app.processEvents()
        assert window._export_study_state()['tabs'] == before
        assert window._results_stack.currentIndex() == 0
    finally:
        window.laboratory.shutdown()
        for timer in window.findChildren(QTimer): timer.stop()
        window.close(); window.deleteLater(); app.processEvents()
