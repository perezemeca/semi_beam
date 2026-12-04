"""User-defined strengths: independent component minimum and presentation parity."""
from dataclasses import replace
import math

import pytest

from semi_beam.materials.applicability import assess_checks
from semi_beam.laboratory.verification import verify_case, summarize
from test_laboratory_verification import panel, snapshot, simple_row
from test_laboratory_verification import app  # fixture used by panel
from test_reliability_stage1_ui import ui, export_capture
from test_material_thickness_diagnostic import configure, reference
from test_integer_presentation import displayed


@pytest.mark.parametrize('fs,expected', [(1.184, False), (2.9-1e-12, False),
                                      (2.9, True), (2.9+1e-12, True)])
def test_raw_minimum_ignores_legacy_accreditation(fs, expected):
    checks = [dict(component='alma', fs=fs, accredited=False, verified_fs=None),
              dict(component='alas', fs=max(fs, 2.071), accredited=True, verified_fs=99.)]
    result = assess_checks(checks, 2.9)
    assert result['ok'] is expected
    assert result['complete']
    assert result['status'] == ('Cumple' if expected else 'No cumple')


@pytest.mark.parametrize('value', [None, 0., -1., math.nan, math.inf])
def test_invalid_fs_never_approves(value):
    result = assess_checks([dict(fs=value, accredited=True)], 2.9)
    assert result['ok'] is None and not result['complete']


@pytest.mark.parametrize('strength', [0., -1., math.nan, math.inf])
def test_invalid_material_value_still_blocks_approval(panel, strength):
    panel.cmb_mat_web.setCurrentIndex(panel.cmb_mat_web.findData('F24'))
    original = snapshot(panel)
    records = dict(original.material_records)
    records['F24'] = replace(records['F24'], sigma_adm_kgcm2=strength)
    adms = dict(original.admissibles, F24=strength)
    result = verify_case(simple_row(), replace(original, material_records=records, admissibles=adms))
    assert result['ok'] is None and not result['complete']
    assert result['diagnostics']


def test_web_minimum_stress_moduli_colour_and_docx(ui, monkeypatch, tmp_path):
    _, window = ui
    tab = window.tab_reactions
    window.tabs.setCurrentWidget(tab)
    panel = tab.section_panel
    configure(panel, material='F36', thickness='3/4', material_web='F24')
    inertia, flange_c, _ = reference(.75*25.4, 1.)
    web_c = 450./20
    moment = 2396.333*inertia/web_c/1.184
    tab.import_state(dict(mode_index=0, L=8000., x_a=0., x_b=8000., loads=[
        dict(type='Puntual', magnitude=repr(moment/200), position='4000', length='')]))
    tab.recompute_now()
    card = panel._collect_section_export_cards()[1]
    gov = card['governing_component']
    assert gov['component'] == 'Viga principal - alma'
    assert gov['fs'] == pytest.approx(1.184, rel=1e-13)
    assert card['ok'] is False and panel._row_flex_ok[1] is False
    assert displayed(panel.tbl, 1, panel.COL_FS) == '1.18'
    assert float(card['x_mm']) == 4000.
    assert float(card['table_values']['sigma_max_kgcm2']) == pytest.approx(moment*web_c/inertia, abs=.005)
    assert card['wdisp_cm3'] == pytest.approx(inertia/web_c)
    assert card['wnec_cm3'] == pytest.approx(moment/2396.333)
    assert card['fs_top'] == pytest.approx((345/.0980665)/(moment*flange_c/inertia))
    exported = export_capture(window, tab, monkeypatch, tmp_path)
    text = '\n'.join(exported['doc_paragraphs'] + [' '.join(r) for r in exported['doc_rows']])
    assert '1,184' in text
    assert any('sección 2: NO CUMPLE' in p and 'Gobierna: Viga principal - alma (F24)' in p
               for p in exported['doc_paragraphs'])
    for retired in ('indicativo', 'pendiente de justificación', 'fluencia no acreditada',
                    'suministro real no acreditado', 'documento pendiente', 'material verificado'):
        assert retired not in text.lower()
    panel.cmb_mat_web.setCurrentIndex(panel.cmb_mat_web.findData('STR900MC'))
    tab.recompute_now()
    changed = panel._collect_section_export_cards()[1]
    assert 'ala ' in changed['governing_component']['component']
    assert changed['governing_component']['fs'] > gov['fs']


def test_lab_cases_ties_and_material_edit_use_the_same_minimum(panel):
    panel.cmb_mat_web.setCurrentIndex(panel.cmb_mat_web.findData('F24'))
    definition = snapshot(panel)
    row = simple_row(20000)
    results = [verify_case(dict(row, id=i, name=f'Caso {i}'), definition) for i in (1, 2)]
    total = summarize(results)
    assert total['status'] == 'No cumple' and total['complete']
    assert {p['case_id'] for p in total['governing']} == {1, 2}
    assert all(p['component'] == 'Viga principal - alma' for p in total['governing'])
    assert {p['case_id'] for p in summarize(results[:1])['governing']} == {1}
    panel.cmb_mat_web.setCurrentIndex(panel.cmb_mat_web.findData('STR900MC'))
    changed = verify_case(row, snapshot(panel))
    assert changed['flexure'].critical.fs > results[0]['flexure'].critical.fs
    assert 'ala ' in changed['flexure'].critical.component
    # Documentary metadata in otherwise identical material records is inert.
    other = replace(definition, material_records={key: replace(value, sigma_basis='TYPICAL',
        brand='sin fuente', grade='sin documento') for key,value in definition.material_records.items()})
    assert verify_case(row, other)['flexure'] == results[0]['flexure']
