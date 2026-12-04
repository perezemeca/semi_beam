"""F11 state, work reuse and real DOCX consistency; Qt offscreen."""
import pytest

from semi_beam.ui import section_check_panel as module
from semi_beam.sections.longitudinal_check import LongitudinalOptions, evaluate_longitudinal
from test_reliability_stage1_ui import ui, export_capture, prepare_semi
from test_longitudinal_verification_diagnostic import configure_sections

# F10: state/approval regressions use an identified design product in range.
# F24 counterexamples retain independent numerical references.
SIGMA_ADM = 9177.446

def rectangular_reference(height):
    b, tf, tw = 127., 9.525, 6.35
    return 2*(2*(b*tf**3/12+b*tf*(height/2+tf/2)**2)+tw*height**3/12)/1e4, (height/2+tf)/10


def configure(window, force=1000.):
    tab = window.tab_reactions
    window.tabs.setCurrentWidget(tab)
    tab.import_state({"mode_index":0,"L":8000.,"x_a":0.,"x_b":8000.,
        "loads":[{"type":"Puntual","magnitude":str(force),"position":"4000","length":""}]})
    configure_sections(tab.section_panel,(0,1000,2000,3000,5000,6000,7000,8000),lambda x:450.)
    panel = tab.section_panel
    panel.cmb_t_top.setCurrentIndex(panel.cmb_t_top.findData("3/8"))
    panel.cmb_t_bot.setCurrentIndex(panel.cmb_t_bot.findData("3/8"))
    for combo in (panel.cmb_mat_top, panel.cmb_mat_bot, panel.cmb_mat_web):
        combo.setCurrentIndex(combo.findData("STR900MC"))
    tab.recompute_now()
    window._plot_reactions_tab(tab)
    return tab, tab.section_panel


def test_presentation_refresh_does_not_repeat_numeric_search(ui,monkeypatch):
    _,window=ui
    tab,panel=configure(window)
    result=panel.longitudinal_result()
    assert result.complete
    def unexpected(*args,**kwargs):
        raise AssertionError("Search repeated for identical numeric snapshot")
    monkeypatch.setattr(module,"evaluate_longitudinal",unexpected)
    panel.refresh_results_from_context()
    panel.tbl.item(0,panel.COL_M).setText("texto de presentación ajeno")
    panel.refresh_results_from_context()
    window._plot_reactions_tab(tab)  # Same solved diagram, new display callback.
    assert panel.longitudinal_result() is result


@pytest.mark.parametrize("edit",["section","load","support","material","limit"])
def test_edit_then_export_immediately_uses_current_longitudinal_snapshot(ui,monkeypatch,tmp_path,edit):
    _,window=ui
    tab,panel=configure(window)
    before=panel.longitudinal_result()
    if edit=="section":
        for row in range(8):
            panel.tbl.item(row,panel.COL_HWEB).setText("250")
    elif edit=="load":
        tab.tbl.item(0,tab.COL_MAG).setText("2000")
    elif edit=="support":
        tab.x_b.setValue(7000)
    elif edit=="material":
        panel.cmb_mat_top.setCurrentIndex(panel.cmb_mat_top.findData("SAE1010"))
    else:
        panel.n_min.setValue(3.7)
    captured=export_capture(window,tab,monkeypatch,tmp_path)
    window._plot_reactions_tab(tab)
    panel.refresh_results_from_context()
    current=panel.longitudinal_result()
    assert captured["verification"]["longitudinal"]==current.to_dict()
    assert current is not before
    assert current.complete,current.diagnostics
    assert current.critical.utilization != before.critical.utilization
    assert any("Flexión longitudinal: "+current.status in p for p in captured["doc_paragraphs"])
    if edit=="section":
        inertia,c=rectangular_reference(250.)
        expected_fs=SIGMA_ADM*inertia/(1000.*200*c)
        assert current.critical.fs==pytest.approx(expected_fs,rel=1e-13)


def test_partial_domain_and_failed_search_export_explicit_scope(ui,monkeypatch,tmp_path):
    _,window=ui
    tab,panel=configure(window,force=100000.)
    panel.tbl.item(0,panel.COL_X).setText("500")
    panel.refresh_results_from_context()
    result=panel.longitudinal_result()
    assert not result.complete and result.status=="No cumple longitudinalmente"
    captured=export_capture(window,tab,monkeypatch,tmp_path)
    assert captured["verification"]["longitudinal"]==result.to_dict()
    assert any("Cobertura: parcial" in p for p in captured["doc_paragraphs"])
    assert any("No cumple longitudinalmente" in p for p in captured["doc_paragraphs"])


def test_invalid_section_clears_previous_summary_and_result(ui):
    _,window=ui
    _,panel=configure(window)
    assert panel.longitudinal_result().complete
    panel.tbl.item(2,panel.COL_HWEB).setText("1e3")
    assert panel.longitudinal_result() is None
    assert "pendientes de validar" in panel.lbl_longitudinal.text()
    panel.refresh_results_from_context()
    result=panel.longitudinal_result()
    assert not result.complete and result.critical.x_mm != 2000
    assert result.status=="Verificación longitudinal incompleta"


def test_new_unaccredited_search_cannot_reuse_previous_pass(ui,monkeypatch):
    _,window=ui
    _,panel=configure(window)
    assert panel.longitudinal_result().complete
    def limited(*args,**kwargs):
        return evaluate_longitudinal(*args,**kwargs,options=LongitudinalOptions(max_evaluations=1))
    monkeypatch.setattr(module,"evaluate_longitudinal",limited)
    panel.n_min.setValue(3.1)
    panel.refresh_results_from_context()
    assert not panel.longitudinal_result().complete
    assert "Verificación longitudinal incompleta" in panel.lbl_longitudinal.text()


def test_old_study_section_roundtrip_has_no_derived_persisted_envelope(ui):
    _,window=ui
    tab,panel=configure(window)
    before=panel.export_state()
    assert "longitudinal" not in before
    result=panel.longitudinal_result()
    panel.import_state(before)
    window._plot_reactions_tab(tab)
    assert panel.longitudinal_result().to_dict()==result.to_dict()
    assert panel.export_state()==before


def test_unsolved_input_view_cannot_claim_longitudinal_compliance(ui):
    _,window=ui
    tab=prepare_semi(window)
    window._plot_inputs_for_tab(tab)
    assert tab.view_mode()=="inputs"
    result=tab.section_panel.longitudinal_result()
    assert not result.complete and result.critical is None
    assert result.status=="Verificación longitudinal incompleta"


def test_bitren_domain_comes_from_solved_beam_and_matches_docx(ui,monkeypatch,tmp_path):
    _,window=ui
    tab=window.tab_bitren
    window.tabs.setCurrentWidget(tab)
    tab.Lc.setValue(10000)
    tab.x_front_or_kp.setValue(1500)
    tab.R_front_or_kp.setValue(14500)
    tab.Rt.setValue(22200)
    tab.Rp2.setValue(13200)
    tab.x_rp2_rel.setValue(1000)
    tab._add_load_row(load_type="Puntual")
    tab.tbl.item(0,tab.COL_MAG).setText("3000")
    tab.tbl.item(0,tab.COL_POS).setText("4000")
    configure_sections(tab.section_panel,(0,10000),lambda x:450.)
    window._solve_for_tab(tab)
    result=tab.section_panel.longitudinal_result()
    assert result.domain_mm==(0.,tab.get_cache().beam_plot.L_mm)
    assert result.domain_mm[1]==pytest.approx(12788.46846846847,abs=1e-7)
    assert not result.complete  # Stations end at Lc, before this solved beam end.
    captured=export_capture(window,tab,monkeypatch,tmp_path)
    assert captured["verification"]["longitudinal"]==result.to_dict()


def test_invalid_other_row_preserves_failure_at_current_valid_station(ui):
    _,window=ui
    _,panel=configure(window,force=100000.)
    panel.tbl.item(3,panel.COL_X).setText("4000")
    panel.tbl.item(2,panel.COL_HWEB).setText("1e3")
    panel.refresh_results_from_context()
    result=panel.longitudinal_result()
    assert not result.complete
    assert result.status=="No cumple longitudinalmente"
    assert result.critical.x_mm==4000
    assert "Fila 3" in " ".join(result.diagnostics)
