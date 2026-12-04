"""F07 through current UI signals, snapshots and actual DOCX output."""
import pytest

from semi_beam.engine.reaction_admissibility import summary_lines
from semi_beam.services.study_storage import load_study_file, save_study_file
from test_reliability_stage1_ui import ui, prepare_semi, export_capture
from test_variable_ei_ui import prepare as prepare_variable


def direct(window):
    tab = window.tab_reactions
    window.tabs.setCurrentWidget(tab)
    tab.import_state({
        "mode_index": 0, "L": 1500., "x_a": 0., "x_b": 1000.,
        "limit_ra": 200., "limit_rb": 200.,
        "loads": [{"type": "Puntual", "magnitude": "100", "position": "500", "length": ""}],
        "section_panel": {"rows": [
            {"x_mm": 0, "h_web_mm": 450, "t_web_in": "1/4"},
            {"x_mm": 1500, "h_web_mm": 450, "t_web_in": "1/4"}]},
    })
    assert tab._admissibility.admissible
    return tab


@pytest.mark.parametrize("edit", ["position", "capacity"])
def test_edit_then_immediate_docx_uses_current_assessment(ui, monkeypatch, tmp_path, edit):
    _, window = ui
    tab = direct(window)
    original = tab._admissibility
    if edit == "position":
        tab.tbl.item(0, tab.COL_POS).setText("1200")
    else:
        tab.limit_ra.setValue(40.)
    assert tab._admissibility is None and tab._last_result is None
    assert original.status not in tab.note_label.text()
    captured = export_capture(window, tab, monkeypatch, tmp_path)
    assessment = tab._admissibility
    assert captured["caso"].admissibility == assessment
    assert not assessment.admissible
    expected = {"R_A": -20., "R_B": 120.} if edit == "position" else {"R_A": 50., "R_B": 50.}
    assert tab._last_result.reacciones == pytest.approx(expected, abs=1e-12)
    for line in summary_lines(assessment):
        assert line in tab.note_label.text()
        assert line in captured["doc_paragraphs"]
    assert captured["media_count"] > 0
    assert tab.section_panel.longitudinal_result() is not None  # Flexion retained, separately.


def test_invalid_input_cannot_keep_or_export_old_admissibility_and_recovers(ui, monkeypatch):
    _, window = ui
    tab = direct(window)
    tab.tbl.item(0, tab.COL_MAG).setText("1e3")
    assert tab._admissibility is None
    tab.recompute_now()
    assert tab._admissibility is None and tab.current_plot_state() is None
    assert "Fila 1" in tab.note_label.text()
    messages = []
    monkeypatch.setattr("semi_beam.ui.main_window.QMessageBox.warning", lambda *args: messages.append(args[-1]))
    monkeypatch.setattr("semi_beam.ui.main_window.export_memoria_docx", lambda *args, **kwargs: pytest.fail("Invalid study exported"))
    window._export_memoria_docx()
    assert messages and "Fila 1" in messages[0]
    tab.tbl.item(0, tab.COL_MAG).setText("100")
    tab.recompute_now()
    assert tab._admissibility.admissible


def test_zero_capacity_roundtrip_keeps_value_but_does_not_certify(ui, tmp_path):
    _, window = ui
    tab = direct(window)
    tab.limit_ra.setValue(0.)
    tab.recompute_now()
    assert tab._admissibility.unaccredited
    payload = window._export_study_state()
    assert payload["version"] == 1
    assert "admissibility" not in payload["tabs"]["reacciones"]
    path = tmp_path / "zero-capacity.sbeam"
    save_study_file(path, payload)
    tab.limit_ra.setValue(200.)
    tab.recompute_now()
    assert tab._admissibility.admissible
    window._apply_study_state(load_study_file(path))
    assert tab.limit_ra.value() == 0.
    assert tab._admissibility.unaccredited and not tab._admissibility.admissible
    assert tab._last_result.reacciones == {"R_A": 50., "R_B": 50.}


def test_consecutive_edits_publish_only_latest_capacity_and_load(ui):
    _, window = ui
    tab = direct(window)
    for value in ("1200", "1e3", "500"):
        tab.tbl.item(0, tab.COL_POS).setText(value)
        assert tab._admissibility is None
    tab.limit_ra.setValue(40.)
    tab.recompute_now()
    assert tab._last_result.reacciones == {"R_A": 50., "R_B": 50.}
    assert tab._admissibility.overloaded and not tab._admissibility.incompatible
    window._plot_reactions_tab(tab)
    assert tab._admissibility.overloaded


def test_unit_edit_withdraws_diagnosis_then_export_and_resolve_agree(ui, monkeypatch, tmp_path):
    _, window = ui
    tab = prepare_semi(window, real=True)
    window._solve_for_tab(tab)
    assert tab.get_cache().admissibility.admissible
    tab.tbl.item(0, tab.COL_POS).setText("0")
    assert tab.get_cache() is None
    assert tab.lbl_reaction_limits.text() == ""
    assert "ADMISIBLE" not in tab.note_label.text()
    captured = export_capture(window, tab, monkeypatch, tmp_path)
    assert captured["caso"].admissibility.incompatible
    # Export and automatic equilibrium share the current working geometry.
    # The explicit suggestion button is a separate action that may move x_t.
    window._solve_for_tab(tab, suggest=False)
    current = tab.get_cache().admissibility
    assert current == captured["caso"].admissibility
    assert "NO ADMISIBLE" in tab.lbl_reaction_limits.text()


def test_real_search_without_configured_limits_is_not_accredited(ui):
    _, window = ui
    tab = prepare_semi(window, real=True)
    tab.R_front_or_kp.setValue(0.)
    tab.Rt.setValue(0.)
    window._solve_for_tab(tab)
    cache = tab.get_cache()
    assert cache.admissibility.unaccredited and not cache.admissibility.incompatible
    assert "0/181 posiciones admisibles" in cache.note_text
    assert "181 no acreditadas" in cache.note_text
    assert "candidato diagnóstico" in cache.note_text
    assert "NO ACREDITADO" in tab.lbl_reaction_limits.text()


def test_equivalent_prescriptions_are_not_reinterpreted_as_capacity(ui, monkeypatch, tmp_path):
    _, window = ui
    tab = prepare_semi(window)
    window._solve_for_tab(tab)
    original = [(p.label, p.x_mm, p.value_user) for p in tab.get_cache().points]
    assessment = tab.get_cache().admissibility
    assert assessment.unaccredited and not assessment.admissible
    assert all(row.capacity == "undefined" for row in assessment.supports)
    captured = export_capture(window, tab, monkeypatch, tmp_path)
    assert captured["caso"].admissibility == assessment
    assert captured["caso"].reacciones_impuestas and not captured["caso"].capacidades
    assert [(p.label, p.x_mm, p.value_user) for p in tab.get_cache().points] == original


def test_variable_bilateral_solver_retains_negative_but_vehicle_is_incompatible(ui, monkeypatch, tmp_path):
    _, window = ui
    tab = prepare_variable(window, taper=False)
    tab.tbl.setRowCount(0)
    tab._add_load_row(load_type="Puntual")
    tab.tbl.item(0, tab.COL_MAG).setText("1000")
    tab.tbl.item(0, tab.COL_POS).setText("1000")
    tab.recompute_now()
    result = tab.current_plot_state().variable_result
    # Equal spans 4000, P at quarter of first span. Force-method analytic
    # redundant Rd=P*r*(3-r*r)/2 with r=1/4; Rt=(P*x-Rd*4000)/8000.
    rd = 1000.*.25*(3.-.25**2)/2
    rt = (1000.*1000-rd*4000)/8000
    expected = {"R_k": 1000-rd-rt, "R_d": rd, "R_t": rt}
    assert result.converged
    assert result.reactions.reacciones == pytest.approx(expected, abs=1e-7, rel=1e-10)
    assert result.compatibility_residual_mm == pytest.approx(0., abs=1e-8)
    assert tab._admissibility.incompatible
    captured = export_capture(window, tab, monkeypatch, tmp_path)
    assert captured["caso"].admissibility == tab._admissibility
    assert any("NO ADMISIBLE" in p for p in captured["doc_paragraphs"])
    assert any("bilateral" in p for p in captured["doc_paragraphs"])
