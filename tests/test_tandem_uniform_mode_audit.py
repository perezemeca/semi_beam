"""Audit the two automatic-position contracts and their current presentation.

Independent reference: integrate constant-EI curvature with Macaulay brackets,
then solve force/moment balance and zero displacement at all three supports.
Reaction/residual tolerances cover floating arithmetic, not capacity acceptance.
Set CALCULEITOR_AUDIT_OUTPUT to retain JSON evidence and actual DOCX exports.
"""
import json
import os
import shutil
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtTest import QTest

from test_reliability_stage1_ui import ui, prepare_semi, export_capture


def evidence(name, data):
    destination = os.environ.get("CALCULEITOR_AUDIT_OUTPUT")
    if destination:
        path = Path(destination)
        path.mkdir(parents=True, exist_ok=True)
        (path / (name + ".json")).write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def uniform_case(window, real, *, directional=True):
    tab = prepare_semi(window, real=real, directional=directional,
                       xk=800 if directional else 0)
    length = 12400 if directional else 12000
    tab.Lc.setValue(length)
    tab.dir_offset.setValue(2425)
    tab.chk_axis_lift.setChecked(False)
    tab.tbl.setRowCount(0)
    if not directional:
        tab.R_front_or_kp.setValue(4000)
        tab.Rt.setValue(8000)
    if real:
        add_uniform(tab, 40000 if directional else 12000, length)
    panel = tab.section_panel
    panel.tbl.item(1, panel.COL_X).setText(str(length))
    assert tab.working_xt is None
    assert not tab._validate_required_inputs()
    return tab


def add_uniform(tab, total, length):
    tab._add_load_row(load_type=tab.LOAD_TYPES[1])
    row = tab.tbl.rowCount() - 1
    for column, value in ((tab.COL_MAG, total), (tab.COL_POS, length / 2),
                          (tab.COL_LEN, length)):
        tab.tbl.item(row, column).setText(str(value))


def record(window, monkeypatch, name):
    calls = []
    original = getattr(window, name)
    def wrapped(*args, **kwargs):
        result = original(*args, **kwargs)
        calls.append((args, kwargs, result))
        return result
    monkeypatch.setattr(window, name, wrapped)
    return calls


def independent_reactions(xt):
    """EI cancels. Unknowns: R/F at each support and two integration constants."""
    supports = np.array([800., xt - 3050., xt]) / 12400.
    matrix = np.zeros((5, 5))
    rhs = np.zeros(5)
    matrix[0, :3], rhs[0] = 1., 1.
    matrix[1, :3], rhs[1] = supports, .5
    for row, x in enumerate(supports, 2):
        matrix[row, :3] = np.maximum(x - supports, 0.)**3 / 6.
        matrix[row, 3:] = [x, 1.]
        rhs[row] = (x**4 - max(x - 1., 0.)**4) / 24.
    return np.linalg.solve(matrix, rhs)[:3] * 40000.


def loads_summary(cache):
    return [asdict(load) for load in cache.dists]


@pytest.mark.parametrize("real", [False, True], ids=["equivalent", "real"])
@pytest.mark.parametrize("automatic", [False, True], ids=["button", "initial_auto"])
def test_clean_uniform_ui_routes(ui, monkeypatch, real, automatic):
    _, window = ui
    tab = uniform_case(window, real)
    resolved = record(window, monkeypatch, "_resolve_working_position")
    search = record(window, monkeypatch, "_search_real_load_tandem_position")
    if automatic:
        window._flush_scheduled_replot()
    else:
        tab.btn_solve.click()
    cache = tab.get_cache()
    assert cache is not None
    assert tab.working_xt == (9200. if real else 10562.4)
    assert len(search) == int(real)
    case = resolved[0][0][1]
    assert not case.point_forces and not case.moments
    assert len(case.dist_loads) == int(real)
    assert case.directional.offset_mm == 3050.
    assert "offset" not in tab.cmb_config.currentText()
    assert "3075" in tab.cmb_config.currentData()  # Stable historical identifier.
    assert tab.directional_offset_from_second_axis() == 2425.
    assert dict(cache.active_supports)["Rd"] == tab.working_xt - 3050.
    assert len(cache.dists) == 1
    load = cache.dists[0]
    assert (load.x0_mm, load.Lq_mm, load.q_user) == (0., 12400., 40000. / 12400.)
    assert load.q_user * load.Lq_mm == 40000.
    assert load.q_user * load.Lq_mm * 6200. == 248000000.
    if real:
        assert case.dist_loads == cache.dists
    labels = [text.get_text() for text in window.ax_fbd.texts]
    assert ("9.200" if real else "10.563") in labels
    assert ("6.150" if real else "7.513") in labels
    assert ("9.200" if real else "10.563") in tab.tandem_position.value_label.text()
    status = tab.tandem_position.status.text()
    assert ("Posición seleccionada por capacidades" if real else "Posición por reacciones prescritas") in status
    assert ("Reacciones calculadas:" if real else "Reacciones prescritas:") in status
    assert "2.425 mm desde el segundo eje" in status
    assert "3.050 mm entre el direccional y el centro" in status
    for label, _ in tab._reaction_input_labels.values():
        assert ("Máximo admisible" if real else "Reacción prescrita") in label.text()
    assert cache.admissibility.overloaded is real
    evidence(f"clean_{real}_{automatic}", {
        "xt": tab.working_xt, "supports": cache.active_supports,
        "loads": loads_summary(cache), "points": [asdict(p) for p in cache.points],
        "status": tab.tandem_position.status.text(), "labels": labels})


def test_all_real_candidates_against_independent_constant_ei(ui, monkeypatch):
    _, window = ui
    tab = uniform_case(window, True)
    evaluations = record(window, monkeypatch, "_evaluate_real_load_candidate")
    searches = record(window, monkeypatch, "_search_real_load_tandem_position")
    tab.btn_solve.click()
    assert len(evaluations) == 185
    assert [entry[2].x_t_mm for entry in evaluations] == list(range(6200, 15401, 50))
    case = evaluations[0][1]["case"]
    # Evaluate the off-grid equivalent geometry too, without asking for a search.
    window._evaluate_real_load_candidate(tab=tab, case=case, beam_L_mm=12400., x_t=10562.4)
    rows = []
    for _, kwargs, candidate in evaluations:
        result = candidate.reaction_result
        actual = np.array([result.reacciones[k] for k in ("R_k", "R_d", "R_t")])
        reference = independent_reactions(candidate.x_t_mm)
        assert actual == pytest.approx(reference, rel=0, abs=1e-7)
        assert abs(result.Fy_total_residual) < 1e-8
        assert abs(result.M0_residual) < 1e-5
        usage = np.abs(reference) / [15000., 9200., 15800.] * 100.
        admissible = bool(np.all(reference >= 0.) and np.all(usage <= 100.))
        assert candidate.feasible is admissible
        assert candidate.max_usage_pct == pytest.approx(max(usage), abs=1e-8)
        rows.append(dict(xt=candidate.x_t_mm, xd=candidate.x_d_mm,
                         beam_L=kwargs["beam_L_mm"], reactions=actual.tolist(),
                         reference=reference.tolist(), usage_pct=usage.tolist(),
                         admissible=admissible, residual_force=result.Fy_total_residual,
                         residual_moment=result.M0_residual))
    search = searches[0][2]
    assert search.candidate_count == 185 and search.feasible_count == 0
    assert search.incompatible_count == 106 and search.overloaded_count == 185
    ranking = sorted(rows[:-1], key=lambda row: (max(row["usage_pct"]), abs(row["xt"] - 10800.)))
    assert ranking[0]["xt"] == search.candidate.x_t_mm == 9200.
    assert rows[-1]["xt"] not in [row["xt"] for row in rows[:-1]]
    evidence("grid", dict(rows=rows, best_five=ranking[:5], feasible=search.feasible_count,
                          incompatible=search.incompatible_count, overloaded=search.overloaded_count))


@pytest.mark.parametrize("real", [False, True], ids=["equivalent", "real"])
def test_actual_docx_and_visible_diagnostic_characterization(ui, monkeypatch, tmp_path, real):
    app, window = ui
    tab = uniform_case(window, real)
    searches = record(window, monkeypatch, "_search_real_load_tandem_position")
    tab.btn_solve.click()
    tab._all_boxes[0].set_collapsed(False)
    window.show()
    QTest.qWait(250)  # Let nested form/scroll layouts process their size requests.
    label = tab.tandem_position.status
    assert label.isVisible()
    assert label.height() >= label.heightForWidth(label.width())
    assert tab._diagnostic_container.isHidden()
    assert not tab.note_label.isVisible()
    captured = export_capture(window, tab, monkeypatch, tmp_path)
    assert len(searches) == int(real)  # Export reuses the same solution.
    text = "\n".join(captured["doc_paragraphs"] + [" | ".join(row) for row in captured["doc_rows"]])
    assert captured["resultados"].x_t_mm == tab.working_xt
    if real:
        assert "NO ADMISIBLE" in text
        assert "candidato diagnóstico" in tab.get_cache().note_text
        for output in (text, tab.tandem_position.status.text()):
            assert "0 de 185 posiciones admisibles. Candidato diagnóstico en 9.200 mm" in output
            assert "185 sobrecargadas; 106 incompatibles; 0 sin acreditar" in output
        assert "Gobierna el tándem: utilización 119,57 %" in text
        assert "Gobierna el tándem: utilización 120 %" in tab.tandem_position.status.text()
    else:
        assert ("x_t", "10.562,4 mm") in captured["doc_rows"]
        assert ("x_d", "7.512,4 mm") in captured["doc_rows"]
        assert "x=10.562,4 mm" in text and "x=7.512,4 mm" in text
        assert "NO ACREDITADO" in text
        assert "Posición por reacciones prescritas" in text
    for line in tab.get_cache().position_summary:
        assert line in text
    assert "offset 3075" not in text
    assert "2.425 mm desde el segundo eje" in text
    assert "3.050 mm entre el direccional y el centro" in text
    evidence(f"docx_{real}", dict(text=text, visible_status=tab.tandem_position.status.text(),
                                  hidden_notes=tab.get_cache().note_text))
    if os.environ.get("CALCULEITOR_AUDIT_OUTPUT"):
        shutil.copyfile(tmp_path / "reliability.docx",
                        Path(os.environ["CALCULEITOR_AUDIT_OUTPUT"]) / f"uniform_{real}.docx")


@pytest.mark.parametrize("real", [False, True], ids=["equivalent", "real"])
def test_two_support_control_through_button(ui, monkeypatch, real):
    _, window = ui
    tab = uniform_case(window, real, directional=False)
    searches = record(window, monkeypatch, "_search_real_load_tandem_position")
    tab.btn_solve.click()
    assert tab.working_xt == 9000.
    cache = tab.get_cache()
    assert {p.label: p.value_user for p in cache.points} == {"Rp1": 4000., "Rt": 8000.}
    assert len(cache.dists) == 1 and cache.dists[0].q_user == 1.
    if real:
        assert searches[0][2].candidate_count == 181
        assert searches[0][2].feasible_count == 1
        assert cache.admissibility.admissible
        assert "1 de 181 posiciones admisibles. Posición seleccionada en 9.000 mm" in tab.tandem_position.status.text()
    evidence(f"two_support_{real}", dict(xt=tab.working_xt,
             loads=loads_summary(cache), status=cache.admissibility.status))


def test_mode_switch_does_not_duplicate_automatic_uniform(ui):
    _, window = ui
    tab = uniform_case(window, False)
    tab.btn_solve.click()
    assert tab.tbl.rowCount() == 0  # Automatic q is not a stored manual load.
    tab.cmb_load_mode.setCurrentIndex(1)
    add_uniform(tab, 40000, 12400)
    tab.btn_solve.click()  # Explicitly request a new position after changing mode.
    assert tab.working_xt == 9200.
    assert len(tab.get_cache().dists) == 1
    tab.cmb_load_mode.setCurrentIndex(0)
    tab.btn_solve.click()
    assert tab.working_xt == 10562.4
    # Manual row is deliberately preserved; equivalent q supplies only the remainder.
    assert tab.tbl.rowCount() == 1
    loads = tab.get_cache().dists
    assert sum(d.q_user * d.Lq_mm for d in loads) == 40000.
    assert sum(d.q_user * d.Lq_mm * (d.x0_mm + d.Lq_mm / 2) for d in loads) == 248000000.
    assert tab.get_cache().equivalent_q.q_user == 0.


def test_slider_export_uses_current_position_without_old_search(ui, monkeypatch, tmp_path):
    _, window = ui
    tab = uniform_case(window, True)
    searches = record(window, monkeypatch, "_search_real_load_tandem_position")
    tab.btn_solve.click()
    tab.tandem_position.set_position_mm(10000.125)
    assert "185" not in tab.tandem_position.status.text()
    # Export immediately: the existing export path flushes the pending fixed solve.
    captured = export_capture(window, tab, monkeypatch, tmp_path)
    assert len(searches) == 1
    assert captured["resultados"].x_t_mm == tab.working_xt == 10000.125
    text = "\n".join(captured["doc_paragraphs"] + [" | ".join(r) for r in captured["doc_rows"]])
    for output in (text, tab.tandem_position.status.text()):
        assert "Posición de trabajo elegida con el slider" in output
        assert "sin nueva búsqueda" in output
        assert "posiciones admisibles" not in output
        assert "119,57" not in output
    assert "x_t = 10.000,125 mm; x_d = 6.950,125 mm" in text
    assert "x_t = 10.001 mm; x_d = 6.951 mm" in tab.tandem_position.status.text()
    assert captured["caso"].position_summary == tab.get_cache().position_summary
    assert "reacción calculada" in text
    evidence("docx_slider", dict(text=text, visible_status=tab.tandem_position.status.text()))
    if os.environ.get("CALCULEITOR_AUDIT_OUTPUT"):
        shutil.copyfile(tmp_path / "reliability.docx",
                        Path(os.environ["CALCULEITOR_AUDIT_OUTPUT"]) / "uniform_slider.docx")


@pytest.mark.parametrize("edit", ["load", "lift", "capacity", "geometry"])
def test_edits_withdraw_search_summary_and_evaluate_working_position(ui, monkeypatch, edit):
    _, window = ui
    tab = uniform_case(window, True)
    searches = record(window, monkeypatch, "_search_real_load_tandem_position")
    tab.btn_solve.click()
    assert "0 de 185" in tab.tandem_position.status.text()
    if edit == "load":
        tab.tbl.item(0, tab.COL_MAG).setText("30000")
    elif edit == "lift":
        tab.chk_axis_lift.setChecked(True)
    elif edit == "capacity":
        tab.Rt.setValue(21000)
    else:
        tab.dir_offset.setValue(2500)
    assert "posiciones admisibles" not in tab.tandem_position.status.text()
    window._flush_scheduled_replot()
    assert tab.working_xt == 9200.
    assert len(searches) == 1
    assert "Posición de trabajo: evaluación a geometría fija" in tab.tandem_position.status.text()
    assert all("posiciones admisibles" not in line for line in tab.get_cache().position_summary)
    assert tab._position_search is None


def test_undefined_capacity_and_no_calculable_candidates_remain_distinct(ui, monkeypatch):
    _, window = ui
    tab = uniform_case(window, True)
    for spin in (tab.R_front_or_kp, tab.Rd, tab.Rt):
        spin.setValue(0)
    tab.btn_solve.click()
    status = tab.tandem_position.status.text()
    assert "0 de 185" in status and "185 sin acreditar" in status
    assert "capacidad sin acreditar" in status
    assert "Gobierna" not in status  # No defined maximum, not a zero-percent certification.
    def uncomputable(**_):
        raise ValueError("Synthetic failed candidate")
    monkeypatch.setattr(window, "_evaluate_real_load_candidate", uncomputable)
    tab.btn_solve.click()
    assert tab.get_cache() is None and tab._working_solution is None
    status = tab.tandem_position.status.text()
    assert "No se pudo evaluar ninguna posicion" in status
    assert "posiciones admisibles" not in status and "Candidato diagnóstico" not in status


@pytest.mark.parametrize("kind,index", [("Escalado", 3), ("Escalado", 4),
                                        ("Escalado", 5), ("Estándar", 4), ("Estándar", 5)])
def test_historical_configuration_identifiers_and_v4_position_survive(ui, tmp_path, kind, index):
    from semi_beam.services.study_storage import save_study_file, load_study_file
    _, window = ui
    tab = uniform_case(window, True)
    tab.cmb_semi_tipo.setCurrentText(kind)
    tab.cmb_config.setCurrentIndex(index)
    tab.working_xt = 10000.125
    state = window._export_study_state()
    identifier = tab.cmb_config.currentData()
    assert "offset" in identifier and "offset" not in tab.cmb_config.currentText()
    path = tmp_path / "historical_config.sbeam"
    save_study_file(path, state)
    loaded = load_study_file(path)
    assert loaded["version"] == 5
    # Start with another configuration to detect silent fallback to index zero.
    tab.cmb_config.setCurrentIndex(0)
    window._apply_study_state(loaded)
    assert tab.cmb_config.currentData() == identifier
    assert tab.cmb_config.currentIndex() == index
    assert tab.working_xt == 10000.125
    assert tab._position_search is None
