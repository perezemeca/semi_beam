"""F16 diagnostics: explicit loads, not an automatic tare accounting feature.

Independent statics in kgf/mm, supports 0/12000:
base W=10000, M0=6000*3000+4000*7000=46e6;
added W=5200 at 6000 => delta RA=delta RB=2600.
Force/moment tolerances 1e-8 kgf / 1e-5 kgf mm cover floating arithmetic
at these scales, not physical allowances. Passing confirms the contract only.
"""
import json
import re

import pytest

import semi_beam.ui.main_window as mw
from semi_beam.services.study_storage import load_study_file, save_study_file
from test_reliability_stage1_ui import export_capture, prepare_semi, ui


def test_lambert_explicit_tare_fixed_candidate_section_reopen_and_docx(ui, monkeypatch, tmp_path):
    _, window = ui
    tab = prepare_semi(window, real=True, xk=0)
    tab.cmb_config.setCurrentText("3 ejes conv — Rt 22200")
    assert tab.cmb_config.currentText() == "3 ejes conv — Rt 22200"
    assert tab.Rt.value() == 22200  # Configuration default, not a runtime mass subtraction.
    tab.R_front_or_kp.setValue(15000)
    tab.chk_axis_lift.setChecked(False)
    tab.tbl.item(0, tab.COL_MAG).setText("6000")
    tab._add_load_row(load_type="Puntual")
    tab.tbl.item(1, tab.COL_MAG).setText("4000")
    tab.tbl.item(1, tab.COL_POS).setText("7000")
    panel = tab.section_panel
    panel.tbl.item(1, panel.COL_X).setText("16000")

    # Record the actual solver input without substituting the solver or search.
    solver_calls, candidates = [], []
    original_solver = mw.solve_reactions_2support
    original_candidate = window._evaluate_real_load_candidate

    def record_solver(L, supports, loads):
        solver_calls.append((L, tuple(supports), tuple(loads)))
        return original_solver(L, supports, loads)

    def record_candidate(**kwargs):
        candidate = original_candidate(**kwargs)
        candidates.append(candidate)
        return candidate

    monkeypatch.setattr(mw, "solve_reactions_2support", record_solver)
    monkeypatch.setattr(window, "_evaluate_real_load_candidate", record_candidate)

    observations = []

    def resolve(weight, moment):
        solver_calls.clear()
        candidates.clear()
        assert tab._validate_required_inputs() == []
        tab.btn_solve.click()  # Actual signal path.
        fixed = next(c for c in candidates if c.x_t_mm == 12000)
        rb = moment / 12000
        assert fixed.reaction_result.reacciones == pytest.approx(
            {"R_A": weight-rb, "R_B": rb}, rel=0, abs=1e-8)
        assert abs(fixed.reaction_result.Fy_total_residual) < 1e-8
        assert abs(fixed.reaction_result.M0_residual) < 1e-5
        assert fixed.x_d_mm is None and fixed.lift_load is None
        loads = next(loads for _, supports, loads in solver_calls if supports == (0., 12000.))
        parsed = tab.parse_inputs()
        assert loads == tuple([*parsed[1], *parsed[2], *parsed[3]])
        cache = tab.get_cache()
        assert cache is not None and cache.equivalent_q is None
        assert len(cache.active_supports) == 2
        assert {r.label: r.limit_kg for r in cache.admissibility.supports} == {
            "Rp1": 15000., "Rt": 22200.}
        # Independent enumeration, including the current tie-break criterion.
        refs = []
        for x in range(6000, 15001, 50):
            b = moment/x
            a = weight-b
            if 0 <= a <= 15000 and 0 <= b <= 22200:
                refs.append((max(a/15000, b/22200), abs(x-10500), x, a, b))
        chosen = min(refs)
        forces = {p.label: p for p in cache.points}
        assert forces["Rt"].x_mm == chosen[2]
        assert (forces["Rp1"].value_user, forces["Rt"].value_user) == pytest.approx(chosen[3:], rel=0, abs=1e-8)
        observations.append({"weight": weight, "fixed_RA": weight-rb, "fixed_RB": rb,
                             "selected_xt": chosen[2], "selected_RA": chosen[3], "selected_RB": chosen[4]})
        return fixed.reaction_result.reacciones, loads, cache

    before, _, _ = resolve(10000., 46_000_000.)
    # Lambert inputs: 25500-3300=22200 net maximum, 8500-3300=5200 tare on beam.
    assert 25500-3300 == 22200 and 8500-3300 == 5200
    tab._add_load_row(load_type="Distribuida")
    for column, value in ((tab.COL_MAG, 5200), (tab.COL_POS, 6000), (tab.COL_LEN, 8000)):
        tab.tbl.item(2, column).setText(str(value))
    after, loads, cache = resolve(15200., 77_200_000.)
    assert [after[key]-before[key] for key in ("R_A", "R_B")] == pytest.approx([2600., 2600.], rel=0, abs=1e-8)
    assert len(cache.dists) == 1
    dist = cache.dists[0]
    assert (dist.x0_mm, dist.Lq_mm, dist.q_user) == (2000., 8000., .65)
    samples = [tab.get_diag().eval_M(x) for x in (0., 3000., 6000., 9000., 12000.)]
    for row in range(panel.tbl.rowCount()):
        panel.tbl.item(row, panel.COL_HWEB).setText("600")
    _, edited_loads, _ = resolve(15200., 77_200_000.)
    assert edited_loads == loads
    assert [tab.get_diag().eval_M(x) for x in (0., 3000., 6000., 9000., 12000.)] == pytest.approx(samples, rel=0, abs=1e-5)

    path = tmp_path / "lambert_explicit_tare.sbeam"
    save_study_file(path, window._export_study_state())
    tab.tbl.setRowCount(0)
    window._apply_study_state(load_study_file(path))
    assert [tab.tbl.item(2, c).text() for c in (tab.COL_MAG, tab.COL_POS, tab.COL_LEN)] == ["5200", "6000", "8000"]
    _, restored_loads, _ = resolve(15200., 77_200_000.)
    assert restored_loads == loads
    captured = export_capture(window, tab, monkeypatch, tmp_path)
    assert captured["resultados"].q_user_kgmm is None
    assert captured["resultados"].x_t_mm == observations[-1]["selected_xt"]
    assert {r.label: r.limit_kg for r in captured["caso"].admissibility.supports} == {"Rp1": 15000., "Rt": 22200.}
    rows = [row for row in captured["doc_rows"] if len(row) == 2]  # Actual DOCX.
    distribution = next(text for label, text in rows if label == "q1")
    # Positions use Spanish grouping/decimals; density keeps its existing format.
    position = r"(\d{1,3}(?:\.\d{3})*(?:,\d+)?)"
    match = re.fullmatch(rf"q: x0={position} mm; L={position} mm; q=([\d.]+) kg/mm", distribution)
    assert match
    x0, length = (float(value.replace(".", "").replace(",", ".")) for value in match.groups()[:2])
    density = float(match[3])
    assert (x0, length, density) == (2000., 8000., .65)
    exported_points = [float(re.search(r"; P=([\d.]+) kg$", text)[1])
                       for label, text in rows if label in ("P1", "P2")]
    assert sorted(exported_points) == [4000., 6000.]
    assert sum(exported_points)+length*density == 15200.
    assert captured["media_count"] > 0
    print("F16 Lambert " + json.dumps(observations))


def test_equal_point_rows_are_separate_actions_not_detected_physical_duplicates(ui):
    _, window = ui
    tab = prepare_semi(window, real=True, xk=0)
    tab.tbl.item(0, tab.COL_MAG).setText("5200")
    tab.tbl.item(0, tab.COL_POS).setText("6000")
    tab._add_load_row(load_type="Puntual")
    tab.tbl.item(1, tab.COL_MAG).setText("5200")
    tab.tbl.item(1, tab.COL_POS).setText("6000")
    tab.btn_solve.click()
    cache = tab.get_cache()
    assert cache is not None
    manual = [p for p in cache.points if p.label in ("P1", "P2")]
    assert len(manual) == 2 and sum(p.value_user for p in manual) == 10400
    supports = {p.label: p for p in cache.points if p.label in ("Rp1", "Rt")}
    rb = 10400*6000/supports["Rt"].x_mm
    assert (supports["Rp1"].value_user, supports["Rt"].value_user) == pytest.approx(
        (10400-rb, rb), rel=0, abs=1e-8)
    # Same numeric rows may mean separate physical items. No duplicate identity exists.


def test_equivalent_balance_absorbs_manual_tare_without_identifying_payload(ui):
    _, window = ui
    tab = prepare_semi(window, real=False, xk=0)
    tab.R_front_or_kp.setValue(15000)
    tab.Rt.setValue(22200)
    tab.chk_axis_lift.setChecked(False)
    tab.tbl.item(0, tab.COL_MAG).setText("6000")
    tab._add_load_row(load_type="Puntual")
    tab.tbl.item(1, tab.COL_MAG).setText("4000")
    tab.tbl.item(1, tab.COL_POS).setText("7000")
    for tare in (0., 5200.):
        if tare:
            tab._add_load_row(load_type="Distribuida")
            for column, value in ((tab.COL_MAG, tare), (tab.COL_POS, 6000), (tab.COL_LEN, 8000)):
                tab.tbl.item(2, column).setText(str(value))
        tab.btn_solve.click()
        cache = tab.get_cache()
        assert cache is not None
        q = cache.equivalent_q
        # Sum R=37200. Manual forces=10000+tare. Missing resultant is the balance.
        expected_q = (37200-10000-tare)/12000
        assert (q.x0_mm, q.Lq_mm) == (0., 12000.)
        assert q.q_user == pytest.approx(expected_q, rel=0, abs=1e-12)
        assert len(cache.dists) == (2 if tare else 1)
        assert 10000+sum(d.q_user*d.Lq_mm for d in cache.dists) == pytest.approx(37200., rel=0, abs=1e-8)
        # Added tare and removed equivalent resultant have the same centroid here.
        xt = (46_000_000.+27200*6000)/22200
        forces = {p.label: p for p in cache.points}
        assert forces["Rt"].x_mm == pytest.approx(xt, rel=0, abs=1e-8)
        assert (forces["Rp1"].value_user, forces["Rt"].value_user) == (15000., 22200.)
