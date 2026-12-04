"""F02: trace the normal UI action against independent two-support statics.

These are finite-grid selection references, not global optimization claims.
Force tolerance 1e-8 kgf and moment tolerance 1e-5 kgf mm allow only floating
arithmetic error at the 1e4 kgf / 4.6e7 kgf mm scales of these examples.
"""
import pytest

from test_reliability_stage1_ui import ui, prepare_semi


@pytest.mark.parametrize("front_max,group_max,expected_x,expected_count", [
    (7000., 6000., 9950., 147),
    (1000., 1000., 9200., 0),
], ids=["ex_real_search", "ex_real_over"])
def test_real_load_button_selects_current_search_or_diagnostic(
    ui, monkeypatch, front_max, group_max, expected_x, expected_count,
):
    _, window = ui
    tab = prepare_semi(window, real=True, xk=0)
    tab.R_front_or_kp.setValue(front_max)
    tab.Rt.setValue(group_max)
    tab.tbl.item(0, tab.COL_MAG).setText("6000")
    tab._add_load_row(load_type="Puntual")
    tab.tbl.item(1, tab.COL_MAG).setText("4000")
    tab.tbl.item(1, tab.COL_POS).setText("7000")
    calls = {"solve": [], "search": [], "evaluate": []}

    def record(name, original):
        def wrapped(*args, **kwargs):
            result = original(*args, **kwargs)
            calls[name].append(result)
            return result
        return wrapped

    for name, method in (
        ("solve", "_solve_real_loads_equilibrium"),
        ("search", "_search_real_load_tandem_position"),
        ("evaluate", "_evaluate_real_load_candidate"),
    ):
        monkeypatch.setattr(window, method, record(name, getattr(window, method)))

    def obsolete(*args, **kwargs):
        pytest.fail("The real-load button must not use the legacy/equivalent solver")

    monkeypatch.setattr(window, "_solve_real_loads_equilibrium_legacy_unused", obsolete)
    monkeypatch.setattr("semi_beam.ui.main_window.solve_equilibrium", obsolete)
    tab.btn_solve.click()  # Exercise the real clicked connection, not the handler alone.

    assert len(calls["solve"]) == len(calls["search"]) == 1
    candidates = calls["evaluate"]
    assert [c.x_t_mm for c in candidates] == list(range(6000, 15001, 50))
    # Independent equilibrium: RA + RB = 10000; RB*x = 6000*3000 + 4000*7000.
    references = []
    for candidate in candidates:
        x = candidate.x_t_mm
        rb = 46_000_000. / x
        ra = 10000. - rb
        assert candidate.reaction_result.reacciones == pytest.approx(
            {"R_A": ra, "R_B": rb}, rel=0, abs=1e-8)
        assert abs(candidate.reaction_result.Fy_total_residual) < 1e-8
        assert abs(candidate.reaction_result.M0_residual) < 1e-5
        assert abs(ra + rb - 10000.) < 1e-8
        assert abs(rb * x - 46_000_000.) < 1e-5
        admissible = 0 <= ra <= front_max and 0 <= rb <= group_max
        usage = max(abs(ra) / front_max, abs(rb) / group_max) * 100.
        references.append((x, usage, admissible))
        assert candidate.feasible is admissible
        assert candidate.max_usage_pct == pytest.approx(usage, rel=0, abs=1e-10)
    feasible = [r for r in references if r[2]]
    expected = min(feasible or references, key=lambda r: (r[1], abs(r[0] - 10500.)))
    assert expected[0] == expected_x
    search = calls["search"][0]
    assert search.candidate.x_t_mm == expected_x
    assert search.candidate_count == 181
    assert search.feasible_count == len(feasible) == expected_count
    # The independent fixed geometry remains valid regardless of capacities.
    at_8000 = next(c for c in candidates if c.x_t_mm == 8000.)
    assert at_8000.reaction_result.reacciones == pytest.approx(
        {"R_A": 4250., "R_B": 5750.}, rel=0, abs=1e-8)
    cache = tab.get_cache()
    assert cache is not None
    assert next(p.x_mm for p in cache.points if p.label == "Rt") == expected_x
    assert cache.admissibility.admissible is bool(expected_count)
    assert f"{expected_count}/181 posiciones admisibles" in cache.note_text
    assert ("candidato diagnóstico" in cache.note_text) is (expected_count == 0)
    if not expected_count:
        assert cache.admissibility.overloaded
        assert "no admisible o no acreditado" in cache.note_text
