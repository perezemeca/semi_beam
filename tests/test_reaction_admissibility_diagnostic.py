"""F07 regressions converted from the diagnostic omission tests in plan §30.

Independent statics: RB=P*(x-a)/(b-a), RA=P-RB, upward reactions,
downward P, kgf and mm. Existing capacity flags are deliberately described
as arithmetic only. The confirmed design contract now excludes downward
reactions; this does not solve contact or change the bilateral equations.
"""
import math

import pytest

from semi_beam.domain.loads import PointForce
from semi_beam.engine.optimizer_loads import OptimizerConfig, _evaluate_config
from semi_beam.engine.reactions import solve_reactions_2support
from test_reliability_stage1_ui import ui, prepare_semi, export_capture


@pytest.mark.parametrize("x,ra,rb", [
    (500., 50., 50.),
    (1200., -20., 120.),
    (1000., 0., 100.),
    (999.999, .0001, 99.9999),
    (1000.001, -.0001, 100.0001),
    (1000.00000001, -1e-9, 100.000000001),
])
def test_signed_reactions_and_zero_without_clipping(x, ra, rb):
    result = solve_reactions_2support(1500., (0., 1000.), [PointForce("P1", x, 100.)])
    # Absolute 1e-12 kgf at a 100 kgf scale; 1e-8 kgf*mm for moment sums.
    assert result.reacciones == pytest.approx({"R_A": ra, "R_B": rb}, rel=0, abs=1e-12)
    assert result.Fy_total_residual == pytest.approx(0., abs=1e-12)
    assert result.M0_residual == pytest.approx(0., abs=1e-8)
    assert bool(result.notes) == (ra < 0)  # Current warning has no zero tolerance.


@pytest.mark.parametrize("front_limit,rear_limit,feasible,margin,usage,real_feasible", [
    (200., 200., False, .4, 60., False),
    (5., 200., False, .4, 400., False),
    (200., 100., False, -.2, 120., False),
    (0., 0., False, math.inf, 0., False),
])
def test_both_searches_apply_confirmed_upward_design_contract(
    ui, front_limit, rear_limit, feasible, margin, usage, real_feasible,
):
    _, window = ui
    tab = prepare_semi(window, real=True)
    tab.R_front_or_kp.setValue(front_limit)
    tab.Rt.setValue(rear_limit)
    config = OptimizerConfig(
        L_mm=1500., support_mode="2", x_a_mm=0., x_b_mm=1000.,
        support_limits={"R_A": front_limit, "R_B": rear_limit},
        loads=[PointForce("P1", 1200., 100.)],
    )
    evaluated = _evaluate_config(config, config.loads, None, None)
    assert evaluated.reactions.reacciones == pytest.approx({"R_A": -20., "R_B": 120.})
    assert evaluated.feasible is feasible
    assert evaluated.admissibility.incompatible
    assert evaluated.min_margin == pytest.approx(margin)
    real_usage, real_flag, _ = window._real_load_candidate_usage(
        tab=tab, support_points=[PointForce("Rp1", 0., -20.), PointForce("Rt", 1000., 120.)],
    )
    assert real_usage == pytest.approx(usage)
    assert real_flag is real_feasible


def test_ui_real_search_and_docx_keep_tension_with_incompatibility(ui, monkeypatch, tmp_path):
    _, window = ui
    tab = prepare_semi(window, real=True, xk=1500.)
    tab.R_front_or_kp.setValue(200.)
    tab.Rt.setValue(200.)
    tab.tbl.item(0, tab.COL_MAG).setText("100")
    tab.tbl.item(0, tab.COL_POS).setText("0")
    assert tab._validate_required_inputs() == []
    window._solve_for_tab(tab)
    cache = tab.get_cache()
    reactions = {p.label: p.value_user for p in cache.points if p.label in {"Rp1", "Rt"}}
    # Search x_t in [6000,15000]. P at zero, pin at 1500:
    # Rt=-150000/(x_t-1500); |Rp1|=100+150000/(x_t-1500).
    # Equal capacities => strictly decreasing max usage, hence endpoint 15000.
    expected = {"Rp1": 1000./9., "Rt": -100./9.}
    assert reactions == pytest.approx(expected, rel=1e-12, abs=1e-10)
    assert "0/181 posiciones admisibles" in cache.note_text
    assert "181 incompatibles" in cache.note_text
    assert "candidato diagnóstico" in cache.note_text
    assert cache.admissibility.incompatible and not cache.admissibility.admissible
    assert "negativa" in cache.note_text
    assert window._reaction_limit_usages(tab, cache.points)[1].exceeded is False

    captured = export_capture(window, tab, monkeypatch, tmp_path)
    assert captured["resultados"].x_t_mm == pytest.approx(15000.)
    assert captured["resultados"].residual_Fy == pytest.approx(0., abs=1e-10)
    assert captured["resultados"].residual_M0 == pytest.approx(0., abs=1e-7)
    assert any(label == "Rt" and "R=-11.11 kg" in value
               for label, value in captured["caso"].apoyos)
    text = "\n".join(captured["doc_paragraphs"] + [" | ".join(r) for r in captured["doc_rows"]])
    assert "R=-11.11 kg" in text
    assert "Capacidad admisible Rt" in text
    assert captured["media_count"] > 0
    # Former diagnostic expected no verdict: now the unchanged mathematical
    # result is explicitly incompatible, in both current UI and actual DOCX.
    assert captured["caso"].admissibility == cache.admissibility
    assert "NO ADMISIBLE" in text
    assert "reacción descendente incompatible" in text
    assert "no constituye aprobación del conjunto" in text
