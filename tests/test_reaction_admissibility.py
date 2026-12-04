"""F07 design checks; raw mechanical reactions are never altered."""
import math

import pytest

from semi_beam.domain.loads import PointForce
from semi_beam.engine.reaction_admissibility import (
    evaluate_reactions, evaluate_support_points, summary_lines,
    REACTION_ATOL_KGF, REACTION_RTOL,
)
from semi_beam.engine import optimizer_loads as optimizer
from semi_beam.engine.reactions import ReactionsResult


@pytest.mark.parametrize("reaction,capacity,direction,cap_state,admissible", [
    (50., 100., "upward", "within", True),
    (100., 100., "upward", "within", True),
    (math.nextafter(100., math.inf), 100., "upward", "exceeded", False),
    (0., 100., "unloaded", "within", True),
    (-0., 100., "unloaded", "within", True),
    (5e-10, 100., "near_zero", "within", True),
    (-5e-10, 100., "near_zero", "within", True),
    (-2e-9, 100., "downward", "within", False),
    (-20., 200., "downward", "within", False),
    (-20., 5., "downward", "within", False),
    (50., 0., "upward", "undefined", False),
    (50., None, "upward", "undefined", False),
    (50., -1., "upward", "undefined", False),
    (50., float("inf"), "upward", "invalid", False),
    (50., float("nan"), "upward", "invalid", False),
    (float("nan"), 100., "unknown", "unknown", False),
    (float("inf"), 100., "unknown", "unknown", False),
    (float("-inf"), 100., "unknown", "unknown", False),
    (None, 100., "unknown", "unknown", False),
    ("invalid", 100., "unknown", "unknown", False),
])
def test_design_contract(reaction, capacity, direction, cap_state, admissible):
    values, limits = {"RA": reaction}, {"RA": capacity}
    result = evaluate_reactions(values, limits)
    row, = result.supports
    assert row.direction == direction
    assert row.capacity == cap_state
    assert result.admissible is admissible
    assert values["RA"] is reaction and limits["RA"] is capacity
    if isinstance(reaction, float) and math.isfinite(reaction):
        assert row.reaction_kg == reaction  # including tiny negative, never clipped
    if direction in {"unloaded", "near_zero"}:
        assert "no acredita contacto efectivo ni estabilidad" in row.description()


@pytest.mark.parametrize("reaction,capacity", [(-20., 200.), (120., 100.), (-20., None)])
def test_confirmed_failure_is_not_hidden_by_missing_information(reaction, capacity):
    result = evaluate_reactions({"RA": reaction, "RB": 100.}, {"RA": capacity})
    assert result.unaccredited and not result.admissible
    assert result.incompatible or result.overloaded
    assert "NO ADMISIBLE" in result.status
    assert "información insuficiente" in "\n".join(summary_lines(result))


def test_missing_solution_and_local_sign_tolerance():
    result = evaluate_reactions({"RA": 50.}, {"RA": 100.}, solution_available=False)
    assert not result.admissible and result.unaccredited
    assert "Sin solución vigente" in "\n".join(summary_lines(result))
    assert evaluate_reactions({}, {}).unaccredited
    # A huge force elsewhere cannot hide tension at RA.
    result = evaluate_reactions({"RA": -.0001, "RB": 1e12}, {"RA": 1., "RB": 2e12})
    assert result.incompatible
    assert result.supports[0].tolerance_kgf == REACTION_ATOL_KGF + REACTION_RTOL*.0001


@pytest.mark.parametrize("reaction,capacity", [(-1e-8, 100.), (100.-1e-8, 100.)])
def test_unresolved_integration_uncertainty_cannot_certify(reaction, capacity):
    result = evaluate_reactions({"RA": reaction}, {"RA": capacity}, reaction_uncertainty_kgf=1e-7)
    assert result.unaccredited and not result.admissible
    assert result.supports[0].reaction_kg == reaction
    assert "incertidumbre" in result.supports[0].status
    assert "no cota rigurosa" in result.supports[0].description()


def test_only_resolved_active_supports_are_evaluated_rp2_is_load():
    result = evaluate_support_points(
        (("Rp1", 0.), ("Rt", 1000.)),
        [PointForce("Rp1", 0., 0.), PointForce("Rt", 1000., 100.), PointForce("Rp2", 1200., 100.)],
        {"Rp1": 200., "Rt": 200., "Rp2": 1.},
    )
    assert result.admissible
    assert [row.label for row in result.supports] == ["Rp1", "Rt"]
    assert result.supports[0].direction == "unloaded"


@pytest.mark.parametrize("maximize", [False, True])
def test_real_search_ranks_only_admissible_candidates(monkeypatch, maximize):
    config = optimizer.OptimizerConfig(
        L_mm=1500., support_mode="2", x_a_mm=0., x_b_mm=1000.,
        support_limits={"R_A": 5., "R_B": 200.}, loads=[PointForce("P1", 1200., 100.)])
    seen = []
    original = optimizer._evaluate_config

    def record(*args):
        candidate = original(*args)
        seen.append(candidate)
        return candidate

    monkeypatch.setattr(optimizer, "_evaluate_config", record)
    result = optimizer.search_configuration(config, maximize_margin=maximize)
    # Independent two-support statics; choose from actual evaluated positions.
    def reactions(c):
        return 100.-c.loads[0].x_mm/10., c.loads[0].x_mm/10.
    admissible = [c for c in seen if 0 <= reactions(c)[0] <= 5 and 0 <= reactions(c)[1] <= 200]
    expected = max(admissible, key=lambda c: min(1-reactions(c)[0]/5., 1-reactions(c)[1]/200.))
    assert not seen[0].feasible and seen[0].reactions.reacciones["R_A"] == -20.
    assert result.feasible and result.loads == expected.loads
    assert result.reactions.reacciones == pytest.approx(dict(zip(("R_A", "R_B"), reactions(expected))))


@pytest.mark.parametrize("maximize", [False, True])
def test_incompatible_high_score_cannot_displace_admissible(monkeypatch, maximize):
    config = optimizer.OptimizerConfig(L_mm=100., support_mode="2", x_a_mm=0., x_b_mm=100.,
                                      loads=[PointForce("P1", 0., 100.)])
    seen = []
    def controlled(config, loads, xt, offset):
        x = loads[0].x_mm
        # Selection-only fixture: independent prescribed score, not a solver.
        values = {"RA": -20. if x < 50 else 50., "RB": 120. if x < 50 else 50.}
        assessment = evaluate_reactions(values, {"RA": 200., "RB": 200.})
        candidate = optimizer.OptimizerSolution(list(loads), None, None, ReactionsResult(values, 0., 0., []),
            100. if x < 50 else 1., assessment.admissible, [], assessment)
        seen.append(candidate)
        return candidate
    monkeypatch.setattr(optimizer, "_evaluate_config", controlled)
    result = optimizer.search_configuration(config, maximize_margin=maximize)
    expected = next(c for c in seen if all(v >= 0 for v in c.reactions.reacciones.values()))
    assert result.loads == expected.loads
    assert result.feasible and result.min_margin == 1.
