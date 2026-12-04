"""F15: select the best evaluated candidate, not a claimed global optimum.

Real two-support references: P=100 kgf downward, L=1000 mm,
RA=P*(1-x/L), RB=P*x/L. Margins are dimensionless. Expected selection
is computed independently over the recorded evaluations, never from the
optimizer's best/local_best variables or its margin helper.
"""
from dataclasses import replace

import pytest

import semi_beam.engine.optimizer_loads as optimizer
from semi_beam.domain.loads import PointForce
from semi_beam.engine.reactions import ReactionsResult


def point_config(*, position=0., limits=(40., 30.)):
    return optimizer.OptimizerConfig(
        L_mm=1000., support_mode="2", x_a_mm=0., x_b_mm=1000.,
        support_limits=dict(zip(("R_A", "R_B"), limits)),
        loads=[PointForce("P1", position, 100.)],
    )


def record_evaluations(monkeypatch):
    seen = []
    evaluate = optimizer._evaluate_config

    def record(*args, **kwargs):
        result = evaluate(*args, **kwargs)
        seen.append(result)
        return result

    monkeypatch.setattr(optimizer, "_evaluate_config", record)
    return seen


def analytic_margin(candidate, limits):
    x = candidate.loads[0].x_mm
    reactions = (100.*(1.-x/1000.), 100.*x/1000.)
    return min((limit-force)/limit if limit > 0 else float("inf")
               for force, limit in zip(reactions, limits))


@pytest.mark.parametrize("maximize", [False, True])
@pytest.mark.parametrize("limits,position,expected_x,feasible", [
    ((40., 30.), 0., 430., False),  # F15: coarse winner 400, refined winner 430.
    ((80., 60.), 0., 430., True),   # Several feasible candidates after infeasible ones.
    ((100., 100.), 0., 500., True), # Initial feasible is still improved; no early exit.
    ((50., 50.), 500., 500., True), # No improvement over initial.
    ((0., 0.), 123., 123., False),  # F07: unconfigured capacity, same infinite-margin tie.
])
def test_real_search_selects_best_observed_analytic_margin(
    monkeypatch, maximize, limits, position, expected_x, feasible,
):
    config = point_config(position=position, limits=limits)
    seen = record_evaluations(monkeypatch)
    result = optimizer.search_configuration(config, maximize_margin=maximize)
    # max is stable: exact ties retain the first recorded candidate (initial
    # or first improvement in ascending grid order), as the strict > contract.
    expected = max(seen, key=lambda candidate: analytic_margin(candidate, limits))
    assert result.loads == expected.loads
    assert result.loads[0].x_mm == expected_x
    assert result.min_margin == pytest.approx(analytic_margin(expected, limits), rel=0, abs=1e-12)
    assert result.feasible is feasible
    assert result.reactions.reacciones == pytest.approx(
        {"R_A": 100.-expected_x/10., "R_B": expected_x/10.}, rel=0, abs=1e-10)
    assert abs(result.reactions.Fy_total_residual) < 1e-10
    assert abs(result.reactions.M0_residual) < 1e-7
    if not feasible:
        assert not any(candidate.feasible for candidate in seen)
        assert any(candidate.loads[0].x_mm == 400. for candidate in seen)
        assert "No se encontró una configuración factible" in result.notes[-1]
    elif limits == (80., 60.):
        assert not seen[0].feasible
        first_feasible = next(candidate for candidate in seen if candidate.feasible)
        assert analytic_margin(result, limits) > analytic_margin(first_feasible, limits)
    elif limits == (100., 100.):
        assert seen[0].feasible
        assert result.min_margin > seen[0].min_margin


@pytest.mark.parametrize("maximize", [False, True])
def test_controlled_selection_updates_after_a_later_coordinate(monkeypatch, maximize):
    config = replace(point_config(), L_mm=100., loads=[PointForce("P1", 0, 1), PointForce("P2", 0, 1)])
    seen = []

    def evaluate(config, loads, xt, offset):
        x, y = (load.x_mm for load in loads)
        score = -1.-(100.-x)/100.-(100.-y)/100.
        result = optimizer.OptimizerSolution(list(loads), xt, offset,
            ReactionsResult({}, 0., 0., []), score, False, [])
        seen.append(result)
        return result

    monkeypatch.setattr(optimizer, "_evaluate_config", evaluate)
    result = optimizer.search_configuration(config, maximize_margin=maximize)
    # Independent ranking of the actual evaluated positions, not the stub's score.
    expected = max(seen, key=lambda candidate: sum(load.x_mm for load in candidate.loads))
    assert result.loads == expected.loads
    assert [load.x_mm for load in result.loads] == [100., 100.]
    assert result.min_margin == -1. and not result.feasible


@pytest.mark.parametrize("maximize", [False, True])
@pytest.mark.parametrize("initial,expected", [(0., 400.), (450., 450.)])
def test_equal_scores_keep_incumbent_then_first_grid_improvement(monkeypatch, maximize, initial, expected):
    config = replace(point_config(position=initial), refine_step_mm=50.)
    seen = record_evaluations(monkeypatch)
    result = optimizer.search_configuration(config, maximize_margin=maximize)
    winner = max(seen, key=lambda candidate: analytic_margin(candidate, (40., 30.)))
    assert result.loads == winner.loads
    assert result.loads[0].x_mm == expected
    assert result.min_margin == -.5 and not result.feasible


@pytest.mark.parametrize("maximize", [False, True])
def test_real_three_support_search_selects_best_recorded_margin(monkeypatch, maximize):
    # Internal fixed-support search benchmark; EI-constant solver remains active.
    config = optimizer.OptimizerConfig(
        L_mm=1000., support_mode="3", x_k_mm=0., x_t_mm=1000., offset_mm=500.,
        x_t_min_mm=1000., x_t_max_mm=1000., offset_min_mm=500., offset_max_mm=500.,
        support_limits={"R_k": 10., "R_d": 30., "R_t": 10.},
        loads=[PointForce("P1", 0., 100.)],
    )
    seen = record_evaluations(monkeypatch)
    result = optimizer.search_configuration(config, maximize_margin=maximize)

    def score(candidate):
        return min(1.-force/config.support_limits[name]
                   for name, force in candidate.reactions.reacciones.items())

    expected = max(seen, key=score)
    assert not any(candidate.feasible for candidate in seen)
    assert result.loads == expected.loads
    assert result.min_margin == pytest.approx(score(expected), rel=0, abs=1e-12)
    assert not result.feasible
    assert abs(result.reactions.Fy_total_residual) < 1e-10
    assert abs(result.reactions.M0_residual) < 1e-7


@pytest.mark.parametrize("cancel_after_progress", [False, True])
def test_cancellation_raises_instead_of_returning_partial_candidate(monkeypatch, cancel_after_progress):
    seen = record_evaluations(monkeypatch)
    progress = []
    with pytest.raises(RuntimeError, match="cancelada"):
        optimizer.search_configuration(
            point_config(), progress_callback=lambda *args: progress.append(args),
            is_cancelled=lambda: bool(progress) if cancel_after_progress else True,
        )
    assert len(progress) == int(cancel_after_progress)
    # Cancellation is checked between variables; the initial evaluation precedes
    # the first check. It is not a per-candidate interruption contract.
    assert len(seen) > 1 if cancel_after_progress else len(seen) == 1


def test_work_limit_keeps_best_observed_without_claiming_global_optimum(monkeypatch):
    config = replace(point_config(), L_mm=100., loads=[PointForce("P1", 0, 1), PointForce("P2", 0, 1)])
    seen, progress = [], []

    def evaluate(config, loads, xt, offset):
        x, y = (load.x_mm for load in loads)
        # The coarse pass stalls. All three allowed refinement passes improve,
        # but the work budget ends before reaching the best grid pair.
        score = -100000.+x+y-(x-y)**2/20.
        result = optimizer.OptimizerSolution(list(loads), xt, offset,
            ReactionsResult({}, 0., 0., []), score, False, [])
        seen.append(result)
        return result

    monkeypatch.setattr(optimizer, "_evaluate_config", evaluate)
    result = optimizer.search_configuration(config, maximize_margin=True,
        progress_callback=lambda *args: progress.append(args))
    expected = max(seen, key=lambda candidate: sum(load.x_mm for load in candidate.loads)
                   -(candidate.loads[0].x_mm-candidate.loads[1].x_mm)**2/20.)
    assert result.loads == expected.loads
    assert len(progress) == 2*(1+3)
    assert [load.x_mm for load in result.loads] == [50., 60.]
    assert result.min_margin < -100000.+100.+100.  # Unevaluated grid pair (100,100).
    assert not result.feasible
    assert "No se encontró" in result.notes[-1]
