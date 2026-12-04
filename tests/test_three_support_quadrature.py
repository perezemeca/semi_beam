"""Independent constant-EI references for compatibility quadrature.

Units: mm, kgf, kgf*mm; external couples CCW+, internal moment sagging+.
References integrate curvature analytically, without production diagram calls.
See docs/confiabilidad_etapa1_2026-11-16.md, section 16.
"""
from functools import partial

import numpy as np
import pytest

from semi_beam.domain.loads import DistUniform, PointForce, PointMoment
from semi_beam.engine import reactions
from semi_beam.engine.diagrams import VMDiagram, build_V_M


A = 600.
L = 2*A
EI = 21000.*1e6
KEYS = ("R_k", "R_d", "R_t")


def couple_reference(position, couple):
    """Exact integration of EI*v''=Rk*x+Rd*<x-a>-C*H(x-b).

    For b<=a, v(0)=v(a)=v(2a)=0 and equilibrium give the formula below.
    Reflection x -> 2a-x reverses the external couple for the second span.
    Vertical constraints are bilateral; rotations are free, no settlements.
    """
    if position > A:
        return couple_reference(L-position, -couple)[::-1]
    rk = couple/A*(5/4-3*position**2/(4*A*A))
    rd = couple/A-2*rk
    return np.array([rk, rd, -rk-rd])


def elastic_fields(reaction_values, position, couple, x):
    """Exact primitives from supplied reactions; only OUTER v=0 are imposed."""
    rk, rd, _ = reaction_values

    def primitive(s):
        return rk*s**3/6+rd*max(s-A, 0)**3/6-couple*max(s-position, 0)**2/2

    constant = -primitive(L)/L
    slope = (rk*x*x/2+rd*max(x-A, 0)**2/2-couple*max(x-position, 0)+constant)/EI
    displacement = (primitive(x)+constant*x)/EI
    return np.array([displacement, slope])


def solve(loads):
    result = reactions.solve_reactions_3support(L, 0, A, L, loads)
    values = np.array([result.reacciones[key] for key in KEYS])
    return result, values


@pytest.mark.parametrize("couple", [20000., -20000.], ids=["CCW", "CW"])
@pytest.mark.parametrize("position", [0., 300., 317.3, 599.999, 600., 600.001, 882.7, 900., 1200.])
def test_couple_against_analytic_reactions_and_compatibility(position, couple):
    # 317.3 and 882.7 are not nodes of the former unloaded 5-mm grid.
    # Both grids explicitly insert each couple: a node alone did not cure the jump.
    result, values = solve([PointMoment("M1", position, couple)])
    expected = couple_reference(position, couple)
    np.testing.assert_allclose(values, expected, rtol=1e-11, atol=1e-9)
    assert sum(values) == pytest.approx(0, abs=1e-9)
    assert values[1]*A+values[2]*L+couple == pytest.approx(0, abs=1e-6)
    assert result.Fy_total_residual == pytest.approx(0, abs=1e-9)
    assert result.M0_residual == pytest.approx(0, abs=1e-6)
    # The central displacement is NOT a constraint in elastic_fields.
    assert elastic_fields(values, position, couple, A)[0] == pytest.approx(0, abs=1e-11)
    for x in (0., 200., A, 1000., L):
        actual_fields = elastic_fields(values, position, couple, x)
        expected_fields = elastic_fields(expected, position, couple, x)
        np.testing.assert_allclose(actual_fields, expected_fields, rtol=1e-11, atol=1e-12)
    # A couple changes curvature, not displacement or rotation across a section.
    # Check both one-sided analytic primitives of the returned moment solution.
    for x in {position, A}:
        if 0 < x < L:
            left = elastic_fields(values, position, couple, np.nextafter(x, -np.inf))
            right = elastic_fields(values, position, couple, np.nextafter(x, np.inf))
            assert right[0]-left[0] == pytest.approx(0, abs=1e-11)
            assert right[1]-left[1] == pytest.approx(0, abs=1e-12)

    diagram = build_V_M(
        beam_L_mm=L,
        point_forces=[PointForce(label, x, value) for label, x, value
                      in zip(("Rk", "Rd", "Rt"), (0, A, L), values)],
        dist_loads=[], moments=[PointMoment("M1", position, couple)])
    left = np.nextafter(position, -np.inf)
    expected_left = expected[0]*position+expected[1]*max(position-A, 0)
    assert diagram.eval_M(left) == pytest.approx(expected_left, rel=1e-11, abs=1e-6)
    assert diagram.eval_M(position) == pytest.approx(expected_left-couple, rel=1e-11, abs=1e-6)
    assert diagram.eval_M(position)-diagram.eval_M(left) == pytest.approx(-couple, abs=1e-6)
    force_jump = sum(value for x, value in zip((0, A, L), values) if position == x)
    assert diagram.eval_V(position)-diagram.eval_V(left) == pytest.approx(force_jump, abs=1e-9)
    assert diagram.eval_M(0) == pytest.approx(-couple if position == 0 else 0, abs=1e-6)
    assert diagram.eval_M(np.nextafter(L, 0)) == pytest.approx(couple if position == L else 0, abs=1e-6)
    assert diagram.eval_M(L) == pytest.approx(0, abs=1e-6)


def force_case(kind):
    """Closed forms derived from curvature compatibility, independent of solver."""
    if kind == "point":
        # P at a/2: integrate -P*<x-a/2>^3/6 in EI*v.
        return [PointForce("P1", A/2, 100)], np.array([13/32, 11/16, -3/32])*100
    if kind == "uniform":
        return [DistUniform("q1", 0, L, .1)], np.array([3/8, 5/4, 3/8])*.1*A
    assert kind == "partial"
    # For a point P at x<=a, reaction influence coefficients are
    # [1-5t/4+t^3/4, 3t/2-t^3/2, -t/4+t^3/4], t=x/a.
    # Integrating these polynomials against q dx gives the partial UDL result.
    def primitive(x):
        return np.array([x-5*x*x/(8*A)+x**4/(16*A**3),
                         3*x*x/(4*A)-x**4/(8*A**3),
                         -x*x/(8*A)+x**4/(16*A**3)])
    return [DistUniform("q1", 200, 250, .2)], .2*(primitive(450)-primitive(200))


@pytest.mark.parametrize("kind", ["point", "uniform", "partial"])
def test_force_only_three_support_references(kind):
    loads, expected = force_case(kind)
    result, values = solve(loads)
    np.testing.assert_allclose(values, expected, rtol=1e-11, atol=1e-9)
    assert result.Fy_total_residual == pytest.approx(0, abs=1e-9)
    assert result.M0_residual == pytest.approx(0, abs=1e-6)


@pytest.mark.parametrize("couple", [20000., -20000.])
def test_couple_point_and_partial_uniform_superposition(couple):
    point, expected_point = force_case("point")
    uniform, expected_uniform = force_case("partial")
    moments = [PointMoment("M1", 317.3, couple)]
    result, combined = solve(point+uniform+moments)
    expected = expected_point+expected_uniform+couple_reference(317.3, couple)
    np.testing.assert_allclose(combined, expected, rtol=1e-11, atol=1e-9)
    # Separate calls have different integration grids, unlike the earlier F01 test.
    separate = solve(point)[1]+solve(uniform)[1]+solve(moments)[1]
    np.testing.assert_allclose(combined, separate, rtol=1e-11, atol=1e-9)
    assert result.Fy_total_residual == pytest.approx(0, abs=1e-9)
    assert result.M0_residual == pytest.approx(0, abs=1e-6)


@pytest.mark.parametrize("subdivisions", [2, 7, 120])
def test_piecewise_exactness_does_not_depend_on_grid_or_plot(monkeypatch, subdivisions):
    original_grid = reactions._integration_grid
    monkeypatch.setattr(reactions, "_integration_grid", partial(original_grid, n_per_segment=subdivisions))

    def forbidden_plot_sample(*args, **kwargs):
        pytest.fail("Compatibility must not consume the drawing samples")

    monkeypatch.setattr(VMDiagram, "sample", forbidden_plot_sample)
    loads, expected = force_case("partial")
    _, values = solve(loads+[PointMoment("M1", 882.7, -20000)])
    np.testing.assert_allclose(values, expected+couple_reference(882.7, -20000), rtol=1e-11, atol=1e-9)
