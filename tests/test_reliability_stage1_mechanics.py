"""Independent references for reliability stage 1; units: mm, kgf, kgf*mm.

Known defects use strict xfail. No expected value calls the production solver.
The finite-element oracle uses cubic Hermite displacement elements (energy
formulation), rather than the production force-method/trapezoidal integration.
See docs/confiabilidad_etapa1_2026-11-16.md for hypotheses and tolerances.
"""
import numpy as np
import pytest

from semi_beam.domain.loads import DistUniform, PointForce, PointMoment
from semi_beam.engine.deflection import compute_total_deflection
from semi_beam.engine.diagrams import build_V_M
from semi_beam.engine.reactions import solve_reactions_2support, solve_reactions_3support
from semi_beam.sections.i_section import ISection


def solved_diagram(length, supports, loads):
    """System under test only: never used to obtain expected values."""
    result = solve_reactions_2support(length, supports, loads)
    points = [load for load in loads if isinstance(load, PointForce)]
    points += [PointForce("RA", supports[0], result.reacciones["R_A"]),
               PointForce("RB", supports[1], result.reacciones["R_B"])]
    diagram = build_V_M(
        beam_L_mm=length, point_forces=points,
        dist_loads=[load for load in loads if isinstance(load, DistUniform)],
        moments=[load for load in loads if isinstance(load, PointMoment)])
    return result, diagram


@pytest.mark.parametrize("loads,supports,reactions,xs,expected_v,expected_m", [
    ([PointForce("P1", 500, 100)], (0, 1000), (50, 50),
     [0, 250, 500, 750, 1000], [50, 50, -50, -50, 0], [0, 12500, 25000, 12500, 0]),
    ([PointForce("P1", 250, 100)], (0, 1000), (75, 25),
     [0, 250, 500, 1000], [75, -25, -25, 0], [0, 18750, 12500, 0]),
    ([DistUniform("q1", 0, 1000, .1)], (0, 1000), (50, 50),
     [0, 250, 500, 1000], [50, 25, 0, 0], [0, 9375, 12500, 0]),
    ([DistUniform("q1", 200, 400, .2)], (0, 1000), (48, 32),
     [0, 200, 400, 600, 1000], [48, 48, 8, -32, 0], [0, 9600, 15200, 12800, 0]),
    ([PointForce("P1", 1000, 100)], (0, 800), (-25, 125),
     [0, 400, 800, 1000], [-25, -25, 100, 0], [0, -10000, -20000, 0]),
], ids=["point_center", "point_eccentric", "uniform_full", "uniform_partial", "loaded_overhang"])
def test_analytic_two_support_force_cases(loads, supports, reactions, xs, expected_v, expected_m):
    result, diag = solved_diagram(1000, supports, loads)
    assert list(result.reacciones.values()) == pytest.approx(reactions, rel=1e-12, abs=1e-9)
    assert [diag.eval_V(x) for x in xs] == pytest.approx(expected_v, rel=1e-12, abs=1e-9)
    assert [diag.eval_M(x) for x in xs] == pytest.approx(expected_m, rel=1e-12, abs=1e-6)
    assert result.Fy_total_residual == pytest.approx(0, abs=1e-9)
    assert result.M0_residual == pytest.approx(0, abs=1e-6)


@pytest.mark.parametrize("couple", [20000., -20000.], ids=["CCW", "CW"])
def test_couple_reactions_follow_external_moment_equilibrium(couple):
    result = solve_reactions_2support(1000, (0, 1000), [PointMoment("M1", 400, couple)])
    assert result.reacciones == pytest.approx({"R_A": couple / 1000, "R_B": -couple / 1000})
    assert result.M0_residual == pytest.approx(0, abs=1e-6)


@pytest.mark.parametrize("position", [0., 400., 1000.], ids=["left_end", "interior", "right_end"])
@pytest.mark.parametrize("couple", [20000., -20000.], ids=["CCW", "CW"])
def test_couple_diagram_matches_left_cut_including_loaded_ends(position, couple):
    _, diag = solved_diagram(1000, (0, 1000), [PointMoment("M1", position, couple)])
    # Includes one-sided end values. M(0+)=-C when the couple is at x=0,
    # and M(L-)=C when it is at x=L; only outside the complete system is M=0.
    xs = [0., 250., 400., 750., np.nextafter(1000., 0.), 1000., 1100.]
    expected = [couple * min(x, 1000) / 1000 - (couple if x >= position else 0) for x in xs]
    actual = [diag.eval_M(x) for x in xs]
    assert actual == pytest.approx(expected, rel=1e-12, abs=1e-6), (position, couple, actual, expected)


@pytest.mark.parametrize("couple", [20000., -20000.])
def test_sampled_couple_jump_has_consistent_sign(couple):
    _, diag = solved_diagram(1000, (0, 1000), [PointMoment("M1", 400, couple)])
    xs, shear, moments = diag.sample()
    at_jump = np.flatnonzero(xs == 400)
    assert moments[at_jump[1]] - moments[at_jump[0]] == pytest.approx(-couple, abs=1e-6)
    assert shear[at_jump[1]] - shear[at_jump[0]] == pytest.approx(0, abs=1e-9)


def hermite_uniform_reference(elements, *, variable=False, middle_support=True):
    """Independent FE oracle: energy integral of EI*v''*delta(v'').

    L=1200, q_down=.1, E=21000, I=1e6*(1+3*x/L) if variable else 1e6.
    Three Gauss points integrate the linear-EI stiffness exactly per element.
    Nodal rotations are free; constrained vertical DOFs are bilateral.
    """
    length, q, elastic_modulus, inertia = 1200., .1, 21000., 1e6
    nodes = np.linspace(0, length, elements + 1)
    stiffness = np.zeros((2 * len(nodes), 2 * len(nodes)))
    force = np.zeros(2 * len(nodes))
    gauss, weights = np.polynomial.legendre.leggauss(3)
    for i, (left, right) in enumerate(zip(nodes[:-1], nodes[1:])):
        h = right - left
        local = np.zeros((4, 4))
        for z, weight in zip(gauss, weights):
            s = (z + 1) / 2
            b = np.array([(-6 + 12*s)/h**2, (-4 + 6*s)/h,
                          (6 - 12*s)/h**2, (-2 + 6*s)/h])
            ei = elastic_modulus * inertia * (1 + 3*(left+s*h)/length if variable else 1)
            local += weight * h/2 * ei * np.outer(b, b)
        dofs = np.arange(2*i, 2*i+4)
        stiffness[np.ix_(dofs, dofs)] += local
        force[dofs] += -q * np.array([h/2, h*h/12, h/2, -h*h/12])
    fixed = [0, 2*elements]
    if middle_support:
        assert elements % 2 == 0
        fixed.insert(1, elements)
    free = np.setdiff1d(np.arange(len(force)), fixed)
    displacement = np.zeros_like(force)
    displacement[free] = np.linalg.solve(stiffness[np.ix_(free, free)], force[free])
    reaction = stiffness @ displacement - force
    return nodes, displacement[::2], reaction[fixed]


def three_support_current(variable, samples=1201):
    result = solve_reactions_3support(1200, 0, 600, 1200, [DistUniform("q", 0, 1200, .1)])
    x = np.linspace(0, 1200, samples)
    rk, rd, rt = (result.reacciones[k] for k in ("R_k", "R_d", "R_t"))
    # Moment from an independent section cut of the returned reactions.
    m = rk*x + rd*np.maximum(x-600, 0) + rt*np.maximum(x-1200, 0) - .1*x*x/2
    inertia = 1e6 * (1 + 3*x/1200) if variable else 1e6
    v = compute_total_deflection(x, m, 21000, inertia, (0, 1200), camber_mid_mm=0)
    return result, x, v


def test_independent_fe_reference_matches_closed_form_constant_ei():
    x, v, reactions = hermite_uniform_reference(16)
    # Equal spans a=600: outer 3*q*a/8, central 5*q*a/4.
    assert reactions == pytest.approx([22.5, 75, 22.5], rel=1e-9, abs=1e-7)
    # At x=a/2 on the first span, integrate
    # M=3*q*a*x/8-q*x^2/2; v(0)=v(a)=0, yielding -q*a^4/(192*EI).
    expected_quarter = -.1*600**4/(192*21000*1e6)
    assert v[4] == pytest.approx(expected_quarter, rel=1e-9, abs=1e-10)
    assert list(v[[0, 8, 16]]) == [0, 0, 0]


def test_variable_ei_reference_converges_independently():
    results = [hermite_uniform_reference(n, variable=True) for n in (8, 16, 32, 64)]
    dr = [np.max(abs(a[2]-b[2])) for a, b in zip(results, results[1:])]
    dv = [np.max(abs(a[1]-b[1][::2])) for a, b in zip(results, results[1:])]
    assert dr[1] < dr[0]/8 and dr[2] < dr[1]/8, dr
    assert dv[1] < dv[0]/8 and dv[2] < dv[1]/8, dv
    assert dr[-1] < 1e-5
    assert dv[-1] < 1e-8


def test_three_support_constant_ei_against_independent_reference():
    result, x, deflection = three_support_current(False)
    xr, vr, rr = hermite_uniform_reference(32)
    # 120 subdivisions per load segment: O(h^2) trapezoidal error.
    assert list(result.reacciones.values()) == pytest.approx(rr, rel=4e-5, abs=1e-6)
    np.testing.assert_allclose(np.interp(xr, x, deflection.v_load_mm), vr, rtol=0, atol=3e-6)


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="F03: three-support reactions ignore I(x), while deflection accepts variable I")
def test_three_support_variable_ei_reactions_match_independent_reference():
    result, _, _ = three_support_current(True)
    _, _, reference = hermite_uniform_reference(64, variable=True)
    assert list(result.reacciones.values()) == pytest.approx(reference.tolist(), rel=4e-5, abs=1e-6)


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="F03: elastic displacement does not satisfy the central support with variable I")
def test_three_support_variable_ei_elastic_compatibility():
    _, x, actual = three_support_current(True)
    xr, vr, _ = hermite_uniform_reference(64, variable=True)
    # 1e-7 mm is above FE convergence error, far below the observed violation.
    assert np.interp(600, x, actual.v_load_mm) == pytest.approx(0, abs=1e-7)
    np.testing.assert_allclose(np.interp(xr, x, actual.v_load_mm), vr, rtol=5e-4, atol=1e-7)


def test_variable_ei_two_support_deflection_converges_to_independent_fe():
    xr, vr, _ = hermite_uniform_reference(64, variable=True, middle_support=False)
    errors = []
    for n in (301, 601, 1201):
        x = np.linspace(0, 1200, n)
        # Static equilibrium determines M independent of EI for two supports.
        m = .1*x*(1200-x)/2
        result = compute_total_deflection(x, m, 21000, 1e6*(1+3*x/1200), (0, 1200), 0)
        errors.append(np.max(abs(np.interp(xr, x, result.v_load_mm)-vr)))
    assert errors[1] < errors[0]/3 and errors[2] < errors[1]/3, errors
    assert errors[-1] < 3e-7, errors


def test_elastic_deflection_is_separate_from_initial_camber():
    x = np.linspace(0, 1200, 601)
    moment = .1*x*(1200-x)/2
    elastic = compute_total_deflection(x, moment, 21000, 1e6, (0, 1200), 0)
    cambered = compute_total_deflection(x, moment, 21000, 1e6, (0, 1200), 30)
    np.testing.assert_allclose(cambered.v_load_mm, elastic.v_load_mm, atol=1e-12)
    np.testing.assert_allclose(cambered.v_total_mm-elastic.v_load_mm,
                               30*np.sin(np.pi*x/1200), atol=1e-12)


def test_i_section_by_outer_rectangle_minus_two_voids():
    # Independent geometry construction, not three-rectangle parallel axes.
    section = ISection(b_f_mm=120, t_top_mm=10, t_bot_mm=10, h_web_mm=180, t_web_mm=6)
    props = section.props_mm()
    inertia = (120*200**3 - (120-6)*180**3)/12
    assert props["ybar_mm"] == pytest.approx(100, abs=1e-12)
    assert props["Ix_mm4"] == pytest.approx(inertia, rel=1e-12)
    assert props["W_top_mm3"] == pytest.approx(inertia/100, rel=1e-12)
    assert props["W_bot_mm3"] == pytest.approx(inertia/100, rel=1e-12)


def test_fixed_geometry_linear_load_scaling():
    x = np.linspace(0, 1000, 501)
    baseline = None
    for factor in (1., 3.):
        loads = [PointForce("P1", 400, 100*factor), DistUniform("q", 200, 400, .2*factor)]
        result, diag = solved_diagram(1000, (0, 1000), loads)
        m = np.array([diag.eval_M(xx) for xx in x])
        v = np.array([diag.eval_V(xx) for xx in x])
        defl = compute_total_deflection(x, m, 21000, 1e6, (0, 1000), 30)
        # Stress at a fixed fiber; camber itself must not scale with load.
        stress = m*100/1e6
        current = [np.array(list(result.reacciones.values())), m, v, defl.v_load_mm, stress]
        if baseline is None:
            baseline = current
        else:
            for actual, previous in zip(current, baseline):
                np.testing.assert_allclose(actual, 3*previous, rtol=1e-11, atol=1e-9)
