"""F01: external CCW+ couples, internal sagging+ moment; mm, kgf, kgf*mm.

Analytical expectations follow left-cut equilibrium and exact integration of
EI*v''=M, independently of the production flexibility/deflection routines.
See the F01 follow-up in docs/confiabilidad_etapa1_2026-11-16.md.
"""
import numpy as np
import pytest

from semi_beam.domain.beam import Beam
from semi_beam.domain.cases import BeamCase
from semi_beam.domain.loads import DistUniform, PointForce, PointMoment
from semi_beam.domain.supports import DirectionalSupport, FixedSupport, TandemSupport
from semi_beam.engine.diagrams import build_V_M
from semi_beam.engine.equilibrium import solve_equilibrium
from semi_beam.engine.reactions import solve_reactions_2support, solve_reactions_3support


def solved_diagram(length, supports, loads):
    """Assemble the system under test; never construct an expected result."""
    if len(supports) == 2:
        result = solve_reactions_2support(length, supports, loads)
        labels, keys = ("RA", "RB"), ("R_A", "R_B")
    else:
        result = solve_reactions_3support(length, *supports, loads)
        labels, keys = ("Rk", "Rd", "Rt"), ("R_k", "R_d", "R_t")
    points = [load for load in loads if isinstance(load, PointForce)]
    points += [PointForce(label, x, result.reacciones[key])
               for label, x, key in zip(labels, supports, keys)]
    diagram = build_V_M(
        beam_L_mm=length, point_forces=points,
        dist_loads=[load for load in loads if isinstance(load, DistUniform)],
        moments=[load for load in loads if isinstance(load, PointMoment)])
    return result, diagram


@pytest.mark.parametrize("couple", [20000., -20000.], ids=["CCW", "CW"])
@pytest.mark.parametrize("support_b", [800., 1000.], ids=["overhang", "end_support"])
def test_couple_faces_slope_and_free_end(couple, support_b):
    # A pure couple at 900: in the overhang for B=800, inside the span for B=1000.
    result, diagram = solved_diagram(1000, (0, support_b), [PointMoment("M1", 900, couple)])
    ra, rb = couple/support_b, -couple/support_b
    assert result.reacciones == pytest.approx({"R_A": ra, "R_B": rb}, rel=1e-12, abs=1e-9)
    assert ra+rb == pytest.approx(0, abs=1e-9)
    assert rb*support_b+couple == pytest.approx(0, abs=1e-6)
    assert result.Fy_total_residual == pytest.approx(0, abs=1e-9)
    assert result.M0_residual == pytest.approx(0, abs=1e-6)
    left = np.nextafter(900., -np.inf)
    expected_left = ra*900+rb*max(900-support_b, 0)
    assert diagram.eval_M(left) == pytest.approx(expected_left, rel=1e-12, abs=1e-6)
    assert diagram.eval_M(900) == pytest.approx(expected_left-couple, rel=1e-12, abs=1e-6)
    assert diagram.eval_M(900)-diagram.eval_M(left) == pytest.approx(-couple, abs=1e-6)
    assert diagram.eval_V(900)-diagram.eval_V(left) == pytest.approx(0, abs=1e-9)
    for x in (200., 850., 950.):
        # Exact central difference on each regular linear-M segment, h=1 mm.
        slope = (diagram.eval_M(x+1)-diagram.eval_M(x-1))/2
        assert slope == pytest.approx(diagram.eval_V(x), rel=1e-12, abs=1e-9)
    assert diagram.eval_M(0) == pytest.approx(0, abs=1e-6)
    assert diagram.eval_M(1000) == pytest.approx(0, abs=1e-6)
    if support_b == 800:
        # An interior support does not force zero bending moment.
        assert diagram.eval_M(support_b) == pytest.approx(couple, abs=1e-6)


@pytest.mark.parametrize("couple", [20000., -20000.], ids=["CCW", "CW"])
def test_three_support_end_couple_against_exact_integrated_curvature(couple):
    # Bilateral vertical constraints, free rotations, constant EI, zero settlement.
    # For spans a,a and C at x=0, exact integration of
    # M=Rk*x+Rd*<x-a>-C, with v(0)=v(a)=v(2a)=0, gives:
    # Rk=5C/(4a), Rd=-3C/(2a), Rt=C/(4a).
    a, ei = 600., 21000.*1e6
    result, diagram = solved_diagram(2*a, (0, a, 2*a), [PointMoment("M1", 0, couple)])
    expected = {"R_k": 5*couple/(4*a), "R_d": -3*couple/(2*a), "R_t": couple/(4*a)}
    # Existing trapezoids, n=120 per span: f_num/f_exact=1+1/(2*n^2),
    # delta_num=delta_exact. Thus |error Rd| < 3|C|/(4*a*n^2).
    # Bound below is derived before comparison, not fitted to the output.
    force_tol = abs(couple)/a/120**2
    assert result.reacciones == pytest.approx(expected, rel=0, abs=force_tol)
    rk, rd, rt = (result.reacciones[key] for key in ("R_k", "R_d", "R_t"))
    assert rk+rd+rt == pytest.approx(0, abs=1e-9)
    assert rd*a+rt*2*a+couple == pytest.approx(0, abs=1e-6)
    assert result.Fy_total_residual == pytest.approx(0, abs=1e-9)
    assert result.M0_residual == pytest.approx(0, abs=1e-6)

    def primitive(x):
        # Exact double integral of the cut moment from the RETURNED reactions.
        return rk*x**3/6+rd*max(x-a, 0)**3/6-couple*x*x/2

    # Eliminate the integration constants with the two outer supports only.
    # No UI deflection routine and no imposition of v(a)=0 in this check.
    central_displacement = (primitive(a)-primitive(2*a)/2)/ei
    compatibility_tol = (a**3/6)*force_tol/ei
    assert central_displacement == pytest.approx(0, abs=compatibility_tol)
    assert diagram.eval_M(0) == pytest.approx(-couple, abs=1e-6)
    assert diagram.eval_M(2*a) == pytest.approx(0, abs=1e-6)
    assert diagram.eval_M(a) == pytest.approx(couple/4, rel=0, abs=a*force_tol)


@pytest.mark.parametrize("couple", [20000., -20000.], ids=["CCW", "CW"])
@pytest.mark.parametrize("directional_force", [0., 40.], ids=["tandem", "tandem_directional"])
def test_equivalent_q_and_tandem_position_with_couple(couple, directional_force):
    # Prescribed upward forces: Rp1=100, Rt=100, optional Rd=40, offset=200.
    # Independent equilibrium: qL=200+Rd; (100+Rd)xt-Rd*200+C-qL*L/2=0.
    q = (200+directional_force)/1000
    xt = (q*1000*500+directional_force*200-couple)/(100+directional_force)
    case = BeamCase(
        beam=Beam(1000), point_forces=[], dist_loads=[],
        moments=[PointMoment("M1", 400, couple)],
        kingpin=FixedSupport("Rp1", 0, 100), tandem=TandemSupport("Rt", 100),
        directional=DirectionalSupport("Rd", directional_force, 200) if directional_force else None)
    result = solve_equilibrium(case)
    assert result.q_user_kg_per_mm == pytest.approx(q, rel=1e-12, abs=1e-12)
    assert result.x_t_mm == pytest.approx(xt, rel=1e-12, abs=1e-9)
    if directional_force:
        assert result.x_d_mm == pytest.approx(xt-200, abs=1e-9)
    else:
        assert result.x_d_mm is None
    assert result.residual_Fy == pytest.approx(0, abs=1e-9)
    assert result.residual_M0 == pytest.approx(0, abs=1e-6)
    diagram = build_V_M(
        beam_L_mm=1000, point_forces=result.solved_point_forces,
        dist_loads=result.solved_dist_loads, moments=result.solved_moments)
    for x in (0., np.nextafter(400., 0.), 400., 700., 1000., max(1000., xt)+100):
        loaded_length = min(x, 1000)
        expected_v = 100-q*loaded_length+100*(x >= xt)+directional_force*(x >= xt-200)
        expected_m = (100*x-q*loaded_length*(x-loaded_length/2)
                      +100*max(x-xt, 0)+directional_force*max(x-(xt-200), 0)
                      -couple*(x >= 400))
        assert diagram.eval_V(x) == pytest.approx(expected_v, rel=1e-12, abs=1e-9)
        assert diagram.eval_M(x) == pytest.approx(expected_m, rel=1e-12, abs=1e-6)
    outside = max(1000., xt)+100
    assert diagram.eval_M(outside) == pytest.approx(0, abs=1e-6)
    assert diagram.eval_V(outside) == pytest.approx(0, abs=1e-9)


@pytest.mark.parametrize("supports", [(0., 1200.), (0., 600., 1200.)], ids=["two", "three"])
def test_fixed_geometry_superposition_with_point_couples(supports):
    # Keep all action locations, including zero values, to keep the same grid.
    # This is a metamorphic test of linearity, not an independent accuracy oracle.
    def response(force_scale, couple_scale):
        loads = [PointForce("P1", 300, 100*force_scale),
                 DistUniform("q1", 0, 1200, .1*force_scale),
                 PointMoment("M1", 400, 20000*couple_scale),
                 PointMoment("M2", 900, -20000*couple_scale)]
        result, diagram = solved_diagram(1200, supports, loads)
        xs = [0., 250., 400., 600., 900., 1000., 1200.]
        return np.array([*result.reacciones.values(),
                         *(diagram.eval_V(x) for x in xs), *(diagram.eval_M(x) for x in xs)])

    np.testing.assert_allclose(response(1, 1), response(1, 0)+response(0, 1), rtol=1e-11, atol=1e-6)
    np.testing.assert_allclose(response(3, -2), 3*response(1, 0)-2*response(0, 1), rtol=1e-11, atol=1e-6)


@pytest.mark.parametrize("couple", [20000., -20000.])
def test_opposite_couples_have_zero_shear_and_piecewise_constant_moment(couple):
    result, diagram = solved_diagram(
        1000, (0, 1000), [PointMoment("M1", 300, couple), PointMoment("M2", 700, -couple)])
    assert result.reacciones == pytest.approx({"R_A": 0, "R_B": 0}, abs=1e-9)
    for x in (0, 200, 300, 500, 700, 900, 1000):
        assert diagram.eval_V(x) == pytest.approx(0, abs=1e-9)
        assert diagram.eval_M(x) == pytest.approx(-couple if 300 <= x < 700 else 0, abs=1e-6)
