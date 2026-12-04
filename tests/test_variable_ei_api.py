"""Independent benchmarks for the opt-in rigid/bilateral EI API (plan section 21).

mm, kgf, kgf*mm, EI in kgf*mm**2. No UI fixtures or expected values from the
new solver. Analytic polynomial/log references from stage 20 remain unchanged.
"""
from dataclasses import replace

import numpy as np
import pytest
from numpy.polynomial import Polynomial

from semi_beam.domain.loads import DistUniform, PointForce, PointMoment
from semi_beam.engine.diagrams import VMDiagram
from semi_beam.engine.reactions import solve_reactions_3support
from semi_beam.engine.variable_ei import EIProfile, EITolerances, solve_three_support_variable_ei
import test_variable_ei_reference_proposal as reference
from test_three_support_quadrature import couple_reference, elastic_fields


EI = 21000e6
TOL = EITolerances()


def profile(kind="linear", scale=1.0):
    return EIProfile(lambda x: scale*EI*reference._stiffness_ratio(x/1200, kind),
                     (0, 1200), (300,) if kind == "step" else (), "kgf*mm^2")


def solve(loads=None, *, kind="linear", scale=1.0, query=(300, 900), tolerances=TOL):
    if loads is None:
        loads = [DistUniform("q", 0, 1200, .1)]
    return solve_three_support_variable_ei(1200, 0, 600, 1200, loads, rigidity=profile(kind, scale),
                                          tolerances=tolerances, x_mm=query)


def reactions(result):
    assert result.converged, (result.message, result.diagnostics)
    assert all(d.converged for d in result.diagnostics)
    assert abs(result.reactions.Fy_total_residual) < 1e-8
    assert abs(result.reactions.M0_residual) < 1e-5
    assert abs(result.compatibility_residual_mm) < 1e-8
    return np.array(list(result.reactions.reacciones.values()))


@pytest.mark.parametrize("kind", ["constant", "step", "linear"])
def test_api_against_stage20_analytic_reactions_displacement_and_rotation(kind):
    result = solve(kind=kind, query=np.linspace(0, 1200, 17))
    r = reference._redundant_ratio(kind)
    expected = 120*np.array([(1-r)/2, r, (1-r)/2])
    np.testing.assert_allclose(reactions(result), expected, rtol=1e-9, atol=1e-7)
    expected_fields = np.array([reference._elastic_reference(x/1200, kind, r)
                               for x in result.elastic.x_mm])
    np.testing.assert_allclose(result.elastic.v_mm, expected_fields[:, 0], rtol=0, atol=1e-8)
    np.testing.assert_allclose(result.elastic.theta_rad, expected_fields[:, 1], rtol=0, atol=1e-10)
    assert result.units == ("mm", "kgf", "kgf*mm", "kgf*mm^2", "rad")
    assert "bilaterales" in " ".join(result.assumptions)
    if kind == "constant":
        old = solve_reactions_3support(1200, 0, 600, 1200, [DistUniform("q", 0, 1200, .1)])
        np.testing.assert_allclose(reactions(result), list(old.reacciones.values()), rtol=1e-12, atol=1e-9)


def _linear_couple_reference(position, couple, queries):
    """Fixed beam 0/600/1200: analytic primitives of (t-H(t-b))/(1+3t).

    Independent section cut: M=C*(t-H)+RB*L*mu, not production diagrams.
    Integrals are polynomial/logarithmic antiderivatives, not Gauss sampling.
    """
    b = position/1200
    boundaries = sorted({0., b, .5, 1.})
    intervals = []
    delta = flexibility = 0.
    for a, z in zip(boundaries[:-1], boundaries[1:]):
        p = Polynomial([-float(a >= b), 1.0])
        mu = reference.MU_LEFT if z <= .5 else reference.MU_RIGHT
        delta += reference._integral(p*mu, a, z, "linear")
        flexibility += reference._integral(mu*mu, a, z, "linear")
        intervals.append((a, z, p, mu))
    rb = -couple/1200*delta/flexibility
    rc = -(couple+rb*600)/1200
    rr = np.array([-rb-rc, rb, rc])

    def integrate(end, weight):
        return sum(reference._integral(weight*(couple*p+rb*1200*mu), a, min(end, z), "linear")
                   for a, z, p, mu in intervals if a < end)

    baseline = integrate(1., Polynomial([1., -1.]))
    fields = []
    for x in queries:
        t = x/1200
        v = (integrate(t, Polynomial([t, -1.]))-t*baseline)*1200**2/EI
        theta = (integrate(t, Polynomial([1.]))-baseline)*1200/EI
        fields.append((v, theta))
    return rr, np.array(fields)


@pytest.mark.parametrize("kind", ["constant", "linear"])
@pytest.mark.parametrize("position", [317.3, 882.7])
@pytest.mark.parametrize("couple", [20000., -20000.])
def test_interior_couples_both_signs_and_spans(kind, position, couple):
    result = solve([PointMoment("M1", position, couple)], kind=kind,
                   query=[200, 400, position-1e-4, position, position+1e-4, 1000])
    actual = reactions(result)
    if kind == "constant":
        expected = couple_reference(position, couple)
        fields = np.array([elastic_fields(expected, position, couple, x) for x in result.elastic.x_mm])
    else:
        expected, fields = _linear_couple_reference(position, couple, result.elastic.x_mm)
    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-7)
    np.testing.assert_allclose(result.elastic.v_mm, fields[:, 0], rtol=0, atol=1e-8)
    np.testing.assert_allclose(result.elastic.theta_rad, fields[:, 1], rtol=0, atol=1e-10)
    before = np.nextafter(position, -np.inf)
    assert result.diagram.eval_M(position)-result.diagram.eval_M(before) == pytest.approx(-couple, abs=1e-6)
    assert result.diagram.eval_V(position)-result.diagram.eval_V(before) == pytest.approx(0, abs=1e-9)
    assert result.diagram.eval_M(0) == pytest.approx(0, abs=1e-6)
    assert result.diagram.eval_M(1200) == pytest.approx(0, abs=1e-6)


@pytest.mark.parametrize("couple", [20000., -20000.])
def test_asymmetric_overhang_and_rigidity_step_analytic_reference(couple):
    # Fixed independent analytic benchmark: supports 100/650/1200, L=1500;
    # q=.05 on [200,1000], P=100 at1450, couple at800, EI doubles at900.
    # Rational R from equilibrium + integrated curvature at the 3 supports.
    expected = (np.array([4249605/224752, -367525/112376, 2540975/20432]) if couple > 0
                else np.array([2441605/224752, -6732325/112376, 3862575/20432]))

    def primitive(x):
        def raw(t):
            positive = lambda a: max(t-a, 0.)
            v = (sum(r*positive(a)**3/6 for a, r in zip((100, 650, 1200), expected))
                 - 100*positive(1450)**3/6
                 - .05*(positive(200)**4-positive(1000)**4)/24-couple*positive(800)**2/2)
            theta = (sum(r*positive(a)**2/2 for a, r in zip((100, 650, 1200), expected))
                     - 100*positive(1450)**2/2
                     - .05*(positive(200)**3-positive(1000)**3)/6-couple*positive(800))
            return v, theta
        v, theta = raw(x)
        if x > 900:
            v900, t900 = raw(900)
            v = (v+v900+(x-900)*t900)/2
            theta = (theta+t900)/2
        return np.array([v, theta])/EI

    va, _ = primitive(100)
    vc, _ = primitive(1200)
    slope = (vc-va)/1100
    p = EIProfile(lambda x: EI*np.where(x < 900, 1., 2.), (0, 1500), (900,), "kgf*mm^2")
    result = solve_three_support_variable_ei(
        1500, 100, 650, 1200,
        [PointForce("P1", 1450, 100), DistUniform("q", 200, 800, .05), PointMoment("M1", 800, couple)],
        rigidity=p, tolerances=TOL, x_mm=[0, 300, 800-1e-4, 800+1e-4, 900-1e-4, 900+1e-4, 1450, 1500])
    np.testing.assert_allclose(reactions(result), expected, rtol=1e-11, atol=1e-9)
    assert sum(reactions(result))-140 == pytest.approx(0, abs=1e-9)
    assert reactions(result) @ [100, 650, 1200]+couple-169000 == pytest.approx(0, abs=1e-6)
    fields = np.array([primitive(x)-[va+slope*(x-100), slope] for x in result.elastic.x_mm])
    np.testing.assert_allclose(result.elastic.v_mm, fields[:, 0], rtol=0, atol=1e-11)
    np.testing.assert_allclose(result.elastic.theta_rad, fields[:, 1], rtol=0, atol=1e-12)
    assert result.compatibility_domain_mm == (100, 1200)
    assert result.deflection_domain_mm == (0, 1500)
    assert result.supports_mm == (100, 650, 1200)
    assert result.elastic.v_mm[-1] < -.03  # no artificial zero at the loaded overhang
    assert result.reactions.reacciones["R_d"] < 0  # retained, bilateral only
    assert "no se verifica contacto" in " ".join(result.reactions.notes)
    assert abs(result.diagram.eval_M(1200)) > 20000  # interior support, NOT a free end


@pytest.mark.parametrize("kind", ["step", "linear"])
def test_displacement_and_rotation_continuity(kind):
    probes = [x+dx for x in (300, 600) for dx in (-1e-4, 0, 1e-4)]
    result = solve(kind=kind, query=probes)
    reactions(result)
    # Adjacent points are distinct: allow the analytic slope/curvature variation,
    # while excluding a finite jump. Both fields also match analytic tests above.
    for x in (300, 600):
        idx = np.searchsorted(result.elastic.x_mm, [x-1e-4, x+1e-4])
        assert abs(np.diff(result.elastic.v_mm[idx])[0]) < 1e-8
        assert abs(np.diff(result.elastic.theta_rad[idx])[0]) < 1e-10


@pytest.mark.parametrize("kind", ["constant", "step", "linear"])
@pytest.mark.parametrize("scale", [.25, 7.])
def test_uniform_ei_scaling(kind, scale):
    base = solve(kind=kind)
    scaled = solve(kind=kind, scale=scale)
    np.testing.assert_allclose(reactions(scaled), reactions(base), rtol=1e-9, atol=1e-7)
    np.testing.assert_allclose(scaled.elastic.v_mm, base.elastic.v_mm/scale, rtol=0, atol=1e-8)
    np.testing.assert_allclose(scaled.elastic.theta_rad, base.elastic.theta_rad/scale, rtol=0, atol=1e-10)


def test_load_scaling_and_superposition_fixed_geometry():
    loads = [PointForce("P1", 317.3, 100), DistUniform("q", 200, 400, .2), PointMoment("M1", 882.7, -20000)]
    query = np.linspace(0, 1200, 31)
    combined = solve(loads, query=query)
    parts = [solve([load], query=query) for load in loads]
    np.testing.assert_allclose(reactions(combined), sum((reactions(p) for p in parts)), rtol=1e-9, atol=1e-7)
    fields = lambda r, name: np.interp(query, r.elastic.x_mm, getattr(r.elastic, name))
    for name, atol in (("v_mm", 1e-8), ("theta_rad", 1e-10)):
        np.testing.assert_allclose(fields(combined, name), sum((fields(p, name) for p in parts)), rtol=0, atol=atol)
    scaled_loads = [PointForce("P1", 317.3, 300), DistUniform("q", 200, 400, .6), PointMoment("M1", 882.7, -60000)]
    scaled = solve(scaled_loads, query=query)
    np.testing.assert_allclose(reactions(scaled), 3*reactions(combined), rtol=1e-9, atol=1e-7)
    np.testing.assert_allclose(fields(scaled, "v_mm"), 3*fields(combined, "v_mm"), rtol=0, atol=1e-8)


def test_output_sampling_does_not_determine_reactions(monkeypatch):
    def no_drawing(*args, **kwargs):
        pytest.fail("Internal API must not consume plotting samples")
    monkeypatch.setattr(VMDiagram, "sample", no_drawing)
    sparse = solve(query=[300, 900])
    dense = solve(query=np.linspace(0, 1200, 101))
    np.testing.assert_array_equal(reactions(sparse), reactions(dense))
    assert sparse.diagnostics[0] == dense.diagnostics[0]
    idx = np.searchsorted(dense.elastic.x_mm, sparse.elastic.x_mm)
    np.testing.assert_allclose(sparse.elastic.v_mm, dense.elastic.v_mm[idx], rtol=0, atol=1e-8)


@pytest.mark.parametrize("bad", [0., -1., np.nan, np.inf, -np.inf])
def test_invalid_rigidity_rejected(bad):
    p = EIProfile(lambda x: bad, (0, 1200), (), "kgf*mm^2")
    with pytest.raises(ValueError, match="positivos finitos"):
        solve_three_support_variable_ei(1200, 0, 600, 1200, [], rigidity=p, tolerances=TOL)


def test_invalid_rigidity_inside_interval_is_checked():
    p = EIProfile(lambda x: np.where((x > 100) & (x < 200), -1., EI), (0, 1200), (), "kgf*mm^2")
    with pytest.raises(ValueError, match="positivos finitos"):
        solve_three_support_variable_ei(1200, 0, 600, 1200, [], rigidity=p, tolerances=TOL)


@pytest.mark.parametrize("evaluator", [lambda x: np.array([EI]), lambda x: np.full_like(x, EI)+1j])
def test_bad_evaluator_shape_and_complex_values(evaluator):
    p = EIProfile(evaluator, (0, 1200), (), "kgf*mm^2")
    with pytest.raises(ValueError):
        solve_three_support_variable_ei(1200, 0, 600, 1200, [], rigidity=p, tolerances=TOL)


def test_evaluator_exception_is_explicit():
    def broken(x):
        raise RuntimeError("unavailable profile")
    p = EIProfile(broken, (0, 1200), (), "kgf*mm^2")
    with pytest.raises(ValueError, match="falló el evaluador"):
        solve_three_support_variable_ei(1200, 0, 600, 1200, [], rigidity=p, tolerances=TOL)


@pytest.mark.parametrize("query", [[-1], [1201], [np.nan], [[100]]])
def test_no_implicit_extrapolation_or_invalid_output_positions(query):
    with pytest.raises(ValueError, match="Posiciones de deformación"):
        solve(query=query)


@pytest.mark.parametrize("domain", [(100, 1200), (0, 1300)])
def test_complete_overhang_domain_required_even_if_compatibility_is_covered(domain):
    p = EIProfile(lambda x: EI, domain, (), "kgf*mm^2")
    with pytest.raises(ValueError, match="deformación completa"):
        solve_three_support_variable_ei(1500, 100, 650, 1200, [], rigidity=p, tolerances=TOL)


@pytest.mark.parametrize("domain,breaks,units", [
    ((0, 0), (), "kgf*mm^2"), ((0, np.inf), (), "kgf*mm^2"),
    ((0, 1200), (np.nan,), "kgf*mm^2"), ((0, 1200), (-1,), "kgf*mm^2"),
    ((0, 1200), (), "N*m^2"),
])
def test_profile_contract_errors(domain, breaks, units):
    with pytest.raises(ValueError):
        EIProfile(lambda x: EI, domain, breaks, units)


@pytest.mark.parametrize("loads", [
    [PointForce("P1", -1, 100)], [PointMoment("M1", 1300, 100)],
    [DistUniform("q", 1000, 300, .1)], [DistUniform("q", 0, 0, .1)],
    [PointForce("P1", 100, np.nan)],
])
def test_invalid_or_exterior_loads_are_not_reinterpreted(loads):
    with pytest.raises(ValueError):
        solve(loads)


@pytest.mark.parametrize("kwargs", [{"rtol": 0}, {"displacement_atol_mm": np.nan},
                                  {"max_refinements": 1}, {"max_evaluations": 0}])
def test_invalid_tolerances(kwargs):
    with pytest.raises(ValueError):
        EITolerances(**kwargs)


@pytest.mark.parametrize("limits", [{"max_refinements": 2}, {"max_evaluations": 1}])
def test_no_convergence_is_an_explicit_failed_result(limits):
    result = solve(tolerances=replace(TOL, **limits))
    assert not result.converged
    assert result.reactions is result.diagram is result.elastic is None
    assert result.compatibility_residual_mm is None
    assert not result.diagnostics[0].converged
    assert "No convergió" in result.message


def test_recovery_failure_does_not_publish_partial_solution():
    p = EIProfile(lambda x: EI*np.exp(30*np.maximum(x-1200, 0)/300),
                  (0, 1500), (1200,), "kgf*mm^2")
    result = solve_three_support_variable_ei(1500, 100, 650, 1200, [PointForce("P1", 1500, 100)],
                                            rigidity=p, tolerances=replace(TOL, max_refinements=2))
    assert not result.converged
    assert result.diagnostics[0].converged
    assert not result.diagnostics[1].converged
    assert result.reactions is result.diagram is result.elastic is None
    assert "recuperación" in result.message


def test_zero_load_is_valid_and_rigidity_is_still_required():
    result = solve([])
    np.testing.assert_array_equal(reactions(result), [0, 0, 0])
    np.testing.assert_array_equal(result.elastic.v_mm, 0)
    np.testing.assert_array_equal(result.elastic.theta_rad, 0)
