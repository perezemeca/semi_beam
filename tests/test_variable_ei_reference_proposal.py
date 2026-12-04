"""F03 proposal benchmarks, not a replacement production solver.

Only this fixed beam is represented: L=1200 mm, q_down=0.1 kgf/mm,
EI0=21000*1e6 kgf*mm**2, supports at 0,L (and optionally L/2).
Small-displacement Euler-Bernoulli, rigid bilateral supports, no settlements,
no prestress, no camber. See plan section 20 for the analytic derivation.

Expected values use polynomial/logarithmic antiderivatives. The existing
Hermite energy oracle supplies an independent convergence cross-check.
Production imports below are systems under test, never reference generators.
"""
import math

import numpy as np
import pytest
from numpy.polynomial import Polynomial

from semi_beam.domain.loads import DistUniform
from semi_beam.engine.deflection import compute_total_deflection
from semi_beam.engine.reactions import solve_reactions_2support, solve_reactions_3support
from test_reliability_stage1_mechanics import hermite_uniform_reference


L = 1200.0
Q = 0.1
E = 21000.0
I0 = 1e6
EI0 = E * I0
# t=x/L; M0=q*L**2*p, unit upward load moment m=L*mu.
P = Polynomial([0.0, 0.5, -0.5])
MU_LEFT = Polynomial([0.0, -0.5])
MU_RIGHT = Polynomial([-0.5, 0.5])


def _intervals(profile):
    assert profile in ("constant", "step", "linear")
    return (0.0, 0.25, 0.5, 1.0) if profile == "step" else (0.0, 0.5, 1.0)


def _stiffness_ratio(t, profile):
    t = np.asarray(t)
    if profile == "linear":
        return 1.0 + 3.0*t
    if profile == "step":
        return np.where(t < 0.25, 1.0, 4.0)
    assert profile == "constant"
    return np.ones_like(t)


def _integral(poly, a, b, profile):
    """Closed antiderivative of poly(t)/g(t) within a single interval."""
    if profile != "linear":
        primitive = poly.integ()
        return (primitive(b) - primitive(a)) / float(_stiffness_ratio((a+b)/2, profile))

    def primitive(t):
        # J_n=integral t**n/(1+3t) dt; polynomial division, no quadrature.
        j = math.log1p(3.0*t)/3.0
        value = poly.coef[0]*j
        for n, coefficient in enumerate(poly.coef[1:], 1):
            j = t**n/(3.0*n) - j/3.0
            value += coefficient*j
        return value

    return primitive(b) - primitive(a)


def _compatibility_integrals(profile):
    delta, flexibility = 0.0, 0.0
    boundaries = _intervals(profile)
    for a, b in zip(boundaries[:-1], boundaries[1:]):
        mu = MU_LEFT if b <= 0.5 else MU_RIGHT
        delta += _integral(P*mu, a, b, profile)
        flexibility += _integral(mu*mu, a, b, profile)
    return delta, flexibility


def _redundant_ratio(profile):
    delta, flexibility = _compatibility_integrals(profile)
    return -delta/flexibility


def _elastic_reference(t, profile, redundant_ratio, stiffness_scale=1.0):
    """v and theta from direct curvature integration, with v(0)=v(L)=0.

    This fixed-case formula integrates M/(EI), separately from the virtual
    work products used to obtain the redundant reaction.
    """
    def integrate_to(end, weight):
        result = 0.0
        boundaries = _intervals(profile)
        for a, b in zip(boundaries[:-1], boundaries[1:]):
            if end <= a:
                break
            mu = MU_LEFT if b <= 0.5 else MU_RIGHT
            result += _integral(weight*(P + redundant_ratio*mu), a, min(b, end), profile)
        return result

    baseline = integrate_to(1.0, Polynomial([1.0, -1.0]))
    displacement = integrate_to(t, Polynomial([t, -1.0])) - t*baseline
    rotation = integrate_to(t, Polynomial([1.0])) - baseline
    return (Q*L**4/(EI0*stiffness_scale)*displacement,
            Q*L**3/(EI0*stiffness_scale)*rotation)


def test_constant_reference_recovers_closed_form_and_current_solver():
    assert _redundant_ratio("constant") == pytest.approx(5/8, rel=1e-13)
    v, _ = _elastic_reference(0.25, "constant", 5/8)
    assert v == pytest.approx(-Q*(L/2)**4/(192*EI0), abs=1e-12)
    result = solve_reactions_3support(L, 0, L/2, L, [DistUniform("q", 0, L, Q)])
    assert list(result.reacciones.values()) == pytest.approx([22.5, 75.0, 22.5], abs=1e-10)


def test_piecewise_constant_reference_closed_form_and_interface_continuity():
    # Exact rational integrals for g=1 on [0,1/4), g=4 on [1/4,1].
    delta, flexibility = _compatibility_integrals("step")
    assert delta == pytest.approx(-199/49152, abs=1e-15)
    assert flexibility == pytest.approx(19/3072, abs=1e-15)
    assert _redundant_ratio("step") == pytest.approx(199/304, rel=1e-13)
    for t, coefficient in ((0.25, -193/933888), (0.75, -49/933888)):
        v, _ = _elastic_reference(t, "step", 199/304)
        assert v == pytest.approx(Q*L**4/EI0*coefficient, abs=1e-12)
    # M and EI may have different regularity: v and theta remain continuous.
    for boundary in (0.25, 0.5):
        left = _elastic_reference(np.nextafter(boundary, 0), "step", 199/304)
        right = _elastic_reference(np.nextafter(boundary, 1), "step", 199/304)
        np.testing.assert_allclose(left, right, rtol=0, atol=1e-12)


def test_continuous_analytic_reference_crosschecked_by_hermite_convergence():
    r = _redundant_ratio("linear")
    expected_reactions = Q*L*np.array([(1-r)/2, r, (1-r)/2])
    reaction_errors, displacement_errors = [], []
    for n in (8, 16, 32, 64):
        x, v, reactions = hermite_uniform_reference(n, variable=True)
        expected_v = [_elastic_reference(t, "linear", r)[0] for t in x/L]
        reaction_errors.append(float(np.max(abs(reactions-expected_reactions))))
        displacement_errors.append(float(np.max(abs(v-expected_v))))
    for errors in (reaction_errors, displacement_errors):
        assert all(b < a/8 for a, b in zip(errors, errors[1:])), errors
    assert reaction_errors[-1] < 5e-7  # kgf; absolute error against analytic reference
    assert displacement_errors[-1] < 1e-9  # mm, including all common nodes


@pytest.mark.parametrize("profile", ["constant", "step", "linear"])
def test_three_support_reference_equilibrium_and_compatibility(profile):
    r = _redundant_ratio(profile)
    ra, rb, rc = Q*L*np.array([(1-r)/2, r, (1-r)/2])
    assert ra+rb+rc-Q*L == pytest.approx(0, abs=1e-10)
    assert rb*L/2+rc*L-Q*L*L/2 == pytest.approx(0, abs=1e-7)
    for t in (0.0, 0.5, 1.0):
        v, _ = _elastic_reference(t, profile, r)
        assert v == pytest.approx(0, abs=1e-12)
    assert P(0)+r*MU_LEFT(0) == pytest.approx(0, abs=1e-15)
    assert P(1)+r*MU_RIGHT(1) == pytest.approx(0, abs=1e-15)
    before = _elastic_reference(np.nextafter(0.5, 0), profile, r)
    after = _elastic_reference(np.nextafter(0.5, 1), profile, r)
    np.testing.assert_allclose(before, after, rtol=0, atol=1e-12)


def test_two_support_reactions_invariant_and_deflection_changes_with_ei():
    result = solve_reactions_2support(L, (0, L), [DistUniform("q", 0, L, Q)])
    assert list(result.reacciones.values()) == pytest.approx([60, 60], abs=1e-10)
    midspan = []
    x = np.linspace(0, L, 2401)
    moment = Q*x*(L-x)/2  # independent static section cut
    for profile in ("constant", "linear"):
        actual = compute_total_deflection(x, moment, E, I0*_stiffness_ratio(x/L, profile), (0, L), 0)
        expected = [_elastic_reference(t, profile, 0)[0] for t in (0, 0.25, 0.5, 0.75, 1)]
        np.testing.assert_allclose(np.interp(L*np.array([0, .25, .5, .75, 1]), x, actual.v_load_mm),
                                   expected, rtol=0, atol=1e-7)
        midspan.append(expected[2])
    assert midspan[0] == pytest.approx(-5*Q*L**4/(384*EI0), abs=1e-12)
    assert abs(midspan[1]) < abs(midspan[0])
    # Neither EI nor deflection is an input to the two-support equilibrium API.


@pytest.mark.parametrize("profile", ["constant", "step", "linear"])
@pytest.mark.parametrize("middle_support", [False, True], ids=["two", "three"])
def test_uniform_stiffness_scale_reference_invariants(profile, middle_support):
    delta, flexibility = _compatibility_integrals(profile)
    r = -delta/flexibility if middle_support else 0.0
    baseline = np.array([_elastic_reference(t, profile, r) for t in (.25, .5, .75)])
    for scale in (0.25, 7.0):
        scaled_r = -(delta/scale)/(flexibility/scale) if middle_support else 0.0
        assert scaled_r == pytest.approx(r, abs=1e-14)
        actual = [_elastic_reference(t, profile, scaled_r, scale) for t in (.25, .5, .75)]
        np.testing.assert_allclose(actual, baseline/scale, rtol=1e-12, atol=1e-12)


def test_continuous_two_point_gauss_requires_convergence_not_exactness():
    # Quadrature experiment for this polynomial/log benchmark only. It does
    # not use the production diagram, mesh, flexibility helper or UI.
    exact_r = _redundant_ratio("linear")
    errors = []
    for subdivisions in (1, 2, 4, 8, 16, 32, 64):
        delta, flexibility = 0.0, 0.0
        for a, b, mu in ((0., .5, MU_LEFT), (.5, 1., MU_RIGHT)):
            h = (b-a)/subdivisions
            mid = a + (np.arange(subdivisions)+.5)*h
            nodes = np.column_stack((mid-h/(2*np.sqrt(3)), mid+h/(2*np.sqrt(3))))
            g = 1+3*nodes
            delta += h/2*np.sum(P(nodes)*mu(nodes)/g)
            flexibility += h/2*np.sum(mu(nodes)**2/g)
        errors.append(abs(-delta/flexibility-exact_r)*Q*L)
    assert errors[0] > 1e-3  # a single 2-node rule is not exact for 1/EI(x)
    assert all(b < a for a, b in zip(errors, errors[1:])), errors
    # The coarsest pair is pre-asymptotic (error ratio about 4.12).
    # Require the fourth-order regime only after that pair, not at arbitrary h.
    assert all(b < a/8 for a, b in zip(errors[1:], errors[2:])), errors
    assert errors[-1] < 1e-7  # kgf, required convergence for this smooth profile


def test_deflection_with_compatible_reference_reactions_converges():
    # Supplies independent compatible reactions, NOT solve_reactions_3support.
    r = _redundant_ratio("linear")
    probes = np.linspace(0, 1, 33)
    expected = np.array([_elastic_reference(t, "linear", r)[0] for t in probes])
    errors = []
    for samples in (321, 641, 1281):
        x = np.linspace(0, L, samples)
        moment = Q*L*(1-r)/2*x + Q*L*r*np.maximum(x-L/2, 0) - Q*x*x/2
        actual = compute_total_deflection(x, moment, E, I0*(1+3*x/L), (0, L), 0)
        errors.append(float(np.max(abs(np.interp(probes*L, x, actual.v_load_mm)-expected))))
        assert np.interp(L/2, x, actual.v_load_mm) == pytest.approx(0, abs=1e-5)
    assert errors[1] < errors[0]/3 and errors[2] < errors[1]/3, errors
    assert errors[-1] < 3e-7  # mm: double trapezoidal integration, O(h**2)


def test_imposed_reactions_can_balance_but_violate_rigid_supports():
    # Prescribed (30,60,30) kgf, not the compatible (22.5,75,22.5).
    ra, rb, rc = 30., 60., 30.
    assert ra+rb+rc-Q*L == 0
    assert rb*L/2+rc*L-Q*L*L/2 == 0
    v, _ = _elastic_reference(.5, "constant", rb/(Q*L))
    assert v == pytest.approx(-Q*L**4/(384*EI0), abs=1e-12)
    assert abs(v) > .02  # incompatible even with constant EI
