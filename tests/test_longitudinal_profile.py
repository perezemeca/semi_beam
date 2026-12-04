"""Qt-free profile contracts; independent twin-I and stage-20 mechanics oracles."""
from dataclasses import FrozenInstanceError, replace
import os
import subprocess
import sys

import numpy as np
import pytest

from semi_beam.sections.longitudinal_profile import (
    LongitudinalSectionProfile, SectionGeometry, SectionStation,
)
from semi_beam.domain.loads import DistUniform
from semi_beam.engine.variable_ei import EITolerances, solve_three_support_variable_ei
import test_variable_ei_reference_proposal as reference


def profile(geometry=None, stations=None):
    return LongitudinalSectionProfile(
        geometry or SectionGeometry(.5, .5),
        tuple(stations) if stations is not None else (
            SectionStation(0, 450, .25), SectionStation(1200, 450, .25)))


def twin_i(h=450.0, tw=6.35):
    # Independent rectangle theorem for two symmetric I beams, mm4.
    return 2*(2*(127*12.7**3/12 + 127*12.7*(h/2+12.7/2)**2) + tw*h**3/12)


def test_construction_and_evaluation_in_process_without_qt():
    script = """
import sys
from semi_beam.sections.longitudinal_profile import SectionGeometry, SectionStation, LongitudinalSectionProfile
p = LongitudinalSectionProfile(SectionGeometry(.5,.5), (SectionStation(0,450,.25),SectionStation(1200,450,.25)))
assert p.inertia_mm4([0,600,1200])[1] > 0
assert p.prepare_ei(E_kgf_mm2=21000, domain_mm=(0,1200)).values([600])[0] > 0
assert not any(k.startswith(("PySide6", "matplotlib")) for k in sys.modules)
"""
    completed = subprocess.run([sys.executable, "-B", "-c", script],
                               env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"),
                               capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr


def test_snapshot_copies_container_and_freezes_geometry_and_stations():
    stations = [SectionStation(0, 450, .25), SectionStation(1200, 450, .25)]
    p = LongitudinalSectionProfile(SectionGeometry(.5, .5), stations)
    stations[0] = SectionStation(0, 200, .25)
    assert p.stations[0].h_web_mm == 450
    with pytest.raises(FrozenInstanceError):
        p.geometry.t_top_in = .75
    with pytest.raises(FrozenInstanceError):
        p.stations[0].h_web_mm = 200


def test_units_and_whole_section_scope_no_extra_repartition():
    p = profile()
    assert p.section_at(600).props_mm()["Ix_mm4"] == pytest.approx(twin_i()/2, rel=1e-13)
    np.testing.assert_allclose(p.inertia_mm4([0, 600, 1200]), twin_i(), rtol=1e-13)
    ei = p.prepare_ei(E_kgf_mm2=21000, domain_mm=(0, 1200))
    assert ei.units == "kgf*mm^2"
    assert ei.values(np.array(600.0)) == pytest.approx(21000*twin_i(), rel=1e-13)
    assert ei.values(np.array([])).shape == (0,)
    assert ei.values(np.zeros((2, 3))).shape == (2, 3)
    # 1 in=25.4 mm; mm4/1e4=cm4, kgf*mm/10=kgf*cm.
    assert p.section_at(0).t_web_mm == 6.35
    i_cm4 = twin_i()/1e4
    moment_kgfmm = 1250000.
    c_mm = (450+25.4)/2
    assert (moment_kgfmm/10)*(c_mm/10)/i_cm4 == pytest.approx(
        (moment_kgfmm*c_mm/twin_i())*100, rel=1e-13)


def test_composite_is_already_whole_section():
    p = profile(SectionGeometry(.5, .5, include_piso=True))
    section = p.section_at(600)
    assert p.geometry.calculation_n_beams(section) == 1
    assert p.inertia_mm4([600])[0] == section.props_mm()["Ix_mm4"]
    assert p.prepare_ei(E_kgf_mm2=21000, domain_mm=(0, 1200)).values([600])[0] == (
        21000*section.props_mm()["Ix_mm4"])


def test_breakpoints_and_lateral_limits_declared_independently_of_query_mesh():
    p = profile(SectionGeometry(.5, .5, include_chapon=True, chapon_end_mm=700),
                [SectionStation(0,450,.25, 2), SectionStation(400,450,.25, 2),
                 SectionStation(1000,450,.25), SectionStation(1200,450,.25)])
    ei = p.prepare_ei(E_kgf_mm2=21000, domain_mm=(0, 1200))
    assert ei.breakpoints_mm == (0., 400., 700., 1000., 1200.)
    x = np.array([699.999,700,700.001,999.999,1000,1000.001])
    values = ei.values(x)
    assert values[0] == values[1] > values[2]
    assert values[2] == values[3] > values[4] == values[5]
    # Fixed inner spacing, even between two stations with interpolated dimensions.
    webs = [r for r in p.section_at(200).rects if r.label.startswith("viga_izq_alma")]
    assert webs[1].x0_mm-webs[0].x0_mm-webs[0].b_mm == pytest.approx(90)


def test_legacy_extension_and_duplicate_policy_are_separate_from_strict_domain():
    p = profile(stations=[SectionStation(1000,450,.25), SectionStation(0,400,.25),
                          SectionStation(1000,300,.25)])
    assert [s.x_mm for s in p.stations] == [0,1000]
    np.testing.assert_allclose(p.inertia_mm4([-1,1001]), [twin_i(400),twin_i(300)], rtol=1e-13)
    ei = p.prepare_ei(E_kgf_mm2=21000, domain_mm=(200,800))
    assert ei.domain_mm == (200,800)
    for x in (199.999,800.001):
        with pytest.raises(ValueError, match="dominio"):
            ei.values([x])
        with pytest.raises(ValueError, match="dominio"):
            ei.evaluator(np.array([x]))
    with pytest.raises(ValueError, match="cobertura"):
        p.prepare_ei(E_kgf_mm2=21000, domain_mm=(-1,1000))


@pytest.mark.parametrize("value", [0, -1, float("nan"), float("inf"), 1e308])
def test_invalid_modulus_or_overflow_rejected(value):
    with pytest.raises(ValueError):
        profile().prepare_ei(E_kgf_mm2=value, domain_mm=(0,1200))


@pytest.mark.parametrize("domain", [(-1,1200),(0,1201),(1200,0),(0,0),(0,float("inf")),(0,)])
def test_invalid_or_uncovered_domain_rejected(domain):
    with pytest.raises(ValueError):
        profile().prepare_ei(E_kgf_mm2=21000, domain_mm=domain)


@pytest.mark.parametrize("changes", [
    {"t_top_in": 0}, {"t_bot_in": float("nan")},
    {"n_beams": 0}, {"n_beams": 1.5},
    {"include_piso": True, "piso_width_mm": 0},
    {"include_bastidor": True, "bastidor_height_mm": 5},
    {"include_bastidor": True, "include_frame_reinforcement": True,
     "frame_reinforcement_thickness_mm": float("inf")},
    {"include_chapon": True}, {"include_chapon": True, "chapon_end_mm": -1},
])
def test_invalid_active_geometry_rejected_only_by_strict_adapter(changes):
    p = profile(replace(SectionGeometry(.5,.5), **changes))
    with pytest.raises(ValueError):
        p.prepare_ei(E_kgf_mm2=21000, domain_mm=(0,1200))


@pytest.mark.parametrize("station", [
    SectionStation(600,0,.25), SectionStation(600,450,0),
    SectionStation(float("nan"),450,.25),
    SectionStation(600,450,.25,None),
    SectionStation(600,450,.25,-1),
    SectionStation(600,450,.25,4),
])
def test_invalid_rows_cannot_be_silently_omitted_when_preparing_ei(station):
    p = profile(stations=[SectionStation(0,450,.25),station,SectionStation(1200,450,.25)])
    with pytest.raises(ValueError):
        p.prepare_ei(E_kgf_mm2=21000, domain_mm=(0,1200))


def test_interpolated_invalid_double_web_limit_is_diagnosed():
    # Left geometry fits. Right station is simple, but increasing t makes
    # the still-active left option overlap the flange before that station.
    p = profile(stations=[SectionStation(0,450,.25, 2),
                          SectionStation(1200,450,1.)])
    with pytest.raises(ValueError):
        p.prepare_ei(E_kgf_mm2=21000, domain_mm=(0,1200))


def test_no_station_completion_for_empty_or_single_station():
    for stations in ((), (SectionStation(0,450,.25),)):
        p = profile(stations=stations)
        with pytest.raises(ValueError, match="dos estaciones"):
            p.prepare_ei(E_kgf_mm2=21000, domain_mm=(0,1200))
    assert profile(stations=()).inertia_mm4([0]) is None
    assert profile().inertia_mm4([]) is None


@pytest.mark.parametrize("kind", ["constant","linear"])
def test_prepared_profile_with_variable_ei_against_independent_analytic_reference(kind):
    # Constant h and symmetric flanges make I affine in web thickness.
    # Choose t_end algebraically so I/I_start=1+3x/L. This is a numeric
    # snapshot benchmark, not a request to add this thickness to UI options.
    base_i = twin_i()
    tw_end = 6.35 if kind == "constant" else 6.35 + 3*base_i/(2*450**3/12)
    p = profile(stations=[SectionStation(0,450,.25),SectionStation(1200,450,tw_end/25.4)])
    ei = p.prepare_ei(E_kgf_mm2=21000, domain_mm=(0,1200))
    xs = np.linspace(0,1200,17)
    np.testing.assert_allclose(ei.values(xs), 21000*base_i*reference._stiffness_ratio(xs/1200,kind),
                               rtol=1e-13)
    result = solve_three_support_variable_ei(
        1200,0,600,1200,[DistUniform("q",0,1200,.1)],rigidity=ei,
        tolerances=EITolerances(), x_mm=xs)
    assert result.converged, result.message
    r = reference._redundant_ratio(kind)  # polynomial/log primitives, not solver
    np.testing.assert_allclose(list(result.reactions.reacciones.values()),
                               120*np.array([(1-r)/2,r,(1-r)/2]), rtol=1e-9,atol=1e-7)
    expected = np.array([reference._elastic_reference(
        x/1200,kind,r,stiffness_scale=base_i/reference.I0) for x in result.elastic.x_mm])
    np.testing.assert_allclose(result.elastic.v_mm,expected[:,0],rtol=0,atol=1e-8)
    np.testing.assert_allclose(result.elastic.theta_rad,expected[:,1],rtol=0,atol=1e-10)
    assert abs(result.compatibility_residual_mm) < 1e-8
