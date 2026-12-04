"""Independent static/rectangle references and explicit coverage contracts."""
from dataclasses import replace
import math

import numpy as np
import pytest

from semi_beam.engine.diagrams import VMDiagram
from semi_beam.sections.longitudinal_profile import (
    LongitudinalSectionProfile, SectionGeometry, SectionStation,
)
from semi_beam.sections.longitudinal_check import (
    LongitudinalOptions, evaluate_longitudinal, summary_lines,
)


IDS = dict(top="F24", bot="F24", web="F24", piso="F24")
ADM = {"F24": 2396.333, "SAE1010": 1835.489}


def profile(stations=None, **geometry):
    return LongitudinalSectionProfile(SectionGeometry(.5, .5, **geometry), tuple(
        stations if stations is not None else (SectionStation(0,450,.25), SectionStation(8000,450,.25))))


def diagram(*, point=1000., couple=0., couple_x=4000.):
    # Independent equilibrium: P at midspan, external couple CCW+ at couple_x.
    ra, rb = point/2+couple/8000, point/2-couple/8000
    return VMDiagram(0.,8000.,np.array([0.,4000.,8000.]),np.array([ra,-point,rb]),
                     np.array([]),np.array([]),np.array([]),
                     np.array([couple_x]),np.array([couple]))


def run(p=None, d=None, required=2.9, **kw):
    return evaluate_longitudinal(p or profile(), d or diagram(), (0.,8000.), IDS, ADM, required, **kw)


def inertia_and_c():
    b, tf, h, tw = 127.,12.7,450.,6.35
    return 2*(2*(b*tf**3/12+b*tf*(h/2+tf/2)**2)+tw*h**3/12)/1e4, (h/2+tf)/10


@pytest.mark.parametrize("force", [0., 1000., -1000., 10000.])
def test_constant_section_global_reference_and_configured_fs(force):
    result = run(d=diagram(point=force), required=3.7)
    assert result.complete, result.diagnostics
    inertia, c = inertia_and_c()
    expected = math.inf if force == 0 else ADM["F24"]*inertia/(abs(force)*200*c)
    assert result.critical.fs == pytest.approx(expected, rel=1e-13)
    assert result.status == ("Cumple longitudinalmente" if expected >= 3.7 else "No cumple longitudinalmente")
    if force:
        assert result.critical.x_mm == 4000
    assert result.upper_utilization >= result.critical.utilization


@pytest.mark.parametrize("force", [1000., 10000.])
def test_partial_domain_cannot_pass_but_retains_confirmed_failure(force):
    result = run(profile([SectionStation(1000,450,.25),SectionStation(6000,450,.25)]),diagram(point=force))
    assert not result.complete
    assert result.status == ("No cumple longitudinalmente" if force == 10000 else "Verificación longitudinal incompleta")
    assert result.critical.x_mm == 4000
    assert result.covered_intervals_mm == ((1000.,4000.),(4000.,6000.))
    assert "no se extrapola" in " ".join(result.diagnostics)


@pytest.mark.parametrize("couple", [2e7, -2e7])
@pytest.mark.parametrize("position", [2000.,4000.,8000.])
def test_couple_both_lateral_limits_and_loaded_end(couple, position):
    result = run(d=diagram(point=0,couple=couple,couple_x=position))
    assert result.complete, result.diagnostics
    # M left=C*x/L, M right=C*x/L-C; no fictitious M=0 at loaded end.
    expected_m = max(abs(couple*position/8000),abs(couple*(position/8000-1)))/10
    inertia,c = inertia_and_c()
    assert abs(result.critical.moment_kgf_cm) == pytest.approx(expected_m, rel=1e-13)
    assert result.critical.fs == pytest.approx(ADM["F24"]*inertia/(expected_m*c),rel=1e-13)
    assert result.critical.x_mm == position
    assert result.critical.side in ("izquierdo", "derecho", "puntual")


def test_chapon_end_included_point_does_not_hide_bare_right_limit():
    # Load peak at the plate end: exact point includes the plate; x+ is bare.
    p = profile(include_chapon=True, chapon_end_mm=4000., chapon_thickness_mm=25.4)
    result = run(p,diagram(point=10000.))
    assert result.complete, result.diagnostics
    inertia,c = inertia_and_c()
    assert result.critical.fs == pytest.approx(ADM["F24"]*inertia/(2e6*c),rel=1e-13)
    assert result.critical.x_mm == 4000
    assert result.critical.side == "derecho"
    assert result.status == "No cumple longitudinalmente"


@pytest.mark.parametrize("options", [
    dict(include_piso=True),
    dict(include_bastidor=True),
    dict(include_bastidor=True,include_frame_reinforcement=True),
    dict(include_bastidor=True,include_frame_reinforcement=True,include_piso=True,include_chapon=True,chapon_end_mm=2700.),
])
def test_existing_composite_options_are_bounded_without_mesh_assumption(options):
    p = profile([SectionStation(0,400,.25),SectionStation(8000,550,.3125)],**options)
    result = run(p)
    assert result.complete, result.diagnostics
    assert result.status == "Cumple longitudinalmente"
    # Sampled points are a supplemental falsification check, not the coverage proof.
    from semi_beam.sections.component_check import component_flex_checks
    for x in np.linspace(0,8000,31):
        checks = component_flex_checks(p.section_at(x), diagram().eval_M(x)/10,
                                       n_beams=2,material_ids=IDS,admissibles=ADM)
        assert all(2.9/row["fs"] <= result.upper_utilization+1e-10 for row in checks)


def test_invalid_interpolated_geometry_keeps_other_valid_failure():
    p = profile([SectionStation(0,450,.25),SectionStation(4000,450,.25, 2),
                 SectionStation(8000,450,1.)])
    # At the fixed 45 mm inner face, a web thicker than 18.5 mm
    # exceeds the 127 mm flange before switching to one web at x=8000.
    with pytest.raises(ValueError, match="almas laterales"):
        p.section_at(7999.)
    result = run(p,diagram(point=20000.))
    assert not result.complete
    assert result.status == "No cumple longitudinalmente"
    assert result.covered_intervals_mm == ((0.,4000.),)
    assert any("alma" in reason for reason in result.diagnostics)


@pytest.mark.parametrize("bad", [None,0.,float('nan'),float('inf')])
def test_missing_or_invalid_material_does_not_erase_other_component_failure(bad):
    ids = {**IDS,"web":"UNKNOWN"}
    result = evaluate_longitudinal(profile(),diagram(point=10000.),(0,8000),ids,
                                   {**ADM,"UNKNOWN":bad},2.9)
    assert not result.complete
    assert result.status == "No cumple longitudinalmente"
    assert result.critical.material == "F24"


@pytest.mark.parametrize("force", [1000.,10000.])
def test_unaccredited_search_is_explicit_even_if_point_failure_found(force):
    result = run(d=diagram(point=force), options=LongitudinalOptions(max_evaluations=4))
    assert not result.complete
    assert result.evaluations == 4
    assert result.status == ("No cumple longitudinalmente" if force == 10000 else "Verificación longitudinal incompleta")
    assert any("Presupuesto" in s for s in result.diagnostics)


def test_no_refinement_does_not_certify_variable_section():
    p = profile([SectionStation(0,250,.25),SectionStation(8000,650,.25)])
    # Full-span UDL has a smooth interior utilization maximum in this taper;
    # unlike a monotone half-span under central P, its initial bound is loose.
    d = VMDiagram(0,8000,np.array([0.,8000.]),np.array([4000.,4000.]),
                  np.array([0.]),np.array([8000.]),np.array([-1.]),np.array([]),np.array([]))
    result = run(p, d, options=LongitudinalOptions(max_depth=0))
    assert not result.complete
    assert any("refinamiento" in s for s in result.diagnostics)


@pytest.mark.parametrize("stations", [[],[SectionStation(4000,450,.25)],
    [SectionStation(0,450,.25),SectionStation(8000,450,.25),SectionStation(8000,500,.25)]])
def test_absent_or_conflicting_profile_never_certifies(stations):
    result = run(profile(stations))
    assert not result.complete
    assert result.status == "Verificación longitudinal incompleta"


def test_invalid_chapon_and_nonfinite_diagram():
    assert not run(profile(include_chapon=True)).complete
    d = diagram()
    assert not run(d=replace(d,pf_Fy=np.array([math.nan,-1000,500]))).complete


def test_graph_sampling_range_and_mechanical_subdivision_do_not_change_envelope():
    p = profile([SectionStation(0,250,.25),SectionStation(8000,650,.25)])
    d = diagram()
    result = run(p,d)
    split = replace(d,x_start=-10000,x_end=20000,
                    pf_x=np.append(d.pf_x,1234.567),pf_Fy=np.append(d.pf_Fy,0.))
    other = run(p,split)
    assert result.complete and other.complete
    assert other.critical.x_mm == pytest.approx(result.critical.x_mm,abs=1e-6)
    assert other.critical.fs == pytest.approx(result.critical.fs,rel=1e-12)


@pytest.mark.parametrize("delta", [-.0001,.0001])
def test_precision_near_acceptance_limit_does_not_round_demand(delta):
    inertia,c = inertia_and_c()
    m = ADM["F24"]*inertia/(c*2.9)+delta
    result = run(d=diagram(point=m/200))
    expected = ADM["F24"]*inertia/(m*c)
    assert result.critical.fs == pytest.approx(expected,rel=1e-13)
    assert result.complete, result.diagnostics
    assert result.status == ("No cumple longitudinalmente" if delta > 0 else "Cumple longitudinalmente")


def test_summary_identifies_scope_and_partial_failure():
    result = run(profile([SectionStation(1000,450,.25),SectionStation(6000,450,.25)]),diagram(point=10000.))
    text = "\n".join(summary_lines(result.to_dict()))
    assert "No cumple longitudinalmente" in text and "parcial" in text
    assert "[0, 8000]" in text and "Cortante separado" in text


def test_double_web_switch_uses_bare_right_limit():
    p = profile([SectionStation(0,450,.25, 2),SectionStation(4000,450,.25),
                 SectionStation(8000,450,.25)])
    result = run(p,diagram(point=10000.))
    assert result.complete,result.diagnostics
    inertia,c = inertia_and_c()
    assert result.critical.fs == pytest.approx(ADM["F24"]*inertia/(2e6*c),rel=1e-13)
    assert result.critical.x_mm == 4000


def test_couple_coincident_with_chapon_end_keeps_coherent_sides():
    p = profile(include_chapon=True,chapon_end_mm=4000.,chapon_thickness_mm=25.4)
    result = run(p,diagram(point=0.,couple=4e7,couple_x=4000.))
    assert result.complete,result.diagnostics
    inertia,c = inertia_and_c()
    assert result.critical.fs == pytest.approx(ADM["F24"]*inertia/(2e6*c),rel=1e-13)
    assert result.critical.side == "derecho"
    assert result.critical.moment_kgf_cm == pytest.approx(-2e6,rel=1e-13)


def test_refinement_tightens_envelope_against_independent_taper_reference():
    p = profile([SectionStation(0,250,.25),SectionStation(8000,650,.25)])
    q = 1.8559532780124828
    d = VMDiagram(0,8000,np.array([0.,8000.]),np.array([q*4000,q*4000]),
                  np.array([0.]),np.array([8000.]),np.array([-q]),np.array([]),np.array([]))
    expected_u = 2.9/2.7692426781303596
    results = [run(p,d,options=LongitudinalOptions(utilization_rtol=rtol)) for rtol in (1e-5,1e-8,1e-10)]
    for result,rtol in zip(results,(1e-5,1e-8,1e-10)):
        assert result.complete,result.diagnostics
        assert result.critical.utilization == pytest.approx(expected_u,rel=1e-12)
        assert result.upper_utilization >= expected_u-1e-12
        assert result.upper_utilization-result.critical.utilization <= 1e-10+rtol*expected_u
    assert results[-1].upper_utilization < results[0].upper_utilization
    assert results[-1].evaluations >= results[0].evaluations


@pytest.mark.parametrize("domain",[(0,), (0,float('nan')), (8000,0)])
def test_bad_domain_has_presentable_incomplete_result(domain):
    result = evaluate_longitudinal(profile(),diagram(),domain,IDS,ADM,2.9)
    assert not result.complete
    assert "incompleta" in " ".join(summary_lines(result.to_dict()))


@pytest.mark.parametrize("known_center",[False,True])
def test_omitted_row_only_allows_failure_at_explicit_valid_station(known_center):
    stations=[SectionStation(0,450,.25),SectionStation(8000,450,.25)]
    if known_center:
        stations.append(SectionStation(4000,450,.25))
    p=LongitudinalSectionProfile(SectionGeometry(.5,.5),tuple(stations),("Fila omitida: altura inválida",))
    result=run(p,diagram(point=10000.))
    assert not result.complete and not result.covered_intervals_mm
    assert result.status == ("No cumple longitudinalmente" if known_center else "Verificación longitudinal incompleta")
    assert result.critical.x_mm in {s.x_mm for s in stations}
