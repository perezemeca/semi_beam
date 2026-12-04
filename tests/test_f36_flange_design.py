"""Approved F36 flange design sizes; no inference of supply/heat traceability.

References use 1 kgf/cm2 = 0.0980665 MPa and rectangular parallel axes,
not the audited strength selector. Geometry stays in exact inches * 25.4.
"""
import math

import pytest

from semi_beam.materials.applicability import resolve_applicability, assess_checks
from semi_beam.materials.material_db import MaterialDB, default_materials_path
from semi_beam.sections.component_check import component_flex_checks
from semi_beam.sections.longitudinal_profile import SectionGeometry
from semi_beam.services.study_storage import save_study_file, load_study_file
from test_material_thickness_diagnostic import configure, reference
from test_reliability_stage1_ui import ui, export_capture


def check_section(geometry, moment):
    db = MaterialDB.from_txt(default_materials_path())
    section = geometry.make_section(450., .25, station_mm=4000.)
    return component_flex_checks(section, moment, n_beams=2,
        material_ids=dict(top="F36", bot="F36", web="STR900MC", piso="F36"),
        admissibles={m.id: m.sigma_adm_kgcm2 for m in db.materials}, material_records=db.by_id)


@pytest.mark.parametrize("inch,fy_mpa", [(.5,355.),(.625,355.),(.75,345.)])
@pytest.mark.parametrize("sign", [-1.,1.])
def test_120_mpa_reference_per_flange(inch, fy_mpa, sign):
    tf = inch*25.4
    inertia,c,_ = reference(tf,1.)
    moment = sign*(120./.0980665)*inertia/c
    checks = check_section(SectionGeometry(inch,inch),moment)
    flanges = [r for r in checks if "ala " in r["component"]]
    assert len(flanges)==2
    for row in flanges:
        assert row["accredited"]
        assert row["sigma_calc_kgcm2"] == pytest.approx(120./.0980665, rel=2e-13)
        assert row["sigma_adm_kgcm2"] == pytest.approx(fy_mpa/.0980665, rel=2e-13)
        assert row["fs"] == pytest.approx(fy_mpa/120., rel=2e-13)
        assert row["pieces"][0]["thickness_mm"] == tf
    assert assess_checks(checks,2.9)["ok"] is (fy_mpa==355.)


@pytest.mark.parametrize("inch", [.5,.625,.75])
@pytest.mark.parametrize("direction", [-math.inf,math.inf])
def test_adjacent_float_is_not_an_approved_nominal_size(inch,direction):
    mat = MaterialDB.from_txt(default_materials_path()).get("F36")
    t = math.nextafter(inch*25.4,direction)
    result = resolve_applicability(mat,"base_ala_sup",t,width_mm=127.)
    assert result.accredited
    assert result.effective_fy_kgcm2 is None


@pytest.mark.parametrize("piece,width,thickness", [
    ("piso",127.,12.7), ("base_alma",127.,12.7),
    ("bastidor_izq_ala_sup",127.,12.7), ("chapon",127.,12.7),
    ("base_ala_sup",126.,12.7), ("base_ala_inf",128.,12.7),
    ("base_ala_sup",127.,.375*25.4), ("base_ala_inf",127.,15.9),
    ("base_ala_inf",127.,19.), ("base_ala_sup",None,12.7),
])
def test_other_pieces_widths_and_sizes_keep_catalogue_strength(piece,width,thickness):
    mat = MaterialDB.from_txt(default_materials_path()).get("F36")
    result = resolve_applicability(mat,piece,thickness,width_mm=width)
    assert result.accredited
    assert result.effective_fy_kgcm2 is None
    assert mat.sigma_adm_kgcm2 == 3619.993


def test_different_flange_sizes_use_their_own_strength_before_grouping():
    # Independent rectangles: lower flange, web, upper flange. Two beams.
    top,bot,h,tw,b = .5*25.4,.75*25.4,450.,6.35,127.
    rects = [(b,bot,bot/2),(tw,h,bot+h/2),(b,top,bot+h+top/2)]
    area=sum(w*t for w,t,y in rects)
    neutral=sum(w*t*y for w,t,y in rects)/area
    inertia=2*sum(w*t**3/12+w*t*(y-neutral)**2 for w,t,y in rects)/1e4
    moment=200000.
    rows={r["component"]:r for r in check_section(SectionGeometry(.5,.75),moment)}
    for name,fy,c in [("superior",355.,(bot+h+top-neutral)/10),
                      ("inferior",345.,neutral/10)]:
        row=rows["Viga principal - ala "+name]
        assert row["fs"] == pytest.approx((fy/.0980665)/(moment*c/inertia),rel=2e-13)
        assert row["accredited"]


def test_zero_demand_and_uncovered_floor_are_separate_from_flange_approval():
    checks=check_section(SectionGeometry(.75,.5,include_piso=True,piso_thickness_mm=12.7),0.)
    assert all(r["no_flex_demand"] for r in checks)
    assert all(r["accredited"] for r in checks if "ala " in r["component"])
    floor=next(r for r in checks if r["component"]=="Piso")
    assert floor["accredited"] and floor["sigma_adm_kgcm2"]==3619.993
    assert assess_checks(checks,2.9)["ok"] is True


@pytest.mark.parametrize("size,inch,fy,web,expected", [
    ("1/2",.5,355.,"STR900MC",True),
    ("5/8",.625,355.,"STR900MC",True),
    ("3/4",.75,345.,"STR900MC",False),
    ("3/4",.75,345.,"F24",False),  # Backed flange failure survives missing web coverage.
    ("1/2",.5,355.,"F24",False),
])
def test_existing_study_ui_longitudinal_and_real_docx(ui,monkeypatch,tmp_path,size,inch,fy,web,expected):
    _,window=ui; tab=window.tab_reactions; window.tabs.setCurrentWidget(tab)
    inertia,c,_=reference(inch*25.4,1.)
    moment=(120./.0980665)*inertia/c
    force=moment/200.  # P*8000/4/10, kgf cm.
    tab.import_state({"mode_index":0,"L":8000.,"x_a":0.,"x_b":8000.,
        "loads":[{"type":"Puntual","magnitude":str(force),"position":"4000","length":""}]})
    panel=tab.section_panel
    configure(panel,material="F36",thickness=size,material_web=web)
    # Existing serialized fields, no new product/certificate selection or migration.
    old_state=tab.export_state()
    study=tmp_path/"existing_f36.sbeam"
    save_study_file(study,window._export_study_state())
    window._apply_study_state(load_study_file(study))
    tab.recompute_now()
    assert tab.export_state()==old_state
    card=panel._collect_section_export_cards()[1]
    assert card["ok"] is expected and panel._row_flex_ok[1] is expected
    assert card["assessment"]["complete"]
    assert card["fs_top"] == pytest.approx(fy/120.,rel=2e-13)
    assert card["fs_bot"] == pytest.approx(fy/120.,rel=2e-13)
    for combo in (panel.cmb_mat_top,panel.cmb_mat_bot):
        assert combo.currentData()=="F36"
        # Presentation now exposes the same effective per-piece yield in MPa.
        assert combo.currentText() == f"F36 · fy {fy:g} MPa"
        assert combo.toolTip() == combo.currentText()
    assert card["t_top_mm"] == inch*25.4 and card["t_bot_mm"] == inch*25.4
    result=panel.longitudinal_result()
    assert result.status == {True:"Cumple longitudinalmente",False:"No cumple longitudinalmente",
                            None:"Verificación longitudinal incompleta"}[expected]
    assert result.complete,result.diagnostics
    expected_fs = min(fy/120., 2396.333/(moment*(450./20)/inertia)) if web=="F24" else fy/120.
    assert result.critical.fs == pytest.approx(expected_fs,rel=2e-13)
    assert result.verified_critical == result.critical
    assert result.verified_critical.x_mm == 4000.
    if result.complete:
        assert result.upper_utilization >= 2.9/expected_fs-1e-13
        assert result.upper_utilization == pytest.approx(2.9/expected_fs,rel=1e-8)
    captured=export_capture(window,tab,monkeypatch,tmp_path)
    assert captured["verification"]["longitudinal"]==result.to_dict()
    assert captured["verification"]["cards"][1]["ok"] is expected
    text="\n".join(captured["doc_paragraphs"]+[" ".join(r) for r in captured["doc_rows"]])
    assert result.status in text and "Suministro real no acreditado" not in text
    rows=[r for r in captured["doc_rows"] if r[0] in (
        "Viga principal - ala superior","Viga principal - ala inferior") and "F36" in r]
    assert rows
    for row in rows:
        # Real DOCX component table carries per-piece effective strength and state.
        assert row[6] == f"{fy/.0980665:.2f}".replace(".",",")
    center_conclusion=[p for p in captured["doc_paragraphs"] if p.startswith("Conclusión: la sección 2:")]
    assert len(center_conclusion)==1
    assert ("NO CUMPLE" in center_conclusion[0]) is (expected is False)
    if expected is None:
        assert "Verificación incompleta" in center_conclusion[0]
