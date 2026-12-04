"""F10 design applicability; mechanical references independent of the selector.

Existing catalogue numbers are not changed. STR900MC is the reviewed design
product; none of these tests claims traceability of delivered steel.
"""
from dataclasses import replace

import pytest

from semi_beam.materials.applicability import resolve_applicability, assess_checks
from semi_beam.materials.material_db import MaterialDB, default_materials_path
from semi_beam.sections.component_check import component_flex_checks
from semi_beam.sections.longitudinal_profile import SectionGeometry
from test_material_thickness_diagnostic import configure, reference
from test_reliability_stage1_ui import ui, export_capture


@pytest.mark.parametrize("identity,t,backed,reason", [
    ("STR900MC", 3., True, ""), ("STR900MC", 10., True, ""),
    ("STR900MC", 10.000000002, False, "fuera"),
    ("MLC420", 12.7, False, "fuera"), ("F36", 6.35, True, ""),
    ("STR700MC", 6.35, True, ""),
    ("STR700MC", 9.525, True, ""), ("HDOX450", 9.525, True, ""),
    ("SAE1010", 6.35, True, ""),
    ("STR900MC", float("nan"), False, "finito"),
    ("STR900MC", 0., False, "positivo"),
])
def test_piece_applicability(identity, t, backed, reason):
    mat = MaterialDB.from_txt(default_materials_path()).get(identity)
    result = resolve_applicability(mat, "ala superior", t)
    assert result.accredited is backed
    assert reason in result.description()
    assert bool(result.reasons) is not backed


def test_defined_values_and_provenance_do_not_require_documentary_match():
    mat = MaterialDB.from_txt(default_materials_path()).get("STR900MC")
    for changed in (replace(mat, sigma_adm_kgcm2=10000.), replace(mat, thk_max_mm=12.7),
                    replace(mat, grade="otro"), replace(mat, sigma_basis="TYPICAL")):
        assert resolve_applicability(changed, "alma", 6.35).accredited


def test_each_plate_keeps_its_thickness_before_grouping():
    db = MaterialDB.from_txt(default_materials_path())
    geometry = SectionGeometry(3/8, 5/16, include_bastidor=True, include_piso=True,
        piso_thickness_mm=3.175, include_chapon=True, chapon_end_mm=8000.,
        chapon_thickness_mm=7.9375, include_frame_reinforcement=True,
        frame_reinforcement_thickness_mm=9.525)
    sec = geometry.make_section(450., .25, station_mm=1000.,
        web_count=2,)
    checks = component_flex_checks(sec, 200000., n_beams=2,
        material_ids={k:"STR900MC" for k in ("top","bot","web","piso")},
        admissibles={m.id:m.sigma_adm_kgcm2 for m in db.materials}, material_records=db.by_id)
    pieces = {p["piece"]:p for c in checks for p in c["pieces"]}
    assert len([p for p in pieces if p.startswith("viga_") and "alma" in p]) == 4
    for name,piece in pieces.items():
        expected = (9.525 if name.endswith("refuerzo") else 4.7625) if name.startswith("bastidor") else (
            6.35 if "alma" in name else 9.525 if name.endswith("ala_sup") else
            7.9375 if name.endswith("ala_inf") or name=="chapon" else 3.175)
        assert piece["thickness_mm"] == pytest.approx(expected, rel=1e-14)
    assert assess_checks(checks,2.9)["ok"] is True


@pytest.mark.parametrize("case", ["backed", "incomplete", "mixed"])
def test_design_ui_and_real_docx_share_applicability(ui, monkeypatch, tmp_path, case):
    _, window = ui
    tab = window.tab_reactions
    window.tabs.setCurrentWidget(tab)
    strength = 9177.446
    tf = 12.7 if case=="incomplete" else 9.525
    # M=P*L/4 /10; independent rectangle inertia reference, target FS=2.5.
    force = strength/reference(tf,200.)[2]/2.5 if case=="mixed" else 1000.
    tab.import_state({"mode_index":0,"L":8000.,"x_a":0.,"x_b":8000.,
        "loads":[{"type":"Puntual","magnitude":str(force),"position":"4000","length":""}]})
    panel=tab.section_panel
    configure(panel, material="MLC420" if case=="incomplete" else "STR900MC",
              thickness="1/2" if case=="incomplete" else "3/8",
              **({"material_top":"MLC420"} if case=="mixed" else {}))
    tab.recompute_now()
    cards=panel._collect_section_export_cards()
    current=cards[1]
    expected = {"backed":True,"incomplete":None,"mixed":False}[case]
    assert current["ok"] is expected
    assert panel._row_flex_ok[1] is expected
    assert current["sigma_top_kgcm2"] == pytest.approx(reference(tf,force*200.)[2],rel=1e-12)
    result=panel.longitudinal_result()
    assert result.status == {"backed":"Cumple longitudinalmente", "incomplete":"Verificación longitudinal incompleta",
                             "mixed":"No cumple longitudinalmente"}[case]
    assert result.complete is (case!="incomplete")
    if case=="mixed":
        assert result.critical.fs == pytest.approx(2.5*4282.808/9177.446,rel=1e-12)
        assert result.verified_critical == result.critical
    assert current["shear"]["assessment"]["complete"]  # Web thickness remains in range.
    captured=export_capture(window,tab,monkeypatch,tmp_path)
    assert captured["verification"]["longitudinal"] == result.to_dict()
    text="\n".join(captured["doc_paragraphs"]+[" ".join(r) for r in captured["doc_rows"]])
    assert result.status in text
    assert "Suministro real no acreditado" not in text
    assert "indicativo" not in text
    if case=="incomplete":
        assert "Verificación incompleta" in text  # Real thickness outside range.
    if case=="mixed":
        assert "Gobierna: Viga principal - ala superior (MLC420)" in text
    for row in captured["doc_rows"]:
        if case=="incomplete" and "MLC420" in row and row[0] in (
                "Viga principal - ala superior", "Viga principal - ala inferior"):
            assert "CUMPLE" not in row and "Cumple" not in row


def test_interpolated_applicability_adds_conditional_and_range_boundaries(ui):
    _,window=ui; tab=window.tab_reactions; window.tabs.setCurrentWidget(tab)
    tab.import_state({"mode_index":0,"L":8000.,"x_a":0.,"x_b":8000.,
        "loads":[{"type":"Puntual","magnitude":"1000","position":"4000","length":""}]})
    configure(tab.section_panel, material="STR900MC", thickness="3/8", material_web="STR700MC", rows=[
        {"x_mm":0.,"h_web_mm":450.,"t_web_in":"1/4"},
        {"x_mm":8000.,"h_web_mm":450.,"t_web_in":"5/8"}])
    tab.recompute_now()
    result=tab.section_panel.longitudinal_result()
    assert not result.complete and result.status=="Verificación longitudinal incompleta"
    diagnostics="\n".join(result.diagnostics)
    for limit in (10.,):
        crossing=(limit-6.35)*8000/(15.875-6.35)
        assert f"{crossing:.12g}" in diagnostics
    assert "fuera" in diagnostics
    assert "identificación" not in diagnostics and ">8" not in diagnostics


@pytest.mark.parametrize("delta", [-.0001, .0001])
def test_backed_near_limit_preserves_raw_fs_in_ui_and_docx(ui, monkeypatch, tmp_path, delta):
    _,window=ui; tab=window.tab_reactions; window.tabs.setCurrentWidget(tab)
    inertia,c,_=reference(9.525,1.)
    moment=9177.446*inertia/c/2.9+delta
    force=moment/200.
    tab.import_state({"mode_index":0,"L":8000.,"x_a":0.,"x_b":8000.,
        "loads":[{"type":"Puntual","magnitude":str(force),"position":"4000","length":""}]})
    configure(tab.section_panel, material="STR900MC", thickness="3/8")
    tab.recompute_now()
    card=tab.section_panel._collect_section_export_cards()[1]
    assert card["ok"] is (delta<0)
    assert card["governing_component"]["fs"] == pytest.approx(9177.446/reference(9.525,moment)[2],rel=1e-13)
    from test_integer_presentation import displayed
    assert displayed(tab.section_panel.tbl, 1, tab.section_panel.COL_FS) == "2.90"
    captured=export_capture(window,tab,monkeypatch,tmp_path)
    assert captured["verification"]["cards"][1]["ok"] is (delta<0)
    conclusions=[p for p in captured["doc_paragraphs"] if p.startswith("Conclusión: la sección 2:")]
    assert len(conclusions)==1 and ("NO CUMPLE" in conclusions[0]) is (delta>0)


def test_edit_range_export_and_reopen_preserve_selection_without_approval(ui, monkeypatch, tmp_path):
    _,window=ui; tab=window.tab_reactions; window.tabs.setCurrentWidget(tab)
    tab.import_state({"mode_index":0,"L":8000.,"x_a":0.,"x_b":8000.,
        "loads":[{"type":"Puntual","magnitude":"1000","position":"4000","length":""}]})
    panel=tab.section_panel
    configure(panel, material="STR900MC", thickness="3/8")
    tab.recompute_now()
    assert panel.longitudinal_result().status=="Cumple longitudinalmente"
    panel.cmb_t_top.setCurrentIndex(panel.cmb_t_top.findData("1/2"))
    assert panel.longitudinal_result() is None
    captured=export_capture(window,tab,monkeypatch,tmp_path)
    assert captured["verification"]["longitudinal"]["status"]=="Verificación longitudinal incompleta"
    state=panel.export_state()
    panel.import_state(state)
    tab.recompute_now()
    assert panel.export_state()==state
    assert panel.longitudinal_result().status=="Verificación longitudinal incompleta"
    assert panel.cmb_mat_top.currentData()=="STR900MC"
    assert panel.cmb_t_top.currentData()=="1/2"
    panel.cmb_t_top.setCurrentIndex(panel.cmb_t_top.findData("3/8"))
    tab.recompute_now()
    assert panel.longitudinal_result().status=="Cumple longitudinalmente"
