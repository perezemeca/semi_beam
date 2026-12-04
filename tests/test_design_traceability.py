"""Manual F16 provenance is persisted but never used to generate forces."""
import pytest
from semi_beam.services.equivalent_load_description import assess_equivalent_load
from semi_beam.services.equivalent_load_description import describe_equivalent_load
from semi_beam.services.study_storage import save_study_file, load_study_file, required_study_version
from test_reliability_stage1_ui import ui, prepare_semi, export_capture


@pytest.mark.parametrize("q,state,compatible", [(None,"not_applied",None),(0,"zero",True),
    (.1,"downward",True),(-.1,"upward",False),(-1e-16,"upward",False),(float("nan"),"invalid",None)])
def test_equivalent_policy_before_formatting(q,state,compatible):
    result=assess_equivalent_load(q)
    assert (result.state,result.compatible)==(state,compatible)


def test_legacy_report_without_span_still_exposes_negative_q_policy():
    text = describe_equivalent_load(-.1, None, lambda v, d: f"{v:.{d}f}")
    assert "Incompatible con el contrato" in text
    assert "falta el tramo" in text


def test_manual_inventory_real_docx_and_reopening_do_not_generate_weight(ui,monkeypatch,tmp_path):
    _,window=ui
    tab=prepare_semi(window,real=True,xk=0)
    tab.tbl.item(0,tab.COL_MAG).setText("5200")
    tab.tbl.item(0,tab.COL_POS).setText("6000")
    tab.btn_solve.click();before=tab.get_cache()
    values=dict(tare_source="Tara 8500 kg; declaración Lambert",reference_geometry="Plano original revisión A",
                included_weights="P1=5200 kgf sobre chasis; tara incluye trídem de 3300 kg",
                net_limits="Máximo bruto 25500 menos 3300 ya descontados: 22200 kgf")
    for key,value in values.items():tab.design_context_fields[key].setText(value)
    assert tab.get_cache() is None
    doc=export_capture(window,tab,monkeypatch,tmp_path)
    lines=doc["caso"].weight_traceability
    for value in values.values():assert any(value in line for line in lines)
    for line in lines:assert line in doc["doc_paragraphs"]
    assert any("Total de fuerzas" in line and "5200 kgf" in line for line in lines)
    tab.btn_solve.click();after=tab.get_cache()
    assert after.points==before.points and after.dists==before.dists
    for line in lines:assert line in tab.note_label.text()
    path=tmp_path/"manual_inventory.sbeam"
    save_study_file(path,window._export_study_state())
    window._apply_study_state(load_study_file(path));tab.btn_solve.click()
    assert tab.design_context()==values
    assert tab.get_cache().points==before.points


def test_optional_metadata_version_is_explicit(tmp_path,monkeypatch):
    from semi_beam.services import study_storage as storage
    assert required_study_version({"tabs":{"semi":{"design_context":{}}}})==1
    assert required_study_version({"tabs":{"reacciones":{"reaction_model":"rigid_variable_ei"}}})==2
    path=tmp_path/"new.sbeam"
    save_study_file(path,{"tabs":{"semi":{"design_context":{"tare_source":"declarada"}}}})
    assert load_study_file(path)["version"]==3
    monkeypatch.setattr(storage,"STUDY_FILE_VERSION",2)
    with pytest.raises(ValueError,match="Versión de estudio no soportada"):
        load_study_file(path)


def test_lift_q_and_manual_load_have_distinct_origins(ui):
    _,window=ui;tab=prepare_semi(window,directional=True)
    tab.chk_axis_lift.setChecked(True);tab.btn_solve.click()
    lines=tab.weight_traceability(tab.get_cache())
    assert any("P1: entrada manual" in s for s in lines)
    assert any("acción automática de levante" in s and "1300 kgf" in s for s in lines)
    assert any("balance equivalente automático" in s for s in lines)
    assert not any(s.startswith("Rp1:") or s.startswith("Rt:") for s in lines)
    assert any("sin especificar" in s for s in lines)
