"""A source about chemistry or a commercial size cannot certify yield strength."""
import pytest
from semi_beam.materials.documentation import required_evidence
from semi_beam.materials.applicability import resolve_applicability
from semi_beam.materials.material_db import MaterialDB, default_materials_path
from test_reliability_stage1_ui import ui, export_capture
from test_material_thickness_diagnostic import configure


@pytest.mark.parametrize("identity,term",[("F24","U 500-42"),("F36","U 500-503"),
    ("SAE1010","SAE J403"),("STR700MC",">8"),("STR700PLATE","S690QL"),
    ("MLC380","Ternium"),("MLC420","Ternium"),("MLC500","Ternium"),
    ("HDOX400","no garantizada"),("HDOX450","no garantizada"),("HDOX500","no garantizada"),
    ("DOMEX_PLACEHOLDER","grado")])
def test_missing_product_evidence_is_specific_and_never_auto_certifies(identity,term):
    assert term in required_evidence(identity)
    material=MaterialDB.from_txt(default_materials_path()).get(identity)
    result=resolve_applicability(material,"base_alma",6.35)
    assert result.accredited is (material is not None)
    if material is not None:
        assert not result.reasons
        assert result.effective_fy_kgcm2 is None


def test_f24_web_ui_shear_longitudinal_docx_omit_documentary_conditions(ui,monkeypatch,tmp_path):
    _,window=ui;tab=window.tab_reactions;window.tabs.setCurrentWidget(tab)
    tab.import_state({"mode_index":0,"L":8000.,"x_a":0.,"x_b":8000.,
        "loads":[{"type":"Puntual","magnitude":"1000","position":"4000","length":""}]})
    configure(tab.section_panel,material="STR900MC",thickness="3/8",material_web="F24")
    tab.recompute_now()
    card=tab.section_panel._collect_section_export_cards()[1]
    assert card["ok"] is True
    assert card["shear"]["assessment"]["complete"]
    result=tab.section_panel.longitudinal_result()
    assert result.complete
    assert not result.diagnostics
    doc=export_capture(window,tab,monkeypatch,tmp_path)
    text="\n".join(doc["doc_paragraphs"]+[" | ".join(row) for row in doc["doc_rows"]])
    assert "U 500-42" not in text and "Verificación incompleta" not in text
    assert doc["verification"]["cards"][1]["shear"]["assessment"]["complete"]
