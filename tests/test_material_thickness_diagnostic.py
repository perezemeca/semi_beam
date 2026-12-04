"""F10 references retained; applicability regressions replace approval omissions.

Range expectations are literal internal-table limits, not calls to the selector.
Mechanical references use rectangular areas and parallel-axis integration.
The 680 MPa comparison is CONDITIONAL on SSAB 700MC D/E applicability; it
neither changes the catalogue nor certifies the unidentified user's product.
See reliability plan section 34 for sources, assumptions and proposed contract.
"""
import math

import pytest

from semi_beam.materials.material_db import MaterialDB, default_materials_path
from test_longitudinal_profile_ui import panel
from test_reliability_stage1_ui import ui, export_capture


@pytest.mark.parametrize("thickness,covered", [
    (0., False), (-1., False), (float("nan"), False), (float("inf"), False),
    (3.-2e-9, False), (3.-5e-10, True), (3., True), (3.+2e-9, True),
    (8., True), (10.-2e-9, True), (10., True), (10.+5e-10, True),
    (10.+2e-9, False), (12.7, False),
])
def test_catalogue_range_helper_has_closed_limits_and_absolute_mm_tolerance(thickness, covered):
    material = MaterialDB.from_txt(default_materials_path()).get("STR700MC")
    assert (material.thk_min_mm, material.thk_max_mm) == (3., 10.)
    assert material.covers_thickness(thickness) is covered
    with pytest.raises(TypeError):
        material.covers_thickness(None)


def test_shipped_table_has_one_interval_per_id_and_no_placeholder_strength():
    db = MaterialDB.from_txt(default_materials_path())
    expected = {
        "STR700MC": (3., 10.), "STR700PLATE": (4., 19.),
        "STR900MC": (3., 10.), "HDOX400": (3., 19.),
        "HDOX450": (3.2, 19.), "HDOX500": (4., 19.),
        "MLC380": (3., 12.5), "MLC420": (3., 12.5), "MLC500": (3., 12.5),
        "F24": (3., 100.), "F36": (3., 100.), "SAE1010": (3., 19.),
    }
    assert len(db.materials) == len(db.by_id) == 12
    assert {m.id: (m.thk_min_mm, m.thk_max_mm) for m in db.materials} == expected
    assert db.get("DOMEX_PLACEHOLDER") is None
    assert not any(m.covers_thickness(2.) for m in db.materials)
    assert not hasattr(db.get("STR700MC"), "sigma_g1_40_kgcm2")


@pytest.mark.parametrize("upper", ["", "0", "invalid"])
def test_loader_missing_zero_or_bad_upper_bound_silently_expands_range(tmp_path, upper):
    path = tmp_path / "materials.txt"
    path.write_text("id;thk_min_mm;thk_max_mm;sigma_adm_kgcm2\n"
                    f"TEST;3;{upper};1000\n", encoding="utf-8")
    mat = MaterialDB.from_txt(path).get("TEST")
    assert mat.thk_max_mm == 1e12  # Characterization, not the proposed policy.
    assert mat.covers_thickness(1e9)


def test_duplicate_id_rows_are_not_a_thickness_selector(tmp_path):
    path = tmp_path / "materials.txt"
    path.write_text("id;thk_min_mm;thk_max_mm;sigma_adm_kgcm2\n"
                    "TEST;3;10;1000\nTEST;10;20;900\n", encoding="utf-8")
    db = MaterialDB.from_txt(path)
    assert len(db.materials) == 2 and len(db.by_id) == 1
    assert all(m.covers_thickness(10.) for m in db.materials)
    assert db.get("TEST").sigma_adm_kgcm2 == 900  # Last row, for every thickness.
    assert not db.get("TEST").covers_thickness(5.)


@pytest.mark.parametrize("value", ["nan", "inf", "0", "-1"])
def test_nonpositive_or_nonfinite_strength_is_loaded_without_validation(tmp_path, value):
    path = tmp_path / "materials.txt"
    path.write_text("id;thk_min_mm;thk_max_mm;sigma_adm_kgcm2\n"
                    f"TEST;3;10;{value}\n", encoding="utf-8")
    strength = MaterialDB.from_txt(path).get("TEST").sigma_adm_kgcm2
    assert math.isnan(strength) if value == "nan" else strength == float(value)


def reference(tf, moment, tw=6.35, h=450.):
    # Two symmetric I beams, b=127 mm. M in kgf cm, I in cm4, c in cm.
    inertia = 2*(2*(127*tf**3/12 + 127*tf*(h/2+tf/2)**2) + tw*h**3/12)/1e4
    c = (h/2+tf)/10
    return inertia, c, abs(moment)*c/inertia


def configure(panel, material="STR700MC", thickness="1/2", **extra):
    panel.import_state({
        "material_top": material, "material_bot": material, "material_web": material,
        "t_top_in": thickness, "t_bot_in": thickness, "fs_min": 2.9,
        "rows": [{"x_mm": x, "h_web_mm": 450., "t_web_in": "1/4"}
                 for x in (0., 4000., 8000.)], **extra,
    })


@pytest.mark.parametrize("material,thickness,strength,covered", [
    ("STR700MC", "3/8", 7138.013, True),
    ("STR700MC", "1/2", 7138.013, False),
    ("STR700PLATE", "3/4", 7138.013, False),  # 19.05 > 19, not 19.
    ("MLC420", "1/2", 4282.808, False),  # 12.7 > 12.5.
    ("HDOX450", "3/8", 12746.453, True),  # Typical, not guaranteed.
])
def test_component_verifier_preserves_strength_and_range_validation(
        panel, material, thickness, strength, covered):
    configure(panel, material, thickness)
    moment = 200000.
    panel.set_moment_provider(lambda x: moment)
    panel.refresh_results_from_context()
    tf = {"3/8": 9.525, "1/2": 12.7, "3/4": 19.05}[thickness]
    assert panel.mat_db.get(material).covers_thickness(tf) is covered
    card = panel._collect_section_export_cards()[1]
    sigma = reference(tf, moment)[2]
    checks = card["component_checks"]
    assert all(row["sigma_adm_kgcm2"] == strength for row in checks)
    assert card["governing_component"]["fs"] == pytest.approx(strength/sigma, rel=1e-13)
    assert not card["material_error"]
    assert card["ok"] is (True if covered else None)
    assert card["assessment"]["complete"] is covered
    assert card["shear"]["tau_adm_kgcm2"] == pytest.approx(strength/math.sqrt(3), rel=1e-13)


def test_different_components_keep_scope_except_approved_f36_flange(panel):
    configure(panel, include_piso=True, espesor_piso=2., material_piso="MLC420",
              material_bot="F36", material_web="F24", include_bastidor_lateral=True,
              frame_reinforcement_enabled=True, frame_reinforcement_thickness_in="3/8",
              include_chapon=True, chapon_length_mm=8000., espesor_chapon=9.525)
    panel.set_moment_provider(lambda x: 200000.)
    panel.refresh_results_from_context()
    card = panel._collect_section_export_cards()[1]
    checks = {r["component"]: r for r in card["component_checks"]}
    expected = {
        "Viga principal - ala superior": ("STR700MC", 7138.013),
        "Viga principal - alma": ("F24", 2396.333),
        "Piso": ("MLC420", 4282.808),
        "Chapón": ("SAE1010", 1835.489),
        "Bastidor lateral": ("SAE1010", 1835.489),
    }
    # Section 50 approves this 1/2-inch F36 flange; other pending pieces stay so.
    lower = checks.pop("Viga principal - ala inferior")
    assert lower["material"] == "F36" and lower["accredited"]
    assert lower["sigma_adm_kgcm2"] == pytest.approx(355./.0980665, rel=2e-13)
    assert {k: (v["material"], v["sigma_adm_kgcm2"]) for k, v in checks.items()} == expected
    assert not card["material_error"]
    assert not panel.mat_db.get("MLC420").covers_thickness(2.)
    # The group merges frame sheet 4.7625 mm with its 9.525 mm reinforcement;
    # neither is a summed/equivalent material-product thickness.
    # Binary multiplication 3/8 * 25.4; this is conversion roundoff, not a range tolerance.
    assert card["frame_reinforcement_thickness_mm"] == pytest.approx(9.525, rel=1e-14)
    assert card["espesor_piso"] == 2.


@pytest.mark.parametrize("material,strength", [("STR700MC", 7138.013), ("MLC420", 4282.808)])
def test_out_of_range_material_withdraws_local_longitudinal_and_real_docx_approval(
        ui, monkeypatch, tmp_path, material, strength):
    _, window = ui
    tab = window.tab_reactions
    window.tabs.setCurrentWidget(tab)
    tab.import_state({"mode_index": 0, "L": 8000., "x_a": 0., "x_b": 8000.,
        "loads": [{"type": "Puntual", "magnitude": "1000", "position": "4000", "length": ""}]})
    panel = tab.section_panel
    configure(panel, material)
    tab.recompute_now()
    window._plot_reactions_tab(tab)
    expected_fs = strength/reference(12.7, 200000.)[2]  # PL/4 /10.
    assert not panel.mat_db.get(material).covers_thickness(12.7)
    assert all(panel._row_flex_ok[row] is None for row in range(3))
    assert all(panel._row_flex_ok[row] is None for row in range(3, 8))
    result = panel.longitudinal_result()
    assert not result.complete and result.status == "Verificación longitudinal incompleta"
    assert result.critical.fs == pytest.approx(expected_fs, rel=1e-12)
    captured = export_capture(window, tab, monkeypatch, tmp_path)
    assert captured["verification"]["longitudinal"] == result.to_dict()
    assert any("Verificación longitudinal incompleta" in text for text in captured["doc_paragraphs"])
    rows = captured["doc_rows"]
    assert any("Viga principal - ala superior" in row and material in row
               and "Verificación incompleta" in row for row in rows)
    assert any("fuera del alcance" in text.lower() for text in captured["doc_paragraphs"])
    # Existing state retains material IDs and independent geometry, no certificate.
    state = panel.export_state()
    panel.import_state(state)
    assert panel.export_state() == state


def test_conditional_700mc_supplier_footnote_can_reverse_classification(panel):
    configure(panel, thickness="3/8")  # 9.525 mm is inside [3,10], above 8 mm.
    inertia, c, _ = reference(9.525, 1.)
    moment = 7138.013*inertia/c/2.95
    panel.set_moment_provider(lambda x: moment)
    panel.refresh_results_from_context()
    card = panel._collect_section_export_cards()[1]
    assert card["governing_component"]["fs"] == pytest.approx(2.95, rel=1e-13)
    assert card["ok"] is True  # Use the defined 700 MPa without a documentary reduction.
    # Primary manufacturer page: 700MC D/E, note 1, >8 mm may be 20 MPa lower.
    # Unit reference: 1 kgf=9.80665 N, 1 cm2=100 mm2. No production converter.
    conditional_fs = (680.*100/9.80665)/reference(9.525, moment)[2]
    assert conditional_fs == pytest.approx(2.95*(680.*100/9.80665)/7138.013, rel=1e-13)
    assert conditional_fs < 2.9


def test_interpolated_web_crosses_material_range_with_coverage_diagnostic(ui):
    _, window = ui
    tab = window.tab_reactions
    window.tabs.setCurrentWidget(tab)
    tab.import_state({"mode_index": 0, "L": 8000., "x_a": 0., "x_b": 8000.,
        "loads": [{"type": "Puntual", "magnitude": "1000", "position": "4000", "length": ""}]})
    panel = tab.section_panel
    configure(panel, material="F36", material_web="STR700MC", rows=[
        {"x_mm": 0., "h_web_mm": 450., "t_web_in": "1/4"},
        {"x_mm": 8000., "h_web_mm": 450., "t_web_in": "5/8"},
    ])
    tab.recompute_now()
    window._plot_reactions_tab(tab)
    profile = panel.section_profile_snapshot()
    # Independent affine interpolation: 6.35 + (15.875-6.35)*x/8000 = 10.
    crossing = (10.-6.35)*8000/(15.875-6.35)
    assert profile.section_at(crossing).t_web_mm == pytest.approx(10., rel=1e-14)
    assert profile.section_at(crossing-1.).t_web_mm < 10.
    assert profile.section_at(crossing+1.).t_web_mm > 10.
    result = panel.longitudinal_result()
    assert not result.complete and result.status == "Verificación longitudinal incompleta"
    assert any("espesor" in d.lower() for d in result.diagnostics)


def test_fy_fallback_converts_units_without_reduction_factor(tmp_path):
    path = tmp_path / "materials.txt"
    path.write_text("id;thk_min_mm;thk_max_mm;fy_mpa;fy_basis\n"
                    "TEST;3;10;700;MIN_GUARANTEED\n", encoding="utf-8")
    material = MaterialDB.from_txt(path).get("TEST")
    # Stored converter has 12 fractional decimal places. Its rounding budget
    # is 0.5e-12 per MPa, independent of the observed discrepancy. Compare to
    # exact kgf definition, not to the production constant; no factor allowed.
    assert abs(material.sigma_adm_kgcm2 - 700*100/9.80665) <= 700*0.5e-12
    assert material.sigma_basis == "MIN_GUARANTEED"
