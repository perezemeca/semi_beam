"""F11 partial: numeric demands, independent rectangular-section references.

Two symmetric I girders: b=127, tf=12.7, tw=6.35 mm. All components F24,
sigma_adm=2396.333 kgf/cm2 from materials_kgcm2.txt. No production section
or verification function generates expected I, stresses or FS.
"""
import math

import pytest

from semi_beam.ui import section_check_panel as panel_module
from test_integer_presentation import displayed
from test_longitudinal_profile_ui import panel
from test_reliability_stage1_ui import ui, export_capture


SIGMA_ADM = 2396.333


def reference(height, moment):
    b, tf, tw = 127., 12.7, 6.35
    inertia = 2*(2*(b*tf**3/12+b*tf*(height/2+tf/2)**2)+tw*height**3/12)/1e4
    c = (height/2+tf)/10
    sigma = abs(moment)*c/inertia
    fs = math.inf if abs(moment) <= 1e-9 else SIGMA_ADM/max(sigma, 1e-12)
    return inertia, c, sigma, fs


def configure(panel, height=450., x=500.):
    panel.import_state({"t_top_in": "1/2", "t_bot_in": "1/2", "rows": [
        {"x_mm": x, "h_web_mm": height, "t_web_in": "1/4"},
    ]})
    for combo in (panel.cmb_mat_top, panel.cmb_mat_bot, panel.cmb_mat_web):
        combo.setCurrentIndex(combo.findData("F24"))
    panel.n_min.setValue(2.9)


@pytest.mark.parametrize("moment", [.004, -.004])
def test_small_nonzero_moment_is_not_display_zero(panel, moment):
    configure(panel)
    panel.set_moment_provider(lambda x: moment)
    panel.refresh_results_from_context()
    card = panel._collect_section_export_cards()[0]
    _, _, sigma, fs = reference(450., moment)
    assert displayed(panel.tbl, 0, panel.COL_M) == str(math.ceil(moment))
    assert card["moment_kgcm"] == moment
    assert card["sigma_top_kgcm2"] == pytest.approx(sigma, rel=1e-13, abs=0)
    assert card["fs_top"] == pytest.approx(fs, rel=1e-13, abs=0)
    assert card["governing_component"]["fs"] == pytest.approx(fs, rel=1e-13, abs=0)
    assert panel.tbl.item(0, panel.COL_FS).text() != panel_module.FLEX_NO_DEMAND_TEXT
    assert all(not check["no_flex_demand"] for check in card["component_checks"])


@pytest.mark.parametrize("height", [450., 453.])
@pytest.mark.parametrize("delta", [-.0001, .0001])
@pytest.mark.parametrize("sign", [-1., 1.])
def test_fs_boundary_uses_numeric_moment_even_when_fs_display_is_limit(panel, height, delta, sign):
    configure(panel, height)
    inertia, c, _, _ = reference(height, 1.)
    moment = sign*(SIGMA_ADM*inertia/c/2.9+delta)
    panel.set_moment_provider(lambda x: moment)
    panel.refresh_results_from_context()
    card = panel._collect_section_export_cards()[0]
    _, _, sigma, fs = reference(height, moment)
    assert card["moment_kgcm"] == moment
    assert card["sigma_top_kgcm2"] == pytest.approx(sigma, rel=1e-13, abs=0)
    assert card["governing_component"]["fs"] == pytest.approx(fs, rel=1e-13, abs=0)
    assert displayed(panel.tbl, 0, panel.COL_FS) == "2.90"
    assert panel_module.is_fs_compliant(card["governing_component"]["fs"], 2.9) is (delta < 0)
    assert panel._row_flex_ok[0] is (delta < 0) and card["ok"] is (delta < 0)
    # Across the two heights, the old formatting can yield either false pass
    # or false failure. The tiny delta is far larger than float roundoff here.
    old_fs = reference(height, float(f"{moment:.2f}"))[3]
    if (height == 450. and delta > 0) or (height == 453. and delta < 0):
        assert (old_fs >= 2.9) != (fs >= 2.9)


@pytest.mark.parametrize("moment", [0., 5e-10, -1e-9, 2e-9])
def test_legitimate_zero_tolerance_is_preserved(panel, moment):
    configure(panel)
    panel.set_moment_provider(lambda x: moment)
    panel.refresh_results_from_context()
    card = panel._collect_section_export_cards()[0]
    assert card["moment_kgcm"] == moment
    assert math.isinf(card["fs_top"]) is (abs(moment) <= 1e-9)
    assert all(check["no_flex_demand"] == (abs(moment) <= 1e-9)
               for check in card["component_checks"])


@pytest.mark.parametrize("provider", [None, lambda x: None])
def test_absent_result_does_not_read_a_stale_numeric_cell(panel, provider):
    configure(panel)
    panel.set_moment_provider(lambda x: 125000.1234)
    panel.refresh_results_from_context()
    panel.set_moment_provider(provider)
    panel.tbl.item(0, panel.COL_M).setText("0")  # Stale presentation is never a demand.
    panel._recompute_all()
    card = panel._collect_section_export_cards()[0]
    assert card["moment_kgcm"] is None and card["fs_top"] is None
    assert panel._row_flex_ok[0] is None and not card["ok"]
    assert not card["component_checks"]


@pytest.mark.parametrize("value", [float("nan"), float("inf"), "inválido"])
def test_invalid_numeric_provider_clears_results_and_blocks_export(panel, tmp_path, value):
    configure(panel)
    panel.set_moment_provider(lambda x: 125000.1234)
    panel.refresh_results_from_context()
    panel.set_moment_provider(lambda x: value)
    panel._recompute_all()
    assert panel.tbl.item(0, panel.COL_FS).text() == "ERR"
    assert not panel._row_flex_ok[0]
    with pytest.raises(ValueError, match="Momento"):
        panel.build_verification_export_payload(str(tmp_path))
    assert not list(tmp_path.iterdir())


def test_invalid_station_does_not_reuse_demand(panel):
    configure(panel)
    panel.set_moment_provider(lambda x: 125000.1234)
    panel.refresh_results_from_context()
    panel.tbl.item(0, panel.COL_X).setText("1e3")
    panel._recompute_all()
    assert panel.numeric_input_errors()
    assert panel.tbl.item(0, panel.COL_FS).text() == "ERR ENTRADA"
    assert panel._collect_section_export_cards()[0]["moment_kgcm"] is None


def test_display_format_position_and_provider_updates_cannot_change_numeric_contract(panel, monkeypatch):
    configure(panel)
    panel.set_moment_provider(lambda x: x/1000.+.004)
    panel.set_shear_provider(lambda x: -x/1000.-.003456789)
    panel.refresh_results_from_context()
    monkeypatch.setattr(panel_module, "_fmt2", lambda value: f"{value:.0f}")
    panel.tbl.item(0, panel.COL_X).setText("750.1234")
    panel.refresh_results_from_context()
    panel.tbl.item(0, panel.COL_M).setText("texto ajeno")
    panel._recompute_all()
    card = panel._collect_section_export_cards()[0]
    assert card["moment_kgcm"] == .7541234
    assert card["shear"]["V_kg"] == -.753580189
    # First moment of the two top flanges and two half-webs about the neutral
    # axis; both web thicknesses resist the total shear. mm -> cm explicitly.
    inertia = reference(450., 1.)[0]
    q_cm3 = 2*(127.*12.7*(225.+6.35)+6.35*225.*112.5)/1000.
    tau = abs(-.753580189)*q_cm3/(inertia*(2*6.35/10.))
    assert card["shear"]["tau_max_kgcm2"] == pytest.approx(tau, rel=1e-13, abs=0)
    assert card["governing_component"]["fs"] == pytest.approx(reference(450., .7541234)[3], rel=1e-13)
    panel.set_moment_provider(lambda x: -.004)
    panel.refresh_results_from_context()
    assert panel._collect_section_export_cards()[0]["moment_kgcm"] == -.004
    # No derived demand is added to the persisted section inputs.
    assert "moment_kgcm" not in repr(panel.export_state())


@pytest.mark.parametrize("delta", [-.0001, .0001])
def test_real_diagram_ui_and_docx_use_same_unrounded_demands(ui, monkeypatch, tmp_path, delta):
    _, window = ui
    tab = window.tab_reactions
    window.tabs.setCurrentWidget(tab)
    inertia, c, _, _ = reference(450., 1.)
    moment = SIGMA_ADM*inertia/c/2.9+delta
    # Simply supported central P: M(L/2)=P*L/4 kgf*mm; /10 -> kgf*cm.
    force = moment/25.
    tab.import_state({"mode_index": 0, "L": 1000., "x_a": 0., "x_b": 1000.,
        "loads": [{"type": "Puntual", "magnitude": repr(force), "position": "500", "length": ""}]})
    configure(tab.section_panel)
    tab.recompute_now()
    window._plot_reactions_tab(tab)
    screen = tab.section_panel._collect_section_export_cards()[0]
    captured = export_capture(window, tab, monkeypatch, tmp_path)
    exported = captured["verification"]["cards"][0]
    expected_M = force*1000./4./10.
    expected_V = -force/2.  # Right-hand cut at the central point load.
    _, _, sigma, fs = reference(450., expected_M)
    for card in (screen, exported):
        assert card["moment_kgcm"] == pytest.approx(expected_M, rel=0, abs=1e-9)
        assert card["shear"]["V_kg"] == pytest.approx(expected_V, rel=0, abs=1e-10)
        assert card["sigma_top_kgcm2"] == pytest.approx(sigma, rel=1e-13, abs=0)
        assert card["governing_component"]["fs"] == pytest.approx(fs, rel=1e-13, abs=0)
        assert panel_module.is_fs_compliant(card["governing_component"]["fs"], 2.9) is (delta < 0)
        assert card["ok"] is (delta < 0)
    conclusions = [p for p in captured["doc_paragraphs"] if p.startswith("Conclusión: la sección")]
    assert len(conclusions) == 1
    assert ("NO CUMPLE" in conclusions[0]) is (delta > 0)
    assert captured["verification"]["row_ok"][0] is (delta < 0)
    assert captured["media_count"] >= 4


@pytest.mark.parametrize("value", [None, 0., float("nan"), float("inf")])
def test_shear_absent_zero_or_invalid_is_not_silently_conflated(panel, value):
    configure(panel)
    panel.set_moment_provider(lambda x: .004)
    panel.set_shear_provider(lambda x: value)
    panel.refresh_results_from_context()
    if value is not None and not math.isfinite(value):
        with pytest.raises(ValueError, match="Cortante"):
            panel._collect_section_export_cards()
    else:
        shear = panel._collect_section_export_cards()[0]["shear"]
        assert shear["V_kg"] == value
        assert shear["tau_max_kgcm2"] == (None if value is None else 0.)


def test_station_edit_and_load_recalculation_export_current_numeric_demand(ui, monkeypatch, tmp_path):
    _, window = ui
    tab = window.tab_reactions
    window.tabs.setCurrentWidget(tab)
    tab.import_state({"mode_index": 0, "L": 1000., "x_a": 0., "x_b": 1000.,
        "loads": [{"type": "Puntual", "magnitude": "100", "position": "500", "length": ""}]})
    configure(tab.section_panel)
    tab.recompute_now()
    window._plot_reactions_tab(tab)
    old = tab.section_panel._collect_section_export_cards()[0]["moment_kgcm"]
    tab.section_panel.tbl.item(0, tab.section_panel.COL_X).setText("333.3333")
    tab.section_panel.refresh_results_from_context()
    moved = tab.section_panel._collect_section_export_cards()[0]["moment_kgcm"]
    assert moved == pytest.approx(50.*333.3333/10., rel=0, abs=1e-10)
    assert moved != old
    tab.tbl.item(0, tab.COL_MAG).setText("100.123456")
    # Export completes current edits and resolves; no manual resolve beforehand.
    captured = export_capture(window, tab, monkeypatch, tmp_path)
    exported = captured["verification"]["cards"][0]
    expected = (100.123456/2)*333.3333/10.
    assert exported["moment_kgcm"] == pytest.approx(expected, rel=0, abs=1e-10)
    assert exported["moment_kgcm"] != moved
    window._plot_reactions_tab(tab)
    current = tab.section_panel._collect_section_export_cards()[0]
    assert current["moment_kgcm"] == exported["moment_kgcm"]
    assert current["governing_component"] == exported["governing_component"]
