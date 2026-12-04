"""F11 independent references: local rows pass, longitudinal checks must fail.

Expected statics and section resistance are independent analytic expressions.
Originally these tests characterized the missing search. The same analytic
references and local-row assertions are retained; the new longitudinal result
still exposes each numeric omission. Defined F24 values participate directly
in the verdict. Independent extrema and FS stay unchanged.
"""
import math

import pytest
from numpy.polynomial import Polynomial

from test_reliability_stage1_ui import ui, export_capture


L = 8000.0  # mm
SIGMA_ADM = 2396.333  # kgf/cm2, F24 in the existing material database
FS_REQUIRED = 2.9


def rectangular_reference(height):
    """Two symmetric I girders; no production geometry/check function."""
    b, tf, tw = 127.0, 12.7, 6.35  # mm
    inertia_cm4 = 2 * (
        2 * (b * tf**3 / 12 + b * tf * (height / 2 + tf / 2)**2)
        + tw * height**3 / 12
    ) / 1e4
    c_cm = (height / 2 + tf) / 10
    return inertia_cm4, c_cm


def configure_sections(panel, positions, height):
    panel.import_state({
        "t_top_in": "1/2", "t_bot_in": "1/2",
        "rows": [{"x_mm": x, "h_web_mm": height(x), "t_web_in": "1/4"}
                 for x in positions],
    })
    for combo in (panel.cmb_mat_top, panel.cmb_mat_bot, panel.cmb_mat_web):
        combo.setCurrentIndex(combo.findData("F24"))
    panel.n_min.setValue(FS_REQUIRED)


def assert_station_references(panel, height, moment):
    cards = panel._collect_section_export_cards()
    assert len(cards) == 8
    assert all(v is True for v in panel._row_flex_ok.values())
    for card in cards:
        x = float(card["x_mm"])
        m = moment(x)
        inertia, c = rectangular_reference(height(x))
        sigma = abs(m) * c / inertia
        assert card["moment_kgcm"] == pytest.approx(m, rel=1e-13, abs=1e-9)
        assert card["sigma_top_kgcm2"] == pytest.approx(sigma, rel=1e-13, abs=1e-10)
        if m:
            assert card["governing_component"]["fs"] == pytest.approx(
                SIGMA_ADM / sigma, rel=1e-13)
        else:
            assert math.isinf(card["fs_top"])
        assert card["ok"] is True
    return cards


def test_eight_passing_stations_now_report_central_failure_in_ui_and_docx(ui, monkeypatch, tmp_path):
    _, window = ui
    tab = window.tab_reactions
    window.tabs.setCurrentWidget(tab)
    inertia, c = rectangular_reference(450.0)
    # Force selected analytically for FS(center)=2.5; M=P*L/4 /10 kgf*cm.
    m_center = SIGMA_ADM * inertia / c / 2.5
    force = m_center * 40 / L
    tab.import_state({"mode_index": 0, "L": L, "x_a": 0.0, "x_b": L,
        "loads": [{"type": "Puntual", "magnitude": repr(force),
                   "position": "4000", "length": ""}]})
    positions = (0, 1000, 2000, 3000, 5000, 6000, 7000, 8000)
    panel = tab.section_panel
    configure_sections(panel, positions, lambda x: 450.0)
    tab.recompute_now()
    window._plot_reactions_tab(tab)
    assert tab.get_diag() is not None, tab.note_label.text()
    moment = lambda x: force * min(x, L - x) / 20
    cards = assert_station_references(panel, lambda x: 450.0, moment)
    assert min(card["fs_top"] for card in cards) == pytest.approx(10 / 3, rel=1e-13)
    # Independent target; current geometry and check are cross-checks only.
    diag = tab.get_diag()
    assert diag.eval_M(4000) / 10 == pytest.approx(m_center, rel=1e-13)
    assert diag.eval_V(2000) == pytest.approx(force / 2, rel=1e-13)
    assert diag.eval_V(6000) == pytest.approx(-force / 2, rel=1e-13)
    profile = panel.section_profile_snapshot()
    checks = panel._component_flex_checks(profile.section_at(4000), m_center)
    assert min(row["fs"] for row in checks) == pytest.approx(2.5, rel=1e-13)
    assert 2.5 < FS_REQUIRED
    result = panel.longitudinal_result()
    assert result.complete and result.critical.accredited
    assert result.status == "No cumple longitudinalmente"
    assert result.critical.x_mm == pytest.approx(4000, abs=1e-8)
    assert result.critical.fs == pytest.approx(2.5, rel=1e-13)
    assert result.status in panel.lbl_longitudinal.text()
    captured = export_capture(window, tab, monkeypatch, tmp_path)
    exported = captured["verification"]["cards"]
    assert [float(card["x_mm"]) for card in exported] == list(positions)
    assert all(card["ok"] is True for card in exported)
    assert [card["moment_kgcm"] for card in exported] == [card["moment_kgcm"] for card in cards]
    conclusions = [p for p in captured["doc_paragraphs"] if p.startswith("Conclusión: la sección")]
    assert len(conclusions) == 8
    assert all("CUMPLE" in p and "NO CUMPLE" not in p for p in conclusions)
    assert captured["media_count"] >= 4
    assert captured["verification"]["longitudinal"] == result.to_dict()
    assert any("Flexión longitudinal: No cumple longitudinalmente" in p for p in captured["doc_paragraphs"])
    assert any("x=4000 mm" in p for p in captured["doc_paragraphs"])
    # Local conclusions stay local; the new envelope reports the failure.


def test_tapered_section_minimum_fs_is_not_at_maximum_moment(ui):
    _, window = ui
    tab = window.tab_reactions
    window.tabs.setCurrentWidget(tab)
    # t=x/L. Existing linear height interpolation, fixed flange/web thickness.
    h = Polynomial([250.0, 400.0])
    inertia, c = rectangular_reference(h)
    m_shape = Polynomial([0.0, 1.0, -1.0])  # UDL moment shape t*(1-t)
    # Choose q so FS at maximum moment (t=1/2) is 3.0, hence passes.
    scale = SIGMA_ADM * inertia(0.5) / (m_shape(0.5) * c(0.5) * 3.0)
    q = scale * 20 / L**2  # M_kgfcm=q*x*(L-x)/20
    # Independent stationary equation for utilization: (M*c)' I - M*c I'=0.
    numerator = m_shape * c
    derivative_numerator = numerator.deriv() * inertia - numerator * inertia.deriv()
    roots = [float(root.real) for root in derivative_numerator.roots()
             if abs(root.imag) < 1e-12 and 0 < root.real < 1]
    assert len(roots) == 1
    t_star = roots[0]
    x_star = L * t_star
    expected_fs = SIGMA_ADM * inertia(t_star) / (scale * m_shape(t_star) * c(t_star))
    assert x_star == pytest.approx(2872.9062672489467, rel=0, abs=1e-8)
    assert expected_fs == pytest.approx(2.7692426781303596, rel=1e-12)
    assert expected_fs < FS_REQUIRED < 3.0
    tab.import_state({"mode_index": 0, "L": L, "x_a": 0.0, "x_b": L,
        "loads": [{"type": "Distribuida", "magnitude": repr(float(q * L)),
                   "position": "4000", "length": "8000"}]})
    positions = (0, 500, 1000, 4000, 5000, 6000, 7000, 8000)
    height = lambda x: 250.0 + 400.0 * x / L
    panel = tab.section_panel
    configure_sections(panel, positions, height)
    tab.recompute_now()
    window._plot_reactions_tab(tab)
    assert tab.get_diag() is not None, tab.note_label.text()
    moment = lambda x: q * x * (L - x) / 20
    cards = assert_station_references(panel, height, moment)
    assert min(card["fs_top"] for card in cards) == pytest.approx(3.0, rel=1e-13)
    diag = tab.get_diag()
    assert diag.eval_M(x_star) / 10 == pytest.approx(moment(x_star), rel=1e-13)
    assert diag.eval_M(x_star) < diag.eval_M(L / 2)
    assert diag.eval_V(x_star) == pytest.approx(q * (L / 2 - x_star), rel=1e-13)
    assert diag.eval_V(x_star) > 0  # Not a stationary point of M.
    section = panel.section_profile_snapshot().section_at(x_star)
    assert section.h_web_mm == pytest.approx(height(x_star), rel=1e-13)
    checks = panel._component_flex_checks(section, moment(x_star))
    assert min(row["fs"] for row in checks) == pytest.approx(expected_fs, rel=1e-12)
    result = panel.longitudinal_result()
    assert result.complete and result.critical.accredited
    assert result.status == "No cumple longitudinalmente"
    assert result.critical.x_mm == pytest.approx(x_star, rel=0, abs=1e-6)
    assert result.critical.fs == pytest.approx(expected_fs, rel=1e-12)
