"""F03 references retained; UI assertions now require the authorized restriction.

Independent cuts/section formula; kgf, mm, E=21000 kgf/mm2. The existing
variable-EI UI oracle uses independent Legendre quadrature, not the solver.
The underlying incompatible model remains documented, but cannot be published
as a supported deformation. The two mathematical xfails remain unchanged.
"""
import numpy as np
import pytest
from semi_beam.services.deflection_scope import DeflectionUnavailable
from semi_beam.engine.deflection import compute_total_deflection

from test_reliability_stage1_ui import ui, prepare_semi, export_capture
from test_variable_ei_ui import prepare, independent_reference


def test_historical_direct_keeps_constant_ei_reactions_with_variable_section(ui):
    _, window = ui
    tab = prepare(window, taper=True)
    tab.reaction_model.setCurrentIndex(0)
    tab.recompute_now()
    state = tab.current_plot_state()
    assert state.variable_result is None
    assert list(tab._last_result.reacciones.values()) == pytest.approx([150, 500, 150], abs=1e-9)
    independent_r, _, _, independent_v, _ = independent_reference([0, 4000, 8000])
    assert independent_r == pytest.approx([149.951434801455, 500.097130397089, 149.951434801455], abs=1e-9)
    assert independent_v == pytest.approx([0, 0, 0], abs=1e-10)
    assert abs(tab._last_result.reacciones["R_d"] - independent_r[1]) > .09
    result, _ = window._compute_deflection_result(
        diag=tab.get_diag(), beam_L_mm=8000, supports=state.deflection_supports,
        active_supports=state.active_supports,
        params=tab.deflection_params(), section_panel=tab.section_panel)
    assert isinstance(result, DeflectionUnavailable)
    window._plot_reactions_tab(tab)
    assert not window.ax_defl.lines
    assert tab.section_panel._deflection_context == result.context()
    assert tab._last_result.Fy_total_residual == pytest.approx(0, abs=1e-9)
    assert tab._last_result.M0_residual == pytest.approx(0, abs=1e-6)


def prepare_equivalent(window):
    tab = prepare_semi(window, directional=True, xk=0)
    tab.Lc.setValue(8000)
    tab.R_front_or_kp.setValue(150)
    tab.Rd.setValue(300)
    tab.Rt.setValue(150)
    tab.dir_offset.setValue(3375)  # 1+2 group: effective offset = 3375+625=4000.
    tab.tbl.setRowCount(0)
    tab.section_panel.import_state({
        "t_top_in": "1/2", "t_bot_in": "1/2", "rows": [
            {"x_mm": 0, "h_web_mm": 450, "t_web_in": "1/4"},
            {"x_mm": 8000, "h_web_mm": 450, "t_web_in": "1/4"},
        ],
    })
    assert tab._validate_required_inputs() == []
    return tab


def test_equivalent_three_prescriptions_incompatible_even_constant_ei_docx(ui, monkeypatch, tmp_path):
    _, window = ui
    tab = prepare_equivalent(window)
    window._solve_for_tab(tab)
    cache = tab.get_cache()
    assert cache.active_supports == (("Rp1", 0), ("Rd", 4000), ("Rt", 8000))
    forces = {p.label: p.value_user for p in cache.points}
    assert forces == {"Rp1": 150, "Rt": 150, "Rd": 300}
    # Independent equilibrium: q=(150+300+150)/8000; moment gives xt=8000.
    q, L, E = .075, 8000., 21000.
    assert sum(forces.values()) - q*L == 0
    assert 300*4000 + 150*8000 - q*L*L/2 == 0
    # Twin I, no optional components: parallel axes, whole-section inertia.
    h, tf, b, tw = 450., 12.7, 127., 6.35
    inertia = 2*(2*(b*tf**3/12 + b*tf*(h/2+tf/2)**2) + tw*h**3/12)
    # Integrating M=(qL/4)x-qx²/2+(qL/2)<x-L/2> with v(0)=v(L)=0:
    expected_middle = -q*L**4/(384*E*inertia)
    # For THREE rigid zero-settlement supports, the compatible R would be
    # (3qL/16,5qL/8,3qL/16)=(112.5,375,112.5), and v(L/2)=0.
    restricted, _ = window._compute_deflection_result(
        diag=tab.get_diag(), beam_L_mm=L, supports=cache.deflection_supports,
        active_supports=cache.active_supports, reactions_prescribed=cache.reactions_prescribed,
        params=tab.deflection_params(), section_panel=tab.section_panel)
    assert isinstance(restricted, DeflectionUnavailable)
    # Preserve evidence of the mathematical limitation independently of UI.
    x = np.linspace(0, L, 600)
    moment = q*L/4*x - q*x*x/2 + q*L/2*np.maximum(x-L/2, 0)
    result = compute_total_deflection(x, moment, E, inertia, (0, L), 30)
    # Conservative O(h²) absolute bound for double trapezoidal integration
    # and interpolation of this piecewise-quadratic moment (599 intervals).
    discretization_bound = 4*q*L**4/(E*inertia*599**2)
    assert np.interp(L/2, result.x_mm, result.v_load_mm) == pytest.approx(
        expected_middle, rel=0, abs=discretization_bound)
    assert abs(expected_middle) > .01
    captured = export_capture(window, tab, monkeypatch, tmp_path)
    context = captured["verification"]["deflection_context"]
    assert context == restricted.context()
    assert "ok" not in context and "vmin_mm" not in context
    assert captured["resultados"].vmin_mm is None
    assert captured["resultados"].deflection_ok is None
    assert not captured["imagenes"]["deflection"]
    assert any(restricted.message in p for p in captured["doc_paragraphs"])
    assert not any("Conclusión parcial por flecha" in p for p in captured["doc_paragraphs"])
    assert captured["media_count"] >= 3
    print(f"F03 equivalent: I={inertia:.12g} mm4; v_elastic(mid)="
          f"{np.interp(L/2, result.x_mm, result.v_load_mm):.12g} mm; "
          f"independent={expected_middle:.12g} mm; displayed_total_min={result.vmin_mm:.12g} mm")
