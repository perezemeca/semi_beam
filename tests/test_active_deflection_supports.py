"""F03 partial: physical support metadata and elastic boundary references.

No changes to the mechanical model: bilateral constraints, constant-EI oracle;
UI precurvature is checked separately from the elastic displacement.
"""
import numpy as np
import pytest

from test_reliability_stage1_ui import prepare_semi, ui  # Shared offscreen fixture.


def constant_inertia(monkeypatch, tab):
    monkeypatch.setattr(tab.section_panel, "build_inertia_profile_mm4",
                        lambda x: np.full_like(x, 1e8))


def test_bitren_overhang_against_independent_elastic_reference(ui, monkeypatch):
    _, window = ui
    tab = window.tab_bitren
    window.tabs.setCurrentWidget(tab)
    tab.Lc.setValue(10000)
    tab.x_front_or_kp.setValue(1500)
    tab.R_front_or_kp.setValue(10000)
    tab.Rt.setValue(10000)
    tab.Rp2.setValue(1000)
    tab.x_rp2_rel.setValue(2000)
    tab.cmb_load_mode.setCurrentText("Cargas reales")
    tab.tbl.setRowCount(0)
    # Fix the candidate geometry in the test, without replacing either solver.
    monkeypatch.setattr(window, "_real_load_search_range", lambda **kwargs: (10000., 10000., 1.))
    constant_inertia(monkeypatch, tab)
    window._solve_for_tab(tab)
    cache = tab.get_cache()
    assert cache is not None
    assert cache.active_supports == (("Rp1", 1500.), ("Rt", 10000.))
    assert cache.deflection_supports == (1500., 10000.)
    points = {p.label: p for p in cache.points}
    assert points["Rp2"].x_mm == 12000 and points["Rp2"].value_user == 1000
    assert not cache.dists  # No equivalent load was introduced.

    # Independent statics and exact double integral of the left-cut moment.
    # A=1500, B=10000, force -P at H=12000; bilateral support A can react down.
    a, b, h, p, ei = 1500., 10000., 12000., 1000., 21000.*1e8
    ra = -p*(h-b)/(b-a)
    rb = p-ra
    assert points["Rp1"].value_user == pytest.approx(ra, rel=1e-12, abs=1e-9)
    assert points["Rt"].value_user == pytest.approx(rb, rel=1e-12, abs=1e-9)
    assert ra+rb-p == pytest.approx(0, abs=1e-9)
    assert ra*a+rb*b-p*h == pytest.approx(0, abs=1e-6)

    def primitive(x):
        return (ra*np.maximum(x-a, 0)**3+rb*np.maximum(x-b, 0)**3
                -p*np.maximum(x-h, 0)**3)/6

    slope_constant = -primitive(b)/(b-a)

    def exact_fields(x):
        v = (primitive(x)+slope_constant*(x-a))/ei
        theta = ((ra*np.maximum(x-a, 0)**2+rb*np.maximum(x-b, 0)**2
                  -p*np.maximum(x-h, 0)**2)/2+slope_constant)/ei
        return v, theta

    result, _ = window._compute_deflection_result(
        diag=tab.get_diag(), beam_L_mm=cache.beam_plot.L_mm,
        supports=tab.deflection_supports(), params=tab.deflection_params(), section_panel=tab.section_panel)
    x = result.x_mm
    expected_v, expected_theta = exact_fields(x)
    # Conservative O(dx^2) budget for two trapezoids and interpolation at A/B.
    # The baseline extrapolation weights sum to <2 on this beam.
    step = max(np.diff(x))
    force_variation = abs(ra)+abs(rb)+p
    v_tol = cache.beam_plot.L_mm*step**2*force_variation/ei
    theta_tol = step**2*force_variation/ei
    np.testing.assert_allclose(result.v_load_mm, expected_v, rtol=0, atol=v_tol)
    np.testing.assert_allclose(result.theta_rad, expected_theta, rtol=0, atol=theta_tol)
    for support in (a, b):
        assert np.interp(support, x, result.v_load_mm) == pytest.approx(0, abs=1e-10)
    assert exact_fields(h)[0] == pytest.approx(-20/3, abs=1e-12)
    assert np.interp(h, x, result.v_load_mm) == pytest.approx(-20/3, abs=v_tol)
    assert abs(np.interp(h, x, result.v_load_mm)) > 1
    # Continuity of the analytical v/theta at the interior support and load.
    # The full sampled fields above must follow this continuous solution.
    for location in (a, b, h):
        np.testing.assert_allclose(exact_fields(np.nextafter(location, -np.inf)),
                                   exact_fields(np.nextafter(location, np.inf)), rtol=0, atol=1e-11)
    np.testing.assert_allclose(result.v_precamber_mm,
                               30*np.sin(np.pi*x/cache.beam_plot.L_mm), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(result.v_total_mm, result.v_load_mm+result.v_precamber_mm, atol=1e-12)
    # Elastic zeros do not impose zeros on the initial camber or total geometry.
    assert abs(np.interp(a, x, result.v_total_mm)) > 1

    diag = tab.get_diag()
    expected_m = ra*np.maximum(x-a, 0)+rb*np.maximum(x-b, 0)-p*np.maximum(x-h, 0)
    expected_shear = ra*(x >= a)+rb*(x >= b)-p*(x >= h)
    np.testing.assert_allclose(diag._eval_M_array(x), expected_m, rtol=1e-12, atol=1e-6)
    np.testing.assert_allclose(diag._eval_V_array(x), expected_shear, rtol=1e-12, atol=1e-9)


def test_mode_and_lift_changes_replace_support_snapshot(ui, monkeypatch):
    _, window = ui
    tab = prepare_semi(window, directional=True)
    monkeypatch.setattr(window, "_real_load_search_range", lambda **kwargs: (10000., 10000., 1.))
    monkeypatch.setattr(window, "_plot_triplet", lambda *args, **kwargs: None)
    previous = None
    for real, lifted in ((False, False), (False, True), (False, False),
                         (True, False), (True, True), (True, False), (False, False)):
        tab.cmb_load_mode.setCurrentText("Cargas reales" if real else "Carga distribuida equivalente")
        tab.chk_axis_lift.setChecked(lifted)
        if previous is not None:
            assert tab.get_cache() is None
            assert tab.deflection_supports() is None
        window._solve_for_tab(tab)
        cache = tab.get_cache()
        assert cache is not None and cache is not previous
        xt = next(p.x_mm for p in cache.points if p.label == "Rt")
        expected = [("Rp1", 1500.)]
        if not lifted:
            expected.append(("Rd", xt-tab.directional_offset_for_solver()))
        expected.append(("Rt", xt))
        assert cache.active_supports == tuple(expected)
        assert tab.deflection_supports() == (1500., xt)
        assert any(p.label == "Rd" for p in cache.points) == (not lifted)
        previous = cache


@pytest.mark.parametrize("directional", [False, True], ids=["two", "three"])
def test_active_zero_reactions_are_kept_in_unit_state(ui, monkeypatch, directional):
    _, window = ui
    tab = prepare_semi(window, real=True, directional=directional)
    tab.tbl.item(0, tab.COL_MAG).setText("1000")
    tab.tbl.item(0, tab.COL_POS).setText("1500")
    monkeypatch.setattr(window, "_real_load_search_range", lambda **kwargs: (10000., 10000., 1.))
    monkeypatch.setattr(window, "_plot_triplet", lambda *args, **kwargs: None)
    window._solve_for_tab(tab)
    cache = tab.get_cache()
    labels = ["Rp1", "Rd", "Rt"] if directional else ["Rp1", "Rt"]
    assert [label for label, _ in cache.active_supports] == labels
    reactions = {p.label: p.value_user for p in cache.points}
    assert reactions["Rp1"] == pytest.approx(1000, abs=1e-9)
    for label in labels[1:]:
        assert reactions[label] == pytest.approx(0, abs=1e-9)
    assert cache.deflection_supports == (1500., 10000.)


@pytest.mark.parametrize("three", [False, True], ids=["two", "three"])
def test_verification_tab_uses_solved_support_snapshot(ui, monkeypatch, three):
    _, window = ui
    tab = window.tab_reactions
    window.tabs.setCurrentWidget(tab)
    tab.mode.setCurrentIndex(int(three))
    tab.L.setValue(12000)
    tab.x_a.setValue(1500)
    tab.x_b.setValue(10000)
    tab.x_k.setValue(1500)
    tab.x_t.setValue(10000)
    tab.offset.setValue(3700)
    tab.tbl.setRowCount(0)
    tab._add_load_row(load_type="Puntual")
    tab.tbl.item(0, tab.COL_MAG).setText("1000")
    tab.tbl.item(0, tab.COL_POS).setText("1500")
    constant_inertia(monkeypatch, tab)
    tab.recompute_now()
    state = tab.current_plot_state()
    expected = (("Rk", 1500.), ("Rd", 6300.), ("Rt", 10000.)) if three else (("RA", 1500.), ("RB", 10000.))
    assert state.active_supports == expected
    assert tab.deflection_supports() == (1500., 10000.)
    values = list(tab._last_result.reacciones.values())
    assert values == pytest.approx([1000]+[0]*(len(expected)-1), abs=1e-9)
    first_control = tab.x_k if three else tab.x_a
    first_control.setValue(2000)
    # F11-R1 withdraws the entire old snapshot immediately; no OLD diagram can
    # be paired with NEW boundary references or republish old verification.
    assert tab.current_plot_state() is None
    assert tab.deflection_supports() is None
    calls = []
    original = window._compute_deflection_result

    def capture(**kwargs):
        calls.append(kwargs["supports"])
        return original(**kwargs)

    monkeypatch.setattr(window, "_compute_deflection_result", capture)
    window._plot_reactions_tab(tab)
    assert calls == []
    tab.recompute_now()
    assert tab.current_plot_state() is not state
    assert tab.deflection_supports() == (2000., 10000.)
    assert tab.current_plot_state().active_supports[0][1] == 2000
    first_control.setValue(12000)  # Invalid geometry clears the solved snapshot.
    tab.recompute_now()
    assert tab.current_plot_state() is None
    assert tab.deflection_supports() is None
