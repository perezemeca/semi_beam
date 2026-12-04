"""F13 input regressions, retaining the independent diagnostic references.

Manual distributed input is total kgf, center mm, length mm (UI prints kg).
Negative-start acceptance from section 38 now requires a row error and blocking.
Statics and elastic references below are analytic, independent of the engine.
Exterior-load engine checks retain the mathematical evidence, not UI permission.
"""
import numpy as np
import pytest
from PySide6.QtTest import QTest

import semi_beam.ui.main_window as mw
from semi_beam.domain.loads import DistUniform
from semi_beam.engine.constraints import input_dist_interval
from semi_beam.engine.deflection import compute_deflection_from_moment
from semi_beam.engine.diagrams import build_V_M
from semi_beam.domain.loads import PointForce
from semi_beam.engine.reactions import solve_reactions_2support
from semi_beam.engine.normalize import normalize_inputs
from semi_beam.services.study_storage import load_study_file, save_study_file
from test_longitudinal_verification_diagnostic import configure_sections
from test_reliability_stage1_ui import export_capture, ui
from test_variable_ei_ui import prepare as prepare_variable_ei


CENTERS = (0, 49, 50, 51)
L = 1200.0
B = 1000.0
E = 21000.0  # kgf/mm2, existing UI contract
# Whole twin-I section, no collaboration/optional components: parallel axes.
I = 2 * (2 * (127 * 12.7**3 / 12 + 127 * 12.7 * (450/2 + 12.7/2)**2)
         + 6.35 * 450**3 / 12)


def enter_distributed(tab, center):
    tab.tbl.setRowCount(0)
    tab._add_load_row(load_type="Distribuida")
    for column, value in ((tab.COL_MAG, 100), (tab.COL_POS, center), (tab.COL_LEN, 100)):
        tab.tbl.item(0, column).setText(str(value))


def prepare_direct(window, center):
    tab = window.tab_reactions
    window.tabs.setCurrentWidget(tab)
    tab.mode.setCurrentIndex(0)
    tab.L.setValue(L)
    tab.x_a.setValue(0)
    tab.x_b.setValue(B)
    configure_sections(tab.section_panel, (0, L), lambda x: 450.0)
    enter_distributed(tab, center)
    tab.recompute_now()  # Normal resolver, with real table/signals, no solver patch.
    return tab


def prepare_unit(window, center, *, real=False):
    tab = window.tab_semi
    window.tabs.setCurrentWidget(tab)
    tab.cmb_semi_tipo.setCurrentText("Escalado")
    tab.cmb_config.setCurrentIndex(0)
    tab._apply_config_defaults()
    tab.Lc.setValue(12000)
    tab.x_front_or_kp.setValue(0)
    tab.R_front_or_kp.setValue(100)
    tab.Rt.setValue(100)
    tab.cmb_load_mode.setCurrentText("Cargas reales" if real else "Carga distribuida equivalente")
    configure_sections(tab.section_panel, (0, 12000), lambda x: 450.0)
    enter_distributed(tab, center)
    return tab


def assert_rejected(window, tab, monkeypatch, tmp_path, *, row=0):
    """Real solve/export entry points must reject the entire case, not skip a row."""
    original = [tab.tbl.item(row, c).text() for c in (tab.COL_MAG, tab.COL_POS, tab.COL_LEN)]
    start = float(original[1])-float(original[2])/2
    direct = tab is window.tab_reactions
    messages, destinations = [], []
    destination = tmp_path / "must_not_exist.docx"
    with monkeypatch.context() as patch:
        patch.setattr(mw.QMessageBox, "warning", lambda *args: messages.append(args[-1]))
        patch.setattr(mw.QFileDialog, "getSaveFileName",
                      lambda *args: (destinations.append(str(destination)) or str(destination), ""))
        patch.setattr(mw, "export_memoria_docx", lambda *args, **kwargs: pytest.fail("Invalid case reached DOCX generator"))
        if direct:
            tab.recompute_now()
            assert tab.current_plot_state() is None and tab._last_result is None
        else:
            window._solve_for_tab(tab)
            assert tab.get_cache() is None
            with pytest.raises(ValueError, match="antes del origen"):
                tab.parse_inputs()
        assert tab.get_diag() is None
        # Export immediately; its independent snapshot must validate as well.
        window._export_memoria_docx()
        QTest.qWait(220)  # Exercise the already scheduled production callbacks.
    assert not destinations and not destination.exists()
    assert messages
    for message in messages:
        assert f"fila {row+1}" in message.lower()
        assert f"empieza en {start:g} mm" in message
        assert "antes del origen" in message
    assert tab.get_diag() is None
    assert [tab.tbl.item(row, c).text() for c in (tab.COL_MAG, tab.COL_POS, tab.COL_LEN)] == original


def independent_fields(x, center, *, ra=None, rb=None, b=B, automatic_q=0.0, length=L):
    """Left-cut solution; up-positive reactions, downward q=1 kgf/mm.

    Hypothetical constant-EI continuation to min(0, center-50), needed to
    interpret the exterior-load case; NOT an assertion of defined UI geometry.
    """
    x = np.asarray(x)
    a, z = center - 50.0, center + 50.0
    rb = 100 * center / b if rb is None else rb
    ra = 100 - rb if ra is None else ra
    positive = lambda t: np.maximum(t, 0.0)
    moment = (ra*positive(x) + rb*positive(x-b)
              - (positive(x-a)**2-positive(x-z)**2)/2
              - automatic_q*(positive(x)**2-positive(x-length)**2)/2)
    shear = (ra*(x >= 0) + rb*(x >= b)
             - positive(x-a)+positive(x-z)
             - automatic_q*(positive(x)-positive(x-length)))

    def primitive(t):
        return (ra*positive(t)**3/6 + rb*positive(t-b)**3/6
                - (positive(t-a)**4-positive(t-z)**4)/24
                - automatic_q*(positive(t)**4-positive(t-length)**4)/24)

    linear = (primitive(b)-primitive(0.0))/b
    displacement = (primitive(x)-primitive(0.0)-linear*x)/(E*I)
    slope = (ra*positive(x)**2/2 + rb*positive(x-b)**2/2
             - (positive(x-a)**3-positive(x-z)**3)/6
             - automatic_q*(positive(x)**3-positive(x-length)**3)/6-linear)/(E*I)
    return moment, shear, displacement, slope


@pytest.mark.parametrize("center", CENTERS)
def test_historical_direct_acceptance_full_load_and_independent_elastic_reference(ui, monkeypatch, tmp_path, center):
    _, window = ui
    tab = prepare_direct(window, center)
    loads, errors, _ = tab._build_loads()
    if center < 50:
        assert not loads and errors and "Fila 1" in errors[0]
        assert_rejected(window, tab, monkeypatch, tmp_path)
        return
    assert errors == []
    load, = loads
    assert (load.x0_mm, load.Lq_mm, load.q_user) == (center-50, 100, 1)
    state = tab.current_plot_state()
    assert state is not None, tab.note_label.text()
    normalized = normalize_inputs(state.beam, state.point_forces, state.dist_loads, state.moments)
    dist, = normalized.dist_loads
    assert (dist.x1_mm, dist.x2_mm, dist.w_up_internal) == (center-50, center+50, -1)
    assert dist.w_up_internal*(dist.x2_mm-dist.x1_mm) == -100
    assert -100*(dist.x1_mm+dist.x2_mm)/2 == -100*center
    result = tab._last_result
    assert result.reacciones == pytest.approx({"R_A": 100-.1*center, "R_B": .1*center}, abs=1e-10)
    assert result.Fy_total_residual == pytest.approx(0, abs=1e-10)
    assert result.M0_residual == pytest.approx(0, abs=1e-7)
    xs = np.array([-100., center-50, -0.1, 0., center+50, 500., B, L, L+100])
    expected_m, expected_v, _, _ = independent_fields(xs, center)
    diag = tab.get_diag()
    np.testing.assert_allclose(diag._eval_M_array(xs), expected_m, rtol=1e-12, atol=1e-7)
    np.testing.assert_allclose(diag._eval_V_array(xs), expected_v, rtol=1e-12, atol=1e-10)
    payload = window._compute_deflection_result(
        diag=diag, beam_L_mm=L, supports=state.deflection_supports,
        params=tab.deflection_params(), section_panel=tab.section_panel,
        active_supports=state.active_supports)
    elastic, source = payload
    assert "tabla de secciones" in source
    assert (elastic.x_mm[0], elastic.x_mm[-1]) == (0, L)
    np.testing.assert_allclose(tab.section_panel.build_inertia_profile_mm4(elastic.x_mm), I, rtol=1e-13)
    _, _, expected_w, expected_theta = independent_fields(elastic.x_mm, center)
    # Composite trapezoids + interpolated reference support, fixed EI. A
    # conservative O(h²) budget uses total force variation <=200 kgf; factor 2
    # covers baseline interpolation and its amplification L/B=1.2. No tuning
    # to the measured discrepancy, and no assertion of exact integration.
    h = np.max(np.diff(elastic.x_mm))
    v_budget = 2*L*h*h*200/(E*I)
    theta_budget = 2*h*h*200/(E*I)
    np.testing.assert_allclose(elastic.v_load_mm, expected_w, rtol=0, atol=v_budget)
    np.testing.assert_allclose(elastic.theta_rad, expected_theta, rtol=0, atol=theta_budget)
    assert np.interp(B, elastic.x_mm, elastic.v_load_mm) == pytest.approx(0, abs=1e-12)
    assert elastic.v_load_mm[0] == 0
    # The existing precamber is a separate magnitude, not the analytic oracle.
    np.testing.assert_allclose(elastic.v_total_mm, elastic.v_load_mm+elastic.v_precamber_mm, atol=1e-12)
    captured = export_capture(window, tab, monkeypatch, tmp_path)
    text = "\n".join(captured["doc_paragraphs"] + [" | ".join(row) for row in captured["doc_rows"]])
    assert f"x0={center-50} mm; L=100 mm; q=1 kg/mm" in text
    assert captured["resultados"].vmin_mm == pytest.approx(elastic.vmin_mm, abs=1e-12)
    assert captured["resultados"].deflection_ok == elastic.ok
    assert captured["media_count"] >= 4
    # Real DOCX figure data: M shows the exterior interval; deformation does
    # not. This is different domains, not an engine load clipped at x=0.
    m_x, m_y = max(captured["snapshots"]["M.jpg"], key=lambda pair: len(pair[0]))
    assert m_x.min() <= center-50 and m_x.max() >= L
    # sample() displays the left-limit evaluation at b-epsilon at coordinate b,
    # epsilon=1e-6*view span. Check regular points exactly and these display
    # approximations with |V|<=100 kgf, |q|<=1 kgf/mm. Mechanical checks above
    # still evaluate the requested coordinate with their original tolerance.
    at_break = np.isin(m_x, [m_x.min(), m_x.max(), 0, L, B, center-50, center+50])
    expected_plot = independent_fields(m_x, center)[0]
    np.testing.assert_allclose(m_y[~at_break], expected_plot[~at_break], rtol=1e-12, atol=1e-7)
    eps = 1e-6*(m_x.max()-m_x.min())
    assert np.max(np.abs(m_y[at_break]-expected_plot[at_break])) <= 100*eps+eps**2/2+1e-7
    for defl_x, _ in captured["snapshots"]["Deflection.jpg"]:
        assert (min(defl_x), max(defl_x)) == (0, L)
    print(f"F13 direct center={center}: R={result.reacciones}; "
          f"v500 exact={independent_fields(500., center)[2]:.12g}; "
          f"max elastic error={np.max(np.abs(elastic.v_load_mm-expected_w)):.12g} mm; budget={v_budget:.12g}")


@pytest.mark.parametrize("real", [False, True], ids=["equivalent", "real"])
@pytest.mark.parametrize("center", CENTERS)
def test_unit_modes_preserve_full_distribution_through_equilibrium(ui, monkeypatch, tmp_path, center, real):
    _, window = ui
    tab = prepare_unit(window, center, real=real)
    unit_length = 12000.0  # Keeps every chosen support inside the drawn beam.
    if center < 50:
        assert_rejected(window, tab, monkeypatch, tmp_path)
        return
    assert tab._build_loads_from_table()[-1] == []
    window._solve_for_tab(tab)
    cache = tab.get_cache()
    assert cache is not None
    points = {p.label: p for p in cache.points}
    xt = points["Rt"].x_mm
    if real:
        # Independent enumeration of the documented 50 mm grid and score.
        # For c>0 all RA>RB: minimizing peak utilization selects smallest b;
        # c=0 ties all candidates, resolved by distance to midpoint=10500.
        candidates = range(6000, 15001, 50)
        expected_xt = min(candidates, key=lambda b: (max(100-100*center/b, 100*center/b), abs(b-10500)))
        assert xt == expected_xt
        rb, q = 100*center/xt, 0.0
        ra = 100-rb
        assert len(cache.dists) == 1
    else:
        q = (100+100-100)/unit_length
        ra = rb = 100.0
        assert xt == pytest.approx((100*center+q*unit_length**2/2)/rb, abs=1e-9)
        assert len(cache.dists) == 2
    assert points["Rp1"].value_user == pytest.approx(ra, abs=1e-9)
    assert points["Rt"].value_user == pytest.approx(rb, abs=1e-9)
    assert ra+rb-100-q*unit_length == pytest.approx(0, abs=1e-9)
    assert rb*xt-100*center-q*unit_length**2/2 == pytest.approx(0, abs=1e-7)
    xs = np.array([-100., 0., 30., 200., 500., xt+1., 16000.])
    m, v, _, _ = independent_fields(xs, center, ra=ra, rb=rb, b=xt, automatic_q=q, length=unit_length)
    np.testing.assert_allclose(tab.get_diag()._eval_M_array(xs), m, rtol=1e-12, atol=1e-7)
    np.testing.assert_allclose(tab.get_diag()._eval_V_array(xs), v, rtol=1e-12, atol=1e-9)
    if center == 50:
        captured = export_capture(window, tab, monkeypatch, tmp_path)
        text = "\n".join(captured["doc_paragraphs"] + [" | ".join(row) for row in captured["doc_rows"]])
        assert "x0=0 mm; L=100 mm; q=1 kg/mm" in text
        assert captured["resultados"].x_t_mm == xt
        assert captured["resultados"].q_user_kgmm == (None if real else q)


@pytest.mark.parametrize("name", ["tab_acoplado", "tab_bitren"])
@pytest.mark.parametrize("center", CENTERS)
def test_other_units_share_endpoint_validation(ui, name, center):
    _, window = ui
    tab = getattr(window, name)
    enter_distributed(tab, center)
    _, loads, _, errors = tab._build_loads_from_table()
    if center < 50:
        assert not loads and errors
        assert "fila 1" in errors[0] and f"empieza en {center-50} mm" in errors[0]
        return
    assert errors == []
    load, = loads
    assert (load.x0_mm, load.Lq_mm, load.q_user) == (center-50, 100, 1)


@pytest.mark.parametrize("center", (*CENTERS, 8000))
def test_opt_in_variable_ei_already_enforces_actual_endpoints(ui, center):
    _, window = ui
    # The real three-support editor allows offsets 3075..4000, so use its
    # existing valid 0/4000/8000 mm setup, not an artificial 500 mm offset.
    tab = prepare_variable_ei(window, taper=False)
    enter_distributed(tab, center)
    tab.recompute_now()
    if center < 50:
        assert tab.current_plot_state() is None
        assert tab.get_diag() is None
        assert "Fila 1" in tab.note_label.text() and "antes del origen" in tab.note_label.text()
    elif center == 8000:
        assert tab.current_plot_state() is None and tab.get_diag() is None
        assert "contenidas en [0,L]" in tab.note_label.text()
    else:
        assert tab.current_plot_state().variable_result.converged
        assert tab.get_diag() is not None


@pytest.mark.parametrize("route", ["direct", "equivalent", "real"])
def test_existing_study_preserves_invalid_row_until_explicit_correction(ui, monkeypatch, tmp_path, route):
    _, window = ui
    tab = prepare_direct(window, 0) if route == "direct" else prepare_unit(window, 0, real=route == "real")
    path = tmp_path / "negative_distributed_start.sbeam"
    save_study_file(path, window._export_study_state())
    tab.tbl.setRowCount(0)
    window._apply_study_state(load_study_file(path))
    assert [tab.tbl.item(0, c).text() for c in (tab.COL_MAG, tab.COL_POS, tab.COL_LEN)] == ["100", "0", "100"]
    assert_rejected(window, tab, monkeypatch, tmp_path)
    tab.tbl.item(0, tab.COL_POS).setText("50")
    captured = export_capture(window, tab, monkeypatch, tmp_path)
    assert "x0=0 mm; L=100 mm; q=1 kg/mm" in "\n".join(" | ".join(row) for row in captured["doc_rows"])
    if route == "direct":
        assert tab._last_result.reacciones == pytest.approx({"R_A": 95, "R_B": 5}, abs=1e-10)


@pytest.mark.parametrize("route", ["direct", "equivalent", "real"])
def test_edit_signals_withdraw_invalid_solution_and_export_recovers(ui, monkeypatch, tmp_path, route):
    _, window = ui
    tab = prepare_direct(window, 50) if route == "direct" else prepare_unit(window, 50, real=route == "real")
    if route != "direct":
        window._solve_for_tab(tab)
        working_xt = tab.working_xt
    assert tab.get_diag() is not None
    # No events/recompute between edit and these assertions: invalidation is
    # synchronous. The table values, rather than formatted labels, govern it.
    tab.tbl.item(0, tab.COL_POS).setText("49.9999999")
    assert tab.get_diag() is None
    assert (tab.current_plot_state() if route == "direct" else tab.get_cache()) is None
    assert_rejected(window, tab, monkeypatch, tmp_path)
    tab.tbl.item(0, tab.COL_POS).setText("51")
    # No manual solve or redraw before this export's independent snapshot.
    captured = export_capture(window, tab, monkeypatch, tmp_path)
    assert "x0=1 mm; L=100 mm; q=1 kg/mm" in "\n".join(" | ".join(row) for row in captured["doc_rows"])
    if route == "direct":
        assert tab._last_result.reacciones == pytest.approx({"R_A": 94.9, "R_B": 5.1}, abs=1e-10)
    else:
        assert captured["resultados"].x_t_mm == working_xt == (6000 if route == "real" else 6050)


@pytest.mark.parametrize("direct", [False, True])
def test_invalid_second_row_blocks_whole_case_and_origin_is_not_first_support(ui, monkeypatch, tmp_path, direct):
    _, window = ui
    tab = prepare_direct(window, 50) if direct else prepare_unit(window, 50)
    # A valid distributed load BEFORE the first support is still admissible
    # with respect to the origin rule. Negative support reaction is F07, not F13.
    (tab.x_a if direct else tab.x_front_or_kp).setValue(200)
    errors = tab._build_loads()[1] if direct else tab._build_loads_from_table()[-1]
    assert errors == []
    tab._add_load_row(load_type="Distribuida")
    for column, value in ((tab.COL_MAG, "100"), (tab.COL_POS, "49"), (tab.COL_LEN, "100")):
        tab.tbl.item(1, column).setText(value)
    assert_rejected(window, tab, monkeypatch, tmp_path, row=1)


def test_historical_bitren_preserves_right_extension_within_actual_beam(ui, monkeypatch, tmp_path):
    _, window = ui
    tab = window.tab_bitren
    window.tabs.setCurrentWidget(tab)
    tab.cmb_config.setCurrentIndex(0)
    tab._apply_config_defaults()
    tab.cmb_load_mode.setCurrentText("Carga distribuida equivalente")
    tab.Lc.setValue(12000)
    tab.x_front_or_kp.setValue(0)
    tab.R_front_or_kp.setValue(10000)
    tab.Rt.setValue(10000)
    tab.Rp2.setValue(1000)
    tab.x_rp2_rel.setValue(1000)
    configure_sections(tab.section_panel, (0, 15000), lambda x: 450.0)
    enter_distributed(tab, 12500)  # Ends at 12550, beyond cargo length 12000.
    window._solve_for_tab(tab)
    cache = tab.get_cache()
    assert cache is not None
    # Independent balance: q*12000=20000-1000-100; Rt*xt = sum downward moments.
    q = 18900/12000
    xt = (18900*6000+100*12500+1000*13000)/10000
    points = {p.label: p for p in cache.points}
    assert points["Rt"].x_mm == pytest.approx(xt, abs=1e-9)
    assert cache.beam_plot.L_mm == xt+2070 > 13000
    assert cache.deflection_supports == (0, xt)
    captured = export_capture(window, tab, monkeypatch, tmp_path)
    assert captured["resultados"].q_user_kgmm == q
    assert captured["resultados"].vmin_mm is not None
    assert "x0=12.450 mm; L=100 mm; q=1 kg/mm" in "\n".join(" | ".join(row) for row in captured["doc_rows"])


@pytest.mark.parametrize("center", [0, 49])
def test_exterior_engine_mathematical_reference_retained_without_ui_permission(center):
    # The input restriction must not silently clip or change engine contracts.
    load = DistUniform("q", center-50, 100, 1)
    result = solve_reactions_2support(L, (0, B), [load])
    expected = {"R_A": 100-.1*center, "R_B": .1*center}
    assert result.reacciones == pytest.approx(expected, abs=1e-10)
    diag = build_V_M(beam_L_mm=L, point_forces=[PointForce("RA", 0, expected["R_A"]),
                    PointForce("RB", B, expected["R_B"])], dist_loads=[load], moments=[])
    xs = np.linspace(0, L, 600)
    moment, shear, displacement, slope = independent_fields(xs, center)
    np.testing.assert_allclose(diag._eval_M_array(xs), moment, rtol=1e-12, atol=1e-7)
    np.testing.assert_allclose(diag._eval_V_array(xs), shear, rtol=1e-12, atol=1e-10)
    v, theta = compute_deflection_from_moment(xs, diag._eval_M_array(xs), E, I, (0, B))
    h = np.max(np.diff(xs))
    np.testing.assert_allclose(v, displacement, rtol=0, atol=2*L*h*h*200/(E*I))
    np.testing.assert_allclose(theta, slope, rtol=0, atol=2*h*h*200/(E*I))


@pytest.mark.parametrize("center,length", [(0,100), (49,100), (np.nextafter(50., 0.),100)])
def test_shared_rule_does_not_round_negative_start_to_zero(center, length):
    with pytest.raises(ValueError, match="antes del origen"):
        input_dist_interval(center, length)


@pytest.mark.parametrize("center,length,expected", [(50,100,(0,100)), (51,100,(1,101)),
                                                   (12500,100,(12450,12550))])
def test_shared_rule_has_no_universal_right_limit(center, length, expected):
    assert input_dist_interval(center, length) == expected
