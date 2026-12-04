"""Working geometry through actual Qt signals, persistence and DOCX export."""
import time

import pytest
from PySide6.QtCore import Qt, QCoreApplication, QEvent
from PySide6.QtTest import QTest

from test_reliability_stage1_ui import ui, prepare_semi, export_capture
from semi_beam.services.study_storage import save_study_file, load_study_file


def reactions(tab):
    cache = tab.get_cache()
    assert cache is not None, tab.tandem_position.status.text()
    labels = dict(cache.active_supports)
    return {p.label: p.value_user for p in cache.points if p.label in labels}


def forbid_search(window, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("A fixed-position action must not search x_t")
    monkeypatch.setattr(window, "_search_real_load_tandem_position", unexpected)


def move(window, tab, value):
    tab.tandem_position.slider.setValue(tab.tandem_position.tick_for_mm(value))
    window._flush_position(tab, final=True)


@pytest.mark.parametrize("real", [True, False])
def test_lift_preserves_initial_position_and_load_base(ui, monkeypatch, real):
    _, window = ui
    tab = prepare_semi(window, real=real, directional=True)
    if not real:
        tab.tbl.setRowCount(0)
    window._flush_scheduled_replot()  # Initial automatic solution, not button.
    xt = tab.working_xt
    assert xt == (6700 if real else 10061.6)
    q = list(tab.get_cache().dists)
    forbid_search(window, monkeypatch)
    if not real:
        import semi_beam.ui.main_window as mw
        monkeypatch.setattr(mw, "solve_equilibrium", lambda *_: pytest.fail("Lift rebuilt the equivalent base"))
    for lifted in (True, False, True):
        tab.chk_axis_lift.setChecked(lifted)
        window._flush_scheduled_replot()
        assert tab.working_xt == xt
        assert dict(tab.get_cache().active_supports)["Rt"] == xt
        assert tab.get_cache().dists == q
        if real and lifted:
            rt = (5000 * 1500 + 1300 * (xt - 5200)) / (xt - 1500)
            assert reactions(tab) == pytest.approx({"Rp1": 6300-rt, "Rt": rt})


def test_real_slider_independent_statics_and_automatic_load_edit(ui, monkeypatch):
    _, window = ui
    tab = prepare_semi(window, real=True, xk=0)
    tab.tbl.item(0, tab.COL_MAG).setText("1000")
    tab.tbl.item(0, tab.COL_POS).setText("4000")
    window._flush_scheduled_replot()
    forbid_search(window, monkeypatch)
    move(window, tab, 8000)
    assert reactions(tab) == pytest.approx({"Rp1": 500, "Rt": 500})
    move(window, tab, 10000)
    assert reactions(tab) == pytest.approx({"Rp1": 600, "Rt": 400})
    tab.tbl.item(0, tab.COL_MAG).setText("2000")
    window._flush_scheduled_replot()
    assert tab.working_xt == 10000
    assert reactions(tab) == pytest.approx({"Rp1": 1200, "Rt": 800})


def test_lift_after_manual_move_and_overload_remains_at_tested_geometry(ui, monkeypatch):
    _, window = ui
    tab = prepare_semi(window, real=True, directional=True)
    window._solve_for_tab(tab)
    forbid_search(window, monkeypatch)
    move(window, tab, 8000)
    assert tab.get_cache().admissibility.incompatible  # bilateral diagnostic retained
    tab.chk_axis_lift.setChecked(True)
    window._flush_scheduled_replot()
    assert tab.working_xt == 8000
    rt = (5000*1500 + 1300*(8000-5200))/6500
    assert reactions(tab) == pytest.approx({"Rp1": 6300-rt, "Rt": rt})
    tab.R_front_or_kp.setValue(100)
    window._flush_scheduled_replot()
    assert tab.working_xt == 8000
    assert tab.get_cache().admissibility.overloaded
    assert "100" in tab.tandem_position.status.text()


def test_equivalent_slider_keeps_q_and_refreshes_base_after_load_edit(ui):
    _, window = ui
    tab = prepare_semi(window)
    window._solve_for_tab(tab)
    q = tab.get_cache().equivalent_q
    move(window, tab, 10000)
    assert tab.get_cache().equivalent_q == q
    total = 5000 + q.q_user * 12000
    rt = (5000*1500 + q.q_user*12000*4500)/8500
    assert reactions(tab) == pytest.approx({"Rp1": total-rt, "Rt": rt})
    tab.chk_axis_lift.setChecked(True)
    window._flush_scheduled_replot()
    assert tab.working_xt == 10000
    assert tab.get_cache().equivalent_q == q
    tab.tbl.item(0, tab.COL_MAG).setText("6000")
    window._flush_scheduled_replot()
    assert tab.working_xt == 10000
    assert tab.get_cache().equivalent_q.q_user == pytest.approx((15000+15800-6000)/12000)


def test_three_prescribed_supports_diagnose_manual_position_without_inventing_model(ui):
    _, window = ui
    tab = prepare_semi(window, directional=True)
    window._solve_for_tab(tab)
    base = tab.working_xt
    q = tab.get_cache().equivalent_q
    assert tab.get_cache().reactions_prescribed
    tab.chk_axis_lift.setChecked(True)
    window._flush_scheduled_replot()
    move(window, tab, 11000)
    assert tab.get_cache().equivalent_q == q
    tab.chk_axis_lift.setChecked(False)
    window._flush_scheduled_replot()
    assert tab.working_xt == 11000
    assert tab.get_cache() is None
    assert "Reparto no determinado" in tab.tandem_position.status.text()
    tab.tandem_position.set_position_mm(base)
    window._flush_position(tab, final=True)
    assert tab.get_cache().reactions_prescribed
    assert reactions(tab) == pytest.approx({"Rp1": 15000, "Rd": 9200, "Rt": 15800})


def test_invalid_geometry_keeps_position_and_slider_allows_recovery(ui, monkeypatch):
    _, window = ui
    tab = prepare_semi(window, real=True)
    window._solve_for_tab(tab)
    move(window, tab, 8000)
    forbid_search(window, monkeypatch)
    tab.Lc.setValue(20000)
    window._flush_scheduled_replot()
    assert tab.working_xt == 8000
    assert tab.get_cache() is None
    assert "fuera del intervalo" in tab.tandem_position.status.text()
    move(window, tab, 12000)
    assert reactions(tab)


def test_drag_paints_intermediate_positions_without_search_or_longitudinal_and_release_is_exact(ui, monkeypatch):
    _, window = ui
    tab = prepare_semi(window, real=True)
    window._solve_for_tab(tab)
    window.show()
    # Flush pre-existing section timers before measuring this interaction.
    QTest.qWait(200)
    counts = dict(search=0, plot=0, longitudinal=0, fixed=0)
    last_drawn_position = [None]
    for key, obj, name in (("search", window, "_search_real_load_tandem_position"),
                           ("plot", window, "_plot_triplet"),
                           ("longitudinal", tab.section_panel, "_recompute_all"),
                           ("fixed", window, "_evaluate_real_load_candidate")):
        original = getattr(obj, name)
        def wrapped(*args, _key=key, _original=original, **kwargs):
            counts[_key] += 1
            result = _original(*args, **kwargs)
            if _key == "plot":
                last_drawn_position[0] = dict(args[0].active_supports)["Rt"]
            return result
        monkeypatch.setattr(obj, name, wrapped)
    slider = tab.tandem_position.slider
    painted = []
    def on_draw(_event):
        if slider.isSliderDown() and last_drawn_position[0] is not None and window.ax_M.lines:
            painted.append(last_drawn_position[0])
    window.canvas.mpl_connect("draw_event", on_draw)
    slider.setSliderDown(True)
    started = time.perf_counter()
    for index in range(40):
        slider.setValue(tab.tandem_position.tick_for_mm(8000+index*10.25))
        QTest.qWait(20)
    assert counts["search"] == counts["longitudinal"] == 0
    assert 1 < counts["fixed"] < 40
    assert counts["plot"] == counts["fixed"]
    assert len(set(painted)) > 1
    assert tab.get_diag() is None  # Longitudinal providers are withdrawn until release.
    assert "pendiente" in tab.tandem_position.status.text()
    plots_before_release = counts["plot"]
    expected = tab.working_xt
    released = time.perf_counter()
    slider.setSliderDown(False)  # Real sliderReleased connection.
    elapsed = time.perf_counter()-released
    assert tab.working_xt == expected == 8400
    assert dict(tab.get_cache().active_supports)["Rt"] == expected
    assert not tab._preview_pending
    assert counts["search"] == 0
    assert counts["plot"] == plots_before_release + 1
    assert tab.get_diag() is not None
    print(f"DRAG duration={time.perf_counter()-started:.4f}s final={elapsed:.4f}s paints={len(set(painted))} counts={counts}")


@pytest.mark.parametrize("real", [True, False])
def test_manual_position_round_trip_and_immediate_docx(ui, monkeypatch, tmp_path, real):
    _, window = ui
    tab = prepare_semi(window, real=real)
    window._solve_for_tab(tab)
    forbid_search(window, monkeypatch)
    tab.tandem_position.set_position_mm(9876.54321)
    tab.tbl.item(0, tab.COL_MAG).setText("6100")
    # Export before the 40 ms pending position timer fires.
    exported = export_capture(window, tab, monkeypatch, tmp_path)
    assert exported["resultados"].x_t_mm == tab.working_xt == 9876.54321
    assert {s.label: s.reaction_kg for s in exported["caso"].admissibility.supports} == pytest.approx(reactions(tab))
    q = 0 if real else (15000+15800-6100)/12000
    rt = (6100*1500 + q*12000*4500)/(9876.54321-1500)
    assert reactions(tab) == pytest.approx({"Rp1": 6100+q*12000-rt, "Rt": rt})
    original = reactions(tab)
    path = tmp_path / "manual.sbeam"
    save_study_file(path, window._export_study_state())
    state = load_study_file(path)
    assert state["version"] == 5
    window._apply_study_state(state)
    window._replot_active_tab()
    assert tab.working_xt == 9876.54321
    assert reactions(tab) == pytest.approx(original)


def test_precision_initial_refresh_and_explicit_resolve_after_edit(ui, monkeypatch):
    _, window = ui
    tab = prepare_semi(window)
    window._solve_for_tab(tab)
    exact = tab._equivalent_base.x_t_mm
    tab.tandem_position.refresh(exact, *tab.tandem_position.bounds)
    assert tab.working_xt == exact
    assert not tab._position_timer.isActive()
    move(window, tab, 11000)
    tab.tbl.item(0, tab.COL_MAG).setText("6100")
    tab.btn_solve.click()
    assert tab.working_xt == tab._equivalent_base.x_t_mm != 11000


@pytest.mark.parametrize("real", [False, True])
def test_bitren_permits_group_beyond_body(ui, real):
    _, window = ui
    tab = window.tab_bitren
    window.tabs.setCurrentWidget(tab)
    tab.Lc.setValue(10000)
    tab.x_front_or_kp.setValue(1500)
    tab.R_front_or_kp.setValue(14500)
    tab.Rt.setValue(22200)
    tab.Rp2.setValue(13200)
    tab.x_rp2_rel.setValue(1000)
    if real:
        tab.cmb_load_mode.setCurrentText(tab.LOAD_MODE_REAL)
    window._solve_for_tab(tab)
    move(window, tab, 12500)
    assert tab.working_xt == 12500 > tab.Lc.value()
    assert tab.get_cache().beam_plot.L_mm == 14570
    assert sum(p.label == "Rp2" for p in tab.get_cache().points) == 1
    assert reactions(tab)
    if real:
        assert reactions(tab) == pytest.approx({"Rp1": 1800, "Rt": 11400})


def test_numeric_partial_edit_waits_and_rejects_fraction_until_replaced(ui, monkeypatch):
    _, window = ui
    tab = prepare_semi(window, real=True)
    window._solve_for_tab(tab)
    xt = tab.working_xt
    forbid_search(window, monkeypatch)
    window.show()
    tab._all_boxes[0].set_collapsed(False)
    sp = tab.x_front_or_kp
    sp.setFocus()
    sp.lineEdit().selectAll()
    QTest.keyClicks(sp.lineEdit(), "1200,")
    QTest.qWait(180)
    assert tab.get_cache() is None
    assert sp.lineEdit().text().startswith("1200,")
    QTest.keyClicks(sp.lineEdit(), "5")
    QTest.keyClick(sp, Qt.Key_Return)
    QTest.qWait(200)
    assert tab.working_xt == xt
    # Invalid motor input may leave an input-only drawing, never a solved case.
    assert tab.get_cache() is None or not tab.get_cache().active_supports
    assert sp.input_value() is None
    sp.lineEdit().selectAll()
    QTest.keyClicks(sp.lineEdit(), "1201")
    QTest.keyClick(sp, Qt.Key_Return)
    QTest.qWait(200)
    assert dict(tab.get_cache().active_supports)["Rp1"] == 1201


def test_old_study_without_working_position_initializes_and_v3_reader_rejects_v4(ui, monkeypatch, tmp_path):
    _, window = ui
    tab = prepare_semi(window, real=True)
    state = window._export_study_state()
    for values in state["tabs"].values():
        values.pop("working_xt_mm", None)
    window._apply_study_state(state)
    assert tab.working_xt is not None
    path = tmp_path / "v4.sbeam"
    save_study_file(path, window._export_study_state())
    import semi_beam.services.study_storage as storage
    monkeypatch.setattr(storage, "STUDY_FILE_VERSION", 3)
    with pytest.raises(ValueError, match="Versión de estudio no soportada"):
        load_study_file(path)


def test_undetermined_equivalent_position_cannot_export_old_solution(ui, monkeypatch):
    _, window = ui
    tab = prepare_semi(window, directional=True)
    window._solve_for_tab(tab)
    move(window, tab, 11000)
    import semi_beam.ui.main_window as mw
    warnings = []
    monkeypatch.setattr(mw.QMessageBox, "warning", lambda *args: warnings.append(args[-1]))
    monkeypatch.setattr(mw.QFileDialog, "getSaveFileName", lambda *_: pytest.fail("Cannot export an unresolved case"))
    window._export_memoria_docx()
    assert len(warnings) == 1 and "Reparto no determinado" in warnings[0]
    assert tab.get_cache() is None and tab.working_xt == 11000


def test_pending_editor_refresh_is_cancelled_when_panel_is_destroyed(ui, monkeypatch):
    app, _ = ui
    from semi_beam.ui.section_check_panel import SectionCheckPanel
    panel = SectionCheckPanel()
    calls = []
    panel._pending_recompute_after_edit = True
    monkeypatch.setattr(panel, "_flush_pending_recompute_after_edit", lambda: calls.append(True))
    panel._on_input_editor_closed()
    panel.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    app.processEvents()
    assert calls == []


def test_absent_unit_cannot_keep_a_solution_without_its_working_position(ui):
    _, window = ui
    tab = prepare_semi(window, real=True)
    window._solve_for_tab(tab)
    assert tab.get_cache() is not None
    tab.import_state(None)
    assert tab.working_xt is None
    assert tab.get_cache() is None and tab.get_diag() is None
    assert not tab.tandem_position.slider.isEnabled()
