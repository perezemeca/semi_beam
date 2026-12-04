"""Shared manual geometry, explicit equivalent model and live numerical controls."""
import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest

from test_reliability_stage1_ui import ui, prepare_semi, export_capture
from test_tandem_position import reactions, forbid_search, move
from semi_beam.services.study_storage import save_study_file, load_study_file
import semi_beam.ui.main_window as mw


def forbid_base(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Manual geometry must preserve the equivalent base")
    monkeypatch.setattr(mw, "solve_equilibrium", unexpected)


def test_equivalent_uniform_two_supports_fixed_statics_and_immediate_docx(ui, monkeypatch, tmp_path):
    _, window = ui
    tab = prepare_semi(window, xk=0)
    tab.tbl.setRowCount(0)
    tab.R_front_or_kp.setValue(4000)
    tab.Rt.setValue(8000)
    window._solve_for_tab(tab)
    assert tab.working_xt == 9000
    base = tab.get_cache().equivalent_q
    assert (base.q_user, base.x0_mm, base.Lq_mm) == (1, 0, 12000)
    forbid_base(monkeypatch)
    forbid_search(window, monkeypatch)
    tab.tandem_position.spin.setValue(10000)
    # Export before the coalescing timer: it must complete this exact position.
    result = export_capture(window, tab, monkeypatch, tmp_path)
    assert result["resultados"].x_t_mm == 10000
    assert reactions(tab) == pytest.approx({"Rp1": 4800, "Rt": 7200})
    assert tab.get_cache().equivalent_q == base
    diag = tab.get_diag()
    # Independent statics, including the loaded overhang.
    for x in (1000, 5000, 11000):
        expected_v = 4800-x+(7200 if x > 10000 else 0)
        expected_m = 4800*x-x*x/2+7200*max(0, x-10000)
        assert abs(diag.eval_V(x)) == pytest.approx(abs(expected_v))
        assert abs(diag.eval_M(x)) == pytest.approx(abs(expected_m))


@pytest.mark.parametrize("decimal", [",", "."])
def test_spin_precision_steps_partial_typing_focus_and_v4(ui, monkeypatch, tmp_path, decimal):
    _, window = ui
    tab = prepare_semi(window, real=True)
    window._solve_for_tab(tab)
    forbid_search(window, monkeypatch)
    control = tab.tandem_position
    control.set_position_mm(10562.4)
    window._flush_position(tab, final=True)
    events = []
    control.positionChanged.connect(events.append)
    control.spin.stepUp()
    assert tab.working_xt == 10564
    QTest.keyClick(control.spin, Qt.Key_Down)
    assert tab.working_xt == 10563
    assert events == [10564, 10563]
    window.show()
    tab._all_boxes[0].set_collapsed(False)
    control.spin.setFocus()
    control.spin.lineEdit().selectAll()
    QTest.keyClicks(control.spin.lineEdit(), "9876"+decimal)
    QTest.qWait(180)
    assert control.spin.hasFocus()
    assert control.spin.lineEdit().text().startswith("9876"+decimal)
    assert tab.working_xt == 10563
    QTest.keyClicks(control.spin.lineEdit(), "54321")
    # Save commits the focused editor without requiring focus loss.
    path = tmp_path / "spin.sbeam"
    with pytest.raises(ValueError, match="Posición"):
        window._export_study_state()
    assert tab.working_xt == 10563
    control.spin.lineEdit().selectAll()
    QTest.keyClicks(control.spin.lineEdit(), "9876")
    save_study_file(path, window._export_study_state())
    assert tab.working_xt == 9876
    state = load_study_file(path)
    assert state["version"] == 5
    window._apply_study_state(state)
    window._replot_active_tab()
    assert tab.working_xt == 9876
    assert control.position_mm == control.spin.value() == 9876


def test_equivalent_three_supports_draw_geometry_then_choose_existing_model(ui, monkeypatch, tmp_path):
    _, window = ui
    tab = prepare_semi(window, directional=True, xk=800)
    tab.Lc.setValue(12400)
    tab.dir_offset.setValue(2425)
    tab.tbl.setRowCount(0)
    window._solve_for_tab(tab)
    assert tab.working_xt == pytest.approx(10562.4)
    base = tab._equivalent_base
    forbid_base(monkeypatch)
    forbid_search(window, monkeypatch)
    move(window, tab, 11000)
    assert tab.get_cache() is None and tab.get_diag() is None
    assert tab.working_xt == 11000
    assert "Reparto no determinado" in tab.tandem_position.status.text()
    assert not window.ax_V.lines and not window.ax_M.lines
    labels = " ".join(t.get_text() for t in window.ax_fbd.texts)
    assert "11.000 mm" in labels and "7.950 mm" in labels
    assert not any("R=" in t.get_text() for t in window.ax_fbd.texts)
    tab.tandem_position.model.setCurrentIndex(1)
    result = export_capture(window, tab, monkeypatch, tmp_path)
    cache = tab.get_cache()
    assert not cache.reactions_prescribed
    assert cache.dists == base.solved_dist_loads
    assert dict(cache.active_supports) == {"Rp1": 800, "Rd": 7950, "Rt": 11000}
    expected = mw.solve_reactions_3support(12400, 800, 7950, 11000, base.solved_dist_loads)
    assert reactions(tab) == pytest.approx(dict(zip(("Rp1", "Rd", "Rt"),
        (expected.reacciones[k] for k in ("R_k", "R_d", "R_t")))))
    assert "EI constante" in " ".join(result["caso"].position_summary)
    assert result["resultados"].x_t_mm == 11000
    tab.chk_axis_lift.setChecked(True)
    window._flush_scheduled_replot()
    assert tab.working_xt == 11000
    assert tab.get_cache().equivalent_q == base.solved_dist_loads[-1]
    lift = next(p for p in tab.get_cache().points if p.label == "P_levante_direccional")
    assert lift.x_mm == 7950
    move(window, tab, 11200)
    lift = next(p for p in tab.get_cache().points if p.label == "P_levante_direccional")
    assert lift.x_mm == 8150
    assert "Rd" not in reactions(tab)
    tab.chk_axis_lift.setChecked(False)
    window._flush_scheduled_replot()
    assert "Rd" in reactions(tab)
    assert tab._equivalent_base is base


def test_spin_refresh_never_emits_or_clamps_invalid_working_position(ui):
    _, window = ui
    tab = prepare_semi(window)
    window._solve_for_tab(tab)
    control = tab.tandem_position
    events = []
    control.positionChanged.connect(events.append)
    exact = 10562.400000001234
    control.refresh(exact, 0, 15000)
    assert control.position_mm == exact
    control.spin.interpretText()
    assert control.spin.value() == exact
    assert events == []
    control.spin.stepUp()
    assert control.position_mm == 10564
    control.spin.stepDown()
    assert control.position_mm == 10563
    assert len(events) == 2
    control.refresh(16000, 0, 15000)
    assert control.position_mm == 16000  # Invalid geometry is reported, never silently moved.
    assert len(events) == 2
