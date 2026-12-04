"""Actual signals, redraws and real DOCX for the authorized F03 restriction."""
from pathlib import Path

import numpy as np
import pytest

import semi_beam.ui.main_window as mw
from test_reliability_stage1_ui import ui, prepare_semi, export_capture
from test_variable_ei_ui import prepare
from test_historical_f03_diagnostic import prepare_equivalent


def field_context(tab):
    return tab.section_panel._deflection_context


def check_withdrawn(window, tab):
    assert not window.ax_defl.lines
    assert not window.ax_defl.collections
    assert not window.ax_defl.get_legend()
    assert window._diagram_hover is None or all(c.ax is not window.ax_defl for c in window._diagram_hover.curves)
    ctx = field_context(tab)
    assert ctx is None or (ctx["kind"] == "unavailable" and "ok" not in ctx and "vmin_mm" not in ctx)
    assert "vmin total:" not in tab.lbl_deflection.text()


@pytest.mark.parametrize("unit", [False, True])
def test_section_edit_withdraws_immediately_and_recovers_without_changing_vm(ui, unit):
    _, window = ui
    if unit:
        tab = prepare_semi(window, directional=True, real=True)
        window._solve_for_tab(tab)
    else:
        tab = prepare(window, taper=False)
        tab.reaction_model.setCurrentIndex(0)
        tab.recompute_now()
        window._plot_reactions_tab(tab)
    assert field_context(tab).get("kind") != "unavailable"
    old_y = np.asarray(window.ax_defl.lines[0].get_ydata()).copy()
    diag = tab.get_diag()
    xs = np.linspace(0, 8000 if not unit else 12000, 31)
    original_m, original_v = diag._eval_M_array(xs), diag._eval_V_array(xs)
    panel = tab.section_panel
    panel.tbl.item(1, panel.COL_HWEB).setText("500")
    check_withdrawn(window, tab)  # No event processing, no deferred redraw yet.
    assert field_context(tab) is None
    window._flush_scheduled_replot()
    check_withdrawn(window, tab)
    assert field_context(tab)["status"] == "unsupported_model"
    window._replot_active_tab()  # A later redraw must not republish the old curve.
    check_withdrawn(window, tab)
    np.testing.assert_array_equal(tab.get_diag()._eval_M_array(xs), original_m)
    np.testing.assert_array_equal(tab.get_diag()._eval_V_array(xs), original_v)
    panel.tbl.item(1, panel.COL_HWEB).setText("450")
    check_withdrawn(window, tab)
    window._flush_scheduled_replot()
    np.testing.assert_array_equal(window.ax_defl.lines[0].get_ydata(), old_y)
    assert field_context(tab).get("kind") != "unavailable"


@pytest.mark.parametrize("edit", ["variable", "missing", "interior_chapon"])
def test_immediate_docx_after_section_edit_uses_restriction(ui, monkeypatch, tmp_path, edit):
    _, window = ui
    tab = prepare(window, taper=False)
    tab.reaction_model.setCurrentIndex(0)
    tab.recompute_now()
    window._plot_reactions_tab(tab)
    panel = tab.section_panel
    if edit == "variable":
        panel.tbl.item(1, panel.COL_HWEB).setText("500")
    elif edit == "missing":
        panel.tbl.item(0, panel.COL_X).setText("")
    else:
        panel.chk_chapon.setChecked(True)
        panel.n_chapon_length.setValue(4000)
    check_withdrawn(window, tab)
    captured = export_capture(window, tab, monkeypatch, tmp_path)
    assert captured["verification"]["deflection_context"]["kind"] == "unavailable"
    assert not captured["imagenes"]["deflection"]
    assert "Deflection.jpg" not in captured["snapshots"]
    assert captured["resultados"].vmin_mm is None
    assert captured["resultados"].deflection_ok is None
    assert not any("Conclusión parcial por flecha" in p for p in captured["doc_paragraphs"])
    window._plot_reactions_tab(tab)
    assert field_context(tab) == captured["verification"]["deflection_context"]
    assert any(field_context(tab)["reason"] in p for p in captured["doc_paragraphs"])
    assert captured["imagenes"]["m"] and captured["imagenes"]["v"]
    assert captured["verification"]["longitudinal"]


@pytest.mark.parametrize("three", [False, True])
def test_supported_historical_docx_retains_field_and_values(ui, monkeypatch, tmp_path, three):
    _, window = ui
    tab = prepare(window, taper=False)
    tab.reaction_model.setCurrentIndex(0)
    if not three:
        tab.mode.setCurrentIndex(0)
        tab.x_a.setValue(0)
        tab.x_b.setValue(8000)
    tab.recompute_now()
    window._plot_reactions_tab(tab)
    before = dict(field_context(tab))
    captured = export_capture(window, tab, monkeypatch, tmp_path)
    assert captured["verification"]["deflection_context"] == before
    assert captured["imagenes"]["deflection"]
    assert "Deflection.jpg" in captured["snapshots"]
    assert captured["resultados"].vmin_mm == before["vmin_mm"]
    assert any("Conclusión parcial por flecha" in p for p in captured["doc_paragraphs"])


def test_lift_and_mode_transitions_do_not_keep_old_deformation(ui):
    _, window = ui
    tab = prepare_equivalent(window)
    window._solve_for_tab(tab)
    check_withdrawn(window, tab)
    tab.chk_axis_lift.setChecked(True)
    check_withdrawn(window, tab)
    window._solve_for_tab(tab)
    assert len(tab.get_cache().active_supports) == 2
    assert window.ax_defl.lines
    tab.chk_axis_lift.setChecked(False)
    check_withdrawn(window, tab)
    window._solve_for_tab(tab)
    check_withdrawn(window, tab)
    assert field_context(tab)["status"] == "unsupported_model"
    tab.cmb_load_mode.setCurrentText("Cargas reales")
    check_withdrawn(window, tab)
    window._solve_for_tab(tab)
    assert tab.get_cache().reactions_prescribed is False


def test_no_load_is_not_proof_of_compatibility(ui):
    _, window = ui
    tab = prepare(window, taper=True)
    tab.reaction_model.setCurrentIndex(0)
    tab.tbl.setRowCount(0)
    tab.recompute_now()
    window._plot_reactions_tab(tab)
    assert all(r == 0 for r in tab._last_result.reacciones.values())
    check_withdrawn(window, tab)
    assert field_context(tab)["status"] == "unsupported_model"


@pytest.mark.parametrize("change_during_dialog", [False, True])
def test_unit_export_captures_restriction_after_unlift_before_redraw(ui, monkeypatch, tmp_path, change_during_dialog):
    _, window = ui
    tab = prepare_equivalent(window)
    tab.chk_axis_lift.setChecked(True)
    window._solve_for_tab(tab)
    assert window.ax_defl.lines
    tab.chk_axis_lift.setChecked(False)
    check_withdrawn(window, tab)
    def later():
        # Live UI may change after the export snapshot. It cannot replace the
        # captured three-prescription contract with a two-support permission.
        tab.chk_axis_lift.setChecked(True)
    captured = export_capture(window, tab, monkeypatch, tmp_path,
                              during_save=later if change_during_dialog else None)
    context = captured["verification"]["deflection_context"]
    assert context["status"] == "unsupported_model"
    assert "prescritas" in context["reason"]
    assert "Deflection.jpg" not in captured["snapshots"]
    assert captured["resultados"].vmin_mm is None
    assert any(context["reason"] in p for p in captured["doc_paragraphs"])


def test_jpg_export_does_not_write_withdrawn_field_or_delete_old_user_file(ui, monkeypatch, tmp_path):
    _, window = ui
    tab = prepare(window, taper=False)
    tab.reaction_model.setCurrentIndex(0)
    tab.recompute_now()
    window._plot_reactions_tab(tab)
    old = tmp_path / "Deformada.jpg"
    old.write_bytes(b"previous user file")
    tab.section_panel.tbl.item(1, tab.section_panel.COL_HWEB).setText("500")
    monkeypatch.setattr(mw.QFileDialog, "getExistingDirectory", lambda *args: str(tmp_path))
    paths, messages = [], []
    monkeypatch.setattr(window, "_save_axis_snapshot", lambda ax, path, **kw: paths.append(Path(path).name))
    monkeypatch.setattr(mw.QMessageBox, "information", lambda *args: messages.append(args[-1]))
    window._export_plots_jpg_1200()
    assert paths == ["FBD.jpg", "V.jpg", "M.jpg"]
    assert old.read_bytes() == b"previous user file"
    assert "No se genera ni actualiza Deformada.jpg" in messages[-1]
    check_withdrawn(window, tab)
