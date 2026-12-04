"""F11-R1 regressions (plan §29), retaining the independent reference of §28.

The three former defect characterizations now require immediate withdrawal and
publication without drawing. F10 uses STR900MC, 3/8 in and a 100000 kgf
overload for backed approvals; analytic expectations are recomputed explicitly.
The original F24 root-seed test stays unchanged. No historical xfail is changed.
"""
import numpy as np
import pytest
from numpy.polynomial import Polynomial

from semi_beam.engine.diagrams import VMDiagram
from semi_beam.sections.longitudinal_profile import SectionStation
from test_longitudinal_check import profile, run
from test_longitudinal_check_ui import configure, rectangular_reference, SIGMA_ADM
from test_reliability_stage1_ui import ui, export_capture


def test_bernstein_search_without_stationary_root_seeds(monkeypatch):
    """Roots may be missed: interval bounds must still control the taper case.

    Independent reference: derivative of M*c/I from the explicit rectangular
    section, derived in test_longitudinal_verification_diagnostic.py. Accuracy
    here follows the declared utilization gap, not a guessed coordinate bound.
    """
    monkeypatch.setattr(Polynomial, "roots", lambda self: np.array([]))
    p = profile([SectionStation(0, 250, .25), SectionStation(8000, 650, .25)])
    q = 1.8559532780124828
    d = VMDiagram(0, 8000, np.array([0., 8000.]), np.array([q*4000, q*4000]),
                  np.array([0.]), np.array([8000.]), np.array([-q]), np.array([]), np.array([]))
    result = run(p, d)
    expected_u = 2.9 / 2.7692426781303596
    gap = 1e-10 + 1e-8 * expected_u
    assert result.complete, result.diagnostics
    assert result.status == "No cumple longitudinalmente"
    assert result.critical.utilization == pytest.approx(expected_u, abs=gap, rel=0)
    assert result.upper_utilization >= expected_u - 1e-12
    assert result.upper_utilization - result.critical.utilization <= gap


@pytest.mark.parametrize("new_text", ["100000", "1e3"], ids=["valid_overload", "invalid_input"])
def test_load_edit_withdraws_pass_and_publishes_without_drawing(ui, new_text):
    """Edit signals invalidate before debounce; solve publishes without drawing.

    No sleeps or forced event processing: inspect state at the actual boundaries
    between editing, solving and drawing. The independently expected valid-load
    FS changes by 1/100; invalid manual notation has no valid new solution.
    """
    _, window = ui
    tab, panel = configure(window, force=1000.)
    previous = panel.longitudinal_result()
    assert previous.complete and previous.status == "Cumple longitudinalmente"
    inertia, c = rectangular_reference(450.)
    assert previous.critical.fs == pytest.approx(SIGMA_ADM * inertia / (1000*200*c), rel=1e-13)

    tab.tbl.item(0, tab.COL_MAG).setText(new_text)
    assert tab._timer.isActive()
    assert panel.longitudinal_result() is None
    assert panel._longitudinal_context is None
    assert tab.current_plot_state() is None and tab.get_diag() is None
    assert "pendiente de cálculo" in panel.lbl_longitudinal.text()
    # A queued presentation refresh must not resurrect the withdrawn context.
    panel.refresh_results_from_context()
    window._plot_reactions_tab(tab)
    assert panel.longitudinal_result() is None
    assert "pendiente de cálculo" in panel.lbl_longitudinal.text()
    tab.recompute_now()
    if new_text == "100000":
        assert tab._last_result.reacciones == {"R_A": 50000., "R_B": 50000.}
        current = panel.longitudinal_result()
        assert current.status == "No cumple longitudinalmente"
        assert current.critical.fs == pytest.approx(SIGMA_ADM * inertia / (100000*200*c), rel=1e-13)
    else:
        assert tab.current_plot_state() is None
        panel.refresh_results_from_context()
        assert panel.longitudinal_result().status == "Verificación longitudinal incompleta"
        assert "Fila 1" in tab.note_label.text()  # Identify the invalid load.
        tab.tbl.item(0, tab.COL_MAG).setText("100000")
        assert panel.longitudinal_result() is None
        tab.recompute_now()
        current = panel.longitudinal_result()
        assert current.status == "No cumple longitudinalmente"
        assert current.critical.fs == pytest.approx(SIGMA_ADM * inertia / (100000*200*c), rel=1e-13)


def test_current_docx_matches_screen_without_redraw(ui, monkeypatch, tmp_path):
    """Export and screen publish the current solution without a redraw.

    Automated dialogs do not run a nested event loop. Agreement must not need
    that loop or a redraw; the export solver is unchanged.
    """
    _, window = ui
    tab, panel = configure(window, force=1000.)
    previous = panel.longitudinal_result()
    tab.tbl.item(0, tab.COL_MAG).setText("100000")
    captured = export_capture(window, tab, monkeypatch, tmp_path)
    exported = captured["verification"]["longitudinal"]
    inertia, c = rectangular_reference(450.)
    assert exported["complete"]
    assert exported["status"] == "No cumple longitudinalmente"
    assert exported["critical"]["fs"] == pytest.approx(SIGMA_ADM * inertia / (100000*200*c), rel=1e-13)
    assert any("Flexión longitudinal: No cumple longitudinalmente" in p for p in captured["doc_paragraphs"])
    assert any("x=4000 mm" in p and f"FS={SIGMA_ADM * inertia / (100000*200*c):.12g}" in p for p in captured["doc_paragraphs"])
    assert captured["media_count"] > 0
    assert panel.longitudinal_result() is not previous
    assert panel.longitudinal_result().to_dict() == exported


@pytest.mark.parametrize("three,field,value", [
    (False, "x_a", 500.), (False, "x_b", 7500.), (False, "L", 9000.),
    (True, "x_k", 500.), (True, "x_t", 7500.), (True, "offset", 3000.),
    (False, "mode", 1),
])
def test_shared_geometry_signals_withdraw_and_publish(ui, three, field, value):
    _, window = ui
    tab, panel = configure(window)
    tab.x_k.setValue(0.)
    # Three-support UI requires x_t <= L-500 by its existing default range.
    tab.x_t.setValue(7000.)
    tab.offset.setValue(3500.)
    tab.mode.setCurrentIndex(int(three))
    tab.recompute_now()
    previous = panel.longitudinal_result()
    assert previous is not None, tab.note_label.text()
    control = getattr(tab, field)
    if field == "mode":
        control.setCurrentIndex(value)
    else:
        control.setValue(value)
    assert panel.longitudinal_result() is None
    assert panel._longitudinal_context is None
    assert tab.current_plot_state() is None
    tab._timer.timeout.emit()  # Real debounce connection, without a manual draw.
    current = panel.longitudinal_result()
    assert current is not None and current is not previous
    assert tab.current_plot_state() is not None, tab.note_label.text()
    assert current.domain_mm == (0., tab.L.value())
    if field == "L":
        assert not current.complete  # New domain exceeds defined sections.
        assert current.status == "Verificación longitudinal incompleta"
    else:
        assert current.complete, current.diagnostics


def test_consecutive_edits_coalesce_and_old_draw_cannot_republish(ui, monkeypatch):
    from semi_beam.ui import reactions_tab as reactions
    from semi_beam.ui import section_check_panel as sections
    _, window = ui
    tab, panel = configure(window)
    solves, envelopes = [], []
    original_solve = reactions.solve_reactions_2support
    original_envelope = sections.evaluate_longitudinal
    def solve(*args, **kwargs):
        solves.append(1)
        return original_solve(*args, **kwargs)
    def envelope(*args, **kwargs):
        envelopes.append(1)
        return original_envelope(*args, **kwargs)
    monkeypatch.setattr(reactions, "solve_reactions_2support", solve)
    monkeypatch.setattr(sections, "evaluate_longitudinal", envelope)
    for text in ("100000", "1e3", "2000", "3000"):
        tab.tbl.item(0, tab.COL_MAG).setText(text)
        window._plot_reactions_tab(tab)  # A draw queued for a prior input revision.
        panel.refresh_results_from_context()
        assert panel.longitudinal_result() is None
        assert "pendiente de cálculo" in panel.lbl_longitudinal.text()
    assert not solves and not envelopes
    tab._timer.timeout.emit()
    assert len(solves) == len(envelopes) == 1
    current = panel.longitudinal_result()
    inertia, c = rectangular_reference(450.)
    assert current.critical.fs == pytest.approx(SIGMA_ADM * inertia / (3000*200*c), rel=1e-13)
    window._plot_reactions_tab(tab)
    panel.refresh_results_from_context()
    assert panel.longitudinal_result() is current
    assert len(solves) == len(envelopes) == 1


def test_late_search_signal_does_not_restore_inputs_or_longitudinal_result(ui, monkeypatch):
    from semi_beam.ui.reactions_tab import _SearchWorker
    _, window = ui
    tab, panel = configure(window)
    # Keep the real worker/solver and signal connections; deliver it after edits
    # deterministically, without launching a racing OS thread or inventing data.
    monkeypatch.setattr(_SearchWorker, "start", lambda self: None)
    tab._start_search(maximize_margin=False)
    worker = tab._search_worker
    assert worker is not None
    tab.tbl.item(0, tab.COL_MAG).setText("100000")
    tab._timer.timeout.emit()
    current = panel.longitudinal_result()
    assert current.status == "No cumple longitudinalmente"
    delivered = []
    worker.finished_ok.connect(delivered.append)
    worker.run()
    assert len(delivered) == 1
    assert tab.tbl.item(0, tab.COL_MAG).text() == "100000"
    assert panel.longitudinal_result() is current
    assert "descartado" in tab.lbl_progress.text()
    worker.finished.emit()
    assert tab._search_worker is None
