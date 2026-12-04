"""F15 consumer: infeasibility stays visible; observed cancellation is not applied."""
import pytest

from semi_beam.ui.reactions_tab import _SearchWorker
from test_reliability_stage1_ui import ui


def prepare_search(window):
    tab = window.tab_reactions
    window.tabs.setCurrentWidget(tab)
    tab.import_state({
        "mode_index": 0, "L": 1000., "x_a": 0., "x_b": 1000.,
        "limit_ra": 40., "limit_rb": 30.,
        "loads": [{"type": "Puntual", "magnitude": "100", "position": "0", "length": ""}],
    })
    assert tab.current_plot_state() is not None
    return tab


@pytest.mark.parametrize("maximize", [False, True])
def test_worker_applies_better_candidate_without_claiming_feasibility(ui, maximize):
    _, window = ui
    tab = prepare_search(window)
    worker = _SearchWorker(tab._build_optimizer_config(), maximize_margin=maximize)
    successes, failures = [], []
    worker.finished_ok.connect(successes.append)
    worker.finished_ok.connect(tab._on_search_finished)
    worker.failed.connect(failures.append)
    # Execute the worker body synchronously to verify its signals and consumer
    # deterministically; no timing assumptions about Qt thread scheduling.
    worker.run()
    assert not failures and len(successes) == 1
    assert not successes[0].feasible
    assert float(tab.tbl.item(0, tab.COL_POS).text()) == 430
    assert tab._last_result.reacciones == pytest.approx({"R_A": 57., "R_B": 43.}, rel=0, abs=1e-10)
    assert "No se encontró una configuración factible" in tab.note_label.text()
    assert "cumple los límites" not in tab.note_label.text()


def test_worker_observed_cancellation_does_not_apply_partial_result(ui):
    _, window = ui
    tab = prepare_search(window)
    state = tab.current_plot_state()
    worker = _SearchWorker(tab._build_optimizer_config(), maximize_margin=True)
    successes, failures = [], []
    worker.progress.connect(lambda *args: worker.cancel())
    worker.finished_ok.connect(successes.append)
    worker.finished_ok.connect(tab._on_search_finished)
    worker.failed.connect(failures.append)
    worker.failed.connect(tab._on_search_failed)
    worker.run()
    assert not successes and len(failures) == 1
    assert "cancelada" in failures[0]
    assert tab.current_plot_state() is state
    assert tab.tbl.item(0, tab.COL_POS).text() == "0"
    assert "Búsqueda detenida" in tab.lbl_progress.text()
