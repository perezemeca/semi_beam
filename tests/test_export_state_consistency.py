"""F05/F06: actual DOCX content and explicit renderer inputs, independent of UI redraw."""
from dataclasses import asdict
from pathlib import Path
import zipfile

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication, QLineEdit
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest

import semi_beam.ui.main_window as mw
import semi_beam.services.memoria_calculo_docx as service
from semi_beam.services.deflection_scope import DeflectionUnavailable
from test_reliability_stage1_ui import ui, export_capture, prepare_semi, expected_moment_from_export


def observe_solution(window, monkeypatch):
    """Spy on real renderer/provider inputs; no substitute calculations."""
    seen = {"renderers": {}}
    original = window._save_memoria_diagrams
    def diagrams(tmpdir, cache, diag, deflection):
        seen.update(cache=cache, diag=diag, deflection=deflection)
        return original(tmpdir, cache, diag, deflection)
    monkeypatch.setattr(window, "_save_memoria_diagrams", diagrams)
    for name in ("render_fbd", "render_shear", "render_moment", "render_deflection"):
        renderer = getattr(mw, name)
        def render(ax, data, *args, _name=name, _renderer=renderer, **kwargs):
            if ax.figure is not window.fig:
                seen["renderers"][_name] = data
            return _renderer(ax, data, *args, **kwargs)
        monkeypatch.setattr(mw, name, render)
    return seen


def assert_solution_is_exported(captured, seen, destination):
    cache, diag = seen["cache"], seen["diag"]
    rendered = seen["renderers"]
    assert rendered["render_shear"] is diag
    assert rendered["render_moment"] is diag
    fbd = rendered["render_fbd"]
    assert fbd.beam == cache.beam_plot
    assert [(p.label, p.x_mm, p.value_user) for p in fbd.point_forces] == [
        (p.label, p.x_mm, p.value_user) for p in cache.points]
    assert [(d.label, d.x1_mm, d.x2_mm, d.q_user) for d in fbd.dist_loads] == [
        (d.label, d.x0_mm, d.x0_mm+d.Lq_mm, d.q_user) for d in cache.dists]
    if seen["deflection"] is not None:
        result = seen["deflection"][0]
        if isinstance(result, DeflectionUnavailable):
            # F03 restriction: a diagnostic is deliberately not a rendered
            # field. Preserve the F06 snapshot assertions for either outcome.
            assert "render_deflection" not in rendered
            assert not captured["imagenes"]["deflection"]
            assert captured["resultados"].vmin_mm is None
            assert captured["resultados"].deflection_ok is None
            assert captured["verification"]["deflection_context"] == result.context()
            assert any(result.message in p for p in captured["doc_paragraphs"])
            assert not any("Conclusión parcial por flecha" in p for p in captured["doc_paragraphs"])
        else:
            assert rendered["render_deflection"] is result
            assert captured["resultados"].vmin_mm == result.vmin_mm
            assert captured["verification"]["deflection_context"]["vmin_mm"] == result.vmin_mm
    for card in captured["verification"]["cards"]:
        if card.get("moment_kgcm") is not None:
            x = float(card["x_mm"])
            assert card["moment_kgcm"] == pytest.approx(diag.eval_M(x)/10, rel=1e-12, abs=1e-8)
            assert card["shear"]["V_kg"] == pytest.approx(diag.eval_V(x), rel=1e-12, abs=1e-8)
    # Inspect the actual package and captions, not only service arguments.
    with zipfile.ZipFile(destination) as archive:
        assert len([n for n in archive.namelist() if n.startswith("word/media/")]) >= 3
    for title in ("Diagrama de cuerpo libre", "Diagrama de corte V(x)", "Diagrama de momento M(x)"):
        assert title in captured["doc_paragraphs"]


@pytest.mark.parametrize("real", [False, True])
def test_export_from_inputs_renders_current_solution_and_numeric_verifications(ui, monkeypatch, tmp_path, real):
    _, window = ui
    tab = prepare_semi(window, real=real)
    # A nonzero demand station checks that section verification sees this M/V.
    tab.section_panel.tbl.item(0, tab.section_panel.COL_X).setText("3000")
    assert tab.view_mode() == "inputs"
    assert tab.get_cache() is None
    seen = observe_solution(window, monkeypatch)
    captured = export_capture(window, tab, monkeypatch, tmp_path)
    assert_solution_is_exported(captured, seen, tmp_path / "reliability.docx")
    expected = expected_moment_from_export(captured, real=real)
    assert seen["diag"].eval_M(3000) == pytest.approx(expected, rel=1e-12, abs=1e-8)
    rows = captured["doc_rows"]
    assert ("Momento actuante M", service._fmt_num(expected/10, 2)+" kg·cm") in rows
    assert all("Peso" not in row[0] for row in rows if row)
    if real:
        assert ("Capacidad admisible Rt", "15800 kg") in rows
        assert all("calculada" in text for _, text in captured["caso"].apoyos)
        assert captured["resultados"].q_user_kgmm is None
    else:
        assert ("Reacción prescrita Rt", "15800 kg") in rows
        assert all("prescrita" in text for _, text in captured["caso"].apoyos)
        assert captured["resultados"].q_user_kgmm == pytest.approx(2.15)


@pytest.mark.parametrize("phase", ["save", "header"])
def test_dialog_events_cannot_mix_later_study_inputs_into_snapshot(ui, monkeypatch, tmp_path, phase):
    _, window = ui
    tab = prepare_semi(window)
    seen = observe_solution(window, monkeypatch)
    def later_edit():
        tab.tbl.item(0, tab.COL_MAG).setText("8000")
        tab.cmb_load_mode.setCurrentText("Cargas reales")
        tab.Rt.setValue(9000)
        tab.section_panel.tbl.item(0, tab.section_panel.COL_HWEB).setText("300")
        window.tabs.setCurrentWidget(window.tab_acoplado)
    captured = export_capture(window, tab, monkeypatch, tmp_path, **{"during_"+phase: later_edit})
    assert captured["caso"].modo_carga == "Carga distribuida equivalente"
    assert ("Rt", "15800 kg") in captured["caso"].reacciones_impuestas
    assert next(p.value_user for p in seen["cache"].points if p.label.startswith("P")) == 5000
    assert captured["verification"]["cards"][0]["h_web_mm"] == 450
    assert seen["diag"].eval_M(3000) == pytest.approx(expected_moment_from_export(captured), rel=1e-12)
    assert_solution_is_exported(captured, seen, tmp_path / "reliability.docx")


def test_active_tab_study_is_exported_after_switch(ui, monkeypatch, tmp_path):
    _, window = ui
    semi = prepare_semi(window)
    window._solve_for_tab(semi)
    tab = window.tab_acoplado
    tab.Lc.setValue(9000)
    tab.x_front_or_kp.setValue(1000)
    tab.R_front_or_kp.setValue(8000)
    tab.Rt.setValue(12000)
    tab._add_load_row(load_type="Puntual")
    tab.tbl.item(0, tab.COL_MAG).setText("2000")
    tab.tbl.item(0, tab.COL_POS).setText("2500")
    window.tabs.setCurrentWidget(tab)
    seen = observe_solution(window, monkeypatch)
    captured = export_capture(window, tab, monkeypatch, tmp_path)
    assert captured["caso"].unidad == tab.title
    assert captured["caso"].L_carrozable_mm == 9000
    assert captured["resultados"].q_user_kgmm == pytest.approx(2.0)
    assert seen["cache"].deflection_supports[0] == 1000
    assert next(p.value_user for p in seen["cache"].points if p.label.startswith("P")) == 2000
    assert_solution_is_exported(captured, seen, tmp_path / "reliability.docx")


@pytest.mark.parametrize("route,field", [("unit", "load"), ("unit", "section"), ("unit", "geometry"), ("reactions", "load")])
def test_invalid_input_blocks_export_before_destination_and_preserves_old_file(ui, monkeypatch, tmp_path, route, field):
    _, window = ui
    tab = prepare_semi(window)
    window._solve_for_tab(tab)
    if route == "reactions":
        tab = window.tab_reactions
        window.tabs.setCurrentWidget(tab)
        tab._add_load_row(load_type="Puntual")
        tab.tbl.item(0, tab.COL_MAG).setText("1000")
        tab.tbl.item(0, tab.COL_POS).setText("3000")
        tab.recompute_now()
    if field == "load":
        tab.tbl.item(0, tab.COL_MAG).setText("1e3")
    elif field == "section":
        tab.section_panel.tbl.item(0, tab.section_panel.COL_HWEB).setText("12..5")
    else:
        tab.Lc.lineEdit().setText("1e3")
    destination = tmp_path / "previous.docx"
    destination.write_bytes(b"previous report must remain untouched")
    messages = []
    monkeypatch.setattr(mw.QMessageBox, "warning", lambda *args: messages.append(args[-1]))
    def forbidden(*args, **kwargs):
        pytest.fail("Invalid input reached export/file dialog")
    monkeypatch.setattr(mw.QFileDialog, "getSaveFileName", forbidden)
    monkeypatch.setattr(mw, "export_memoria_docx", forbidden)
    window._export_memoria_docx()
    assert messages and ("fila" in messages[0].lower() or "largo" in messages[0].lower())
    assert destination.read_bytes() == b"previous report must remain untouched"
    assert list(tmp_path.iterdir()) == [destination]


@pytest.mark.parametrize("text", ["8000", "1e3"])
@pytest.mark.parametrize("trigger", ["direct", "click"])
def test_export_commits_focused_load_editor_then_validates(ui, monkeypatch, tmp_path, text, trigger):
    app, window = ui
    tab = prepare_semi(window)
    window.show()
    app.processEvents()  # Only establish focus for the actual editor.
    tab.tbl.editItem(tab.tbl.item(0, tab.COL_MAG))
    editor = QApplication.focusWidget()
    assert isinstance(editor, QLineEdit)
    editor.setText(text)
    invoke = window._export_memoria_docx if trigger == "direct" else lambda: QTest.mouseClick(window.btn_export_memoria_docx, Qt.LeftButton)
    if text == "8000":
        captured = export_capture(window, tab, monkeypatch, tmp_path, invoke=invoke)
        assert captured["resultados"].q_user_kgmm == pytest.approx(1.9)
        assert any("8000 kg" in value for _, value in captured["caso"].cargas)
    else:
        messages = []
        monkeypatch.setattr(mw.QMessageBox, "warning", lambda *args: messages.append(args[-1]))
        monkeypatch.setattr(mw.QFileDialog, "getSaveFileName", lambda *args: pytest.fail("invalid editor exported"))
        invoke()
        assert messages and "fila 1" in messages[0]
    assert tab.tbl.item(0, tab.COL_MAG).text() == text


def test_real_mode_manual_distribution_is_not_automatic_equivalent(ui, monkeypatch, tmp_path):
    _, window = ui
    tab = prepare_semi(window, real=True)
    tab._add_load_row(load_type="Distribuida")
    # UI asks for total force and center, not q and the left endpoint.
    tab.tbl.item(1, tab.COL_MAG).setText("1500")
    tab.tbl.item(1, tab.COL_POS).setText("3000")
    tab.tbl.item(1, tab.COL_LEN).setText("6000")
    captured = export_capture(window, tab, monkeypatch, tmp_path)
    assert captured["resultados"].q_user_kgmm is None
    # The descriptive load string retains the existing dot-decimal formatting.
    assert any("q=0.25 kg/mm" in row[1] and "L=6.000 mm" in row[1] for row in captured["doc_rows"] if len(row) == 2), captured["caso"].cargas


def test_repeated_export_has_equal_semantics_and_edit_changes_real_diagram_data(ui, monkeypatch, tmp_path):
    _, window = ui
    tab = prepare_semi(window)
    captures = []
    for index in range(3):
        if index == 2:
            tab.tbl.item(0, tab.COL_MAG).setText("8000")
        directory = tmp_path / str(index)
        directory.mkdir()
        with monkeypatch.context() as patch:
            captures.append(export_capture(window, tab, patch, directory))
    a, b, changed = captures
    for key in ("caso", "resultados", "seccion"):
        assert asdict(a[key]) == asdict(b[key])
    # Generation time can cross a minute; it is metadata, not study semantics.
    def semantic_rows(capture):
        return [row for row in capture["doc_rows"] if row[0] != "Fecha"]
    assert semantic_rows(a) == semantic_rows(b)
    assert a["doc_paragraphs"] == b["doc_paragraphs"]
    for capture in captures:
        xs, ys = max(capture["snapshots"]["M.jpg"], key=lambda curve: len(curve[0]))
        load = 8000 if capture is changed else 5000
        assert np.interp(3000, xs, ys) == pytest.approx(expected_moment_from_export(capture, load=load), rel=2e-3, abs=10)
    assert semantic_rows(a) != semantic_rows(changed)
    # Image differences supplement the numeric/renderer checks, never replace them.
    def media(directory):
        with zipfile.ZipFile(directory / "reliability.docx") as archive:
            return [archive.read(n) for n in archive.namelist() if n.startswith("word/media/")]
    assert media(tmp_path / "0") != media(tmp_path / "2")


@pytest.mark.parametrize("missing", ["height", "position"])
def test_export_without_optional_section_is_explicitly_not_evaluated(ui, monkeypatch, tmp_path, missing):
    _, window = ui
    tab = prepare_semi(window)
    for row in range(tab.section_panel.tbl.rowCount()):
        col = tab.section_panel.COL_HWEB if missing == "height" else tab.section_panel.COL_X
        tab.section_panel.tbl.item(row, col).setText("")
    captured = export_capture(window, tab, monkeypatch, tmp_path)
    if missing == "height":
        assert not captured["verification"]["cards"]
    assert captured["resultados"].vmin_mm is None
    text = "\n".join(captured["doc_paragraphs"])
    assert ("Verificación de sección no evaluada" if missing == "height" else "Flexión no evaluada") in text
    assert "No hay resultados de deformada" in text
    assert "CUMPLE" not in text
    assert "Deflection.jpg" not in captured["snapshots"]


def test_section_snapshot_preserves_optional_geometry_and_zero_length_without_persistence_defaults(ui, monkeypatch, tmp_path):
    _, window = ui
    tab = prepare_semi(window)
    panel = tab.section_panel
    panel.tbl.item(0, panel.COL_X).setText("3000")
    panel._web_count_widgets[0].setValue(2)
    panel.chk_chapon.setChecked(True)
    panel.n_chapon_length.setValue(0)
    before = panel.export_state()
    captured = export_capture(window, tab, monkeypatch, tmp_path)
    card = captured["verification"]["cards"][0]
    assert card["web_count"] == 2 and card["web_clear_gap_mm"] == 90.
    assert card["chapon_context_error"] is True
    assert card["chapon_length_mm"] is None
    assert card["ok"] is False
    assert "ERR CHAPÓN" in "\n".join(captured["doc_paragraphs"]) or any(
        "ERR CHAPÓN" in value for row in captured["doc_rows"] for value in row)
    assert panel.export_state() == before


def test_docx_write_failure_does_not_publish_partial_document(monkeypatch, tmp_path):
    from docx.document import Document as DocumentClass
    out = tmp_path / "existing.docx"
    out.write_bytes(b"previous complete document")
    def broken_save(self, path):
        Path(path).write_bytes(b"partial zip")
        raise OSError("disk failure simulated")
    monkeypatch.setattr(DocumentClass, "save", broken_save)
    with pytest.raises(OSError, match="disk failure"):
        service.export_memoria_docx(out, caso=service.MemoriaCaso("Test", 1000, 1000, "2 apoyos"))
    assert out.read_bytes() == b"previous complete document"
    assert list(tmp_path.iterdir()) == [out]


@pytest.mark.parametrize("mode", [0, 1])
def test_reactions_tab_exports_its_own_solution(ui, monkeypatch, tmp_path, mode):
    _, window = ui
    tab = window.tab_reactions
    window.tabs.setCurrentWidget(tab)
    tab.mode.setCurrentIndex(mode)
    tab.tbl.setRowCount(0)
    tab._add_load_row(load_type="Puntual")
    tab.tbl.item(0, tab.COL_MAG).setText("1000")
    tab.tbl.item(0, tab.COL_POS).setText("3000")
    tab.recompute_now()
    assert tab.current_plot_state() is not None
    tab.tbl.item(0, tab.COL_MAG).setText("2000")
    seen = observe_solution(window, monkeypatch)
    captured = export_capture(window, tab, monkeypatch, tmp_path)
    assert captured['media_count'] >= 3
    assert captured['resultados'].residual_Fy == pytest.approx(0, abs=1e-8)
    assert captured['resultados'].residual_M0 == pytest.approx(0, abs=1e-5)
    assert next(p.value_user for p in seen["cache"].points if p.label.startswith("P")) == 2000
    assert len(captured["caso"].apoyos) == (2 if mode == 0 else 3)
    assert captured["caso"].capacidades
    assert all("calculada" in value for _, value in captured["caso"].apoyos)
    assert_solution_is_exported(captured, seen, tmp_path / "reliability.docx")


@pytest.mark.parametrize("route", ["bitren", "lifted_directional"])
def test_export_uses_active_supports_from_new_solution_not_live_cache(ui, monkeypatch, tmp_path, route):
    _, window = ui
    if route == "bitren":
        tab = window.tab_bitren
        window.tabs.setCurrentWidget(tab)
        tab.Lc.setValue(10000)
        tab.x_front_or_kp.setValue(1500)
        tab.R_front_or_kp.setValue(14500)
        tab.Rt.setValue(22200)
        tab.Rp2.setValue(13200)
        tab.x_rp2_rel.setValue(1000)
        tab._add_load_row(load_type="Puntual")
        tab.tbl.item(0, tab.COL_MAG).setText("3000")
        tab.tbl.item(0, tab.COL_POS).setText("4000")
        window._solve_for_tab(tab)
        working_xt = tab.working_xt
        tab.Rp2.setValue(10000)  # New load at the existing working geometry.
    else:
        tab = prepare_semi(window, directional=True)
        window._solve_for_tab(tab)
        tab.chk_axis_lift.setChecked(True)
    seen = observe_solution(window, monkeypatch)
    captured = export_capture(window, tab, monkeypatch, tmp_path)
    cache = seen["cache"]
    assert tuple(name for name, _ in cache.active_supports) == ("Rp1", "Rt")
    assert cache.deflection_supports == (1500, captured["resultados"].x_t_mm)
    assert [name for name, _ in captured["caso"].apoyos] == ["Rp1", "Rt"]
    if route == "bitren":
        assert any(name == "Rp2" and "Carga transferida descendente" in value and "10000 kg" in value
                   for name, value in captured["caso"].cargas)
        assert all(name != "Rp2" for name, _ in captured["caso"].reacciones_impuestas)
        # Exact force/moment equilibrium of the equivalent model, independent of solver.
        q = (14500+22200-10000-3000)/10000
        assert captured["resultados"].x_t_mm == working_xt
        rt = (q*10000*3500+10000*9500+3000*2500)/(working_xt-1500)
        rp = q*10000+10000+3000-rt
        actual = {s.label: s.reaction_kg for s in captured["caso"].admissibility.supports}
        assert actual == pytest.approx({"Rp1": rp, "Rt": rt}, rel=1e-12)
    else:
        assert any(p.label == "P_levante_direccional" for p in cache.points)
        assert all("calculada" in value for _, value in captured["caso"].apoyos)
    assert_solution_is_exported(captured, seen, tmp_path / "reliability.docx")
