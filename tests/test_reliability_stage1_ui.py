"""UI paths for F03/F05/F06/F07/F09; dialogs automated, real Qt signals retained."""
from pathlib import Path

import numpy as np
import pytest
from docx import Document
from PySide6.QtCore import QCoreApplication, QEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog

from semi_beam.domain.beam import Beam
from semi_beam.domain.cases import BeamCase
from semi_beam.domain.loads import PointForce
from semi_beam.domain.supports import FixedSupport, TandemSupport
from semi_beam.engine.optimizer_loads import OptimizerConfig, _evaluate_config
import semi_beam.ui.main_window as mw


@pytest.fixture
def ui(monkeypatch):
    app = QApplication.instance() or QApplication([])
    window = mw.FBDApp()
    # Unexpected production errors must fail even in strict-xfail tests.
    def unexpected(*args):
        raise RuntimeError("Unexpected UI dialog: " + str(args[-1]))
    monkeypatch.setattr(mw.QMessageBox, "warning", unexpected)
    monkeypatch.setattr(mw.QMessageBox, "critical", unexpected)
    monkeypatch.setattr(mw.QMessageBox, "information", lambda *args: None)
    yield app, window
    for timer in window.findChildren(mw.QTimer):
        timer.stop()
    window.close()
    window.deleteLater()
    # No QApplication.exec() runs in these tests. processEvents alone does not
    # deliver DeferredDelete; accumulated windows/private export panels can
    # otherwise consume the next test's timer window during their destruction.
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    app.processEvents()


def prepare_semi(window, *, real=False, directional=False, xk=1500):
    tab = window.tab_semi
    window.tabs.setCurrentWidget(tab)
    tab.cmb_semi_tipo.setCurrentText("Escalado")
    tab.cmb_config.setCurrentIndex(3 if directional else 0)
    tab._apply_config_defaults()
    tab.Lc.setValue(12000)
    tab.x_front_or_kp.setValue(xk)
    tab.R_front_or_kp.setValue(15000)
    tab.Rt.setValue(15800)
    if directional:
        tab.Rd.setValue(9200)
        tab.dir_offset.setValue(3075)
    tab.cmb_load_mode.setCurrentText("Cargas reales" if real else "Carga distribuida equivalente")
    tab._add_load_row(load_type="Puntual")
    tab.tbl.item(0, tab.COL_MAG).setText("5000")
    tab.tbl.item(0, tab.COL_POS).setText("3000")
    panel = tab.section_panel
    for row, x in enumerate((0, 12000)):
        panel.tbl.item(row, panel.COL_X).setText(str(x))
        panel.tbl.item(row, panel.COL_HWEB).setText("450")
    assert tab._validate_required_inputs() == []
    return tab


def test_bitren_rp2_is_load_not_deflection_support(ui):
    _, window = ui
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
    cache = tab.get_cache()
    assert cache is not None
    rt = next(p for p in cache.points if p.label == "Rt")
    rp2 = next(p for p in cache.points if p.label == "Rp2")
    assert rp2.value_user == 13200
    assert rt.x_mm == pytest.approx(10718.46846846847, rel=1e-12, abs=1e-7)
    assert cache.deflection_supports == pytest.approx((1500, rt.x_mm), rel=1e-12, abs=1e-7), cache.deflection_supports


@pytest.mark.parametrize("xk", [
    1500,
    5000,
], ids=["directional_inside", "directional_before_kingpin"])
def test_lifted_directional_does_not_constrain_elastic_deflection(ui, xk):
    _, window = ui
    tab = prepare_semi(window, directional=True, xk=xk)
    # No manual load, to isolate the automatic equivalent and lift branches.
    tab.tbl.setRowCount(0)
    tab.chk_axis_lift.setChecked(True)
    window._solve_for_tab(tab)
    cache = tab.get_cache()
    assert cache is not None
    assert not any(p.label == "Rd" for p in cache.points)
    rt = next(p for p in cache.points if p.label == "Rt")
    lifted = next(p for p in cache.points if p.label == "P_levante_direccional")
    actual, _ = window._compute_deflection_result(
        diag=tab.get_diag(), beam_L_mm=12000, supports=cache.deflection_supports,
        params=tab.deflection_params(), section_panel=tab.section_panel)
    v_at_removed = np.interp(lifted.x_mm, actual.x_mm, actual.v_load_mm)
    assert cache.deflection_supports == pytest.approx((xk, rt.x_mm), rel=1e-12, abs=1e-7), (cache.deflection_supports, lifted.x_mm)
    assert abs(v_at_removed) > 1e-4  # Removed constraint is not imposed; not an acceptance limit.


def test_negative_reaction_candidate_characterization_not_contact_acceptance(ui):
    _, window = ui
    tab = prepare_semi(window, real=True, xk=0)
    tab.R_front_or_kp.setValue(200)
    tab.Rt.setValue(200)
    case = BeamCase(Beam(1500), [PointForce("P1", 1200, 100)], [], [],
                    FixedSupport("Rp1", 0, 200), TandemSupport("Rt", 200))
    candidate = window._evaluate_real_load_candidate(tab=tab, case=case, beam_L_mm=1500, x_t=1000)
    assert candidate.reaction_result.reacciones == pytest.approx({"R_A": -20, "R_B": 120})
    # F07: preserve statics but reject the downward force in the design model.
    assert candidate.feasible is False
    assert candidate.admissibility.incompatible
    assert candidate.max_usage_pct == pytest.approx(60)
    config = OptimizerConfig(L_mm=1500, support_mode="2", x_a_mm=0, x_b_mm=1000,
                             support_limits={"R_A": 200, "R_B": 200}, loads=case.point_forces)
    other = _evaluate_config(config, config.loads, None, None)
    assert other.feasible is False
    assert other.admissibility.incompatible
    assert other.min_margin == pytest.approx(.4)
    assert other.reactions.reacciones["R_A"] == pytest.approx(-20)
    assert any("negativa" in note for note in other.reactions.notes)


def test_table_delegate_scientific_paste_is_retained_and_rejected(ui):
    _, window = ui
    tab = prepare_semi(window)
    index = tab.tbl.model().index(0, tab.COL_MAG)
    delegate = tab.tbl.itemDelegateForColumn(tab.COL_MAG)
    editor = delegate.createEditor(tab.tbl, None, index)
    try:
        editor.setText("1e3")
        editor.textEdited.emit("1e3")  # Same signal normalization used for typing/pasting.
        delegate.setModelData(editor, tab.tbl.model(), index)
        text = tab.tbl.item(0, tab.COL_MAG).text()
        assert text == "1e3"
        points, _, _, errors = tab._build_loads_from_table()
        assert not points
        assert errors and "fila 1" in errors[0]
    finally:
        editor.deleteLater()


def export_capture(window, tab, monkeypatch, tmp_path, *, during_save=None, during_header=None, invoke=None):
    """Run the real export handler and DOCX service; automate only dialogs/IO scale."""
    destination = tmp_path / "reliability.docx"
    def save_dialog(*args):
        if during_save is not None:
            during_save()
        return str(destination), ""
    monkeypatch.setattr(mw.QFileDialog, "getSaveFileName", save_dialog)
    class Header:
        def __init__(self, *args, **kwargs):
            pass
        def exec(self):
            if during_header is not None:
                during_header()
            return QDialog.DialogCode.Accepted
        def values_dict(self):
            return {"revision": "QA"}
    monkeypatch.setattr(mw, "MemoriaHeaderDialog", Header)
    captured = {"snapshots": {}}
    original_snapshot = window._save_axis_snapshot
    def snapshot(axis, path, **kwargs):
        captured["snapshots"][Path(path).name] = [
            (np.asarray(line.get_xdata(), dtype=float).copy(),
             np.asarray(line.get_ydata(), dtype=float).copy())
            for line in axis.lines if len(line.get_xdata()) > 10]
        original_snapshot(axis, path, dpi=60)  # Resolution only; same artists/data.
    monkeypatch.setattr(window, "_save_axis_snapshot", snapshot)
    original_export = mw.export_memoria_docx
    def export(path, **kwargs):
        captured.update(kwargs)
        original_export(path, **kwargs)
    monkeypatch.setattr(mw, "export_memoria_docx", export)
    (invoke or window._export_memoria_docx)()
    assert destination.is_file()
    doc = Document(destination)
    captured["doc_rows"] = [tuple(cell.text for cell in row.cells) for table in doc.tables for row in table.rows]
    captured["doc_paragraphs"] = [p.text for p in doc.paragraphs]
    captured["media_count"] = len(doc.inline_shapes)
    return captured


def expected_moment_from_export(captured, *, load=5000, real=False):
    # Independent statics at x=3000 in the current working geometry.
    xt = captured["resultados"].x_t_mm
    if real:
        # Conditional on the chosen geometry: this checks export coherence,
        # not the optimality of the production search.
        reaction = load*(xt-3000)/(xt-1500)
        q = 0
    else:
        q = (15000+15800-load)/12000
        rt = (q*12000*4500 + load*1500)/(xt-1500)
        reaction = q*12000 + load - rt
    return reaction*(3000-1500) - q*3000**2/2


@pytest.mark.parametrize("edit,settle", [
    ("load", True),
    ("mode", True),
    ("section", False),
    ("section", True),
], ids=["load_settled", "mode_settled", "section_immediate", "section_settled"])
def test_export_after_edit_uses_one_calculation_state(ui, monkeypatch, tmp_path, edit, settle):
    _, window = ui
    tab = prepare_semi(window)
    QTest.qWait(300)
    window._solve_for_tab(tab)
    QTest.qWait(300)
    if edit == "load":
        tab.tbl.item(0, tab.COL_MAG).setText("8000")
    elif edit == "mode":
        tab.cmb_load_mode.setCurrentText("Cargas reales")
    else:
        for row in (0, 1):
            tab.section_panel.tbl.item(row, tab.section_panel.COL_HWEB).setText("300")
    if settle:
        QTest.qWait(350)  # Let production debounce timers and Qt events run.
    captured = export_capture(window, tab, monkeypatch, tmp_path)
    assert captured["media_count"] > 0
    if edit != "section":
        curves = captured["snapshots"]["M.jpg"]
        assert curves
        xs, ys = max(curves, key=lambda curve: len(curve[0]))
        actual_m = np.interp(3000, xs, ys)
        expected_m = expected_moment_from_export(captured, load=8000 if edit == "load" else 5000,
                                                  real=edit == "mode")
        # Plot sampled at 80/segment; interpolation error budget for quadratic q.
        assert actual_m == pytest.approx(expected_m, rel=2e-3, abs=10), (actual_m, expected_m)
    else:
        curves = captured["snapshots"]["Deflection.jpg"]
        assert curves
        # Single demand unchanged; new inertia by independent outer-minus-void.
        h, tf, width, tw = 300., 12.7, 127., 6.35
        total_h = h+2*tf
        inertia = 2*(width*total_h**3-(width-tw)*h**3)/12
        q = (15000+15800-5000)/12000
        xt = (q*12000**2/2+5000*3000-15000*1500)/15800
        # Exact double integration with Macaulay brackets; v''=M/(EI).
        def primitive(x):
            x = np.asarray(x)
            return (15000*np.maximum(x-1500, 0)**3/6
                    +15800*np.maximum(x-xt, 0)**3/6
                    -5000*np.maximum(x-3000, 0)**3/6-q*x**4/24)/(21000*inertia)
        slope = (primitive(xt)-primitive(1500))/(xt-1500)
        def elastic(x):
            return primitive(x)-primitive(1500)-slope*(x-1500)
        xs, ys = max(curves, key=lambda curve: len(curve[0]))
        expected_y = 30*np.sin(np.pi*xs/12000)+elastic(xs)
        # 600-point product integration; tolerate 0.02 mm, independently
        # bounded by grid size and curvature, not by the stale-image mismatch.
        np.testing.assert_allclose(ys, expected_y, rtol=0, atol=.02)


def test_real_load_docx_distinguishes_capacity_and_absent_equivalent_load(ui, monkeypatch, tmp_path):
    _, window = ui
    tab = prepare_semi(window, real=True)
    QTest.qWait(300)
    window._solve_for_tab(tab)
    captured = export_capture(window, tab, monkeypatch, tmp_path)
    # The former precondition checked a misnamed weight payload. The input is
    # now explicitly a capacity; it must remain 15800 kg, without a weight alias.
    assert ("Rt", "15800 kg") in captured["caso"].capacidades
    assert "peso_eje1_kg" not in captured["extras"]
    assert captured["resultados"].q_user_kgmm is None
    rows = captured["doc_rows"]
    wrong = [row for row in rows if row and
             (row[0] == "Carga distribuida resuelta q" or row[0] == "Peso 1º eje completo")]
    assert not wrong, wrong
    assert ("Capacidad admisible Rt", "15800 kg") in rows
    assert any(row[0] == "Carga distribuida equivalente automática q" and "No aplicada" in row[1] for row in rows)


# Explicit UI configuration inventory, independent of the implementation lists.
# (unit, subtype, combo index, label prefix, directional, lift available)
CONFIGURATIONS = [
    ("acoplado", "", 0, "2 ejes", False, True),
    ("acoplado", "", 1, "3 ejes", False, True),
    ("acoplado", "", 2, "4 ejes conv", False, False),
    ("acoplado", "", 3, "4 ejes neum", False, False),
    ("semi", "Escalado", 0, "2 ejes", False, True),
    ("semi", "Escalado", 1, "3 ejes conv", False, True),
    ("semi", "Escalado", 2, "3 ejes neum", False, True),
    ("semi", "Escalado", 3, "1 + 2 ejes", True, True),
    ("semi", "Escalado", 4, "1 + 1 + 1 ejes", True, True),
    ("semi", "Escalado", 5, "1 + 3 ejes", True, True),
    ("semi", "Estándar", 0, "1 eje", False, False),
    ("semi", "Estándar", 1, "2 ejes", False, True),
    ("semi", "Estándar", 2, "3 ejes conv", False, True),
    ("semi", "Estándar", 3, "3 ejes neum", False, True),
    ("semi", "Estándar", 4, "1 + 2 ejes", True, True),
    ("semi", "Estándar", 5, "1 + 1 + 1 ejes", True, True),
    ("bitren", "", 0, "3 ejes", False, True),
]
ROUTES = [
    pytest.param(config, real, lift,
                 id=f"{config[0]}-{config[1]}-{config[2]}-{'real' if real else 'eq'}-lift{int(lift)}")
    for config in CONFIGURATIONS for real in (False, True)
    for lift in ((False, True) if config[5] else (False,))
]


@pytest.mark.parametrize("config,real,lift", ROUTES)
def test_all_unit_routes_select_solver_and_balance(ui, monkeypatch, config, real, lift):
    """UI -> parser -> solver -> cache. Rendering deliberately outside this test."""
    _, window = ui
    unit, subtype, index, prefix, directional, can_lift = config
    tab = getattr(window, "tab_"+unit)
    window.tabs.setCurrentWidget(tab)
    if subtype:
        tab.cmb_semi_tipo.setCurrentText(subtype)
    expected_count = 4 if unit == "acoplado" else 6 if unit == "semi" else 1
    assert tab.cmb_config.count() == expected_count
    tab.cmb_config.setCurrentIndex(index)
    tab._apply_config_defaults()
    assert tab.cmb_config.currentText().startswith(prefix)
    assert tab._config_uses_directional() == directional
    assert tab.chk_axis_lift.isEnabled() == can_lift
    tab.Lc.setValue(12000)
    tab.x_front_or_kp.setValue(1500)
    if unit == "bitren":
        tab.Rp2.setValue(5000)
        tab.x_rp2_rel.setValue(1000)
    tab.cmb_load_mode.setCurrentText("Cargas reales" if real else "Carga distribuida equivalente")
    tab.chk_axis_lift.setChecked(lift)
    tab._add_load_row(load_type="Puntual")
    tab.tbl.item(0, tab.COL_MAG).setText("1000")
    tab.tbl.item(0, tab.COL_POS).setText("3000")
    tab._add_load_row(load_type="Distribuida")
    tab.tbl.item(1, tab.COL_MAG).setText("2000")
    tab.tbl.item(1, tab.COL_POS).setText("6000")
    tab.tbl.item(1, tab.COL_LEN).setText("2000")
    assert tab._validate_required_inputs() == []
    calls = {"eq": 0, "r2": 0, "r3": 0}
    for name, key in (("solve_equilibrium", "eq"), ("solve_reactions_2support", "r2"),
                      ("solve_reactions_3support", "r3")):
        original = getattr(mw, name)
        def spy(*args, _key=key, _original=original, **kwargs):
            calls[_key] += 1
            return _original(*args, **kwargs)
        monkeypatch.setattr(mw, name, spy)
    monkeypatch.setattr(window, "_plot_triplet", lambda *args, **kwargs: None)
    window._solve_for_tab(tab)
    cache = tab.get_cache()
    assert cache is not None and tab.view_mode() == "solved"
    if real:
        assert calls["eq"] == 0
        expected = "r3" if directional and not lift else "r2"
        assert calls[expected] > 0
        assert calls["r2" if expected == "r3" else "r3"] == 0
        assert len(cache.dists) == 1  # User distribution only.
    else:
        assert calls == {"eq": 1, "r2": int(lift), "r3": 0}
        assert len(cache.dists) == 2  # User distribution plus automatic q.
    assert any(p.label == "Rd" for p in cache.points) == (directional and not lift)
    assert sum(p.label.startswith("P_levante") for p in cache.points) == int(lift)
    expected_labels = ["Rp1", "Rd", "Rt"] if directional and not lift else ["Rp1", "Rt"]
    assert [label for label, _ in cache.active_supports] == expected_labels
    solved_positions = {p.label: p.x_mm for p in cache.points}
    assert dict(cache.active_supports) == pytest.approx(
        {label: solved_positions[label] for label in expected_labels}, abs=1e-7)
    assert cache.deflection_supports == pytest.approx(
        (1500, solved_positions["Rt"]), rel=1e-12, abs=1e-7)
    # Independent statics, recomputed from returned actions, not stored residuals.
    signed = [(p.x_mm, p.value_user if p.label in {"Rp1", "Rt", "Rd"} else -p.value_user)
              for p in cache.points]
    force = sum(value for _, value in signed) - sum(d.q_user*d.Lq_mm for d in cache.dists)
    moment = sum(x*value for x, value in signed) - sum(
        d.q_user*d.Lq_mm*(d.x0_mm+d.Lq_mm/2) for d in cache.dists)
    assert force == pytest.approx(0, abs=1e-7)
    assert moment == pytest.approx(0, abs=1e-3)
