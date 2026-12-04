"""Independent statics and real Qt load/save/export paths for additive rows."""
from dataclasses import replace
from fractions import Fraction as F

import numpy as np
import pytest
from PySide6.QtCore import QCoreApplication, QEvent, QTimer

from semi_beam.domain.loads import DistUniform, PointForce
from semi_beam.engine.diagrams import build_V_M
from semi_beam.engine.optimizer_loads import OptimizerConfig, _evaluate_config, search_configuration
from semi_beam.engine.reactions import solve_reactions_2support, solve_reactions_3support
from semi_beam.services.study_storage import load_study_file
import semi_beam.ui.main_window as mw
from test_reliability_stage1_ui import export_capture, ui


CAPTURE = ((5000, 6150, 12300), (32000, 6150, 5853))
CASES = (
    ((6000, 3000, 6000), (12000, 7000, 6000)),  # partial
    CAPTURE,                                   # nested
    ((5000, 6150, 12300), (5000, 6150, 12300)),  # identical rows add twice
    ((6000, 3000, 6000), (12000, 9000, 6000)),  # touching endpoints
)


def loads_from_rows(rows):
    return [DistUniform(f"q{i+1}", center-length/2, length, force/length)
            for i, (force, center, length) in enumerate(rows)]


def disjoint_rows(rows):
    """Independent exact piecewise intensity, with no production normalization."""
    intervals = [(F(c)-F(length)/2, F(c)+F(length)/2, F(force)/F(length))
                 for force, c, length in rows]
    knots = sorted({x for a, b, _ in intervals for x in (a, b)})
    pieces = []
    for a, b in zip(knots, knots[1:]):
        q = sum(q for left, right, q in intervals if left <= (a+b)/2 <= right)
        if q:
            pieces.append((q*(b-a), (a+b)/2, b-a))
    return pieces


def diagram(loads, reactions, length=12300):
    return build_V_M(beam_L_mm=length, point_forces=[
        PointForce("RA", 0, reactions["R_A"]),
        PointForce("RB", length, reactions["R_B"])], dist_loads=loads, moments=[])


def capture_reference(x, automatic_q=F(0)):
    """Exact left-cut integrals on the three disjoint segments, in kgf/mm."""
    x = F(str(x))
    q_outer = F(5000, 12300) + automatic_q
    q_middle = q_outer + F(32000, 5853)
    support = F(18500) + automatic_q*6150
    shear, moment = support, support*x
    for a, b, q in ((F(0), F('3223.5'), q_outer),
                    (F('3223.5'), F('9076.5'), q_middle),
                    (F('9076.5'), F(12300), q_outer)):
        right = min(x, b)
        if right > a:
            shear -= q*(right-a)
            moment -= q*(right-a)*(x-(a+right)/2)
    if x >= 12300:
        shear += support
        moment += support*(x-12300)
    return float(shear), float(moment)


def assert_capture_diagram(diag, automatic_q=F(0)):
    # Both outside and inside the shared span, including the exact interfaces.
    for x in (0, 2000, 3223.5, 4000, 6150, 8000, 9076.5, 11000, 12300):
        v, m = capture_reference(x, automatic_q)
        assert diag.eval_V(x) == pytest.approx(v, abs=1e-8)
        assert diag.eval_M(x) == pytest.approx(m, abs=1e-6)


def enter_rows(tab, rows=CAPTURE):
    tab.tbl.setRowCount(0)
    for row, (force, center, length) in enumerate(rows):
        tab._add_load_row(load_type="Distribuida")
        for col, value in ((tab.COL_MAG, force), (tab.COL_POS, center), (tab.COL_LEN, length)):
            tab.tbl.item(row, col).setText(str(value))


def read_rows(tab):
    return [[tab.tbl.item(row, col).text() for col in (tab.COL_MAG, tab.COL_POS, tab.COL_LEN)]
            for row in range(tab.tbl.rowCount())]


def configure(window, route):
    tab = window.tab_reactions if route == "direct" else window.tab_semi
    window.tabs.setCurrentWidget(tab)
    if route == "direct":
        tab.mode.setCurrentIndex(0)
        tab.L.setValue(12300)
        tab.x_a.setValue(0)
        tab.x_b.setValue(12300)
    else:
        tab.cmb_semi_tipo.setCurrentText("Escalado")
        tab.cmb_config.setCurrentIndex(0)
        tab.Lc.setValue(12300)
        tab.x_front_or_kp.setValue(0)
        tab.R_front_or_kp.setValue(20000 if route == "equivalent" else 18500)
        tab.Rt.setValue(20000 if route == "equivalent" else 18500)
        tab.chk_axis_lift.setChecked(False)
        tab.cmb_load_mode.setCurrentText("Carga distribuida equivalente" if route == "equivalent" else "Cargas reales")
    panel = tab.section_panel
    for row, x in enumerate((0, 12300)):
        panel.tbl.item(row, panel.COL_X).setText(str(x))
        panel.tbl.item(row, panel.COL_HWEB).setText("450")
    enter_rows(tab)
    return tab


def test_capture_independent_two_support_statics_and_fields():
    loads = loads_from_rows(CAPTURE)
    assert sum(d.q_user*d.Lq_mm for d in loads) == pytest.approx(37000, abs=1e-10)
    assert sum(d.q_user*d.Lq_mm*(d.x0_mm+d.Lq_mm/2) for d in loads) == pytest.approx(227550000)
    assert sum(d.q_user for d in loads) == 5000/12300 + 32000/5853
    result = solve_reactions_2support(12300, (0, 12300), loads)
    assert result.reacciones == pytest.approx({"R_A": 18500, "R_B": 18500}, abs=1e-9)
    assert abs(result.Fy_total_residual) < 1e-9
    assert abs(result.M0_residual) < 1e-6
    diag = diagram(loads, result.reacciones)
    assert abs(diag.eval_M(6150)) == pytest.approx(82675500, abs=1e-6)
    assert_capture_diagram(diag)


@pytest.mark.parametrize("rows", CASES, ids=["partial", "nested", "identical", "touching"])
def test_overlaps_equal_independent_disjoint_representation(rows):
    loads = loads_from_rows(rows)
    pieces = loads_from_rows(disjoint_rows(rows))
    results = [solve_reactions_2support(12300, (0, 12300), case) for case in (loads, pieces)]
    assert results[0].reacciones == pytest.approx(results[1].reacciones, abs=1e-8)
    diagrams = [diagram(case, result.reacciones) for case, result in zip((loads, pieces), results)]
    for x in np.linspace(0, 12300, 151):
        assert diagrams[0].eval_V(x) == pytest.approx(diagrams[1].eval_V(x), abs=1e-8)
        assert diagrams[0].eval_M(x) == pytest.approx(diagrams[1].eval_M(x), abs=1e-6)
    # The compatibility calculation also integrates every overlapping contribution.
    three = [solve_reactions_3support(12300, 0, 6000, 10000, case) for case in (loads, pieces)]
    assert three[0].reacciones == pytest.approx(three[1].reacciones, abs=1e-7)


@pytest.mark.parametrize("direct", [False, True])
@pytest.mark.parametrize("rows", CASES, ids=["partial", "nested", "identical", "touching"])
def test_both_tables_keep_independent_overlapping_rows(ui, direct, rows):
    _, window = ui
    tab = window.tab_reactions if direct else window.tab_semi
    enter_rows(tab, rows)
    if direct:
        loads, errors, row_indices = tab._build_loads()
        assert row_indices == [0, 1]
    else:
        _, loads, _, errors = tab._build_loads_from_table()
    assert errors == []
    assert loads == loads_from_rows(rows)
    assert read_rows(tab) == [[str(v) for v in row] for row in rows]


@pytest.mark.parametrize("direct", [False, True])
@pytest.mark.parametrize("center,length", [(6150, 0), (6150, -1), (49, 100)])
def test_other_invalid_geometry_is_still_rejected(ui, direct, center, length):
    _, window = ui
    tab = window.tab_reactions if direct else window.tab_semi
    enter_rows(tab, (CAPTURE[0], (32000, center, length)))
    errors = tab._build_loads()[1] if direct else tab._build_loads_from_table()[-1]
    assert len(errors) == 1 and "fila 2" in errors[0].lower()
    assert ("longitud > 0" if length <= 0 else "antes del origen") in errors[0]


def test_optimizer_evaluates_overlap_using_unchanged_capacity_rules():
    loads = loads_from_rows(CAPTURE)
    config = OptimizerConfig(L_mm=12300, support_mode="2", x_a_mm=0, x_b_mm=12300,
                             support_limits={"R_A": 20000, "R_B": 20000}, loads=loads)
    result = search_configuration(config)
    assert result.feasible
    assert result.loads == loads
    assert result.reactions.reacciones == pytest.approx({"R_A": 18500, "R_B": 18500})
    assert result.min_margin == pytest.approx(.075)
    # Evaluating the same physical case at lower capacities still rejects overload.
    overload = _evaluate_config(replace(config, support_limits={"R_A": 18000, "R_B": 18000}), loads, None, None)
    assert not overload.feasible and overload.admissibility.overloaded
    assert overload.reactions.reacciones == result.reactions.reacciones


@pytest.mark.parametrize("route", ["direct", "real", "equivalent"])
def test_capture_ui_solve_save_reopen_export(ui, monkeypatch, tmp_path, route):
    _, window = ui
    tab = configure(window, route)
    original = read_rows(tab)
    if route == "direct":
        tab.recompute_now()
        assert tab._last_result.reacciones == pytest.approx({"R_A": 18500, "R_B": 18500})
    else:
        window._solve_for_tab(tab)
        assert tab.working_xt == pytest.approx(12300, abs=1e-8)
        assert len(tab.get_cache().dists) == (3 if route == "equivalent" else 2)
        if route == "equivalent":
            assert tab.get_cache().equivalent_q.q_user == pytest.approx(3000/12300, abs=1e-14)
    automatic_q = F(3000, 12300) if route == "equivalent" else F(0)
    assert_capture_diagram(tab.get_diag(), automatic_q)
    assert read_rows(tab) == original
    path = tmp_path / "overlapping.sbeam"
    monkeypatch.setattr(mw.QFileDialog, "getSaveFileName", lambda *args: (str(path), ""))
    window._save_study()
    stored = load_study_file(path)
    # Direct fixed supports still use the compatible v1 subset; working x_t uses v4.
    assert stored["version"] == 5  # The shared section editor persists integer web counts.
    key = "reacciones" if route == "direct" else "semirremolque"
    assert len(stored["tabs"][key]["loads"]) == 2
    # New widgets and normal load handler, not reuse of the old solution cache.
    reopened = mw.FBDApp()
    try:
        monkeypatch.setattr(mw.QFileDialog, "getOpenFileName", lambda *args: (str(path), ""))
        reopened._load_study()
        again = reopened.tab_reactions if route == "direct" else reopened.tab_semi
        assert read_rows(again) == original
        if route == "direct":
            again.recompute_now()
        else:
            reopened._flush_scheduled_replot()
        assert_capture_diagram(again.get_diag(), automatic_q)
        captured = export_capture(reopened, again, monkeypatch, tmp_path)
        manual_rows = [row for row in captured["doc_rows"] if row[0] in ("q1", "q2")]
        assert len(manual_rows) == 2
        descriptions = dict(manual_rows)
        assert "0.406504" in descriptions["q1"]
        assert "5.467282" in descriptions["q2"]
        # Preserve the half-millimetre endpoint in the direct DOCX route too.
        assert ("3223.5" if route == "direct" else "3.223,5") in descriptions["q2"]
        assert captured["resultados"].residual_Fy == pytest.approx(0, abs=1e-8)
        assert captured["resultados"].residual_M0 == pytest.approx(0, abs=1e-5)
        assert read_rows(again) == original
    finally:
        for timer in reopened.findChildren(QTimer):
            timer.stop()
        reopened.close()
        reopened.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
