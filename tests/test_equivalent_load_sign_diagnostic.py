"""F08 presentation regressions, retaining the independent diagnosis oracles.

Independent reference: 100+100-P-1000*q=0 and
100*x_t-500*P-500*1000*q=0, hence x_t=1000 for all three P.
Forces are kgf (legacy labels print kg), distances mm. No tolerance defines
admissibility: 1e-10 kgf and 1e-7 kgf.mm only compare floating-point balance.
Former omission/zero-arrow assertions now require the authorized presentation.
Office policy now requires downward q; negative q is diagnostic, not admissible.
"""
import pytest
import math
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.patches import Rectangle

from semi_beam.domain.beam import Beam
from semi_beam.domain.cases import BeamCase
from semi_beam.domain.loads import PointForce, DistUniform
from semi_beam.domain.unknowns import UnknownUniformLoad
from semi_beam.domain.supports import FixedSupport, TandemSupport
from semi_beam.engine.diagrams import build_V_M
from semi_beam.engine.equilibrium import solve_equilibrium
from semi_beam.engine.normalize import normalize_inputs
from semi_beam.services.equivalent_load_description import describe_equivalent_load
from semi_beam.services.memoria_calculo_docx import _fmt_num
from semi_beam.ui.main_window import _fmt_plain
from semi_beam.view.style import RenderStyle
import semi_beam.view.renderer_fbd as fbd_renderer
from test_export_state_consistency import observe_solution
from test_longitudinal_verification_diagnostic import configure_sections
from test_reliability_stage1_ui import export_capture, prepare_semi, ui


CASES = [(100, 0.1), (200, 0.0), (300, -0.1)]


def expected_description(q, *, comma=False, integer=False):
    number = {0.1: "0.1", 0.0: "0", -0.1: "-0.1"}[q]
    if integer:
        number = str(math.ceil(q))
    if comma:
        number = number.replace(".", ",")
    text = f"q = {number} kgf/mm. "
    if q == 0:
        return text + "No se requiere carga distribuida adicional. Resultante: 0 kgf."
    text += f"El equilibrio requiere 100 kgf hacia {'abajo' if q > 0 else 'arriba'} en el tramo [0, 1000] mm."
    if q < 0:
        text += " Es una acción ascendente de balance; no representa carga útil descendente disponible ni acredita admisibilidad física."
        text += " Incompatible con el contrato de diseño: q debe ser descendente. Resultado matemático diagnóstico; no constituye una solución físicamente admisible."
    else:
        text += " Sentido descendente compatible; este control no acredita apoyos ni resistencia del conjunto"
    return text


def assert_fields(diag, p, q, front=100):
    # Independent left-cut formula; no point lies at these interior samples.
    for x in (125, 250, 499, 501, 750, 875):
        assert diag.eval_V(x) == pytest.approx(front-q*x-p*(x > 500), abs=1e-10)
        assert diag.eval_M(x) == pytest.approx(front*x-q*x*x/2-p*max(x-500, 0), abs=1e-7)
    assert diag.eval_M(0) == pytest.approx(0, abs=1e-7)
    assert diag.eval_M(1000) == pytest.approx(0, abs=1e-7)


@pytest.mark.parametrize("p,q", CASES)
def test_original_equivalent_example_and_two_controls(p, q):
    case = BeamCase(Beam(1000), [PointForce("P1", 500, p)], [], [],
                    FixedSupport("Rp1", 0, 100), TandemSupport("Rt", 100))
    result = solve_equilibrium(case)
    assert result.q_user_kg_per_mm == pytest.approx(q, abs=1e-12)
    assert result.x_t_mm == pytest.approx(1000, abs=1e-9)
    assert result.residual_Fy == pytest.approx(0, abs=1e-10)
    assert result.residual_M0 == pytest.approx(0, abs=1e-7)
    load, = result.solved_dist_loads
    assert (load.x0_mm, load.Lq_mm, load.q_user) == (0, 1000, q)
    assert 200-p-load.q_user*load.Lq_mm == pytest.approx(0, abs=1e-10)
    assert 100*result.x_t_mm-p*500-load.q_user*load.Lq_mm*500 == pytest.approx(0, abs=1e-7)
    assert f"Solución: q={q:g} kg/mm (usuario: down+), x_t=1000 mm." in result.notes
    diag = build_V_M(beam_L_mm=1000, point_forces=result.solved_point_forces,
                     dist_loads=result.solved_dist_loads, moments=[])
    assert_fields(diag, p, q)


@pytest.mark.parametrize("real", [False, True], ids=["equivalent", "real"])
@pytest.mark.parametrize("p,q", CASES)
def test_signed_q_ui_and_actual_docx(ui, monkeypatch, tmp_path, real, p, q):
    _, window = ui
    tab = prepare_semi(window, real=real, xk=0)
    tab.Lc.setValue(1000)
    tab.R_front_or_kp.setValue(100)
    tab.Rt.setValue(100)
    tab.tbl.item(0, tab.COL_MAG).setText(str(p))
    tab.tbl.item(0, tab.COL_POS).setText("500")
    configure_sections(tab.section_panel, (0, 1000), lambda x: 450.0)
    assert tab._validate_required_inputs() == []

    arrows = []
    original_arrow = fbd_renderer._draw_arrow
    def arrow(ax, x, y0, y1, style):
        # Pure spy: preserve actual renderer. Interior positions not coinciding
        # with a point force identify distributed arrows independently.
        if 0 < x < 500:
            arrows.append((ax.figure is window.fig, y1-y0))
        return original_arrow(ax, x, y0, y1, style)
    monkeypatch.setattr(fbd_renderer, "_draw_arrow", arrow)
    seen = observe_solution(window, monkeypatch)
    window._solve_for_tab(tab)
    cache = tab.get_cache()
    assert cache is not None
    assert dict(cache.active_supports) == {"Rp1": 0, "Rt": 1000}
    reactions = {f.label: f.value_user for f in cache.points if f.label in ("Rp1", "Rt")}
    expected_r = p/2 if real else 100
    assert reactions == pytest.approx({"Rp1": expected_r, "Rt": expected_r}, abs=1e-10)
    assert_fields(tab.get_diag(), p, 0 if real else q, expected_r)
    note = tab.note_label.text()
    assert "Chequeo equilibrio (tol 2%): OK" in note
    if real:
        assert cache.dists == []
        assert "q equivalente automática = no aplicada" in note
        if p == 300:
            assert "no se encontro posicion admisible" in note
    else:
        assert cache.dists[0].q_user == q
        assert expected_description(q, integer=True) in note
        assert f"q={math.ceil(q)} kg/mm" in [text.get_text() for text in window.ax_fbd.texts]
        assert "Admisibilidad de apoyos: NO ACREDITADO: solución o información insuficiente" in note

    exported = export_capture(window, tab, monkeypatch, tmp_path)
    result = exported["resultados"]
    assert result.x_t_mm == 1000
    assert result.residual_Fy == pytest.approx(0, abs=1e-10)
    assert result.residual_M0 == pytest.approx(0, abs=1e-7)
    # DOCX uses decimal comma; the UI uses decimal point. Neither changes q.
    expected_text = ("No aplicada en este modo; las distribuidas manuales se detallan como cargas"
                     if real else expected_description(q, comma=True))
    assert ("Carga distribuida equivalente automática q", expected_text) in exported["doc_rows"]
    assert result.q_user_kgmm == (None if real else q)
    assert exported["media_count"] >= 3
    # The defined F24 strength participates without changing any load/arrow reference.
    assert "Flexión longitudinal: Cumple longitudinalmente" in exported["doc_paragraphs"]
    assert exported["verification"]["longitudinal"]["complete"]
    assert "Estabilidad longitudinal: no evaluada (esquema)" in exported["doc_paragraphs"]
    if not real:
        assert "Admisibilidad de apoyos: NO ACREDITADO: solución o información insuficiente" in exported["doc_paragraphs"]
    assert_fields(seen["diag"], p, 0 if real else q, expected_r)
    data = seen["renderers"]["render_fbd"]
    if real:
        assert data.dist_loads == []
        assert not arrows
    else:
        load, = data.dist_loads
        assert (load.x1_mm, load.x2_mm, load.q_user, load.w_up_internal) == (0, 1000, q, -q)
        # Authorized change: no arrows for the automatic null action, but keep
        # the same numeric load and the visible q=0 label/interval.
        for on_screen in (True, False):
            actual = [dy for screen, dy in arrows if screen == on_screen]
            if q == 0:
                assert not actual
            else:
                assert actual
                assert all((dy < 0 if q > 0 else dy > 0) for dy in actual)
    print(f"F08 P={p}, real={real}, q={result.q_user_kgmm}, x_t={result.x_t_mm}, "
          f"R={reactions}, DOCX={expected_text!r}")
    if p == 300:
        print("UI conclusions:", [line for line in note.splitlines()
                                  if any(s in line.lower() for s in ("equilibrio", "admis", "acredit", "q calcul"))])
        print("DOCX conclusions:", [s for s in exported["doc_paragraphs"]
                                    if any(k in s.lower() for k in ("conclusión", "longitudinal", "admis", "acredit"))])


def test_real_manual_distributed_load_is_not_automatic_q(ui, monkeypatch, tmp_path):
    _, window = ui
    tab = prepare_semi(window, real=True, xk=0)
    tab.Lc.setValue(1000)
    tab.R_front_or_kp.setValue(100)
    tab.Rt.setValue(100)
    tab.tbl.setRowCount(0)
    tab._add_load_row(load_type="Distribuida")
    # Form magnitude is TOTAL kgf, not density: 100/1000=0.1 kgf/mm.
    for column, value in ((tab.COL_MAG, "100"), (tab.COL_POS, "500"), (tab.COL_LEN, "1000")):
        tab.tbl.item(0, column).setText(value)
    configure_sections(tab.section_panel, (0, 1000), lambda x: 450.0)
    window._solve_for_tab(tab)
    cache = tab.get_cache()
    load, = cache.dists
    assert (load.label, load.x0_mm, load.Lq_mm, load.q_user) == ("q1", 0, 1000, 0.1)
    assert {f.label: f.value_user for f in cache.points} == pytest.approx({"Rp1": 50, "Rt": 50}, abs=1e-10)
    assert_fields(tab.get_diag(), 0, 0.1, 50)
    assert "q equivalente automática = no aplicada" in tab.note_label.text()
    exported = export_capture(window, tab, monkeypatch, tmp_path)
    assert exported["resultados"].q_user_kgmm is None
    assert ("q1", "q: x0=0 mm; L=1.000 mm; q=0.1 kg/mm") in exported["doc_rows"]


@pytest.mark.parametrize("formatter", [_fmt_plain, _fmt_num], ids=["ui", "docx"])
def test_description_uses_effective_load_interval(formatter):
    # Primary oracle: prescribed 200 - P100 = 100 kgf over the clipped 400 mm.
    case = BeamCase(Beam(1000), [PointForce("P1", 500, 100)], [], [],
                    FixedSupport("Rp1", 0, 100), TandemSupport("Rt", 100),
                    unknown_uniform=UnknownUniformLoad("q", -100, 500))
    result = solve_equilibrium(case)
    load, = result.solved_dist_loads
    assert (load.x0_mm, load.Lq_mm, load.q_user) == (0, 400, 0.25)
    text = describe_equivalent_load(load.q_user, (load.x0_mm, load.x0_mm+load.Lq_mm), formatter)
    assert "El equilibrio requiere 100 kgf hacia abajo en el tramo [0, 400] mm." in text
    assert "250 kgf" not in text  # Would use the wrong body length of 1000 mm.
    assert "falta el tramo efectivo" in describe_equivalent_load(0.25, None, formatter)
    assert describe_equivalent_load(None, None, formatter).startswith("No aplicada")


@pytest.mark.parametrize("q", [1e-10, -1e-10, 0.0, -0.0])
@pytest.mark.parametrize("formatter", [_fmt_plain, _fmt_num], ids=["ui", "docx"])
def test_description_classifies_before_display_rounding(q, formatter):
    text = describe_equivalent_load(q, (0, 1000), formatter)
    if q == 0:
        assert "No se requiere carga distribuida adicional. Resultante: 0 kgf." in text
        assert "hacia" not in text
    else:
        assert "No se requiere" not in text
        assert ("hacia abajo" if q > 0 else "hacia arriba") in text
        if formatter is _fmt_plain:
            assert f"q = {math.ceil(q)} kgf/mm" in text
            assert "requiere 1 kgf" in text
        else:
            assert "0.0000000001" in text.replace(",", ".")
            assert "0.0000001 kgf" in text.replace(",", ".")


@pytest.mark.parametrize("q", [0.1, -0.1, 0.0, 1e-10, -1e-10])
@pytest.mark.parametrize("automatic", [False, True], ids=["manual", "equivalent"])
def test_shared_renderer_only_omits_identified_automatic_zero_arrows(monkeypatch, q, automatic):
    data = normalize_inputs(Beam(1000), [PointForce("P1", 500, 100)],
                            [DistUniform("q", 0, 1000, q)], [])
    fig = Figure()
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    original = fbd_renderer._draw_arrow
    arrows = []
    def arrow(ax, x, y0, y1, style):
        arrows.append((x, y1-y0))
        return original(ax, x, y0, y1, style)
    monkeypatch.setattr(fbd_renderer, "_draw_arrow", arrow)
    fbd_renderer.render_fbd(ax, data, RenderStyle(), equivalent_load_label="q" if automatic else None)
    distributed = [dy for x, dy in arrows if x != 500]
    if automatic and q == 0:
        assert not distributed
    else:
        assert distributed
        assert all((dy < 0 if q > 0 else dy > 0) for dy in distributed)
    assert any(x == 500 and dy < 0 for x, dy in arrows)  # Point load unchanged.
    # Other patches are dimension arrows; isolate the distributed-load rectangle.
    intervals = [patch for patch in ax.patches if isinstance(patch, Rectangle)]
    assert len(intervals) == 1
    assert (intervals[0].get_x(), intervals[0].get_width()) == (0, 1000)
    assert f"q={math.ceil(q)} kg/mm" in [t.get_text() for t in ax.texts]


def test_mode_change_and_immediate_export_do_not_reuse_equivalent_description(ui, monkeypatch, tmp_path):
    _, window = ui
    tab = prepare_semi(window, xk=0)
    tab.Lc.setValue(1000)
    tab.R_front_or_kp.setValue(100)
    tab.Rt.setValue(100)
    tab.tbl.item(0, tab.COL_MAG).setText("300")
    tab.tbl.item(0, tab.COL_POS).setText("500")
    configure_sections(tab.section_panel, (0, 1000), lambda x: 450.0)
    window._solve_for_tab(tab)
    assert expected_description(-0.1, integer=True) in tab.note_label.text()
    tab.cmb_load_mode.setCurrentText("Cargas reales")  # Actual signals invalidate.
    assert tab.get_cache() is None
    with monkeypatch.context() as patch:
        exported = export_capture(window, tab, patch, tmp_path)  # No manual resolve.
    assert exported["resultados"].q_user_kgmm is None
    assert exported["resultados"].q_span_mm is None
    assert not any("acción ascendente de balance" in cell for row in exported["doc_rows"] for cell in row)
    window._solve_for_tab(tab)
    assert tab.get_cache().equivalent_q is None
    assert "q equivalente automática = no aplicada" in tab.note_label.text()
    assert "acción ascendente de balance" not in tab.note_label.text()

    tab.cmb_load_mode.setCurrentText("Carga distribuida equivalente")
    tab.tbl.item(0, tab.COL_MAG).setText("200")
    with monkeypatch.context() as patch:
        exported = export_capture(window, tab, patch, tmp_path)
    assert ("Carga distribuida equivalente automática q", expected_description(0)) in exported["doc_rows"]
    window._solve_for_tab(tab)
    assert expected_description(0) in tab.note_label.text()
