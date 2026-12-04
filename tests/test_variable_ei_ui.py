"""Opt-in fixed three-support integration. Independent fixed-beam quadrature.

mm, kgf, kgf*mm, E=21000 kgf/mm2. Rigid bilateral, zero settlements,
no imposed initial shape. The reference uses explicit cuts and 32/64 point
Legendre integration of known functions, never production diagrams/solver.
"""
from dataclasses import replace
import json

import numpy as np
import pytest
from numpy.polynomial.legendre import leggauss

import semi_beam.ui.main_window as mw
import semi_beam.ui.reactions_tab as rt
import semi_beam.services.study_storage as storage
from semi_beam.engine.variable_ei import EITolerances
from test_reliability_stage1_ui import ui, export_capture
from test_export_state_consistency import observe_solution


def prepare(window, *, taper=True):
    tab = window.tab_reactions
    window.tabs.setCurrentWidget(tab)
    tab.import_state({
        "mode_index": 1, "reaction_model": storage.VARIABLE_EI_REACTION_MODEL,
        "L": 8000, "x_k": 0, "x_t": 8000, "offset": 4000,
        "loads": [{"type": "Distribuida", "magnitude": "800",
                   "position": "4000", "length": "8000"}],
        "section_panel": {"t_top_in": "1/2", "t_bot_in": "1/2", "rows": [
            {"x_mm": 0, "h_web_mm": 450, "t_web_in": "1/4"},
            {"x_mm": 4000, "h_web_mm": 450, "t_web_in": "3/8" if taper else "1/4"},
            {"x_mm": 8000, "h_web_mm": 450, "t_web_in": "1/2" if taper else "1/4"},
        ]},
    })
    assert tab.current_plot_state() is not None, tab.note_label.text()
    return tab


def independent_reference(xs, *, taper=True, n=64):
    L, q, E, h, tf, b = 8000., .1, 21000., 450., 12.7, 127.
    # Twin symmetric I: centroid constant, I affine in web thickness.
    def inertia(t):
        tw = 6.35*(1+t) if taper else 6.35
        return 2*(2*(b*tf**3/12 + b*tf*(h/2+tf/2)**2) + tw*h**3/12)
    nodes, weights = leggauss(n)
    def integrate(end, function):
        edges = sorted({0., min(.5,end), end})
        return sum((z-a)/2*np.dot(weights, function((a+z)/2+(z-a)/2*nodes))
                   for a,z in zip(edges,edges[1:]) if z>a)
    def primary(t): return q*L**2*t*(1-t)/2
    def unit(t): return -L*np.where(t<.5,t/2,(1-t)/2)
    rb = -integrate(1,lambda t:primary(t)*unit(t)/(E*inertia(t)))/integrate(
        1,lambda t:unit(t)**2/(E*inertia(t)))
    ra = (q*L-rb)/2
    def curvature(t): return (primary(t)+rb*unit(t))/(E*inertia(t))
    baseline = integrate(1,lambda t:(1-t)*curvature(t))
    t = np.asarray(xs)/L
    v = np.array([L**2*(integrate(z,lambda s:(z-s)*curvature(s))-z*baseline) for z in t])
    theta = np.array([L*(integrate(z,curvature)-baseline) for z in t])
    moment = ra*np.asarray(xs)-q*np.asarray(xs)**2/2+rb*np.maximum(np.asarray(xs)-L/2,0)
    shear = ra-q*np.asarray(xs)+rb*(np.asarray(xs)>=L/2)
    return np.array([ra,rb,ra]), moment, shear, v, theta


@pytest.mark.parametrize("taper",[False,True])
def test_integral_model_matches_independent_reference_and_same_result_everywhere(ui,taper):
    _,w=ui;tab=prepare(w,taper=taper);state=tab.current_plot_state();r=state.variable_result
    xs=r.elastic.x_mm
    expected=independent_reference(xs,taper=taper)
    refined=independent_reference(xs,taper=taper,n=32)
    for a,b in zip(expected,refined):
        np.testing.assert_allclose(a,b,rtol=1e-11,atol=1e-10)
    np.testing.assert_allclose(list(r.reactions.reacciones.values()),expected[0],rtol=1e-9,atol=1e-7)
    np.testing.assert_allclose(r.diagram._eval_M_array(xs),expected[1],rtol=1e-9,atol=1e-5)
    # End support reactions jump V to zero; independent expression above is the
    # interior right-hand cut, so compare interior coordinates only.
    np.testing.assert_allclose(r.diagram._eval_V_array(xs[1:-1]),expected[2][1:-1],rtol=1e-9,atol=1e-7)
    np.testing.assert_allclose(r.elastic.v_mm,expected[3],rtol=0,atol=1e-8)
    np.testing.assert_allclose(r.elastic.theta_rad,expected[4],rtol=0,atol=1e-10)
    assert abs(r.reactions.Fy_total_residual)<1e-8
    assert abs(r.reactions.M0_residual)<1e-5
    assert abs(r.compatibility_residual_mm)<1e-8
    for x in (0,4000,8000):
        assert r.elastic.v_mm[np.flatnonzero(xs==x)[0]] == pytest.approx(0,abs=1e-8)
    w._plot_reactions_tab(tab)
    assert tab.get_diag() is r.diagram
    np.testing.assert_array_equal(w.ax_defl.lines[0].get_ydata(),r.elastic.v_mm)
    assert "elástica" in w.ax_defl.get_title()
    assert not any("Convexidad" in line.get_label() for line in w.ax_defl.lines)
    ctx=tab.section_panel._deflection_context
    assert ctx["kind"]=="elastic_variable_ei" and "ok" not in ctx
    assert "no evaluado" in tab.lbl_deflection.text()
    if not taper:
        np.testing.assert_allclose(expected[0],[150,500,150],rtol=0,atol=1e-10)


def test_section_edit_invalidates_everything_and_coalesces_recompute(ui,monkeypatch):
    _,w=ui;tab=prepare(w);w._plot_reactions_tab(tab)
    before=tab.current_plot_state().variable_result
    calls=[];solve=rt.solve_three_support_variable_ei
    def spy(*args,**kwargs):
        calls.append(kwargs["rigidity"])
        return solve(*args,**kwargs)
    monkeypatch.setattr(rt,"solve_three_support_variable_ei",spy)
    tab.section_panel.tbl.item(1,tab.section_panel.COL_HWEB).setText("300")
    tab.section_panel.tbl.item(2,tab.section_panel.COL_HWEB).setText("250")
    assert tab.current_plot_state() is None and tab._last_result is None and tab.get_diag() is None
    assert not w.ax_M.lines and not w.ax_defl.lines
    assert tab._timer.isActive()
    tab._timer.timeout.emit()  # Flush the existing debounce, no manual Resolve.
    assert len(calls)==1 and not tab._timer.isActive()
    after=tab.current_plot_state().variable_result
    assert abs(after.reactions.reacciones["R_d"]-before.reactions.reacciones["R_d"])>1
    w._flush_scheduled_replot()
    assert tab.get_diag() is after.diagram
    np.testing.assert_array_equal(w.ax_defl.lines[0].get_ydata(),after.elastic.v_mm)


@pytest.mark.parametrize("invalid",["incomplete","coverage","double_web","number","empty"])
def test_invalid_profile_blocks_new_results_and_export(ui,monkeypatch,tmp_path,invalid):
    _,w=ui;tab=prepare(w);p=tab.section_panel
    if invalid=="incomplete": p.tbl.item(1,p.COL_HWEB).setText("")
    elif invalid=="empty": p.import_state({"rows": []})
    elif invalid=="coverage": p.tbl.item(2,p.COL_X).setText("7000")
    elif invalid=="number": p.tbl.item(1,p.COL_HWEB).setText("1e3")
    else:
        p._web_count_widgets[0].setValue(2)
        monkeypatch.setattr(p, "_row_web_count", lambda row: 4)
    tab.recompute_now()
    assert tab.current_plot_state() is None and tab._last_result is None
    errors=[]
    monkeypatch.setattr(mw.QMessageBox,"warning",lambda *a:errors.append(a[-1]))
    monkeypatch.setattr(mw.QMessageBox,"critical",lambda *a:errors.append(a[-1]))
    monkeypatch.setattr(mw.QFileDialog,"getSaveFileName",lambda *a:pytest.fail("Invalid export requested destination"))
    w._export_memoria_docx()
    assert errors
    if invalid=="coverage": assert "7000" in str(errors) and "8000" in str(errors)
    assert not list(tmp_path.iterdir())


def test_nonconvergence_does_not_fallback_or_reuse_old_solution(ui,monkeypatch):
    _,w=ui;tab=prepare(w)
    monkeypatch.setattr(rt,"EITolerances",lambda:EITolerances(max_evaluations=1))
    monkeypatch.setattr(rt,"solve_reactions_3support",lambda *a,**k:pytest.fail("Silent fallback"))
    tab.recompute_now()
    assert tab.current_plot_state() is None and tab._last_result is None and tab.get_diag() is None
    assert "No convergió" in tab.note_label.text()
    assert "—" in tab.lbl_r1.text()
    messages=[]
    monkeypatch.setattr(mw.QMessageBox,"critical",lambda *a:messages.append(a[-1]))
    monkeypatch.setattr(mw.QFileDialog,"getSaveFileName",lambda *a:pytest.fail("Failed calculation requested export destination"))
    w._export_memoria_docx()
    assert messages and "No convergió" in messages[0]


def test_model_switch_and_two_support_search_availability(ui,monkeypatch):
    _,w=ui
    assert w.tab_reactions.reaction_model.currentData()==storage.HISTORICAL_REACTION_MODEL
    tab=prepare(w)
    assert tab.reaction_model.currentText()==rt.VARIABLE_EI_MODEL_LABEL
    assert not tab.btn_search.isEnabled() and not tab.btn_search_best.isEnabled()
    assert "posiciones fijas" in tab.btn_search.toolTip()
    messages=[]
    monkeypatch.setattr(mw.QMessageBox,"warning",lambda *a:messages.append(a[-1]))
    monkeypatch.setattr(rt,"search_configuration",lambda *a,**k:pytest.fail("Incompatible search"))
    tab._start_search(maximize_margin=True)
    assert messages
    tab.reaction_model.setCurrentIndex(0)
    tab.x_t_max.setValue(8000)
    tab.recompute_now()
    assert tab.current_plot_state().variable_result is None
    assert tab.btn_search.isEnabled()
    tab.reaction_model.setCurrentIndex(1)
    tab.mode.setCurrentIndex(0)
    tab.x_a.setValue(0);tab.x_b.setValue(8000)
    tab.recompute_now()
    assert not tab.variable_ei_active() and not tab.reaction_model.isEnabled()
    assert tab.btn_search.isEnabled()
    assert tab.current_plot_state().variable_result is None
    assert list(tab._last_result.reacciones.values())==pytest.approx([400,400])
    for unit in (w.tab_acoplado,w.tab_semi,w.tab_bitren):
        assert not hasattr(unit,"reaction_model")


def test_negative_reaction_is_bilateral_result_not_contact_acceptance(ui):
    _,w=ui;tab=prepare(w)
    tab.tbl.setRowCount(0);tab._add_load_row(load_type="Puntual")
    tab.tbl.item(0,tab.COL_MAG).setText("1000");tab.tbl.item(0,tab.COL_POS).setText("1000")
    tab.recompute_now();r=tab.current_plot_state().variable_result
    assert any(v<0 for v in r.reactions.reacciones.values())
    assert "vínculo capaz" in tab.note_label.text() and "No se comprueba" in tab.note_label.text()
    w._plot_reactions_tab(tab)
    assert tab.section_panel._deflection_context["negative_reactions"]


@pytest.mark.parametrize("edit",["load","support","section","dialog","header"])
def test_docx_uses_one_variable_solution_after_edit_without_resolve(ui,monkeypatch,tmp_path,edit):
    _,w=ui;tab=prepare(w);old=tab.current_plot_state().variable_result
    w._plot_reactions_tab(tab)
    if edit=="load": tab.tbl.item(0,tab.COL_MAG).setText("1200")
    elif edit=="support": tab.x_k.setValue(200)
    elif edit=="section": tab.section_panel.tbl.item(1,tab.section_panel.COL_HWEB).setText("250")
    seen=observe_solution(w,monkeypatch)
    solutions=[];original=rt.solve_three_support_variable_ei
    def solve(*args,**kwargs):
        result=original(*args,**kwargs);solutions.append(result);return result
    monkeypatch.setattr(rt,"solve_three_support_variable_ei",solve)
    def later():
        tab.reaction_model.setCurrentIndex(0)
        tab.section_panel.tbl.item(1,tab.section_panel.COL_HWEB).setText("200")
    captured=export_capture(w,tab,monkeypatch,tmp_path,
                            during_save=later if edit=="dialog" else None,
                            during_header=later if edit=="header" else None)
    result=solutions[0]
    assert seen["diag"] is result.diagram
    assert seen["renderers"]["render_moment"] is result.diagram
    assert seen["renderers"]["render_shear"] is result.diagram
    assert seen["renderers"]["render_deflection"] is result
    ctx=captured["verification"]["deflection_context"]
    assert ctx["compatibility_residual_mm"]==result.compatibility_residual_mm
    assert captured["caso"].descripcion_config==rt.VARIABLE_EI_MODEL_LABEL
    for card in captured["verification"]["cards"]:
        if card.get("moment_kgcm") is not None:
            # F11 partial: presentation rounding must not enter verification.
            assert card["moment_kgcm"]==result.diagram.eval_M(float(card["x_mm"]))/10
    text=" ".join(captured["doc_paragraphs"])+str(captured["doc_rows"])
    for phrase in (rt.VARIABLE_EI_MODEL_LABEL,"Residuo de compatibilidad","No evaluado","sin sumar precurvatura"):
        assert phrase in text
    assert "Desplazamiento total mínimo" not in text and "v_precamber(x)" not in text
    assert "Deformada total" not in text and "v_utilizada = convexidad" not in text
    assert captured["media_count"]>=4
    curves=captured["snapshots"]["Deflection.jpg"]
    np.testing.assert_array_equal(curves[0][1],result.elastic.v_mm)
    if edit not in ("dialog","header"):
        assert not np.array_equal(result.diagram._eval_M_array(np.linspace(0,8000,41)),
                                  old.diagram._eval_M_array(np.linspace(0,8000,41)))


def test_model_persistence_v2_old_default_and_old_reader_rejection(ui,tmp_path,monkeypatch):
    _,w=ui;tab=prepare(w)
    state=w._export_study_state();path=tmp_path/"new.sbeam"
    storage.save_study_file(path,state)
    loaded=storage.load_study_file(path)
    assert loaded["version"]==5  # Includes the integer web-count schema.
    assert loaded["tabs"]["reacciones"]["reaction_model"]==storage.VARIABLE_EI_REACTION_MODEL
    assert "evaluator" not in path.read_text(encoding="utf-8")
    tab.reaction_model.setCurrentIndex(0)
    w._apply_study_state(loaded)
    assert tab.variable_ei_active() and tab.current_plot_state().variable_result is not None
    with monkeypatch.context() as patch:
        patch.setattr(storage,"STUDY_FILE_VERSION",1)  # Old reader's version ceiling.
        with pytest.raises(ValueError,match="Versión"):
            storage.load_study_file(path)
    legacy=json.loads(path.read_text(encoding="utf-8"));legacy["version"]=1
    for saved_tab in legacy['tabs'].values():
        for row in saved_tab.get('section_panel', {}).get('rows', []):
            row.pop('web_count', None)
    legacy["tabs"]["reacciones"].pop("reaction_model")
    legacy["tabs"]["reacciones"]["x_t_max"]=8000
    path.write_text(json.dumps(legacy),encoding="utf-8")
    w._apply_study_state(storage.load_study_file(path))
    assert tab.reaction_model.currentData()==storage.HISTORICAL_REACTION_MODEL
    assert tab.current_plot_state().variable_result is None


def test_old_study_without_reactions_tab_resets_model(ui):
    _,w=ui;tab=prepare(w)
    tab.import_state(None)
    assert tab.reaction_model.currentData()==storage.HISTORICAL_REACTION_MODEL


@pytest.mark.parametrize("model,version",[(storage.VARIABLE_EI_REACTION_MODEL,1),("unknown",2)])
def test_inconsistent_persisted_model_is_rejected(tmp_path,model,version):
    path=tmp_path/"invalid.sbeam"
    path.write_text(json.dumps({"version":version,"tabs":{"reacciones":{"reaction_model":model}}}),encoding="utf-8")
    with pytest.raises(ValueError):
        storage.load_study_file(path)
