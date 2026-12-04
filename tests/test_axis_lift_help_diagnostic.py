"""F04 description regressions, retaining the original diagnostic oracles.

The mechanical oracles below use force/moment balance, not either solver.
Misleading-help assertions now require context-correct UI and real DOCX text.
Units: mm and kgf (the legacy UI prints kg). No suspension model is inferred.
"""
import unicodedata

import pytest

from test_reliability_stage1_ui import export_capture, prepare_semi, ui


def _reactions(cache):
    labels = {label for label, _ in cache.active_supports}
    return {p.label: p.value_user for p in cache.points if p.label in labels}


def _plain(text):
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()


def _assert_context(text, *, real, lifted, directional=True):
    text = _plain(text)
    if directional:
        assert ("Direccional levantado" if lifted else "Direccional apoyado") in text
        assert ("no participa como apoyo activo" if lifted else "participa como apoyo activo en x_d") in text
        assert "posicion geometrica" in text
    else:
        assert "primer eje" in text
        assert "apoyos delantero y tandem del modelo" in text
        assert "Direccional levantado" not in text
    if real:
        assert "conserva exactamente la posicion de trabajo x_t" in text
        assert "busqueda selecciona x_t solo al iniciar" in text
        assert "se conservan q y x_t" not in text
    else:
        assert "se conservan q y x_t" in text
        assert "reparto no esta determinado" in text
        assert "puede seleccionar otra posicion x_t" not in text
    assert "seleccion manual" in text
    assert "no simula automaticamente contacto ni suspension" in text
    for old in ("No modifica apoyos", "No modifica x_t ni los apoyos", "No modifica la posicion calculada del tandem"):
        assert old not in text


@pytest.mark.parametrize("real", [False, True], ids=["equivalent", "real"])
def test_directional_lift_help_agrees_with_resolved_supports(ui, real):
    _, window = ui
    tab = prepare_semi(window, real=real, directional=True)
    if not real:
        tab.tbl.setRowCount(0)
    window._solve_for_tab(tab)
    before = tab.get_cache()
    assert {label for label, _ in before.active_supports} == {"Rp1", "Rd", "Rt"}
    _assert_context(tab.chk_axis_lift.toolTip(), real=real, lifted=False)
    _assert_context(tab.note_label.text(), real=real, lifted=False)

    tab.chk_axis_lift.setChecked(True)  # Real checkbox -> deferred fixed-position solve.
    _assert_context(tab.chk_axis_lift.toolTip(), real=real, lifted=True)
    window._flush_scheduled_replot()
    after = tab.get_cache()
    assert {label for label, _ in after.active_supports} == {"Rp1", "Rt"}
    assert not any(p.label == "Rd" for p in after.points)
    lift = next(p for p in after.points if p.label == "P_levante_direccional")
    assert lift.value_user == 1300
    xt = dict(after.active_supports)["Rt"]
    assert lift.x_mm == pytest.approx(xt - 3700, abs=1e-9)

    if real:
        # Historical F04 searched again and selected 6000. Lift now retains
        # 6700, and the following independent balances use that geometry.
        assert xt == 6700
        # At the unlifted selected geometry, P is exactly at the middle support:
        # R=(0,5000,0), M=0, hence compatible for constant EI independently.
        assert dict(before.active_supports)["Rd"] == 3000
        assert _reactions(before) == pytest.approx({"Rp1": 0, "Rd": 5000, "Rt": 0}, abs=1e-8)
        assert dict(before.active_supports)["Rt"] == 6700
        rt_expected = (5000 * 1500 + 1300 * (3000 - 1500)) / 5200
        total = 6300
        applied_moment = 5000 * 3000 + 1300 * 3000
    else:
        # Before lift, prescribed reactions sum to 40000, q=40000/12000.
        # Moment equilibrium gives (Rt+Rd)*xt = 40000*6000-Rp*1500+Rd*3700.
        expected_xt = (40000 * 6000 - 15000 * 1500 + 9200 * 3700) / 25000
        assert xt == pytest.approx(expected_xt, abs=1e-9)
        assert dict(before.active_supports)["Rt"] == xt
        assert after.dists[0].q_user == before.dists[0].q_user == 40000 / 12000
        rt_expected = (40000 * 4500 + 1300 * (expected_xt - 5200)) / (expected_xt - 1500)
        total = 41300
        applied_moment = 40000 * 6000 + 1300 * (expected_xt - 3700)

    forces = _reactions(after)
    assert forces == pytest.approx({"Rp1": total - rt_expected, "Rt": rt_expected}, rel=1e-12, abs=1e-8)
    assert sum(forces.values()) == pytest.approx(total, abs=1e-8)
    assert forces["Rp1"] * 1500 + forces["Rt"] * xt == pytest.approx(applied_moment, abs=1e-6)
    # Independent left-cut expressions, away from discontinuities and within L.
    diag = tab.get_diag()
    for x in (1000, 2000, 4000, 8000, 11000):
        expected_v = ((total - rt_expected) * (x > 1500) + rt_expected * (x > xt)
                      - 1300 * (x > lift.x_mm))
        expected_m = ((total - rt_expected) * max(x - 1500, 0)
                      + rt_expected * max(x - xt, 0) - 1300 * max(x - lift.x_mm, 0))
        if real:
            expected_v -= 5000 * (x > 3000)
            expected_m -= 5000 * max(x - 3000, 0)
        else:
            expected_v -= (40000 / 12000) * x
            expected_m -= (40000 / 12000) * x * x / 2
        assert diag.eval_V(x) == pytest.approx(expected_v, rel=1e-12, abs=1e-8)
        assert diag.eval_M(x) == pytest.approx(expected_m, rel=1e-12, abs=1e-6)
    _assert_context(tab.chk_axis_lift.toolTip(), real=real, lifted=True)
    _assert_context(tab.note_label.text(), real=real, lifted=True)


@pytest.mark.parametrize("real", [False, True], ids=["equivalent", "real"])
def test_lift_docx_preserves_actual_forces_not_the_claimed_support(ui, monkeypatch, tmp_path, real):
    _, window = ui
    tab = prepare_semi(window, real=real, directional=True)
    if not real:
        tab.tbl.setRowCount(0)
    tab.chk_axis_lift.setChecked(True)
    exported = export_capture(window, tab, monkeypatch, tmp_path)
    reactions = {s.label: s.reaction_kg for s in exported["caso"].admissibility.supports}
    assert set(reactions) == {"Rp1", "Rt"}
    expected_xt = 6000 if real else 10061.6
    assert exported["resultados"].x_t_mm == pytest.approx(expected_xt, abs=1e-9)
    rt_expected = ((5000 * 1500 if real else 40000 * 4500)
                   + 1300 * (expected_xt - 5200)) / (expected_xt - 1500)
    assert reactions["Rt"] == pytest.approx(rt_expected, rel=1e-12)
    text = "\n".join(exported["doc_paragraphs"] + [" | ".join(row) for row in exported["doc_rows"]])
    text = _plain(text)
    assert "Levante automatico" in text
    _assert_context(text, real=real, lifted=True)
    assert _plain(tab.chk_axis_lift.toolTip()) in text
    assert exported["media_count"] > 0


@pytest.mark.parametrize("real", [False, True], ids=["equivalent", "real"])
def test_supported_directional_description_in_docx(ui, monkeypatch, tmp_path, real):
    _, window = ui
    tab = prepare_semi(window, real=real, directional=True)
    if not real:
        tab.tbl.setRowCount(0)
    window._solve_for_tab(tab)
    expected = _reactions(tab.get_cache())
    exported = export_capture(window, tab, monkeypatch, tmp_path)
    text = "\n".join(exported["doc_paragraphs"] + [" | ".join(row) for row in exported["doc_rows"]])
    _assert_context(text, real=real, lifted=False)
    assert _plain(tab.chk_axis_lift.toolTip()) in _plain(text)
    assert {s.label: s.reaction_kg for s in exported["caso"].admissibility.supports} == pytest.approx(expected, abs=1e-8)


@pytest.mark.parametrize("real", [False, True], ids=["equivalent", "real"])
@pytest.mark.parametrize("unit", ["tab_acoplado", "tab_semi", "tab_bitren"])
def test_first_axle_keeps_group_support_description_in_ui_and_docx(ui, monkeypatch, tmp_path, unit, real):
    _, window = ui
    tab = getattr(window, unit)
    window.tabs.setCurrentWidget(tab)
    tab.Lc.setValue(12000)
    tab.x_front_or_kp.setValue(1500)
    tab.R_front_or_kp.setValue(15000)
    if tab.is_bitren:
        tab.Rp2.setValue(1000)
        tab.x_rp2_rel.setValue(1000)
    tab.cmb_load_mode.setCurrentText(tab.LOAD_MODE_REAL if real else tab.LOAD_MODE_EQUIVALENT)
    tab._add_load_row(load_type="Puntual")
    tab.tbl.item(0, tab.COL_MAG).setText("5000")
    tab.tbl.item(0, tab.COL_POS).setText("6000")
    _assert_context(tab.chk_axis_lift.toolTip(), real=real, lifted=False, directional=False)
    tab.chk_axis_lift.setChecked(True)
    _assert_context(tab.chk_axis_lift.toolTip(), real=real, lifted=True, directional=False)
    window._solve_for_tab(tab)
    cache = tab.get_cache()
    assert len(cache.active_supports) == 2
    assert next(p for p in cache.points if p.label == "P_levante_primer_eje").value_user == 1200
    _assert_context(tab.note_label.text(), real=real, lifted=True, directional=False)
    exported = export_capture(window, tab, monkeypatch, tmp_path)
    text = "\n".join(exported["doc_paragraphs"] + [" | ".join(row) for row in exported["doc_rows"]])
    _assert_context(text, real=real, lifted=True, directional=False)
    assert _plain(tab.chk_axis_lift.toolTip()) in _plain(text)
    assert {s.label: s.reaction_kg for s in exported["caso"].admissibility.supports} == pytest.approx(_reactions(cache), abs=1e-8)


@pytest.mark.parametrize("config_index", [3, 4, 5], ids=["1+2", "1+1+1", "1+3"])
def test_description_tracks_mode_lift_and_configuration_signals(ui, config_index):
    _, window = ui
    tab = prepare_semi(window, directional=True)
    tab.cmb_config.setCurrentIndex(config_index)
    # No event loop / redraw / explicit help refresh: only real signal paths.
    for real, lifted in ((False, False), (False, True), (True, True), (True, False), (False, False)):
        tab.cmb_load_mode.setCurrentText(tab.LOAD_MODE_REAL if real else tab.LOAD_MODE_EQUIVALENT)
        tab.chk_axis_lift.setChecked(lifted)
        _assert_context(tab.chk_axis_lift.toolTip(), real=real, lifted=lifted)
    tab.cmb_config.setCurrentIndex(0)
    _assert_context(tab.chk_axis_lift.toolTip(), real=False, lifted=False, directional=False)
    tab.cmb_semi_tipo.setCurrentText("Estándar")  # One axle: lift not applicable.
    assert not tab.chk_axis_lift.isEnabled()
    assert tab.chk_axis_lift.toolTip() == "Levante no aplicable a esta configuración."


def test_export_description_uses_captured_context_after_dialog_edit(ui, monkeypatch, tmp_path):
    _, window = ui
    tab = prepare_semi(window, real=True, directional=True)
    tab.chk_axis_lift.setChecked(True)
    context = tab.chk_axis_lift.toolTip()
    def edit_during_dialog():
        tab.chk_axis_lift.setChecked(False)
        tab.cmb_load_mode.setCurrentText(tab.LOAD_MODE_EQUIVALENT)
    exported = export_capture(window, tab, monkeypatch, tmp_path, during_save=edit_during_dialog)
    text = "\n".join(exported["doc_paragraphs"] + [" | ".join(row) for row in exported["doc_rows"]])
    assert _plain(context) in _plain(text)
    _assert_context(text, real=True, lifted=True)
    _assert_context(tab.chk_axis_lift.toolTip(), real=False, lifted=False)
    assert exported["resultados"].x_t_mm == 6000
