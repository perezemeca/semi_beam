import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt, QLocale
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QApplication, QAbstractItemView, QSizePolicy

from semi_beam.ui import section_check_panel as section_check_panel_module
from semi_beam.ui.section_check_panel import (
    FLEX_NO_DEMAND_TEXT,
    BASTIDOR_LATERAL_DISTANCIA_MM,
    FRAME_REINFORCEMENT_OFFSET_FROM_BASTIDOR_MM,
    SectionCheckPanel,
    build_web_rects,
)
from semi_beam.ui.numeric_delegate import TABLE_ERROR_BG


def _app():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _cell(panel: SectionCheckPanel, row: int, col: int) -> str:
    item = panel.tbl.item(row, col)
    return "" if item is None else panel.tbl.itemDelegateForIndex(panel.tbl.model().index(row, col)).displayText(item.text(), QLocale())


def _load_valid_row(panel: SectionCheckPanel, *, row: int = 0, x_mm: str = "1000", h_web_mm: str = "450", moment: str = "125000") -> None:
    panel.tbl.item(row, panel.COL_X).setText(x_mm)
    panel.tbl.item(row, panel.COL_HWEB).setText(h_web_mm)
    panel.set_moment_provider(lambda _x_mm: float(moment))


def _is_editable(panel: SectionCheckPanel, row: int, col: int) -> bool:
    item = panel.tbl.item(row, col)
    assert item is not None
    return bool(item.flags() & Qt.ItemIsEditable)


def test_section_panel_and_report_payload_use_raw_fs_when_display_rounds_to_limit(tmp_path, monkeypatch):
    _app()
    panel = SectionCheckPanel()
    panel.n_min.setValue(2.9)
    # F10: retain the near-limit acceptance/color test with a backed product.
    panel.cmb_t_top.setCurrentIndex(panel.cmb_t_top.findData("3/8"))
    panel.cmb_t_bot.setCurrentIndex(panel.cmb_t_bot.findData("3/8"))
    for combo in (panel.cmb_mat_top, panel.cmb_mat_bot, panel.cmb_mat_web):
        combo.setCurrentIndex(combo.findData("STR900MC"))
    _load_valid_row(panel)
    panel._recompute_all()

    base_fs = float(panel._collect_section_export_cards()[0]["governing_component"]["fs"])
    target_fs = 2.899
    target_moment = 125000.0 * base_fs / target_fs
    panel.set_moment_provider(lambda _x_mm: target_moment)
    panel._recompute_all()

    card = panel._collect_section_export_cards()[0]
    raw_fs = float(card["governing_component"]["fs"])
    _, _, row_ok = panel._collect_table_export_data()

    assert abs(raw_fs - target_fs) < 1e-12
    assert _cell(panel, 0, panel.COL_FS) == "2.90"
    assert float(panel.tbl.item(0, panel.COL_FS).text()) == raw_fs
    assert panel._row_flex_ok[0] is False
    assert panel.tbl.item(0, panel.COL_FS).background().color() == QColor(TABLE_ERROR_BG)
    assert row_ok[0] is False
    assert card["ok"] is False

    payload = panel.build_verification_export_payload(str(tmp_path), dpi=120)
    assert payload["row_ok"][0] is False
    assert payload["cards"][0]["ok"] is False

    figures = []
    real_figure = section_check_panel_module.plt.Figure

    def _capture_figure(*args, **kwargs):
        figure = real_figure(*args, **kwargs)
        figures.append(figure)
        return figure

    monkeypatch.setattr(section_check_panel_module.plt, "Figure", _capture_figure)
    jpg_path = tmp_path / "tabla.jpg"
    panel.export_table_jpg(str(jpg_path), dpi=120)

    assert jpg_path.exists()
    jpg_row_color = figures[0].axes[0].tables[0][(1, panel.COL_FS)].get_facecolor()[:3]
    assert jpg_row_color == (1.0, 0.82, 0.82)
    assert all(figures[0].axes[0].tables[0][(1, col)].get_facecolor()[:3] != jpg_row_color
               for col in range(panel.tbl.columnCount()) if col != panel.COL_FS)


def test_section_panel_editable_flags_survive_refresh_and_clear_results():
    _app()
    panel = SectionCheckPanel()
    expected_triggers = (
        QAbstractItemView.DoubleClicked
        | QAbstractItemView.EditKeyPressed
        | QAbstractItemView.AnyKeyPressed
        | QAbstractItemView.SelectedClicked
    )

    assert panel.tbl.editTriggers() == expected_triggers
    assert _is_editable(panel, 0, panel.COL_X) is True
    assert _is_editable(panel, 0, panel.COL_HWEB) is True
    assert panel._web_count_widgets[0].value() == 1
    assert panel.COL_X == 0
    assert panel.tbl.horizontalHeaderItem(0).text() == "x [mm]"
    assert _is_editable(panel, 0, panel.COL_M) is False
    assert _is_editable(panel, 0, panel.COL_FS) is False

    panel._web_count_widgets[0].setValue(2)
    assert panel._web_count_widgets[0].isEnabled()

    panel.set_moment_provider(lambda _x_mm: 125000.0)
    panel.tbl.item(0, panel.COL_X).setText("1000")
    panel.tbl.item(0, panel.COL_HWEB).setText("450")
    panel.refresh_results_from_context()

    assert panel.tbl.editTriggers() == expected_triggers
    assert _cell(panel, 0, panel.COL_X) == "1000"
    assert _cell(panel, 0, panel.COL_HWEB) == "450.00"
    assert panel._web_count_widgets[0].value() == 2
    assert _is_editable(panel, 0, panel.COL_X) is True
    assert _is_editable(panel, 0, panel.COL_HWEB) is True
    assert panel._web_count_widgets[0].isEnabled()
    assert _is_editable(panel, 0, panel.COL_M) is False
    assert _is_editable(panel, 0, panel.COL_FS) is False
    assert _is_editable(panel, 0, panel.COL_JX) is False

    panel.clear_results_only()

    assert panel.tbl.editTriggers() == expected_triggers
    assert _cell(panel, 0, panel.COL_X) == "1000"
    assert _cell(panel, 0, panel.COL_HWEB) == "450.00"
    assert panel._web_count_widgets[0].value() == 2
    assert _is_editable(panel, 0, panel.COL_X) is True
    assert _is_editable(panel, 0, panel.COL_HWEB) is True
    assert panel._web_count_widgets[0].isEnabled()
    assert _is_editable(panel, 0, panel.COL_M) is False
    assert _is_editable(panel, 0, panel.COL_FS) is False


def test_section_panel_defers_refresh_while_user_is_editing_input_cell(monkeypatch):
    _app()
    panel = SectionCheckPanel()
    panel._web_count_widgets[0].setValue(2)
    panel.tbl.item(0, panel.COL_X).setText("1000")
    panel.tbl.item(0, panel.COL_HWEB).setText("450")
    panel.set_moment_provider(lambda _x_mm: 125000.0)
    panel.tbl.item(0, panel.COL_M).setText("111")
    panel.tbl.setCurrentCell(0, panel.COL_X)
    monkeypatch.setattr(panel, "_is_user_editing_input_cell", lambda: True)

    panel.refresh_results_from_context()

    assert panel._pending_recompute_after_edit is True
    assert _cell(panel, 0, panel.COL_X) == "1000"
    assert _cell(panel, 0, panel.COL_HWEB) == "450.00"
    assert panel._web_count_widgets[0].value() == 2
    assert _cell(panel, 0, panel.COL_M) == "111"
    assert _cell(panel, 0, panel.COL_FS) == ""

    monkeypatch.setattr(panel, "_is_user_editing_input_cell", lambda: False)
    panel._flush_pending_recompute_after_edit()

    assert panel._pending_recompute_after_edit is False
    assert _cell(panel, 0, panel.COL_X) == "1000"
    assert _cell(panel, 0, panel.COL_HWEB) == "450.00"
    assert panel._web_count_widgets[0].value() == 2
    assert _cell(panel, 0, panel.COL_M) == "125000"
    assert _cell(panel, 0, panel.COL_FS)
    assert "ERR" not in _cell(panel, 0, panel.COL_FS)


def test_section_panel_thickness_combo_uses_cell_width_policy():
    _app()
    panel = SectionCheckPanel()
    combo = panel._tweb_widgets[0]

    assert combo.minimumWidth() == 0
    assert combo.maximumWidth() > 100000
    assert combo.sizePolicy().horizontalPolicy() == QSizePolicy.Expanding
    assert combo.currentData() == "1/4"


def test_section_panel_frame_reinforcement_options_are_available_and_disabled_by_default():
    _app()
    panel = SectionCheckPanel()

    options = {
        panel.cmb_frame_reinforcement_thickness.itemData(i)
        for i in range(panel.cmb_frame_reinforcement_thickness.count())
    }

    assert panel.chk_frame_reinforcement.text() == "Refuerzo de bastidor"
    assert options == {"3/16", "1/4", "5/16", "3/8"}
    assert panel.chk_frame_reinforcement.isChecked() is False
    assert panel.cmb_frame_reinforcement_thickness.isEnabled() is False

    panel.chk_bastidor_lateral.setChecked(True)
    panel.chk_frame_reinforcement.setChecked(True)

    assert panel.cmb_frame_reinforcement_thickness.isEnabled() is True


def test_section_panel_zero_moment_shows_no_flex_demand_without_chapon_error():
    _app()
    panel = SectionCheckPanel()
    panel.chk_chapon.setChecked(True)
    _load_valid_row(panel, moment="0")

    panel._recompute_all()

    fs_text = _cell(panel, 0, panel.COL_FS)
    assert fs_text == FLEX_NO_DEMAND_TEXT
    assert _cell(panel, 0, panel.COL_WREQ) == "0.00"
    assert _cell(panel, 0, panel.COL_SIGMAX) == "0"
    assert "ERR" not in fs_text
    assert "inf" not in fs_text.lower()
    assert "nan" not in fs_text.lower()
    assert not fs_text.replace(".", "", 1).isdigit()


def test_section_panel_composite_payload_includes_table_values():
    _app()
    panel = SectionCheckPanel()
    panel.chk_bastidor_lateral.setChecked(True)
    panel.chk_piso.setChecked(True)
    panel.chk_chapon.setChecked(True)
    _load_valid_row(panel, x_mm="1500")

    panel._recompute_all()
    cards = panel._collect_section_export_cards()

    assert cards
    table_values = cards[0]["table_values"]
    # Independent report values retain the pre-existing two-decimal format.
    def report_cell(col):
        return f"{float(panel.tbl.item(0, col).text()):.2f}".rstrip("0").rstrip(".")
    assert table_values == {
        "FS": report_cell(panel.COL_FS),
        "Jx_cm4": report_cell(panel.COL_JX),
        "ybar_cm": report_cell(panel.COL_YBAR),
        "cmax_cm": report_cell(panel.COL_CMAX),
        "Wdisp_cm3": report_cell(panel.COL_WCRIT),
        "Wnec_cm3": report_cell(panel.COL_WREQ),
        "Wcrit_cm3": report_cell(panel.COL_WCRIT),
        "Wreq_cm3": report_cell(panel.COL_WREQ),
        "sigma_max_kgcm2": report_cell(panel.COL_SIGMAX),
    }


def test_section_panel_err_chapon_when_context_missing():
    _app()
    panel = SectionCheckPanel()
    panel.chk_chapon.setChecked(True)
    panel.n_chapon_length.setValue(0.0)
    _load_valid_row(panel)

    panel._recompute_all()
    cards = panel._collect_section_export_cards()

    assert _cell(panel, 0, panel.COL_FS) == "ERR CHAPÓN"
    assert cards
    card = cards[0]
    assert card["chapon_context_error"] is True
    assert "chapon_length_mm" in card["chapon_context_missing_fields"]
    assert card["ok"] is False
    assert card["fs_text"] == "ERR CHAPÓN"


def test_section_panel_err_mat_when_component_material_missing(monkeypatch):
    _app()
    panel = SectionCheckPanel()
    original_material_sigma_by_id = panel._material_sigma_by_id

    def fake_material_sigma_by_id(mat_id: str):
        if str(mat_id or "").strip() == "SAE1010":
            return None
        return original_material_sigma_by_id(mat_id)

    monkeypatch.setattr(panel, "_material_sigma_by_id", fake_material_sigma_by_id)
    panel.chk_bastidor_lateral.setChecked(True)
    _load_valid_row(panel)

    panel._recompute_all()
    cards = panel._collect_section_export_cards()

    assert "Verificación incompleta" in _cell(panel, 0, panel.COL_FS)
    assert float(_cell(panel, 0, panel.COL_SIGMAX)) > 0  # Missing fy does not erase stress.
    assert cards
    card = cards[0]
    assert card["material_error"] is True
    assert card["missing_material_components"]
    assert card["ok"] is None
    assert "Verificación incompleta" in card["fs_text"]


def test_double_web_helper_builds_symmetric_web_rects():
    rects = build_web_rects(
        b_f_mm=127.0,
        t_web_mm=6.35,
        h_web_mm=450.0,
        y0_mm=12.7,
        web_count=2,
    )

    assert len(rects) == 2
    assert rects[0].x0_mm == -51.35
    assert rects[0].x0_mm + rects[0].b_mm == -45.0
    assert rects[1].x0_mm == 45.0
    assert rects[1].x0_mm + rects[1].b_mm == 51.35


def test_section_panel_imports_old_rows_without_double_web_fields():
    _app()
    panel = SectionCheckPanel()

    panel.import_state({"rows": [{"x_mm": "1000", "h_web_mm": "450", "t_web_in": "1/4"}]})

    assert panel._row_web_count(0) == 1
    assert panel.chk_frame_reinforcement.isChecked() is False
    assert panel.cmb_frame_reinforcement_thickness.currentData() == "1/4"


def test_section_panel_export_import_preserves_double_web_row_state():
    _app()
    panel = SectionCheckPanel()
    panel._web_count_widgets[0].setValue(2)

    state = panel.export_state()
    restored = SectionCheckPanel()
    restored.import_state(state)

    assert state["rows"][0]["web_count"] == 2
    assert restored._row_web_count(0) == 2


def test_section_panel_export_import_preserves_frame_reinforcement_state():
    _app()
    panel = SectionCheckPanel()
    panel.chk_frame_reinforcement.setChecked(True)
    idx = panel.cmb_frame_reinforcement_thickness.findData("3/8")
    assert idx >= 0
    panel.cmb_frame_reinforcement_thickness.setCurrentIndex(idx)

    state = panel.export_state()
    restored = SectionCheckPanel()
    restored.import_state(state)

    assert state["frame_reinforcement_enabled"] is True
    assert state["frame_reinforcement_thickness_in"] == "3/8"
    assert "inner_web_enabled" not in state
    assert restored.chk_frame_reinforcement.isChecked() is True
    assert restored.cmb_frame_reinforcement_thickness.currentData() == "3/8"


def test_section_panel_import_accepts_legacy_inner_web_state():
    _app()
    panel = SectionCheckPanel()

    panel.import_state({"inner_web_enabled": True, "inner_web_thickness_in": "3/8", "rows": []})

    assert panel.chk_frame_reinforcement.isChecked() is True
    assert panel.cmb_frame_reinforcement_thickness.currentData() == "3/8"


def test_section_panel_frame_reinforcement_fits_between_bastidor_flanges_and_changes_properties():
    _app()
    panel = SectionCheckPanel()
    panel.chk_bastidor_lateral.setChecked(True)
    base = panel._make_section(450.0, 0.25)

    panel.chk_frame_reinforcement.setChecked(True)
    idx = panel.cmb_frame_reinforcement_thickness.findData("5/16")
    assert idx >= 0
    panel.cmb_frame_reinforcement_thickness.setCurrentIndex(idx)
    reinforced = panel._make_section(450.0, 0.25)

    assert hasattr(reinforced, "rects")
    rects = [rect for rect in reinforced.rects if rect.label.endswith("refuerzo")]
    bastidor_rects = [
        rect
        for rect in reinforced.rects
        if rect.label.startswith("bastidor_") and rect.label.endswith("alma")
    ]
    assert len(rects) == 2
    assert len(bastidor_rects) == 2
    t = float(rects[0].b_mm)
    assert rects[0].h_mm == bastidor_rects[0].h_mm - 2.0 * 4.7625
    assert rects[1].h_mm == bastidor_rects[1].h_mm - 2.0 * 4.7625
    assert rects[0].x0_mm + rects[0].b_mm / 2.0 == -BASTIDOR_LATERAL_DISTANCIA_MM + FRAME_REINFORCEMENT_OFFSET_FROM_BASTIDOR_MM
    assert rects[1].x0_mm + rects[1].b_mm / 2.0 == BASTIDOR_LATERAL_DISTANCIA_MM - FRAME_REINFORCEMENT_OFFSET_FROM_BASTIDOR_MM
    assert t == rects[1].b_mm
    assert reinforced.props_mm()["Ix_mm4"] > base.props_mm()["Ix_mm4"]


def test_section_panel_frame_reinforcement_updates_fs_and_export_payload():
    _app()
    panel = SectionCheckPanel()
    panel.set_moment_provider(lambda _x_mm: 125000.0)
    panel.chk_bastidor_lateral.setChecked(True)
    _load_valid_row(panel)
    panel._recompute_all()
    base_jx = float(_cell(panel, 0, panel.COL_JX))
    base_fs = float(_cell(panel, 0, panel.COL_FS).split()[0])

    panel.chk_frame_reinforcement.setChecked(True)
    panel._recompute_all()
    reinforced_jx = float(_cell(panel, 0, panel.COL_JX))
    reinforced_fs = float(_cell(panel, 0, panel.COL_FS).split()[0])
    cards = panel._collect_section_export_cards()

    assert reinforced_jx > base_jx
    assert reinforced_fs > base_fs
    assert cards[0]["frame_reinforcement_enabled"] is True
    assert cards[0]["frame_reinforcement_offset_from_bastidor_mm"] == 40.0
    assert cards[0]["frame_reinforcement_thickness_in"] == "1/4"
    assert cards[0]["web_configuration_label"] == "1 alma + refuerzo de bastidor"


def test_section_panel_export_import_preserves_floor_width_without_structural_flag():
    _app()
    panel = SectionCheckPanel()
    panel.chk_piso.setChecked(True)
    panel.n_piso_width.setValue(1850.0)

    state = panel.export_state()

    assert state["include_piso"] is True
    assert state["piso_width_mm"] == 1850.0
    assert "piso_structural" not in state

    restored = SectionCheckPanel()
    restored.import_state({**state, "piso_structural": False})

    assert restored.chk_piso.isChecked() is True
    assert restored.n_piso_width.value() == 1850.0
    assert "piso_structural" not in restored.export_state()


def test_section_panel_import_uses_default_floor_width_when_missing():
    _app()
    panel = SectionCheckPanel()

    panel.import_state({"include_piso": True, "piso_structural": False})

    assert panel.chk_piso.isChecked() is True
    assert panel.n_piso_width.value() == 2430.0
    sec = panel._make_section(450.0, 0.25)
    piso_rects = [rect for rect in sec.rects if rect.label == "piso"]
    assert len(piso_rects) == 1
    assert piso_rects[0].b_mm == 2430.0


def test_section_panel_invalid_web_geometry_returns_error_state(monkeypatch):
    _app()
    panel = SectionCheckPanel()
    from dataclasses import replace
    from semi_beam.sections.longitudinal_profile import SectionGeometry
    original = SectionGeometry.make_base_section
    monkeypatch.setattr(SectionGeometry, "make_base_section", lambda self, h, t: replace(original(self, h, t), b_f_mm=90.))
    panel.set_moment_provider(lambda _x_mm: 125000.0)
    panel._web_count_widgets[0].setValue(2)
    panel.tbl.item(0, panel.COL_X).setText("1000")
    panel.tbl.item(0, panel.COL_HWEB).setText("450")

    panel._recompute_all()
    cards = panel._collect_section_export_cards()

    assert _cell(panel, 0, panel.COL_FS) == "ERR ALMA"
    assert cards[0]["fs_text"] == "ERR ALMA"
    assert cards[0]["ok"] is False
    assert cards[0]["web_geometry_error"]


def test_section_panel_valid_double_web_calculates_fs():
    _app()
    panel = SectionCheckPanel()
    panel.set_moment_provider(lambda _x_mm: 125000.0)
    panel._web_count_widgets[0].setValue(2)
    panel.tbl.item(0, panel.COL_X).setText("1000")
    panel.tbl.item(0, panel.COL_HWEB).setText("450")

    panel._recompute_all()

    fs_text = _cell(panel, 0, panel.COL_FS)
    assert fs_text
    assert "ERR" not in fs_text
    assert "indicativo" not in fs_text
    assert float(fs_text) > 0
    assert float(fs_text.split()[0]) > 0.0


def test_section_panel_double_web_disabled_preserves_existing_results():
    _app()
    base = SectionCheckPanel()
    base.set_moment_provider(lambda _x_mm: 125000.0)
    _load_valid_row(base)
    base._recompute_all()

    disabled = SectionCheckPanel()
    disabled.set_moment_provider(lambda _x_mm: 125000.0)
    _load_valid_row(disabled)
    disabled._recompute_all()

    assert _cell(disabled, 0, disabled.COL_FS) == _cell(base, 0, base.COL_FS)
    assert _cell(disabled, 0, disabled.COL_JX) == _cell(base, 0, base.COL_JX)
    assert _cell(disabled, 0, disabled.COL_WCRIT) == _cell(base, 0, base.COL_WCRIT)
