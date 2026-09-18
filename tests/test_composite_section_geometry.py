import os
from itertools import combinations

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from semi_beam.sections.i_section import SectionRect
from semi_beam.ui.section_check_panel import SectionCheckPanel


@pytest.fixture
def panel():
    app = QApplication.instance() or QApplication([])
    widget = SectionCheckPanel()
    widget.import_state({
        "t_top_in": "1/2",
        "t_bot_in": "1/2",
        "rows": [
            {"x_mm": "1000", "h_web_mm": "450", "t_web_in": "1/4"},
            {"x_mm": "3000", "h_web_mm": "450", "t_web_in": "1/4"},
        ],
    })
    yield widget
    widget.close()
    widget.deleteLater()
    app.processEvents()


def _physical_union_properties(rects):
    """Independent oracle: integrate the union in horizontal strips."""
    edges = sorted({y for r in rects for y in (r.y0_mm, r.y1_mm)})
    area = first_moment = second_moment = 0.0
    for bottom, top in zip(edges, edges[1:]):
        mid = (bottom + top) / 2.0
        intervals = sorted(
            (r.x0_mm, r.x0_mm + r.b_mm) for r in rects
            if r.y0_mm < mid < r.y1_mm
        )
        merged = []
        for left, right in intervals:
            if merged and left <= merged[-1][1]:
                merged[-1][1] = max(right, merged[-1][1])
            else:
                merged.append([left, right])
        width = sum(right - left for left, right in merged)
        area += width * (top - bottom)
        first_moment += width * (top**2 - bottom**2) / 2.0
        second_moment += width * (top**3 - bottom**3) / 3.0
    return area, first_moment / area, second_moment - first_moment**2 / area


def test_reinforcement_requires_bastidor_in_geometry_and_report(panel):
    panel.chk_frame_reinforcement.setChecked(True)
    section = panel._make_section(450.0, 0.25)
    assert panel._include_frame_reinforcement_in_geometry() is False
    assert panel._frame_reinforcement_payload()["frame_reinforcement_enabled"] is False
    assert section.props_mm() == panel._make_base_section(450.0, 0.25).props_mm()
    assert panel.chk_frame_reinforcement.isEnabled() is False
    assert panel.cmb_frame_reinforcement_thickness.isEnabled() is False

    panel.chk_bastidor_lateral.setChecked(True)
    assert panel._include_frame_reinforcement_in_geometry() is True
    assert panel.cmb_frame_reinforcement_thickness.isEnabled() is True
    assert any(r.label.endswith("refuerzo") for r in panel._make_section(450.0, 0.25).rects)

    panel.chk_bastidor_lateral.setChecked(False)
    assert panel._include_frame_reinforcement_in_geometry() is False
    assert panel._make_section(450.0, 0.25).props_mm() == section.props_mm()
    assert panel._frame_reinforcement_payload()["frame_reinforcement_enabled"] is False


def test_imported_orphan_reinforcement_retains_choice_but_not_participation(panel):
    panel.import_state({"frame_reinforcement_enabled": True, "include_bastidor_lateral": False})
    assert panel.chk_frame_reinforcement.isChecked() is True
    assert panel._include_frame_reinforcement_in_geometry() is False
    assert panel._frame_reinforcement_payload()["frame_reinforcement_enabled"] is False


@pytest.mark.parametrize("height", [130.0, 170.0])
@pytest.mark.parametrize("thickness", ["3/16", "1/4", "5/16", "3/8"])
def test_bastidor_reinforcement_matches_physical_union(panel, height, thickness):
    panel.chk_bastidor_lateral.setChecked(True)
    panel.n_bastidor_lateral_altura.setValue(height)
    base = panel._make_section(450.0, 0.25)
    t_ref = 25.4 * float(thickness.split("/")[0]) / float(thickness.split("/")[1])
    top = panel._make_base_section(450.0, 0.25).H_mm
    # Original physical envelopes, including their four intersections with C flanges.
    envelopes = list(base.rects) + [
        SectionRect(center - t_ref / 2.0, top - height, t_ref, height)
        for center in (-1210.0, 1210.0)
    ]
    expected_area, expected_y, expected_i = _physical_union_properties(envelopes)
    assert sum(r.area_mm2 for r in envelopes) - expected_area == pytest.approx(4 * t_ref * 4.7625)

    panel.chk_frame_reinforcement.setChecked(True)
    panel.cmb_frame_reinforcement_thickness.setCurrentIndex(
        panel.cmb_frame_reinforcement_thickness.findData(thickness)
    )
    section = panel._make_section(450.0, 0.25)
    for a, b in combinations(section.rects, 2):
        width = max(0.0, min(a.x0_mm + a.b_mm, b.x0_mm + b.b_mm) - max(a.x0_mm, b.x0_mm))
        height_overlap = max(0.0, min(a.y1_mm, b.y1_mm) - max(a.y0_mm, b.y0_mm))
        assert width * height_overlap < 1e-8, (a.label, b.label)
    assert sum(r.area_mm2 for r in section.rects) == pytest.approx(expected_area, rel=1e-10)
    assert section.props_mm()["ybar_global_mm"] == pytest.approx(expected_y, rel=1e-10)
    assert section.props_mm()["Ix_mm4"] == pytest.approx(expected_i, rel=1e-10)


def test_unreinforced_reference_properties_are_unchanged(panel):
    base = panel._make_section(450.0, 0.25)
    assert base.props_mm()["ybar_global_mm"] == pytest.approx(237.7)
    assert 2 * base.props_mm()["Ix_mm4"] == pytest.approx(441835181.52133334)
    assert panel.build_inertia_profile_mm4([0, 1000, 2000, 3000, 4000]) == pytest.approx(
        np.full(5, 441835181.52133334)
    )
    panel.chk_bastidor_lateral.setChecked(True)
    section = panel._make_section(450.0, 0.25)
    assert sum(r.area_mm2 for r in section.rects) == pytest.approx(14643.1)
    assert section.props_mm()["ybar_global_mm"] == pytest.approx(263.52523850823945)
    assert section.props_mm()["Ix_mm4"] == pytest.approx(499567118.6791487)


@pytest.mark.parametrize("stations", [[1000, 3000], [1000], [3000]])
def test_chapon_profile_has_exact_local_limits_even_without_boundary_rows(panel, stations):
    panel.import_state({
        "include_chapon": True,
        "chapon_length_mm": 2000.0,
        "rows": [{"x_mm": str(x), "h_web_mm": "450", "t_web_in": "1/4"} for x in stations],
    })
    plain = 441835181.52133334
    reinforced = 691760222.0575912
    x = [-1.0, 0.0, 1000.0, 1999.999, 2000.0, 2000.001, 2500.0, 4000.0]
    # Preserve the verifier's existing inclusive endpoint convention for the plate.
    expected = [plain, reinforced, reinforced, reinforced, reinforced, plain, plain, plain]
    assert panel.build_inertia_profile_mm4(x) == pytest.approx(expected)


def test_double_web_profile_changes_at_station_without_artificial_taper(panel):
    panel._double_web_widgets[0].setChecked(True)
    panel.tbl.item(0, panel.COL_DOUBLE_WEB_OFFSET).setText("20")
    reinforced = 538275806.5213333
    plain = 441835181.52133334
    x = [1000.0, 2000.0, 2999.999, 3000.0, 3000.001, 4000.0]
    assert panel.build_inertia_profile_mm4(x) == pytest.approx(
        [reinforced, reinforced, reinforced, plain, plain, plain]
    )


def test_chapon_and_double_web_keep_separate_termination_stations(panel):
    panel.chk_chapon.setChecked(True)
    panel.n_chapon_length.setValue(2000.0)
    panel._double_web_widgets[0].setChecked(True)
    panel.tbl.item(0, panel.COL_DOUBLE_WEB_OFFSET).setText("20")
    both = panel._make_section(450.0, 0.25, station_mm=1000.0,
                               double_web_enabled=True, double_web_inner_face_offset_mm=20.0)
    both_i = both.props_mm()["Ix_mm4"]
    assert panel.build_inertia_profile_mm4([1000, 1999.999, 2000.001, 2999.999, 3000]) == pytest.approx(
        [both_i, both_i, 538275806.5213333, 538275806.5213333, 441835181.52133334]
    )


def _symmetric_twin_i(h, tw_mm, double_web=False):
    """Closed-form reference for the fixture's two beams with 127 x 12.7 flanges."""
    flange_i = 127.0 * 12.7**3 / 12.0 + 127.0 * 12.7 * (h / 2.0 + 12.7 / 2.0)**2
    return 2.0 * (2.0 * flange_i + (2 if double_web else 1) * tw_mm * h**3 / 12.0)


@pytest.mark.parametrize("end_thickness", ["1/4", "3/16"])
def test_taper_interpolates_dimensions_and_recalculates_inertia(panel, end_thickness, monkeypatch):
    panel.tbl.item(1, panel.COL_HWEB).setText("300")
    panel._tweb_widgets[1].setCurrentIndex(panel._tweb_widgets[1].findData(end_thickness))
    end_tw = 6.35 if end_thickness == "1/4" else 4.7625
    xs = np.linspace(1000.0, 3000.0, 21)
    h = np.linspace(450.0, 300.0, 21)
    tw = np.linspace(6.35, end_tw, 21)
    expected = _symmetric_twin_i(h, tw)
    sections = {}
    original = panel._make_section

    def capture(h_web_mm, t_web_in, **kwargs):
        section = original(h_web_mm, t_web_in, **kwargs)
        sections[kwargs["station_mm"]] = section
        return section

    monkeypatch.setattr(panel, "_make_section", capture)
    actual = panel.build_inertia_profile_mm4(xs)
    np.testing.assert_allclose(actual, expected, rtol=1e-12)
    # Reject interpolation of I itself, including at the interval midpoint.
    assert actual[10] != pytest.approx((expected[0] + expected[-1]) / 2.0, rel=1e-4)
    middle = sections[2000.0]
    rects = panel._base_component_rects(middle)
    assert 2 * sum(r.area_mm2 for r in rects) == pytest.approx(2 * (2 * 127 * 12.7 + tw[10] * 375))
    assert middle.props_mm()["ybar_global_mm"] == pytest.approx((375 + 2 * 12.7) / 2)
    assert middle.h_web_mm == pytest.approx(375)
    assert middle.t_web_mm == pytest.approx(tw[10])


def test_profile_sorts_stations_and_keeps_last_duplicate_row(panel):
    panel.import_state({"rows": [
        {"x_mm": "3000", "h_web_mm": "300", "t_web_in": "1/4"},
        {"x_mm": "1000", "h_web_mm": "450", "t_web_in": "1/4"},
        {"x_mm": "3000", "h_web_mm": "350", "t_web_in": "1/4"},
    ]})
    second = 2 * panel._make_base_section(350.0, 0.25).props_mm()["Ix_mm4"]
    assert panel.build_inertia_profile_mm4([4000, 3000, 2000, 0]) == pytest.approx(
        [second, second, _symmetric_twin_i(400.0, 6.35), 441835181.52133334]
    )


@pytest.mark.parametrize("bastidor,piso", [(False, False), (True, False), (False, True), (True, True)])
def test_uniform_sections_without_local_reinforcements_keep_existing_profile(panel, bastidor, piso):
    panel.chk_bastidor_lateral.setChecked(bastidor)
    panel.chk_piso.setChecked(piso)
    section = panel._make_section(450.0, 0.25)
    expected = section.props_mm()["Ix_mm4"] * panel._calculation_n_beams(section)
    assert panel.build_inertia_profile_mm4([0, 1000, 2500, 3000, 4000]) == pytest.approx([expected] * 5)


def test_taper_is_continuous_at_interior_points_and_section_stations(panel):
    panel.import_state({"rows": [
        {"x_mm": "1000", "h_web_mm": "450", "t_web_in": "1/4"},
        {"x_mm": "2000", "h_web_mm": "350", "t_web_in": "3/16"},
        {"x_mm": "3000", "h_web_mm": "300", "t_web_in": "1/4"},
    ]})
    for center in (1000.0, 1500.0, 2000.0, 2500.0, 3000.0):
        xs = [center - 1e-4, center, center + 1e-4]
        values = panel.build_inertia_profile_mm4(xs)
        np.testing.assert_allclose(values, [values[1]] * 3, rtol=1e-6)
    assert panel.build_inertia_profile_mm4([1500])[0] > panel.build_inertia_profile_mm4([2500])[0]


def test_chapon_ends_abruptly_inside_taper_with_recomputed_centroid(panel):
    panel.tbl.item(1, panel.COL_HWEB).setText("300")
    panel.chk_chapon.setChecked(True)
    panel.n_chapon_length.setValue(2000.0)
    xs = np.array([1500.0, 1999.999, 2000.0, 2000.001, 2500.0])
    actual = panel.build_inertia_profile_mm4(xs)
    expected = []
    for x in xs:
        h = 450.0 + (x - 1000.0) / 2000.0 * (300.0 - 450.0)
        base_area = 2 * (2 * 127 * 12.7 + 6.35 * h)
        base_y = h / 2 + 12.7
        ix = _symmetric_twin_i(h, 6.35)
        if x <= 2000.0:
            plate_area, plate_y = 1050 * 6.35, -6.35 / 2
            ybar = (base_area * base_y + plate_area * plate_y) / (base_area + plate_area)
            ix += base_area * (base_y - ybar)**2 + 1050 * 6.35**3 / 12 + plate_area * (plate_y - ybar)**2
        expected.append(ix)
    np.testing.assert_allclose(actual, expected, rtol=1e-12)
    assert actual[1] == pytest.approx(actual[2], rel=1e-6)
    assert actual[2] > 1.2 * actual[3]


@pytest.mark.parametrize("enabled_left", [True, False])
def test_double_web_activation_jumps_while_base_dimensions_taper(panel, enabled_left):
    panel.import_state({"rows": [
        {"x_mm": "1000", "h_web_mm": "450", "t_web_in": "1/4",
         "double_web_enabled": enabled_left, "double_web_inner_face_offset_mm": 20.0},
        {"x_mm": "3000", "h_web_mm": "300", "t_web_in": "3/16",
         "double_web_enabled": not enabled_left, "double_web_inner_face_offset_mm": 30.0},
    ]})
    xs = np.array([1500.0, 2999.999, 3000.0, 3000.001])
    h = np.interp(xs, [1000, 3000], [450, 300])
    tw = np.interp(xs, [1000, 3000], [6.35, 4.7625])
    expected = [_symmetric_twin_i(hi, ti, enabled_left if x < 3000 else not enabled_left)
                for x, hi, ti in zip(xs, h, tw)]
    actual = panel.build_inertia_profile_mm4(xs)
    np.testing.assert_allclose(actual, expected, rtol=1e-12)
    assert abs(actual[1] - actual[2]) > 1e7


def test_double_web_offset_tapers_only_between_active_stations(panel, monkeypatch):
    panel.import_state({"rows": [
        {"x_mm": "1000", "h_web_mm": "450", "t_web_in": "1/4",
         "double_web_enabled": True, "double_web_inner_face_offset_mm": 20.0},
        {"x_mm": "3000", "h_web_mm": "300", "t_web_in": "3/16",
         "double_web_enabled": True, "double_web_inner_face_offset_mm": 40.0},
    ]})
    sections = {}
    original = panel._make_section

    def capture(h_web_mm, t_web_in, **kwargs):
        section = original(h_web_mm, t_web_in, **kwargs)
        sections[kwargs["station_mm"]] = section
        return section

    monkeypatch.setattr(panel, "_make_section", capture)
    panel.build_inertia_profile_mm4([2000])
    webs = [r for r in sections[2000].rects if r.label.startswith("viga_izq_alma")]
    assert webs[1].x0_mm - webs[0].x0_mm - webs[0].b_mm == pytest.approx(60.0)
