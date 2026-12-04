"""Conservation captures made before extracting the widget (2026-11-16).

These numbers characterize existing behavior, not physical correctness.
Independent geometry references remain in test_composite_section_geometry.
"""
import numpy as np
import pytest
from PySide6.QtCore import QCoreApplication, QEvent, QTimer
from PySide6.QtWidgets import QApplication

from semi_beam.engine.deflection import compute_total_deflection
from semi_beam.ui.section_check_panel import SectionCheckPanel


@pytest.fixture
def panel():
    app = QApplication.instance() or QApplication([])
    widget = SectionCheckPanel()
    yield widget
    for timer in widget.findChildren(QTimer):
        timer.stop()
    widget.close()
    widget.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    app.processEvents()


def configure(panel, flags):
    panel.import_state({
        "t_top_in": "1/2", "t_bot_in": "3/8",
        "include_bastidor_lateral": flags[0], "include_piso": flags[1],
        "include_chapon": flags[2], "chapon_length_mm": 2000.0,
        "frame_reinforcement_enabled": flags[3],
        "rows": [
            {"x_mm": "3000", "h_web_mm": "300", "t_web_in": "3/16"},
            {"x_mm": "1000", "h_web_mm": "450", "t_web_in": "1/4",
             "double_web_enabled": True, "double_web_inner_face_offset_mm": 20},
            {"x_mm": "2000", "h_web_mm": "375", "t_web_in": "5/16",
             "double_web_enabled": True, "double_web_inner_face_offset_mm": 35},
            {"x_mm": "3000", "h_web_mm": "325", "t_web_in": "3/16"},
        ],
    })


BASELINE = [
    ((False, False, False, False), [491192874.21752334,491192874.21752334,491192874.21752334,418964428.08874553,348775955.1052312,348775818.0612702,348775651.75577277,273533653.5011101,212555649.43000576,184721053.71466097,184721053.71466097,184721053.71466097], [-0.022529144761086327,-0.049707070233740824,-0.029192804161444277], 34.00501399446073),
    ((False, False, False, True), [491192874.21752334,491192874.21752334,491192874.21752334,418964428.08874553,348775955.1052312,348775818.0612702,348775651.75577277,273533653.5011101,212555649.43000576,184721053.71466097,184721053.71466097,184721053.71466097], [-0.022529144761086327,-0.049707070233740824,-0.029192804161444277], 34.00501399446073),
    ((False, False, True, False), [491192874.21752334,788162155.7037748,788162155.7037748,671914654.5405544,560520448.5826946,560520232.1946511,348775651.75577277,273533653.5011101,212555649.43000576,184721053.71466097,184721053.71466097,184721053.71466097], [-0.017895336271134744,-0.04254067448279519,-0.026819984163639538], 45.53160565102272),
    ((False, False, True, True), [491192874.21752334,788162155.7037748,788162155.7037748,671914654.5405544,560520448.5826946,560520232.1946511,348775651.75577277,273533653.5011101,212555649.43000576,184721053.71466097,184721053.71466097,184721053.71466097], [-0.017895336271134744,-0.04254067448279519,-0.026819984163639538], 45.53160565102272),
    ((False, True, False, False), [756889769.3583045,756889769.3583045,756889769.3583045,646512184.8699677,539792900.9991024,539792692.9818988,539792452.5309305,428879403.57610667,335193174.8474909,287352512.9412282,287352512.9412282,287352512.9412282], [-0.014517680540254343,-0.0319562248618933,-0.018732039518355725], 40.87945887723096),
    ((False, True, False, True), [756889769.3583045,756889769.3583045,756889769.3583045,646512184.8699677,539792900.9991024,539792692.9818988,539792452.5309305,428879403.57610667,335193174.8474909,287352512.9412282,287352512.9412282,287352512.9412282], [-0.014517680540254343,-0.0319562248618933,-0.018732039518355725], 40.87945887723096),
    ((False, True, True, False), [756889769.3583045,1283243740.06347,1283243740.06347,1091355968.3530617,911302050.4640725,911301703.4820086,539792452.5309305,428879403.57610667,335193174.8474909,287352512.9412282,287352512.9412282,287352512.9412282], [-0.011260068416330855,-0.026928498106309824,-0.01706734069292845], 62.89450576954198),
    ((False, True, True, True), [756889769.3583045,1283243740.06347,1283243740.06347,1091355968.3530617,911302050.4640725,911301703.4820086,539792452.5309305,428879403.57610667,335193174.8474909,287352512.9412282,287352512.9412282,287352512.9412282], [-0.011260068416330855,-0.026928498106309824,-0.01706734069292845], 62.89450576954198),
    ((True, False, False, False), [544279797.4671354,544279797.4671354,544279797.4671354,462002446.3458233,382948095.8905678,382947942.37417364,382947762.4744569,301341979.5038059,234887375.68760663,205093183.38938203,205093183.38938203,205093183.38938203], [-0.02040974875957653,-0.04506163435258004,-0.0264228177546907], 31.59834956008879),
    ((True, False, False, True), [576858138.4556502,576858138.4556502,576858138.4556502,488133526.0634209,403306159.0113012,403305994.71239334,403305804.7310087,317053079.66404593,246754694.94672275,215229602.99623826,215229602.99623826,215229602.99623826], [-0.019350540868504674,-0.04277796205153708,-0.025115363579068364], 34.965073279418895),
    ((True, False, True, False), [544279797.4671354,898166254.5709758,898166254.5709758,760409692.2975111,630482581.3238673,630482330.6752968,382947762.4744569,301341979.5038059,234887375.68760663,205093183.38938203,205093183.38938203,205093183.38938203], [-0.016031557200568102,-0.03828724175391415,-0.024179791442757857], 39.645969843783256),
    ((True, False, True, True), [576858138.4556502,971860651.9860783,971860651.9860783,819360461.2504995,676620385.81141,676620111.3980643,403305804.7310087,317053079.66404593,246754694.94672275,215229602.99623826,215229602.99623826,215229602.99623826], [-0.015083749452711489,-0.036172192829588,-0.022928169087520066], 44.55721158452721),
    ((True, True, False, False), [778726432.8371707,778726432.8371707,778726432.8371707,664877248.7541826,555077247.4554127,555077033.795645,555076785.709398,440999784.50141037,345474826.4035679,297107945.2375977,297107945.2375977,297107945.2375977], [-0.014106857699321554,-0.03104708387827764,-0.01817938126482925], 41.303869482673186),
    ((True, True, False, True), [791489972.8171273,791489972.8171273,791489972.8171273,675243980.0445238,563303034.452452,563302816.8632548,563302563.30844,446987902.641889,350200602.7691039,301483303.94126725,301483303.94126725,301483303.94126725], [-0.01389819481676184,-0.030599423711710705,-0.017920283671690074], 41.413012650448636),
    ((True, True, True, False), [778726432.8371707,1338880422.0228024,1338880422.0228024,1136218247.0974884,946762865.3272145,946762500.9499645,555076785.709398,440999784.50141037,345474826.4035679,297107945.2375977,297107945.2375977,297107945.2375977], [-0.010881879341305065,-0.026072969441306784,-0.016532433675330548], 63.05664073214526),
    ((True, True, True, True), [791489972.8171273,1376218600.563029,1376218600.563029,1165852240.7429175,969641551.2856153,969641174.3870485,563302563.30844,446987902.641889,350200602.7691039,301483303.94126725,301483303.94126725,301483303.94126725], [-0.01067679787654595,-0.025631519263515652,-0.016275392232321134], 62.994563008016286),
]


@pytest.mark.parametrize("flags,inertias,displacements,fs", BASELINE)
def test_existing_profile_deflection_and_verification(panel, flags, inertias, displacements, fs):
    configure(panel, flags)
    x = [-1, 0, 1000, 1500, 1999.999, 2000, 2000.001, 2500,
         2999.999, 3000, 3000.001, 4000]
    # Relative roundoff tolerance: same arithmetic, I ~1e8 mm4.
    np.testing.assert_allclose(panel.build_inertia_profile_mm4(x), inertias, rtol=1e-13, atol=0)
    x = np.linspace(0, 4000, 600)
    result = compute_total_deflection(
        x, .1*x*(4000-x)/2, 21000, panel.build_inertia_profile_mm4(x), (0, 4000))
    np.testing.assert_allclose(result.v_load_mm[[100, 300, 500]], displacements,
                               rtol=1e-13, atol=1e-15)
    check = panel._compute_section_row_result(
        hweb=375, tweb_in=5/16, x_value=2000, m_value=125000,
        round_up_decimals=2, row_index=2)
    assert check["fs_final"] == pytest.approx(fs, rel=1e-13, abs=0)


def test_snapshot_independent_of_subsequent_widget_edits(panel):
    configure(panel, (True, True, True, True))
    snapshot = panel.section_profile_snapshot()
    x = np.linspace(0, 4000, 101)
    expected = snapshot.inertia_mm4(x)
    section = snapshot.section_at(1500)
    panel.tbl.item(1, panel.COL_HWEB).setText("200")
    panel.chk_piso.setChecked(False)
    panel.chk_chapon.setChecked(False)
    panel._web_count_widgets[1].setValue(1)
    np.testing.assert_array_equal(snapshot.inertia_mm4(x), expected)
    assert snapshot.section_at(1500) == section
    assert not np.array_equal(panel.build_inertia_profile_mm4(x), expected)


def test_legacy_skips_incomplete_row_but_ei_adapter_diagnoses_it(panel):
    panel.import_state({"rows": [
        {"x_mm": "0", "h_web_mm": "450", "t_web_in": "1/4"},
        {"x_mm": "600", "h_web_mm": "", "t_web_in": "1/4"},
        {"x_mm": "1200", "h_web_mm": "450", "t_web_in": "1/4"},
    ]})
    assert panel.build_inertia_profile_mm4([0, 600, 1200]) is not None
    snapshot = panel.section_profile_snapshot()
    assert any("Estación 2" in error for error in snapshot.diagnostics)
    with pytest.raises(ValueError, match="incompleta"):
        snapshot.prepare_ei(E_kgf_mm2=21000, domain_mm=(0, 1200))


def test_current_consumer_uses_profile_without_activating_variable_ei(panel, monkeypatch):
    from semi_beam.sections.longitudinal_profile import LongitudinalSectionProfile
    from semi_beam.engine import variable_ei
    configure(panel, (False, False, False, False))
    calls = []
    original = LongitudinalSectionProfile.inertia_mm4

    def capture(self, x):
        calls.append(self)
        return original(self, x)

    def forbidden(*args, **kwargs):
        pytest.fail("Current UI must not prepare or solve variable EI")

    monkeypatch.setattr(LongitudinalSectionProfile, "inertia_mm4", capture)
    monkeypatch.setattr(LongitudinalSectionProfile, "prepare_ei", forbidden)
    monkeypatch.setattr(variable_ei, "solve_three_support_variable_ei", forbidden)
    assert panel.build_inertia_profile_mm4([1500])[0] > 0
    assert len(calls) == 1


def test_missing_chapon_keeps_legacy_omission_but_strict_adapter_rejects(panel):
    panel.import_state({"include_chapon": True, "chapon_length_mm": 0, "rows": [
        {"x_mm": "0", "h_web_mm": "450", "t_web_in": "1/4"},
        {"x_mm": "1200", "h_web_mm": "450", "t_web_in": "1/4"},
    ]})
    snapshot = panel.section_profile_snapshot()
    assert snapshot.geometry.chapon_end_mm is None
    assert not snapshot.section_at(600).props_mm().get("includes_chapon", False)
    assert panel.build_inertia_profile_mm4([600])[0] > 0
    with pytest.raises(ValueError, match="Chapón"):
        snapshot.prepare_ei(E_kgf_mm2=21000, domain_mm=(0,1200))
