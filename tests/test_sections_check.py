from semi_beam.sections.check import check_sections
from semi_beam.sections.i_section import ISection


def test_legacy_section_check_uses_current_critical_section_modulus():
    section = ISection(
        b_f_mm=127.0,
        t_top_mm=12.7,
        t_bot_mm=12.7,
        h_web_mm=450.0,
        t_web_mm=6.35,
    )
    props = section.props_mm()

    row = check_sections(
        section=section,
        sections_input=[(1000.0, 3536790.0)],
        sigma_adm_kgcm2=3600.0,
        ceil_decimals=8,
        n_beams=2,
    )[0]

    expected_wd_cm3 = 2.0 * props["Wcrit_mm3"] / 1e3
    assert abs(row.Wd_cm3 - expected_wd_cm3) < 1e-8
    assert abs(row.n - row.Wd_cm3 / row.Wn_cm3) < 1e-8
