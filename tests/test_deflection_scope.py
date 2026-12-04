"""Scope policy: prove uniform geometry, never infer it from a load or two I samples."""
from dataclasses import replace

import pytest

from semi_beam.sections.longitudinal_profile import SectionGeometry, SectionStation, LongitudinalSectionProfile
from semi_beam.services.deflection_scope import historical_deflection_restriction


def profile(*, heights=(450, 450, 450), **geometry):
    return LongitudinalSectionProfile(
        SectionGeometry(.5, .5, **geometry),
        tuple(SectionStation(x, h, .25) for x, h in zip((0, 4000, 8000), heights)))


def restriction(p, *, prescribed=False, supports=(("k", 0), ("d", 4000), ("t", 8000))):
    return historical_deflection_restriction(
        active_supports=supports, prescribed=prescribed, profile=p,
        E_kgf_mm2=21000, domain_mm=(0, 8000))


@pytest.mark.parametrize("options", [{}, {"include_piso": True}, {"include_bastidor": True},
    {"include_bastidor": True, "include_frame_reinforcement": True},
    {"include_chapon": True, "chapon_end_mm": 8000},
    {"include_chapon": True, "chapon_end_mm": 9000}])
def test_valid_uniform_components_are_supported(options):
    assert restriction(profile(**options)) is None


@pytest.mark.parametrize("p", [
    profile(heights=(450, 500, 450)),  # Equal extreme inertias, different interior.
    profile(include_chapon=True, chapon_end_mm=4000),
    replace(profile(), stations=(SectionStation(0, 450, .25), SectionStation(4000, 450, .5), SectionStation(8000, 450, .25))),
])
def test_interior_variation_cannot_be_accredited_as_uniform(p):
    assert restriction(p).status == "unsupported_model"


@pytest.mark.parametrize("p", [None,
    replace(profile(), stations=(SectionStation(4000, 450, .25),)),
    replace(profile(), diagnostics=("Estación incompleta",)),
    replace(profile(), geometry=SectionGeometry(float('nan'), .5)),
    replace(profile(), stations=(SectionStation(100, 450, .25), SectionStation(8000, 450, .25))),
])
def test_unaccredited_profile_is_not_a_zero_or_a_failed_flecha_check(p):
    outcome = restriction(p)
    assert outcome.status == "invalid_profile"
    assert set(outcome.context()) == {"kind", "status", "reason"}


def test_prescriptions_require_more_than_uniform_ei_and_balance():
    assert restriction(profile(), prescribed=True).status == "unsupported_model"
    assert restriction(profile(), prescribed=True, supports=(("k", 0), ("t", 8000))) is None


def test_double_web_state_change_is_not_ignored():
    # Its validity is checked by the existing geometry, not patched here.
    p = replace(profile(), stations=(SectionStation(0, 450, .25),
        SectionStation(4000, 450, .25, 2), SectionStation(8000, 450, .25)))
    assert restriction(p) is not None
