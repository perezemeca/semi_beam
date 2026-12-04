"""F09: accepted forms and strict regressions against silent value changes."""
import math
import pytest
from semi_beam.ui.number_parsing import try_parse_user_float


@pytest.mark.parametrize("text,expected", [
    ("12,5", 12.5), ("12.5", 12.5), ("-12,5", -12.5),
    ("+12.5", 12.5), (" .5 ", .5), ("0", 0), ("-0", 0),
    ("1.234", 1.234), ("1,234", 1.234),
])
def test_unambiguous_decimal_forms(text, expected):
    assert try_parse_user_float(text) == expected


@pytest.mark.parametrize("text", ["", " ", "-", ".", "-.", "nan", "NaN", "inf", "-inf", "Infinity"])
def test_empty_partial_and_named_nonfinite_forms_are_unavailable(text):
    assert try_parse_user_float(text) is None


@pytest.mark.parametrize("text,expected", [
    ("1e3", 1000.), ("1E+3", 1000.), ("1e-10", 1e-10),
    ("-1.2e-3", -.0012), ("1,2e3", 1200.),
])
def test_scientific_notation_is_rejected(text, expected):
    actual = try_parse_user_float(text)
    assert actual is None, (text, actual)


@pytest.mark.parametrize("text", [
    "1.234,50", "1,234.50", "1 234", "12 kg", "P=12", "--12", "12-3", "12/3", "NaN123",
])
def test_ambiguous_or_decorated_number_is_not_silently_cleaned(text):
    assert try_parse_user_float(text) is None, (text, try_parse_user_float(text))


def test_unicode_minus_is_preserved_or_rejected():
    actual = try_parse_user_float("\N{MINUS SIGN}12")
    assert actual is None


def test_nonnegative_policy_does_not_turn_negative_into_positive():
    assert try_parse_user_float("-12", allow_negative=False) is None


def test_overflow_is_rejected():
    actual = try_parse_user_float("9"*400)
    assert actual is None
