"""Shared position labels; presentation never changes the mechanical value."""
from decimal import Decimal
from math import isfinite


def format_position_mm(value: float) -> str:
    """Spanish decimal/group separators, retaining 15 significant display digits."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "-"
    if not isfinite(number):
        return "-"
    text = format(Decimal(format(number, ".15g")), "f")
    whole, _, fraction = text.partition(".")
    grouped = format(int(whole), ",").replace(",", ".")
    if text.startswith("-") and not grouped.startswith("-"):
        grouped = "-" + grouped
    fraction = fraction.rstrip("0")
    return grouped + ("," + fraction if fraction else "")
