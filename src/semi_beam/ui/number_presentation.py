"""UI labels only. Never use these strings as calculation inputs."""
from decimal import Decimal
from math import ceil


def ceil_text(value, *, grouped=False):
    if value is None:
        return "-"
    try:
        number = Decimal(value.replace(",", ".")) if isinstance(value, str) else value
        integer = ceil(number)
    except (TypeError, ValueError, OverflowError, ArithmeticError):
        return str(value)
    return format(integer, ",").replace(",", ".") if grouped else str(integer)


def fixed_text(value):
    """Two decimals, nearest rounding, retaining the UI's decimal point."""
    if value is None:
        return "-"
    try:
        number = Decimal(str(value).replace(",", "."))
        return format(number, ".2f") if number.is_finite() else str(value)
    except (TypeError, ValueError, ArithmeticError):
        return str(value)


def integer_axes(ax):
    """Format ticks without changing locators, limits or curve coordinates."""
    from matplotlib.ticker import FuncFormatter
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: ceil_text(value)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: ceil_text(value)))


def section_axes(ax):
    """Section coordinates are dimensions, unlike longitudinal diagram axes."""
    from matplotlib.ticker import FuncFormatter
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: fixed_text(value)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: fixed_text(value)))


def reaction_notes_ui(notes, reactions):
    """Reformat known solver warnings from raw values, preserving other text."""
    replacements = {}
    for label, value in reactions.items():
        replacements[f"Advertencia: la reacción {label} resultó negativa ({value:g} kg)."] = (
            f"Advertencia: la reacción {label} resultó negativa ({ceil_text(value)} kg).")
        replacements[f"{label} negativa ({value:g} kgf), conservada en el modelo bilateral."] = (
            f"{label} negativa ({ceil_text(value)} kgf), conservada en el modelo bilateral.")
    return [replacements.get(note, note) for note in notes]
