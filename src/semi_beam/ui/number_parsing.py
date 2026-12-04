from __future__ import annotations

import math
import re
from decimal import Decimal
from typing import Optional


NUMBER_INPUT_HELP = (
    "Ingrese un entero (sin separadores de miles), sin exponentes ni unidades. "
    "Corrija el texto marcado antes de calcular."
)
_DECIMAL = re.compile(r"[+-]?(?:[0-9]+(?:[.,][0-9]*)?|[.,][0-9]+)")


def number_input_help(decimal_places=0):
    if not decimal_places:
        return NUMBER_INPUT_HELP
    return (f"Ingrese un número con hasta {decimal_places} decimales (coma o punto), "
            "sin separadores de miles, exponentes ni unidades. Corrija el texto marcado antes de calcular.")


def try_parse_user_number(text, *, decimal_places=0, allow_negative=True):
    """Validate explicit edits; imported values use the unrestricted float parser."""
    if not decimal_places:
        return try_parse_user_integer(text, allow_negative=allow_negative)
    raw = str(text if text is not None else "").strip()
    if re.fullmatch(rf"[+-]?(?:[0-9]+(?:[.,][0-9]{{0,{decimal_places}}})?|[.,][0-9]{{1,{decimal_places}}})", raw) is None:
        return None
    return try_parse_user_float(raw, allow_negative=allow_negative)


def try_parse_user_integer(text: str, *, allow_negative=True):
    """Manual edits only; imported numeric values retain the float grammar."""
    raw = str(text if text is not None else "").strip()
    if re.fullmatch(r"[+-]?[0-9]+", raw) is None:
        return None
    return try_parse_user_float(raw, allow_negative=allow_negative)


def numeric_text(value) -> str:
    """Render internal/JSON numbers without applying the manual text grammar.

    Strings remain strings: this does not repair malformed saved input.
    Decimal(str(...)) expands float scientific representations without rounding.
    """
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return format(Decimal(str(value)), "f")
    return "" if value is None else str(value)


def normalize_decimal_text(text: str, allow_negative: bool = True) -> str:
    raw = str(text if text is not None else "")
    if try_parse_user_float(raw, allow_negative=allow_negative) is None:
        return raw
    return raw.strip().replace(",", ".")


def try_parse_user_float(text: str, *, allow_negative: bool = True) -> Optional[float]:
    raw = str(text if text is not None else "").strip()
    if _DECIMAL.fullmatch(raw) is None:
        return None
    try:
        value = float(raw.replace(",", "."))
    except (ValueError, OverflowError):
        return None
    if not math.isfinite(value) or (not allow_negative and value < 0.0):
        return None
    return value


def parse_user_float(text: str, *, allow_negative: bool = True) -> float:
    value = try_parse_user_float(text, allow_negative=allow_negative)
    if value is None:
        raise ValueError(f"No se pudo interpretar como numero: {text!r}")
    return float(value)


def normalize_line_edit_text(line_edit, *, allow_negative: bool = True) -> None:
    before = line_edit.text() or ""
    after = normalize_decimal_text(before, allow_negative=allow_negative)
    if after == before:
        return

    old_cursor = int(line_edit.cursorPosition())
    normalized_before_cursor = normalize_decimal_text(before[:old_cursor], allow_negative=allow_negative)
    new_cursor = min(len(after), len(normalized_before_cursor))

    blocked = line_edit.blockSignals(True)
    try:
        line_edit.setText(after)
        line_edit.setCursorPosition(new_cursor)
    finally:
        line_edit.blockSignals(blocked)
