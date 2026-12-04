"""Web count and legacy row compatibility; all dimensions are millimetres."""
from copy import deepcopy
from math import isfinite

WEB_CLEAR_GAP_MM = 90.0
WEB_INNER_FACE_MM = WEB_CLEAR_GAP_MM / 2.0


def validate_web_count(value):
    if type(value) is not int or value not in (1, 2, 3):
        raise ValueError("Alma debe ser un entero entre 1 y 3.")
    return value


def row_web_count(row):
    if 'web_count' in row:
        return validate_web_count(row['web_count'])
    old = row.get('double_web_enabled', False)
    if isinstance(old, str):
        tokens = {'true': True, 'false': False, '1': True, '0': False}
        if old.strip().lower() not in tokens:
            raise ValueError("Indicador antiguo de alma inválido.")
        old = tokens[old.strip().lower()]
    if type(old) is not bool:
        raise ValueError("Indicador antiguo de alma inválido.")
    return 2 if old else 1


def normalize_section_webs(state, warnings=None):
    """Validate before mutation; discard old spacing only at the input boundary."""
    result = deepcopy(state)
    if not isinstance(result, dict):
        return result
    rows = result.get('rows')
    if not isinstance(rows, list):
        return result
    for index, row in enumerate(rows, 1):
        if not isinstance(row, dict):
            continue  # The owning format validates its remaining structure.
        count = row_web_count(row)
        if 'web_count' not in row and count == 2:
            old = row.get('double_web_inner_face_offset_mm')
            try:
                offset = float(old) if not isinstance(old, bool) else float('nan')
            except (TypeError, ValueError):
                offset = float('nan')
            if not isfinite(offset) or offset != WEB_INNER_FACE_MM:
                if warnings is not None:
                    warnings.append(f"Sección {index}: separación interior de almas normalizada a 90 mm.")
        row['web_count'] = count
        for key in ('double_web_enabled', 'double_web_inner_face_offset_mm', 'double_web_clear_gap_mm'):
            row.pop(key, None)
    return result


def study_web_warnings(payload):
    warnings = []
    tabs = payload.get('tabs', {})
    if not isinstance(tabs, dict):
        return warnings
    for name, tab in tabs.items():
        if isinstance(tab, dict):
            messages = []
            normalize_section_webs(tab.get('section_panel'), messages)
            warnings.extend(f"{name} · {message}" for message in messages)
    return warnings


def web_migration_notice(warnings):
    return (f"Separación interior de almas normalizada a 90 mm en {len(warnings)} sección(es)."
            if warnings else "")
