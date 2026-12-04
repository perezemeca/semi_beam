from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict
from semi_beam.sections.web_configuration import study_web_warnings


STUDY_FILE_VERSION = 5
HISTORICAL_REACTION_MODEL = "historical"
VARIABLE_EI_REACTION_MODEL = "rigid_variable_ei"


def required_study_version(payload: Dict[str, Any]) -> int:
    tabs = payload.get("tabs", {})
    reactions = tabs.get("reacciones", {}) if isinstance(tabs, dict) else {}
    model = reactions.get("reaction_model", HISTORICAL_REACTION_MODEL) if isinstance(reactions, dict) else HISTORICAL_REACTION_MODEL
    if model not in (HISTORICAL_REACTION_MODEL, VARIABLE_EI_REACTION_MODEL):
        raise ValueError(f"Modelo de reacciones no soportado: {model}.")
    study_web_warnings(payload)  # Validate all web counts before any tab is imported.
    if isinstance(tabs, dict) and any(
        isinstance(row, dict) and 'web_count' in row
        for tab in tabs.values() if isinstance(tab, dict)
        for row in (tab.get('section_panel') or {}).get('rows', [])
    ):
        return 5  # Older readers would silently replace 2/3 webs with a single web.
    if isinstance(tabs, dict) and any(
        isinstance(tab, dict) and tab.get("working_xt_mm") is not None
        for tab in tabs.values()
    ):
        return 4
    # Older readers would silently discard the independent coupling limit and
    # provenance. Keep old files readable; only nonempty new metadata needs v3.
    if isinstance(tabs, dict) and any(
        isinstance(tab, dict) and any((tab.get("design_context") or {}).values())
        for tab in tabs.values()
    ):
        return 3
    return 2 if model == VARIABLE_EI_REACTION_MODEL else 1


def save_study_file(path: str | Path, payload: Dict[str, Any]) -> None:
    data = dict(payload or {})
    data["version"] = max(int(data.get("version", 1)), required_study_version(data))
    out_path = Path(path)
    out_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def load_study_file(path: str | Path) -> Dict[str, Any]:
    in_path = Path(path)
    raw = json.loads(in_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("El archivo de estudio no contiene un objeto JSON válido.")
    version = raw.get("version", 1)
    if int(version) > STUDY_FILE_VERSION:
        raise ValueError(
            f"Versión de estudio no soportada: {version}. "
            f"Versión máxima compatible: {STUDY_FILE_VERSION}."
        )
    raw["version"] = int(version)
    if raw["version"] < required_study_version(raw):
        raise ValueError("Los datos del estudio requieren una versión superior: EI variable >=2; controles/trazabilidad >=3; posición de trabajo >=4; cantidad de almas >=5.")
    return raw
