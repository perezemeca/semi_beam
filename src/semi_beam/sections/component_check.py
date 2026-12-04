"""Shared numeric component flexure checks; no Qt or presentation rounding."""
from __future__ import annotations

import math
from dataclasses import replace
from typing import Any, Optional

from semi_beam.sections.flex_check import M_ZERO_TOL_KGCM
from semi_beam.sections.i_section import ISection, CompositeSection, SectionRect
from semi_beam.materials.applicability import resolve_applicability, thickness_dimension


def component_material_for_rect(rect_label: str, material_ids) -> tuple[str, str]:
    label = str(rect_label or "")
    if label.startswith("bastidor"):
        return "Bastidor lateral", "SAE1010"
    if label.startswith("piso"):
        return "Piso", material_ids["piso"]
    if label.startswith("chapon"):
        return "Chapón", "SAE1010"
    if label.endswith("ala_sup"):
        return "Viga principal - ala superior", material_ids["top"]
    if label.endswith("ala_inf"):
        return "Viga principal - ala inferior", material_ids["bot"]
    if label.endswith("alma") or "_alma" in label:
        return "Viga principal - alma", material_ids["web"]
    return "Viga principal", material_ids["web"]

def base_component_rects(sec: ISection) -> list[SectionRect]:
    b = float(sec.b_f_mm)
    tw = float(sec.t_web_mm)
    return [
        SectionRect(0.0, 0.0, b, sec.t_bot_mm, "base_ala_inf"),
        SectionRect(b / 2.0 - tw / 2.0, sec.t_bot_mm, tw, sec.h_web_mm, "base_alma"),
        SectionRect(0.0, sec.t_bot_mm + sec.h_web_mm, b, sec.t_top_mm, "base_ala_sup"),
    ]

def component_flex_checks(
    sec: ISection | CompositeSection,
    M_kgcm: Optional[float],
    *, n_beams: int, material_ids, admissibles, material_records=None,
) -> list[dict[str, Any]]:
    """Evaluate every active component with its defined strength."""
    if M_kgcm is None:
        return []
    no_flex_demand = abs(M_kgcm) <= M_ZERO_TOL_KGCM

    props = sec.props_mm()
    ybar_global_mm = float(props.get("ybar_global_mm", props.get("ybar_mm", 0.0)))
    y_min_mm = float(props.get("y_min_mm", 0.0))
    ix_total_cm4 = (
        float(props["Ix_mm4"])
        * float((1 if isinstance(sec, CompositeSection) else n_beams))
        / (10.0 ** 4)
    )
    if ix_total_cm4 <= 0.0:
        return []

    rects = list(sec.rects) if isinstance(sec, CompositeSection) else base_component_rects(sec)
    groups: dict[tuple[str, str], dict[str, Any]] = {}
    for rect in rects:
        component, material_id = component_material_for_rect(rect.label, material_ids)
        key = (component, material_id)
        item = groups.setdefault(
            key,
            {
                "component": component,
                "material": material_id,
                "y_inf_mm": float(rect.y0_mm),
                "y_sup_mm": float(rect.y1_mm),
                "pieces": [],
            },
        )
        item["y_inf_mm"] = min(float(item["y_inf_mm"]), float(rect.y0_mm))
        item["y_sup_mm"] = max(float(item["y_sup_mm"]), float(rect.y1_mm))
        if material_records is not None:
            resolution = resolve_applicability(
                material_records.get(material_id), rect.label,
                float(getattr(rect, thickness_dimension(rect.label))), width_mm=float(rect.b_mm))
            record = material_records.get(material_id)
            if record is not None and admissibles.get(material_id) != record.sigma_adm_kgcm2:
                resolution = replace(resolution, accredited=False,
                    reasons=(*resolution.reasons, "Fluencia utilizada distinta del registro de material"))
            item["pieces"].append((rect, resolution))

    checks: list[dict[str, Any]] = []
    for item in groups.values():
        y_inf = float(item["y_inf_mm"])
        y_sup = float(item["y_sup_mm"])
        c_mm = max(abs(y_inf - ybar_global_mm), abs(y_sup - ybar_global_mm))
        c_cm = c_mm / 10.0
        sigma_calc = 0.0 if no_flex_demand else abs(float(M_kgcm)) * c_cm / max(ix_total_cm4, 1e-12)
        sigma_adm = admissibles.get(str(item["material"]))
        fs = math.inf if no_flex_demand else (None if sigma_adm is None else float(sigma_adm) / max(sigma_calc, 1e-12))
        pieces = []
        for rect, resolution in item["pieces"]:
            piece_c = max(abs(rect.y0_mm-ybar_global_mm), abs(rect.y1_mm-ybar_global_mm))/10.0
            stress = 0.0 if no_flex_demand else abs(float(M_kgcm))*piece_c/max(ix_total_cm4, 1e-12)
            piece_fy = (resolution.effective_fy_kgcm2 if resolution.effective_fy_kgcm2 is not None
                        else sigma_adm)
            piece_fs = math.inf if no_flex_demand else (None if piece_fy is None else float(piece_fy)/max(stress, 1e-12))
            pieces.append({**resolution.to_dict(), "diagnostic": resolution.description(),
                           "sigma_calc_kgcm2": stress, "sigma_adm_kgcm2": piece_fy,
                           "cmax_cm": piece_c, "fs": piece_fs})
        if pieces and any(p[1].effective_fy_kgcm2 is not None for p in item["pieces"]):
            governing = min(pieces, key=lambda p: p["fs"] if p["fs"] is not None else -math.inf)
            sigma_adm, sigma_calc, fs, c_cm = (governing[k] for k in
                ("sigma_adm_kgcm2", "sigma_calc_kgcm2", "fs", "cmax_cm"))
        strength_valid = sigma_adm is not None and math.isfinite(sigma_adm) and sigma_adm > 0
        valid = strength_valid and all(not p[1].reasons for p in item["pieces"])
        if not strength_valid:
            fs = None
        checks.append(
            {
                "component": item["component"],
                "material": item["material"],
                "y_inf_cm": (y_inf - y_min_mm) / 10.0,
                "y_sup_cm": (y_sup - y_min_mm) / 10.0,
                "cmax_cm": c_cm,
                "sigma_calc_kgcm2": sigma_calc,
                "sigma_adm_kgcm2": sigma_adm,
                "fs": fs,
                "wreq_cm3": 0.0 if no_flex_demand else (None if sigma_adm is None else abs(float(M_kgcm)) / max(float(sigma_adm), 1e-12)),
                "wdisp_cm3": ix_total_cm4 / max(c_cm, 1e-12),
                "no_flex_demand": no_flex_demand,
                "valid": valid,
                "accredited": valid,  # Legacy field, no documentary gate.
                "verified_fs": fs,  # Legacy alias of the same governing number.
                "pieces": pieces,
                "diagnostics": [p[1].description() for p in item["pieces"] if not p[1].accredited],
            }
        )

    def _sort_key(row: dict[str, Any]) -> tuple[float, str]:
        fs = row.get("fs")
        return (float(fs) if fs is not None else float("inf"), str(row.get("component", "")))

    return sorted(checks, key=_sort_key)

