"""Existing section shear check, extracted unchanged for Qt-free reuse."""
import math
from typing import Optional, Dict, Any
from .i_section import ISection, CompositeSection
from .component_check import component_flex_checks
from semi_beam.materials.applicability import assess_checks


def shear_check_data(
    sec: ISection | CompositeSection, v_kg: Optional[float],
    sigma_web_adm_kgcm2: Optional[float], *, n_beams, material_ids,
    admissibles, material_records,
) -> Dict[str, Any]:
    result = shear_numeric_data(sec, v_kg, sigma_web_adm_kgcm2, n_beams=n_beams)
    checks = [dict(c, fs=result["fs_shear"], verified_fs=result["fs_shear"],
                   no_flex_demand=v_kg == 0) for c in component_flex_checks(
                       sec, 0.0, n_beams=n_beams, material_ids=material_ids,
                       admissibles=admissibles, material_records=material_records)
              if c["component"] == "Viga principal - alma"]
    # Existing shear acceptance is FS >= 1, separate from flexure n_min.
    assessment = assess_checks(checks, 1.0)
    if v_kg is None:
        assessment.update(ok=None, status="Verificación incompleta", complete=False)
    result["assessment"] = assessment
    return result


def shear_numeric_data(
    sec: ISection | CompositeSection, v_kg: Optional[float],
    sigma_web_adm_kgcm2: Optional[float], *, n_beams,
) -> Dict[str, Any]:
    if isinstance(sec, CompositeSection):
        return composite_shear_numeric_data(sec, v_kg, sigma_web_adm_kgcm2)

    props = sec.props_mm()
    ybar_mm = float(props["ybar_mm"])
    h_total_mm = float(props["H_mm"])
    layers = [
        (0.0, float(sec.t_bot_mm), float(sec.b_f_mm)),
        (float(sec.t_bot_mm), float(sec.t_bot_mm + sec.h_web_mm), float(sec.t_web_mm)),
        (float(sec.t_bot_mm + sec.h_web_mm), h_total_mm, float(sec.b_f_mm)),
    ]

    q_mm3 = 0.0
    for y0, y1, width_mm in layers:
        ya = max(ybar_mm, y0)
        yb = min(h_total_mm, y1)
        if yb <= ya:
            continue
        area_mm2 = width_mm * (yb - ya)
        y_centroid_mm = 0.5 * (ya + yb)
        q_mm3 += area_mm2 * (y_centroid_mm - ybar_mm)

    ix_total_cm4 = (float(props["Ix_mm4"]) * float(n_beams)) / (10.0 ** 4)
    q_cm3 = q_mm3 / (10.0 ** 3)
    if ybar_mm <= float(sec.t_bot_mm) + 1e-9:
        t_na_mm = float(sec.b_f_mm)
        zone = "ala inferior"
    elif ybar_mm >= float(sec.t_bot_mm + sec.h_web_mm) - 1e-9:
        t_na_mm = float(sec.b_f_mm)
        zone = "ala superior"
    else:
        t_na_mm = float(sec.t_web_mm)
        zone = "alma"
    t_na_cm = t_na_mm / 10.0

    tau_max = None
    if v_kg is not None:
        tau_max = abs(float(v_kg)) * q_cm3 / max(ix_total_cm4 * t_na_cm, 1e-12)

    tau_adm = None if sigma_web_adm_kgcm2 is None else float(sigma_web_adm_kgcm2) / math.sqrt(3.0)
    fs_shear = None
    if tau_max is not None and tau_adm is not None:
        fs_shear = tau_adm / max(tau_max, 1e-12)

    return {
        "V_kg": v_kg,
        "Q_cm3": q_cm3,
        "t_na_cm": t_na_cm,
        "zone": zone,
        "tau_max_kgcm2": tau_max,
        "tau_adm_kgcm2": tau_adm,
        "fs_shear": fs_shear,
    }


def composite_shear_numeric_data(
    sec: CompositeSection,
    v_kg: Optional[float],
    sigma_web_adm_kgcm2: Optional[float],
) -> Dict[str, Any]:
    props = sec.props_mm()
    ybar_global_mm = float(props.get("ybar_global_mm", props["ybar_mm"]))
    y_max_mm = float(props.get("y_max_mm", props["H_mm"]))
    q_mm3 = 0.0
    t_na_mm = 0.0
    for rect in sec.rects:
        y0 = float(rect.y0_mm)
        y1 = float(rect.y1_mm)
        if y1 > ybar_global_mm:
            ya = max(ybar_global_mm, y0)
            yb = min(y_max_mm, y1)
            if yb > ya:
                area_mm2 = float(rect.b_mm) * (yb - ya)
                y_centroid_mm = 0.5 * (ya + yb)
                q_mm3 += area_mm2 * (y_centroid_mm - ybar_global_mm)
        if y0 <= ybar_global_mm <= y1:
            t_na_mm += float(rect.b_mm)

    ix_total_cm4 = float(props["Ix_mm4"]) / (10.0 ** 4)
    q_cm3 = q_mm3 / (10.0 ** 3)
    t_na_cm = t_na_mm / 10.0
    tau_max = None
    if v_kg is not None:
        tau_max = abs(float(v_kg)) * q_cm3 / max(ix_total_cm4 * t_na_cm, 1e-12)

    tau_adm = None if sigma_web_adm_kgcm2 is None else float(sigma_web_adm_kgcm2) / math.sqrt(3.0)
    fs_shear = None
    if tau_max is not None and tau_adm is not None:
        fs_shear = tau_adm / max(tau_max, 1e-12)

    return {
        "V_kg": v_kg,
        "Q_cm3": q_cm3,
        "t_na_cm": t_na_cm,
        "zone": "sección compuesta",
        "tau_max_kgcm2": tau_max,
        "tau_adm_kgcm2": tau_adm,
        "fs_shear": fs_shear,
    }
