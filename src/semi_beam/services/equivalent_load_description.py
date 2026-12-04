"""Signed result and design policy: automatic q must be downward or zero."""
from dataclasses import dataclass
import math
from typing import Callable, Optional, Tuple


@dataclass(frozen=True)
class EquivalentLoadAssessment:
    state: str
    compatible: Optional[bool]
    diagnosis: str


def assess_equivalent_load(q_kgf_mm: Optional[float]) -> EquivalentLoadAssessment:
    # Exact sign, before formatting. This classification never changes forces.
    if q_kgf_mm is None:
        return EquivalentLoadAssessment("not_applied", None, "No aplicada")
    if not math.isfinite(q_kgf_mm):
        return EquivalentLoadAssessment("invalid", None, "Dato no finito: admisibilidad no evaluada")
    if q_kgf_mm < 0:
        return EquivalentLoadAssessment("upward", False,
            "Incompatible con el contrato de diseño: q debe ser descendente. "
            "Resultado matemático diagnóstico; no constituye una solución físicamente admisible.")
    if q_kgf_mm == 0:
        return EquivalentLoadAssessment("zero", True, "Sin carga adicional; compatible con el sentido permitido")
    return EquivalentLoadAssessment("downward", True,
        "Sentido descendente compatible; este control no acredita apoyos ni resistencia del conjunto")


def describe_equivalent_load(
    q_kgf_mm: Optional[float],
    span_mm: Optional[Tuple[float, float]],
    format_number: Callable[[float, int], str],
) -> str:
    """Use the resolved interval, never the body length or a support position.

    None means no automatic load in this mode. A missing interval in a legacy
    report caller cannot establish the resultant. Formatting never decides sign.
    """
    if q_kgf_mm is None:
        return "No aplicada en este modo; las distribuidas manuales se detallan como cargas"

    def number(value: float) -> str:
        text = format_number(value, 6)
        # Retain a nonzero magnitude/sign even below the usual display precision.
        # This affects text only, not the zero comparison or any mechanical value.
        if value != 0 and math.isfinite(value) and text in ("0", "-0"):
            text = format_number(value, max(6, 2 - math.floor(math.log10(abs(value)))))
        return text

    text = f"q = {number(q_kgf_mm)} kgf/mm. "
    if q_kgf_mm == 0:
        return text + "No se requiere carga distribuida adicional. Resultante: 0 kgf."
    if span_mm is None:
        return (text + "Resultante no disponible: falta el tramo efectivo de aplicación. "
                + assess_equivalent_load(q_kgf_mm).diagnosis)
    start, end = span_mm
    direction = "abajo" if q_kgf_mm > 0 else "arriba"
    text += (f"El equilibrio requiere {number(abs(q_kgf_mm) * (end - start))} kgf hacia {direction} "
             f"en el tramo [{number(start)}, {number(end)}] mm.")
    if q_kgf_mm < 0:
        text += " Es una acción ascendente de balance; no representa carga útil descendente disponible ni acredita admisibilidad física."
    text += " " + assess_equivalent_load(q_kgf_mm).diagnosis
    return text
