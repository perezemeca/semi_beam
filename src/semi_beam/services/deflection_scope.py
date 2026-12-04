"""Availability of historical elastic output; never changes mechanical forces.

The explicit variable-EI result has its own validated compatibility contract.
This policy concerns historical consumers only, using the solved constraints
and reaction provenance, never force signs or sampled displacements.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class DeflectionUnavailable:
    status: str
    reason: str
    assumption: str

    @property
    def message(self) -> str:
        return f"{self.reason}\n{self.assumption} Se conservan equilibrio, DCL y V/M."

    def context(self) -> dict:
        # Deliberately no zero displacement, extrema, limit or acceptance flag.
        return {"kind": "unavailable", "status": self.status,
                "reason": self.message}


def historical_deflection_restriction(*, active_supports, prescribed, profile,
                                      E_kgf_mm2, domain_mm):
    """Return a diagnostic, or None when this localized F03 restriction allows output.

    Two active constraints retain their historical contract. Three calculated
    reactions require valid, covered, geometrically uniform EI; three prescribed
    reactions cannot establish compatibility even with uniform EI. A uniform
    geometry is sufficient, not necessary, for uniform EI: other combinations
    remain unaccredited rather than inferred from coincident inertia samples.
    """
    if len(active_supports) <= 2:
        return None
    if prescribed:
        return DeflectionUnavailable(
            "unsupported_model",
            "Deformación no respaldada: tres reacciones prescritas no acreditan compatibilidad, aun con EI uniforme.",
            "Modelo de equilibrio con reacciones prescritas.")
    assumption = "Reacciones calculadas con la hipótesis histórica de EI uniforme."
    if len(active_supports) != 3:
        return DeflectionUnavailable("unsupported_model", "Deformación no respaldada: vínculos no soportados.", assumption)
    if profile is None:
        return DeflectionUnavailable("invalid_profile", "Deformación no disponible: falta un perfil válido y completo.", assumption)
    try:
        profile.prepare_ei(E_kgf_mm2=E_kgf_mm2, domain_mm=domain_mm)
        positions = [float(x) for _, x in active_supports]
        if not domain_mm[0] <= positions[0] < positions[1] < positions[2] <= domain_mm[1]:
            raise ValueError("Los tres apoyos deben estar dentro del dominio de deformación.")
    except (ValueError, TypeError, OverflowError) as exc:
        return DeflectionUnavailable("invalid_profile", f"Deformación no disponible: perfil/dominio no acreditado. {exc}", assumption)
    if not profile.has_uniform_geometry(domain_mm):
        return DeflectionUnavailable(
            "unsupported_model",
            "Deformación no respaldada: el perfil no acredita EI uniforme para los tres apoyos históricos. Use explícitamente el modelo EI variable para posiciones fijas.",
            assumption)
    return None
