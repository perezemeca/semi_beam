"""Material data validation and existing product/thickness strength selection."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math

from semi_beam.materials.material_db import MPA_TO_KGCM2


DESIGN_SCOPE = ""  # Legacy presentation field; material provenance is not a verdict.


@dataclass(frozen=True)
class Applicability:
    piece: str
    material: str
    thickness_mm: float
    accredited: bool
    reasons: tuple[str, ...]
    source: str = ""
    effective_fy_kgcm2: float | None = None

    def to_dict(self):
        return asdict(self)

    def description(self):
        detail = "; ".join(self.reasons)
        return f"{self.piece} ({self.material}), t={self.thickness_mm:.12g} mm: {detail}"


def resolve_applicability(material, piece: str, thickness_mm: float, *, width_mm=None) -> Applicability:
    """Accept defined strengths, retaining data limits and F36 size selection.

    ``accredited`` is retained for compatibility and now denotes valid inputs;
    provenance and documentary metadata do not participate in calculation.
    """
    reasons = []
    identity = material.id if material is not None else "sin material"
    source = ""
    effective_fy = None
    if not math.isfinite(thickness_mm) or thickness_mm <= 0:
        reasons.append("Espesor no positivo o no finito")
    if material is None:
        reasons.append("Producto no identificado; falta registro de material")
    else:
        lo, hi = material.thk_min_mm, material.thk_max_mm
        if not all(map(math.isfinite, (lo, hi))) or lo <= 0 or hi < lo:
            reasons.append("Rango de espesor inválido")
        elif not material.covers_thickness(thickness_mm):
            reasons.append(f"Espesor fuera del alcance de la fila [{lo:g}, {hi:g}] mm")
        fy = material.sigma_adm_kgcm2
        if not math.isfinite(fy) or fy <= 0:
            reasons.append("Fluencia no positiva o no finita")
        # Match the exact inch-to-mm geometry, not rounded commercial sizes or
        # covers_thickness's tolerance. Other F36 pieces keep their old scope.
        flange_mpa = {0.5*25.4: 355.0, 0.625*25.4: 355.0, 0.75*25.4: 345.0}
        approved_flange = (identity == "F36" and width_mm == 127.0 and piece in (
            "base_ala_sup", "base_ala_inf", "viga_izq_ala_sup", "viga_izq_ala_inf",
            "viga_der_ala_sup", "viga_der_ala_inf") and thickness_mm in flange_mpa)
        if approved_flange:
            effective_fy = flange_mpa[thickness_mm] * MPA_TO_KGCM2
            source = "Oficina Técnica: planchuelas F36 de 127 mm; plan de confiabilidad §§49–50"
    return Applicability(piece, identity, float(thickness_mm), not reasons, tuple(reasons), source,
                         effective_fy)


def thickness_dimension(label: str) -> str:
    """Product thickness, never equivalent web thickness or min(width,height)."""
    return "b_mm" if "alma" in label or label.endswith("refuerzo") else "h_mm"


def material_boundaries(material):
    if material is None:
        return ()
    values = [material.thk_min_mm, material.thk_max_mm]
    if material.id == "STR700MC":
        values.append(8.0)  # conditional source threshold, NOT a certified band
    return tuple(v for v in values if math.isfinite(v) and v > 0)


def assess_checks(checks, required):
    """Use every valid numeric FS, without provenance filters or rounding."""
    if not math.isfinite(required) or required <= 0:
        raise ValueError("FS exigido debe ser positivo y finito")
    def valid(c):
        fs = c.get("fs")
        return (c.get("valid", True) and fs is not None and fs > 0
                and (math.isfinite(fs) or (c.get("no_flex_demand") and fs == math.inf)))
    complete = bool(checks) and all(valid(c) for c in checks)
    failures = [c for c in checks if valid(c) and c["fs"] < required]
    no_demand = bool(checks) and all(c.get("no_flex_demand") for c in checks)
    ok = False if failures else (True if complete else None)
    status = "No cumple" if failures else ("Cumple" if complete else "Verificación incompleta")
    diagnostics = list(dict.fromkeys(d for c in checks for d in c.get("diagnostics", ())))
    return {"ok": ok, "status": status, "complete": complete,
            "no_demand": no_demand, "scope": DESIGN_SCOPE,
            "diagnostics": diagnostics}
