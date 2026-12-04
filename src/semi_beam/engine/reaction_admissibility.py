"""Design interpretation of solved reactions; never changes the mechanical model.

Upward kgf are positive. Vehicle supports require upward forces; a bilateral
solver may still return a perfectly valid mathematical solution requiring
downward forces. Zero/nonpositive legacy capacities mean unconfigured.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, Optional, Sequence


REACTION_ATOL_KGF = 1e-9
REACTION_RTOL = 1e-12


@dataclass(frozen=True)
class ReactionAssessment:
    label: str
    reaction_kg: Optional[float]
    limit_kg: Optional[float]
    direction: str
    capacity: str
    valid_data: bool
    tolerance_kgf: float
    uncertainty_kgf: float = 0.0

    @property
    def exceeded(self) -> bool:
        return self.capacity == "exceeded"

    @property
    def admissible(self) -> bool:
        return self.valid_data and self.direction in {"upward", "unloaded", "near_zero"} and self.capacity == "within"

    @property
    def percent(self) -> Optional[float]:
        if not self.valid_data or self.limit_kg is None or self.limit_kg <= 0:
            return None
        return self.reaction_kg / self.limit_kg * 100.0

    @property
    def status(self) -> str:
        if self.direction == "downward":
            return "incompatible: reacción descendente"
        if self.exceeded:
            return "excede capacidad"
        if not self.valid_data:
            return "no acreditado: dato inválido o reacción ausente"
        if self.direction == "uncertain" or self.capacity == "uncertain":
            return "no acreditado: incertidumbre numérica de sentido o capacidad"
        if self.capacity == "undefined":
            return "no acreditado: máximo no definido"
        return "cumple los controles de apoyos"

    def description(self, *, fmt=None) -> str:
        def number(value):
            return "no definido" if value is None else (fmt(value) if fmt else f"{value:.12g}")
        parts = [f"{self.label}: R={number(self.reaction_kg)} kgf; máximo={number(self.limit_kg)} kgf; {self.status}"]
        if self.direction == "unloaded":
            parts.append("sin carga; no acredita contacto efectivo ni estabilidad")
        elif self.direction == "near_zero":
            tolerance = fmt(self.tolerance_kgf) if fmt else f"{self.tolerance_kgf:.3g}"
            parts.append(f"próxima a cero (±{tolerance} kgf); no acredita contacto efectivo ni estabilidad")
        # Do not let a confirmed incompatibility hide missing capacity data.
        if self.direction == "downward" and self.capacity != "within":
            parts.append("capacidad no acreditada" if self.capacity in {"undefined", "invalid"} else "excede capacidad")
        if self.percent is not None:
            parts.append(f"{number(self.percent)} % del límite (uso firmado)")
        if self.uncertainty_kgf > 0:
            uncertainty = fmt(self.uncertainty_kgf) if fmt else f"{self.uncertainty_kgf:.3g}"
            parts.append(f"incertidumbre estimada de integración={uncertainty} kgf, no cota rigurosa")
        return "; ".join(parts)


@dataclass(frozen=True)
class ReactionAdmissibility:
    supports: tuple[ReactionAssessment, ...]
    solution_available: bool = True

    @property
    def incompatible(self) -> bool:
        return any(row.direction == "downward" for row in self.supports)

    @property
    def overloaded(self) -> bool:
        return any(row.exceeded for row in self.supports)

    @property
    def unaccredited(self) -> bool:
        return (not self.solution_available or not self.supports
                or any(not row.valid_data or row.direction == "uncertain"
                       or row.capacity in {"undefined", "invalid", "unknown", "uncertain"} for row in self.supports))

    @property
    def admissible(self) -> bool:
        return not self.unaccredited and all(row.admissible for row in self.supports)

    @property
    def status(self) -> str:
        if self.incompatible:
            return "NO ADMISIBLE: reacción descendente incompatible con el modelo de diseño"
        if self.overloaded:
            return "NO ADMISIBLE: máximo admisible excedido"
        if self.unaccredited:
            return "NO ACREDITADO: solución o información insuficiente"
        return "ADMISIBLE respecto de los controles de sentido y máximo"


def _number(value):
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError, OverflowError):
        return float("nan")


def evaluate_reactions(
    reactions: Mapping[str, Optional[float]], capacities: Mapping[str, Optional[float]],
    *, solution_available: bool = True, reaction_uncertainty_kgf: float = 0.0,
) -> ReactionAdmissibility:
    """Evaluate only explicitly supplied active supports, not applied loads.

    The sign band is 1e-9 kgf + 1e-12*|R|, local to each reaction: a large
    other reaction cannot mask tension at this support. It is a floating-point
    classification band, not a contact tolerance or an equilibrium correction.
    Capacity comparison is exact R > C: no relaxed acceptance threshold.
    Missing, zero or negative legacy capacities remain unconfigured.
    """
    uncertainty = _number(reaction_uncertainty_kgf)
    valid_error = uncertainty is not None and math.isfinite(uncertainty) and uncertainty >= 0
    rows = []
    for label, raw in reactions.items():
        reaction, limit = _number(raw), _number(capacities.get(label))
        finite_r = reaction is not None and math.isfinite(reaction)
        valid_c = limit is None or math.isfinite(limit)
        tolerance = REACTION_ATOL_KGF + REACTION_RTOL * abs(reaction) if finite_r else REACTION_ATOL_KGF
        direction = "unknown"
        if finite_r and solution_available and valid_error:
            direction = ("uncertain" if uncertainty > tolerance and abs(reaction) <= uncertainty
                         else "unloaded" if reaction == 0 else "near_zero" if abs(reaction) <= tolerance
                         else "downward" if reaction < 0 else "upward")
        capacity = ("invalid" if not valid_c else "undefined" if limit is None or limit <= 0
                    else "unknown" if not finite_r or not solution_available
                    else "exceeded" if reaction > limit
                    else "uncertain" if valid_error and uncertainty > tolerance and reaction + uncertainty > limit
                    else "within")
        rows.append(ReactionAssessment(label, reaction, limit, direction, capacity,
                                       finite_r and valid_c and valid_error and solution_available, tolerance,
                                       uncertainty if valid_error else 0.0))
    return ReactionAdmissibility(tuple(rows), solution_available)


def evaluate_support_points(active_supports: Sequence[tuple[str, float]], points, capacities) -> ReactionAdmissibility:
    """Adapter for the existing resolved support/point-force contracts. Rp2 is a load."""
    values = {point.label: point.value_user for point in points}
    return evaluate_reactions({label: values.get(label) for label, _x in active_supports}, capacities)


def evaluate_variable_reactions(result, capacities) -> ReactionAdmissibility:
    """Interpret the bilateral solution, without changing its API or equations.

    The redundant reaction's successive-quadrature error is conservatively used
    for all three reactions (outer equilibrium coefficients have magnitude <=1).
    An unresolved sign is unaccredited, not accepted by inflating the zero band.
    """
    errors = [d.estimated_errors[-1] for d in result.diagnostics if d.stage == "compatibility" and d.converged]
    return evaluate_reactions(
        result.reactions.reacciones if result.reactions is not None else {}, capacities,
        solution_available=result.converged,
        reaction_uncertainty_kgf=errors[-1] if errors else float("nan"))


def summary_lines(result: ReactionAdmissibility, *, fmt=None) -> list[str]:
    lines = ["Admisibilidad de apoyos: " + result.status]
    if not result.solution_available:
        lines.append("Sin solución vigente disponible.")
    lines.extend(row.description(fmt=fmt) for row in result.supports)
    if result.unaccredited and (result.incompatible or result.overloaded):
        lines.append("Además hay información insuficiente; no se oculta el incumplimiento confirmado.")
    lines.append("Control separado de flexión: su cumplimiento no constituye aprobación del conjunto. No se resuelve contacto ni redistribución.")
    return lines
