"""Explicit, opt-in three-support Euler-Bernoulli calculation.

Rigid bilateral vertical supports, free rotations, zero settlements and no
initial imposed deformation. This is NOT a vehicle suspension/contact model.
Only the explicit fixed three-support option in Calculation/verification calls
this solver; its export consumes that result. Historical routes and searches
remain unchanged.
Forces use the existing label conventions (numerically kgf), x is in mm,
external couples are CCW positive and the internal moment jump is -C.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from semi_beam.domain.loads import DistUniform, PointForce, PointMoment
from semi_beam.engine.diagrams import VMDiagram
from semi_beam.engine.reactions import (
    ReactionLoad, ReactionsResult, _as_internal_loads, _build_internal_diagram,
    _solve_two_support_reactions, _sum_internal_contributions,
)


@dataclass(frozen=True)
class EIProfile:
    """Pure, deterministic vector evaluator; all known expression changes required.

    The caller guarantees piecewise regularity and positivity throughout the
    declared domain. Every evaluated value is checked, but finite sampling
    cannot prove these properties for an arbitrary callable. Scalar outputs
    mean constant EI. No extrapolation or unit conversion is performed.
    """
    evaluator: Callable[[np.ndarray], np.ndarray | float]
    domain_mm: tuple[float, float]
    breakpoints_mm: tuple[float, ...]
    units: str

    def __post_init__(self):
        domain = tuple(float(x) for x in self.domain_mm)
        breaks = tuple(sorted(set(float(x) for x in self.breakpoints_mm)))
        if len(domain) != 2 or not np.all(np.isfinite(domain)) or domain[0] >= domain[1]:
            raise ValueError("EI: dominio finito creciente requerido.")
        if not np.all(np.isfinite(breaks)) or any(x < domain[0] or x > domain[1] for x in breaks):
            raise ValueError("EI: fronteras fuera del dominio o no finitas.")
        if self.units != "kgf*mm^2":
            raise ValueError("EI: unidades requeridas kgf*mm^2; coordenadas en mm.")
        if not callable(self.evaluator):
            raise ValueError("EI: evaluador requerido.")
        object.__setattr__(self, "domain_mm", domain)
        object.__setattr__(self, "breakpoints_mm", breaks)

    def values(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        if not np.all(np.isfinite(x)) or np.any(x < self.domain_mm[0]) or np.any(x > self.domain_mm[1]):
            raise ValueError("EI: evaluación fuera del dominio declarado.")
        try:
            values = np.asarray(self.evaluator(x.copy()))
            if np.iscomplexobj(values):
                raise ValueError("EI debe ser real.")
            values = values.astype(float)
        except Exception as exc:
            raise ValueError("EI: falló el evaluador.") from exc
        if values.ndim == 0:
            values = np.full_like(x, float(values))
        if values.shape != x.shape or not np.all(np.isfinite(values)) or np.any(values <= 0):
            raise ValueError("EI: se requieren valores positivos finitos con la forma de x.")
        return values


@dataclass(frozen=True)
class EITolerances:
    rtol: float = 1e-9
    reaction_atol_kgf: float = 1e-7
    displacement_atol_mm: float = 1e-8
    rotation_atol_rad: float = 1e-10
    equilibrium_force_atol_kgf: float = 1e-9
    equilibrium_moment_atol_kgfmm: float = 1e-6
    max_refinements: int = 12
    max_evaluations: int = 2_000_000  # per integration stage

    def __post_init__(self):
        for name in ("rtol", "reaction_atol_kgf", "displacement_atol_mm", "rotation_atol_rad",
                     "equilibrium_force_atol_kgf", "equilibrium_moment_atol_kgfmm"):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"Tolerancia {name}: se requiere un valor positivo finito.")
        if type(self.max_refinements) is not int or not 2 <= self.max_refinements <= 20:
            raise ValueError("max_refinements debe ser entero entre 2 y 20.")
        if type(self.max_evaluations) is not int or self.max_evaluations < 1:
            raise ValueError("max_evaluations debe ser un entero positivo.")


@dataclass(frozen=True)
class EIQuadratureDiagnostic:
    stage: str
    converged: bool
    refinements: int
    evaluations: int
    estimated_errors: tuple[float, ...]
    error_units: tuple[str, ...]
    # Successive-grid differences, NOT rigorous bounds or Richardson estimates.


@dataclass(frozen=True)
class ElasticField:
    x_mm: np.ndarray
    v_mm: np.ndarray
    theta_rad: np.ndarray


@dataclass(frozen=True)
class VariableEIResult:
    converged: bool
    message: str
    reactions: ReactionsResult | None
    diagram: VMDiagram | None
    elastic: ElasticField | None
    compatibility_residual_mm: float | None
    diagnostics: tuple[EIQuadratureDiagnostic, ...]
    supports_mm: tuple[float, float, float]
    compatibility_domain_mm: tuple[float, float]
    deflection_domain_mm: tuple[float, float]
    tolerances: EITolerances
    units: tuple[str, ...] = ("mm", "kgf", "kgf*mm", "kgf*mm^2", "rad")
    assumptions: tuple[str, ...] = (
        "Euler-Bernoulli lineal; viga continua; giros libres",
        "Tres apoyos verticales rígidos bilaterales; sin asientos",
        "Sin deformaciones iniciales impuestas; EI positivo finito",
        "No evalúa suspensión ni admisibilidad de contacto del vehículo",
    )


def _refine(boundaries, integrand, accept, tolerances, stage, units):
    """Two interior Gauss nodes per subinterval; require two accepted refinements.

    Sum absolute differences per original interval to avoid cancellation of
    integration errors across discontinuities. Budget checked before allocation.
    """
    left, right = boundaries[:-1], boundaries[1:]
    previous = None
    values = None
    evaluations = passes = 0
    errors = tuple(float("inf") for _ in units)
    completed = -1
    for level in range(tolerances.max_refinements + 1):
        n = 2**level
        count = 2*n*left.size
        if evaluations + count > tolerances.max_evaluations:
            break
        h = (right-left)/n
        mid = left[:, None] + (np.arange(n)[None, :]+0.5)*h[:, None]
        offset = h[:, None]/(2*np.sqrt(3))
        x = np.stack((mid-offset, mid+offset), axis=-1).reshape(left.size, 2*n)
        if np.any(x <= left[:, None]) or np.any(x >= right[:, None]):
            raise ValueError("Intervalo demasiado pequeño para cuadratura interior en float64.")
        y = integrand(x, right[:, None])
        values = h[:, None]/2*np.sum(y, axis=1)
        evaluations += count
        completed = level
        if not np.all(np.isfinite(values)):
            raise ValueError("Integral no finita: revise escalas, cargas y rigidez.")
        if previous is not None:
            accepted, errors = accept(values, np.abs(values-previous))
            passes = passes + 1 if accepted else 0
            if passes >= 2:
                return values, EIQuadratureDiagnostic(stage, True, level, evaluations, errors, units)
        previous = values
    return values, EIQuadratureDiagnostic(stage, False, completed, evaluations, errors, units)


def _elastic_fields(boundaries, integrals, xk, xt):
    # Per interval: U=integral kappa, W=integral (right-x)*kappa.
    h = np.diff(boundaries)
    theta = np.r_[0.0, np.cumsum(integrals[:, 0])]
    v = np.r_[0.0, np.cumsum(theta[:-1]*h + integrals[:, 1])]
    ia, ic = np.searchsorted(boundaries, [xk, xt])
    slope = (v[ic]-v[ia])/(xt-xk)
    return ElasticField(boundaries.copy(), v-v[ia]-slope*(boundaries-xk), theta-slope)


def solve_three_support_variable_ei(
    L: float, x_k: float, x_d: float, x_t: float, loads: Sequence[ReactionLoad], *,
    rigidity: EIProfile, tolerances: EITolerances, x_mm: Sequence[float] = (),
) -> VariableEIResult:
    """Solve the explicitly limited bilateral model, including elastic recovery.

    Physical beam is [0,L]; loads/supports/output positions must lie within it.
    Compatibility needs EI on [x_k,x_t] (unit moment is zero on overhangs).
    This combined API ALSO requires EI on all [0,L] for elastic recovery, even
    when x_mm is empty. No implicit extrapolation or exterior-load conversion.

    Returned elastic nodes include requested positions and physical breakpoints.
    Reactions do not depend on x_mm or drawing samples. A failed convergence
    result contains NO reactions/diagram/elastic solution; inspect diagnostics.
    Invalid input/evaluator/nonfinite arithmetic raises ValueError instead.
    """
    L, xk, xd, xt = map(float, (L, x_k, x_d, x_t))
    if not np.all(np.isfinite([L, xk, xd, xt])) or not 0 <= xk < xd < xt <= L:
        raise ValueError("Se requiere 0 <= x_k < x_d < x_t <= L, todos finitos.")
    if rigidity.domain_mm[0] > 0 or rigidity.domain_mm[1] < L:
        raise ValueError("EI: cobertura insuficiente para deformación completa [0,L], incluidos voladizos.")
    query = np.asarray(x_mm, dtype=float)
    if query.ndim != 1 or not np.all(np.isfinite(query)) or np.any(query < 0) or np.any(query > L):
        raise ValueError("Posiciones de deformación: vector finito dentro de [0,L].")
    loads = tuple(loads)
    breaks = {0.0, L, xk, xd, xt}
    breaks.update(x for x in rigidity.breakpoints_mm if 0 <= x <= L)
    for load in loads:
        if isinstance(load, PointForce):
            positions, magnitude = [load.x_mm], load.value_user
        elif isinstance(load, PointMoment):
            positions, magnitude = [load.x_mm], load.M_user_kgmm
        elif isinstance(load, DistUniform):
            if not np.isfinite(load.Lq_mm) or load.Lq_mm <= 0:
                raise ValueError("Longitud distribuida positiva finita requerida.")
            positions, magnitude = [load.x0_mm, load.x0_mm+load.Lq_mm], load.q_user
        else:
            raise ValueError(f"Carga no admitida: {type(load)!r}.")
        if not np.all(np.isfinite([*positions, magnitude])) or any(x < 0 or x > L for x in positions):
            raise ValueError("Cargas finitas y contenidas en [0,L] requeridas; no se recortan.")
        breaks.update(float(x) for x in positions)
    rigidity.values(np.array(sorted(breaks)))  # validate boundaries, not integrate jumps
    internal = _as_internal_loads(L, loads)
    fy, m0 = _sum_internal_contributions(internal.point_forces, internal.dist_loads, internal.moments)
    rk0, rt0 = _solve_two_support_reactions(xk, xt, fy, m0)
    base = _build_internal_diagram(L=L, point_forces=internal.point_forces+[(xk, rk0), (xt, rt0)],
                                   dist_loads=internal.dist_loads, moments=internal.moments)
    rku, rtu = _solve_two_support_reactions(xk, xt, 1.0, xd)
    unit = _build_internal_diagram(L=L, point_forces=[(xk, rku), (xd, 1.0), (xt, rtu)],
                                   dist_loads=[], moments=[])
    diagnostics = []

    def failure(message, residual=None):
        return VariableEIResult(False, message, None, None, None, residual, tuple(diagnostics),
                                (xk, xd, xt), (xk, xt), (0.0, L), tolerances)

    def compatibility_integrand(x, _right):
        flat = x.ravel()
        m = unit._eval_M_array(flat)
        m0_values = base._eval_M_array(flat)
        ei = rigidity.values(flat)
        return np.stack((m0_values*m/ei, m*m/ei), axis=-1).reshape(*x.shape, 2)

    def compatibility_accept(values, differences):
        delta, flexibility = np.sum(values, axis=0)
        de, fe = np.sum(differences, axis=0)
        if flexibility <= 0:
            raise ValueError("Flexibilidad no positiva; revise rigidez y escalas numéricas.")
        rb = -delta/flexibility
        re = (de+abs(rb)*fe)/flexibility
        ok = (de <= tolerances.displacement_atol_mm/8+tolerances.rtol*abs(delta)
              and fe <= tolerances.rtol*flexibility
              and re <= tolerances.reaction_atol_kgf+tolerances.rtol*abs(rb))
        return ok, (float(de), float(fe), float(re))

    comp_grid = np.array(sorted(x for x in breaks if xk <= x <= xt))
    integrals, diagnostic = _refine(comp_grid, compatibility_integrand, compatibility_accept,
                                    tolerances, "compatibility", ("mm", "mm/kgf", "kgf"))
    diagnostics.append(diagnostic)
    if not diagnostic.converged:
        return failure("No convergió la integración de compatibilidad dentro del presupuesto.")
    delta, flexibility = np.sum(integrals, axis=0)
    rd = -delta/flexibility
    rk, rt = _solve_two_support_reactions(xk, xt, fy+rd, m0+rd*xd)
    fy_res, m_res = rk+rd+rt+fy, rk*xk+rd*xd+rt*xt+m0
    if not np.all(np.isfinite([rk, rd, rt, fy_res, m_res])):
        raise ValueError("Reacciones o residuos no finitos.")
    force_scale = (sum(abs(f) for _, f in internal.point_forces)
                   + sum(abs((b-a)*w) for a, b, w in internal.dist_loads)
                   + abs(rk)+abs(rd)+abs(rt))
    moment_scale = force_scale*L+sum(abs(c) for _, c in internal.moments)
    if (abs(fy_res) > tolerances.equilibrium_force_atol_kgf+tolerances.rtol*force_scale
            or abs(m_res) > tolerances.equilibrium_moment_atol_kgfmm+tolerances.rtol*moment_scale):
        return failure("Los residuos de equilibrio exceden las tolerancias.")
    diagram = _build_internal_diagram(
        L=L, point_forces=internal.point_forces+[(xk, rk), (xd, rd), (xt, rt)],
        dist_loads=internal.dist_loads, moments=internal.moments)
    def_grid = np.array(sorted(breaks.union(query.tolist())))

    def curvature_integrand(x, right):
        flat = x.ravel()
        kappa = (diagram._eval_M_array(flat)/rigidity.values(flat)).reshape(x.shape)
        return np.stack((kappa, (right-x)*kappa), axis=-1)

    def curvature_accept(values, differences):
        field = _elastic_fields(def_grid, values, xk, xt)
        du, dw = np.sum(differences, axis=0)
        raw_v_error = L*du+dw
        slope_error = 2*raw_v_error/(xt-xk)
        ve, te = 2*raw_v_error+L*slope_error, du+slope_error
        ok = (ve <= tolerances.displacement_atol_mm+tolerances.rtol*np.max(abs(field.v_mm))
              and te <= tolerances.rotation_atol_rad+tolerances.rtol*np.max(abs(field.theta_rad)))
        return ok, (float(ve), float(te))

    integrals, diagnostic = _refine(def_grid, curvature_integrand, curvature_accept, tolerances,
                                    "elastic_recovery", ("mm", "rad"))
    diagnostics.append(diagnostic)
    if not diagnostic.converged:
        return failure("No convergió la recuperación elástica dentro del presupuesto.")
    elastic = _elastic_fields(def_grid, integrals, xk, xt)
    if not np.all(np.isfinite([elastic.v_mm, elastic.theta_rad])):
        raise ValueError("Deformación no finita.")
    residual = float(elastic.v_mm[np.searchsorted(def_grid, xd)])
    if abs(residual) > tolerances.displacement_atol_mm+tolerances.rtol*np.max(abs(elastic.v_mm)):
        return failure("El residuo de compatibilidad elástica excede la tolerancia.", residual)
    notes = ["Modelo bilateral ideal; no se verifica contacto ni suspensión del vehículo."]
    notes.extend(f"{key} negativa ({value:g} kgf), conservada en el modelo bilateral."
                 for key, value in (("R_k", rk), ("R_d", rd), ("R_t", rt)) if value < 0)
    reactions = ReactionsResult({"R_k": rk, "R_d": rd, "R_t": rt}, fy_res, m_res, notes)
    return VariableEIResult(True, "Convergencia numérica estimada alcanzada.", reactions, diagram,
                            elastic, residual, tuple(diagnostics), (xk, xd, xt), (xk, xt), (0.0, L), tolerances)
