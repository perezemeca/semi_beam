"""Longitudinal flexure envelope for the existing piecewise-affine geometry.

No new loads, material rules or geometric interpolation. Point decisions use
component_check. On a fixed-topology interval the rectangle dimensions are
affine, M is quadratic and each fibre's utilization is |N(t)/D(t)|. Positive
Bernstein denominator coefficients bound that ratio by the coefficient ratios.
Subdivision bounds the whole interval, including missed stationary roots;
polynomial roots only seed candidates, never certify coverage by themselves.

Bounds include a floating-point allowance, not an interval-arithmetic proof.
Ill conditioning, unsupported input and exhausted work yield partial coverage.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import heapq
import math

import numpy as np
from numpy.polynomial import Polynomial as P

from semi_beam.engine.diagrams import VMDiagram
from semi_beam.sections.component_check import (
    base_component_rects, component_flex_checks, component_material_for_rect,
)
from semi_beam.sections.i_section import CompositeSection
from semi_beam.sections.flex_check import is_fs_compliant
from semi_beam.sections.longitudinal_profile import LongitudinalSectionProfile
from semi_beam.materials.applicability import DESIGN_SCOPE, material_boundaries, thickness_dimension


@dataclass(frozen=True)
class LongitudinalOptions:
    utilization_atol: float = 1e-10
    utilization_rtol: float = 1e-8
    max_evaluations: int = 5000
    max_depth: int = 45


@dataclass(frozen=True)
class CriticalSection:
    x_mm: float
    side: str
    component: str
    material: str
    fs: float
    utilization: float
    moment_kgf_cm: float
    shear_kgf: float
    accredited: bool = True


@dataclass(frozen=True)
class LongitudinalResult:
    domain_mm: tuple[float, float] | None
    fs_required: float
    complete: bool = False
    critical: CriticalSection | None = None
    covered_intervals_mm: tuple[tuple[float, float], ...] = ()
    diagnostics: tuple[str, ...] = ()
    evaluations: int = 0
    upper_utilization: float | None = None
    method: str = "Envolvente por tramos; cotas de Bernstein con control numérico"
    verified_critical: CriticalSection | None = None
    design_scope: str = ""

    @property
    def status(self):
        if self.critical is not None and not is_fs_compliant(self.critical.fs, self.fs_required):
            return "No cumple longitudinalmente"
        if self.complete:
            return "Cumple longitudinalmente"
        return "Verificación longitudinal incompleta"

    def to_dict(self):
        return {**asdict(self), "status": self.status}


def summary_lines(result: dict, *, fmt=None, fs_fmt=None) -> list[str]:
    """One presentation contract for UI and DOCX, never a numeric input."""
    def number(value, spec):
        return fmt(value) if fmt else format(value, spec)
    def factor(value, spec):
        return fs_fmt(value) if fs_fmt else number(value, spec)
    domain = result.get("domain_mm")
    lines = ["Flexión longitudinal: " + result["status"],
             "Dominio objetivo [mm]: " + (f"[{number(domain[0], 'g')}, {number(domain[1], 'g')}]" if domain else "no disponible"),
             "Cobertura: " + ("completa, búsqueda respaldada" if result["complete"] else "parcial / no acreditada")]
    critical = result.get("critical")
    if critical:
        scope = "Extremo acotado" if result["complete"] else "Peor condición encontrada (búsqueda parcial)"
        lines.append(f"{scope}: x={number(critical['x_mm'], '.9g')} mm ({critical['side']}), "
                     f"{critical['component']} ({critical['material']}), "
                      f"FS={factor(critical['fs'], '.12g')}; U={number(critical['utilization'], '.12g')}.")
    lines.append(f"FS exigido: {factor(result['fs_required'], 'g')}. Cortante separado; no constituye aprobación estructural general.")
    lines.extend(result.get("diagnostics", ()))
    return lines


def diagram_signature(diagram):
    if type(diagram) is not VMDiagram:
        return None
    return tuple(tuple(float(v) for v in getattr(diagram, name)) for name in
                 ("pf_x", "pf_Fy", "dl_a", "dl_b", "dl_w", "pm_x", "pm_M"))


def _rects(section):
    return list(section.rects) if isinstance(section, CompositeSection) else base_component_rects(section)


def _affine_rectangles(profile, a, b):
    """Recover the *existing affine* rectangle expressions on one topology.

    This is restricted to the concrete profile implementation, whose heights,
    thicknesses and ordinates are affine within its declared breakpoints. The
    two interior evaluations avoid endpoint topology conventions. Additional
    checks detect unsupported/invalid expressions; they do not certify a mesh.
    """
    left, right = a + (b-a)/4, a + 3*(b-a)/4
    r0, r1 = _rects(profile.section_at(left)), _rects(profile.section_at(right))
    if [r.label for r in r0] != [r.label for r in r1]:
        raise ValueError("Topología no constante en el tramo")
    result = []
    for u, v in zip(r0, r1):
        dimensions = []
        for name in ("x0_mm", "y0_mm", "b_mm", "h_mm"):
            start, end = float(getattr(u, name)), float(getattr(v, name))
            slope = 2*(end-start)
            dimensions.append(P([start-slope/4, slope]))
        if any(not np.all(np.isfinite(d.coef)) for d in dimensions):
            raise ValueError("Geometría no finita")
        if any(min(d(0), d(1)) <= 0 for d in dimensions[2:]):
            raise ValueError("Dimensión no positiva en el tramo")
        result.append((u.label, *dimensions))
    for t in (0.0, .5, 1.0):
        # One-sided probes also exercise double-web construction constraints.
        x = np.nextafter(a, b) if t == 0 else np.nextafter(b, a) if t == 1 else (a+b)/2
        actual = _rects(profile.section_at(float(x)))
        if len(actual) != len(result):
            raise ValueError("Topología lateral no respaldada")
        for rect, (label, *dims) in zip(actual, result):
            if rect.label != label or not np.allclose(
                [getattr(rect, k) for k in ("x0_mm", "y0_mm", "b_mm", "h_mm")],
                [d(t) for d in dims], rtol=2e-13, atol=1e-9,
            ):
                raise ValueError("Geometría no afín o límite lateral no representable")
    return result


def _moment_polynomial(diagram, a, b):
    mid, length = (a+b)/2, b-a
    w = float(np.sum(diagram.dl_w[(diagram.dl_a < mid) & (diagram.dl_b > mid)]))
    centered = P([diagram.eval_M(mid), diagram.eval_V(mid)*length, w*length**2/2])
    result = centered(P([-.5, 1.0]))  # kgf*mm; same M and dM/dx=V as the diagram
    for t in (.25, .75):
        if not math.isclose(result(t), diagram.eval_M(a+t*length), rel_tol=2e-13, abs_tol=1e-7):
            raise ValueError("Expresión de momento no respaldada")
    return result


def _ratios(rectangles, moment, n, material_ids, admissibles, fs_required, piece_strengths=None):
    area, first, second = P([0.]), P([0.]), P([0.])
    fibres = []
    for label, _, y, width, height in rectangles:
        ar, yc = n*width*height, y+height/2
        area += ar
        first += ar*yc
        second += n*width*height**3/12 + ar*yc**2
        component, material = component_material_for_rect(label, material_ids)
        adm = piece_strengths[label] if piece_strengths is not None else admissibles.get(material)
        if adm is None or not math.isfinite(adm) or adm <= 0:
            raise ValueError(f"Material sin admisible positivo finito: {component} ({material})")
        for fibre in (y, y+height):
            fibres.append((component, material, adm, fibre))
    denominator = area*second-first**2
    scale = max(abs(denominator.coef))
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("Inercia degenerada")
    denominator /= scale
    ratios = []
    seen = set()
    for component, material, adm, fibre in fibres:
        key = (component, material, adm, tuple(fibre.coef))
        if key in seen:
            continue
        seen.add(key)
        # kgf/mm2 -> kgf/cm2: 100. Multiplicity n is already in A,S,J.
        numerator = (moment*(fibre*area-first))*(100*fs_required/adm/scale)
        ratios.append((numerator, denominator))
    return ratios


def _bernstein(poly, degree):
    return np.array([sum(poly.coef[j]*math.comb(k,j)/math.comb(degree,j)
                         for j in range(min(k, len(poly.coef)-1)+1))
                     for k in range(degree+1)], dtype=float)


def _split(values):
    rows = [np.asarray(values)]
    while len(rows[-1]) > 1:
        rows.append((rows[-1][:-1]+rows[-1][1:])/2)
    return np.array([r[0] for r in rows]), np.array([r[-1] for r in reversed(rows)])


def _bound(pairs):
    bound = 0.0
    for num, den, num_error, den_error in pairs:
        if (not np.all(np.isfinite(num)) or not np.all(np.isfinite(den)) or
                not math.isfinite(num_error+den_error) or min(den)-den_error <= 0):
            return math.inf
        value = float(max((abs(num)+num_error)/(den-den_error)))
        bound = max(bound, value)
    return float(np.nextafter(bound, math.inf))


def evaluate_longitudinal(profile, diagram, domain_mm, material_ids, admissibles,
                          fs_required, *, options=LongitudinalOptions(), material_records=None,
                          on_check=None):
    """Evaluate flexure only. Partial failures remain visible; no extrapolation.

    material_records enables catalogue design coverage; all application callers
    supply it. The original scalar-only API remains a conditional mathematical
    envelope for prescribed strengths, without product/supply accreditation.
    """
    critical = None
    verified_critical = None
    covered, diagnostics = [], []
    evaluations, uppers = 0, []
    domain = None
    try:
        domain = tuple(float(x) for x in domain_mm)
        if len(domain) != 2 or not all(map(math.isfinite, domain)) or domain[1] <= domain[0]:
            raise ValueError("Dominio objetivo inválido")
        if type(profile) is not LongitudinalSectionProfile or type(diagram) is not VMDiagram:
            raise ValueError("Perfil o diagrama sin respaldo para búsqueda longitudinal")
        if not math.isfinite(fs_required) or fs_required <= 0:
            raise ValueError("FS exigido debe ser positivo y finito")
        if (options.max_evaluations < 1 or options.max_depth < 0 or
                not math.isfinite(options.utilization_atol) or options.utilization_atol <= 0 or
                not math.isfinite(options.utilization_rtol) or options.utilization_rtol <= 0):
            raise ValueError("Tolerancias/presupuesto longitudinal inválidos")
        if not all(all(map(math.isfinite, values)) for values in diagram_signature(diagram)):
            raise ValueError("Solicitaciones no finitas")
        for names in (("pf_x", "pf_Fy"), ("dl_a", "dl_b", "dl_w"), ("pm_x", "pm_M")):
            arrays = [getattr(diagram, name) for name in names]
            if any(v.ndim != 1 for v in arrays) or len({len(v) for v in arrays}) != 1:
                raise ValueError("Arrays de solicitaciones incompatibles")
        if np.any(diagram.dl_b <= diagram.dl_a):
            raise ValueError("Distribuida con dominio no positivo")
        if any(name not in material_ids for name in ("top", "bot", "web", "piso")):
            raise ValueError("Mapa de materiales incompleto")
        n_beams = profile.geometry.n_beams
        if not math.isfinite(n_beams) or n_beams <= 0 or int(n_beams) != n_beams:
            raise ValueError("Número de vigas inválido")
        g = profile.geometry
        if g.include_chapon and (g.chapon_end_mm is None or not math.isfinite(g.chapon_end_mm) or g.chapon_end_mm <= 0):
            raise ValueError("Chapón activo sin longitud válida")
    except (ValueError, TypeError, OverflowError) as exc:
        if domain is not None and (len(domain) != 2 or not all(map(math.isfinite, domain))):
            domain = None
        return LongitudinalResult(domain, fs_required, diagnostics=(str(exc),))

    def point(x, side="puntual", *, moment=None, shear=None, sample_x=None):
        nonlocal evaluations, critical, verified_critical
        if evaluations >= options.max_evaluations:
            raise ValueError("Presupuesto de evaluaciones agotado")
        evaluations += 1
        sec = profile.section_at(x if sample_x is None else sample_x)
        rects = _rects(sec)
        if any(not all(map(math.isfinite, (r.b_mm, r.h_mm, r.y0_mm))) or
               r.b_mm <= 0 or r.h_mm <= 0 for r in rects):
            raise ValueError("Dimensiones resistentes inválidas")
        if float(sec.props_mm()["Ix_mm4"])*profile.geometry.calculation_n_beams(sec)/1e4 <= 1e-12:
            raise ValueError("Inercia en régimen degenerado no respaldado")
        m = diagram.eval_M(x)/10 if moment is None else float(moment)/10
        v = diagram.eval_V(x) if shear is None else float(shear)
        if not math.isfinite(m) or not math.isfinite(v):
            raise ValueError("Demanda no finita")
        checks = component_flex_checks(sec, m, n_beams=n_beams,
                                        material_ids=material_ids, admissibles=admissibles,
                                        material_records=material_records)
        best, missing = 0.0, []
        for row in checks:
            if side == "puntual":
                diagnostics.extend(f"x={x:.12g} mm: {d}" for d in row["diagnostics"])
            adm, fs = row["sigma_adm_kgcm2"], row["fs"]
            if adm is None or not math.isfinite(adm) or adm <= 0 or fs is None or math.isnan(fs) or fs <= 0:
                missing.append(f"Material/FS inválido: {row['component']} ({row['material']})")
                continue
            utilization = fs_required/fs
            best = max(best, utilization)
            candidate = CriticalSection(float(x), side, row["component"], row["material"],
                                        float(fs), utilization, m, v, row["accredited"])
            # Optional reporting observer; never participates in the search or bounds.
            if on_check is not None:
                on_check(candidate)
            if critical is None or fs < critical.fs:
                critical = candidate
            verified_critical = critical  # Compatibility alias, never a filtered FS.
        if missing:
            raise ValueError("; ".join(missing))
        return best

    diagnostics.extend(profile.diagnostics)
    by_x = {}
    conflicts = set()
    for station in profile.source_stations:
        if station.x_mm in by_x and station != by_x[station.x_mm]:
            conflicts.add(station.x_mm)
        by_x[station.x_mm] = station
    if conflicts:
        diagnostics.append("Estaciones repetidas con geometrías distintas: " + str(sorted(conflicts)))
    if not profile.stations:
        return LongitudinalResult(domain, fs_required, diagnostics=tuple(diagnostics+["Sin estaciones válidas"]))
    lo, hi = max(domain[0], profile.stations[0].x_mm), min(domain[1], profile.stations[-1].x_mm)
    if lo > domain[0] or hi < domain[1]:
        diagnostics.append(f"Cobertura geométrica [{lo:g}, {hi:g}] mm insuficiente; no se extrapola")
    if not all(math.isfinite(s.x_mm) for s in profile.stations):
        return LongitudinalResult(domain, fs_required, diagnostics=("Estación no finita",))
    edges = sorted({lo, hi, *(x for x in profile.breakpoints_mm if lo <= x <= hi),
                    *(float(x) for x in diagram._breakpoints() if lo <= x <= hi)}) if lo <= hi else []
    if material_records is not None:
        crossings = set(edges)
        for a, b in zip(edges, edges[1:]):
            try:
                for label, _, _, width, height in _affine_rectangles(profile, a, b):
                    material_id = component_material_for_rect(label, material_ids)[1]
                    thickness = width if thickness_dimension(label) == "b_mm" else height
                    slope = thickness(1)-thickness(0)
                    if slope:
                        for limit in material_boundaries(material_records.get(material_id)):
                            t = (limit-thickness(0))/slope
                            if 0 < t < 1:
                                crossings.add(float(a+(b-a)*t))
            except (ValueError, TypeError, ArithmeticError):
                pass  # Existing interval diagnostics below handle bad geometry.
        edges = sorted(crossings)
    point_positions = edges
    if profile.diagnostics or conflicts:
        # Mechanical breakpoints alone do not supply known geometry when a
        # row was omitted. Only explicit valid stations can confirm a failure.
        point_positions = sorted({s.x_mm for s in profile.stations if lo <= s.x_mm <= hi})
    for x in point_positions:
        if x in conflicts:
            continue
        try:
            point(x)
        except (ValueError, TypeError, ArithmeticError) as exc:
            diagnostics.append(f"x={x:g} mm: {exc}")
    # Omissions could bridge an unknown geometry. Preserve valid point failures,
    # but never certify those interpolated intervals based on omitted rows.
    if profile.diagnostics or conflicts:
        return LongitudinalResult(domain, fs_required, critical=critical,
                                  diagnostics=tuple(diagnostics), evaluations=evaluations,
                                  verified_critical=verified_critical,
                                  design_scope=DESIGN_SCOPE if material_records is not None else "")

    for a, b in zip(edges, edges[1:]):
        if b <= a:
            continue
        try:
            rectangles = _affine_rectangles(profile, a, b)
            moment = _moment_polynomial(diagram, a, b)
            sec_mid = profile.section_at((a+b)/2)
            material_checks = component_flex_checks(sec_mid, 0.0, n_beams=n_beams,
                material_ids=material_ids, admissibles=admissibles, material_records=material_records)
            material_complete = all(c["valid"] for c in material_checks)
            for check in material_checks:
                for reason in check["diagnostics"]:
                    diagnostics.append(f"Tramo ({a:.12g}, {b:.12g}) mm: {reason}")
            # Main flange sizes are global constants in this profile. Reuse the
            # same per-piece strength as point checks, including approved F36.
            piece_strengths = ({p["piece"]: p["sigma_adm_kgcm2"]
                                for c in material_checks for p in c["pieces"]}
                               if material_records is not None else None)
            ratios = _ratios(rectangles, moment, profile.geometry.calculation_n_beams(sec_mid),
                             material_ids, admissibles, fs_required, piece_strengths)
            local_best = 0.0

            def at(t):
                nonlocal local_best
                x = a+(b-a)*t
                sample = float(np.nextafter(a,b)) if t == 0 else float(np.nextafter(b,a)) if t == 1 else x
                side = "derecho" if t == 0 else "izquierdo" if t == 1 else "interior"
                local_best = max(local_best, point(x, side,
                    moment=moment(t) if t in (0., 1.) else None,
                    shear=moment.deriv()(t)/(b-a) if t in (0., 1.) else None, sample_x=sample))

            for t in (0., .5, 1.):
                at(t)
            pairs = []
            for num, den in ratios:
                degree = max(num.degree(), den.degree())
                # Keep construction uncertainty through every subdivision;
                # it must not disappear when small subinterval coefficients do.
                eps = 512*np.finfo(float).eps
                pairs.append((_bernstein(num, degree), _bernstein(den, degree),
                              eps*sum(abs(num.coef)), eps*sum(abs(den.coef))))
                derivative = num.deriv()*den-num*den.deriv()
                # Seeds only: missed/complex/multiple roots cannot defeat bounds.
                for root in derivative.roots():
                    if abs(root.imag) <= 1e-9 and 0 < root.real < 1:
                        at(float(root.real))
            serial = 0
            queue = [(-_bound(pairs), serial, 0., 1., 0, pairs)]
            final_upper = math.inf
            while queue:
                upper = -queue[0][0]
                # The existing stress denominator floor can only increase U.
                floor_u = max(fs_required*1e-12/(piece_strengths[r[0]] if piece_strengths is not None else
                              admissibles[component_material_for_rect(r[0],material_ids)[1]])
                              for r in rectangles)
                upper = max(upper, floor_u)
                tol = options.utilization_atol+options.utilization_rtol*abs(local_best)
                if upper-local_best <= tol and (local_best > 1 or upper <= 1):
                    final_upper = max(upper, local_best)
                    break
                _, _, ta, tb, depth, values = heapq.heappop(queue)
                if depth >= options.max_depth:
                    raise ValueError("Límite de refinamiento; extremo/cumplimiento no acreditado")
                tm = (ta+tb)/2
                at(tm)
                left, right = [], []
                for num, den, num_error, den_error in values:
                    nl,nr = _split(num)
                    dl,dr = _split(den)
                    num_error += 16*np.finfo(float).eps*max(abs(num))
                    den_error += 16*np.finfo(float).eps*max(abs(den))
                    left.append((nl,dl,num_error,den_error))
                    right.append((nr,dr,num_error,den_error))
                for start,end,child in ((ta,tm,left),(tm,tb,right)):
                    serial += 1
                    heapq.heappush(queue,(-_bound(child),serial,start,end,depth+1,child))
            if material_complete:
                covered.append((a,b))
            uppers.append(final_upper)
        except (ValueError, TypeError, ArithmeticError, np.linalg.LinAlgError) as exc:
            diagnostics.append(f"Tramo [{a:g}, {b:g}] mm: {exc}")
    complete = bool(covered) and not diagnostics and lo == domain[0] and hi == domain[1]
    return LongitudinalResult(domain, fs_required, complete, critical, tuple(covered),
                              tuple(diagnostics), evaluations, max(uppers) if complete else None,
                              verified_critical=verified_critical,
                              design_scope=DESIGN_SCOPE if material_records is not None else "")
