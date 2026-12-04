"""Vehicle demands adapted to the existing two-beam, component/material checks.

No equilibrium or resistance formulas live here. Flexure uses the existing
bounded longitudinal search; shear retains the existing pointwise scope.
"""
from dataclasses import dataclass, asdict
from math import isclose
import numpy as np

from semi_beam.engine.diagrams import VMDiagram
from semi_beam.sections.longitudinal_check import evaluate_longitudinal
from semi_beam.sections.shear_check import shear_check_data


@dataclass(frozen=True)
class BeamDefinition:
    profile: object
    material_ids: dict
    admissibles: dict
    material_records: dict
    fs_required: float


def vehicle_diagram(result):
    """mm, kgf, kgf.mm; full vehicle, upward force and sagging moment positive."""
    def column(rows, index):
        return np.array([r[index] for r in rows], dtype=float)
    return VMDiagram(0., result.end, column(result.forces, 0), column(result.forces, 1),
                     column(result.udls, 0), column(result.udls, 1), -column(result.udls, 2),
                     np.array([], dtype=float), np.array([], dtype=float))


def tied(points):
    """Keep numerical ties, including different components, sides and cases."""
    if not points:
        return ()
    maximum = max(p['utilization'] for p in points)
    return tuple(p for p in points if isclose(p['utilization'], maximum, rel_tol=1e-8, abs_tol=1e-10))


def verify_case(row, definition):
    output = dict(id=row['id'], name=row['name'], status='No calculable', complete=False,
                  ok=None, governing=(), shear=(), flexure=None, diagnostics=())
    result = row.get('result')
    if result is None:
        return dict(output, diagnostics=(row.get('error') or 'Caso sin calcular',))
    profile = definition.profile
    if not profile.stations:
        return dict(output, status='No calculable' if profile.diagnostics else 'Sección no definida',
                    diagnostics=profile.diagnostics)
    # The editor's rule is two beams. A composite already includes both; the
    # reused checks decide their multiplier. Never halve a vehicle demand here.
    if profile.geometry.n_beams != 2:
        return dict(output, diagnostics=('Reparto no compatible: se requieren los dos largueros del verificador.',))
    candidates = {}
    def observe(check):
        p = dict(asdict(check), check='Flexión', required=definition.fs_required)
        candidates[(check.x_mm, check.side, check.component)] = p
    flexure = evaluate_longitudinal(profile, vehicle_diagram(result), (0., result.end),
        definition.material_ids, definition.admissibles, definition.fs_required,
        material_records=definition.material_records, on_check=observe)
    lo, hi = profile.stations[0].x_mm, profile.stations[-1].x_mm
    positions = {0., result.end, *result.breaks, *profile.breakpoints_mm}
    if flexure.critical:
        positions.add(flexure.critical.x_mm)
    shear, diagnostics = [], list(flexure.diagnostics)
    for x in sorted(positions):
        if not 0 <= x <= result.end or not lo <= x <= hi:
            continue  # Do not extrapolate section properties beyond defined stations.
        for side in (-1, 1):
            sample = float(np.nextafter(x, -np.inf if side < 0 else np.inf))
            if not max(0., lo) <= sample <= min(result.end, hi):
                continue
            try:
                sec = profile.section_at(sample)
                data = shear_check_data(sec, result.V(x, side),
                    definition.admissibles.get(definition.material_ids['web']),
                    n_beams=profile.geometry.n_beams, material_ids=definition.material_ids,
                    admissibles=definition.admissibles, material_records=definition.material_records)
                assessment = data['assessment']
                fs = data['fs_shear']
                shear.append(dict(x_mm=x, side='izquierdo' if side < 0 else 'derecho',
                    component='Viga principal - alma', material=definition.material_ids['web'],
                    check='Cortante puntual', required=1., fs=fs,
                    utilization=1/fs if fs else 0., moment_kgf_cm=result.M(x)/10.,
                    shear_kgf=result.V(x, side), accredited=assessment['complete'],
                    assessment=assessment))
                diagnostics.extend(assessment.get('diagnostics', ()))
            except (ValueError, TypeError, ArithmeticError) as exc:
                diagnostics.append(f'Cortante x={x:g} mm: {exc}')
    complete = flexure.complete and bool(shear) and all(p['assessment']['complete'] for p in shear) and not diagnostics
    failed = flexure.status.startswith('No cumple') or any(p['assessment']['ok'] is False for p in shear)
    return dict(output, status='No cumple' if failed else 'Cumple' if complete else 'No calculable',
                complete=complete, ok=False if failed else True if complete else None,
                governing=tied([*candidates.values(), *shear]), shear=tuple(shear),
                flexure=flexure, diagnostics=tuple(dict.fromkeys(diagnostics)))


def summarize(results):
    complete = bool(results) and all(r['complete'] for r in results)
    failed = any(r['ok'] is False for r in results)
    points = [dict(p, case_id=r['id'], case_name=r['name']) for r in results for p in r['governing']]
    return dict(complete=complete, status='No cumple' if failed else 'Cumple' if complete else 'Verificación incompleta',
                governing=tied(points))
