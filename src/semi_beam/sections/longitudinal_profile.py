"""Longitudinal section snapshot, independent of Qt.

Legacy geometry rules: interpolate dimensions (not inertia), hold discrete
options to the right of each station, extend endpoint geometry constantly.
ISection describes one beam; CompositeSection already contains both beams.
The explicit EI adapter below forbids extension beyond station coverage.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from semi_beam.sections.i_section import CompositeSection, ISection, IN_TO_MM, SectionRect
from semi_beam.sections.web_configuration import WEB_INNER_FACE_MM, validate_web_count


BASTIDOR_LATERAL_DISTANCIA_MM = 1250.0
BASTIDOR_LATERAL_ESPESOR_MM = 4.7625
BASTIDOR_LATERAL_ALA_MM = 45.0
CHAPON_ANCHO_MM = 1050.0
FRAME_REINFORCEMENT_OFFSET_FROM_BASTIDOR_MM = 40.0
VIGA_LEFT_FACE_INTERIOR_MM = -389.0
VIGA_LEFT_FACE_EXTERIOR_MM = -516.0
VIGA_RIGHT_FACE_INTERIOR_MM = 389.0
VIGA_RIGHT_FACE_EXTERIOR_MM = 516.0


def in_to_mm(value: float) -> float:
    return float(value) * IN_TO_MM


class WebGeometryError(ValueError):
    pass


def build_web_rects(
    *,
    b_f_mm: float,
    t_web_mm: float,
    h_web_mm: float,
    y0_mm: float,
    web_count: int = 1,
    x_center_mm: float = 0.0,
    label_prefix: str = "alma",
) -> list[SectionRect]:
    b_f = float(b_f_mm)
    t = float(t_web_mm)
    h = float(h_web_mm)
    y0 = float(y0_mm)
    xc = float(x_center_mm)

    count = validate_web_count(web_count)
    if not np.all(np.isfinite((b_f, t, h, y0, xc))) or min(b_f, t, h) <= 0:
        raise WebGeometryError("Dimensiones de alma inválidas.")
    if count == 1:
        if t > b_f:
            raise WebGeometryError("El alma excede el ancho de la planchuela.")
        return [SectionRect(xc - t / 2.0, y0, t, h, label_prefix)]

    d = WEB_INNER_FACE_MM
    if d + t > b_f / 2.0:
        raise WebGeometryError("Las almas laterales exceden el ancho de la planchuela.")
    if count == 3 and t / 2.0 >= d:
        raise WebGeometryError("El alma central no deja espacio libre respecto de las laterales.")

    rects = [
        SectionRect(xc - d - t, y0, t, h, f"{label_prefix}_izq"),
        SectionRect(xc + d, y0, t, h, f"{label_prefix}_der"),
    ]
    if count == 3:
        rects.append(SectionRect(xc - t / 2.0, y0, t, h, f"{label_prefix}_central"))
    return rects


@dataclass(frozen=True)
class SectionGeometry:
    """Effective options, captured as numbers; dimensions in mm except *_in."""
    t_top_in: float
    t_bot_in: float
    n_beams: int = 2
    include_bastidor: bool = False
    bastidor_height_mm: float = 170.0
    include_piso: bool = False
    piso_thickness_mm: float = 3.0
    piso_width_mm: float = 2430.0
    include_chapon: bool = False
    chapon_thickness_mm: float = 6.35
    chapon_end_mm: Optional[float] = None
    include_frame_reinforcement: bool = False
    frame_reinforcement_thickness_mm: float = 6.35

    def includes_chapon_at(self, station_mm: Optional[float]) -> bool:
        end = self.chapon_end_mm
        return (self.include_chapon and station_mm is not None and end is not None
                and np.isfinite(end) and end > 0.0
                and 0.0 <= float(station_mm) <= end)

    def make_base_section(self, h_web_mm: float, t_web_in: float) -> ISection:
        b_f_in = 5.0
        t_top_in = self.t_top_in
        t_bot_in = self.t_bot_in
        return ISection(
            b_f_mm=in_to_mm(b_f_in),
            t_top_mm=in_to_mm(t_top_in),
            t_bot_mm=in_to_mm(t_bot_in),
            h_web_mm=float(h_web_mm),
            t_web_mm=in_to_mm(float(t_web_in)),
        )

    def double_i_rects(
        self,
        sec: ISection,
        *,
        web_count: int = 1,
    ) -> list[SectionRect]:
        left_x0 = VIGA_LEFT_FACE_EXTERIOR_MM
        right_x0 = VIGA_RIGHT_FACE_INTERIOR_MM
        left_web_center = 0.5 * (VIGA_LEFT_FACE_EXTERIOR_MM + VIGA_LEFT_FACE_INTERIOR_MM)
        right_web_center = 0.5 * (VIGA_RIGHT_FACE_INTERIOR_MM + VIGA_RIGHT_FACE_EXTERIOR_MM)
        left_webs = build_web_rects(
            b_f_mm=sec.b_f_mm,
            t_web_mm=sec.t_web_mm,
            h_web_mm=sec.h_web_mm,
            y0_mm=sec.t_bot_mm,
            web_count=web_count,
            x_center_mm=left_web_center,
            label_prefix="viga_izq_alma",
        )
        right_webs = build_web_rects(
            b_f_mm=sec.b_f_mm,
            t_web_mm=sec.t_web_mm,
            h_web_mm=sec.h_web_mm,
            y0_mm=sec.t_bot_mm,
            web_count=web_count,
            x_center_mm=right_web_center,
            label_prefix="viga_der_alma",
        )
        return [
            SectionRect(left_x0, 0.0, sec.b_f_mm, sec.t_bot_mm, "viga_izq_ala_inf"),
            *left_webs,
            SectionRect(left_x0, sec.t_bot_mm + sec.h_web_mm, sec.b_f_mm, sec.t_top_mm, "viga_izq_ala_sup"),
            SectionRect(right_x0, 0.0, sec.b_f_mm, sec.t_bot_mm, "viga_der_ala_inf"),
            *right_webs,
            SectionRect(right_x0, sec.t_bot_mm + sec.h_web_mm, sec.b_f_mm, sec.t_top_mm, "viga_der_ala_sup"),
        ]

    def frame_reinforcement_rects(self, top_y_mm: float) -> list[SectionRect]:
        t = self.frame_reinforcement_thickness_mm
        frame_height = self.bastidor_height_mm
        # The C flanges already account for the material at both intersections.
        h = frame_height - 2.0 * BASTIDOR_LATERAL_ESPESOR_MM
        y0 = float(top_y_mm) - frame_height + BASTIDOR_LATERAL_ESPESOR_MM
        x_left = -BASTIDOR_LATERAL_DISTANCIA_MM + FRAME_REINFORCEMENT_OFFSET_FROM_BASTIDOR_MM
        x_right = BASTIDOR_LATERAL_DISTANCIA_MM - FRAME_REINFORCEMENT_OFFSET_FROM_BASTIDOR_MM
        return [
            SectionRect(x_left - t / 2.0, y0, t, h, "bastidor_izq_refuerzo"),
            SectionRect(x_right - t / 2.0, y0, t, h, "bastidor_der_refuerzo"),
        ]

    def bastidor_lateral_rects(self, top_y_mm: float) -> list[SectionRect]:
        h = self.bastidor_height_mm
        t = BASTIDOR_LATERAL_ESPESOR_MM
        ala = BASTIDOR_LATERAL_ALA_MM
        y0 = float(top_y_mm) - h
        x_left = -BASTIDOR_LATERAL_DISTANCIA_MM
        x_right = BASTIDOR_LATERAL_DISTANCIA_MM
        return [
            SectionRect(x_left - t / 2.0, y0, t, h, "bastidor_izq_alma"),
            SectionRect(x_left + t / 2.0, y0, ala, t, "bastidor_izq_ala_inf"),
            SectionRect(x_left + t / 2.0, top_y_mm - t, ala, t, "bastidor_izq_ala_sup"),
            SectionRect(x_right - t / 2.0, y0, t, h, "bastidor_der_alma"),
            SectionRect(x_right - t / 2.0 - ala, y0, ala, t, "bastidor_der_ala_inf"),
            SectionRect(x_right - t / 2.0 - ala, top_y_mm - t, ala, t, "bastidor_der_ala_sup"),
        ]

    def piso_rects(self, top_y_mm: float) -> list[SectionRect]:
        thickness = self.piso_thickness_mm
        width = self.piso_width_mm
        return [
            SectionRect(
                -width / 2.0,
                float(top_y_mm),
                width,
                thickness,
                "piso",
            )
        ]

    def chapon_rects(self, bottom_y_mm: float) -> list[SectionRect]:
        thickness = self.chapon_thickness_mm
        return [
            SectionRect(
                -CHAPON_ANCHO_MM / 2.0,
                float(bottom_y_mm) - thickness,
                CHAPON_ANCHO_MM,
                thickness,
                "chapon",
            )
        ]

    def make_section(
        self,
        h_web_mm: float,
        t_web_in: float,
        *,
        station_mm: Optional[float] = None,
        web_count: int = 1,
    ) -> ISection | CompositeSection:
        validate_web_count(web_count)
        base = self.make_base_section(h_web_mm, t_web_in)
        include_bastidor = self.include_bastidor
        include_piso = self.include_piso
        include_chapon = self.includes_chapon_at(station_mm)
        include_frame_reinforcement = (self.include_bastidor and self.include_frame_reinforcement)
        if not include_bastidor and not include_piso and not include_chapon and web_count == 1 and not include_frame_reinforcement:
            build_web_rects(b_f_mm=base.b_f_mm, t_web_mm=base.t_web_mm,
                            h_web_mm=base.h_web_mm, y0_mm=base.t_bot_mm, web_count=web_count)
            return base

        rects = self.double_i_rects(
            base,
            web_count=web_count,
        )
        chapon_end = self.chapon_end_mm
        if include_frame_reinforcement:
            rects.extend(self.frame_reinforcement_rects(base.H_mm))
        if include_chapon:
            rects.extend(self.chapon_rects(0.0))
        if include_bastidor:
            rects.extend(self.bastidor_lateral_rects(base.H_mm))
        if include_piso:
            rects.extend(self.piso_rects(base.H_mm))
        return CompositeSection(
            base_section=base,
            rects=tuple(rects),
            includes_bastidor_lateral=include_bastidor,
            bastidor_lateral_height_mm=self.bastidor_height_mm if include_bastidor else 0.0,
            includes_piso=include_piso,
            piso_thickness_mm=self.piso_thickness_mm if include_piso else 0.0,
            piso_width_mm=self.piso_width_mm if include_piso else 0.0,
            includes_chapon=include_chapon,
            chapon_thickness_mm=self.chapon_thickness_mm if include_chapon else 0.0,
            chapon_width_mm=CHAPON_ANCHO_MM if include_chapon else 0.0,
            chapon_start_mm=0.0 if include_chapon else 0.0,
            chapon_end_mm=float(chapon_end) if include_chapon and chapon_end is not None else 0.0,
        )

    def calculation_n_beams(self, sec: ISection | CompositeSection) -> int:
        return 1 if isinstance(sec, CompositeSection) else int(self.n_beams)


@dataclass(frozen=True)
class SectionStation:
    x_mm: float
    h_web_mm: float
    t_web_in: float
    web_count: int = 1


@dataclass(frozen=True)
class LongitudinalSectionProfile:
    """Numeric snapshot. Invalid rows are omitted only for legacy evaluation.

    diagnostics records omissions for the stricter EI adapter. Repeated x uses
    the last valid row, exactly as the widget did. Input containers are copied.
    """
    geometry: SectionGeometry
    stations: tuple[SectionStation, ...]
    diagnostics: tuple[str, ...] = ()
    # Retain input identity for resistance coverage diagnostics. Legacy sorting,
    # duplicate selection and EI behavior remain unchanged.
    source_stations: tuple[SectionStation, ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        object.__setattr__(self, "source_stations", tuple(self.stations))
        samples = {}
        diagnostics = list(self.diagnostics)
        for row, station in enumerate(self.stations, 1):
            try:
                if station.h_web_mm <= 0:
                    raise ValueError("altura de alma no positiva")
                self.geometry.make_section(
                    station.h_web_mm, station.t_web_in, station_mm=station.x_mm,
                    web_count=station.web_count,
                ).props_mm()
            except Exception as exc:
                diagnostics.append(f"Estación {row}: {exc}")
                continue
            samples[float(station.x_mm)] = station
        object.__setattr__(self, "stations", tuple(samples[x] for x in sorted(samples)))
        object.__setattr__(self, "diagnostics", tuple(diagnostics))

    @property
    def breakpoints_mm(self) -> tuple[float, ...]:
        points = {s.x_mm for s in self.stations}
        if self.geometry.include_chapon and self.geometry.chapon_end_mm is not None:
            points.update((0.0, self.geometry.chapon_end_mm))
        return tuple(sorted(points))

    def _interpolated(self, x_mm):
        xq = np.asarray(x_mm, dtype=float).reshape(-1)
        if not self.stations:
            raise ValueError("Perfil sin estaciones válidas.")
        xs = np.asarray([s.x_mm for s in self.stations], dtype=float)
        heights = np.interp(xq, xs, [s.h_web_mm for s in self.stations])
        thicknesses = np.interp(xq, xs, [s.t_web_in for s in self.stations])
        indices = np.clip(np.searchsorted(xs, xq, side="right") - 1, 0, xs.size - 1)
        for x, index, hweb, tweb_in in zip(xq, indices, heights, thicknesses):
            station = self.stations[index]
            yield float(x), float(hweb), float(tweb_in), station.web_count

    def section_at(self, x_mm: float) -> ISection | CompositeSection:
        x, h, t, count = next(self._interpolated([x_mm]))
        return self.geometry.make_section(h, t, station_mm=x, web_count=count)

    def has_uniform_geometry(self, domain_mm: tuple[float, float]) -> bool:
        """Sufficient uniform-EI evidence for the existing piecewise geometry.

        Check every expression boundary and both lateral states. Height, web
        thickness are affine on each interval; web count is discrete;
        remaining dimensions are global constants. Equal signatures therefore
        establish constant geometry, unlike equal I at the domain endpoints.
        Validation/coverage is the caller's responsibility (prepare_ei).
        """
        a, b = domain_mm
        edges = sorted({a, b, *(x for x in self.breakpoints_mm if a <= x <= b)})
        probes = set(edges)
        for left, right in zip(edges, edges[1:]):
            probes.update((np.nextafter(left, right), np.nextafter(right, left)))
        signatures = {
            (h, t, count, self.geometry.includes_chapon_at(x))
            for x, h, t, count in self._interpolated(sorted(probes))
        }
        return len(signatures) == 1

    def inertia_mm4(self, x_mm) -> Optional[np.ndarray]:
        """Whole-section I, flat output as in the existing UI; legacy extension."""
        xq = np.asarray(x_mm, dtype=float).reshape(-1)
        if not self.stations or xq.size == 0:
            return None
        ix = np.empty_like(xq)
        cache = {}
        for i, (x, hweb, tweb_in, count) in enumerate(self._interpolated(xq)):
            key = (hweb, tweb_in, count, self.geometry.includes_chapon_at(x))
            if key not in cache:
                sec = self.geometry.make_section(
                    hweb, tweb_in, station_mm=x, web_count=count)
                cache[key] = float(sec.props_mm()["Ix_mm4"]) * self.geometry.calculation_n_beams(sec)
            ix[i] = cache[key]
        return ix

    def prepare_ei(self, *, E_kgf_mm2: float, domain_mm: tuple[float, float]):
        """Explicit adapter for the opt-in rigid three-support variable_ei model.

        Historical consumers use inertia_mm4 and retain their legacy contract.

        E [kgf/mm²] * whole-section I [mm⁴] = EI [kgf*mm²].
        Loads/moments must refer to that same whole section. No extra factor 2.
        Requires two distinct stations covering the requested domain; no
        implicit extension, missing rows, missing active geometry or nonfinite
        dimensions. Declaring a domain does not validate the vehicle model.
        Numerical quadrature tolerances belong to EITolerances at solver call.
        """
        # Lazy import: ordinary section evaluation does not load the solver.
        from semi_beam.engine.variable_ei import EIProfile

        if self.diagnostics:
            raise ValueError("Perfil incompleto/inválido: " + "; ".join(self.diagnostics))
        if len(self.stations) < 2:
            raise ValueError("EI requiere al menos dos estaciones distintas para declarar cobertura.")
        e = float(E_kgf_mm2)
        if not np.isfinite(e) or e <= 0:
            raise ValueError("E [kgf/mm²] debe ser positivo y finito.")
        g = self.geometry
        dimensions = [g.t_top_in, g.t_bot_in, g.n_beams]
        if g.include_bastidor:
            dimensions.append(g.bastidor_height_mm - 2*BASTIDOR_LATERAL_ESPESOR_MM)
            if g.include_frame_reinforcement:
                dimensions.append(g.frame_reinforcement_thickness_mm)
        if g.include_piso:
            dimensions.extend((g.piso_thickness_mm, g.piso_width_mm))
        if g.include_chapon:
            if g.chapon_end_mm is None:
                raise ValueError("Chapón activo sin longitud válida.")
            dimensions.extend((g.chapon_thickness_mm, g.chapon_end_mm))
        for station in self.stations:
            if not np.isfinite(station.x_mm):
                raise ValueError("Posición de estación no finita.")
            dimensions.extend((station.h_web_mm, station.t_web_in))
            validate_web_count(station.web_count)
        if not np.all(np.isfinite(dimensions)) or min(dimensions) <= 0:
            raise ValueError("Dimensiones activas y número de vigas deben ser positivos finitos.")
        if int(g.n_beams) != g.n_beams:
            raise ValueError("Número de vigas debe ser entero.")
        domain = tuple(float(x) for x in domain_mm)

        def evaluate(x):
            x = np.asarray(x, dtype=float)
            if (not np.all(np.isfinite(x)) or np.any(x < domain[0])
                    or np.any(x > domain[1])):
                raise ValueError("EI fuera del dominio declarado.")
            if x.size == 0:
                return np.empty_like(x)
            with np.errstate(over="ignore", invalid="ignore"):
                return (e * self.inertia_mm4(x)).reshape(x.shape)

        breaks = tuple(x for x in self.breakpoints_mm if len(domain) == 2 and domain[0] <= x <= domain[1])
        profile = EIProfile(evaluate, domain, breaks, "kgf*mm^2")
        if domain[0] < self.stations[0].x_mm or domain[1] > self.stations[-1].x_mm:
            raise ValueError("Dominio fuera de cobertura de estaciones; no se extrapola EI.")
        # Check actual values and lateral geometry at every expression change.
        # This is a validation of the given dimensions, not an error bound.
        edges = sorted({*domain, *breaks})
        probes = set(edges)
        for a, b in zip(edges, edges[1:]):
            probes.update((np.nextafter(a, b), (a+b)/2, np.nextafter(b, a)))
        try:
            profile.values(np.array(sorted(probes)))
        except ValueError:
            # Diagnostic only: locate the offending probe without changing
            # geometry, accepting omissions or extending coverage.
            for x in sorted(probes):
                try:
                    profile.values(np.array([x]))
                except ValueError as exc:
                    raise ValueError(f"Perfil EI no válido en x={x:g} mm: {exc.__cause__ or exc}") from exc
            raise
        return profile
