# Validación y cierre de etapa

Este documento registra las comprobaciones reproducibles del estado actual de Calculeitor. Los resultados corresponden al árbol de trabajo validado el 18 de septiembre de 2026.

## Estado de la suite

La suite completa contiene y aprobó **174 pruebas**:

```powershell
$env:Path = "$PWD\.venv\Scripts;$env:Path"
python -m pytest -p no:cacheprovider -q
```

Resultado observado:

```text
174 passed in 65.66s (0:01:05)
```

En el entorno auditado, `rtk pytest -p no:cacheprovider -q` informó `Pytest: No tests collected`. La validación se repitió con el mismo `.venv` mediante `rtk proxy python -m pytest -p no:cacheprovider -q`, que ejecutó las 174 pruebas.

## Cobertura de regresión relevante

| Área | Evidencia automatizada principal |
|---|---|
| Reacciones de dos y tres apoyos | `tests/test_reactions_2support.py`, `tests/test_reactions_3support.py` |
| Diagramas e integración con los flujos de unidad | `tests/test_study_storage.py`, pruebas de resolución y actualización del canvas |
| Flecha e `I(x)` variable | `tests/test_deflection.py`, `tests/test_main_canvas_partial_invalidation.py` |
| Wnec, Wdisp y componente gobernante | `tests/test_study_storage.py` |
| Exportación de Wnec/Wdisp a DOCX | `tests/test_memoria_docx.py` |
| Dependencia refuerzo-bastidor | `tests/test_composite_section_geometry.py` |
| Eliminación de áreas solapadas | `test_bastidor_reinforcement_matches_physical_union` |
| Taper de altura y taper combinado altura/espesor | `test_taper_interpolates_dimensions_and_recalculates_inertia` |
| Continuidad dentro del taper | `test_taper_is_continuous_at_interior_points_and_section_stations` |
| Discontinuidad exacta del chapón | `test_chapon_profile_has_exact_local_limits_even_without_boundary_rows`, `test_chapon_ends_abruptly_inside_taper_with_recomputed_centroid` |
| Doble alma y cambio discreto | `test_double_web_profile_changes_at_station_without_artificial_taper`, `test_double_web_activation_jumps_while_base_dimensions_taper` |
| Normalización de separación antigua y cantidad 1–3 | `test_legacy_double_web_offsets_normalize_to_fixed_gap_between_stations`, `tests/test_web_count.py` |
| Secciones uniformes | `test_uniform_sections_without_local_reinforcements_keep_existing_profile` |

Los benchmarks Bitren de las secciones siguientes se reprodujeron durante esta auditoría con el motor actual. No están codificados como casos de regresión dedicados; por eso se informan como validación histórica reproducible y no como cobertura automatizada.

## Benchmark histórico Bitren

### Caso A: Semirremolque de 2.ª especie

Datos:

- largo de referencia: `L = 12300 mm`;
- apoyos: `x_A = 1100 mm`, `x_B = 9290 mm`;
- carga `3200 kgf` en `x = 6150 mm`;
- carga `22000 kgf` en `x = 6940 mm`.

El motor actual obtiene, conservando precisión completa:

| Reacción | Calculeitor | Valor histórico |
|---|---:|---:|
| `R1` | `7539,438339 kgf` | `7539,4 kgf` |
| `R2` | `17660,561661 kgf` | `17660,6 kgf` |

Los residuales observados fueron `sum(Fy) = 0` y `sum(M0) = -2,98e-8 kgf·mm`, este último dentro del error de punto flotante.

| `x` [mm] | `M` con reacciones exactas [kgf·cm] | `M` histórico [kgf·cm] |
|---:|---:|---:|
| 2000 | 678.549,4505 | 678.546,0 |
| 4500 | 2.563.409,0354 | 2.563.396,0 |
| 6150 | 3.807.416,3614 | 3.807.397,0 |
| 6940 | 4.150.231,9902 | 4.150.209,6 |

Al recalcular el diagrama con `R1 = 7539,4 kgf` y `R2 = 17660,6 kgf`, se reproducen exactamente los cuatro momentos históricos de la tabla. La diferencia no proviene de otra formulación de equilibrio: la memoria antigua reutiliza las reacciones redondeadas.

### Caso B: Semirremolque de 1.ª especie

Datos:

- largo de referencia: `L = 10200 mm`;
- apoyos: `x_A = 2000 mm`, `x_B = 9230 mm`;
- carga `3000 kgf` en `x = 5000 mm`;
- carga `22000 kgf` en `x = 5600 mm`;
- carga `7539,4 kgf` en `x = 10200 mm`.

| Reacción | Calculeitor | Valor histórico |
|---|---:|---:|
| `R1` | `11789,319779 kgf` | `11789,3 kgf` |
| `R2` | `20750,080221 kgf` | `20750,1 kgf` |

Los residuales observados fueron `sum(Fy) = 0` y `sum(M0) = -2,98e-8 kgf·mm`.

| `x` [mm] | `M` con reacciones exactas [kgf·cm] | `M` histórico [kgf·cm] |
|---:|---:|---:|
| 2500 | 589.465,9889 | 589.465,0 |
| 4500 | 2.947.329,9447 | 2.947.325,0 |
| 5000 | 3.536.795,9336 | 3.536.790,0 |
| 5600 | 4.064.155,1203 | 4.064.148,0 |
| 9230 | -731.321,8000 | -731.336,1 |

Usando las reacciones históricas redondeadas, los cinco momentos históricos se reproducen. Calculeitor conserva las reacciones sin redondear durante el equilibrio y redondea solo al presentar.

### Reproducción desde el motor

Los casos pueden reproducirse con `solve_reactions_2support` y `build_V_M`:

1. crear las cargas como `PointForce` con etiquetas `P1`, `P2`, etc.;
2. resolver las reacciones en las dos coordenadas de apoyo;
3. agregar `RA` y `RB` como fuerzas ascendentes al diagrama;
4. evaluar `diag.eval_M(x) / 10` para convertir de `kgf·mm` a `kgf·cm`;
5. repetir con reacciones redondeadas a una décima para reproducir la memoria histórica.

## Benchmark histórico de módulo resistente

La memoria histórica adopta para F36:

\[
\sigma_{F36}=3600\ \text{kgf/cm}^2
\]

Para `M = 3.536.790 kgf·cm`:

\[
W_{nec,hist}=\frac{3.536.790}{3600}
=982,4417\ \text{cm}^3
\approx982,4\ \text{cm}^3
\]

La base vigente de Calculeitor contiene `F36 = 3619,993 kgf/cm²`. Con el mismo momento, el valor moderno es `Wnec = 977,0157 cm³`. La diferencia es legítima y proviene de la propiedad resistente almacenada, no de una fórmula distinta.

La memoria histórica también permite reconstruir:

\[
\frac{2818,4}{982,4}=2,8688925
\]

Aunque ese documento mostraba `2,9`, el cociente crudo es menor que `2,9`; no debe afirmarse que verifica contra un requisito exacto de `2,9`. Calculeitor decide con el FS sin redondear y usa el redondeo solo para presentación.

## Validación de Wnec/Wdisp

Las pruebas vigentes verifican que:

- `FS_gob` es el menor FS válido entre componentes;
- Wnec y Wdisp pertenecen al mismo componente gobernante;
- `Wdisp/Wnec` coincide con el FS crudo con tolerancias de hasta `1e-12`;
- la tabla y el DOCX muestran la terminología Wnec/Wdisp;
- un caso con bastidor SAE1010 gobierna con `Wnec = 1926,8925066 cm³`, `Wdisp = 2357,8415624 cm³` y `FS = 1,2236497648`;
- una sección homogénea F36 conserva `Wnec = |M|/sigma_F36`.

La síntesis anterior `max(Wnec_i)` junto con `I/c_max` podía mezclar dos componentes o fibras. La etapa no cambió la verificación por componente; corrigió la pareja representada en UI y memoria para que sea la del gobernante.

## Validación geométrica del refuerzo de bastidor

La prueba de unión física integra de forma independiente la unión de rectángulos por franjas horizontales y la compara con la sección generada. Se parametrizan alturas de bastidor de `130` y `170 mm` y espesores de refuerzo `3/16`, `1/4`, `5/16` y `3/8 in`.

Para el caso auditado:

- altura de bastidor: `170 mm`;
- espesor del perfil C: `4,7625 mm`;
- espesor de refuerzo: `6,35 mm`;
- cuatro intersecciones antiguamente superpuestas;
- área duplicada eliminada: `4 x 6,35 x 4,7625 = 120,9675 mm²`.

La prueba también comprueba que ningún par de rectángulos de la geometría corregida tiene área de solape significativa y que área, centroide e inercia coinciden con la unión física independiente.

## Validación de taper y discontinuidades

Para dos estaciones con alas `127 x 12,7 mm`, alma de `6,35 mm` y altura `450 -> 300 mm`, el punto medio reconstruye `h = 375 mm`:

| Método | `I` [mm⁴] |
|---|---:|
| Reconstrucción de geometría en el punto medio | 298.334.341,3963 |
| Interpolación lineal de `I` entre extremos | 314.104.169,5213 |

La prueba rechaza explícitamente la interpolación directa de `I`. Otras regresiones comprueban taper combinado de altura y espesor, continuidad numérica en puntos interiores y estaciones, secciones uniformes, interpolación de separación de doble alma entre estaciones activas y saltos cuando cambia su activación.

Para el chapón, las pruebas evalúan puntos a ambos lados del extremo y confirman la convención inclusiva `0 <= x <= L_chapón`: la inercia reforzada se conserva exactamente en `x = L_chapón` y cambia inmediatamente después, sin transición artificial.

## Cambios cerrados en esta etapa

- Wreq/Wcrit se presentan conceptualmente como Wnec/Wdisp.
- La pareja mostrada corresponde al componente gobernante.
- El refuerzo de bastidor depende estructuralmente del bastidor activo.
- Se eliminó el doble conteo en las intersecciones del refuerzo con las alas del perfil C.
- `I(x)` se reconstruye desde la geometría interpolada.
- Se preservan las discontinuidades físicas del chapón y la doble alma.
- La cobertura de regresión se amplió hasta la suite vigente de 174 pruebas.

El repositorio no posee changelog ni release notes. Este resumen documenta el cierre técnico sin introducir un mecanismo de versionado nuevo.
