# Plan de confiabilidad — etapa 1 de Calculeitor / semi_beam

> **Estado más reciente — diagnóstico F16, 2026-11-18: §46.** Caso Lambert contrastado a geometría fija y mediante búsqueda normal; sección, reapertura y DOCX conservan las cargas explícitas. **18 pruebas focalizadas aprobadas; sin cambios productivos.** No se reproduce duplicación automática de una entrada. F16 continúa abierto como limitación informativa y decisión de producto sobre inventario/balance físico; no se implementan descuentos ni nuevos campos. Inventario: diez cierres acotados, F03 mitigado y cinco abiertos.

> **Estado anterior — mapa de recorridos F12, 2026-11-18: §45.** Entradas, consumidores de cálculo/exportación y APIs coexistentes documentados con evidencia estática y **39 pruebas focalizadas aprobadas**. No se cambia producción ni se retira código. **F12 permanece abierto respecto del aislamiento y la identificación de usos externos**; mejora documental completada. Inventario: diez cierres acotados, F03 mitigado y cinco abiertos.

> **Estado anterior — corrección descriptiva Rp2, 2026-11-18: §44.** El resumen lista únicamente apoyos activos como reacciones y presenta Rp2 por separado como carga transferida conocida descendente sobre la primera unidad, con capacidad del enganche posterior no evaluada. Tooltip, DOCX y fuerzas conservados. **F14 sigue abierto respecto de la verificación física independiente.** Inventario sin cambios: diez cierres acotados, F03 mitigado y cinco abiertos.

> **Estado anterior — diagnóstico F14, 2026-11-18: §43.** Rp2=0/2000/4000 kgf se aplica como carga descendente; equilibrio independiente a geometría fija y búsqueda normal comprobados. El autocotejo 100 % ya fue retirado por F07. Persiste una agrupación ambigua en el resumen UI; DOCX lo presenta como carga, sin capacidad independiente. **8 pruebas focalizadas aprobadas; sin cambios productivos. F14 permanece abierto con mitigación parcial.** Inventario sin cambios: diez cierres acotados, F03 mitigado y cinco abiertos.

> **Estado anterior — revisión y corrección documental F02, 2026-11-18: §42.** El botón de resolución ejecuta el barrido real, no la variante legacy. Los dos ejemplos originales conservan sus resultados después de F07/F15; README corregido sin cambiar producción. **22 pruebas focalizadas aprobadas. F02 cerrado exclusivamente como discrepancia documental.** Inventario: diez cierres acotados, F03 mitigado y cinco abiertos (F08, F10, F12, F14 y F16).

> **Estado anterior — corrección descriptiva y gráfica F08, 2026-11-18: §41.** UI y DOCX explican intensidad firmada, resultante y sentido con el tramo efectivo. La q automática exactamente nula conserva su etiqueta/intervalo pero no sus flechas. No se bloquea q negativa ni se modifica el cálculo. **F08 continúa abierto respecto de su admisibilidad física.** Inventario: nueve cierres acotados, F03 mitigado y seis abiertos.

> **Estado anterior — diagnóstico F08, 2026-11-18: §40.** Los tres signos de q cierran equilibrio y V/M con referencia independiente; q negativa llega sin rechazo a UI/DOCX, con sentido poco explícito. Se reproduce además el dibujo ascendente de q=0, sin efecto mecánico. **10 diagnósticos y 53 pruebas de consumidores aprobados**; no se modifica producción. F08 permanece abierto hasta definir el uso de q ascendente y validar el tratamiento. Inventario: nueve cierres acotados, F03 mitigado y seis abiertos.

> **Estado anterior — F13 cerrado para inicio negativo, 2026-11-18: §39.** Ambas tablas históricas rechazan el extremo anterior a x=0 y bloquean cálculo/DOCX, preservando la fila y la recuperación. Suite completa: **887 aprobadas, 2 xfail históricos F03, cero fallos/XPASS**. No cambian solvers ni límites derechos; su definición física pendiente se conserva aparte. Inventario §36.2: nueve cierres acotados, F03 mitigado y seis hallazgos abiertos.

> **Estado anterior — cierre descriptivo F04, 2026-11-18: §37.** UI y DOCX comparten una explicación de levante según configuración, modo y estado. Se conservan las referencias de equilibrio y búsqueda de §36. Validación focalizada ampliada: **61 aprobadas, 2 xfail históricos, cero fallos/XPASS**. No cambia el modelo mecánico. El inventario de esa etapa registraba ocho cierres acotados, F03 mitigado y siete hallazgos abiertos; F13 se diagnosticó después en §38 y se restringió en §39.

> **Estado anterior — trazabilidad del catálogo F10, 2026-11-17: §35.** Confirmado por el usuario: sigma_adm contiene fluencia sin reducir; el FS requerido se aplica en el verificador, sin otra reducción. Se actualizan comentarios y procedencia/pendientes de las notas con fuentes primarias. **No cambian IDs, rangos ni valores resistentes**: STR900MC coincide con la ficha y las ampliaciones ambiguas quedan pendientes. Validación: **173 pruebas aprobadas en dos ejecuciones, cero fallos**. F10 permanece abierto y no se implementa su bloqueo general. F03 conserva la restricción de §33; F07/F11/F15 y los dos xfail históricos mantienen sus estados. La suite completa de §33 y las 62 rutas siguen como evidencia anterior, no como pruebas repetidas en esta etapa.

Fecha: **16 de noviembre de 2026**. Las secciones 1–14 conservan el registro histórico de la etapa de reproducción, en la que **no se modificó código productivo ni se adoptó un modelo físico nuevo**.

**Actualización posterior, misma fecha:** se corrigió exclusivamente el signo de F01 en el working tree. La sección **15** documenta la intervención autorizada, las pruebas actuales y una limitación adicional de cuadratura. Los estados, cantidades y pendientes de las secciones 1–14 corresponden a la etapa anterior, no al resultado posterior a esta corrección. La auditoría original permanece intacta.

**Actualización siguiente, misma fecha:** la sección **16** reproduce y corrige exclusivamente aquella cuadratura de compatibilidad. La sección 15 se conserva como registro de F01 anterior a esta segunda intervención; su pendiente de cuadratura queda atendido en §16. F03 y los demás hallazgos ajenos permanecen abiertos.

**Actualización de apoyos, misma fecha:** la sección **17** resuelve parcialmente F03: selección y transmisión de vínculos activos para deformación elástica. Los estados anteriores se conservan como historia. Permanecen abiertos EI variable hiperestático, suspensión/contacto y las decisiones de geometría inicial/precurvatura; no se modificaron sus modelos.

## 1. Versión, alcance y conservación

> Actualización de entradas, misma fecha: **§18** documenta la corrección de F09 y la política de decimales manuales. Los estados anteriores permanecen como registro histórico.

Rama **main**, commit **f04813e71cc7817851c91b321874cd39fe46b1de**, mismo HEAD que la [auditoría](auditoria_2026-11-16.md) y sus [datos](auditoria_2026-11-16.json). No se hizo fetch; las referencias remotas son las disponibles localmente.

Se contrastaron las huellas de los **99 archivos versionados** registradas por la auditoría: ninguna diferencia. Por lo tanto no hay una corrección productiva posterior a esa revisión que explique cambios en los hallazgos. Se volvieron a leer las rutas prioritarias y se ejecutaron reproducciones nuevas; la coincidencia de hashes por sí sola no se trató como reproducción.

Cambios que ya existían al comenzar:

- AGENTS.md: nivel Caveman lite → full.
- Calculeitor - 1.exe: no versionado; no ejecutado.
- docs/auditoria_2026-11-16.md y docs/auditoria_2026-11-16.json: no versionados.

Se registraron nuevas huellas de esos **102 archivos**, incluido el EXE y ambos documentos, para comprobar su conservación. No se cambió ni se sobrescribió la auditoría.

Instrucciones aplicadas: AGENTS.md, RTK global y skill local RTK-Codex. Se leyó Caveman; el detalle de este entregable prevalece sobre el reporte compacto. La alerta CodeBurn WARNING era histórica: se explicitó el contexto acotado antes de editar. No se alteraron hooks, dependencias ni configuración.

Se agregan exclusivamente:

| Archivo | Contenido |
|---|---|
| tests/test_reliability_stage1_mechanics.py | Referencias analíticas, oráculo independiente por elementos finitos, convergencia y regresiones F01/F03. |
| tests/test_reliability_stage1_numbers.py | Casos de gramática numérica y regresiones F09. |
| tests/test_reliability_stage1_ui.py | Apoyos, admisibilidad, delegado numérico, exportación real a DOCX y 62 rutas de unidades. |
| docs/confiabilidad_etapa1_2026-11-16.md | Este plan, resultados, decisiones y criterios de aceptación. |

La etapa no certifica seguridad estructural. **E** significa reproducido por ejecución; **C**, confirmado por código; **I**, inferencia; **P**, pendiente. Los tests de caracterización describen una conducta existente: que pasen no convierte esa conducta en físicamente admisible.

## 2. Rutas contrastadas

Rutas relativas al repositorio:

| Responsabilidad | Símbolos / evidencia |
|---|---|
| Sumas de cargas y reacciones | src/semi_beam/engine/reactions.py:79,103,185,220: _sum_internal_contributions, _solve_two_support_reactions y solve_reactions_2support/3support. |
| Equivalente | src/semi_beam/engine/equilibrium.py:76: solve_equilibrium. |
| V/M y saltos | src/semi_beam/engine/diagrams.py:66,117,131,183: _eval_M_array, _jump_at, sample, build_V_M. |
| Deformación | src/semi_beam/engine/deflection.py:59,69,101: precamber_profile, compute_deflection_from_moment, compute_total_deflection. |
| Optimización | src/semi_beam/engine/optimizer_loads.py:71,98,197: _limit_margin, _evaluate_config, search_configuration. |
| Cargas reales y levante | src/semi_beam/ui/main_window.py:1765,1899,1923,1979,2025: recálculo de levante, uso de capacidades, evaluación y búsqueda. |
| Apoyos de flecha | src/semi_beam/ui/main_window.py:2508–2520 y UnitTab.deflection_supports:1139. |
| Invalidación / redibujado | src/semi_beam/ui/main_window.py:1635,1645,2384,2403. |
| Exportación | src/semi_beam/ui/main_window.py:3030–3379 y services/memoria_calculo_docx.py:317–354. |
| Números | src/semi_beam/ui/number_parsing.py:6,30,47; numeric_delegate.py:92–139. |
| Sección / materiales | src/semi_beam/sections/i_section.py:32; ui/section_check_panel.py:986,1279,1861,2324; materials/material_db.py:56. |
| Persistencia | src/semi_beam/services/study_storage.py:8–30; UnitTab.export_state/import_state. |

Se contrastaron también los tests existentes de reacciones, deformación, normalización numérica, invalidación de canvas, sección, DOCX y estado de estudio. La suite completa vuelve a ejecutar los tests existentes. Persistencia y materiales no recibieron cambios ni un benchmark físico nuevo en esta etapa.

## 3. Estado de los hallazgos prioritarios al cierre de la etapa 1

| Hallazgo | Estado actual | Evidencia y alcance |
|---|---|---|
| F01 | **Reproducido E** | Ocho regresiones: ambos signos, momento interior y en ambos extremos; evaluador y salto muestreado. El equilibrio de reacciones sí coincide con la convención declarada. |
| F03: Rp2 | **Reproducido E** | Bitren incluye la carga Rp2 como extremo de la línea base de deformación. |
| F03: direccional levantado | **Reproducido con condición E** | Si xd queda antes del perno, fija indebidamente ese extremo. Con xd entre apoyos activos, no impone cero allí; esa variante pasa. |
| F03: tres apoyos / EI | **Reproducido E** | EI constante aproxima la referencia dentro de tolerancia; combinar sus reacciones con EI variable viola compatibilidad. |
| F07 | **Reproducido E; decisión física P** | Candidato con RA negativa y flag feasible=True en ambas rutas. El flag verifica límites, sin tipo de vínculo/contacto. |
| F09 | **Reproducido E** | Parser y delegado real alteran valores, signos y exponentes; overflow puede devolver infinito. |
| F05 | **Reproducido E** | DOCX real imprime capacidad de 15800 como peso de eje y q=0 como distribuida resuelta. |
| F06: cargas/modo | **Reproducido E** | Handler y servicio DOCX reales; figuras de entradas sin resolver y cifras resueltas, aun esperando eventos. |
| F06: sección inmediata | **Reproducido en secuencia programática E** | Imagen de deformación anterior antes del timer; diálogos automatizados sin espera. No se afirma reproducción manual con diálogo nativo. |
| F06: sección tras espera | **No reproducido en este caso E** | La curva coincide con integración analítica después del redibujado. No demuestra ausencia general del defecto. |
| Corregidos previamente | **Ninguno** | Código productivo idéntico al auditado y reproducciones indicadas. |

F15 y los demás hallazgos de la auditoría quedan fuera de la reproducción prioritaria. No se los presenta como resueltos.

## 4. Base independiente, unidades y tolerancias

### 4.1 Convención de referencia

Se usan mm, kgf, kgf·mm, mm⁴ y E en kgf/mm². No se interpretan los números de fuerza como masa ni se aplica g. Esto coincide con docs/modelo_estructural.md:23–39.

La referencia define fuerzas verticales positivas hacia arriba, pares externos positivos antihorarios y momento flector positivo de flexión sagante. Para un corte a izquierda:

\[
M(x)=\sum_{x_i\le x}F_i(x-x_i)+
\sum_j w_j\int_{a_j}^{\min(x,b_j)}(x-\xi)\,d\xi
-\sum_{x_k\le x}C_k.
\]

Aquí w es ascendente positivo; una carga uniforme descendente de intensidad q tiene w=−q. De equilibrio global:

\[
\sum F=0,\qquad \sum F_i x_i+\sum C_k=0,\qquad
\Delta M=-C.
\]

La referencia deriva de diagramas de cuerpo libre y cortes, sin llamar a normalize, build_V_M ni a los solvers para producir valores esperados. La forma de momento actualmente implementada se prueba como sistema bajo prueba; no se copia como oráculo.

### 4.2 Casos analíticos de dos apoyos

En tests/test_reliability_stage1_mechanics.py:43, L=1000 mm. Los valores de la tabla son constantes analíticas escritas en el test.

| Caso | Cargas / apoyos | RA, RB (kgf) | Verificación independiente |
|---|---|---|---|
| Puntual centrada | P=100 en 500; A=0,B=1000 | 50,50 | M(500)=25000; M(250)=12500; V cambia de +50 a −50. |
| Puntual excéntrica | P=100 en 250; A=0,B=1000 | 75,25 | M(250)=18750; M(500)=12500. |
| Uniforme total | q=0,1 en [0,1000] | 50,50 | M=q x(L−x)/2; M(500)=12500. |
| Uniforme parcial | q=0,2 en [200,600] | 48,32 | Resultante 80 en 400; M(200)=9600, M(400)=15200, M(600)=12800. |
| Voladizo cargado | A=0,B=800, P=100 en extremo 1000 | −25,125 | M(800)=−20000; M(1000)=0; tramo exterior con V=100. |

El último caso es una **viga con tramo en voladizo y dos apoyos**, no una ménsula empotrada. La UI vigente no ofrece un empotramiento con reacción de momento. La reacción negativa es solución del modelo bilateral; la aceptación de contacto queda separada (§7).

Se verifican reacciones, V, M y residuos. Los cinco casos pasan.

### 4.3 Referencia independiente de rigidez variable

El helper hermite_uniform_reference de tests/test_reliability_stage1_mechanics.py:81 es exclusivamente un oráculo de tests. Usa una formulación de energía con elementos de viga Euler–Bernoulli y desplazamiento cúbico Hermite; el producto usa flexibilidad de redundante y doble integración por trapecios.

Para un elemento de largo h y coordenada s∈[0,1], los grados de libertad son (v₁,θ₁,v₂,θ₂). Las segundas derivadas de las funciones de forma son:

\[
B(s)=\left[
\frac{-6+12s}{h^2},\
\frac{-4+6s}{h},\
\frac{6-12s}{h^2},\
\frac{-2+6s}{h}
\right].
\]
\[
K_e=\int_0^h B^T EI(x)B\,dx,\qquad
f_e=-q[h/2,\ h^2/12,\ h/2,\ -h^2/12]^T.
\]

Se ensamblan elementos, imponen v=0 en los apoyos y dejan libres las rotaciones. Se resuelve Kff uf=ff y se recuperan reacciones K u−f. Tres puntos Gauss integran exactamente la matriz elemental para EI lineal; no eliminan el error de aproximación del desplazamiento. No se reutiliza ningún solver, integral de flexibilidad o diagrama productivo.

Hipótesis explícitas del benchmark: pequeña deformación, flexión lineal, adherencia completa de sección, apoyos verticales bilaterales rígidos sin asentamiento y sin resortes de suspensión. Es una referencia para comparar algoritmos; no determina cómo debe modelarse un vehículo real.

Datos: L=1200; q=0,1; E=21000; I₀=10⁶; apoyos 0,600,1200.

**Control cerrado, EI constante:** con a=600, Rext=3qa/8=22,5 y Rcentral=5qa/4=75. En x=a/2:

\[
v(a/2)=-qa^4/(192EI)=-0.003214285714\ {\rm mm}.
\]

El oráculo reproduce ambos con tolerancias estrictas. El motor entrega (22,5007812229; 74,9984375543; 22,5007812229), y v_elástica(600)=−2,624905·10⁻⁶ mm. La diferencia es compatible con su discretización de 120 subdivisiones por segmento.

**EI variable:** I(x)=10⁶(1+3x/1200), idéntico perfil en referencia y cálculo de flecha.

| Elementos | Rext (kgf) | Rcentral (kgf) | v(300) (mm) |
|---:|---:|---:|---:|
| 8 | 22,1918663773 | 75,6162672455 | −0,001956547450 |
| 16 | 22,1913730378 | 75,6172539245 | −0,001957399030 |
| 32 | 22,1913383523 | 75,6173232954 | −0,001957456260 |
| 64 | 22,1913361154 | 75,6173277690 | −0,001957459908 |

La diferencia 32→64 en reacciones es 4,474·10⁻⁶ kgf y en v(300), 3,649·10⁻⁹ mm. Los tests comprueban además todas las posiciones nodales comunes y reducción de errores mayor que un factor 8 por refinamiento. Las reacciones externas siguen iguales por equilibrio del caso simétrico de cargas, aunque la rigidez no sea simétrica.

El producto mantiene las reacciones de EI constante y entrega v_elástica(600)=−0,000441500393 mm al muestrear 1201 puntos. F03 no es un defecto del solver si se usa exclusivamente dentro de su hipótesis de EI constante; es una incompatibilidad al combinarlo con una flecha de EI variable.

También se verificó el caso **de dos apoyos y EI variable**: momento analítico q x(L−x)/2, mallas de 301/601/1201 puntos comparadas con FE. Convergencia aproximadamente cuadrática y error final inferior a 3·10⁻⁷ mm. La referencia de v(600) es −0,0539460521382 mm. Esta prueba pasa y separa la integración de flecha del problema hiperestático.

### 4.4 Sección y proporcionalidad

Doble T simétrica: b=120, tf=10, hw=180, tw=6, H=200 mm. Referencia independiente por rectángulo exterior menos dos vacíos:

\[
\bar y=100,\quad
I=\frac{120(200)^3-(120-6)(180)^3}{12}=24596000\ {\rm mm^4},
\quad W=I/100=245960\ {\rm mm^3}.
\]

Se contrasta con ISection.props_mm sin usar sus tres rectángulos ni sus propiedades para calcular el esperado.

La prueba de proporcionalidad multiplica por 3 las cargas con geometría, apoyos e I fijos: reacciones, V, M, tensión en fibra y **deformación elástica** escalan por 3. Se trata de una relación metamórfica, complementaria a referencias analíticas; un algoritmo equivocado también podría ser lineal. No se exige que escale la precurvatura ni se aplica este criterio a la búsqueda de xt, que puede cambiar geometría.

La tensión se comprueba como M·c/I a fibra fija; no se presenta esta prueba como cobertura integral del selector de componente gobernante o de todo el panel de sección.

### 4.5 Tolerancias y clasificación de pruebas

| Magnitud / método | Tolerancia | Justificación |
|---|---|---|
| Estática cerrada, fuerzas | rel 10⁻¹²; abs 10⁻⁹ kgf | Operaciones algebraicas con fuerzas del orden 10². |
| Momento cerrado / saltos | rel 10⁻¹²; abs 10⁻⁶ kgf·mm | Redondeo flotante; saltos esperados ±20000. |
| Posiciones de apoyos | rel 10⁻¹²; abs 10⁻⁷ mm | Identidad geométrica, sin discretización de flecha. |
| FE constante / control cerrado | reacciones rel 10⁻⁹, abs 10⁻⁷; v abs 10⁻¹⁰ | Solución nodal exacta del benchmark uniforme, salvo álgebra de punto flotante. |
| Motor de tres apoyos, EI constante | reacciones rel 4·10⁻⁵, abs 10⁻⁶; v abs 3·10⁻⁶ mm | Error O(h²) de trapecios, h/a=1/120, más integración de flecha. Exclusivo de este benchmark. |
| Convergencia FE variable | ΔR<10⁻⁵ kgf; Δv<10⁻⁸ mm; reducción >8 | Verifica refinamiento antes de usar el oráculo. No extrapola garantía a otros perfiles. |
| Compatibilidad variable | v(600) abs 10⁻⁷ mm | Mayor que error del oráculo y muy menor que la violación reproducida. |
| Flecha de dos apoyos variable | error final<3·10⁻⁷ mm; reducción >3 | Doble integración trapecial y comparación en nodos; no se ajustó a la discrepancia de tres apoyos. |
| Exportación de M muestreado | rel 0,2%; abs 10 kgf·mm | Interpolación de curva cuadrática con 80 puntos por tramo; el error de signo/estado es de millones. |
| Curva de flecha exportada | abs 0,02 mm; rel 0 | 600 puntos, apoyos interpolados, contra doble integral analítica. Desajuste de sección anterior≈13,87 mm. |
| Rutas UI grandes | residuos abs 10⁻⁷ kgf y 10⁻³ kgf·mm | Sumas de acciones del orden 10⁴ kgf y 10⁸ kgf·mm; sin oráculo de resistencia. |

Las tolerancias son específicas del caso y método, no criterios normativos. Se definieron antes de corregir el producto y no se ampliaron para ocultar fallos. Para un futuro perfil discontinuo será necesario insertar fronteras y repetir convergencia; las cotas de EI lineal no se transfieren automáticamente.

Las regresiones conocidas usan **xfail(strict=True, raises=AssertionError)**, motivo con ID de auditoría. XPASS hace fallar la suite y obliga a revisar/eliminar la marca. Se ejecutaron además con --runxfail para comprobar que fallan en la comparación prevista y no por preparación, excepciones de UI o generación fallida de DOCX.

## 5. F01 — momento puntual

Registro de reproducción anterior a la corrección; estado actualizado en §15.

**Reproducción:** L=1000; A=0,B=1000; C=±20000 kgf·mm; posiciones 0,400,1000. De equilibrio, RA=C/L y RB=−C/L. Para un momento interior:

\[
M(x)=\frac{C}{L}x-C\,H(x-a),\quad 0\le x\le L.
\]

Con C=+20000,a=400, esperado M(400⁺)=−12000 y M(1000)=0; actual +28000 y +40000. Con C negativo se invierten los signos. El salto muestreado actual es +C y debe ser −C bajo esta convención.

**Condiciones de borde:** si a=0, M(0⁺)=−C; si a=L, M(L⁻)=+C. No se impone M=0 a esas caras interiores con par aplicado. Fuera del sistema completo, después de incluir el par, el momento sí cierra. Los tests contemplan ambos lados mediante evaluación en el borde y np.nextafter en L⁻.

**Impacto:** evaluador, muestreo, extremos, tensiones y flecha. El método de tres apoyos usa esos diagramas: sus reacciones con pares también deben revisarse, aunque el benchmark uniforme pase.

**Corrección mínima propuesta, no aplicada:** conservar la convención externa CCW+ documentada; alinear _eval_M_array y _jump_at con el equilibrio del corte. Revisar sample, rótulos y memoria para que no reintroduzcan otro signo. No cambiar indiscriminadamente el signo de entrada o las reacciones correctas.

**Aceptación:** ocho regresiones F01 pasan sin xfail, equilibrio y casos sin pares no retroceden; agregar después un benchmark independiente de tres apoyos con par y superposición de pares opuestos. Esa extensión queda pendiente antes de declarar corregida toda la familia hiperestática.

## 6. F03 — apoyos, compatibilidad y precurvatura

Registro histórico de etapa 1. La selección de apoyos se corrige posteriormente en §17; no se declara resuelto F03 completo.

### Rp2

Caso Bitren: Lc=10000; perno 1500; Rp1=14500; Rt=22200; Rp2=13200 en 11000; P=3000 en 4000. Equivalente da xt=10718,468468. Apoyos activos del solver: perno y tándem. **Cache de flecha actual: (1500,11000)**; esperado para ese mismo modelo: (1500,10718,468468).

Rp2 entra como fuerza descendente conocida en el equilibrio. No existe rigidez de una segunda unidad que justifique imponer desplazamiento cero allí. La prueba no inventa un modelo de Bitren completo: exige coherencia con el problema que efectivamente se resolvió.

### Levante

Semirremolque Escalado 1+2; L=12000; Rp=15000,Rd=9200,Rt=15800; offset interno3700; sin cargas manuales; levante1300 en xd.

- Perno1500: xd queda dentro del intervalo activo. Rd desaparece y flecha usa perno/tándem; el desplazamiento en xd no queda impuesto a cero. **Pasa.**
- Perno5000: xt=7961,6 y xd=4261,6. El equilibrio final usa (5000,7961,6), pero la flecha usa (4261,6;7961,6). **Falla.**

La segunda geometría puede ser cuestionable para un vehículo, pero el flujo equivalente actual la admite; no se la usó para inventar una restricción silenciosa. Se deben distinguir validación geométrica del vehículo y consistencia matemática del caso permitido.

### EI y precurvatura

Las referencias de §4.3 reproducen la incompatibilidad para tres apoyos con I(x). El solver no recibe sección ni material: supone EI constante y apoyos rígidos. La flecha usa I(x) y solo dos condiciones de desplazamiento.

No se encontró en esas rutas un modelo de resortes, balancines, suspensión neumática ni igualación mecánica del grupo de ejes. Cantidad/configuración de ejes determina defaults, posiciones y capacidades, pero no introduce una ley de suspensión. **No se puede inferir esa ley de los nombres de las configuraciones.**

La prueba de precurvatura confirma:
\[
v_{\rm total}=v_{\rm elástica}+30\sin(\pi x/L).
\]
Cambiar camber no cambia v_elástica. Las condiciones de compatibilidad aquí se aplican a v_elástica respecto de la geometría inicial. El significado de asentamientos, precarga y geometría inicial apoyada requiere definición física; v_total no debe confundirse automáticamente con desplazamiento bajo carga.

**Corrección mínima propuesta:** representar explícitamente los apoyos activos que devuelve la resolución, sin reconstruirlos con min/max de posiciones y cargas. Después decidir si se soportará EI variable hiperestático, se restringirá esa combinación o se introducirá un modelo de suspensión aprobado. No pasar un perfil a la integración de flecha manteniendo reacciones incompatibles.

**Aceptación:** Rp2 nunca entra como restricción salvo que otro modelo explícito lo declare; Rd levantado no aporta reacción ni condición de desplazamiento; tres apoyos cumplen todas sus condiciones elásticas usando el mismo EI. Si se elige restringir EI variable, debe haber rechazo explícito en la ruta pública, sin resultados que aparenten verificación completa.

Los dos xfail de EI variable expresan el contrato del **flujo combinado** actual. Si se aprueba restringir esa combinación, migrarlos a una prueba de rechazo en la ruta pública; no forzar al solver de EI constante, cuyo contrato no recibe I, a simular un modelo diferente.

## 7. F07 — admisibilidad física separada del equilibrio

Caso mínimo: L=1500, A=0,B=1000,P=100 en1200; límites200 en ambos apoyos.

Referencia bilateral:
\[
R_B=100(1200)/1000=120,\qquad R_A=100-120=-20.
\]

El candidato de Cargas reales devuelve RA=−20,RB=120, uso máximo60%, feasible=True. _evaluate_config del otro optimizador también devuelve feasible=True y margen mínimo0,4. Para RA, el margen firmado sería1,1; el uso absoluto real,10%.

Esto reproduce el comportamiento; **no demuestra un error en la solución de equilibrio bilateral**. Para contacto unilateral sin adherencia, R≥0 sería condición necesaria y el candidato no sería aceptable. Para un vínculo que admita tracción, se necesita su límite y ley; no basta reutilizar un límite de compresión.

**Decisiones pendientes:** tipo de vínculo de ruedas/grupos, perno y cualquier enlace; capacidad de tracción; asentamientos o suspensión; qué significa feasible. Se consultó al usuario sin bloquear comprobaciones independientes. Hasta una definición explícita, no se asumió contacto unilateral para todos los apoyos.

**Corrección propuesta:** separar equilibrium_valid, capacity_valid y contact_valid/unknown. Una capacidad no definida no equivale a capacidad infinita certificada. Las advertencias deben llegar a UI y exportación.

**No hacer automáticamente:** recortar R a cero, eliminar un apoyo o resolver otro sistema. Esa sustitución cambia el modelo y requiere estrategia de contacto aprobada.

**Aceptación:** tabla de leyes por apoyo; ensayos bilaterales conservan reacción negativa y equilibrio; ensayos unilaterales la marcan inadmisible o resuelven contacto mediante algoritmo expresamente aprobado, con nuevo conjunto activo y compatibilidad verificable. Las pruebas actuales de caracterización no son el criterio físico final.

## 8. F09 — gramática y política de entrada

Se probaron parser compartido y delegado de tabla usado por la interfaz, con señales Qt de edición y commit al modelo.

| Entrada | Valor actual | Estado / riesgo |
|---|---:|---|
| 12,5 / 12.5 | 12,5 | Correcto. |
| +12.5 / -12.5 con guion ASCII | ±12,5 | Correcto para signo ASCII. |
| 1.234 / 1,234 | 1,234 decimal | Un solo separador se trata como decimal; no identifica miles. |
| 1e3 / 1E+3 | 13 | Exponente eliminado. |
| 1e-10 | 110 | Valor y exponente alterados. |
| -1.2e-3 | −1,23 | Esperado −0,0012 o rechazo. |
| 1.234,50 / 1,234.50 | 1,2345 | Conserva el primer separador y elimina el otro. |
| 1 234 | 1234 | Agrupación eliminada sin política explícita. |
| 12 kg / P=12 | 12 | Texto pegado limpiado silenciosamente. |
| --12 / 12-3 / 12/3 | −12 / 123 / 123 | Signos y sintaxis inválidos alterados. |
| “−12” con U+2212 | +12 | Invierte el significado del signo. |
| -12 en allow_negative=False | +12 | Elimina el signo en vez de rechazar. |
| NaN123 | 123 | Mezcla inválida convertida en número. |
| 400 dígitos 9 | infinito | El parser no garantiza finitud; algunos delegados lo rechazan por rango, otras rutas comparten el parser. |
| Vacío, espacios, -, ., -., nan, inf, Infinity | None | No disponible; no confundir con cero. |

**Política propuesta para revisión de producto:**

1. Validar el token completo; permitir espacios solo en extremos.
2. Aceptar coma o punto como único separador decimal; no inferir separadores de miles.
3. Rechazar agrupación, separadores múltiples, unidades pegadas y expresiones; informar el motivo y conservar el texto para corregirlo.
4. Elegir explícitamente aceptar notación científica completa o rechazarla. Las regresiones permiten ambas opciones, pero nunca otro valor.
5. Normalizar U+2212 a signo menos o rechazarlo; no eliminarlo.
6. Signo prohibido por campo → error. Aplicar rango y finitud después de parsear, sin recorte.
7. Mantener estados parciales durante escritura, pero impedir resolver/exportar con un campo requerido vacío o incompleto.
8. La carga de estudios legacy no debe limpiar silenciosamente textos inválidos; emitir diagnóstico localizado.

**Corrección mínima propuesta:** reemplazar la limpieza indiscriminada por validación completa en la función compartida, y alinear delegados/importación. No se implementó ningún parser alternativo productivo.

**Aceptación:** 18 regresiones F09 (17 parser y una UI) pasan sin xfail; decimales válidos y campos opcionales conservan semántica; tests existentes que actualmente exigen limpieza destructiva deberán revisarse contra la política aprobada, sin cambiar el valor esperado para ocultar un fallo.

## 9. F05–F06 — exportación reproducida

### Método y límites de reproducción

Se ejecuta FBDApp._export_memoria_docx y el servicio real export_memoria_docx. Se escribe DOCX en tmp_path externo, se vuelve a abrir con python-docx y se comprueba que contiene figuras. Se capturan las series de los artistas que se guardan en M.jpg y Deflection.jpg para compararlas con referencias numéricas.

Se automatizan selección de archivo y encabezado; no se sustituyen solver, señales de invalidación, temporizadores, construcción del payload ni servicio DOCX. Las capturas se generan a60 dpi para reducir tiempo/tamaño: cambian resolución, no los datos del gráfico. No se valida el texto mediante OCR ni la apariencia tipográfica en Microsoft Word.

### Cargas y modo: reproducción estable tras redibujado

Base: Semi Escalado2 ejes, L12000,xk1500,Rp15000,Rt15800; P5000 en3000; dos estaciones de altura450. Se resuelve, se esperan eventos, se edita y se espera350 ms antes de exportar sin Resolver.

| Edición | Momento capturado en x=3000 (kgf·mm) | Referencia del estado exportado | Resultado |
|---|---:|---:|---|
| P5000→8000 | 0 | 13950000 | F06 reproducido. |
| Equivalente→Cargas reales | 0 | 5000000 | F06 reproducido; xt elegido6000. |

Para equivalente, q=(15000+15800−P)/12000 y xt se obtiene analíticamente de momentos. Para real, la comparación es **condicional a xt seleccionado**, con Rp=P(xt−3000)/(xt−1500): no se usa el buscador como oráculo ni se certifica su optimalidad.

La causa contrastada es que editar carga/modo pone view_mode=inputs y borra solución; el timer dibuja entradas. Exportar recalcula cifras pero captura self.ax_* existentes. La imagen no está simplemente desactualizada: puede ser una imagen actual de **otro tipo de vista**, sin reacciones. Esperar más no convierte esa vista en una solución.

### Sección: dependencia del orden de eventos

Altura450→300 en ambas estaciones, sin cambiar cargas:

- Exportación inmediata por llamada al handler, con diálogos automatizados sin espera: error máximo de curva≈13,867756 mm respecto de sección nueva. F06 reproducido en ese orden.
- Esperar350 ms: curva coincide dentro de0,02 mm con doble integración analítica. No reproducido en ese control.

El diálogo nativo de guardar archivo normalmente procesa eventos y puede permitir que el timer termine. Por eso el caso inmediato **no demuestra que cualquier usuario pueda reproducirlo con un clic rápido**. Es evidencia de que el handler depende del estado previo del canvas; las reproducciones de carga/modo no dependen de esa carrera.

Para la sección nueva, el esperado usa I_total=2[bH³−(b−tw)hw³]/12 y la primitiva:

\[
G(x)=\frac{
15000\langle x-1500\rangle^3/6+
15800\langle x-x_t\rangle^3/6-
5000\langle x-3000\rangle^3/6-qx^4/24}{EI}.
\]

Se resta la recta que pasa por G en los dos apoyos y se añade la precurvatura. No se llama al integrador auditado para producir esa curva esperada.

### Semántica de F05

En el DOCX real generado con modo Cargas reales aparecen literalmente:

- “Peso 1º eje completo”: “15800 kg”.
- “Carga distribuida resuelta q”: “0 kg/mm”.

15800 proviene del control Rt que en ese modo es capacidad; no existe una entrada de masa propia de ese eje. q automática está ausente, no es una distribuida resuelta de magnitud cero. Las reacciones deben identificarse aparte; tampoco reemplazar “peso” por reacción sin revisar cada modo.

**Corrección mínima propuesta:** construir cifras, verificación y figuras desde un mismo resultado y modo explícito. Regenerar figuras desde ese resultado en la exportación, sin usar ejes globales cuyo contenido depende de la vista. q automática debe ser opcional/no aplicable; separar capacidad, reacción y carga/peso declarado.

**Aceptación:** pruebas de carga, modo y sección pasan sin depender de timers; etiquetas correctas en DOCX; comparación de inputs/resultado/gráficos por ID de revisión. Agregar después combinaciones de edición rápida, carga de estudio, cambio de pestaña, Bitren, Reacciones y cancelación de diálogos. Esas variantes integrales siguen pendientes.

## 10. Matriz de cobertura

### Configuraciones de unidad

La prueba test_all_unit_routes_select_solver_and_balance enumera explícitamente17 configuraciones, ambos modos y cada levante permitido: **62 recorridos nuevos ejecutados**. Comprueba habilitación, selección de solver, presencia/ausencia de Rd y carga de levante, q automática según modo y equilibrio recalculado desde acciones.

Abreviaturas: E=equivalente, R=reales; L0/L1=levante apagado/encendido. Cada fila comparte los tests analíticos de algoritmo; no equivale a un benchmark físico independiente para cada configuración.

| Unidad / subtipo | Configuración | Modos | Levante | Recorridos UI→motor→cache | UI→gráfico→DOCX nueva |
|---|---|---|---|---:|---|
| Acoplado |2 ejes|E/R|L0/L1|4|Pendiente|
| Acoplado |3 ejes|E/R|L0/L1|4|Pendiente|
| Acoplado |4 conv|E/R|L0|2|Pendiente|
| Acoplado |4 neum|E/R|L0|2|Pendiente|
| Semi Escalado |2 ejes|E/R|L0/L1|4|Cargas, modo, sección y etiquetas; L0|
| Semi Escalado |3 conv|E/R|L0/L1|4|Pendiente|
| Semi Escalado |3 neum|E/R|L0/L1|4|Pendiente|
| Semi Escalado |1+2|E/R|L0/L1|4|Apoyos/levante, sin exportación integral|
| Semi Escalado |1+1+1|E/R|L0/L1|4|Pendiente|
| Semi Escalado |1+3|E/R|L0/L1|4|Pendiente|
| Semi Estándar |1 eje|E/R|L0|2|Pendiente|
| Semi Estándar |2 ejes|E/R|L0/L1|4|Pendiente|
| Semi Estándar |3 conv|E/R|L0/L1|4|Pendiente|
| Semi Estándar |3 neum|E/R|L0/L1|4|Pendiente|
| Semi Estándar |1+2|E/R|L0/L1|4|Pendiente|
| Semi Estándar |1+1+1|E/R|L0/L1|4|Pendiente|
| Bitren |3 ejes|E/R|L0/L1|4|Rp2/apoyos, sin exportación integral|

Estas62 pruebas reemplazan únicamente _plot_triplet por un no-op para aislar rutas y reducir trabajo gráfico. Conservan parsing, validadores, motores y cache reales. **No son62 pruebas integrales de dibujo.** Las pruebas DOCX de §9 sí ejecutan dibujo, captura y servicio, con automatización de diálogos declarada.

### Algoritmos y ramas

| Familia / rama | Cobertura nueva | Cobertura previa contrastada / pendiente |
|---|---|---|
| Dos apoyos |5 benchmarks y2 signos de reacción por par | Tests previos de puntual/uniforme/exterior; no empotramiento disponible. |
| Momentos |6 casos de cara/borde y2 saltos muestreados, xfail | Falta benchmark hiperestático con par tras corregir F01. |
| Equivalente |31 rutas, balances independientes; referencias analíticas en exportación | test_study_storage cubre geometría/levante. |
| Reales2 /3 apoyos |31 rutas, capacidades, branch de levante | Tests previos de búsqueda/Bitren/exceso; sin ley de contacto. |
| Reacciones2 apoyos directo |Referencias de motor | UI integral nueva pendiente; tests previos de pestaña/estado. |
| Reacciones3 apoyos directo |Referencia uniforme constante y comparación variable | Integración con suspensión sin definir. |
| Reacciones Buscar / Mejor margen,2 y3 apoyos |Candidato bilateral negativo mediante _evaluate_config | No se ejercitan ambos botones/QThread en nuevos benchmarks; referencias históricas de auditoría no cuentan como nuevos tests. |
| Flecha2 apoyos I variable |FE +301/601/1201 puntos, pasa | Perfiles discontinuos y apoyos exteriores pendientes de convergencia. |
| Flecha3 apoyos |FE8/16/32/64; incompatibilidad variable, xfail | Modelo de suspensión pendiente. |
| Sección simple |Doble T por vacíos; proporcionalidad a fibra fija | Tests previos de panel/compuesta/FS. |
| Doble alma, bastidor, refuerzo, piso, chapón, materiales |Suite previa sin cambios | No se añadió certificación independiente de esas combinaciones. |
| Taper / I(x) |Referencia lineal de I independiente; edición de altura uniforme | Interpolación geométrica taper/chapón cubierta por tests previos; no equivalente a nuevo oráculo físico de todas las piezas. |
| Entradas |36 casos parser +1 delegado UI | Falta cubrir pegado nativo del portapapeles, todos los spinboxes y migración legacy bajo política futura. |
| Persistencia .sbeam |Tests previos ejecutados | No nuevo contrato completo de resultado ni exportación posterior a importación. |
| DOCX |5 secuencias reales automatizadas | Reacciones, Bitren y demás combinaciones pendientes; no renderizado en Word. |

No se midió cobertura de líneas. La matriz identifica controles y ramas, no un porcentaje global de confianza.

## 11. Arquitectura mínima propuesta, sin implementar

Mantener los motores actuales y los widgets mientras se introduce un contrato común por etapas. No mover toda la aplicación ni crear otro motor a la vez que se corrigen signos.

**CalculationInput**, capturado una vez desde UI:

- ID/revisión de entrada; unidad/configuración/modo.
- Geometría, cargas tipadas y su origen: usuario, Rp2, equivalente, levante.
- Capacidades separadas de cargas y reacciones impuestas.
- Apoyos y leyes de vínculo; estado de levante.
- Sección/materiales, I(x), E, precurvatura y unidades explícitas.
- Hipótesis y opciones de método.

**CalculationResult**, asociado a esa entrada:

- Versión del motor y del esquema; revisión/fingerprint de entradas.
- Apoyos activos con IDs, posiciones, restricciones y reacciones.
- Cargas efectivamente resueltas; q opcional, no cero para “no aplicable”.
- Residuos de fuerza/momento y diagnóstico de compatibilidad por apoyo.
- Evaluadores o series V/M, discontinuidades y límites laterales; política de muestreo.
- I(x), v_elástica, geometría inicial/precurvatura y v_total separados.
- Verificaciones de sección con estación, demanda cruda, componente gobernante, FS, límite y alcance.
- Advertencias tipadas; equilibrio, capacidad, contacto y verificación estructural como estados distintos.
- Alcance: qué se verificó, qué quedó no calculado/no aplicable/no disponible; ninguna aprobación global implícita.

Gráficos, tabla, persistencia opcional de resultados y exportación consumen la misma revisión. Si las entradas cambiaron, invalidar el resultado completo o crear una nueva revisión; no mezclar campos de una revisión con imágenes de otra.

Migración incremental:

1. Definir contrato y adaptadores de los resultados actuales; no cambiar números.
2. Hacer que selección de apoyos tenga una única fuente y acompañe la resolución.
3. Encapsular el cálculo vigente de UnitTab/ReactionsTab detrás de funciones que reciban inputs capturados; conservar UI y algoritmos.
4. Conectar V/M y deformación al mismo resultado; resolver incompatibilidades según decisión física.
5. Adaptar sección a demandas numéricas crudas, manteniendo formateo solo en presentación.
6. Adaptar render y DOCX al resultado; guardar estudio como entradas versionadas y, si se decide, snapshot de resultados claramente asociado.

No serializar callbacks de Python ni objetos Qt en el estudio. El payload de resultado puede contener muestras y metadatos; los evaluadores internos deben tener representación tipada y reconstruible.

## 12. Orden de corrección, dependencias y aceptación

| Etapa posterior | Cambio mínimo propuesto | Depende de | Puerta de aceptación |
|---|---|---|---|
|1. Signos F01|Alinear contribución y salto de par, documentación/representación|Convención explícita ya usada en benchmarks|Ocho xfail pasan; caso hiperestático con par independiente; sin regresión en cargas de fuerza.|
|2. Apoyos activos F03|Pasar conjunto activo del solver a flecha y exportación; excluir Rp2 y levantados|Identidad de cargas vs restricciones|Bitren y levante interior/exterior coherentes; no imponer ceros a cargas.|
|3. Compatibilidad F03|EI común en hiperestático y flecha, o restricción explícita aprobada|Decisión de EI/suspensión y apoyos de etapa2|Convergencia, condiciones en todos los apoyos; distinguir v_elástica y precurvatura.|
|4. Admisibilidad F07|Separar equilibrio/capacidad/contacto; aplicar ley declarada|Decisión por tipo de vínculo/suspensión|Negativas tratadas según ley, sin recortes ni cambio silencioso de sistema.|
|5. Entradas F09|Gramática completa, finitud/rangos y migración explícita|Política de formato/UX|18 regresiones conocidas pasan; preservación de decimales; errores localizados.|
|6. Resultado común y exportación F05–F06|Snapshot de entrada/resultado y figuras calculadas desde él; etiquetas por semántica|Etapas1–5; contrato puede diseñarse antes|DOCX consistente tras todas las ediciones, sin depender de timers; nuevos tests integrales adicionales.|
|7. Verificación longitudinal|Demandas crudas, búsqueda de gobernante a lo largo de la viga, fronteras de sección|Resultado y rigidez coherentes|Convergencia de máximo/FS mínimo; incluir saltos, extremos, chapón y cambios de geometría/material; no limitarse a8 estaciones.|
|8. Ampliación de cobertura|Estado/persistencia, todos los botones de búsqueda y configuraciones de exportación|Contratos estabilizados|Matriz integral ampliada y warnings conservados entre pantalla/archivo. |

La prioridad recomendada inmediata es **F01**, con cambio pequeño y prueba analítica clara. No implementar contacto o suspensión antes de su definición. El diseño de contrato puede avanzar en paralelo documentalmente, pero su integración numérica debe respetar las puertas anteriores.

### Decisiones físicas pendientes

1. ¿Qué apoyos admiten tracción? Especificar ruedas/grupos, pernos y enlaces, con límites separados cuando corresponda.
2. ¿Los grupos son apoyos rígidos, resortes verticales, balancines/equalizadores o reparto impuesto? Definir grados de libertad y ley.
3. ¿El hiperestático usa EI longitudinal variable de la sección compuesta o se restringe a EI constante? Si se restringe, cómo se informa y bloquea la combinación.
4. ¿La precurvatura representa geometría inicial sin carga, geometría ensamblada/apoyada o contraflecha objetivo? Definir asentamientos/compatibilidad inicial.
5. ¿Rp2 continuará como fuerza conocida de otra unidad o se resolverá un sistema acoplado? Lo segundo es otro modelo, no una corrección de etiqueta.
6. ¿La verificación sigue suponiendo colaboración perfecta y reparto simétrico entre largueros? La documentación lo declara; no hay solver de uniones ni reparto desigual.

No se recibió en esta etapa una especificación física nueva que autorice elegir esas leyes. Las referencias bilaterales anteriores son hipótesis explícitas de prueba.

## 13. Ejecución reproducible y resultados históricos de la etapa 1

El conftest existente crea .pytest_tmp y reemplaza tempfile/fixture tmp_path. Para respetar la prohibición de tocar caches y outputs del proyecto se ejecutó pytest.main con **--noconftest**, cacheprovider deshabilitado, bytecode desactivado, Qt offscreen y temporales externos. No se omitieron tests por nombre en la suite completa.

Desde la raíz, comando equivalente usado (no necesita crear un script):

~~~powershell
$env:Path = "$PWD\.venv\Scripts;$env:Path"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:QT_QPA_PLATFORM = "offscreen"
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
@'
import os, tempfile, pytest
from pathlib import Path
with tempfile.TemporaryDirectory(prefix="semi_beam_stage1_") as directory:
    assert not Path(directory).resolve().is_relative_to(Path.cwd().resolve())
    os.environ["MPLCONFIGDIR"] = directory
    tempfile.tempdir = directory
    rc = pytest.main([
        "--noconftest", "-p", "no:cacheprovider",
        "--basetemp", directory + "/pytest", "-q", "--tb=short"
    ])
raise SystemExit(rc)
'@ | rtk proxy python -B -
~~~

Para aislar esta etapa, añadir los tres archivos nuevos a la lista de pytest. Para ver los fallos conocidos como fallos ordinarios, añadir **--runxfail**. Para separar familias usar -k con los nombres de tests citados. No ejecutar el conftest original si se quiere conservar la misma política de temporales externos.

| Ejecución | Resultado | Interpretación |
|---|---|---|
| Mecánica + números nuevos |33 passed,27 xfailed;0,97 s|Referencias correctas y fallos F01/F03/F09 separados.|
| UI prioritaria nueva |3 passed,7 xfailed;21,26 s|Apoyos, delegado y DOCX real; errores conocidos identificados.|
| Diagnóstico --runxfail,70 casos prioritarios |36 passed,34 failed;18,96 s; exit1 esperado|Se inspeccionó cada fallo: aserción de signo, compatibilidad, entrada, apoyo o exportación; no fallos accidentales de setup.|
| Matriz de rutas UI |62 passed;25,50 s|17 configuraciones×modos×levante permitido; dibujo aislado.|
| Suite completa |**272 passed,34 xfailed;111,87 s; exit0**|174 anteriores+132 nuevos. Los34 xfailed siguen siendo fallos conocidos, no pruebas satisfactorias.|
| Ajuste explícito de tolerancia de posición |1 passed,2 xfailed;3,47 s;69 deselected|Tres casos de apoyos; rel10⁻¹²/abs10⁻⁷ mm explícitos, sin cambio del esperado ni del código productivo.|
| Conservación y sintaxis |Verificación final de hashes, AST y Git|Detalle en §14.|

Distribución de las **132 pruebas nuevas parametrizadas**: mecánica14 aprobadas/10 xfail; números19 aprobadas/17 xfail; UI65 aprobadas/7 xfail. Total98 aprobadas/34 xfail. No hay skips ni XPASS en la suite completa.

Las ejecuciones no son todas acumulables como casos diferentes: se repiten subconjuntos para diagnóstico. El control --runxfail precede al agregado de las62 rutas, y la suite completa las incluye. Tras hacer explícita la tolerancia geométrica se repitieron solo los tres casos afectados; no se cambió el criterio numérico del motor.

No se instaló ninguna herramienta. Qt emitió un aviso de directorio de fuentes ausente; las pruebas Qt y DOCX terminaron, pero no se afirma fidelidad tipográfica entre equipos. No se ejecutó empaquetado ni Microsoft Word.

## 14. Diff final y límites de la etapa 1

Se verificaron los SHA-256 de los **102 archivos preexistentes registrados**: sin modificaciones durante esta etapa. Esto incluye todos los99 versionados, ambos documentos de auditoría y el EXE no versionado.

Se revisaron git status, git diff --stat, git diff --name-only y git diff --check. El único diff de archivos ya versionados sigue siendo el cambio previo de AGENTS.md. Los cuatro archivos nuevos de esta etapa son los tres tests y este plan; el estado también conserva los tres archivos no versionados previos. Se revisó por separado el contenido y espacios finales de los archivos nuevos, porque git diff no incluye archivos no versionados.

No se modificaron fuentes productivas, tests previos, datos, configuración ni dependencias. Los archivos temporales de validación se generaron fuera del repositorio y se eliminaron. No se escribió en build/dist ni se ejecutaron binarios de empaquetado. No se hicieron commit, push, merge ni rebase.

Los tests no sustituyen revisión física ni normativa. Las decisiones de contacto y suspensión siguen pendientes; F06 inmediato tiene la limitación de automatización indicada; faltan benchmarks de momento en tres apoyos, perfiles discontinuos y exportaciones de las otras pestañas/configuraciones. La siguiente implementación debe tener su propia autorización y retirar cada xfail solo después de que pase su referencia independiente.

## 15. Corrección exclusiva de F01 (2026-11-16)

### 15.1 Versión, alcance y trazabilidad

Intervención sobre **main**, HEAD **f04813e71cc7817851c91b321874cd39fe46b1de**. No se creó otro commit. Al inicio continuaban el cambio previo de AGENTS.md (Caveman lite → full), el EXE no versionado, ambos archivos de auditoría y los cuatro entregables de la etapa 1. Se registraron hashes de los **106 archivos** versionados/no ignorados presentes. Se conservaron los cambios ajenos; del trabajo anterior solo se actualizaron expresamente este plan y el test mecánico de F01.

**Causa confirmada por código y ejecución:** el equilibrio incorpora `+C`, con `C` externo antihorario, mientras `_eval_M_array` y `_jump_at` incorporaban también `+C` al momento interno. El equilibrio del corte requiere `−C`. Las ocho regresiones existentes fallaban como **8 xfail estrictos** antes del cambio. Tras cambiar los dos términos productivos, las mismas ocho aserciones pasaron con `--runxfail`; recién entonces se retiraron sus dos decoradores parametrizados. No se cambiaron sus esperados ni tolerancias.

Rutas activas inspeccionadas (rutas bajo `src/semi_beam/`; los números corresponden a esta revisión):

| Paso | Evidencia | Tratamiento del par |
|---|---|---|
| Entrada principal / pestaña Reacciones | ui/main_window.py:1023,1052, `_build_loads_from_table`; ui/reactions_tab.py:746,774, `_build_loads` | Construyen `PointMoment(M_user_kgmm=mag)`, conservando el signo leído. Las deficiencias del parser F09 quedan fuera del alcance. |
| Dominio / normalización | domain/loads.py:20,23; engine/normalize.py:65–76 | El valor externo se conserva, aunque el campo normalizado se llame `M_internal`. Solo se aclaró el comentario del dominio. |
| Equilibrio dos apoyos | engine/reactions.py:79,103,185 | `ΣFx+ΣC`, con fuerzas ascendentes positivas; reacciones ya consistentes, sin modificación. |
| Equivalente q/x_t | engine/equilibrium.py:68,131–145,180; ui/main_window.py:2493 | El par permanece en `M0_known`, no en la suma vertical; no se cambió ninguna ecuación. |
| Tres apoyos | engine/reactions.py:220,243,268–274 | Usa `VMDiagram` para el diagrama base del método de fuerzas. Recibe automáticamente la corrección; integración, EI y definición de apoyos permanecen iguales. |
| Cargas reales / búsqueda | ui/main_window.py:1923,1955,1962; engine/optimizer_loads.py:98,117,135 | Llaman a los solvers anteriores. Las reglas de búsqueda no cambian; sus resultados pueden variar si utilizan reacciones hiperestáticas con pares. |
| Evaluación y salto | engine/diagrams.py::VMDiagram._eval_M_array, `_jump_at` | Únicas dos operaciones productivas cambiadas: restar el par y su suma en el salto. |
| Gráficos y memoria | view/renderer_vm.py:171,205; ui/main_window.py:2524,3090,3101 | Consumen el diagrama común. No se cambió exportación ni invalidación de estado. F05/F06 permanecen. |
| Sentido dibujado | view/renderer_fbd.py:67,98–106 | El par positivo avanza hacia ángulos crecientes: antihorario. No se identificó una convención externa opuesta que exigiera migrar entradas. |

Se conserva `M_user_kgmm` y el formato de persistencia; no se invierten valores guardados. Un estudio con pares recalculado produce diagramas distintos y puede producir reacciones distintas con tres apoyos. No se promete igualdad con los resultados históricos incorrectos. No se tocaron los archivos históricos `main_window copy.py` ni la auditoría Markdown/JSON.

### 15.2 Convención y derivación independiente

La derivación completa, incluido el cuerpo libre del corte izquierdo, está en [Modelo estructural, signos de los pares](modelo_estructural.md#signos-de-los-pares-y-equilibrio-del-corte-corrección-f01-2026-11-16). Es una derivación analítica de estática, independiente del algoritmo implementado; no se obtuvieron esperados invocando el motor.

- `x` crece a la derecha; `Fy` y `w` son positivos hacia arriba; el par **externo** `C` es positivo antihorario.
- `V` positivo actúa hacia abajo sobre la cara cortada del cuerpo izquierdo y suma las fuerzas ascendentes de ese cuerpo; `M` positivo es sagante, antihorario sobre esa cara.
- Equilibrio global: `ΣFy=0`, `Σ(Fy*x)+∫w*x dx+ΣC=0`.
- Equilibrio del corte: `M=ΣFy*(x−xi)+∫w(ξ)*(x−ξ)dξ−ΣC`, solo acciones a la izquierda.
- En tramos regulares `dM/dx=V`; en un par aislado `ΔM=−C`, `ΔV=0`. El evaluador incluye el par en su coordenada, valor derecho.
- Un par en el extremo izquierdo implica `M(0+)=−C`; uno en el derecho implica `M(L−)=C`, sin acciones exteriores adicionales. Un apoyo interior con voladizo puede tener momento no nulo. No se añadió cierre artificial ni condición indiscriminada `M=0`.

Unidades de las referencias: mm, kgf, kgf·mm. El programa mantiene sus nombres históricos `kg`. Los ensayos hiperestáticos usan vínculos verticales bilaterales, giros libres, asentamientos nulos y EI constante. Una reacción negativa en esos ensayos es admisible **para esa referencia matemática**, sin decidir el contacto real de los vehículos (F07 pendiente).

### 15.3 Ocho regresiones, pruebas adicionales y antes/después

Las ocho regresiones originales están en `tests/test_reliability_stage1_mechanics.py`:

| Test | Casos | Estado posterior |
|---|---:|---|
| test_couple_diagram_matches_left_cut_including_loaded_ends | C=±20000; posición 0,400,1000 mm: 6 | Sin xfail; mismos esperados y tolerancias. |
| test_sampled_couple_jump_has_consistent_sign | C=±20000 en 400 mm: 2 | Sin xfail; además exige ausencia de salto de V en el muestreo. |

El archivo nuevo `tests/test_point_moment_consistency.py` agrega **14 casos parametrizados**, todos sin xfail:

| Test / familia | Casos | Referencia y alcance |
|---|---:|---|
| test_couple_faces_slope_and_free_end | 4 | Ambos signos; apoyos 0/800 o 0/1000, par en 900. Equilibrio, ambas caras, ΔM, ΔV, pendiente y borde libre. En el apoyo interior de 800, `M=C`, no cero. |
| test_three_support_end_couple_against_exact_integrated_curvature | 2 | Ambos signos; solución analítica de tres apoyos y compatibilidad independiente, detallada abajo. |
| test_equivalent_q_and_tandem_position_with_couple | 4 | Ambos signos; con/sin direccional. Referencia algebraica para q/x_t y corte independiente para V/M. |
| test_fixed_geometry_superposition_with_point_couples | 2 | Dos/tres apoyos, geometría y puntos de integración fijos; superposición y escalado con fuerzas, distribuida y pares opuestos. Prueba metamórfica, no oráculo de exactitud. |
| test_opposite_couples_have_zero_shear_and_piecewise_constant_moment | 2 | Pares opuestos separados: reacciones y V nulos; M constante entre los pares y cero fuera. |

Se conservan y ejecutan los cinco casos analíticos sin pares de la etapa 1: puntual centrada/excéntrica, distribuida completa/parcial y voladizo cargado; también los tests existentes de reacciones de dos/tres apoyos. No se agregaron pruebas integrales UI con pares: el enlace UI→motor está comprobado por lectura de las rutas citadas; las pruebas nuevas ejercitan los motores y su montaje de diagrama. La suite completa sí vuelve a ejecutar la cobertura UI previa.

Caso de comparación: `L=1000`, apoyos `0/1000`, `C=+20000` en `x=400`, sin otras cargas:

| Magnitud | Antes | Después / solución independiente |
|---|---:|---:|
| RA, RB [kgf] | +20, −20 | +20, −20 |
| Residuos ΣFy [kgf], ΣM0 [kgf·mm] | 0, 0 | 0, 0 |
| M(400−) [kgf·mm] | +8000 | +8000 |
| M(400+) [kgf·mm] | +28000 | −12000 |
| Salto M [kgf·mm] | +20000 | −20000 |
| V a ambos lados [kgf] | +20 / +20 | +20 / +20 |
| M(1000) [kgf·mm] | +40000 | 0 |

El valor izquierdo de la tabla es el límite matemático; `sample()` utiliza un desplazamiento izquierdo `eps=10⁻⁶*span` antes de aplicar el salto exacto. Para este ejemplo, sus ordenadas duplicadas en 400 son 7999,98 y −12000,02; el salto es exactamente −20000. Ese pequeño desplazamiento de muestreo preexistente no se corrigió ni se confundió con el límite exacto. El evaluador se contrasta con `np.nextafter`. Para C negativo todos los valores correspondientes invierten signo.

### 15.4 Referencia hiperestática independiente y tolerancia

Sean `L=2a=1200 mm`, apoyos en `0,a,2a`, `a=600 mm`, `C=±20000 kgf·mm` en `x=0`, `E=21000 kgf/mm²`, `I=10⁶ mm⁴`. Integrando exactamente el momento del corte, con `⟨z⟩=max(z,0)`:

\[
M(x)=R_k x+R_d\langle x-a\rangle-C,\quad 0<x<2a,
\]
\[
EI v(x)=\frac{R_k x^3}{6}+\frac{R_d\langle x-a\rangle^3}{6}
-\frac{Cx^2}{2}+A x+B.
\]

Imponiendo `v(0)=v(a)=v(2a)=0` y equilibrio global se obtiene, sin método de fuerzas numérico:

\[
R_k=\frac{5C}{4a},\quad R_d=-\frac{3C}{2a},\quad R_t=\frac{C}{4a}.
\]

Para C positivo, referencia **(41,666666667; −50; 8,333333333) kgf**, resultado ejecutado **(41,665798641; −49,998263949; 8,332465308) kgf**. Para C negativo se invierten los signos. El momento interior en `a` tiene referencia `C/4=5000 kgf·mm`, y el extremo cargado `M(0+)=-20000`, sin imponerle cero.

La compatibilidad se comprueba con las reacciones **obtenidas**, integrando de nuevo analíticamente. Si `G(x)` son los tres primeros términos de la primitiva anterior, entonces:

\[
v(a)=\frac{G(a)-G(2a)/2}{EI}.
\]

Se eliminan las constantes con los apoyos exteriores solamente; no se impone artificialmente el desplazamiento central y no se usa la deformación UI afectada por F03. Resultado ejecutado **+2,97608714·10⁻⁶ mm** para C positivo.

La tolerancia proviene de la cuadratura existente, no de acomodar el resultado. Con `n=120` subintervalos iguales por vano, el momento virtual es triangular. Su integral cuadrática da `f_exact=a³/6`, `f_num=f_exact*(1+1/(2n²))`; por simetría la integral cruzada del caso de extremo es exacta. Por ello:

\[
|R_{d,num}-R_{d,exact}|<\frac{3|C|}{4a n^2}.
\]

Se fija un presupuesto absoluto conservador `|C|/(a*n²)=0,002314815 kgf`, `rtol=0`; para compatibilidad, `(a³/6)*presupuesto/EI=3,968254·10⁻⁶ mm`. No se aumentó ninguna tolerancia preexistente. Reacciones de los casos isostáticos se contrastan con `rtol=10⁻¹²`, `atol=10⁻⁹ kgf`; momentos y residuos de momento con `atol=10⁻⁶ kgf·mm`, por redondeo flotante sobre escalas de 10⁴–10⁵. El escalado/superposición usa `rtol=10⁻¹¹`, `atol=10⁻⁶` para el vector mixto de reacciones/V/M; es una comprobación algebraica adicional, no reemplaza las tolerancias por magnitud de los benchmarks.

### 15.5 Equivalente con q y posición de tándem

Referencia independiente de los cuatro casos: `L=1000`, `Rp1=100` en 0, `Rt=100`, `Rd=0` o `40 kgf`, desplazamiento direccional `d=200 mm`, par en 400. El desplazamiento de 200 es una entrada explícita del ensayo de motor, no una modificación del valor predeterminado de la aplicación.

\[
q=\frac{200+R_d}{1000},\qquad
x_t=\frac{q(1000)(500)+R_d(200)-C}{100+R_d}.
\]

| Rd [kgf] | C [kgf·mm] | q [kgf/mm] | x_t [mm] | x_d [mm] |
|---:|---:|---:|---:|---:|
| 0 | +20000 | 0,2 | 800 | No existe |
| 0 | −20000 | 0,2 | 1200 | No existe |
| 40 | +20000 | 0,24 | 771,428571429 | 571,428571429 |
| 40 | −20000 | 0,24 | 1057,142857143 | 857,142857143 |

El par no cambia q en esta familia porque no aporta fuerza vertical; sí cambia x_t. Los tests contrastan esos valores y los diagramas con el corte independiente. El motor admite coordenadas fuera de L; cuando x_t>L se exige cierre después de incluir ese apoyo, no en L. Los límites admisibles de ubicación de cada configuración no forman parte de este benchmark algebraico.

### 15.6 Observación independiente pendiente: cuadratura ante un par interior

Estado histórico al cerrar F01. Reproducción y corrección posterior en §16; las cifras siguientes corresponden al integrador anterior.

**Reproducido, fuera del cambio F01:** al ubicar un par dentro de un tramo, `_integration_grid` incluye su coordenada pero `_flexibility_integral` integra por trapecios un único valor derecho en ese punto. El intervalo anterior utiliza ese valor como si fuera el límite izquierdo. Aunque el signo ahora es correcto, esto introduce un error de primer orden en el integral del salto. No se modificó la cuadratura ni se amplió la tolerancia del benchmark de extremo para ocultarlo.

Caso adicional de diagnóstico: mismos apoyos `0/600/1200`, `C=20000` en `b=300 mm`. Integrando `EI*v''=Rk*x+Rd*⟨x−a⟩−C*H(x−b)` exactamente se deduce:

\[
R_k=\frac{C}{a}\left(\frac54-\frac{3b^2}{4a^2}\right),\quad
R_d=\frac{C}{a}-2R_k,\quad R_t=-R_k-R_d.
\]

Referencia **(35,416666667; −37,5; 2,083333333) kgf**. Resultado con el motor actual: **(35,468558987; −37,603784640; 2,135225653) kgf**. Residuos globales nulos; desplazamiento central por integración analítica de las reacciones actuales **−0,000177916526 mm**, no nulo.

En un diagnóstico en memoria se invocó el mismo motor con `_integration_grid` envuelto temporalmente por `functools.partial(..., n_per_segment=n)`; no se guardó ningún cambio productivo. Los resultados muestran la diferencia de convergencia:

| Par | n | Rd [kgf] | v(a) analítico con reacciones actuales [mm] |
|---|---:|---:|---:|
| Extremo, b=0 |120|−49,998263949|+2,97608714·10⁻⁶|
| Extremo, b=0 |240|−49,999565976|+7,44041160·10⁻⁷|
| Extremo, b=0 |480|−49,999891493|+1,86011501·10⁻⁷|
| Interior, b=300 |120|−37,603784640|−1,77916526·10⁻⁴|
| Interior, b=300 |240|−37,551988108|−8,91224703·10⁻⁵|
| Interior, b=300 |480|−37,526017895|−4,46021065·10⁻⁵|

Reproducción sin archivos auxiliares: con el entorno Python de §13, importar `semi_beam.engine.reactions as r`, guardar `grid=r._integration_grid`; para cada n asignar `r._integration_grid=partial(grid,n_per_segment=n)` y ejecutar `r.solve_reactions_3support(1200,0,600,1200,[PointMoment('M1',b,20000)])`. Calcular `G(x)=Rk*x³/6+Rd*max(x−600,0)³/6−20000*max(x−b,0)²/2` y `v(600)=[G(600)−G(1200)/2]/(21000·10⁶)`. Restaurar `r._integration_grid=grid` al finalizar. Se trata de un diagnóstico numérico documentado, no de un test satisfactorio de compatibilidad interior ni de un nuevo solver productivo.

Propuesta futura, con alcance propio: integrar cada tramo con sus límites laterales correctos o integrar exactamente los productos por tramos; aceptar con solución analítica interior y convergencia acorde al método. No sustituir apoyos, cambiar EI ni recortar reacciones. Esta observación impide presentar F01 como validación completa del procedimiento hiperestático. La corrección de signo y la referencia de extremo sí quedan comprobadas.

### 15.7 Validación, conservación y pendientes actuales

Se emplea el comando de §13 (`rtk proxy python -B -` ejecutando `pytest.main`, equivalente a `python -m pytest`), con Qt offscreen, bytecode y cacheprovider desactivados y temporales externos. El `conftest.py` se excluye porque crea `.pytest_tmp` dentro del repositorio y sustituye el manejo de temporales. Se utilizan las fixtures estándar de pytest; no se omiten nombres de tests en la suite completa.

Para reproducir los conjuntos focalizados, agregar a la lista de argumentos de §13:

```text
# Ocho regresiones originales (después, sin --runxfail):
tests/test_reliability_stage1_mechanics.py -k "couple_diagram or sampled_couple"
# Familia mecánica y regresión de fuerzas:
tests/test_point_moment_consistency.py tests/test_reliability_stage1_mechanics.py
tests/test_reactions_2support.py tests/test_reactions_3support.py
```

Los argumentos se agregan como elementos de la lista Python, no como un único string. `--runxfail` se utilizó únicamente para ejecutar las ocho aserciones tras corregir la causa y antes de retirar sus marcas; no se retiraron xfail ajenos.

| Validación ejecutada | Resultado | Interpretación |
|---|---|---|
| Ocho regresiones originales antes de editar | **8 xfailed**, 16 deselected; 0,29 s | Fallos conocidos reproducidos; no validaciones satisfactorias. |
| Las mismas ocho tras el cambio productivo, con `--runxfail` | **8 passed**, 16 deselected; 0,16 s | Las aserciones originales pasan antes de retirar las marcas. |
| Familia focalizada: archivo nuevo + mecánica etapa 1 + reacciones 2/3 | **43 passed, 2 xfailed**; 0,46 s | Los dos xfail conservados son F03, no F01. Incluye los casos analíticos sin pares. |
| Suite completa, Qt offscreen | **294 passed, 26 xfailed**, 0 fallos; 114,10 s; exit 0 | Sin skips ni XPASS inesperados. Los 26 xfail estrictos ajenos siguen siendo fallos conocidos. |
| `git status`, `git diff --stat`, `git diff --name-only`, `git diff --check` | Ejecutados; check sin errores | El diff de Git incluye AGENTS.md preexistente y no muestra contenido de archivos no versionados; se contrastan estos por separado. |
| Conservación SHA-256 | **101 de los 106 archivos iniciales idénticos** | Solo cambian los cinco archivos autorizados indicados abajo; se agrega un sexto archivo. Auditoría, AGENTS.md, EXE y tests de números/UI intactos. |

La diferencia frente al cierre histórico de etapa 1 es **272+8+14=294 aprobadas**, **34−8=26 xfail**: ocho regresiones reparadas y catorce casos nuevos. No se ocultó ningún fallo ajeno ni se incorporó un xfail nuevo. La suite completa anterior no se volvió a ejecutar antes de editar: se verificó el estado del código y se reprodujeron las ocho regresiones; el total anterior procede del registro histórico. El total posterior sí corresponde a una ejecución completa actual.

Archivos de esta intervención:

- `src/semi_beam/engine/diagrams.py`: dos operaciones de signo y documentación interna.
- `src/semi_beam/domain/loads.py`: solo comentario de la convención externa.
- `tests/test_reliability_stage1_mechanics.py`: retiro de los ocho xfail F01 mediante dos decoradores, más comprobación de V en el salto muestreado.
- `tests/test_point_moment_consistency.py`: nuevo, catorce casos parametrizados.
- `docs/modelo_estructural.md`: cuerpo libre, signos y ecuaciones.
- `docs/confiabilidad_etapa1_2026-11-16.md`: separación del registro histórico y este seguimiento.

No se modificaron dependencias, configuración, reglas de búsqueda, persistencia, suspensión, EI, levante ni Rp2. No se instalaron herramientas ni se ejecutó empaquetado. Las validaciones usan temporales externos; no se escribieron outputs en build/dist ni caches del proyecto. No se hicieron commit, push, merge ni rebase.

**Siguiente etapa recomendada:** resolver F03 (selección de apoyos activos y compatibilidad) con definición explícita de suspensión/EI; incorporar un alcance específico para la cuadratura de pares interiores antes de afirmar exactitud hiperestática general. F07 exige decidir vínculos unilaterales/bilaterales; F09 requiere política numérica explícita. F05/F06 y la verificación longitudinal mantienen el orden posterior del plan. No se cambió ninguna de esas familias ni se considera confiable el conjunto solo porque termine la suite.

## 16. Cuadratura de compatibilidad con pares interiores (2026-11-16)

### 16.1 Estado inicial y reproducción

La intervención parte de **main**, HEAD **f04813e71cc7817851c91b321874cd39fe46b1de**, con correcciones locales sin commit. El commit por sí solo no identifica la versión ensayada. Se registraron SHA-256 de los **107 archivos** presentes, versionados/no ignorados. Cambios previos conservados: AGENTS.md; modelo estructural; comentario del dominio; corrección F01 de diagrams.py; auditoría Markdown/JSON; plan y cuatro archivos de pruebas de confiabilidad/F01; EXE no versionado. No se ejecutó el EXE.

Se leyeron AGENTS.md, RTK global, skill local RTK-Codex, alerta histórica CodeBurn, pytest.ini, conftest, las funciones de integración/reacciones, los diagramas corregidos y las pruebas pertinentes. El entorno se preparó con la .venv existente. Antes de modificar producción se ejecutó la suite completa: **294 passed, 26 xfailed, 0 fallos, 110,30 s**. No hubo XPASS inesperados.

Reproducción actual del hallazgo, no solo transcripción de §15: `L=1200`, apoyos `0/600/1200`, `C=+20000` en `b=300 mm`. Se obtuvieron **(35,468558986712; −37,603784640090; 2,135225653378) kgf**, residuos globales cero y desplazamiento central independiente **−0,000177916525869 mm**. La regresión nueva `test_couple_against_analytic_reactions_and_compatibility[300.0-CCW]` falló antes de editar el motor: **1 failed, 25 deselected**, diferencia máxima de reacción **0,10378464 kgf**. No se usó xfail para esta corrección.

### 16.2 Integral, malla y causa raíz

Evidencia en `src/semi_beam/engine/reactions.py`:

- `_integration_grid` (línea 139): parte de `{0,L}`, agrega coordenadas de fuerzas, pares, apoyos y extremos de cada distribuida, ordena sin fusionar coordenadas cercanas y subdivide cada tramo en **120** intervalos por defecto.
- `solve_reactions_3support`: elimina el apoyo central para formar el sistema base, calcula sus reacciones exteriores por equilibrio y construye `diag_base`. Construye `diag_unit` con una fuerza **+1 ascendente** en el apoyo eliminado y las reacciones exteriores que la equilibran.
- `_flexibility_integral` (línea 175): integra el producto de los dos momentos. El cambio se limita a esta función; permanecen la construcción de la malla, la fuerza auxiliar y las ecuaciones del solver.

Con `M₀` del sistema base y `m` del auxiliar, el método de fuerzas impone:

\[
\delta_0=\int\frac{M_0(x)m(x)}{EI}\,dx,\qquad
f=\int\frac{m(x)^2}{EI}\,dx,\qquad R_d=-\frac{\delta_0}{f}.
\]

El contrato vigente es **EI constante**: el factor común se cancela y el código integra `M₀m` y `m²`. No se agregó parámetro de EI ni se implementó rigidez variable. La integral conserva los límites construidos por la malla existente, incluidos eventuales puntos exteriores a `[0,L]`.

El momento real es lineal entre fuerzas concentradas y cuadrático donde actúa una distribuida uniforme. Una fuerza cambia su pendiente; un extremo de distribuida cambia el polinomio; un par introduce **ΔM=−C**. El momento auxiliar es continuo y lineal por tramos, con quiebres en los apoyos y la fuerza unitaria. Se deben separar todos esos puntos, aunque solo algunos produzcan salto del integrando.

Antes se aplicaba el trapecio a `y=M₀m` evaluado sobre la malla. `VMDiagram._eval_M_array` incluye el par cuando `x>=b`: exactamente en `b` devuelve el valor **derecho**. Ningún intervalo contiene el salto estrictamente en su interior, porque `b` se incorpora a la malla; sin embargo, el intervalo que **termina** en `b` usa `y(b+)` en lugar de `y(b−)`. Su contribución espuria es:

\[
\frac{h_{izq}}{2}\left[y(b^+)-y(b^-)\right].
\]

Por eso el error es de primer orden respecto de ese paso, además del error ordinario del trapecio. Aumentar puntos reduce el error, pero no corrige el tratamiento del salto. En el diagnóstico anterior `n=120,240,480` produjo `Rd=−37,603784640; −37,551988108; −37,526017895`: el error se reducía aproximadamente a la mitad, no desaparecía por incluir el nodo.

### 16.3 Corrección mínima y exactitud por tramos

Se reemplazó únicamente el trapecio de `_flexibility_integral` por **Gauss-Legendre de dos puntos interiores por intervalo**. Para `[a_i,b_i]`, `h_i=b_i−a_i`, `c_i=a_i+h_i/2`:

\[
\int_{a_i}^{b_i}y(x)\,dx=
\frac{h_i}{2}\left[
y\left(c_i-\frac{h_i}{2\sqrt3}\right)+
y\left(c_i+\frac{h_i}{2\sqrt3}\right)\right].
\]

La igualdad es exacta para polinomios de grado hasta tres, salvo redondeo flotante. En esta ruta `M₀` tiene grado máximo dos y `m` grado máximo uno: **M₀m es como máximo cúbico** y **m² como máximo cuadrático**. Cada intervalo ya pertenece a un solo tramo regular. Los dos puntos interiores evitan usar el límite de un lado en el tramo opuesto; el valor del punto de discontinuidad, de medida nula, no interviene en la cuadratura.

No se introdujo otro solver ni se reconstruyeron polinomios productivos. Se conservaron la malla de 120 subdivisiones, el evaluador vectorizado y la suma de contribuciones. Reducir esas subdivisiones podría optimizar una implementación futura, pero no es necesario para corregir este defecto. La integración no llama a `sample()` ni depende de la malla de dibujo. Su exactitud aquí no implica que una regla de dos puntos sea exacta con EI variable, otras leyes de carga o un auxiliar de mayor grado.

F01 permanece intacto: par externo positivo antihorario, `ΔM=−C`, sin salto de V debido al par y `dM/dx=V` en tramos regulares. No se recortaron reacciones, forzaron residuos ni impusieron desplazamientos artificiales.

### 16.4 Referencia analítica independiente y comprobaciones físicas

Unidades: mm, kgf y kgf·mm. Referencia: viga continua de dos vanos iguales `a=600`, `L=2a`, tres vínculos verticales bilaterales, giros libres, asentamientos nulos, EI constante `21000·10⁶ kgf·mm²`. No hay articulación interna en el apoyo central. Las reacciones negativas pertenecen a esa referencia matemática; no se decide contacto de vehículos ni suspensión.

Para un par `C` en `b`, sean `⟨z⟩=max(z,0)` y `H` el escalón. El equilibrio del corte, **sin llamar al evaluador auditado**, da:

\[
M(x)=R_kx+R_d\langle x-a\rangle-C H(x-b),\quad 0<x<L,
\]
\[
G(x)=\frac{R_kx^3}{6}+\frac{R_d\langle x-a\rangle^3}{6}
-\frac{C\langle x-b\rangle^2}{2},\qquad
EI v(x)=G(x)-\frac{x}{L}G(L),
\]
\[
EI\theta(x)=\frac{R_kx^2}{2}+\frac{R_d\langle x-a\rangle^2}{2}
-C\langle x-b\rangle-\frac{G(L)}{L}.
\]

Las dos constantes de integración se determinan **solo con los apoyos exteriores**. Exigir adicionalmente `v(a)=0` y equilibrio global permite deducir, para `0<=b<=a`:

\[
R_k=\frac{C}{a}\left(\frac54-\frac{3b^2}{4a^2}\right),\qquad
R_d=\frac Ca-2R_k,\qquad R_t=-R_k-R_d.
\]

Para el segundo vano se refleja `b→L−b`, `C→−C` y se intercambian las reacciones exteriores. En `b=a` la referencia es `(C/(2a),0,−C/(2a))`; el contrato vigente admite esa posición, sin convertir el apoyo en una articulación interna.

Los términos de `G` y de giro son continuos al cruzar el par y el apoyo: el par cambia la curvatura, no el desplazamiento ni el giro. Las pruebas integran analíticamente las **reacciones devueltas**, contrastan desplazamiento/giro con la solución de referencia y sus límites laterales, y comprueban el residuo de `v(a)` sin imponerlo. Esto verifica la solución del momento de tres apoyos; **no ejecuta ni valida la ruta de deformación UI afectada por F03**.

Se verifican también reacciones, residuos vertical/de momento, ambas caras de M, `ΔM=−C`, ausencia de salto artificial de V y bordes. Si el par coincide con un apoyo, un eventual salto de V procede de su reacción, no del par. En extremos con par aplicado se preservan `M(0+)=-C` o `M(L−)=C`, según corresponda; no se impone M=0 a toda cara interior.

Comparación ejecutada para `C=+20000`, `b=300`:

| Magnitud | Antes | Después | Referencia |
|---|---:|---:|---:|
| Rk [kgf] |35,468558986712|35,416666666667|425/12|
| Rd [kgf] |−37,603784640090|−37,500000000000|−37,5|
| Rt [kgf] |2,135225653378|2,083333333333|25/12|
| v(600) [mm] |−1,77916525869·10⁻⁴|3,40597970145·10⁻¹⁷|0|
| Residuo ΣFy [kgf] |0|−1,33·10⁻¹⁵|0|
| Residuo ΣM0 [kgf·mm] |0|0|0|

Otros resultados actuales para C positivo: en `b=599,999`, `Rd=−0,000166666528`; en `b=600,001`, `Rd=+0,000166666528`; en `b=600`, Rd es cero dentro de redondeo. Son tres ubicaciones distintas. Con `b=0`, se obtiene `(41,666666667;−50;8,333333333)`; el error de trapecios del benchmark de extremo anterior también desaparece.

### 16.5 Cobertura, tolerancias y estudio de exactitud

Archivo nuevo: `tests/test_three_support_quadrature.py`, **26 casos parametrizados**, sin xfail.

| Familia | Casos | Verificación |
|---|---:|---|
| Par aislado contra referencia |18|Ambos signos en b=0; 300; 317,3; 599,999; 600; 600,001; 882,7; 900; 1200 mm; equilibrio, compatibilidad, continuidad, saltos y bordes.|
| Fuerzas sin pares |3|Puntual en a/2, uniforme completa y uniforme parcial 200–450; referencias analíticas y residuos.|
| Superposición |2|C=±20000 en 317,3, puntual en 300 y uniforme parcial; resultado analítico y suma de llamadas con **mallas diferentes**.|
| Independencia de subdivisiones/dibujo |3|n=2,7,120; par en 882,7 más uniforme parcial; `VMDiagram.sample` sustituido por un fallo explícito si se invoca.|

Las posiciones decimales 317,3 y 882,7 no coinciden con los nodos de 5 mm de la malla anterior sin ese par. Una vez añadidos, **también el método anterior insertaba su coordenada**: no se afirma que ese método dejara el salto fuera de la malla. Los pares a ±0,001 mm del apoyo no se fusionan con él.

Referencias adicionales, todas independientes del solver: para `P=100` en `a/2`, reacciones `P*(13/32,11/16,−3/32)`; para q uniforme completa, `qa*(3/8,5/4,3/8)`. Para una puntual en el primer vano, con `t=x/a`, los coeficientes de influencia son `(1−5t/4+t³/4, 3t/2−t³/2, −t/4+t³/4)`. La distribuida parcial se referencia integrando esos polinomios exactamente entre sus extremos. Así se ejercita también el integrando cúbico, no solo el producto de dos momentos lineales.

Tolerancias nuevas: reacciones `rtol=10⁻¹¹`, `atol=10⁻⁹ kgf`; residuos verticales `10⁻⁹ kgf`, momentos y sus residuos `10⁻⁶ kgf·mm`; compatibilidad/continuidad de v `10⁻¹¹ mm`, continuidad de giro `10⁻¹² rad`. La comparación de campos analíticos completos usa `rtol=10⁻¹¹`, `atol=10⁻¹²` para desplazamiento en mm y giro en rad. Son márgenes para acumulación y cancelación flotante en geometría de 1200 mm, fuerzas del orden de 10² y momentos del orden de 10⁴–10⁵; no admiten error de discretización de primer orden. **No se amplió ninguna tolerancia previa.** El benchmark F01 de extremo conserva su presupuesto histórico, y los nuevos casos de extremo lo complementan con precisión flotante.

Como se adopta una regla exacta para esta familia por tramos, se comprobó invariancia de refinamiento, no una supuesta tasa asintótica del nuevo método. Diagnóstico ejecutado con `C=20000,b=300`:

| Subdivisiones por tramo | Máximo error absoluto de reacción [kgf] |
|---:|---:|
|2|0 dentro de representación flotante de la referencia|
|7|7,11·10⁻¹⁵|
|120|1,42·10⁻¹⁴|
|240|7,11·10⁻¹⁵|
|480|0 dentro de representación flotante de la referencia|

La oscilación al nivel de redondeo no representa falta de convergencia. La malla de dibujo no participa. Los casos sin pares conservan los resultados analíticos y mejoran el error de cuadratura anterior en tres apoyos; no se exige conservar sus aproximaciones erróneas bit a bit. Los algoritmos de dos apoyos y F01 no fueron modificados.

### 16.6 Ejecución y conservación

Se utiliza el mismo comando de §13: `rtk proxy python -B -`, `pytest.main` (equivalente a `python -m pytest`), Qt offscreen, `--noconftest -p no:cacheprovider`, `--basetemp` externo, `PYTHONDONTWRITEBYTECODE=1` y `MPLCONFIGDIR` externo. Se excluye conftest porque crea `.pytest_tmp` y sustituye tempfile dentro del proyecto; no se omiten tests por nombre en la suite completa. No se instalaron herramientas.

Reproducción mínima: agregar a los argumentos de pytest `tests/test_three_support_quadrature.py` y, para aislar el fallo original, `-k`, `300.0 and CCW`. Para la validación focalizada se agregan además `tests/test_point_moment_consistency.py`, `tests/test_reliability_stage1_mechanics.py`, `tests/test_reactions_2support.py` y `tests/test_reactions_3support.py`. El diagnóstico de refinamiento de §15.6 sigue siendo reproducible: ahora arroja los valores de §16.5.

| Validación ejecutada | Resultado |
|---|---|
| Suite completa inicial, antes de agregar pruebas/cambiar producción | **294 passed, 26 xfailed**, 110,30 s, exit 0. |
| Regresión nueva del caso original, antes del cambio productivo | **1 failed, 25 deselected**, 0,25 s, exit 1 esperado; fallo de reacción, no de preparación. |
| Focalizada después del cambio | **69 passed, 2 xfailed**, 0,53 s, exit 0; los dos xfail son F03. |
| Suite completa final, Qt offscreen | **320 passed, 26 xfailed**, 109,92 s, exit 0; sin skips ni XPASS inesperados. |
| Invariancia de refinamiento | n=2,7,120,240,480; máximo error **1,42·10⁻¹⁴ kgf** en el caso original. |
| AST de archivos Python intervenidos y espacios de entregables | Correctos; sin generar bytecode. |
| Git status, diff --stat, diff --name-only y diff --check | Revisados; sin errores de whitespace. |
| Conservación SHA-256 | **105 de los 107 archivos iniciales idénticos**; solo cambian reactions.py y este plan; se agrega el test nuevo. |

El total aumenta en las **26 pruebas nuevas aprobadas**: 294+26=320. Los 26 xfail estrictos anteriores siguen siendo fallos conocidos, no validaciones satisfactorias. Todos los tests de F01 y de confiabilidad previos se conservaron byte por byte; ninguna expectativa o marca anterior fue editada.

Huellas para identificar las fuentes locales además del commit (SHA-256 del contenido en disco):

| Archivo | Antes | Después |
|---|---|---|
| src/semi_beam/engine/reactions.py | `cfcffdeb9354fba8c27d49948a8bd240f220fde864af4aa12b92bc3ffa6f7e82` | `d6a895dbeddc49f1e54304dbf88e989b1b98b361775ba3a698d479c4baca7c8c` |
| src/semi_beam/engine/diagrams.py, F01 | `1f3386fd827a2146f64d9e12aa3837a92cc97140556facf2af6c92ce1220b0c2` | Idéntico |
| tests/test_three_support_quadrature.py | No existía | `af7a94fc7956336b7ec4940eabe33fff6832f4d7230a1f4c18bf818bcc5e4b61` |

Archivos de esta intervención: **reactions.py** (única función productiva modificada: `_flexibility_integral`, 12 líneas agregadas/4 retiradas incluyendo documentación); **tests/test_three_support_quadrature.py** (nuevo); **este plan** (actualización documental). El diff global también muestra cambios previos de AGENTS.md, dominio, diagramas y modelo estructural; se preservaron. Git no incluye contenido de archivos no versionados en su diff ordinario, por lo que el plan y tests se revisaron además mediante lectura y hashes respecto del estado inicial.

Auditoría original, F01, datos y archivos ajenos permanecen intactos. No se modificaron dependencias/configuración ni se escribieron outputs en build/dist o caches del proyecto; los temporales de pruebas quedaron fuera del repositorio. No se hicieron commit, push, merge ni rebase.

### 16.7 Límites y siguiente etapa

Se corrige el **defecto numérico de integración de compatibilidad para EI constante**, separado de F03. Continúan abiertos EI variable, selección de apoyos para flecha, Rp2, levante, precurvatura, suspensión/contacto, F05/F06, F07 y F09. No se cambió la búsqueda/optimización; sus candidatos de tres apoyos pueden obtener reacciones más precisas por consumir el solver corregido. No se alteraron formatos ni significados de estudios guardados.

La exactitud demostrada depende del grado polinómico de las cargas actuales, de que la malla delimite todos los cambios de expresión y de intervalos representables en punto flotante. No se afirma exactitud para separaciones próximas al límite de resolución de float ni para modelos no implementados. La siguiente etapa sigue siendo F03 con decisiones explícitas del modelo físico; esta corrección no resuelve F03 ni los fallos conocidos de las otras familias, ni certifica confiabilidad general.

## 17. F03 parcial: apoyos físicos activos para deformación (2026-11-16)

### 17.1 Estado inicial y reproducción

Rama **main**, HEAD **f04813e71cc7817851c91b321874cd39fe46b1de**, con correcciones locales sin commit de F01 y cuadratura. Se registraron hashes de los **108 archivos** versionados/no ignorados iniciales. El commit por sí solo no describe esta revisión. Se preservan AGENTS.md, auditoría original, EXE no versionado, documentación previa y las correcciones/pruebas anteriores salvo las actualizaciones autorizadas indicadas abajo.

Se leyeron instrucciones y skill RTK-Codex, plan, rutas activas de las tres unidades/modos/levante, estado de sesión, pestaña Cálculo y verificación, integrador de deformación y consumidores gráficos/de sección/exportación. La suite completa inicial confirmó **320 passed, 26 xfailed**, 109,44 s, sin fallos ni XPASS inesperados.

Antes de modificar producción se ejecutaron con `--runxfail` las tres variantes existentes de selección de apoyos: **2 failed, 1 passed, 69 deselected**, 3,52 s. Fueron fallos de las aserciones originales, no de preparación:

| Caso reproducido | Referencias anteriores [mm] | Referencias corregidas [mm] |
|---|---|---|
| Bitren equivalente, Rp2 posterior al tándem; entradas de §6 | (1500; 11000), incluye Rp2 | **(1500; 10718,468468468469)**, perno y tándem |
| Direccional levantado, perno en 5000; entradas de §6 | (4261,6; 7961,6), incluye coordenada eliminada | **(5000; 7961,6)**, perno y tándem |
| Direccional levantado, perno en 1500 | El direccional quedaba dentro de los extremos; ya pasaba | Se conserva el resultado; además no figura como vínculo activo |

Tras la corrección, las mismas tres pruebas pasaron con `--runxfail` (**3 passed**, 3,38 s); recién entonces se retiraron las **dos marcas** correspondientes exclusivamente a selección de apoyos. No se cambiaron sus esperados ni tolerancias.

### 17.2 Causa raíz y cambio mínimo

`FBDApp._solve_for_tab`, en `src/semi_beam/ui/main_window.py`, construía una lista con perno, tándem, `res.x_d_mm` y posición de Rp2, y elegía `min/max`. Había dos confusiones:

- `Rp2` se almacena históricamente en `case.hitch`, de tipo `FixedSupport`, pero en estas rutas **es una fuerza descendente conocida**, no un vínculo que imponga desplazamiento nulo.
- La posición `x_d_mm` permanece como información geométrica en el resultado de levante; el solver final, en cambio, utiliza solo perno y tándem. Que exista esa coordenada no significa que el vínculo siga activo.

El cambio reemplaza esa selección por datos explícitos del caso y de la rama **efectivamente resuelta**:

| Dato de sesión | Significado | Construcción |
|---|---|---|
| `SessionCache.active_supports` | Tupla de `(identificador, posición_mm)` de vínculos activos | Perno/tren delantero y tándem; agrega direccional solo si pertenece al caso, tiene posición resuelta y **no se aplicó levante**. |
| `SessionCache.deflection_supports` | Dos referencias para las constantes de integración | `(kingpin.x_mm, res.x_t_mm)`, directamente; no extremos de cargas ni filtro de reacciones. |
| `ReactionsPlotState.active_supports` | Vínculos del caso resuelto en Cálculo y verificación | `(RA,RB)` o `(Rk,Rd,Rt)`, con sus posiciones del cálculo que creó el estado. |
| `ReactionsPlotState.deflection_supports` | Dos referencias de ese mismo estado | `(x_a,x_b)` o `(x_k,x_t)`. |

Los identificadores `Rp1/Rt` de las unidades se mantienen también para Acoplado, donde el primero representa el tren delantero. Un apoyo activo **no se elimina por reacción cero ni negativa**. La representación no depende del signo ni del valor de las fuerzas y no busca máximos/mínimos de coordenadas de cargas.

La rama de levante consultada es la misma ya aplicada por `_solve_final_equilibrium_with_axis_lift` o `_evaluate_real_load_candidate`; sus ecuaciones no cambian. Para levantes de un eje dentro de un grupo, el modelo vigente sigue conservando los dos apoyos globales y agrega su carga de levante. No se reinterpretó ese modelo como eliminación del grupo completo. En el caso direccional, que sí elimina el tercer apoyo en el solver vigente, ese vínculo tampoco aparece ahora en el estado de deformación.

### 17.3 Recorrido del estado y consumidores

Rutas relativas bajo `src/semi_beam/`, símbolos estables para localizar la evidencia:

1. `ui/main_window.py::FBDApp._solve_for_tab` obtiene caso, solución final y `lift_load`; construye los vínculos y referencias del nuevo `SessionCache` junto con las mismas cargas resueltas.
2. `UnitTab.deflection_supports` devuelve las referencias de ese cache. `_plot_triplet`, `_refresh_deflection_only` y `_compute_deflection_result` las transmiten a `engine/deflection.py::compute_total_deflection`.
3. El integrador existente impone los dos ceros a `v_load_mm`; el resultado viaja a `_render_deflection_axis` y `SectionCheckPanel.set_deflection_context`. No se cambió el integrador ni el contexto resumido de sección.
4. En `ui/reactions_tab.py`, `_build_plot_state_2support/3support` almacenan los vínculos/referencias del cálculo. `SemiTrailerReactionsTab.deflection_supports` lee ese estado, **no los controles editables en vivo**. Así, mientras espera una recomputación diferida, el diagrama anterior mantiene sus propias referencias; no se combina con posiciones nuevas.
5. Una recomputación válida reemplaza el estado; una inválida lo elimina y devuelve referencias `None`. En las unidades, las señales existentes de cambio de modo/entradas y levante ya invalidaban el cache; no se alteraron esas reglas ni sus temporizadores. Las pruebas comprueban ausencia de referencias durante esa invalidación y datos nuevos al resolver otra vez.

Son campos **solo de memoria**. No se modificó `export_state/import_state`, almacenamiento de estudios, dependencias, configuración ni el formato persistente. Se mantienen valores predeterminados vacíos/None para estados sin solución.

**Exportación compartida:** las rutas DOCX existentes llaman a `tab.deflection_supports()` y por ello reciben estas referencias corregidas cuando consumen la solución correspondiente. No se editaron los handlers ni el servicio DOCX. La exportación de unidades todavía puede resolver cifras actuales y consultar estado/gráficos con otro ciclo de actualización; esa desincronización de **F06 sigue pendiente**, igual que los rótulos F05. No se afirma que esta intervención asegure coherencia integral de una exportación sin resolver previamente.

### 17.4 Dos referencias no equivalen a compatibilidad de tres apoyos

En un caso de tres vínculos se conserva el conjunto completo `(delantero,direccional,tándem)`, pero las constantes de integración usan el par `(delantero,tándem)`. No se añade una corrección de curva para forzar cero en el direccional.

El solver hiperestático sigue siendo el de **EI constante**, con la cuadratura de Gauss previamente corregida. El flujo equivalente sin levante conserva sus fuerzas/reacciones impuestas y no recibe un nuevo cálculo de compatibilidad. La deformación UI aún puede integrar con `I(x)` procedente de la sección: la inconsistencia entre esos supuestos sigue siendo F03 abierto, cubierta por sus dos xfail mecánicos. Registrar un vínculo no demuestra que su desplazamiento se satisfaga con un perfil variable.

Se distinguen expresamente:

\[
v_{total}(x)=v_{load}(x)+v_{pre}(x),\qquad
v_{pre}(x)=30\sin\left(\pi\frac{x-x_0}{x_{fin}-x_0}\right).
\]

Las condiciones de borde de esta etapa se verifican sobre **desplazamiento elástico `v_load_mm`**. La precurvatura conserva su referencia al dominio de integración, no se traslada a los nuevos apoyos ni se modifica su amplitud. La geometría total puede no valer cero en un apoyo aun cuando la componente elástica sí lo haga. No se adoptó una definición nueva de asentamientos, montaje o precarga.

### 17.5 Referencia independiente de voladizo y Rp2

Caso de prueba real de Bitren: `Lc=10000`, apoyo delantero `A=1500`, tándem `B=10000`, `Rp2=P=1000 kgf` descendente en `H=12000`. El largo de viga que ya utiliza esta ruta es `B+2070=12070 mm`. No hay otras cargas ni q equivalente. En el ensayo se restringe la **lista de candidatos** a `x_t=10000`; se mantienen los solvers reales sin reemplazarlos y sin modificar reglas productivas de búsqueda.

Se utiliza `E=21000 kgf/mm²`, `I=10⁸ mm⁴` constante, mediante un proveedor de inercia controlado por el test. La referencia considera vínculos bilaterales: la reacción negativa del delantero no se recorta ni se interpreta como demostración de contacto físicamente admisible de un vehículo.

De estática independiente, con `s=B−A=8500`, `c=H−B=2000`:

\[
R_A=-\frac{Pc}{s}=-235,294117647059\ \text{kgf},\qquad
R_B=P-R_A=1235,294117647059\ \text{kgf}.
\]

Sean `⟨z⟩=max(z,0)` y, sin llamar a los evaluadores auditados para construir esperados:

\[
M(x)=R_A\langle x-A\rangle+R_B\langle x-B\rangle-P\langle x-H\rangle,
\]
\[
G(x)=\frac{R_A\langle x-A\rangle^3+R_B\langle x-B\rangle^3-P\langle x-H\rangle^3}{6},
\]
\[
v(x)=\frac{G(x)-(x-A)G(B)/s}{EI},\qquad
\theta(x)=\frac{G'(x)-G(B)/s}{EI}.
\]

La referencia impone `v(A)=v(B)=0`, es continua en desplazamiento y giro en apoyos/carga, y da:

\[
v(H)=-\frac{P c^2(s+c)}{3EI}=-\frac{20}{3}\ \text{mm}.
\]

Por tanto **Rp2 no puede ser un cero impuesto** en este caso. El ensayo contrasta toda la curva elástica y el giro numéricos con las expresiones analíticas, los valores interpolados en A/B/Rp2, las reacciones y V/M. Verifica por separado la precurvatura sinusoidal intacta y la suma total; en A, el desplazamiento total no es cero por la precurvatura existente.

Tolerancias: reacciones y cortante `rtol=10⁻¹²`, `atol=10⁻⁹ kgf`; momento y equilibrio de momentos `atol=10⁻⁶ kgf·mm`; ceros elásticos interpolados en apoyos `10⁻¹⁰ mm`. Para la curva se conserva la integración de **600 muestras** de UI. Con `h=max Δx`, `S=|RA|+|RB|+P`, se usa una cota conservadora de orden `h²`: `εv=Lh²S/(EI)=0,005765663 mm` y `εθ=h²S/(EI)=4,776855·10⁻⁷ rad`. Cubre los dos trapecios e interpolación de referencias en esta geometría, cuyos pesos absolutos de extrapolación de la línea base suman menos de dos; no se ajustó al resultado observado. El error de imponer v(Rp2)=0 sería **6,6667 mm**, muy superior. No se amplió ninguna tolerancia previa.

### 17.6 Cobertura y conservación mecánica

| Prueba/familia | Alcance |
|---|---|
| Dos xfail de selección retirados, y variante que ya pasaba | Rp2 posterior al tándem; direccional levantado antes del perno o dentro del intervalo; mismos esperados originales. |
| Matriz existente de **62 rutas**, ampliada con aserciones | Acoplado, semirremolque Escalado/Estándar y Bitren; todas sus configuraciones, ambos modos y levante permitido. Comprueba vínculos activos y par de referencia además del equilibrio existente. |
| Nuevo benchmark Bitren/voladizo | Caso analítico anterior, ruta UI→solver→estado→deformación; Rp2 permanece carga; reacción negativa permanece vínculo. |
| Nuevo ensayo de transiciones | Siete resoluciones alternando equivalente/real y levante apagado/encendido; cache invalidado, objeto reemplazado y vínculos actualizados. |
| Dos nuevos casos de reacción cero en unidades | Dos/tres apoyos reales; carga aplicada en el delantero, tándem y direccional con reacción cero siguen activos. |
| Dos nuevos casos en Cálculo y verificación | Dos/tres apoyos; reacciones cero conservadas, referencias del estado resuelto durante edición pendiente, recomputación nueva e invalidación por geometría incorrecta. Se comprueba transmisión al cálculo de deformación. |

Los seis casos nuevos están en `tests/test_active_deflection_supports.py`. Las 62 rutas y marcas correspondientes están en `tests/test_reliability_stage1_ui.py`. No se agregaron xfail nuevos. Los xfail de EI variable y demás causas se conservaron.

Para verificar que **cargas, reacciones y V/M no cambian**, en la suite completa inicial se capturaron las 62 soluciones de la matriz: geometría de viga, todas las cargas puntuales resueltas (incluidas reacciones), distribuidas, momentos y V/M en 31 posiciones uniformes por viga. Se serializaron como JSON ordenado por nodeid/clave y se obtuvo SHA-256 `cb2e0d12310d9067b0243cc12ea504de0833b1ce8599b54ddeaad6890db34dce`. La captura se realiza en un hook de teardown antes de liberar la fixture, usando `build_V_M` únicamente para registrar **salidas a comparar**, no para generar una referencia mecánica independiente. Se contrasta la misma captura después de la corrección.

### 17.7 Validaciones y archivos

Se empleó `rtk proxy python -B -` ejecutando `pytest.main`, equivalente a `python -m pytest`, con Qt offscreen, `--noconftest -p no:cacheprovider`, bytecode desactivado, `MPLCONFIGDIR` y temporales fuera del repositorio. El motivo para omitir conftest sigue siendo su escritura en `.pytest_tmp`; no se omitieron nombres de tests en las suites completas.

Para reproducir solo las regresiones originales: `tests/test_reliability_stage1_ui.py -k "rp2_is_load or lifted_directional"`. Para los nuevos casos: `tests/test_active_deflection_supports.py`. Son elementos de la lista de argumentos de pytest del comando de §13, no comandos instalados nuevos. Las validaciones focalizadas incluyen además mecánica etapa 1, F01, cuadratura y deflection.

| Validación | Resultado ejecutado |
|---|---|
| Suite completa inicial | **320 passed, 26 xfailed**, 109,44 s; exit 0. |
| Diagnóstico original con `--runxfail` | **2 failed, 1 passed**, 69 deselected; 3,52 s; exit 1 esperado. |
| Mismas aserciones después de corregir, antes de retirar marcas | **3 passed**, 69 deselected; 3,38 s. |
| Focalizadas: UI etapa 1 + seis casos nuevos + mecánica/F01/cuadratura/deflection | **139 passed, 7 xfailed**, 46,32 s; exit 0. Los siete xfail siguen siendo problemas conocidos ajenos a selección de apoyos. |
| Suite completa final, Qt offscreen | **328 passed, 24 xfailed**, 112,17 s; exit 0, sin skips ni XPASS inesperados. |
| Comparación mecánica de 62 rutas | **Misma huella SHA-256 antes/después**: `cb2e0d12310d9067b0243cc12ea504de0833b1ce8599b54ddeaad6890db34dce`; igualdad exacta de los datos capturados. |
| Referencia Bitren | v(A)=0; v(B)=−1,45·10⁻¹⁵ mm; **v(Rp2)=−6,666532940273 mm** frente a −6,666666666667 mm analíticos. Error 0,000133726394 mm, dentro de la cota declarada. |
| Sintaxis/estado/diff | AST correcto, git status/diff --stat/diff --name-only revisados, git diff --check sin errores. |
| Conservación | **104 de los 108 archivos iniciales idénticos**. Solo se modificaron los cuatro archivos autorizados existentes indicados abajo y se agregó el nuevo test. |

El cambio de cantidades es **320+2+6=328 aprobadas** y **26−2=24 xfail**: dos regresiones corregidas y seis pruebas nuevas. Los 24 xfail restantes no se contabilizan como validaciones satisfactorias. No se alteraron los tests mecánicos de EI variable, signos, cuadratura ni números.

Archivos de esta intervención:

- `src/semi_beam/ui/main_window.py`: metadatos de vínculos activos en SessionCache y selección explícita del par de referencia en `_solve_for_tab`.
- `src/semi_beam/ui/reactions_tab.py`: vínculos/referencias almacenados en ReactionsPlotState y lectura desde el estado resuelto.
- `tests/test_reliability_stage1_ui.py`: retiro de dos xfail de selección y aserciones de apoyos en las 62 rutas existentes.
- `tests/test_active_deflection_supports.py`: seis casos nuevos.
- `docs/confiabilidad_etapa1_2026-11-16.md`: este seguimiento y aclaraciones históricas.

La comparación se hizo contra el working tree inicial, no solo contra HEAD: los diffs globales de AGENTS.md, modelo estructural, dominio, diagrams.py y reactions.py ya existían y permanecieron intactos. También se conservaron la auditoría original y los otros tests previos. Los archivos no versionados se revisaron por separado, ya que Git no muestra su contenido en el diff ordinario. **engine/deflection.py no cambió**, ni se modificaron precurvatura, EI, ecuaciones de equilibrio, cuadratura, optimización, persistencia o exportación.

No se instalaron herramientas, no se escribieron outputs en build/dist ni caches del proyecto y no se ejecutaron binarios de empaquetado. No se hicieron commit, push, merge ni rebase.

### 17.8 Estado actual de F03

**Resuelto parcialmente:** selección de referencias elásticas sin Rp2 ni direccional eliminado, representación explícita de vínculos activos sin filtrar reacciones cero/negativas y coherencia entre esos datos y la solución de sesión. Se conserva el comportamiento de dos apoyos sin el defecto y se identifica el tercer vínculo sin imponerle un ajuste artificial.

**Pendiente:** compatibilidad hiperestática con EI(x), modelo de suspensión/contacto/tracción, significado físico de precurvatura y geometría inicial, y alcance de las verificaciones longitudinales. F05/F06, F07 y F09 continúan abiertos. Las soluciones admitidas con vínculos bilaterales o geometrías particulares no se convierten por esta corrección en modelos validados de vehículos reales. No se modificaron fórmulas de reacción, q, posiciones de tándem, búsqueda, F01 ni cuadratura.

## 18. F09 — contrato de entrada numérica y bloqueo de valores inválidos

Intervención del **16 de noviembre de 2026**, limitada a validación de entradas. Esta sección reemplaza el estado pendiente de F09 en §8 y §17.8; conserva sus reproducciones históricas. No resuelve otros hallazgos ni certifica el modelo físico.

### 18.1 Estado inicial y reproducción

Rama `main`, HEAD `f04813e71cc7817851c91b321874cd39fe46b1de`. Se inspeccionó el **working tree**, no solamente el commit. Ya contenía F01, cuadratura de tres apoyos y selección de apoyos de F03, documentación y regresiones sin commit.

La ejecución inicial completa confirmó **328 aprobadas, 24 xfail estrictos**, sin fallos (115,88 s). Se registraron huellas de 109 archivos iniciales versionados/no ignorados para comprobar conservación al finalizar. Se leyeron AGENTS.md, RTK.md, la skill local RTK-Codex, el plan y los consumidores activos de los tres paneles.

Reproducciones ejecutadas antes de editar:

| Texto manual | Resultado anterior | Contrato corregido |
|---|---:|---|
| `1e3` | 13 | Rechazado; texto conservado. |
| `1e-10` | 110 | Rechazado; no se interpreta el exponente manual. |
| `1.000,50` | 1,0005 | Rechazado. |
| `12..5` | 12,5 | Rechazado. |
| `-12` en campo no negativo | +12 | Rechazado; nunca cambia el signo. |
| `12 kg` | 12 | Rechazado. |
| 400 dígitos 9 | infinito | Rechazado por finitud. |
| `12,5` / `12.5` | 12,5 | Ambos siguen representando 12,5. |

La causa era `normalize_decimal_text`: recorría caracteres, conservaba dígitos, el primer separador y un signo condicionado al campo, descartando el resto. Los delegados además sustituían errores por vacío. QDoubleSpinBox podía corregir automáticamente un texto no aceptable al perder foco; leer solamente `value()` ocultaba ese texto y recuperaba el número anterior.

### 18.2 Política aplicada

La gramática manual es `[+-]?(?:[0-9]+(?:[.,][0-9]*)?|[.,][0-9]+)`, aplicada al token completo tras quitar **solo espacios exteriores**. Se comprueban finitud, signo permitido y rango del widget/delegado.

- Un único punto o coma es decimal: `1.000` y `1,000` significan **1**, nunca mil. No se admiten miles.
- Se admiten signo ASCII inicial, `.5`, `12,`, cero y espacios exteriores. El signo menos Unicode U+2212 se rechaza explícitamente; no se elimina.
- Se rechazan exponentes manuales, separadores múltiples/mezclados, espacios interiores, unidades/letras, signos repetidos, no finitos y desbordamiento.
- Vacío e intermedios (`-`, `.`, etc.) permanecen editables, pero no son valores finales. Cero sigue siendo valor, incluso en cargas y momentos con signo.
- Se mantienen los rangos y precisiones existentes. El redondeo de un **número válido** a la precisión del editor sigue vigente. El centinela de altura de alma mínima de `SpinBoxDelegate(blank_is_min=True)` conserva su comportamiento previo: cero se muestra como celda vacía.
- Longitud deshabilitada de cargas no distribuidas, filas de sección vacías y componentes de sección desactivados conservan su carácter opcional. Una celda activa con texto no vacío e inválido no se trata como una fila ausente.
- La ayuda de editores y mensajes explica coma/punto, ausencia de miles/exponentes y rango. No se agregan conversiones de unidades.

### 18.3 Implementación y consumidores

| Archivo / símbolos | Responsabilidad del cambio |
|---|---|
| `ui/number_parsing.py::try_parse_user_float`, `normalize_decimal_text` | Validar token completo y finitud. La normalización de texto válido solamente elimina espacios exteriores y cambia coma por punto; texto inválido queda intacto. `parse_user_float` conserva su excepción en vez de devolver cero. |
| `ui/number_parsing.py::numeric_text` | Representar números internos/JSON como decimal sin exponente mediante Decimal(str(valor)); las cadenas no se reparan. |
| `ui/numeric_delegate.py::NullableFloatDelegate`, `SpinBoxDelegate` | Retener el borrador inválido en la celda, con marca/ayuda, y no convertirlo en número ni vacío. `read_numeric_cell` comprueba también el rango del delegado al leer la tabla, incluida la carga programática. |
| `ui/numeric_delegate.py::FlexibleDoubleSpinBox` | `input_value()` lee el texto actual y valida el rango. Foco, Enter, interpretación e incremento no sustituyen el texto inválido por el valor anterior. Los sufijos/prefijos configurados por Qt son decoración del widget; no autorizan unidades arbitrarias pegadas. |
| `ui/main_window.py::_validate_required_inputs`, `_build_loads_from_table`, `parse_inputs`, `_solve_for_tab` | Bloquear entradas inválidas antes del solver, indicar campo/fila y limpiar resultado anterior. La vista de entradas tampoco calcula V/M con una lista parcial que haya omitido cargas inválidas. Edición manual de spins invalida el cache aunque no emita valueChanged. |
| `ui/reactions_tab.py::_validate_geometry`, `_build_loads`, `recompute_now` | Validar texto de controles activos, capacidades y tabla antes de reacciones/búsqueda; interpretar textos válidos antes de leer value(). Se reutiliza la ruta de errores existente para retirar estado y resultados. |
| `ui/section_check_panel.py::numeric_input_errors`, `_recompute_all_rows`, `build_inertia_profile_mm4` | Identificar campo/celda activos inválidos; mostrar ERR ENTRADA y retirar verificación/perfil en lugar de utilizar el valor previo o interpolar ignorando la estación inválida. No cambia el algoritmo de I(x). |
| Lectores/importadores UI y adaptadores numéricos del informe | Usar `numeric_text` para números internos sin alterar el esquema de estudio ni rediseñar exportación. |

Todos los nombres de la tabla anterior están bajo `src/semi_beam/`. Las modificaciones de exportación se limitan a sus adaptadores del parser compartido para conservar números internos; no corrigen F05/F06 ni sus reglas de gráficos o etiquetas.

Los editores de tabla admiten conservar un **borrador textual inválido** en el modelo Qt para permitir su corrección: conservar texto no equivale a aceptar su valor numérico. Ningún lector activo lo convierte en carga. QDoubleSpinBox mantiene internamente el último valor válido por su contrato Qt; los puntos de entrada de cálculo validan el texto actual con `input_value()` antes de consumirlo. Los nuevos consumidores de ese widget deben respetar esta distinción.

### 18.4 Serialización y compatibilidad

No se modificó `services/study_storage.py`, la versión ni las claves de `.sbeam`. Un número JSON como `1e-10` se decodifica como float y se presenta en la tabla como `0.0000000001`, conservando su valor. El texto manual `"1e-10"` sigue siendo inválido: no se confunde un número JSON con una cadena escrita por el usuario.

Las pruebas guardan/cargan con el servicio real en un directorio temporal externo, comprueban igualdad del payload y estabilidad del estado UI después de recargar. También comprueban números pequeños en Reacciones. Se conservan las pruebas existentes de estudios, configuraciones y signos. No se promete reconstruir la intención de cadenas históricas ambiguas ni se migra su contenido.

### 18.5 Pruebas y evidencias

- `tests/test_reliability_stage1_numbers.py`: se retiraron las 17 marcas F09 después de comprobar el rechazo. Se precisó que la notación científica y U+2212 se rechazan; ya no queda la alternativa “aceptar correctamente o rechazar”.
- `tests/test_reliability_stage1_ui.py`: se retiró exclusivamente el xfail F09 del delegado. Ahora exige conservar `1e3` como texto inválido y rechazar la fila; mantiene los xfail de otros hallazgos.
- `tests/test_numeric_input_normalization.py`: se actualizaron cinco pruebas que exigían limpieza destructiva. Los mismos ejemplos se conservan como pruebas de preservación/rechazo, no se eliminaron. Las pruebas de coma decimal y consumidores válidos permanecen.
- `tests/test_numeric_input_contract.py`: **54 casos nuevos** parametrizados/integrales: gramática, rangos, dos tipos de delegado, portapapeles Qt real, signo, cero/vacío/opcionales, foco real hacia botón, Enter/pasos, sufijos Qt, bloqueo del solver, invalidación del resultado anterior, sección y estudios.
- La referencia para los números es el valor decimal literal, independiente del parser. Los controles de bloqueo interceptan la entrada al solver, no fabrican resultados mecánicos.
- La comparación antes/después captura geometría, cargas y 31 muestras V/M por caso en las **62 rutas** de la matriz existente. Huella inicial: `cb2e0d12310d9067b0243cc12ea504de0833b1ce8599b54ddeaad6890db34dce`.

Validaciones ejecutadas hasta la revisión final:

| Validación | Resultado |
|---|---|
| Suite inicial | 328 aprobadas, 24 xfail estrictos; 115,88 s. |
| Primera focalizada tras cambiar parser | 22 aprobadas y 22 fallos: 17 XPASS estrictos F09 esperados y cinco expectativas históricas destructivas; se revisaron contra la política explícita, no se ocultaron mediante tolerancias. |
| Primera ejecución de tests nuevos | 93 aprobadas y dos fallos en el test de bloqueo: el espía nombraba un método inexistente. Se corrigió el test para interceptar `_solve_final_equilibrium_with_axis_lift`, la ruta real inspeccionada. |
| Focalizada tras actualizar contrato | 95 aprobadas; 6,81 s. |
| Primera general | 395 aprobadas, 6 xfail, un fallo: mensaje de rango del offset direccional. Se restauró el intervalo explícito sin relajar la validación ni modificar ese test. Huella mecánica idéntica a la inicial. |
| Focalizada final ampliada | 100 aprobadas; 7,11 s; incluye el test existente del offset. |
| General final | **400 aprobadas, 6 xfail estrictos, cero fallos**, 189,63 s; sin skips ni XPASS inesperados. Misma huella mecánica en las 62 rutas. |
| Diff/conservación final | AST correcto en los nueve archivos Python de esta etapa; status, diff --stat, diff --name-only y diff --check revisados, sin errores de whitespace. **100 de los 109 archivos iniciales idénticos**; los nueve modificados pertenecen a esta etapa. Un test nuevo; el .bak adicional ajeno se dejó intacto. |

El cambio de cantidades es **328 + 18 regresiones recuperadas + 54 casos nuevos = 400 aprobadas**, y **24 − 18 = 6 xfail**. La igualdad de huellas mecánicas comprueba conservación en esa matriz y esas muestras; no extiende la validación a configuraciones no ensayadas.

Se utilizó la .venv existente, RTK y `pytest.main(...)` (equivalente al ejecutor `python -m pytest`) con Qt offscreen, `PYTHONDONTWRITEBYTECODE=1`, `--noconftest -p no:cacheprovider --basetemp <temporal externo> -q --tb=short`. Se omite conftest porque crea `.pytest_tmp` dentro del repositorio; se usa el fixture tmp_path estándar en un directorio externo. MPLCONFIGDIR también apunta al temporal externo. No se instalaron herramientas. La advertencia preexistente de fuentes de Qt no impidió ejecutar las pruebas.

Reproducción focalizada: ejecutar con esos ajustes los tres archivos de números, `test_reliability_stage1_ui.py::test_table_delegate_scientific_paste_is_retained_and_rejected` y `test_study_storage.py::test_directional_offset_is_entered_from_second_axis_and_validated`. La suite general usa las mismas opciones sin filtrar archivos.

### 18.6 Alcance y pendientes

**F09 corregido para las entradas manuales activas inspeccionadas**, con conservación de texto inválido, bloqueo y diagnóstico. No se cambiaron fórmulas, unidades, acciones, apoyos, q, búsqueda, materiales, precurvatura o modelos de EI/suspensión. Las regresiones de F01, cuadratura y selección de apoyos siguen dentro de la suite.

Los **seis xfail restantes** son dos de EI variable/F03 y cuatro de exportación (uno F05, tres F06). Son fallos conocidos, no validaciones satisfactorias. F07 y las decisiones físicas pendientes tampoco quedan resueltos por esta etapa.

Los números válidos conservan precisión y redondeos anteriores; este trabajo no introduce aritmética decimal en el motor. La cobertura Qt se ejecutó offscreen, no constituye una prueba manual de todas las plataformas/idiomas/IME. No se declara confiabilidad general a partir del resultado de pytest.

Archivos de esta intervención: los cinco módulos UI listados en §18.3, los cuatro archivos de tests de §18.5 y este plan. De ellos, únicamente `tests/test_numeric_input_contract.py` es nuevo en esta intervención. La auditoría original, los cambios mecánicos previos y los demás archivos ajenos se conservaron. Se detectó durante el trabajo el archivo no versionado `Esquema cuerpo libre, M, Q 15500.bak`, que no fue creado ni modificado por las acciones de esta intervención y se dejó intacto, al igual que `Calculeitor - 1.exe`.

No se hicieron commit, push, merge ni rebase.


## 19. F05/F06 — memoria de cálculo desde un estado validado

Intervención del **16 de noviembre de 2026**, limitada a preparación de la exportación, textos del DOCX, pruebas y este plan. Reemplaza el estado pendiente de F05/F06 en las secciones anteriores y conserva las reproducciones históricas. La auditoría original no se modifica. **No resuelve los pendientes físicos de F03 ni certifica la seguridad estructural del programa.**

### 19.1 Versión y reproducción previa

Rama `main`, HEAD `f04813e71cc7817851c91b321874cd39fe46b1de`, con las correcciones locales anteriores de F01, cuadratura, selección de apoyos de F03 y F09. Se leyeron AGENTS.md, RTK.md, la skill local RTK-Codex, este plan y las rutas activas de exportación. Se registraron huellas de **111 archivos** iniciales versionados/no ignorados, incluidos el ejecutable y el backup ajenos. No se interpretó el commit como identificación suficiente del código ejecutado.

La suite inicial confirmó **400 aprobadas, 6 xfail estrictos, cero fallos**, en 183,50 s. Los seis xfail eran efectivamente dos de EI variable/F03, uno de F05 y tres de F06. Las pruebas mecánicas y la matriz de 62 rutas se ejecutaron antes de editar.

Reproducciones ejecutadas con `--runxfail`, antes de corregir:

| Caso | Resultado anterior | Esperado y comprobación posterior |
|---|---|---|
| Resolver y editar P de 5000 a 8000 kg, modo equivalente | La figura exportada daba M(3000)=0 aunque se recalculaban q y x_t. | M(3000)=13.950.000 kg·mm, por equilibrio y corte izquierdo independientes. Figura, carga de 8000 kg y q=1,9 kg/mm corresponden a la misma solución. |
| Resolver y cambiar a cargas reales | Figura M(3000)=0 con resultados nuevos del modo real. | M(3000)=5.000.000 kg·mm para la geometría elegida; no se informa una q automática inexistente. |
| Cambiar altura del alma de 450 a 300 mm y exportar sin esperar | Deformada anterior: diferencia máxima 13,86775642 mm contra la integración independiente; 599/600 puntos discrepantes. | La figura usa la sección de 300 mm y cumple la tolerancia original de 0,02 mm de esa referencia. |
| DOCX en cargas reales, capacidad Rt=15800 kg | “Peso 1º eje completo: 15800 kg” y “Carga distribuida resuelta q: 0 kg/mm”. | Capacidad admisible Rt=15800 kg; reacción calculada por separado; q automática “No aplicada en este modo”. |
| Exportar desde Cálculo y verificación, dos y tres apoyos | Ambas rutas abortaban con NameError en un bloque copiado que utilizaba `case/res/lift_load` inexistentes en esa función. | Ambas exportan su solución actual con sus apoyos activos. Se eliminó exclusivamente ese bloque incorrecto de exportación. |

La primera reproducción de las regresiones existentes dio **4 fallos y 1 aprobación**: el control con redibujado de sección ya asentado pasaba. La prueba nueva de Cálculo y verificación reprodujo otros **dos fallos por NameError**. F06 queda así confirmado mediante ejecución, no por inferencia de la auditoría.

Durante las pruebas de edición pendiente se reprodujo otro mecanismo de estado anterior: al confirmar un editor de tabla, las notificaciones de metadatos del delegado podían restituir su texto anterior antes de escribir el número nuevo. La solución se limita al flujo de exportación: confirmar sin notificaciones intermedias, cerrar el editor y notificar el dato final. El botón conserva navegación por teclado y no toma foco por clic antes de esta confirmación. Se comprobaron llamada directa y clic Qt real, tanto con 8000 como con el texto inválido 1e3. No se cambió el parser ni el contrato de F09; la edición ordinaria fuera de este flujo no fue corregida en esta etapa.

### 19.2 Causa raíz y solución acotada

**F05:** el generador presentaba valores de entrada Rd/Rt como pesos de ejes y usaba un q numérico igual a cero para dos conceptos distintos: carga equivalente resuelta y ausencia de esa carga automática.

**F06:** las funciones de exportación recalculaban cargas y cifras, pero tomaban imágenes de `self.ax_*`, referencias de deformación del estado vivo y resultados de sección sujetos a eventos diferidos. Además, continuaban leyendo controles después de abrir diálogos y modificaban los proveedores del panel visible. No existía una frontera coherente entre entradas del estudio y material exportado.

El flujo vigente es:

1. Confirmar la edición de tabla pendiente y ejecutar las validaciones F09 de geometría, cargas y sección. Un error identifica campo/fila y detiene la exportación antes de solicitar el destino.
2. Capturar entradas, configuración, modo, parámetros y materiales de sección **antes del primer diálogo**. Se crea un panel de sección privado usando sus contratos existentes, sin reutilizar resultados ni proveedores anteriores. Se conservan ceros legítimos y el texto preciso de geometría; el default de persistencia para longitud de chapón cero no se aplica a esta copia de cálculo.
3. Resolver mediante las rutas existentes. En unidades se reutilizan los solvers y el tratamiento de levante vigentes; en Cálculo y verificación se llama a `recompute_now` y se captura su resultado. No hay un motor exclusivo de exportación.
4. Construir un `SessionCache` transitorio con las cargas resueltas, geometría, vínculos activos y las dos referencias de integración. Rp2 permanece carga; el direccional levantado no aparece como vínculo. No se consultan los apoyos del cache anterior de la pestaña.
5. Crear V/M desde esa solución y calcular la deformada con la copia de sección. Los renderizadores existentes reciben explícitamente esos objetos y dibujan sobre figuras privadas Agg. No se capturan ejes visibles ni se espera a timers o a `processEvents` para asegurar consistencia.
6. Asignar M y V numéricos de ese mismo diagrama al panel privado y calcular sus verificaciones. La deformada de las figuras, la tabla y el resumen procede del mismo resultado. Se quitaron adaptadores redundantes de resultados numéricos que volvían a leer cadenas formateadas para extras del informe; los textos de presentación siguen usando el formato existente.
7. Construir tablas y documento con los datos capturados. Los diálogos pueden editar metadatos de cabecera, pero un cambio posterior de cargas, sección, modo o pestaña no altera la instantánea en curso. La exportación repetida sin cambios conserva la semántica.
8. Escribir un DOCX temporal junto al destino y publicarlo mediante reemplazo solo después de completar la escritura. Ante un fallo, se elimina el temporal y se conserva el documento anterior. El mensaje de éxito ocurre después de finalizar el servicio.

No se persiste una nueva estructura ni se cambia el esquema `.sbeam`. Los tres campos adicionales de `MemoriaCaso` y el q opcional pertenecen únicamente al contrato interno del generador DOCX.

| Archivo / símbolos | Cambio de esta etapa |
|---|---|
| `ui/main_window.py::_finish_export_edits`, botón de memoria | Confirmación de la celda antes de capturar entradas; diagnóstico ante una edición sin foco identificable. |
| `ui/main_window.py::_snapshot_section_for_export` | Copia privada de parámetros y materiales, sin timers ni proveedores del panel original. |
| `ui/main_window.py::_save_memoria_diagrams`, `_save_axis_snapshot` | Renderizadores existentes con datos explícitos; cada imagen se guarda desde su propia figura. La exportación separada de gráficos visibles conserva su comportamiento. |
| `ui/main_window.py::_export_memoria_docx`, `_export_reactions_memoria_docx` | Resolver, capturar apoyos y preparar datos coherentes; sin capturas del canvas ni lecturas tardías de controles del estudio. |
| `services/memoria_calculo_docx.py::MemoriaCaso`, `MemoriaResultados`, `_add_case_summary` | Modo, capacidades, reacciones impuestas y q opcional con semántica explícita. |
| `services/memoria_calculo_docx.py::_add_row_memory`, `_add_verification_memory`, `_add_global_images`, `_add_deflection_section` | Estado no evaluado cuando faltan datos y distinción entre deformada total, deformación elástica y precurvatura. |
| `services/memoria_calculo_docx.py::export_memoria_docx` | Publicación del DOCX completo y conservación del archivo previo si falla la escritura. |

Las rutas de la tabla son relativas a `src/semi_beam/`. El método de compatibilidad `SectionCheckPanel.export_verification_report` no es una acción conectada de la ventana principal; continúa usando su contrato de sección y los tests existentes. No se modificaron archivos históricos como `main_window copy.py`.

### 19.3 Semántica del DOCX

- **Cargas reales:** los límites de entrada se muestran como capacidades admisibles. Los apoyos informan las reacciones calculadas. q automática es `None` en el contrato de exportación y se presenta como no aplicada; no equivale a borrar las distribuidas manuales.
- **Modo equivalente:** se muestran las reacciones impuestas para obtener q y x_t. Si hay levante, esa entrada geométrica queda separada de las reacciones finales recalculadas con los vínculos que permanecen activos.
- **Cálculo y verificación:** capacidades y reacciones calculadas separadas, sin q automática. Se mantiene el modo de dos o tres apoyos del estudio.
- **Bitren:** Rp2 aparece como carga transferida descendente, con posición y magnitud; no como apoyo, capacidad independiente o cálculo acoplado de dos unidades.
- **Pesos/tara:** no se inventan masas a partir de capacidades. Se retiran las dos filas de “Peso de eje” que no tenían un dato físico correspondiente.
- **Verificaciones incompletas:** sin secciones utilizables se indica “no evaluada”; sin posición/solicitación de una sección se indica que su flexión no fue evaluada. La ausencia de deformada conserva su mensaje explícito. ERR CHAPÓN/ERR MAT y demás estados existentes siguen vigentes; no se sustituyen por “Cumple”.
- **Deformación:** la figura y el mínimo informado corresponden a desplazamiento elástico más precurvatura; no se cambian sus fórmulas ni se fuerza compatibilidad adicional. Los esquemas de estabilidad se rotulan como no evaluados: no son una verificación nueva.

Se conserva la estructura general del documento: resumen, figuras, teoría, memoria por sección, grilla y tablas. Las unidades del motor y de los renderizadores no cambian.

### 19.4 Pruebas, referencias y límites de la evidencia

Se retiraron únicamente los cuatro xfail de F05/F06 en `tests/test_reliability_stage1_ui.py`. La precondición del test F05 que exigía un campo erróneo llamado `peso_eje1_kg` se reemplazó por la comprobación de la **misma entrada 15800 kg como capacidad**, ausencia de ese alias de peso y etiquetas correctas del DOCX. No se relajaron tolerancias ni expectativas mecánicas.

`tests/test_export_state_consistency.py` agrega **23 casos** que ejercitan el servicio real y abren el DOCX resultante. Cubren:

| Grupo | Evidencia |
|---|---|
| Exportación desde entradas, modos equivalente/real | Datos numéricos de los renderizadores FBD/V/M/deformada y de las verificaciones; valores y rótulos en tablas; medios y títulos presentes en el DOCX. |
| Eventos durante destino/cabecera | Cambios posteriores de carga, modo, capacidad, sección y pestaña no contaminan el documento capturado. |
| Pestaña activa | Acoplado con estudio distinto del semirremolque anteriormente resuelto; Cálculo y verificación de dos y tres apoyos tras editar la carga. |
| Rp2 y levante | Apoyos de la nueva solución, transmisión de carga Rp2 y exclusión del direccional levantado; conserva F03 parcial. |
| Edición pendiente e inválidos | Llamada directa y clic real; inválidos en carga, sección, geometría y Reacciones; no se llega al selector de destino ni al servicio con datos inválidos. |
| Repetición/cambio de carga | Igualdad semántica de datos, párrafos y tablas sin exigir igualdad binaria del DOCX; luego cambio de figura y momento comprobado numéricamente, no solo por hashes. |
| Información opcional | Sección sin altura o posición, ausencia de deformada, doble alma con precisión conservada y chapón de longitud cero que sigue sin ser verificable. |
| Error de escritura | Simulación de ZIP parcial: excepción visible, archivo previo intacto y ausencia de temporal sobrante. |

Las referencias mecánicas independientes de las pruebas históricas se conservan. Para el ejemplo equivalente de dos apoyos:

\[
q=\frac{15000+15800-P}{12000},\qquad
x_t=\frac{q\,12000^2/2+P\,3000-15000\,1500}{15800},\qquad
M(3000)=15000(3000-1500)-q\,3000^2/2.
\]

Fuerzas en kg según el contrato vigente, longitudes en mm y M en kg·mm; no se introdujo una conversión de masa a fuerza. La referencia real es el equilibrio de dos apoyos condicionado a la geometría elegida, no una validación de la optimalidad de la búsqueda. La deformada se contrasta con doble integración analítica de Macaulay y la inercia de doble T obtenida por rectángulo exterior menos huecos; permanece la tolerancia original de 0,02 mm por discretización. Para curvas M muestreadas se conserva `rtol=2e-3, atol=10 kg·mm`; para valores analíticos sin interpolación, `rtol=1e-12` y tolerancias absolutas de escala explícitas en los tests.

Los espías de renderizadores y proveedores comprueban **identidad y coherencia de datos**, no constituyen una segunda referencia independiente del motor. Complementan las referencias analíticas, la inspección del paquete DOCX y la conservación mecánica en 62 rutas.

### 19.5 Validaciones y revisión final

Se utilizó la .venv existente, Qt offscreen, RTK y `pytest.main(...)`, equivalente a `python -m pytest`. Opciones: `--noconftest -p no:cacheprovider --basetemp <temporal externo> -q --tb=short`, con `PYTHONDONTWRITEBYTECODE=1` y MPLCONFIGDIR externo. Se omite conftest porque crea un cache de tests dentro del repositorio. Todos los DOCX y figuras de prueba se generaron en temporales externos; no se instalaron herramientas.

La focalizada combina `test_export_state_consistency.py`, `test_memoria_docx.py` y `test_reliability_stage1_ui.py -k 'not all_unit_routes'`. Resultado final: **45 aprobadas**, sin fallos, 67,06 s. En iteraciones anteriores se investigaron el problema de confirmación del editor y tres errores de preparación/aserción de los tests nuevos (constructor incompleto, magnitud distribuida de UI que es total y no intensidad, formato decimal de texto descriptivo). Se corrigieron contra los contratos inspeccionados, no contra resultados esperados alterados.

Se generaron y reabrieron DOCX representativos equivalente/real, con nueve figuras cada uno. Se revisaron visualmente las cuatro figuras mecánicas extraídas de cada documento: cargas/reacciones, V, M y deformada total. Word pudo abrir el documento equivalente y contar ocho páginas/nueve figuras, pero su conversión automatizada a PDF quedó bloqueada y se interrumpió; el segundo intento de acceder a páginas ocultas por COM devolvió “El elemento del conjunto solicitado no existe”. **No se completó una revisión visual de la paginación íntegra en Word/PDF.** Las comprobaciones automáticas de párrafos, tablas, imágenes y relaciones del DOCX sí se ejecutaron. La advertencia preexistente del directorio de fuentes Qt no impidió las pruebas.

Los documentos representativos permanecen en `%TEMP%/semi_beam_docx_visual_xptsokdt`, fuera del repositorio. La revisión automática rechazó la limpieza recursiva de esa carpeta con el mensaje “blocked by policy”; no se intentó eludir ese rechazo. Los temporales administrados por las ejecuciones normales de pytest se limpiaron al finalizar sus contextos.

La primera general dio **426 aprobadas, 2 xfail y 1 fallo** (229,61 s): `test_material_change_recomputes_section_without_redrawing_main_canvas` esperaba una señal de timer y obtuvo cero. Se investigó sin aumentar su espera de 180 ms ni modificar el temporizador productivo. Pasaba aislada y fallaba después del bloque nuevo de exportación. La instrumentación mostró ventanas y paneles privados pendientes de `DeferredDelete` al terminar los fixtures; `processEvents()` por sí solo no los destruía sin un bucle `QApplication.exec()`. La siguiente espera de 180 ms consumía 546,79 ms y no llegaba a registrar la señal esperada.

Se corrigió únicamente la limpieza del fixture compartido mediante `QCoreApplication.sendPostedEvents(..., DeferredDelete)` después de programar la destrucción. La misma secuencia dio **24 aprobadas** (43,86 s), sin ventanas/paneles exportados pendientes al finalizar, y esperas observadas de 184,75 y 190,24 ms. Esto es aislamiento de pruebas, no sincronización de la exportación productiva. Una repetición general iniciada durante el diagnóstico se interrumpió para investigar la reproducción dependiente del orden; no se cuenta como validación completa.

Validación final:

| Comprobación | Resultado |
|---|---|
| Suite general final | **427 aprobadas, 2 xfail estrictos, cero fallos**, 217,48 s; sin skips ni XPASS inesperados. |
| Conservación mecánica | Las 62 rutas conservan geometría, acciones y las 31 muestras V/M por caso. Huella SHA-256 antes/después: `cb2e0d12310d9067b0243cc12ea504de0833b1ce8599b54ddeaad6890db34dce`. |
| Sintaxis y whitespace | AST válido en los cuatro archivos Python de la etapa; sin espacios finales en tests ni documentación. `git diff --check` sin errores. |
| Git | Rama/HEAD sin cambios. Revisados `git status`, `git diff --stat` y `git diff --name-only`; el diff global sigue incluyendo modificaciones anteriores preservadas. |
| Conservación de archivos | **107 de los 111 archivos iniciales idénticos**, cuatro modificados por esta etapa y un test nuevo; ninguno eliminado. Auditorías, AGENTS.md, motor, parser F09, persistencia, ejecutable y backup ajenos conservan sus huellas iniciales. |

La cantidad final se explica por **400 + 4 regresiones recuperadas + 23 casos nuevos = 427 aprobadas** y **6 − 4 = 2 xfail**. Los dos xfail restantes son fallos conocidos, no validaciones satisfactorias. La igualdad de huellas mecánicas se limita a la matriz y muestras ensayadas; no prueba confiabilidad general.

### 19.6 Alcance y pendientes

F05 y F06 se corrigen en las rutas activas de memoria de la ventana principal y en su generador común. La consistencia se refiere al estudio capturado al iniciar la exportación; una edición posterior durante un diálogo pertenece a otro estado, no al documento que ya está en curso.

Permanecen los dos xfail estrictos de F03: reacciones hiperestáticas con EI constante frente a deformación con I(x) variable, y compatibilidad del apoyo intermedio en esa combinación. No se modifican suspensión, contacto/tracción, precurvatura, búsqueda ni el alcance de verificación longitudinal. F07 y los demás pendientes del plan continúan abiertos. Las imágenes siguen representando las convenciones y limitaciones de los renderizadores existentes.

Archivos de esta etapa: `src/semi_beam/ui/main_window.py`, `src/semi_beam/services/memoria_calculo_docx.py`, `tests/test_reliability_stage1_ui.py`, el nuevo `tests/test_export_state_consistency.py` y este plan. No se alteraron auditorías históricas, fórmulas, persistencia, dependencias ni configuración. No se hicieron commit, push, merge ni rebase.

## 20. Propuesta verificable para F03 pendiente: coherencia con EI(x)

### 20.1 Alcance, versión y reproducción actual

**Inspección y propuesta, no implementación productiva.** Fecha: 2026-11-16; rama `main`; HEAD `f04813e71cc7817851c91b321874cd39fe46b1de`. El estado ejecutado incluye cambios locales sin commit: signos F01, cuadratura constante, apoyos activos, entradas F09 y memoria F05/F06. El commit por sí solo no identifica este estado. Se registraron huellas SHA-256 de los **112 archivos iniciales versionados/no ignorados** para contrastarlas al cierre.

Cambios previos preservados:

- Versionados: `AGENTS.md`, `docs/modelo_estructural.md`, `domain/loads.py`, `engine/diagrams.py`, `engine/reactions.py`, `services/memoria_calculo_docx.py`, `ui/main_window.py`, `ui/number_parsing.py`, `ui/numeric_delegate.py`, `ui/reactions_tab.py`, `ui/section_check_panel.py` y `tests/test_numeric_input_normalization.py`. Las rutas de módulos son relativas a `src/semi_beam/`.
- No versionados: las dos auditorías, este plan, los tres tests de etapa 1, `test_active_deflection_supports.py`, `test_export_state_consistency.py`, `test_numeric_input_contract.py`, `test_point_moment_consistency.py`, `test_three_support_quadrature.py`, el ejecutable ajeno `Calculeitor - 1.exe` y el backup `Esquema cuerpo libre, M, Q 15500.bak`.
- Se preservó la carpeta temporal indicada en §19.5; no se intentó limpiarla. No se ejecutó el EXE ni se modificaron caches existentes.

Se aplicaron AGENTS.md, RTK global y skill local RTK-Codex. La alerta histórica CodeBurn se atendió explicitando el alcance antes de editar; no se alteró configuración. **C**: leído en código; **E**: ejecutado; **P**: propuesta/pendiente; **I**: inferencia expresamente indicada.

Huellas del estado local inspeccionado, iguales al cierre (rutas relativas a `src/semi_beam/`, salvo tests):

| Archivo | SHA-256 |
|---|---|
| `engine/reactions.py` | `d6a895dbeddc49f1e54304dbf88e989b1b98b361775ba3a698d479c4baca7c8c` |
| `engine/deflection.py` | `4ea96349d15d4f9521c610ec8410898c085604104ad42a9c64f96b93be1a1986` |
| `ui/section_check_panel.py` | `3ed1be45f7826160bda1970e32ce23bd4d17e5df69b4f69dadc4b81d0d01e13c` |
| `ui/main_window.py` | `efbfb4a43c73264139b0a57090cfeb14982567b97d6a5cc70456d7d7167c9abc` |
| `tests/test_reliability_stage1_mechanics.py` | `1b6f9144225df467f91d4dbad3d9946260cbfa7a2358d7737fcd02347461f1a4` |

La suite inicial confirmó **427 aprobadas y 2 xfail estrictos**, cero fallos, 230,79 s. Con `--runxfail`, ambos casos siguientes fallaron en sus aserciones mecánicas, sin fallos de preparación:

| Regresión existente | Actual E | Referencia independiente | Estado |
|---|---|---|---|
| `test_three_support_variable_ei_reactions_match_independent_reference` | R=(22,5; 75; 22,5) kgf | Hermite 64 elementos: (22,1913361154; 75,6173277690; 22,1913361155) kgf | Reproducido; xfail conservado. |
| `test_three_support_variable_ei_elastic_compatibility` | v_elástica(600)=−0,000440385731151 mm, malla de 1201 puntos | Cero en apoyo rígido sin asiento; tolerancia original 10⁻⁷ mm | Reproducido; xfail conservado. |

Ambas están en `tests/test_reliability_stage1_mechanics.py:155,162`. Datos: L=1200 mm, apoyos 0/600/1200, q descendente=0,1 kgf/mm, E=21000 kgf/mm², I(x)=10⁶(1+3x/1200) mm⁴. Los residuos globales actuales son **0 kgf y 0 kgf·mm**: el equilibrio no demuestra compatibilidad. El error central de reacción respecto de Hermite es 0,617327769 kgf. La referencia analítica nueva da 75,6173280697 kgf y confirma el límite del oráculo (§20.6).

La diferencia respecto de los números históricos de §4.3 corresponde a la cuadratura constante ya corregida: hoy el control constante da exactamente (22,5;75;22,5), dentro del redondeo flotante. No se atribuye esa mejora a EI variable.

### 20.2 Familias mecánicas y contratos efectivos

Se distingue **número de ejes físicos** de **número de vínculos verticales del modelo**. Acoplado mantiene dos vínculos aun en sus opciones de cuatro ejes. Bitren mantiene perno delantero y tándem; Rp2 es una carga. Solo las opciones de semirremolque con direccional activo incorporan el tercer vínculo en UnitTab. Evidencia C: `ui/main_window.py:620,625,926,2450,2526`; `ui/reactions_tab.py:1017,1070,1090`.

| Familia / acceso | Entradas e incógnitas | Equilibrio, compatibilidad y significado de datos | Consecuencia para EI(x) |
|---|---|---|---|
| Dos apoyos, reacciones calculadas | L, cargas puntuales/distribuidas/pares y posiciones A,B fijas; incógnitas RA,RB. Cálculo y verificación modo 2; candidato de cargas reales sin direccional. | ΣF=0 y ΣM=0 determinan las dos reacciones. Dos ceros de desplazamiento fijan las constantes de integración, sin redundante. Las capacidades son límites posteriores, no cargas. | Con EI finito positivo y geometría fija, cambiar EI cambia v/θ, no R/V/M. Equilibrio y los dos vínculos son compatibles dentro del modelo bilateral; no acredita contacto. |
| Tres apoyos, reacciones calculadas | L, cargas y xk<xd<xt; incógnitas Rk,Rd,Rt. Cálculo y verificación modo 3; semirremolque real con direccional sin levante. | Dos ecuaciones de equilibrio y una de compatibilidad. Hoy la tercera se obtiene con EI constante. Capacidades son límites. | Usar esas R con otra forma de EI puede dejar v(xd)≠0. F03 reproducido. E uniforme y escala global de I se cancelan en R; la variación relativa longitudinal no se cancela. |
| Equivalente, dos vínculos | Reacciones delanteras/tándem prescritas, cargas conocidas, tramo de q y geometría del perno; incógnitas q y xt. Rp2, si existe, es carga conocida. | Dos ecuaciones de equilibrio determinan q/xt. Las entradas de R son prescripciones, aunque sus defaults provengan de capacidades. Luego esas cargas y posiciones definen una viga isostática. | Puede integrarse con cualquier EI positivo y los dos ceros físicos, para una geometría válida. No se deduce de ello que q sea carga útil admisible o que haya contacto. |
| Equivalente, tres vínculos | Rk,Rd,Rt prescritas y offset conocido; incógnitas q,xt; xd=xt−offset. | Solo equilibrio; **ninguna ecuación de compatibilidad** en `solve_equilibrium`. | Puede ser incompatible incluso con EI constante. Agregar EI al solver de reacciones calculadas no resuelve esta ruta. No imponer tres ceros conservando todas las prescripciones. Opciones §20.5. |
| Búsqueda de unidades en cargas reales | Cargas/capacidades/configuración; se explora xt y se deduce xd. Por candidato se calculan R; se elige menor uso máximo, desempate por posición centrada. | Cada candidato debe cumplir su modelo mecánico antes de comparar límites. Actualmente `abs(R)/capacidad`; sin condición de contacto. | Con tres apoyos, EI puede cambiar R, clasificación y candidato elegido. Con dos, no debe cambiar nada mecánico por editar solo sección. No se propone cambiar la regla de búsqueda. |
| Búsqueda en Cálculo y verificación | Posiciones de cargas y, en modo 3, xt/offset dentro de rangos; R calculadas por candidato. | `_evaluate_config` usa los mismos solvers; margen `(C−R)/C`. Búsqueda por coordenadas, pasos 50/10 mm; no certificado global. | El mismo perfil inmutable debe llegar a cada candidato de tres apoyos. La revisión de geometría/cargas varía por candidato; el perfil no debe leer widgets desde el worker. F07/F15 separados. |
| Levante | Añade carga automática descendente: direccional 1300 kg; primer eje 1200 kg, posiciones según configuración. | Equivalente conserva q y xt obtenidos antes del levante y recalcula RA/RB. Reales evalúa el levante dentro del barrido; xt puede cambiar. Con direccional levantado, se elimina Rd y quedan dos vínculos; levantar primer eje no crea otro vínculo ni elimina automáticamente el apoyo delantero/tándem. | La solución final de estas ramas es de dos apoyos y no requiere compatibilidad redundante. Conservar conjunto activo, incluso reacciones cero, sin usar signo de R para inferir vínculos. No redefinir el modelo de levante. |
| Bitren con Rp2 | Rp2 descendente en Lc+x_rel; perno delantero/tándem activos. Largo mostrado xt+2070 mm; cargas y posición del tándem dependen del modo. | Rp2 entra en sumas y V/M, no en los ceros de v; no hay resolución acoplada de segunda unidad. | Caso isostático de dos vínculos, posiblemente con voladizo. La geometría del dominio y extrapolación de sección deben capturarse con la solución. No sumar Rp2 como tercer apoyo. |

Rutas activas C: `engine/reactions.py:193,228`; `engine/equilibrium.py:76,131,144`; `ui/main_window.py:1777,1935,1991,2037`; `engine/optimizer_loads.py:25,98,154,197`. La función `_solve_real_loads_equilibrium_legacy_unused` no representa la búsqueda activa.

Cobertura de familias: los 62 casos de `test_all_unit_routes_select_solver_and_balance` recorren las cuatro configuraciones de Acoplado, seis de Semirremolque Escalado, seis de Estándar y una de Bitren, ambos modos y los estados de levante habilitados. Verifican selección de rama y equilibrio, **no compatibilidad EI variable ni validez física de suspensión**. `test_active_deflection_supports.py` cubre apoyos activos, cero de reacción, Rp2, cambio de modo/levante y Cálculo y verificación 2/3. Los tests nuevos de §20.6 son referencias de algoritmo sin UI. La integración futura de EI en esas 62 rutas sigue pendiente.

### 20.3 Reconstrucción de rigidez y extracción mínima

**E actual (C).** `UnitTab.deflection_params` (`ui/main_window.py:1142`) y `SemiTrailerReactionsTab.deflection_params` (`ui/reactions_tab.py:448`) devuelven **2,1·10⁴**, rotulado kg/mm². `Material` (`materials/material_db.py:11`) contiene admisibles/rangos, no módulo E. Cambiar el material seleccionado modifica tensiones admisibles, no E ni I (`section_check_panel.py:1589`). La propuesta conserva ese valor y la convención de fuerzas del proyecto; no deduce E desde resistencia, no mezcla kg de masa con kgf ni aplica g.

**I actual (C).** `SectionCheckPanel.build_inertia_profile_mm4`, `ui/section_check_panel.py:2367`:

1. Si hay errores numéricos F09 devuelve `None`. Recorre las ocho estaciones; omite filas sin x/h, con h≤0, o cuya construcción/propiedades lance excepción. Una estación repetida reemplaza a la anterior por clave x: gana la última fila válida. Sin estaciones válidas, no hay perfil.
2. Ordena por x. Interpola linealmente **altura de alma y espesor de alma**, no I. El espesor se interpola en pulgadas y se convierte mediante 25,4 mm/pulgada al construir cada sección. Una sola estación produce geometría constante.
3. Doble alma se activa por el estado de la estación izquierda en `[x_i,x_{i+1})`; exactamente en una estación se usa esa estación (`searchsorted(..., side="right")`). Su separación se interpola únicamente entre dos estaciones activas; en otro caso conserva la de la estación activa aplicable.
4. Fuera del rango de estaciones, altura/espesor se prolongan con el valor extremo más próximo; el estado de doble alma usa el extremo. No es taper extrapolado. El chapón conserva su regla local independiente: activo en `0≤x≤longitud_chapón`, incluido su extremo. Una longitud no positiva no construye chapón; su verificación tiene estado de contexto faltante.
5. `_make_base_section` (`:1177`) usa alas de ancho 5 pulgadas=127 mm, espesores globales de alas y altura libre de alma de la estación. `_make_section` (`:1283`) incorpora doble alma, bastidores laterales, piso, chapón y refuerzo de bastidor según sus flags. Piso/bastidor/refuerzo no tienen cortes longitudinales propios en este contrato; el refuerzo requiere bastidor activo (`:841`). El chapón y las transiciones de doble alma sí pueden generar saltos de I. Los nudos del taper cambian la expresión aunque I sea continuo.
6. `ISection.props_mm` (`sections/i_section.py:32`) obtiene centroide por ΣAy/ΣA e inercia por Σ(bh³/12+A·d²). `CompositeSection.props_mm` (`:165`, **en el mismo archivo**) opera sobre rectángulos de ambas vigas y elementos opcionales; no transforma áreas por módulos E diferentes. Omite rectángulos con b/h no positivos; sin rectángulos válidos vuelve a la sección base.
7. Para doble T simple, I_total=`Ix_mm4*n_beams`, con `n_beams=2` en el panel (`:232`). Para `CompositeSection`, `_calculation_n_beams` (`:1329`) devuelve 1 porque ya incluye ambas vigas. No multiplicar otra vez por dos ni repartir las reacciones globales por dos además de usar I_total. La ley física de colaboración completa de todos los componentes debe declararse como hipótesis, no probarse por esta suma geométrica.

Unidades: x,h,b,t en mm; I en mm⁴; E en kgf/mm² bajo la convención de §4; EI en kgf·mm²; M en kgf·mm; M/EI en mm⁻¹. La tabla resistente usa cm⁴=mm⁴/10⁴, M en kgf·cm=M_kgfmm/10 y fibras en cm; **no** reutilizar esas columnas formateadas para EI. Referencias C: `section_check_panel.py:79,1041`; `main_window.py::UnitTab.set_diag` y `reactions_tab.py::set_diag`.

**Deformación actual (C).** `FBDApp._compute_deflection_result` (`main_window.py:2137`) genera 600 puntos uniformes entre 0 y largo mostrado, evalúa M y pide I en esos mismos puntos. Sin perfil devuelve ausencia de deformada; excepciones de construcción del perfil se convierten en ausencia. No inserta necesariamente apoyos, fronteras de rigidez o pares. `engine/deflection.py:69` integra dos veces por trapecios y resta una recta para v(A)=v(B)=0 mediante interpolación. Los dos apoyos de referencia proceden ahora de la solución, separados de todos los vínculos activos. No hay ecuación adicional para el tercero.

`_coerce_inertia_profile` y el integrador rechazan I≤0, E≤0, longitudes incompatibles y x no creciente. **No contienen una comprobación general `isfinite` de E/I/M**: NaN puede superar comparaciones `<=0`. F09 protege entradas manuales; no equivale a validar una futura API numérica. Las propiedades geométricas simples tampoco constituyen un validador completo de rigidez. Se documenta esta frontera sin modificarla ni abrir otra corrección.

**Reutilización propuesta P.** `ISection`, `SectionRect`, `CompositeSection` ya son independientes de Qt. La obtención/interpolación de estaciones, reglas de activación y construcción geométrica viven en el widget. Extracción mínima futura:

- Capturar solo entradas geométricas sin redondeo, flags, estaciones ordenadas, n_beams y E en un objeto numérico inmutable; no copiar M, etiquetas, FS ni resultados de tabla. Un contrato propuesto `RigidityProfile` expondría `EI(x)`, fronteras, dominio, unidades, hipótesis y diagnóstico. **Ese símbolo no existe ni se agrega en esta etapa.**
- Mover a una función pura la construcción de sección y la interpolación ya existentes, manteniendo fronteras laterales; widget y solver consumen la misma implementación. Reutilizar `props_mm`; no duplicar fórmulas ni pasar callbacks que lean widgets al motor o al worker.
- Antes de usarlo en compatibilidad, exigir valores finitos positivos en todo el dominio evaluado y diagnóstico de estaciones omitidas/duplicadas. Decidir explícitamente si la prolongación actual y omisión de filas incompletas son aceptables para calcular reacciones. No sustituir silenciosamente un perfil inválido por EI constante.
- Se puede preservar un modo de cálculo explícito EI constante para estudios sin sección, con su alcance informado. Incorporar sección como requisito obligatorio en rutas hoy válidas sería un cambio de contrato que requiere decisión previa; no lo implementa esta propuesta.

### 20.4 Formulación propuesta bajo hipótesis explícitas

**Modelo recomendado condicional:** Euler–Bernoulli lineal de pequeñas deformaciones, sección colaborante con EI(x)>0 conocido, tres apoyos verticales **rígidos bilaterales**, sin asientos, giros libres y viga continua sin articulación interna. No representa automáticamente suspensión ni pérdida de contacto. Aplicable primero a la familia de **reacciones calculadas** una vez aprobadas esas hipótesis.

Se conserva F01: x crece hacia la derecha; F y v positivos hacia arriba, par externo C positivo antihorario; momento interno sagante positivo; `dM/dx=V` en tramos regulares y `ΔM=−C`. Un par no crea salto de V. El giro θ=dv/dx y la curvatura elástica cumplen v''=M/EI en la convención del integrador.

Retirar solo el apoyo intermedio B=xd. El sistema primario mantiene A=xk y C=xt y todos los voladizos/cargas. Obtener por equilibrio RA⁰,RC⁰ y M₀(x). Aplicar una **fuerza unitaria ascendente** en B; sus reacciones son:

\[
r_A=-\frac{x_C-x_B}{x_C-x_A},\qquad
r_C=-\frac{x_B-x_A}{x_C-x_A},\qquad
m(x)=\frac{\partial M(x)}{\partial R_B}.
\]

m tiene dimensión de longitud si se normaliza por una unidad de fuerza. Con reacciones/cargas positivas hacia arriba, el diagrama auxiliar resulta negativo entre apoyos para la fuerza ascendente interior. La formulación coincide con la acción unitaria existente en `engine/reactions.py:258`, sin invertir signos para obtener resultados convenientes.

\[
\delta_B^0=\int_{\Omega}\frac{M_0(x)m(x)}{EI(x)}\,dx,\qquad
f_{BB}=\int_{\Omega}\frac{m(x)^2}{EI(x)}\,dx>0,
\]
\[
v_B=\delta_B^0+R_B f_{BB}=0,
\qquad R_B=-\frac{\delta_B^0}{f_{BB}},
\qquad R_A=R_A^0+R_B r_A,\quad R_C=R_C^0+R_B r_C.
\]

Ω es el dominio físico de la viga; δ en mm, f en mm/kgf y R en kgf. Si existen asientos sA,sB,sC, el término derecho sería `sB−[sA+(sC−sA)(xB−xA)/(xC−xA)]`; no se permite asumirlos a partir de la precurvatura. Esa extensión requiere datos y no se implementa.

Recuperar M=M₀+RB·m, las fuerzas puntuales finales y V mediante los diagramas existentes. Integrar **ese M con ese mismo EI** para θ y v_elástica, usando A,C para las dos constantes; comprobar v(B), sin añadir una corrección para anularlo. En una viga continua, v y θ deben ser continuos en fuerzas puntuales, pares y cambios finitos de EI. M puede saltar por un par; M/EI puede saltar por un cambio de rigidez. No imponer M=0 en apoyos interiores con voladizo ni en la cara interior de un extremo con par aplicado.

Actualmente `engine/reactions.py:175,276` integra M₀m y m² **sin 1/EI**. Esto es correcto cuando EI es constante porque el factor común cancela; para un perfil general debe permanecer dentro de ambas integrales. Multiplicar todo EI por λ>0 divide δ y f por λ, conserva R/V/M y divide v_elástica/θ por λ, en ausencia de asientos/deformaciones impuestas. No escala la precurvatura añadida.

**Cuadratura propuesta P:** conservar las evaluaciones interiores y dividir Ω por apoyos, cargas puntuales, pares, extremos de distribuidas, estaciones de geometría, inicio/fin de chapón y cualquier salto de activación. Incorporar fronteras de extrapolación. No atravesar un salto con un intervalo; no usar el valor derecho como extremo izquierdo del tramo anterior. El valor aislado en la frontera tiene medida nula, pero sí importa para muestreo y verificaciones laterales.

Precaución de dominio C/P: `_integration_grid` (`reactions.py:139`) agrega todas las coordenadas de cargas/apoyos sin recortarlas a [0,L], mientras la flecha UI se muestrea en [0,largo mostrado]. El contrato ya admite ciertas acciones exteriores; la auditoría lo trata también en F13. Las referencias nuevas tienen todas sus acciones dentro del dominio. Para trasladar el perfil a esas otras rutas se debe definir el dominio físico y su prolongación; no recortar cargas ni extrapolar una rigidez desconocida como efecto lateral de esta implementación.

Para EI constante por intervalo, M₀ es a lo sumo cuadrático y m lineal con las cargas actuales: Gauss de dos puntos es exacto salvo redondeo para esos productos. **No es exacto para EI lineal ni para un taper geométrico general**, porque el integrando contiene 1/EI(x). Alternativa mínima: misma regla de dos puntos por subintervalo, refinamiento sucesivo de cada tramo regular, comparación n→2n y estimación de error; no depender de los 600 puntos de dibujo. Una regla de orden mayor sería otra opción, pero tampoco reemplaza separar discontinuidades.

Para una implementación futura, proponer presupuesto numérico, no normativo: escalas F*=máximo de 1 kgf y suma de valores absolutos de resultantes/reacciones; M*=F*·L*+Σ|C|, L*=máximo de 1 mm y longitud; D*=máximo de 10⁻⁶ mm y desplazamiento absoluto del sistema primario. Residuo estático ≤10⁻⁹ F* y ≤10⁻⁹ M*. Cambio estimado de R ≤10⁻⁸ F*; compatibilidad elástica y cambio de v ≤máximo(10⁻⁷ mm,10⁻⁶ D*) en las referencias de esta etapa. Las comparaciones de δ y f deben usar escalas positivas, no únicamente error relativo de una integral que puede cancelarse. Separar error de cuadratura de reacciones y error de recuperación de flecha. Estos valores son **criterios propuestos**, no ajustes al código ni garantía para toda geometría.

Exigir al menos dos refinamientos que confirmen régimen estable; no asumir orden asintótico en la primera malla ni dividir diferencias por 15 sin verificarlo. Limitar subdivisiones y devolver “no convergente/no evaluado” con error estimado al agotar presupuesto. Perfiles de fuerte contraste, estaciones muy próximas y flexibilidad casi nula necesitan pruebas adicionales. No reemplazar ese diagnóstico por recortar reacciones, suavizar saltos o forzar desplazamientos.

La recuperación de v también debe respetar las mismas fronteras y límites laterales: hoy su doble trapecio uniforme puede atravesar saltos aunque se corrija la redundante. La referencia suave nueva demuestra que el integrador puede converger con M compatible; no demuestra exactitud de la malla UI ni de perfiles discontinuos. La implementación debe contemplar esto antes de retirar el xfail de compatibilidad.

### 20.5 Reacciones impuestas y decisiones físicas pendientes

Ejemplo independiente E, reproducible en el test nuevo: L=1200, q=0,1, tres vínculos 0/600/1200, EI constante=2,1·10¹⁰. Prescribir R=(30;60;30) satisface fuerzas y momentos. Sin embargo:

\[
v(600)=-\frac{qL^4}{384EI}=-0,0257142857143\ \mathrm{mm}\ne0.
\]

El reparto compatible sería (22,5;75;22,5). Este ejemplo representa precisamente el riesgo del equivalente con tres prescripciones; no usa el solver auditado para producir el esperado. No hay corrección de cuadratura que vuelva compatibles ambos repartos manteniendo las mismas hipótesis.

| Alternativa para equivalente de tres vínculos | Qué conserva / qué cambia | Decisión requerida antes de implementar |
|---|---|---|
| A. Mantener análisis de equilibrio | Conserva R prescritas y q/xt. Puede calcular deformación referida a los dos extremos y reportar residuo central, o no presentarla como deformada de tres apoyos. | Aprobar texto y alcance: no certificar compatibilidad ni “Cumple” de un vínculo rígido central sin verificarlo. No convertir capacidades en pesos. |
| B. Reformular incógnitas | Por ejemplo, liberar Rd y resolver q,xt,Rd con equilibrio y compatibilidad; cambia contrato y puede volver el problema no lineal por xt. Otra opción es fijar cargas/posiciones y calcular las tres R. | Qué dato deja de ser prescripción, qué se fija y qué objetivo/límites seleccionan solución. Tratar todas las R solo como capacidades deja grados de libertad adicionales: dos equilibrios+compatibilidad no determinan por sí solos tres R,q,xt. |
| C. Otro reparto físico | Mantiene un reparto impuesto solo si proviene de una suspensión/equalización definida; la geometría y desplazamientos de los vínculos pueden dejar de ser ceros rígidos. | Ley de reparto, rigideces/acoplamientos, precargas, geometría de montaje y condiciones operativas. No inventar esas propiedades ni inferirlas de un nombre de configuración. |

**Recomendación:** implementar primero, con autorización posterior, la compatibilidad de EI(x) en reacciones calculadas bajo el modelo ideal declarado. Para equivalente, conservar su significado y decidir A/B/C antes de cambiar su comportamiento; A es la transición de menor cambio semántico, pero esta propuesta **no la activa**. No aplicar automáticamente el solver hiperestático a las reacciones impuestas.

| Decisión física | Información faltante / consecuencias |
|---|---|
| Apoyos ideales | Confirmar para qué familias se acepta vínculo vertical rígido bilateral, sin asiento y con giro libre; no confundir el grupo tándem con apoyos de cada rueda. |
| Suspensión elástica/reparto | Rigideces y conexiones entre ejes, leyes de equalización, precargas y recorrido. Un límite admisible no determina una rigidez. Podría requerir ecuaciones adicionales y otro resultado de flecha. |
| Contacto unilateral | Qué vínculos pueden transmitir tracción, holguras y criterio de separación. Una R negativa requiere un modelo de contacto o advertencia de alcance, no recorte a cero ni eliminación automática del apoyo. F07 continúa abierto. |
| Precurvatura | ¿Forma libre de tensiones antes de montar o geometría forzada al instalar? En el segundo caso harían falta restricciones/pretensiones y acciones de montaje. Hoy se suma `30 sin(π(x−x0)/L)` a v_elástica; θ corresponde solo a la parte elástica (`deflection.py:59,115`). No se altera esa ley ni se usa v_total=0 para validar compatibilidad. |
| Asientos | Cotas de referencia y desplazamientos de cada vínculo, si corresponden. No están en el contrato actual de reacciones. Una multiplicación uniforme de EI puede modificar las reacciones debidas a asientos: la invariancia ensayada excluye ese caso. |
| Colaboración de sección/materiales | Confirmar adherencia y participación del piso/bastidores/chapón y E común. La suma geométrica actual no modela deslizamiento ni módulos distintos por componente. No incorporar sección transformada ni nuevos materiales en esta etapa. |
| Datos incompletos | Confirmar si se permite cálculo explícito EI constante sin sección y si se mantiene prolongación de geometría extrema. Con perfil variable requerido, indicar filas omitidas/duplicadas y rigidez inválida antes de resolver, sin defaults ocultos. |

Estas decisiones son bloqueantes **para las implementaciones dependientes**, no para las referencias matemáticas ni para completar este documento. No se modificó el modelo mientras se espera su definición.

### 20.6 Referencias nuevas, resultados y tolerancias

Archivo nuevo: `tests/test_variable_ei_reference_proposal.py`, **16 casos**. No instala bibliotecas ni incorpora un solver general: sus helpers representan exclusivamente la viga uniforme de L=1200, apoyos extremos y opcionalmente central, con tres perfiles predeterminados. No acepta un catálogo general de cargas/configuraciones. Importa motores productivos solo como sistemas bajo prueba. Reutiliza el oráculo Hermite existente para contraste independiente; no cambia ese helper ni los xfail.

Derivación reproducible: t=x/L, g(t)=EI(x)/EI₀, p(t)=(t−t²)/2 y

\[
M_0=qL^2p(t),\qquad m=L\mu(t),\qquad
\mu(t)=\begin{cases}-t/2&t\le1/2\\-(1-t)/2&t\ge1/2.\end{cases}
\]
\[
d=\int_0^1\frac{p\mu}{g}\,dt,\quad
f=\int_0^1\frac{\mu^2}{g}\,dt,\quad
r=\frac{R_B}{qL}=-\frac d f,\quad
R_A=R_C=\frac{qL(1-r)}2.
\]

La igualdad RA=RC de este benchmark proviene del equilibrio de la carga simétrica y posición central del redundante, **no** de simetría de EI. δ=qL⁴d/EI₀ y fBB=L³f/EI₀.

Para comprobar desplazamientos se integra directamente la curvatura del corte, con h=p+rμ:

\[
J(t)=\int_0^t\frac{(t-s)h(s)}{g(s)}ds,\quad
v(t)=\frac{qL^4}{EI_0}\{J(t)-tJ(1)\},\quad
\theta(t)=\frac{qL^3}{EI_0}\left\{\int_0^t\frac{h(s)}{g(s)}ds-J(1)\right\}.
\]

Esto contrasta la integral de trabajo virtual con la doble integración directa; ambas se evalúan analíticamente, sin llamar a diagramas, mallas o cuadratura productivos.

- **Constante g=1:** r=5/8 y v(L/4)=−q(L/2)⁴/(192EI₀). Se contrasta también con el solver constante vigente.
- **Por tramos:** g=1 en [0,1/4), g=4 en [1/4,1]. Integrales racionales d=−199/49152, f=19/3072, r=199/304. Los coeficientes de v(L/4) y v(3L/4), multiplicados por qL⁴/EI₀, son −193/933888 y −49/933888. Se comprueban continuidad de v/θ a ambos lados de x=300 y 600 mediante límites laterales. No se exige continuidad de curvatura en el salto de EI.
- **Continua g=1+3t:** antiderivadas de monomios divididos por g: A₀(t)=ln(1+3t)/3; Aₙ(t)=tⁿ/(3n)−Aₙ₋₁(t)/3. Evaluar extremos de cada intervalo para integrar los polinomios; no hay integración numérica en el valor esperado. La convergencia Hermite lo contrasta por una formulación de energía, distinta del método de fuerzas.

Resultados E, fuerzas kgf y desplazamientos mm:

| Perfil | RA=RC | RB | δ del primario | fBB (mm/kgf) | v(300) compatible | v(900) compatible |
|---|---:|---:|---:|---:|---:|---:|
| Constante | 22,5000000000 | 75,0000000000 | −0,128571428571 | 0,00171428571429 | −0,00321428571429 | −0,00321428571429 |
| Tramos 1→4 en x=300 | 20,7236842105 | 78,5526315789 | −0,0399776785714 | 0,000508928571429 | −0,00204064849624 | −0,000518092105263 |
| Lineal 1→4 | 22,1913359652 | 75,6173280697 | −0,0539460528629 | 0,000713408609376 | −0,00195746015300 | −0,000869304763607 |

En los tres casos de referencia, v(0)=v(600)=v(1200)=0 dentro de 10⁻¹² mm, momentos nulos en extremos libres de pares y residuos de equilibrio dentro de 10⁻¹⁰ kgf / 10⁻⁷ kgf·mm. Las soluciones analíticas con R_B=75 y los otros perfiles darían v(600)=−0,00180803571429 mm (tramos) y −0,000440407159733 mm (lineal): la incompatibilidad no desaparece refinando la malla de dibujo.

**Convergencia independiente continua E:** error absoluto máximo contra las antiderivadas, no diferencia contra una malla arbitraria tomada como exacta.

| Elementos Hermite | Error máximo R (kgf) | Error máximo v nodal (mm) |
|---:|---:|---:|
| 8 | 1,060824212·10⁻³ | 1,075825317·10⁻⁶ |
| 16 | 7,414521001·10⁻⁵ | 7,297897101·10⁻⁸ |
| 32 | 4,774273222·10⁻⁶ | 4,706758564·10⁻⁹ |
| 64 | 3,006604601·10⁻⁷ | 2,963456594·10⁻¹⁰ |

**Ensayo de cuadratura propuesto, solo en tests E:** dos nodos Gauss interiores por subintervalo, dividido en ambos vanos, integrandos explícitos pμ/(1+3t), μ²/(1+3t).

| Subintervalos por vano | Error RB (kgf) |
|---:|---:|
| 1 | 4,770781653·10⁻² |
| 2 | 1,157753543·10⁻² |
| 4 | 1,060824212·10⁻³ |
| 8 | 7,414520951·10⁻⁵ |
| 16 | 4,774271019·10⁻⁶ |
| 32 | 3,006669980·10⁻⁷ |
| 64 | 1,882752620·10⁻⁸ |

El primer refinamiento reduce error por ≈4,12; después se aproxima a factor 16 (orden 4). La primera ejecución del test nuevo exigía factor>8 desde la malla más gruesa y dio **15 aprobadas/1 fallo**. Se corrigió esa hipótesis del ensayo: exigir descenso en todas las mallas y régimen asintótico después del primer par. **No se cambió la referencia analítica ni la tolerancia final de 10⁻⁷ kgf**, y no se modificó código productivo. Este resultado demuestra por qué no debe declararse exacta la regla para EI variable.

**Recuperación de flecha E:** suministrando al integrador productivo M construido con las reacciones analíticas compatibles del perfil lineal (no con su solver constante), el error máximo en 33 posiciones es 3,934462403·10⁻⁷ / 9,836085514·10⁻⁸ / 2,459016972·10⁻⁸ mm para 321/641/1281 puntos. El residuo central correspondiente es 2,972074566·10⁻⁷ / 7,430147707·10⁻⁸ / 1,857534502·10⁻⁸ mm. Convergencia cuadrática; valida el benchmark suave, no la futura transmisión del perfil desde UI.

**Dos apoyos y escalas E:** el solver isostático da (60;60) kgf sin recibir EI. Con M=q·x(L−x)/2, cambiar g=1 a g=1+3t cambia v(600) de −0,128571428571 a −0,0539460528629 mm; se contrasta la deformación productiva con 2401 puntos. Para cada uno de los tres perfiles, en referencias de dos y tres apoyos, λ=0,25 y λ=7 conservan las reacciones y dividen v/θ por λ. Esta última es una propiedad de las referencias y de la formulación propuesta, **no prueba que el solver productivo ya acepte EI variable**.

Tolerancias de tests nuevos: integrales adimensionales polinómicas abs 10⁻¹⁵; cocientes cerrados rel 10⁻¹³; v/θ analíticos y continuidad abs 10⁻¹² en sus unidades; equilibrio abs 10⁻¹⁰ kgf y 10⁻⁷ kgf·mm. Hermite final error R<5·10⁻⁷ kgf y v<10⁻⁹ mm, con reducción>8 por refinamiento. Gauss final error R<10⁻⁷ kgf. Doble trapecio, dos apoyos: error v≤10⁻⁷ mm; tres apoyos con R de referencia: final<3·10⁻⁷ mm y reducción>3. La cota intermedia de v(600) de 10⁻⁵ mm acompaña todas las mallas gruesas, mientras la comparación completa final exige la cota más estricta. Escalas de fuerzas≈10² kgf, momentos≈10⁴ kgf·mm y flechas≈10⁻³–10⁻¹ mm. No son tolerancias normativas y no sustituyen estudio para otros contrastes de rigidez.

### 20.7 Actualización, búsqueda y exportación: dependencias propuestas

Estado C: cambios geométricos de sección emiten `inertia_inputs_changed`. En UnitTab llega a `_schedule_deflection_replot_tab` (`main_window.py:1451,1657`), que intenta reutilizar R y V/M mediante `_refresh_deflection_only` (`:2286`). En Cálculo y verificación pide redibujado (`:1454`), no introduce EI en `recompute_now`. Esto es consistente con la separación actual de cálculo, pero insuficiente para reacciones hiperestáticas dependientes de EI. Los tests de `test_main_canvas_partial_invalidation.py` fijan deliberadamente esa reutilización actual: deberán conservarse para dos apoyos y distinguir la rama nueva de tres.

```mermaid
flowchart LR
  U[Entradas validadas de una revisión] --> S[Sección numérica y EI con fronteras]
  U --> C[Cargas y vínculos activos]
  S --> R[Resolver o evaluar candidatos]
  C --> R
  R --> D[R y V/M de la misma revisión]
  D --> V[Integrar deformación]
  S --> V
  D --> K[Verificaciones de sección]
  S --> K
  V --> O[Resultado común para UI y DOCX]
  K --> O
  D --> O
```

El diagrama describe la **propuesta**, no una arquitectura ya implementada. En dos apoyos fijos, la dependencia S→R no es necesaria; en equivalente se decide según §20.5.

Cambios mínimos futuros, ordenados por dependencia:

1. **Captura numérica única:** perfil independiente de widgets con revisión de entradas, geometría, cargas, apoyos y modo. Reutilizar los datos precisos capturados para exportación, no convertir sus snapshots en un nuevo formato `.sbeam`. El helper actual `_snapshot_section_for_export` (`main_window.py:2704`) ya separa entradas, pero crea un panel Qt privado; no sirve como contrato del worker.
2. **Motor de tres apoyos:** extender explícitamente el contrato para EI constante/variable y devolver diagnóstico de integrales/convergencia/compatibilidad, junto a R y residuos. Reutilizar diagramas y método redundante existente. Sin perfil válido, no resolver silenciosamente con el modelo constante cuando se solicitó variable.
3. **Recuperación común:** usar el mismo perfil y partición para v/θ. Mantener todos los apoyos activos y las dos referencias de integración separados. No incorporar Rp2 ni vínculos levantados. Mantener el cálculo de precurvatura como magnitud distinta.
4. **Invalidación por dependencias:** edición geométrica de sección invalida R/V/M/búsqueda/verificación/deformación de tres apoyos calculados; edición de admisibles sin cambio de E/I solo invalida verificaciones. En dos apoyos y geometría fija puede conservar R/V/M. Editar una fila de resultado M/FS nunca debe disparar otra captura de geometría: separar señales de entrada y publicación, evitando bucles sección→R→tabla→sección.
5. **Búsquedas:** `OptimizerConfig` (`optimizer_loads.py:25`) necesita una referencia inmutable de perfil/modelo. Cada candidato usa esa revisión y sus propias posiciones. Un cambio de sección/cargas durante un worker invalida o cancela su resultado; verificar identidad de revisión antes de publicar. Conservar grilla, objetivo y desempate vigentes; no corregir F15 como parte de EI. En unidades, transmitir el mismo perfil a `_evaluate_real_load_candidate`; la longitud usada para búsqueda/dibujo debe tener un dominio de sección explícito, en particular Bitren.
6. **Exportación:** F05/F06 ya obtienen una instantánea consistente y renderizan con datos explícitos (`main_window.py:2775,3066`; §19). Cuando EI participe en R, esa instantánea debe alimentar también solver y búsqueda **antes** de construir figuras y verificaciones. No limitarse a pasar el perfil al último cálculo de flecha. Validar todo antes del destino; no leer widgets ni etiquetas después de capturar, y no reutilizar un resultado de otra revisión.

Proponer un resultado acotado común con identificación de entradas/revisión, modo físico explícito, perfil y unidades, apoyos activos/referencias, R/cargas, V/M, v_elástica/θ, precurvatura/v_total, residuos estáticos/compatibilidad, error de integración y advertencias/alcance. Se puede ampliar el contrato de sesión existente incrementalmente; no se requiere reescribir UI, el generador DOCX ni persistencia. Las claves de cache deben incluir revisión de EI y del modelo, además de geometría/cargas. El cache local por geometría dentro de `build_inertia_profile_mm4` no resuelve por sí solo la invalidación del estudio.

### 20.8 Revisión de otros hallazgos solicitados

Relectura del código y de la auditoría de esta etapa, con las actualizaciones posteriores identificadas en cada fila. **Dos xfail no significan dos hallazgos totales pendientes.** Los cierres acotados de F11 y F15 no resuelven los restantes hallazgos:

| ID | Clasificación actual | Evidencia / alcance |
|---|---|---|
| F02 | **Pendiente C** | README.md:75 sigue negando búsqueda automática en cargas reales; `main_window.py:1991,2037` la ejecuta. Corrección documental fuera de esta intervención, aunque se aclara aquí. |
| F04 | **Cerrado descriptivamente en §37 (2026-11-18)** | La ayuda histórica decía no modificar apoyos/xt; §36 reprodujo su contradicción con la eliminación del direccional y el barrido real. §37 comparte la explicación contextual entre UI/DOCX y conserva el modelo mecánico, sin definir suspensión. Las citas originales permanecen en auditoría/§36. |
| F07 | **Corregido para el contrato confirmado de §31** | Evaluación común de sentido ascendente, máximos, datos y cobertura; ambas búsquedas excluyen incompatibles/no acreditados del conjunto admisible. UI/DOCX muestran el mismo diagnóstico; se conservan reacciones y modelo bilateral. Cero no acredita contacto; no se implementa suspensión/contacto ni se certifica físicamente toda la unidad. |
| F08 | **Pendiente C/E histórico** | `equilibrium.py:131` obtiene q=(ΣF sin q)/longitud; no rechaza q<0. Es una carga ascendente algebraicamente válida, cuya interpretación como carga útil falta decidir. No se reprodujo un caso nuevo en esta etapa. |
| F10 | **Pendiente C** | `Material.covers_thickness` (`material_db.py:36`) no es llamado por el panel; `_mat_sigma` (`section_check_panel.py:679`) selecciona admisible por ID. No hay E por material ni sección transformada. La corrección F09 de sintaxis no resuelve selección física de material. |
| F11 | **Resuelto para flexión longitudinal en el alcance de §27 y §29 (2026-11-17)** | Precisión de §25 conservada; se busca entre estaciones con cobertura explícita. F11-R1 de §28 corregido: se retira contexto/conclusión al editar y se publica al resolver, sin depender del dibujo. No incluye cortante longitudinal, interacción ni certificación estructural general. |
| F14 | **Pendiente parcial C; efecto acotado de F07 en §31** | DOCX identifica Rp2 como carga (§19). §31 lo excluye de los apoyos evaluados, retirando la comparación contra sí mismo y aclarando su ayuda. No existe capacidad de transferencia independiente ni cálculo acoplado de segunda unidad; no se declara cierre general de F14. |
| F15 | **Reproducido y corregido en §24 (2026-11-17)** | La inferencia registrada en esta etapa se confirmó después con motores reales de dos y tres apoyos. `feasible_best` ahora solo admite candidatos factibles; sin ellos se devuelve `best`. No se cambia F07 ni se afirma optimalidad global. No está cubierto por los dos xfail de F03. |
| F16 | **Fuera del alcance de F03; limitación vigente C** | `main_window.py:1029,1935,2490` recibe cargas genéricas y añadidos explícitos; la sección no genera peso propio. No hay balance automático de tara/carga útil/doble conteo. Incorporarlo exigiría definir datos físicos; no es una corrección implícita de EI ni de los rótulos DOCX. |

F01 y cuadratura constante tienen regresiones focalizadas aprobadas; apoyos de F03, F09 y F05/F06 conservan sus pruebas generales. Esto no convierte las referencias físicas no ensayadas ni el resto de la auditoría en resueltas.

### 20.9 Secuencia de implementación y criterios de aceptación futuros

| Paso propuesto | Dependencias / autorización necesaria | Aceptación verificable |
|---|---|---|
| 0. Acordar modelo y alcance | Decisiones §20.5; separar calculadas de impuestas; política de perfil incompleto. | Especificación explícita por familia, sin cambiar significado de estudios existentes en silencio. |
| 1. Extraer perfil sin cambiar cálculo | Modelo de sección actual; mantener fórmulas/interpolación y documentar prolongación. | Comparar I y fronteras con widget en taper, doble alma, chapón, piso, bastidor/refuerzo; pruebas de datos incompletos/no finitos/no positivos y duplicados. Ninguna dependencia Qt en evaluator/worker. |
| 2. Compatibilidad calculada con EI | Paso 1, apoyos ideales aprobados. | Referencias constante/tramos/lineal; equilibrio y tercer cero con mismo EI; independencia de malla de dibujo, convergencia, escalado λ; F01 y pares interiores conservados. Añadir pares sobre frontera de rigidez y contrastes fuertes. |
| 3. Recuperación de v/θ y diagnóstico | Paso 2, misma revisión/partición. | Continuidad de v/θ, límites laterales, dos ceros base y residuo del tercero, sin corrección artificial; no mezclar v_elástica con precurvatura. Retirar cada xfail solo después de comprobar su causa con la ruta real. |
| 4. Propagar a candidatos y UI | Pasos 1–3; misma regla de búsqueda. | Edición de sección invalida dependencias correctas en ambas pestañas; no publica workers/caches anteriores; dos apoyos conservan R/V/M; material admisible solo no dispara reacciones. Casos reales direccionales comparados con referencia para geometría fija. |
| 5. Equivalente y documento | Decisión explícita A/B/C; snapshot común de pasos anteriores. | No presentar tres ceros incompatibles; alcance y residuo visibles. DOCX coherente tras editar sección/modo/cargas y durante worker; preservar pruebas F05/F06/F09. |
| 6. Otros pendientes | Contacto/suspensión y resistencia longitudinal con alcance propio. | Planes y referencias específicos para F07/F10/F11/F15 y demás; no mezclar su corrección con una regla de integración. |

Antes de aceptar la futura corrección: ensayar reacciones y compatibilidad en todas las familias que realmente adopten el modelo, no solo pasar los dos xfail. Documentar versiones de motor/modelo, tolerancias y qué verificaciones siguen sin evaluarse. Esta propuesta permite implementar por etapas; **no autoriza ni afirma una validación estructural integral**.

### 20.10 Validación y conservación de esta propuesta

Se usó la .venv existente, RTK y ejecución `pytest.main`, equivalente a `python -m pytest`, con Qt offscreen, `PYTHONDONTWRITEBYTECODE=1`, `--noconftest -p no:cacheprovider --basetemp <temporal externo> -q --tb=short`. MPLCONFIGDIR y temporales fuera del proyecto. Se conserva el motivo de omitir conftest descrito en §19.5; no se modificaron fixtures ni configuración.

Para reproducir las referencias: ejecutar `tests/test_variable_ei_reference_proposal.py` con esas opciones. Para exponer los defectos: `tests/test_reliability_stage1_mechanics.py -k three_support_variable_ei --runxfail`; debe producir los **dos fallos conocidos**, no interpretarlos como una validación aprobada. La focalizada incluye además `test_point_moment_consistency.py`, `test_three_support_quadrature.py` y `test_deflection.py`.

Comando PowerShell reproducible para la focalizada (sin caches del repositorio):

```powershell
$env:Path = "$PWD\.venv\Scripts;$env:Path"
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:QT_QPA_PLATFORM = "offscreen"
@'
import os, tempfile, pytest
with tempfile.TemporaryDirectory(prefix="semi_beam_f03_reference_") as directory:
    os.environ["MPLCONFIGDIR"] = directory
    tempfile.tempdir = directory
    result = pytest.main([
        "--noconftest", "-p", "no:cacheprovider", "--basetemp", directory + "/pytest",
        "-q", "--tb=short",
        "tests/test_variable_ei_reference_proposal.py",
        "tests/test_reliability_stage1_mechanics.py",
        "tests/test_point_moment_consistency.py",
        "tests/test_three_support_quadrature.py",
        "tests/test_deflection.py",
    ])
raise SystemExit(result)
'@ | rtk proxy python -B -
```

Para la suite general se omiten los cinco nombres de archivo. No es necesario ni correcto retirar xfail para esa validación normal.

| Validación | Resultado |
|---|---|
| General inicial | 427 aprobadas, 2 xfail estrictos, cero fallos, 230,79 s. |
| Reproducción con `--runxfail` | 2 fallos mecánicos esperados, 22 deseleccionadas, 0,34 s. |
| Primera ejecución de referencias nuevas | 15 aprobadas y 1 fallo del supuesto de convergencia en malla gruesa; diagnóstico y ajuste del ensayo explicados en §20.6. |
| Focalizada final | **82 aprobadas y 2 xfail estrictos**, cero fallos, 0,70 s; conserva signos y cuadratura constantes. |
| General final | **443 aprobadas, 2 xfail estrictos, cero fallos**, 245,75 s; sin skips ni XPASS inesperados. |
| Conservación mecánica | 62 rutas: misma huella de geometría/acciones y 31 muestras V/M por caso antes/después: `cb2e0d12310d9067b0243cc12ea504de0833b1ce8599b54ddeaad6890db34dce`. |
| Sintaxis y whitespace | AST del test nuevo válido; sin espacios finales en test/plan. `git diff --check` sin errores; avisos preexistentes de conversión LF/CRLF, sin ejecutar conversión. |
| Git y archivos | Revisados status, diff --stat y diff --name-only. **111 de los 112 archivos iniciales idénticos**, solo cambia este plan y se agrega el test de referencias; ningún archivo eliminado. HEAD/rama conservados. |

Solo se modifica este plan y se agrega `tests/test_variable_ei_reference_proposal.py`. No se alteran expectativas ni marcas de los tests existentes. La documentación separa propuesta, código observado y referencias ejecutadas; los casos nuevos no demuestran una implementación productiva de EI variable que aún no existe.

La cantidad final es **427+16=443 aprobadas**, con los mismos dos xfail conocidos. El diff global contra HEAD incluye las doce modificaciones versionadas anteriores, preservadas; como el plan y el test son no versionados, se revisaron adicionalmente sus contenidos y huellas. Motor, UI, persistencia, dependencias, AGENTS.md, auditorías, ejecutable y backup conservan su contenido inicial. No se hicieron commit, push, merge ni rebase. La igualdad de huellas y el éxito de la suite no constituyen certificación del modelo físico ni resuelven los hallazgos de §20.8.

## 21. API interna de tres apoyos con EI(x), sin activar en la aplicación

### 21.1 Alcance y estado inicial verificado

Fecha 2026-11-16; rama `main`, HEAD `f04813e71cc7817851c91b321874cd39fe46b1de`, con las correcciones locales de las etapas anteriores. Se releen AGENTS.md, RTK.md, skill local RTK-Codex, §20, método redundante y referencias independientes. Se registran huellas de **113 archivos iniciales** versionados/no ignorados. Se preservan los doce cambios versionados previos y todos los no versionados, incluidos auditorías, ejecutable y backup; no se intenta limpiar la carpeta temporal cuya eliminación fue rechazada.

La suite inicial de esta etapa confirma **443 aprobadas, 2 xfail estrictos, cero fallos**, 224,82 s. Se capturan nuevamente geometría, acciones y 31 muestras V/M de las 62 rutas actuales: SHA-256 `cb2e0d12310d9067b0243cc12ea504de0833b1ce8599b54ddeaad6890db34dce`.

Se autoriza y agrega únicamente un motor **optativo, interno y acotado**: viga continua Euler–Bernoulli lineal, tres vínculos verticales rígidos bilaterales con giros libres, sin asientos ni deformaciones iniciales impuestas, EI positivo finito. Esto no adopta ese modelo para suspensión ni contacto del vehículo. No se alteran colaboración de componentes, cargas equivalentes, F01, cuadratura constante, levante, Rp2, persistencia o precurvatura.

Archivos de esta etapa:

| Archivo | Intervención |
|---|---|
| `src/semi_beam/engine/variable_ei.py` | Nuevo módulo explícito; reutiliza equilibrio/diagramas existentes, sin modificar sus implementaciones. |
| `tests/test_variable_ei_api.py` | Nuevas regresiones y referencias analíticas de la API. |
| `docs/confiabilidad_etapa1_2026-11-16.md` | Esta sección y aviso de estado vigente. |

### 21.2 Contrato público del módulo interno

`solve_three_support_variable_ei(L, x_k, x_d, x_t, loads, *, rigidity, tolerances, x_mm=())` es un punto de entrada nuevo, sin llamadas desde UI, optimizadores ni generador DOCX. **`solve_reactions_3support` conserva intactos su firma y comportamiento constante**. No se añade selección automática de modelo ni se sustituye un perfil inválido por EI constante.

| Tipo / dato | Contrato |
|---|---|
| `EIProfile` | Evaluador puro determinista de un vector x; puede devolver vector de igual forma o un escalar constante. Dominio explícito `(inicio,fin)` en mm; fronteras conocidas de cambios de expresión/discontinuidades; unidad requerida exactamente `kgf*mm^2`. Sin conversión automática. |
| `EITolerances` | Objeto que el llamador debe suministrar explícitamente; incluye tolerancias dimensionales, relativa, máximo de refinamientos y evaluaciones. Se validan positividad/finitud y presupuestos. |
| Cargas | `PointForce`, `DistUniform`, `PointMoment`, con convenciones vigentes de etiquetas. Magnitudes finitas; distribuidas de longitud positiva. No se reinterpretan etiquetas, unidades ni signos guardados. |
| Geometría | `0≤x_k<x_d<x_t≤L`, valores finitos; viga física `[0,L]`. Todas las acciones y puntos solicitados deben estar contenidos en ella. La nueva API rechaza acciones exteriores; no las recorta ni transforma en pares de borde. Este contrato no cambia las rutas actuales que admiten otro dominio. |
| `x_mm` | Posiciones adicionales donde recuperar v/θ, finitas y dentro de la viga. No determinan las reacciones. El resultado devuelve nodos ordenados únicos que incluyen estas posiciones, extremos, apoyos y fronteras físicas. No es una malla de dibujo impuesta por la UI. |
| `VariableEIResult` | Convergencia/mensaje, `ReactionsResult` reutilizado, `VMDiagram` existente, `ElasticField`, residuo de compatibilidad, diagnósticos de cuadratura, posiciones de los tres vínculos, dominios, tolerancias, unidades e hipótesis. |
| `ElasticField` | `x_mm`, `v_mm` y `theta_rad` exclusivamente elásticos; no contiene precurvatura ni geometría total. |

**Dominios distintos.** Para compatibilidad basta integrar `[x_k,x_t]`: el momento auxiliar unitario es cero en ambos voladizos, aun cuando las cargas exteriores a ese tramo alteren el momento primario. La API combinada recupera también deformación de la viga completa y, por lo tanto, exige cobertura EI de **todo `[0,L]`**, incluso si `x_mm` está vacío. Informar EI solo entre apoyos es insuficiente cuando hay voladizos. No existe una variante implícita “solo reacciones” que permita omitir esa cobertura.

Validación: `EIProfile.values` rechaza coordenadas fuera del dominio, valores no positivos/no finitos, salida compleja o forma incompatible. Se validan valores en fronteras antes de integrar y en cada nodo interior usado por la cuadratura, también cuando no hay cargas. Validar un punto de salto **no** significa utilizarlo como extremo de una regla de integración continua. Las excepciones del evaluador se convierten en `ValueError` con causa encadenada. Datos inválidos, aritmética integral no finita, flexibilidad no positiva o intervalos demasiado pequeños para nodos interiores float64 también dan error explícito.

Límite contractual: ningún muestreo finito puede demostrar positividad o regularidad en todos los puntos de un callable arbitrario. El llamador debe declarar todas las fronteras conocidas y proporcionar un perfil positivo, finito y regular por tramos, sin mutaciones entre evaluaciones. Se rechaza todo valor inválido observado; no se afirma detectar una singularidad oculta entre nodos ni garantizar un perfil externo mutable. No se obtiene el perfil de widgets ni se inventan estaciones.

Unidades: fuerzas numéricamente kgf, longitudes mm, M kgf·mm, EI kgf·mm², v mm, θ rad. El campo `units` del resultado informa ese contrato. No se aplica g a magnitudes llamadas históricamente `kg` en los tipos existentes.

Uso mínimo explícito, sin conectar a ninguna ruta:

```python
from semi_beam.domain.loads import DistUniform
from semi_beam.engine.variable_ei import (
    EIProfile, EITolerances, solve_three_support_variable_ei,
)

profile = EIProfile(
    evaluator=lambda x: 21000.0 * 1e6 * (1.0 + 3.0*x/1200.0),
    domain_mm=(0.0, 1200.0),
    breakpoints_mm=(),
    units="kgf*mm^2",
)
result = solve_three_support_variable_ei(
    1200.0, 0.0, 600.0, 1200.0,
    [DistUniform("q", 0.0, 1200.0, 0.1)],
    rigidity=profile,
    tolerances=EITolerances(),
    x_mm=(300.0, 900.0),
)
if not result.converged:
    raise RuntimeError((result.message, result.diagnostics))
# Solo después de comprobar convergencia se consumen reactions/diagram/elastic.
```

### 21.3 Método, recuperación y control numérico

El módulo reutiliza `_as_internal_loads`, `_sum_internal_contributions`, `_solve_two_support_reactions` y `_build_internal_diagram` de `engine/reactions.py`. No se cambian esos helpers ni el evaluador F01. Se elimina el vínculo central del sistema primario y se aplica una acción unitaria ascendente en él. Con los mismos signos de §20:

\[
\delta=\int_{x_k}^{x_t}\frac{M_0m}{EI}\,dx,\qquad
f=\int_{x_k}^{x_t}\frac{m^2}{EI}\,dx,\qquad R_d=-\delta/f.
\]

Se recuperan Rk,Rt por equilibrio con la carga Rd añadida; luego se construye el diagrama final con las mismas cargas y las tres reacciones. Se mantienen `ΔM=−C`, ausencia de salto artificial de V y `dM/dx=V` en tramos regulares. Reacciones negativas se conservan con una nota de **modelo bilateral**, sin declarar contacto físicamente admisible.

La partición incluye apoyos, puntuales, pares, inicio/fin de cada distribuida y fronteras declaradas de EI. En cada intervalo se usan dos nodos Gauss interiores por subintervalo; n=1,2,4,… hasta el límite. No se evalúa un par usando el valor del lado incorrecto en un extremo de integración. Para EI constante por tramo, los productos actuales son polinomios de grado≤3 y la regla recupera exactitud salvo redondeo. Para EI general se exige convergencia estimada; **no se presume exactitud**.

`_refine` compara integrales de refinamientos consecutivos por cada intervalo físico y suma los valores absolutos de esas diferencias. Así no cancela entre intervalos errores de distinto signo. No divide por 15 ni presupone régimen asintótico desde la primera malla. Se requieren **dos refinamientos consecutivos aceptados**, de modo que aun el caso constante termina como mínimo en nivel 2 (cuatro subintervalos por intervalo físico).

Para compatibilidad, si eδ y ef son esas diferencias absolutas acumuladas, se estima:

\[
e_R=\frac{e_\delta+|R_d|e_f}{f}.
\]

Se exige simultáneamente `eδ≤atol_v/8+rtol·|δ|`, `ef≤rtol·f` y `eR≤atol_R+rtol·|Rd|`. El control relativo de f no usa una tolerancia absoluta arbitraria que permita aceptar una flexibilidad casi nula. El residuo de equilibrio se compara con tolerancias absolutas más relativas a sumas de valores absolutos de cargas/reacciones y su escala de momento.

La recuperación utiliza **el mismo objeto EIProfile**, el diagrama final y una segunda integración sobre `[0,L]`, añadiendo las posiciones de salida a las fronteras. Para cada intervalo `[a,b]`:

\[
U_i=\int_a^b\frac{M}{EI}\,dx,\qquad
W_i=\int_a^b(b-x)\frac{M}{EI}\,dx,
\]
\[
\theta_b=\theta_a+U_i,\qquad
v_b=v_a+\theta_a(b-a)+W_i.
\]

Se acumulan campos primitivos desde x=0 y se determinan únicamente las dos constantes mediante v(xk)=v(xt)=0. No se prescribe el tercer cero: se **mide** `v(xd)` como residuo y se rechaza la solución si supera la tolerancia de desplazamiento. No se ajusta artificialmente la curva, ni se obliga a M=0 en apoyos interiores de vigas con voladizo. El integrador de deformación usado por la UI permanece intacto.

Para controlar recuperación se acumulan diferencias dU,dW entre refinamientos: `Eraw=L·Σ|dU|+Σ|dW|`, `Eslope=2·Eraw/(xt−xk)`, `Ev=2·Eraw+L·Eslope`, `Eθ=Σ|dU|+Eslope`. Se comparan Ev/Eθ con atol+rtol·máximo absoluto del campo correspondiente. Son propagaciones de **diferencias numéricas estimadas**, no cotas rigurosas del error real de una función arbitraria. El control de reacciones, la referencia independiente y el residuo del tercer vínculo complementan ese criterio.

| Parámetro por defecto | Valor y unidad |
|---|---|
| `rtol` | 10⁻⁹, adimensional |
| `reaction_atol_kgf` | 10⁻⁷ kgf |
| `displacement_atol_mm` | 10⁻⁸ mm |
| `rotation_atol_rad` | 10⁻¹⁰ rad |
| `equilibrium_force_atol_kgf` | 10⁻⁹ kgf |
| `equilibrium_moment_atol_kgfmm` | 10⁻⁶ kgf·mm |
| `max_refinements` | 12; acepta enteros 2–20 |
| `max_evaluations` | 2.000.000 nodos por etapa; comprobación antes de reservar la malla |

Las tolerancias son de cálculo, no criterios normativos. Se justifican y contrastan con fuerzas≈10² kgf, momentos≈10⁴–10⁵ kgf·mm y flechas≈10⁻³–10⁻¹ mm de los benchmarks. El llamador puede suministrar otro presupuesto explícito; no hay relajación automática.

**No convergencia:** `converged=False`, mensaje de etapa/presupuesto y diagnósticos; `reactions`, `diagram`, `elastic` son `None`, incluso si la redundante había convergido pero falló la recuperación. Si falló el chequeo final de compatibilidad, se informa el residuo observado. Cada diagnóstico conserva etapa, nivel, evaluaciones, diferencias estimadas y unidades. No se publica un resultado parcial como satisfactorio. Agotar presupuesto no cambia el modelo, no reduce cargas ni recorta reacciones.

### 21.4 Referencias independientes y pruebas

`tests/test_variable_ei_reference_proposal.py` permanece idéntico. Las expectativas del archivo nuevo no llaman al solver auditado: usan sus antiderivadas polinómicas/logarítmicas de §20, las referencias cerradas de pares de §16 y una solución analítica asimétrica descrita abajo. La coincidencia con el solver constante existente es una comprobación de regresión adicional, no el único oráculo.

Resultados con el contrato por defecto, E=21000 kgf/mm² e I₀=10⁶ mm⁴:

| Caso uniforme de §20 | Reacciones API Rk/Rd/Rt (kgf) | v(300), v(900) (mm) | Residuo v(600) (mm) | Niveles compatibilidad/recuperación |
|---|---|---|---:|---|
| EI constante | 22,5 / 75 / 22,5 | −0,00321428571429 / −0,00321428571429 | −1,91·10⁻¹⁷ | 2 / 2 |
| EI por tramos 1→4 en x=300 | 20,7236842105 / 78,5526315789 / 20,7236842105 | −0,00204064849624 / −0,000518092105263 | 3,47·10⁻¹⁸ | 2 / 2 |
| EI lineal 1→4 | 22,191335965187 / 75,617328069626 / 22,191335965187 | −0,00195746015294 / −0,000869304763602 | −4,34·10⁻¹⁷ | 8 / 7 |

El error máximo de reacción del caso lineal respecto de la antiderivada es 7,36·10⁻¹¹ kgf. Esos residuos particularmente pequeños no representan una garantía universal: dependen del benchmark y las particiones, y se comprueba además el campo contra la referencia independiente.

**Pares interiores:** C=±20000 kgf·mm, x=317,3 y 882,7 mm, EI constante y lineal. Para EI constante se reutilizan `couple_reference`/`elastic_fields` de `test_three_support_quadrature.py`. Para EI lineal, el corte primario independiente es `M₀=C[t−H(t−b)]`; se integran sus polinomios divididos por `1+3t` usando las antiderivadas de §20, separando b y 1/2. Se contrastan R, v, θ, salto −C, V sin salto y momentos de borde del caso. No se usan diagramas productivos para obtener esperados.

**Asimetría y voladizos, referencia nueva:** L=1500, apoyos 100/650/1200 mm; P=100 kgf descendente en 1450; q=0,05 kgf/mm en [200,1000]; C=±20000 en 800; EI=EI₀ hasta x=900 y 2EI₀ después. El sistema de ecuaciones de referencia usa equilibrio y las primitivas de curvatura con ceros en los tres apoyos. Con `<z>=max(z,0)`, para rigidez EI₀ la primitiva de desplazamiento sin constantes, multiplicada por EI₀, es:

\[
J(x)=\sum_{i=k,d,t}\frac{R_i\langle x-x_i\rangle^3}{6}
-\frac{100\langle x-1450\rangle^3}{6}
-\frac{0,05}{24}\{\langle x-200\rangle^4-\langle x-1000\rangle^4\}
-\frac{C\langle x-800\rangle^2}{2}.
\]

Después de 900, la primitiva ajustada al doble de EI es `[J(x)+J(900)+(x−900)J'(900)]/2`, y la de giro `[J'(x)+J'(900)]/2`; esto conserva continuidad de v/θ. Las dos constantes se fijan solo con apoyos extremos para verificar luego el central. Las reacciones esperadas se almacenan como fracciones exactas obtenidas de esas ecuaciones, no como salidas del motor:

| Par | Rk, Rd, Rt exactas (kgf) | Valores aproximados | v(1500) API/referencia (mm) |
|---|---|---|---:|
| +20000 | 4249605/224752; −367525/112376; 2540975/20432 | 18,9079741226; −3,27049369972; 124,362519577 | −0,0577488152109 |
| −20000 | 2441605/224752; −6732325/112376; 3862575/20432 | 10,8635518260; −59,9089218338; 189,045370008 | −0,0360806569530 |

Se verifica `ΣR=140`, `ΣR·x+C=169000`, tercer cero elástico, campos a ambos lados del par y del salto de EI, desplazamiento no nulo del voladizo y M no nulo en apoyo interior xt=1200. La reacción central negativa permanece; la prueba no acepta contacto unilateral.

Matriz de cobertura nueva (**56 casos parametrizados**, sin fixtures de interfaz):

| Grupo | Cobertura y criterio |
|---|---|
| EI constante / tramos / continuo | R contra referencia rel 10⁻⁹, abs 10⁻⁷ kgf; v abs 10⁻⁸ mm; θ abs 10⁻¹⁰ rad. El constante además coincide con la ruta previa. |
| Pares interiores | Ambos signos, ambos vanos y EI constante/lineal; saltos M abs 10⁻⁶ kgf·mm y V abs 10⁻⁹ kgf; campos contra antiderivadas. |
| Asimetría y voladizos | Dos signos del par, EI escalonado, P+q parcial; R rel 10⁻¹¹/abs 10⁻⁹ kgf, v abs 10⁻¹¹ mm, θ abs 10⁻¹² rad por integración polinómica exacta. |
| Continuidad | Puntos distintos a ±10⁻⁴ mm de cambio de EI/apoyo; se admite la variación regular de v/θ, sin confundirla con un salto finito. También se compara campo analítico alrededor de pares. |
| Escala EI | λ=0,25 y 7 para los tres perfiles: R invariantes, v/θ divididos por λ. Sin asientos o deformaciones impuestas. |
| Escala de cargas / superposición | P+q parcial+C y su triple, geometría/perfil fijos; suma de R y campos. No se prueba esta propiedad sobre búsquedas de geometría. |
| Muestreo | `VMDiagram.sample` prohibido mediante spy; posiciones de salida escasas/densas dan R idénticas y el mismo diagnóstico de compatibilidad; campos comunes dentro de tolerancia. |
| Datos inválidos | EI cero/negativo/NaN/infinito, inválido dentro de un intervalo, complejo, forma incorrecta, excepción del evaluador, unidades/dominio/fronteras incorrectos, consulta exterior/no finita, cargas exteriores/no finitas y longitudes inválidas. |
| No convergencia | Presupuesto de refinamientos/evaluaciones insuficiente; fallo independiente de recuperación en voladizo aun con compatibilidad convergida. No devuelve una solución parcial. |
| Carga nula | R/v/θ nulos; no se omite la validación de EI ni se divide por una carga de referencia nula. |

No se aumentaron tolerancias ni se cambiaron esperados de tests existentes. La primera ejecución nueva dio 49 aprobadas; se añadieron siete casos de contrato (salida compleja/forma, excepción y posiciones inválidas), y la focalizada final dio **138 aprobadas, 2 xfail**, cero fallos en 0,85 s.

### 21.5 Estudio de refinamiento de la API

Se ejecutó adicionalmente el mismo benchmark lineal con tolerancias progresivamente más exigentes, referencia analítica idéntica y posiciones 300/900. En este estudio `atol_R=100·rtol` kgf, `atol_v=rtol` mm y `atol_θ=rtol/100` rad; el resto de parámetros no cambia. No se usan estos valores para relajar las pruebas anteriores.

| rtol | Nivel compatibilidad / recuperación | Error máximo R respecto de referencia (kgf) |
|---:|---|---:|
| 10⁻⁵ | 5 / 4 | 3,006669687·10⁻⁷ |
| 10⁻⁷ | 7 / 6 | 1,177184572·10⁻⁹ |
| 10⁻⁹ | 8 / 8 | 7,356959486·10⁻¹¹ |
| 10⁻¹¹ | 10 / 9 | 1,847411113·10⁻¹³ |

Todos convergieron. El descenso confirma este caso suave y termina próximo al redondeo; no es una cota para cualquier perfil. La prueba independiente de §20 sigue verificando el orden asintótico y el comportamiento no asintótico de las primeras mallas. Para perfiles discontinuos declarados se integran tramos separados; no se suaviza el salto. No se afirma que una frontera omitida, una función oscilatoria no resuelta o un perfil patológico queden certificados por comparar dos mallas.

### 21.6 Integración pendiente y validaciones finales

**Motor disponible y validado en los benchmarks anteriores; integración de F03 pendiente.** Ninguna ruta activa importa este módulo. Los dos xfail originales siguen usando `solve_reactions_3support` constante y la deformación vigente, por lo que se conservan. Agregar esta API no corrige sus recorridos ni el modo equivalente.

Antes de conectarla a la aplicación quedan las decisiones de §20.5: familias que adoptan apoyos rígidos ideales; suspensión/reparto/contacto; tratamiento explícito del equivalente con reacciones impuestas; significado físico de precurvatura/asientos; colaboración de elementos; perfiles incompletos/extrapolación/dominio. También falta la extracción de EI fuera de widgets y la propagación de revisión/invalidez a búsqueda, UI y DOCX (§20.7). Los otros hallazgos clasificados en §20.8 conservan su estado.

Validaciones: .venv existente, RTK, Qt offscreen, `pytest.main` equivalente a `python -m pytest`, `--noconftest -p no:cacheprovider --basetemp <temporal externo> -q --tb=short`, `PYTHONDONTWRITEBYTECODE=1` y MPLCONFIGDIR externo. Se conserva el motivo de omitir conftest: no escribir su cache de pruebas dentro del proyecto. No se instalaron herramientas ni se cambiaron fixtures.

Para reproducir la focalizada, usar el comando de §20.10 agregando `tests/test_variable_ei_api.py` a su lista de archivos. Para la suite general, omitir la lista. Los fallos conocidos se mantienen como xfail estrictos; no se usa `--runxfail` para declarar aprobada la general.

| Validación | Resultado |
|---|---|
| General inicial | 443 aprobadas, 2 xfail, cero fallos; 224,82 s. |
| Focalizada final | 138 aprobadas, 2 xfail, cero fallos; 0,85 s. |
| General final | **499 aprobadas, 2 xfail estrictos, cero fallos**, 226,22 s; sin skips ni XPASS inesperados. |
| Huella mecánica | Las 62 rutas conservan geometría, cargas y 31 muestras V/M por caso: `cb2e0d12310d9067b0243cc12ea504de0833b1ce8599b54ddeaad6890db34dce`, idéntica al inicio. |
| Aislamiento de API | Búsqueda de símbolos y análisis AST de imports en `src`: ninguna ruta existente importa el módulo nuevo. |
| Git y sintaxis | Revisados `git status`, `git diff --stat`, `git diff --name-only` y `git diff --check`; sin errores de whitespace. AST válido en ambos archivos nuevos. Avisos LF/CRLF preexistentes, sin convertir archivos. |
| Conservación | **112 de 113 archivos iniciales idénticos**; solo cambió este plan y se agregaron módulo/test. Ningún archivo eliminado. HEAD/rama, código previo, auditorías, fixtures y backups conservados. |

La cuenta es **443+56=499 aprobadas**, con los dos xfail de integración F03 sin modificar. El diff contra HEAD sigue incluyendo los doce cambios versionados anteriores; los archivos de esta etapa son no versionados y se revisaron también directamente mediante contenido, AST, whitespace y huellas. No se cambiaron las referencias independientes anteriores, ni se retiró una marca de fallo por el solo hecho de disponer de una función nueva.

No se realizaron commit, push, merge ni rebase. La nueva API no establece una validación estructural completa ni un modelo de suspensión para vehículos.

## 22. Extracción del perfil longitudinal, sin activar EI variable

### 22.1 Estado inicial y alcance

**2026-11-16, rama main, HEAD f04813e71cc7817851c91b321874cd39fe46b1de.** El commit no incluye las correcciones locales de §§15–21. Se registraron SHA-256 de los **115 archivos iniciales no ignorados**, incluidos auditorías, pruebas, ejecutable y backup ajenos. Se respetaron AGENTS.md, RTK global y las skills locales RTK-Codex/Caveman. No se intentó limpiar la carpeta temporal cuya eliminación fue rechazada.

Antes de sustituir el consumidor se ejecutó la suite: **499 aprobadas, 2 xfail estrictos, cero fallos, 230,88 s**. La huella de las 62 rutas actuales siguió siendo `cb2e0d12310d9067b0243cc12ea504de0833b1ce8599b54ddeaad6890db34dce`. También se capturaron perfiles, deformaciones y verificaciones; V/M por sí solo no valida esta extracción.

Se extrajo la construcción geométrica y la evaluación longitudinal. No se alteraron fórmulas de sección, materiales, reglas de colaboración, apoyos, cargas, precurvatura, búsqueda, persistencia ni generación del DOCX. El solver variable de §21 y sus tests anteriores permanecen intactos. **F03 sigue parcialmente pendiente: disponer del perfil no integra el modelo hiperestático en la aplicación.**

### 22.2 Fuente única y consumidores

Nuevo módulo puro `sections/longitudinal_profile.py`:

| Símbolo | Responsabilidad |
|---|---|
| `SectionGeometry` (:72) | Dataclass congelada de espesores de alas, número de vigas y opciones geométricas efectivas. Construye las mismas ISection/CompositeSection. |
| `build_web_rects` (:37) | Helper de alma simple/doble trasladado, conservando posición, etiquetas y errores. La UI lo importa también para preview. |
| `SectionStation` (:251) | Posición, altura libre de alma, espesor, flag de doble alma y distancia a su cara interior. Dataclass congelada. |
| `LongitudinalSectionProfile` (:260) | Copia estaciones/diagnósticos a tuplas; filtra y ordena estaciones; evalúa geometría y propiedades sin widgets. |
| `section_at` (:314), `inertia_mm4` (:320) | Sección en una coordenada e inercia del conjunto para consultas vectoriales, respectivamente. La primera expone las propiedades existentes mediante `props_mm()`. |
| `breakpoints_mm` (:290) | Estaciones válidas más origen/extremo del chapón activo: puntos donde puede cambiar la expresión, aunque no siempre exista un salto de I. |
| `prepare_ei` (:337) | Preparación explícita y estricta de un EIProfile. Importación diferida del contrato de §21; no llama a su solver. |

La UI captura valores en `SectionCheckPanel.section_geometry_snapshot` y `section_profile_snapshot` (`ui/section_check_panel.py:2210,2228`). La captura recoge números y flags, **no closures ni referencias a widgets**, y no pasa por export_state/import_state: evita normalizaciones/defaults propios de persistencia. Los contenedores de entrada se copian, y tanto geometría como estaciones están congeladas.

`build_inertia_profile_mm4` (:2251) valida el contrato F09 y delega en la instantánea. `_make_section` (:1159), `_make_base_section` y los helpers de componentes delegan en SectionGeometry; por ello verificación, preview y el panel privado de exportación utilizan la misma construcción geométrica. La conversión de pulgadas y las constantes geométricas trasladadas también tienen una sola implementación. Se mantienen los nombres importables anteriores de helpers y constantes que usan los tests.

No se cambió `main_window._compute_deflection_result`: todavía solicita I al panel y ejecuta la deformación vigente. Tampoco se cambió la actualización diferida ni se introdujo un cache persistente. El cache por geometría sigue limitado a una evaluación de la instantánea.

### 22.3 Contrato A: comportamiento vigente conservado

**Confirmado por código y por las comparaciones de §22.6.**

- **Datos globales:** alas de ancho fijo 5 in = 127 mm; espesores superior/inferior en pulgadas. Número de largueros actual: 2. Altura de bastidor, piso y chapón se capturan en mm; refuerzo de bastidor se convierte desde pulgadas.
- **Estaciones:** filas incompletas no aportan una sección; alturas no positivas y errores al construir propiedades se omiten como antes. Ahora sus diagnósticos quedan en la instantánea para el contrato estricto. Una fila completamente vacía y sin doble alma activa sigue siendo opcional.
- **Orden/repeticiones:** se ordena por x. En posiciones repetidas gana la última fila válida. Una fila inválida posterior no elimina una válida anterior.
- **Interpolación:** altura libre y espesor del alma se interpolan linealmente entre estaciones. Se reconstruye la sección y después se calcula I; **no se interpola I**. Alas y parámetros globales no varían longitudinalmente.
- **Doble alma:** flag escalonado en [x_i,x_{i+1}), con la opción derecha exactamente en x_{i+1}. Su distancia se interpola solo si ambas estaciones son dobles; en otro caso se mantiene la de la estación izquierda. Conserva la comprobación d≥0 y d+t_web≤b_f/2.
- **Chapón:** activo en **0≤x≤largo**, incluido el extremo. No se suaviza su terminación ni se deriva de las estaciones. Largo ausente/no positivo: sigue omitiéndose en geometría legacy, con el diagnóstico existente de la verificación; no se inventa un largo.
- **Extrapolación legacy:** altura, espesor y opción discreta de la estación extrema más próxima; una única estación válida puede definir todo el perfil consultado. Los límites propios del chapón siguen aplicándose independientemente. Consulta vacía o ausencia de estaciones válidas devuelve None.
- **Bastidor/piso:** se conserva la exclusión cuando el contexto ya los declara incluidos en la geometría base. El refuerzo solo participa con bastidor efectivo; mantener su checkbox seleccionado sin bastidor no agrega material.
- **Propiedades:** se reutilizan sin modificar `ISection.props_mm`, `CompositeSection.props_mm` y `SectionRect` de `sections/i_section.py`. Se preservan orden y etiquetas de rectángulos, centroides y eje de inercia. El refuerzo de bastidor conserva la altura entre alas que evita contar nuevamente las intersecciones.

El validador manual F09 sigue bloqueando texto inválido antes de calcular. La captura agrega diagnósticos sin convertir una fila omitida en una nueva estación ni cambiar los defaults de estudios guardados.

### 22.4 Contrato B: preparación explícita para EI variable

Uso interno ilustrativo, **no conectado a ninguna ruta de UI/búsqueda/DOCX**:

~~~python
from semi_beam.sections.longitudinal_profile import (
    SectionGeometry, SectionStation, LongitudinalSectionProfile,
)

snapshot = LongitudinalSectionProfile(
    SectionGeometry(t_top_in=0.5, t_bot_in=0.5),
    (SectionStation(0, 450, 0.25), SectionStation(1200, 450, 0.25)),
)
rigidity = snapshot.prepare_ei(E_kgf_mm2=21000, domain_mm=(0, 1200))
# Solo el futuro llamador autorizado elegiría el modelo y EITolerances,
# y llamaría solve_three_support_variable_ei(..., rigidity=rigidity, ...).
~~~

El adaptador exige:

1. Dominio finito creciente declarado, cubierto por al menos dos estaciones distintas. **No autoriza la extrapolación legacy**, ni fabrica una segunda estación para completar cobertura. Puede declararse un subdominio; ese recorte no elimina diagnósticos de filas inválidas del snapshot.
2. Ausencia de omisiones/errores registrados. E positivo finito, dimensiones activas positivas finitas, coordenadas finitas y distancias de doble alma válidas. Chapón activo sin largo es error. Las opciones inactivas no agregan material.
3. Validación de geometría interpolada en fronteras, límites laterales y puntos interiores; comprobación de EI positivo y finito. El EIProfile de §21 comprueba también cada evaluación posterior. Se rechaza overflow al formar EI; no se devuelve infinito.
4. Evaluación restringida al dominio declarado, incluso al invocar directamente el evaluador. La salida conserva la forma de la consulta, incluidas consultas escalares, vacías y matrices.
5. Declaración de cambios conocidos: estaciones y cortes de chapón dentro del dominio. El adaptador no crea una malla gráfica ni elige tolerancias del solver: se pasan explícitamente mediante EITolerances en la futura llamada.

Las excepciones son ValueError; cuando el evaluador geométrico falla, EIProfile conserva la causa original encadenada. Las dimensiones lineales y las opciones discretas son las del contrato A; el contrato B es más estricto respecto de cobertura/datos inválidos, no un modelo de sección diferente.

**Dominio y física:** disponer de estaciones que cubran el dominio no certifica que representen correctamente el vehículo. La API de §21 requiere cubrir toda la viga [0,L] para recuperar deformación, incluidos voladizos; la compatibilidad integra entre apoyos exteriores. Declarar solo ese intervalo interior no habilita resolver la deformación completa. No se eligieron extrapolaciones físicas, E de materiales, rigideces de suspensión ni hipótesis de contacto.

### 22.5 Unidades, alcance y referencias independientes

La captura no extrae E de los widgets de materiales. El consumidor vigente sigue usando **E=21000 kgf/mm²** desde deflection_params. Los materiales continúan definiendo resistencias admisibles, no este módulo.

\[
t_{\rm mm}=25.4\,t_{\rm in},\qquad
EI_{\rm kgf\,mm^2}=E_{\rm kgf/mm^2}\,I_{\rm mm^4}.
\]

ISection representa un larguero. El perfil multiplica su I por n_beams (actualmente 2). CompositeSection ya contiene los dos largueros y los componentes efectivos: su multiplicador es **1**. No se agrega otro reparto en prepare_ei. M y cargas de la API se interpretan sobre ese mismo conjunto; el adaptador no puede comprobar el alcance físico de cargas que no recibe.

La verificación conserva I_cm4=I_mm4/10^4 y M_kgfcm=M_kgfmm/10. No se introduce conversión por g ni se reinterpretan masas como fuerzas.

Referencia geométrica independiente: dos I simétricas, b=127 mm, t_f=12,7 mm, h=450 mm y t_w=6,35 mm:

\[
I_{\rm conjunto}
=2\left[2\left(\frac{b t_f^3}{12}
+b t_f\left(\frac h2+\frac{t_f}{2}\right)^2\right)
+\frac{t_w h^3}{12}\right]
=441835181.521333\ {\rm mm^4}.
\]

Con E=21000, EI=9.278538811948×10^12 kgf·mm². La nueva prueba de unidades contrasta esa fórmula, el factor de conjunto y la equivalencia de tensión en mm/cm; no utiliza props_mm para obtener el esperado.

Integración **solo desde tests** con la viga de §20: L=1200 mm, q=0,1 kgf/mm, apoyos 0/600/1200, rígidos bilaterales, sin asientos ni precurvatura. Se reutilizan sin alterar las primitivas polinomiales/logarítmicas independientes de `test_variable_ei_reference_proposal.py`.

| Perfil preparado | Reacciones ejecutadas [kgf] | Error máximo R frente al analítico | Error máximo v / θ | Residuo central [mm] |
|---|---|---|---|---|
| Constante, I anterior | 22,5; 75; 22,5 | 8,53×10^-14 | 1,13×10^-18 mm / 1,49×10^-21 rad | 2,38×10^-20 |
| I/I0=1+3x/L | 22,191335965187; 75,617328069626; 22,191335965187 | 7,35×10^-11 kgf | 9,36×10^-13 mm / 7,11×10^-15 rad | 4,86×10^-13 |

Para el segundo benchmark se mantienen altura/alas simétricas y se calcula algebraicamente el espesor final de alma, pues I es afín en ese espesor. Es una instantánea numérica interna para reproducir exactamente la referencia 1+3x/L; **no añade ese espesor al catálogo de UI**. Se usan las tolerancias justificadas de la API: 10^-7 kgf + relativo 10^-9 para R, 10^-8 mm para v y 10^-10 rad para θ. No se ajustaron a estos resultados.

### 22.6 Conservación antes/después y cobertura

Nuevo `tests/test_longitudinal_profile_ui.py`: **20 casos**; 16 de caracterización escritos y ejecutados antes de sustituir producción, más instantánea independiente de ediciones, fila incompleta, chapón sin largo y prueba de delegación que prohíbe preparar/resolver EI variable desde el consumidor actual.

La captura usa las 16 combinaciones booleanas de bastidor, piso, chapón y refuerzo, con alas 1/2 y 3/8, estaciones ingresadas 3000/1000/2000/3000 mm (la última reemplaza la primera), alturas 300/450/375/325, espesores 3/16–1/4–5/16–3/16 y doble alma en 1000/2000 con distancias 20/35 mm. Evalúa 12 coordenadas desde −1 hasta 4000, incluidos ambos lados de 2000/3000. El chapón termina en 2000.

También captura 600 valores de **cada** magnitud v_elástica, θ y v_total para M=0,1 x(4000−x)/2, E=21000 y apoyos 0/4000, además de las cifras escalares de verificación en x=2000, M=125000 kgf·cm. Las **16 huellas completas fueron idénticas antes/después**, incluidos los 28.800 valores de deformación/giro/geometría total. Se preservan ejemplos numéricos en tests, con rtol=10^-13 y atol=10^-15 mm para desplazamientos; las inercias y FS usan rtol=10^-13 sin margen absoluto.

Ejemplos de las capturas (v en el índice 300, x=2003,338898 mm):

| Componentes globales efectivos | v_elástica [mm], antes = después | FS, antes = después |
|---|---:|---:|
| Sin componentes globales opcionales | −0,049707070233741 | 34,00501399446073 |
| Chapón | −0,042540674482795 | 45,53160565102272 |
| Bastidor + piso + chapón + refuerzo | −0,025631519263516 | 62,99456300801629 |

**Estas capturas acreditan conservación, no corrección física.** Las pruebas analíticas de sección doble T, centroides, unión de rectángulos y taper en `test_composite_section_geometry.py` siguen vigentes. En tres casos se reemplazó el spy del antiguo método widget por consulta a `snapshot.section_at`; no se cambió ningún esperado ni tolerancia. Una prueba nueva verifica además que el consumidor efectivamente delega.

Nuevo `tests/test_longitudinal_profile.py`: **36 casos** de contrato puro, proceso sin QApplication/PySide6/matplotlib, congelamiento/copia de datos, unidades, alcance, cortes y límites laterales, duplicados, cobertura, E/dimensiones/filas inválidas, overflow y los dos benchmarks de integración anteriores. No se instala ningún solver ni dependencia adicional.

### 22.7 Limitaciones detectadas y pendientes

Se conserva una limitación geométrica preexistente: dos estaciones individualmente válidas no garantizan que toda su interpolación sea construible. Ejemplo reproducido: doble alma a x=0, h=450, t=1/4 in, d=50 mm; estación simple a x=1200, h=450, t=5/8 in. Cerca del extremo derecho se mantiene la doble alma izquierda mientras crece t, por lo que d+t supera 127/2. La evaluación legacy en x=1100 levanta DoubleWebGeometryError; el adaptador estricto también rechaza el perfil, conservando la causa. La regla y la validación de rectángulos son las trasladadas del código anterior; **no se corrigió la interpolación ni se inventó una transición**. El test de contrato incluye una variante con espesor final 1 in, exclusivamente interna, para ejercitar ese rechazo.

Siguen pendientes la decisión física y la conexión de EI con reacciones en tres apoyos, el tratamiento de reacciones impuestas, suspensión/contacto, precurvatura y los demás hallazgos de §20.8. Los dos xfail de F03 continúan probando rutas que no usan el solver variable y no se retiraron.

Para integrar después:
1. Decidir explícitamente familias/modelo físico y alcance de la deformación del modo equivalente.
2. Capturar cargas, apoyos, geometría y E en una misma revisión; resolver cobertura incompleta mediante información del usuario, sin extrapolación silenciosa.
3. Pasar el perfil y tolerancias al solver únicamente en rutas autorizadas.
4. Invalidar reacciones/V/M/búsqueda/verificaciones/exportación cuando cambie una sección relevante para compatibilidad; evitar combinar revisiones.
5. Validar las rutas integrales antes de retirar los xfail. Esta extracción no certifica el modelo del vehículo.

### 22.8 Validaciones y archivos

Comandos: entorno .venv en PATH, PYTHONDONTWRITEBYTECODE=1, QT_QPA_PLATFORM=offscreen. Se ejecutó pytest mediante `rtk proxy python -B -` y `pytest.main`, equivalente a python -m pytest, con `--noconftest -p no:cacheprovider --basetemp <temporal externo> -q --tb=short`. MPLCONFIGDIR también fue temporal externo; se evita el conftest que crea .pytest_tmp en el repositorio. No se tocaron caches del proyecto.

Focalizada: los dos archivos nuevos, `test_composite_section_geometry.py`, `test_section_check_panel.py`, `test_section_preview_renderer.py` y `test_section_preview_performance.py`. General: toda la suite, con captura de las 62 rutas mediante el mismo hook de etapas anteriores.

| Validación | Resultado ejecutado |
|---|---|
| Suite inicial | 499 aprobadas, 2 xfail estrictos, cero fallos; 230,88 s. |
| Caracterización contra código anterior | 16 aprobadas; 2,45 s, antes de sustituir el consumidor. |
| Focalizada final | 113 aprobadas, cero fallos; 8,56 s. |
| Suite completa final, Qt offscreen | **555 aprobadas, 2 xfail estrictos, cero fallos**; 228,89 s, exit 0. Sin skips ni XPASS inesperados. |
| 62 rutas mecánicas | Geometría, acciones y 31 muestras V/M por ruta: misma huella inicial/final. |
| 16 perfiles y deformaciones | Misma huella por caso para I, 600 muestras de cada campo y cifras de verificación, incluso tras la última adaptación. |
| Contrato sin Qt | Construcción, evaluación y preparación EI en proceso independiente sin cargar PySide6 ni matplotlib. |
| Inspección AST y búsquedas | Ningún llamador de solve_three_support_variable_ei en src; prepare_ei no se llama desde UI, búsquedas o DOCX. |
| Git | status, diff --stat, diff --name-only y diff --check revisados; sin errores de whitespace. Los tres archivos nuevos también pasan parseo AST y comprobación de whitespace. |
| Conservación de archivos | **112 de los 115 archivos iniciales idénticos**: solo cambian este plan, section_check_panel.py y test_composite_section_geometry.py. Tres archivos nuevos autorizados. |

El total final es **499+36+20=555**, con los mismos dos xfail de integración F03. La huella mecánica final es `cb2e0d12310d9067b0243cc12ea504de0833b1ce8599b54ddeaad6890db34dce`. Los cambios globales contra HEAD incluyen intervenciones anteriores; no se atribuyen a esta extracción.

Durante desarrollo se corrigió una referencia incorrecta al timer en el teardown del test nuevo (16 aserciones ya pasaban), se adaptaron los tres spies mencionados y se agregó el argumento obligatorio EITolerances en dos tests nuevos. No fueron discrepancias mecánicas ni se cambiaron sus esperados para aprobar.

Archivos de esta etapa: nuevo módulo puro; adaptación de `ui/section_check_panel.py`; dos tests nuevos; adaptación de `tests/test_composite_section_geometry.py`; esta actualización del plan. Ningún otro archivo inicial cambió de contenido respecto del comienzo de esta etapa. Las auditorías originales, backups y correcciones locales anteriores se conservan. No se hicieron commit, push, merge ni rebase.

## 23. Integración optativa de tres apoyos rígidos con EI variable

### 23.1 Alcance autorizado y estado inicial

**2026-11-16, main, HEAD f04813e71cc7817851c91b321874cd39fe46b1de**, con las correcciones de §§15–22 sin commit. Se registraron huellas de **118 archivos iniciales no ignorados** y se leyeron instrucciones, skills locales, plan, pestaña de cálculo, perfil, API, renderizadores, persistencia y exportación.

Esta etapa activa el motor de §21 **solo** mediante la opción **“Tres apoyos rígidos — EI variable”**, dentro de **Cálculo y verificación → 3 apoyos → Modelo de cálculo**. **Modelo histórico permanece predeterminado.** No se activa en Acoplado, Semirremolque, Bitren, modo equivalente, dos apoyos ni búsquedas.

La ejecución inicial no confirmó literalmente “555 aprobadas”: produjo **554 aprobadas, 2 xfail y 1 fallo**, 221,53 s. El fallo fue el test de equivalencia semántica de dos DOCX: una exportación quedó fechada 16:04 y la siguiente 16:05. Las cifras/objetos del estudio ya coincidían; falló la comparación de la fila “Fecha”. Se corrigió únicamente el test para excluir esa fila de metadatos, conservando la comparación de todas las demás filas, párrafos, cifras y datos de gráficos. No se modificó la fecha productiva ni se toleró una discrepancia mecánica.

La huella inicial de las 62 rutas históricas fue nuevamente `cb2e0d12310d9067b0243cc12ea504de0833b1ce8599b54ddeaad6890db34dce`.

### 23.2 Modelo, controles y contrato numérico

La opción representa una **viga continua Euler-Bernoulli lineal, con tres apoyos verticales rígidos bilaterales, giros libres, sin asientos ni deformaciones iniciales impuestas**. No certifica suspensión, contacto unilateral, uniones ni geometría de montaje.

Se conserva el ingreso vigente: x_k y x_t; x_d=x_t−offset. Los rangos del editor offset no se amplían (3075–4000 mm). En esta opción esas tres posiciones son fijas. Los campos x_t_min/x_t_max pertenecen a búsqueda, quedan deshabilitados y no condicionan el cálculo directo. El solver exige 0≤x_k<x_d<x_t≤L, cargas dentro de [0,L] y cobertura de rigidez en toda esa longitud.

Ambos botones de búsqueda quedan deshabilitados, con explicación visible y tooltip. También hay un guard en _start_search para impedir invocación programática incompatible. Una búsqueda histórica que estuviera en curso al activar el modelo se cancela; un resultado tardío no se aplica al modelo nuevo. Al desactivar la opción se recuperan los controles históricos sin modificar criterios de búsqueda. En dos apoyos el selector queda inactivo y se explica que se usa el modelo histórico; su selección almacenada no se ejecuta allí.

`SemiTrailerReactionsTab._recompute_now` (`ui/reactions_tab.py:1107`) captura `section_profile_snapshot()`, prepara el EIProfile estricto con **E=21000 kgf/mm²** (deflection_params vigente) y llama una vez a solve_three_support_variable_ei con EITolerances explícitas. El material de resistencia no se convierte en E. Se conservan las unidades y el alcance del conjunto completo de §22, sin un factor adicional de dos.

El muestreo solicitado contiene 600 coordenadas en [0,L]. El solver incorpora además apoyos, cargas y cambios de rigidez; la solución de reacciones no depende de esa malla de dibujo. Se mantienen sin cambios la cuadratura adaptativa, sus presupuestos, tolerancias, convenciones ΔM=−C y recuperación compatible de §21.

**Validaciones:** no se completan estaciones, no se extrapola y no existe fallback a EI constante. Una cobertura insuficiente informa el intervalo disponible y [0,L] requerido, incluidos voladizos. Los datos incompletos conservan los diagnósticos del snapshot; los errores numéricos siguen el contrato F09. Si una geometría interpolada falla, el adaptador agrega la coordenada del probe inválido y conserva su causa, sin cambiar ninguna regla geométrica. Así se identifica también la limitación de doble alma de §22.7; un perfil afectado no se presenta como validado.

### 23.3 Un resultado para pantalla, verificación y DOCX

Se amplía **ReactionsPlotState** únicamente con dos campos opcionales: `variable_result` y `section_profile`. En las rutas históricas ambos permanecen None.

| Consumidor | Fuente en la opción nueva |
|---|---|
| Reacciones y residuos | VariableEIResult.reactions de la ejecución compatible. |
| Cuerpo libre | Cargas capturadas y esas mismas reacciones; vínculos activos del caso fijo. |
| V/M y notas de extremos | VariableEIResult.diagram, sin otra resolución. |
| Deformación elástica y giro | VariableEIResult.elastic; no se llama al integrador antiguo de la UI. |
| Verificación por estaciones | Proveedores M/10 y V del mismo diagrama. Se conserva la construcción geométrica, materiales y redondeos vigentes del verificador. |
| Figuras del DOCX | Los renderizadores existentes reciben explícitamente el diagrama y el resultado compatible capturados. |
| Resumen de deformación del DOCX | Contexto numérico con tipo elastic_variable_ei, residuos, unidades, hipótesis y diagnósticos de esa ejecución. |

`main_window._plot_reactions_tab` (:2351), `_deflection_summary_text` (:2175), `renderer_vm.render_deflection` (:240) y `SectionCheckPanel.set_deflection_context` (:681) distinguen explícitamente VariableEIResult de la deformación histórica. La gráfica se titula **Deformación elástica — EI variable**; no suma 30 sin(πx/L), no dibuja un límite geométrico heredado y no fuerza el tercer cero.

Se informa **máximo |v| muestreado**, no un extremo global certificado. **El límite de flecha queda “No evaluado”**: no se inventa un admisible ni se deduce cumplimiento de la convergencia. Los FS de sección conservan su significado propio. Una reacción negativa se mantiene, se identifica expresamente en notas/contexto y requiere un vínculo que resista ese sentido; no se recorta ni se convierte en aceptación de contacto.

Las verificaciones siguen siendo las de las filas existentes, con la política geométrica de §22 y las limitaciones discretas/redondeos de F11. No se incorpora una verificación longitudinal continua ni se declara confiabilidad estructural general.

### 23.4 Invalidación y actualización

La selección de modelo, cargas y apoyos sigue el debounce existente de 180 ms. Los cambios de geometría de sección ahora también solicitan una resolución completa **solo cuando esta opción está activa**. Los cambios sucesivos coalescen en el mismo timer. La bandera _solving impide que la normalización/actualización interna de resultados produzca ciclos de señales; recompute_now cancela la solicitud diferida que acaba de atender.

En esta rama se invalidan de inmediato estado, reacciones, diagrama, resultados de sección y resumen elástico. La señal solution_invalidated limpia el canvas activo; no quedan curvas anteriores presentadas como actuales mientras se espera el cálculo. El evento de solución posterior usa el redibujado existente.

Si faltan datos, hay valores inválidos o no converge, no se conserva un resultado anterior vigente. Se muestra el motivo; exportar falla antes de solicitar destino. No se usan sleep ni processEvents como garantía productiva de consistencia. La prueba de coalescencia dispara explícitamente el timeout de Qt y verifica una sola llamada al solver para varias ediciones.

### 23.5 Exportación y persistencia

**DOCX:** `main_window._export_reactions_memoria_docx` (:2790) finaliza la edición, valida y resuelve antes de capturar el estado. Copia el panel de verificación con el mecanismo F05/F06 existente. Los diálogos posteriores pueden cambiar el estudio visible, pero el documento conserva el resultado y panel capturados. No se usan capturas del canvas previo.

El documento identifica el modelo, hipótesis, unidades, convergencia, residuo de compatibilidad y diferencias estimadas por refinamiento. Las presenta como **estimaciones, no cotas rigurosas de error**. Figura, sección de flecha y base teórica se rotulan para deformación elástica; no contienen la fórmula de aceptación mediante convexidad ni un “Cumple” de flecha inventado. El formato general, tablas y generador se conservan. Las capacidades de entrada siguen separadas de reacciones calculadas y cargas aplicadas.

**Persistencia:** único metadato nuevo: `tabs.reacciones.reaction_model`, con identificadores estables `historical` y `rigid_variable_ei`.

- Sin dato nuevo, incluido un estudio sin bloque reacciones, se recupera **historical**.
- Un estudio con la selección nueva se guarda con **version=2**, incluso si temporalmente está en dos apoyos y esa selección está inactiva. No se pierde la elección.
- Un estudio histórico puede seguir guardándose en versión 1. No se convierten cargas ni geometría.
- `services/study_storage.required_study_version` (:13) valida los identificadores y promueve a versión 2 al guardar cuando corresponde.
- El lector acepta 1 y 2, rechaza identificadores desconocidos y rechaza un archivo que declare versión 1 pero reclame el modelo nuevo.
- El lector antiguo tiene máximo 1 y rechaza un estudio versión 2: **no se afirma compatibilidad de ese archivo con versiones anteriores del programa**. Se verificó su condición de rechazo y se probó con el mismo techo de versión.
- Se serializan solo números, opciones y strings existentes/nuevos; no se guardan resultados, evaluadores, closures ni objetos ejecutables.

No se reescribieron estudios del usuario. La prueba de ida/vuelta usa archivos temporales y conserva tanto la elección como el resultado tras recargar.

### 23.6 Referencia independiente y reproducciones

Nuevo archivo `tests/test_variable_ei_ui.py`, **20 casos** parametrizados. Referencia acotada a una viga de L=8000 mm, q=0,1 kgf/mm y apoyos 0/4000/8000 mm; E=21000 kgf/mm². Alas simétricas b=127 y t_f=12,7 mm, h=450 mm; t_web=6,35 mm constante o lineal hasta 12,7 mm. Estas dimensiones están disponibles en UI; la estación central usa 3/8 in para el caso variable.

I se obtiene por la fórmula analítica de dos perfiles I de §22.5. El oráculo usa cortes explícitos:

\[
M_0(x)=q x(L-x)/2,\qquad
m(x)=
\begin{cases}-x/2,&x<L/2\\-(L-x)/2,&x\geq L/2,\end{cases}
\]
\[
R_d=-\frac{\int_0^L M_0m/EI\,dx}{\int_0^L m^2/EI\,dx},\quad
R_k=R_t=(qL-R_d)/2,
\]
\[
M=R_kx-qx^2/2+R_d\langle x-L/2\rangle,\quad
V=R_k-qx+R_dH(x-L/2).
\]

El desplazamiento y giro se obtienen integrando esa curvatura con dos constantes para v(0)=v(L)=0. El oráculo utiliza **Gauss-Legendre de 64 puntos por vano**, contrastado con 32, sin llamar al evaluador de momentos, perfil geométrico ni solver auditado para producir esperados. Es un benchmark fijo, no un segundo motor de la aplicación. La comparación 32/64 usa rtol=10^-11 y atol=10^-10; la implementación productiva sigue usando su Gauss de dos puntos con refinamiento.

| Caso ejecutado | R_k / R_d / R_t [kgf] | Error máximo R | Error máximo M [kgf·mm] | Error máximo v [mm] / θ [rad] | Residuo central [mm] |
|---|---|---:|---:|---:|---:|
| EI constante | 150 / 500 / 150 | 1,71×10^-13 | 4,66×10^-10 | 1,60×10^-16 / 8,31×10^-20 | 8,33×10^-17 |
| Alma lineal 1/4→1/2 in | 149,951434801458 / 500,097130397085 / 149,951434801458 | 4,55×10^-12 | 9,09×10^-9 | 4,53×10^-15 / 1,83×10^-18 | −4,54×10^-15 |

Los esperados independientes del segundo caso son 149,951434801455 / 500,097130397089 / 149,951434801455 kgf. El mínimo muestreado elástico cambia de −0,014943311598 a −0,014351876253 mm. Las reacciones históricas de EI constante no se alteran por habilitar otra opción.

Tolerancias: R 10^-7 kgf + relativo 10^-9; M 10^-5 kgf·mm + relativo 10^-9; v 10^-8 mm y θ 10^-10 rad, coherentes con §21. No se aumentaron tras observar resultados. La verificación de filas conserva la cuantización histórica de M de 0,01 kgf·cm (F11); la prueba de exportación admite solo medio paso de ese formato, sin atribuirlo al error del solver.

Cobertura nueva:
- EI constante/variable de extremo a extremo; equilibrio, V/M, campos elásticos y tres ceros dentro de tolerancia.
- Edición de sección: invalidación inmediata de cifras/figuras y una resolución diferida que actualiza R y deformación.
- Perfil vacío, fila incompleta, cobertura insuficiente, doble alma inválida y texto numérico rechazado: sin solución/exportación obsoleta.
- Presupuesto de cuadratura insuficiente: no convergencia explícita, sin fallback y sin archivo exitoso.
- Cambio de modelos; dos apoyos y ausencia del selector en las tres unidades; botones/guard de búsqueda.
- Reacción negativa conservada y limitación física explícita.
- Cinco exportaciones de reproducción: carga, apoyo, sección, edición durante diálogo de destino y edición durante encabezado. Se abre el DOCX real, se comprueban tablas/párrafos/figuras y se espían los objetos exactos recibidos por renderizadores y verificadores.
- Guardado/carga de versión 2, default de estudios antiguos, rechazo de lectores antiguos y metadatos inconsistentes.

### 23.7 Estado de F03, límites y validaciones finales

**F03 atendido en el alcance optativo integrado:** tres apoyos rígidos bilaterales fijos, perfil válido, reacciones y deformación compatibles con el mismo EI(x). **No se declara resuelto para el modelo histórico ni para otras familias.**

Los dos xfail estrictos de `test_reliability_stage1_mechanics.py:155,162` llaman a solve_reactions_3support histórico y a la deformación anterior. Sus causas siguen presentes en esa ruta; se conservaron sin editar ni redirigir hacia la nueva opción. Continúan pendientes las decisiones de suspensión/contacto, reacciones impuestas, montaje/precurvatura, integración con búsqueda y otros hallazgos de §20.8.

Se mantuvieron API matemática, referencias anteriores, fórmulas de sección, materiales y criterios de optimización. El único cambio en engine/variable_ei.py es su docstring de alcance, ahora que existe un consumidor autorizado. El perfil agrega localización del error al diagnóstico, sin cambiar interpolación ni geometría.

Ejecución con .venv, Qt offscreen, bytecode deshabilitado, pytest vía `rtk proxy python -B -` y pytest.main; opciones `--noconftest -p no:cacheprovider --basetemp <temporal externo> -q --tb=short`, MPLCONFIGDIR temporal externo. Equivale a python -m pytest con esas opciones y evita la escritura del conftest dentro del proyecto.

| Validación | Resultado ejecutado |
|---|---|
| Suite inicial | 554 aprobadas, 2 xfail estrictos y 1 fallo de metadatos de fecha en el test DOCX; explicado en §23.1. |
| Focalizada de integración final | **20 aprobadas**, cero fallos; 19,74 s. |
| Focalizada ampliada durante desarrollo | 202 aprobadas y los mismos 2 xfail; 95,57 s. Incluyó exportación, persistencia, API, perfil y mecánica. |
| Suite completa final, Qt offscreen | **575 aprobadas, 2 xfail estrictos, cero fallos**, 242,11 s, exit 0. Ningún XPASS inesperado. |
| 62 rutas históricas | Misma huella inicial/final de geometría, cargas y 31 muestras V/M por ruta: `cb2e0d12310d9067b0243cc12ea504de0833b1ce8599b54ddeaad6890db34dce`. |
| Referencia nueva | EI constante y variable: reacciones, equilibrio, V/M, desplazamiento, giro y compatibilidad dentro de las tolerancias de §23.6. |
| DOCX | Documentos reales temporales: tablas, párrafos, figuras y datos de renderizadores/verificaciones comprobados. No se realizó una inspección visual de paginación en Word. |
| Inspección estática | Parseo AST correcto de los diez archivos Python de esta etapa; único llamador productivo del solver variable en la rama optativa de reactions_tab.py. |
| Git y conservación | status, diff --stat, diff --name-only y diff --check revisados; sin errores de whitespace. **108 de los 118 archivos iniciales idénticos**, diez modificados dentro del alcance y un test nuevo. |

El total final es **555 + 20 = 575**: el test histórico de equivalencia semántica vuelve a aprobar al excluir únicamente la fecha de generación. Los dos xfail de F03 no se retiraron. El diff contra HEAD contiene también etapas anteriores; las huellas por archivo permiten distinguir los cambios de esta integración.

Archivos de esta etapa: reactions_tab.py, main_window.py, section_check_panel.py, renderer_vm.py, memoria_calculo_docx.py, study_storage.py, longitudinal_profile.py (diagnóstico/docstring), variable_ei.py (solo docstring), test_export_state_consistency.py (fecha como metadato), este plan y el nuevo test_variable_ei_ui.py. Se preservan auditorías, backups, ejecutable y cambios locales ajenos. No se tocaron dependencias/configuración ni se intentó limpiar la carpeta temporal previamente rechazada. No se hicieron commit, push, merge ni rebase.

## 24. F15: selección del mejor candidato evaluado en la búsqueda local

### 24.1 Estado verificado y alcance

**2026-11-17, main, HEAD f04813e71cc7817851c91b321874cd39fe46b1de**, con cambios locales acumulados. Se registraron SHA-256 de **119 archivos iniciales no ignorados**. El estado real contiene §23, el selector explícito de EI variable, su ruta compatible y sus pruebas; no se repitió esa integración.

La suite inicial confirmó **575 aprobadas, 2 xfail estrictos y cero fallos**, 245,26 s. La huella de las 62 rutas mecánicas coincide con §23: `cb2e0d12310d9067b0243cc12ea504de0833b1ce8599b54ddeaad6890db34dce`. El resumen automático contradictorio no se tomó como evidencia.

Se inspeccionaron AGENTS.md, RTK y skills locales, auditoría original F15, plan, `engine/optimizer_loads.py`, solvers de reacciones, `ui/reactions_tab.py`, tests de reacciones/confiabilidad/UI y configuración de pytest. **Único cambio productivo:** condición de actualización de feasible_best en search_configuration. No cambian objetivos, factibilidad, ecuaciones, búsqueda real de tándem de las unidades, pasos, presupuestos, UI, persistencia ni exportación.

### 24.2 Contrato vigente reconstruido

Referencias: `src/semi_beam/engine/optimizer_loads.py`: _limit_margin (:71), _evaluate_config (:98), _candidate_variables (:155), search_configuration (:197); `ui/reactions_tab.py`: _SearchWorker.run (:188), _start_search (:1276), _on_search_finished (:1312), _apply_optimizer_solution (:1333).

Para cada reacción calculada R_i y límite positivo C_i, la puntuación es

\[
m_i=(C_i-R_i)/C_i,\qquad s=\min_i m_i.
\]

**Mejor significa mayor s**. No se toman valores absolutos. Un límite ausente, cero o negativo no restringe: su margen es +∞. La factibilidad vigente exige todos los márgenes ≥0, sin tolerancia añadida; distribuidas solapadas producen candidato no factible con s=−∞ y reacciones vacías. Las excepciones al evaluar una alternativa se omiten; errores en la evaluación inicial o del estado corriente se propagan.

Esto **no verifica contacto** ni un mínimo cero de reacción: una reacción negativa puede favorecer el margen. **F07 continúa pendiente**; esta etapa no cambia esa regla ni presenta el candidato como físicamente admisible para un apoyo unilateral.

| Aspecto | Contrato conservado |
|---|---|
| Buscar cumplir límites (maximize_margin=False) | Si el candidato local es no factible, se acepta uno factible o uno de mayor margen. Si ya es factible, solo se acepta otro factible de mayor margen. |
| Buscar mejor margen (maximize_margin=True) | Compara directamente s mediante >. Para resultados del evaluador vigente, factibilidad y signo del margen son coherentes; por eso ambos modos coinciden en los ejemplos, aunque sus ramas expresan prioridades distintas. |
| Retorno | Mejor factible registrado, si existe; de lo contrario mejor candidato evaluado según el criterio vigente, manteniendo feasible=False. |
| Desempate | Comparación estricta, sin epsilon: conserva el incumbente en igualdad exacta. El inicial conserva un empate; si ninguno igualaba antes ese mejor valor, se retiene la primera mejora encontrada en el orden ascendente de la grilla. No se introduce un segundo criterio geométrico. |
| Variables | Posiciones de cargas puntuales/pares; inicio de distribuidas en [0,max(0,L−Lq)]; en tres apoyos también x_t y offset dentro de los rangos declarados. Se conserva el filtro x_k+10^-6 < x_d < x_t−10^-6. |
| Recorrido | Por coordenadas, barrido del intervalo completo; pasos configurados, por defecto 50 y 10 mm; hasta tres pasadas por paso. Cada barrido se apoya en el candidato corriente. |
| Terminación | Sin mejora de best en una pasada, se abandona ese paso y se pasa al siguiente; también termina al agotar las tres pasadas de cada paso. **No hay salida temprana al primer factible**, en ninguno de los modos actuales. |
| Alcance | Mejor entre candidatos efectivamente evaluados, no entre todas las combinaciones. No hay certificado de óptimo global ni de inexistencia de soluciones factibles. |

La cancelación se consulta **antes de cada variable**, después de haber evaluado el estado inicial; no se consulta por candidato. Si se observa, se lanza RuntimeError y el worker emite failed, sin finished_ok ni aplicación de una solución parcial. Se mantiene la limitación temporal existente: una solicitud durante el último barrido puede no volver a consultarse antes del retorno; esta corrección no agrega puntos de cancelación ni garantiza interrupción inmediata. Si no hay variables, no se entra en esos puntos de consulta.

El agotamiento normal de pasadas sí permite devolver el mejor evaluado, con su factibilidad y notas. Es distinto de una cancelación observada. El consumidor muestra “Búsqueda finalizada” como terminación y conserva la nota explícita “No se encontró una configuración factible con la grilla definida” cuando corresponde; no requirió un cambio de mensaje.

### 24.3 Reproducción anterior a la corrección

**Caso analítico de dos apoyos:** L=1000 mm, x_A=0, x_B=1000 mm; carga P1=100 kgf descendente; x inicial=0; C_A=40 kgf, C_B=30 kgf; pasos originales 50/10 mm. En el contrato de etiquetas del motor, P1.value_user=+100 representa esa carga descendente.

\[
R_A=100(1-x/1000),\qquad R_B=100x/1000,
\]
\[
s(x)=\min\{(40-R_A)/40,(30-R_B)/30\}.
\]

La suma de capacidades, 70 kgf, es inferior a 100 kgf: no existe factible bajo esas restricciones superiores. La prueba registra las evaluaciones reales y aplica esas expresiones independientes para seleccionar el máximo; no consulta las variables best/local_best ni _limit_margin para obtener el esperado.

| Resultado | x [mm] | R_A / R_B [kgf] | s | Factible |
|---|---:|---:|---:|---|
| Retorno anterior | 400 | 60 / 40 | −0,5 | No |
| Mejor evaluado, ya existente antes del cambio | 430 | 57 / 43 | −0,43333333333333335 | No |
| Retorno corregido | 430 | 57 / 43 | −0,43333333333333335 | No |

Se ejecutaron **249 evaluaciones por modo**. El barrido grueso deja x=400; el refinamiento encuentra x=430. El óptimo continuo de este ejemplo estaría en x=3000/7≈428,5714 mm, que no pertenece a la grilla: **no se identifica el resultado discreto con ese óptimo**.

**Segundo caso integral, tres apoyos:** L=1000 mm, x_k=0, x_d=500, x_t=1000; rangos de x_t/offset fijados en 1000/500; P1=100 kgf, x inicial=0; límites R_k/R_d/R_t=10/30/10 kgf. Es un benchmark interno del optimizador y su solver real de EI constante; offset=500 no pretende representar el rango de ingreso de vehículos de la UI.

| Resultado | x de carga [mm] | R_k / R_d / R_t [kgf] | s | Factible |
|---|---:|---|---:|---|
| Retorno anterior | 650 | −8,925 / 87,85 / 21,075 | −1,9283333333333326 | No |
| Retorno corregido y mejor evaluado | 320 | 26,5536 / 82,8928 / −9,4464 | −1,7630933333333332 | No |

Se registraron **265 evaluaciones por modo**. El oráculo de selección calcula min(1−R_i/C_i) desde las reacciones registradas, independientemente de los contenedores internos de selección; se comprueba además equilibrio. No es una nueva referencia física del solver de tres apoyos. Las reacciones negativas permanecen visibles y no se recortan (F07).

Antes de editar el motor, el archivo nuevo de pruebas produjo **7 fallos y 14 aprobadas**: fallaban las dos reproducciones reales en ambos modos, dos casos controlados de mejora en una coordenada posterior y el caso de agotamiento de pasadas. Los demás controles ya aprobaban.

### 24.4 Causa raíz y cambio mínimo

Antes se ejecutaba:

~~~python
if feasible_best is None or (local_best.feasible and local_best.min_margin > feasible_best.min_margin):
    feasible_best = local_best
~~~

Cuando era None, se guardaba un local_best no factible. Las mejoras posteriores también no factibles actualizaban best pero no feasible_best. El retorno priorizaba ese primer objeto obsoleto.

Ahora `optimizer_loads.py:270` exige factibilidad en toda la condición:

~~~python
if local_best.feasible and (feasible_best is None or local_best.min_margin > feasible_best.min_margin):
    feasible_best = local_best
~~~

Las responsabilidades quedan separadas sin nuevas estructuras:

- local_best: mejor candidato del barrido corriente.
- best: mejor evaluado según las comparaciones vigentes.
- feasible_best: mejor **factible** registrado, o None.

No cambia la inicialización, la comparación local, best, improved, grillas ni selección final. El comentario añadido explica por qué un no factible debe permanecer únicamente en best.

Se ejecutaron en memoria la función anterior de HEAD —ese archivo no tenía cambios locales iniciales— y la actual, con las mismas clases/evaluadores. Para ambos modos y ambos ejemplos, **la secuencia completa de posiciones, geometría, márgenes, factibilidad y reacciones evaluadas fue idéntica**. Solo difiere el retorno. Huellas SHA-256 de esas secuencias: dos apoyos `f4222dba91693c6c238d2e5cf7adcd58a9e763d134dbe7dcd5b52a85d5a2b408`; tres apoyos `b9d3abc0249a0b1a8aceaeb7de89ccbf75f2476f6881f813511c6d7feb39d864`. Esta comparación caracteriza conservación; la referencia analítica y la selección independiente aportan el esperado correcto.

### 24.5 Pruebas, tolerancias y validación

Archivos nuevos:

- `tests/test_optimizer_loads.py`: 21 casos. Reproducciones reales de dos/tres apoyos, selección controlada entre coordenadas, aparición de factibles después de no factibles, mejora después del primer factible, inicial ya mejor, empates finitos/infinitos, cancelación y presupuesto de pasadas.
- `tests/test_optimizer_loads_ui.py`: 3 casos. Worker y consumidor reales; aplicación del candidato no factible en ambos modos con nota explícita, y cancelación observada sin aplicar estado parcial. Se invoca run sin hilo para verificar señales de forma determinista; no se afirma cobertura de todas las carreras del planificador Qt.

Las posiciones seleccionadas y empates se comprueban exactamente. Para márgenes finitos se usa atol=10^-12 y rtol=0; reacciones analíticas atol=10^-10 kgf; residuos de fuerza/momento <10^-10 kgf / <10^-7 kgf·mm. Son escalas muy superiores al redondeo de operaciones elementales de estos ejemplos, sin tolerancia de factibilidad añadida. No se cambiaron tolerancias para aprobar discrepancias.

El caso controlado de límite de trabajo usa una función de prueba, no un objetivo productivo: −100000+x+y−(x−y)^2/20. El paso grueso no mejora; los tres refinamientos avanzan hasta (50,60). Se comprueban ocho barridos de coordenada, selección entre evaluados y puntuación inferior al par no evaluado (100,100). Documenta el límite local, no propone otro optimizador.

Reproducción de los tests: entorno .venv, QT_QPA_PLATFORM=offscreen, PYTHONDONTWRITEBYTECODE=1, `rtk proxy python -B -` ejecutando pytest.main (equivalente a python -m pytest); opciones `--noconftest -p no:cacheprovider --basetemp <temporal externo> -q --tb=short`. Para focalizadas agregar ambos archivos nuevos; para suite completa omitirlos. MPLCONFIGDIR y tempfile.tempdir también se dirigen a un directorio temporal externo. Se evita el conftest que escribe .pytest_tmp en el repositorio. No se limpió la carpeta temporal previamente rechazada.

| Validación ejecutada | Resultado |
|---|---|
| Suite inicial | 575 aprobadas, 2 xfail estrictos, cero fallos; 245,26 s. |
| Regresiones antes de corregir | 7 fallos reproducidos de F15 y 14 aprobadas; 0,44 s. |
| Motor focalizado después del cambio | 21 aprobadas; 0,34 s. |
| Focalizadas finales, motor y consumidor | **24 aprobadas**, cero fallos; 3,16 s. |
| Suite completa final con Qt offscreen | **599 aprobadas, 2 xfail estrictos, cero fallos**, 249,43 s, exit 0. Ningún XPASS inesperado. |
| Comparación de búsquedas anterior/actual | Mismas 249/265 evaluaciones, en el mismo orden, para dos/tres apoyos y ambos modos; únicamente cambia el retorno no factible. |
| 62 rutas mecánicas | Huella inicial/final idéntica: `cb2e0d12310d9067b0243cc12ea504de0833b1ce8599b54ddeaad6890db34dce`. |
| Revisión estática y Git | AST/whitespace de los tres archivos Python correctos; status, diff --stat, diff --name-only y diff --check revisados, sin errores. |
| Conservación | **117 de los 119 archivos iniciales idénticos**; solo cambian el optimizador y este plan. Dos tests nuevos. |

El total final es 575+24=599. Ningún xfail fue retirado, agregado o redirigido. El diff global frente a HEAD incluye etapas anteriores y no se atribuye íntegramente a F15.

### 24.6 Estado y límites del cierre

**F15 reproducido y corregido**, exclusivamente en el seguimiento/retorno de search_configuration. Los resultados directos y ecuaciones de los motores no se modifican. La API EI variable no se habilita en búsquedas; su integración optativa de §23 sigue acotada al cálculo directo. Se conservan ambos xfail históricos de F03 y todos los pendientes físicos de etapas anteriores.

F07 sigue pendiente y separado: esta selección no constituye aceptación de contacto, tracción admisible ni suspensión. Tampoco agrega optimalidad global, certificado de inexistencia, cancelación inmediata o invalidación de búsquedas concurrentes ante cualquier edición. No se alteró la búsqueda independiente de tándem en las pestañas de unidades.

Archivos de esta etapa: `src/semi_beam/engine/optimizer_loads.py`, este plan y los dos tests nuevos. Auditorías originales, backups, ejecutable y cambios locales anteriores preservados. No se modificaron dependencias, configuración, persistencia, exportación ni la UI productiva. No se hicieron commit, push, merge ni rebase.

## 25. F11 parcial: precisión interna de solicitaciones para verificar sección

### 25.1 Alcance y estado real

**2026-11-17, main, HEAD f04813e71cc7817851c91b321874cd39fe46b1de**, con las correcciones previas sin commit. Se registraron huellas SHA-256 de **121 archivos iniciales no ignorados**. Se leyeron instrucciones, skills locales, plan, proveedores en main_window/reactions_tab, SectionCheckPanel, flex_check, materiales, generador DOCX y tests de sección/exportación.

La suite inicial confirmó **599 aprobadas, 2 xfail estrictos y cero fallos**, 263,02 s. La huella de las 62 rutas sigue siendo `cb2e0d12310d9067b0243cc12ea504de0833b1ce8599b54ddeaad6890db34dce`.

**Se resuelve únicamente la pérdida de precisión por leer solicitaciones desde texto formateado.** No cambia la geometría, colaboración de componentes, propiedades materiales, FS mínimo, comparación de cumplimiento, equilibrio, V/M, deformación ni muestreo. No se implementa el mínimo longitudinal de FS.

### 25.2 Recorrido inspeccionado y causa

El diagrama entrega M en kgf·mm y V en kgf. Los proveedores vigentes de main_window.py (:1116–1117, :2886–2887, :3211–3212) y reactions_tab.set_diag convierten **M/10 a kgf·cm** y transmiten V sin factor. La verificación usa solicitaciones y propiedades correspondientes al conjunto estructural vigente; no se añadió ningún factor de dos.

Antes:

1. _auto_fill_M_for_row evaluaba el proveedor y escribía _fmt2(M), con dos decimales, en COL_M.
2. _recompute_all_rows y _collect_section_export_cards recuperaban M con _try_float(_get_text(...COL_M)).
3. Las tensiones, FS y estados se calculaban con ese valor ya cuantizado a 0,01 kgf·cm.

La regla is_fs_compliant ya comparaba el **FS interno**, no su etiqueta redondeada. El defecto ocurría antes: ese FS interno se había calculado con M redondeado. Aumentar sus decimales visibles o cambiar la comparación no habría recuperado la demanda original.

V ya procedía directamente del proveedor, sin ese recorrido por texto. Sus fórmulas de cortante se conservan; el lector compartido ahora también rechaza valores no finitos en esa ruta.

### 25.3 Cambio mínimo y estado

En `ui/section_check_panel.py`:

- **_numeric_demand (:664)** evalúa el proveedor vigente en la posición actual, conserva el float y el signo, y comprueba finitud. No formatea ni aplica round.
- **_auto_fill_M_for_row (:1487)** conserva la presentación existente; un resultado inválido deja la celda vacía con diagnóstico.
- **_recompute_all_rows (:1608)** recibe M directamente del proveedor, actualiza el texto solo para mostrarlo y verifica con el valor original.
- **_collect_section_export_cards (:1787)** usa el mismo contrato numérico para M y V, por lo que los desarrollos, FS y decisiones del DOCX no dependen de COL_M.
- **extract_memoria_data (:2176)** conserva los strings de la tabla como presentación; no los convierte en demandas resistentes. V se valida con el mismo lector.

No se añadió cache, campo persistido ni resultado derivado por fila. Cada lectura usa la posición y proveedor actuales. Cambiar estación o reemplazar el proveedor no conserva una solicitación anterior. Se mantiene el patrón existente de recálculo diferido y el contrato de finalizar ediciones antes de exportar.

| Situación | Tratamiento |
|---|---|
| Proveedor ausente o resultado None | Demanda no disponible; FS no evaluado. Nunca se recupera el texto previo como sustituto. |
| Posición vacía | No hay punto donde evaluar; demanda no disponible. |
| Posición manual inválida | Sigue el contrato F09; ERR ENTRADA y bloqueo de exportación en la ruta de UI. |
| M numérico cero o dentro del umbral vigente | Sin demanda a flexión conforme al umbral, con FS infinito. |
| M no nulo por encima del umbral | Se calcula sin cuantización, aunque su celda pueda mostrar 0 o −0. |
| NaN, infinito, valor no convertible o excepción del proveedor | ValueError con magnitud y coordenada. En pantalla M inválido produce ERR, limpia resultados resistentes y muestra diagnóstico; preparar la verificación para exportación falla, sin recuperar datos anteriores. |
| V ausente / cero / inválido | Se distinguen ausencia, cortante cero y error; no se reemplaza un V inválido por cero. |

El generador DOCX productivo no se modificó: recibe las tarjetas numéricas del panel privado capturado por F05/F06. Las tablas, imágenes y textos se siguen formateando al presentarse. Sus conclusiones usan component_checks/governing_component y la misma comparación de FS que la pantalla. Todas las rutas activas suministran verification; el adaptador legacy del generador no reemplaza ese payload.

### 25.4 Unidades, fórmulas y tolerancias preservadas

\[
M_{\mathrm{kgf\,cm}}=M_{\mathrm{kgf\,mm}}/10,\qquad
I_{\mathrm{cm}^4}=I_{\mathrm{mm}^4}/10^4,\qquad c_{\mathrm{cm}}=c_{\mathrm{mm}}/10,
\]
\[
\sigma_i=|M|c_i/I,\qquad FS_i=\sigma_{adm,i}/\sigma_i,
\qquad FS=\min_i FS_i.
\]

Estas ecuaciones y la selección de componente gobernante ya existían en _component_flex_checks; no fueron sustituidas. El signo de M se conserva al transportarlo; la verificación vigente de magnitudes aplica abs(M). No se introduce una nueva distinción de resistencia a tracción/compresión.

`sections/flex_check.py:10,104` y _is_no_flex_demand mantienen **|M|≤10^-9 kgf·cm** como cero numérico (equivalente a 10^-8 kgf·mm). Su función es clasificar una demanda numéricamente despreciable como nula; no es un admisible físico ni tiene relación con los dos decimales visibles. El código no aporta una deducción normativa o por escala de ese valor; se conserva explícitamente, sin ampliarlo ni atribuirle otra justificación.

También se conservan los pisos 10^-12 en denominadores de inercia, distancias, tensiones/admisibles y las tolerancias geométricas de cortante. Evitan divisiones degeneradas y no proceden del formato de COL_M. No se usaron para absorber diferencias nuevas.

compute_flex_row conserva sus campos históricos redondeados para presentación. En la ruta de sección válida, las tensiones y FS decisorios proceden de los cálculos numéricos por componente, comprobados mediante referencia independiente. No se refactorizó ese contrato ni se alteraron fórmulas para perseguir igualdad con el texto.

### 25.5 Referencia independiente y comparación ejecutada

Se utilizan **dos perfiles I simétricos**, cada uno con b=127 mm, t_f=12,7 mm y t_w=6,35 mm, sin componentes opcionales. Todos los componentes usan F24, **σ_adm=2396,333 kgf/cm²**, valor del archivo vigente materials_kgcm2.txt, no su etiqueta de dos decimales. El FS mínimo es 2,9.

Para altura de alma h:

\[
I_{total}=2\left[2\left(\frac{bt_f^3}{12}+bt_f\left(\frac h2+\frac{t_f}2\right)^2\right)
+\frac{t_wh^3}{12}\right],\qquad c=h/2+t_f.
\]

El esperado se calcula con esa suma analítica de rectángulos, sin llamar a props_mm, compute_flex_row ni al cálculo auditado. Para h=450 mm: I_total=44183,51815213332 cm⁴, c=23,77 cm.

| Caso | M original [kgf·cm] | M usado antes → después | σ antes → después [kgf/cm²] | FS antes → después | Estado antes → después |
|---|---:|---|---|---|---|
| h=450, demanda pequeña positiva | 0,004 | 0 → 0,004 | 0 → 2,151933661611534×10^-6 | ∞ → 1113571966,80749 | Sin demanda → demanda no nula, cumple |
| h=450, demanda pequeña negativa | −0,004 | −0 → −0,004 | 0 → 2,151933661611534×10^-6 | ∞ → 1113571966,80749 | Sin demanda → demanda no nula, cumple |
| h=450, apenas por encima del momento límite | 1535961,3336275718 | 1535961,33 → original | 826,3217222401555 → 826,3217241917289 | 2,9000000066602984 → 2,899999999811195 | Cumple → **No cumple** |
| h=453, apenas por debajo del momento límite | 1548555,6885776704 | 1548555,69 → original | 826,3217248435365 → 826,3217240845701 | 2,8999999975236577 → 2,900000000187272 | No cumple → **Cumple** |

Los últimos dos casos siguen mostrando **FS=2,9**. La diferencia de estado es deliberada: decide el valor interno frente a 2,9. Los momentos se construyen como M_límite=σ_adm·I/(c·2,9), más/menos 0,0001 kgf·cm; ese desplazamiento excede ampliamente el redondeo de coma flotante de los ejemplos y es menor que la antigua cuantización de 0,01.

La demanda pequeña se ejecutó antes de modificar código. La batería inicial de 23 pruebas nuevas produjo **21 fallos y 2 aprobadas** en el código anterior. Además, para la tabla completa se reejecutó en memoria el recorrido anterior de las dos lecturas de COL_M y el actual, sin modificar archivos ni fórmulas resistentes.

Para V se añadió una referencia de Jourawski con el primer momento de las dos alas superiores y dos medias almas:

\[
Q_{total}=2\left[bt_f(h/2+t_f/2)+t_w(h/2)(h/4)\right],\quad
t_{NA}=2t_w,\quad \tau=|V|Q_{total}/(I_{total}t_{NA}).
\]

Las conversiones mm³→cm³ y mm→cm se hacen explícitamente; se prueba un V negativo con más decimales que los visibles.

### 25.6 Cobertura, compatibilidad y exportación

Nuevo `tests/test_section_demand_precision.py`: **28 casos**. Cubren signos, demanda que antes desaparecía, ambos lados del FS límite con dos alturas, umbral numérico intacto, ausencia, valores no finitos, posición inválida, formato visible diferente, edición de estación y reemplazo de proveedor. No se generan esperados con las funciones auditadas.

Tres recorridos integrales abren el **DOCX real**: dos casos próximos al límite y uno que modifica estación/carga y exporta sin resolver manualmente. Usan una viga de dos apoyos en 0/1000 mm, carga puntual central y fórmulas independientes R=P/2, M(500)=PL/4; M se convierte a kgf·cm y V se evalúa con corte derecho al atravesar la carga. Se comparan las tarjetas numéricas de pantalla/DOCX, tensiones, FS, estados, conclusiones CUMPLE/NO CUMPLE y presencia de figuras.

Tolerancias nuevas: tensiones y FS relativos 10^-13, sin tolerancia absoluta que oculte demanda pequeña; M del recorrido integral atol=10^-9 kgf·cm, V atol=10^-10 kgf. El transporte directo desde un mismo proveedor se comprueba por igualdad exacta. Se mantienen comparaciones estrictas de estado; no se cambió is_fs_compliant.

Adaptaciones explícitas de tests anteriores:

- `test_section_check_panel.py`: _load_valid_row y el caso FS≈2,9 ahora suministran un proveedor numérico. Escribir COL_M como si fuera una entrada manual ya no es una preparación válida de una celda calculada y no editable. Se conservan sus aserciones sobre estado, color y exportación.
- `test_variable_ei_ui.py`: la comparación de M exportado dejó de permitir medio paso de 0,01 kgf·cm y exige igualdad con diag.eval_M(x)/10. Es un endurecimiento de precisión, no pérdida de cobertura.
- Los tests de perfil, geometría y deformación mantienen sus esperados; la extracción no cambia. Las diferencias resistentes de la tabla anterior son correcciones esperadas, no regresiones que deban conservarse.

### 25.7 Validaciones y cierre parcial

Se ejecuta con .venv, QT_QPA_PLATFORM=offscreen, PYTHONDONTWRITEBYTECODE=1 y `rtk proxy python -B -` invocando pytest.main, equivalente a python -m pytest. Opciones `--noconftest -p no:cacheprovider --basetemp <temporal externo> -q --tb=short`; MPLCONFIGDIR y tempfile.tempdir externos. No se escribe en caches existentes ni se utiliza el conftest que crea .pytest_tmp dentro del proyecto.

| Validación ejecutada | Resultado |
|---|---|
| Suite inicial | 599 aprobadas, 2 xfail estrictos, cero fallos; 263,02 s. |
| Reproducción previa | 21 fallos y 2 aprobadas en los primeros 23 casos nuevos; 8,58 s. |
| Primera focalizada después del cambio | 23 aprobadas; 6,05 s. |
| Focalizada ampliada final | **148 aprobadas**, cero fallos; 79,65 s. Incluye los 28 casos nuevos, sección, flexión, geometría, perfil, exportación y EI variable en UI. |
| Suite completa final, Qt offscreen | **627 aprobadas, 2 xfail estrictos, cero fallos**, 262,21 s, exit 0. Ningún XPASS inesperado. |
| 62 rutas mecánicas | Misma huella inicial/final: `cb2e0d12310d9067b0243cc12ea504de0833b1ce8599b54ddeaad6890db34dce`. |
| Referencia resistente | Momentos de ambos signos, tensiones, FS, clasificación en ambos lados del límite y cortante coinciden con las expresiones independientes de §25.5. |
| DOCX | Tres documentos reales temporales comprobados: datos numéricos, estados, conclusiones y figuras. No se realizó inspección visual de paginación en Word. |
| Revisión estática/Git | AST y whitespace correctos en los cuatro archivos Python de esta etapa; status, diff --stat, diff --name-only y diff --check revisados, sin errores. |
| Conservación de archivos | **117 de los 121 archivos iniciales idénticos**; cuatro modificados dentro del alcance y un archivo de tests nuevo. |

El total final es 599+28=627. Los dos xfail históricos de F03 permanecen sin cambios. Ninguna expectativa resistente se relajó para conservar el redondeo anterior. El diff global contra HEAD incluye etapas previas; no representa exclusivamente esta intervención.

**F11 sigue parcialmente abierto:** no se exploran posiciones entre las ocho estaciones ni se certifica el mínimo FS longitudinal. Tampoco se modifican las hipótesis físicas de materiales/colaboración, los pendientes de F03, F07 u otros hallazgos. El formato visible puede seguir mostrando cero para una cifra muy pequeña o un FS igual al límite; no es la fuente del cálculo ni de su aceptación.

Archivos de esta etapa: `ui/section_check_panel.py`, `tests/test_section_check_panel.py`, `tests/test_variable_ei_ui.py`, este plan y el nuevo `tests/test_section_demand_precision.py`. La UI de sección es el único archivo productivo modificado. Auditorías, backups, ejecutable y correcciones previas se preservan. No se modificaron dependencias, configuración, persistencia, generador DOCX, motor mecánico ni optimizadores. No se intentó limpiar la carpeta temporal previamente rechazada. No se hicieron commit, push, merge ni rebase.

## 26. F11 longitudinal: diagnóstico reproducido y propuesta, sin implementación

### 26.1 Revisión y límites de esta etapa

**2026-11-17; rama main; HEAD f04813e71cc7817851c91b321874cd39fe46b1de.** El estado inicial contiene 17 archivos versionados modificados y 23 archivos sin seguimiento, incluidos las auditorías, este plan, las correcciones de etapas anteriores, un ejecutable y un backup ajenos. Se registran SHA-256 de los 122 archivos iniciales no ignorados. El commit por sí solo no describe esta revisión.

Se inspeccionaron AGENTS.md, instrucciones RTK, skills locales, §§22–25, auditoría histórica F11, el panel, perfil longitudinal, propiedades de sección, proveedores M/V, rutas de exportación, almacenamiento y tests. La alerta CodeBurn existente es histórica y no constituye evidencia funcional. Se acotó el contexto a diagnóstico de F11 antes de escribir.

**Estado confirmado por código:** la pérdida de precisión de §25 está corregida; `_numeric_demand` alimenta la verificación sin releer COL_M. La verificación longitudinal sigue ausente. **Estado comprobado por ejecución:** los dos contraejemplos de §26.4 son admitidos por la aplicación y reproducen la omisión. No se modifica producción, criterios, modelos, dependencias, persistencia ni xfail. F03 y los demás hallazgos permanecen separados.

El total 627 aprobadas/2 xfail y la huella de 62 rutas de §25 son resultados de aquella ejecución, no una suite completa repetida en esta etapa. Se ejecutan pruebas focalizadas y se comprueba la conservación byte a byte de producción. Los pasajes históricos de §23 sobre cuantización fueron superados por §25; no se toman como descripción actual.

### 26.2 Qué posiciones y qué longitud se verifican hoy

Referencias relativas a `src/semi_beam/`, líneas de esta revisión local:

| Paso | Comportamiento confirmado y evidencia |
|---|---|
| Selección de estaciones | `ui/section_check_panel.py:328–358`: tabla fija de **ocho filas**, numeradas 1–8; x y altura comienzan vacías y son editables. Se cargan también desde `import_state` (:2324,2392). No hay generación automática de estaciones resistentes a partir de extremos de V/M. |
| Demanda | `ui/reactions_tab.py:534–553`, `ui/main_window.py:2886–2896,3211`: proveedor numérico del diagrama resuelto, M/10 de kgf·mm a kgf·cm; V en kgf. `_numeric_demand` (:664) rechaza no finitos y distingue ausencia. |
| Geometría puntual | `_recompute_all_rows` (:1608–1707) usa x, h y espesor de **esa fila**; `_compute_section_row_result` (:985–1003) toma su doble alma y llama `_make_section` (:1197), que delega en `SectionGeometry.make_section`. No interpola filas para añadir comprobaciones. |
| Resistencia | `_component_flex_checks` (:896–962) calcula tensión y FS por componente/material; `_governing_component_check` (:964) selecciona el menor FS. `is_fs_compliant` y :1691 determinan color/estado de la fila. Ausencia/errores no equivalen a cero. |
| Exportación | `_collect_section_export_cards` (:1787) vuelve a recorrer las filas y consulta los proveedores numéricos. `build_verification_export_payload` (:2075) construye tarjetas/tablas/figuras. El panel privado de exportación en `main_window.py:2719–2733` conserva entradas/materiales y recibe el diagrama de la misma solución. |
| Conclusión | `services/memoria_calculo_docx.py:791–808`: «la sección N CUMPLE…» corresponde a esa estación, no a un mínimo longitudinal. :809–825 emite una conclusión parcial de cortante también por estación. :890 trata flecha separadamente. |

**Cobertura actual:** un conjunto de hasta ocho coordenadas con datos suficientes; no un intervalo continuo, ni siquiera todo `[min(x_i),max(x_i)]`. No se exige que la primera y última fila cubran `[0,L]` para la verificación puntual. Una fila sin altura/posición/demanda queda no evaluada; una coordenada repetida puede producir dos tarjetas distintas. Esto difiere de la deduplicación del perfil de inercia. El rango gráfico, que puede extenderse para mostrar cargas exteriores, no es una declaración de cobertura resistente.

No se encontró una afirmación implementada de «mínimo FS de toda la viga» en la tabla ni una conclusión global de flexión calculada en el DOCX. El riesgo confirmado es interpretar las filas verdes o todas las conclusiones locales favorables como cobertura longitudinal. El DOCX informa FS=min(FS_i), donde i identifica **componentes de una sección**; no minimiza sobre x. Sus límites generales (:439–452) mencionan otros fenómenos no cubiertos, pero no sustituyen una declaración explícita de posiciones verificadas.

Los máximos/mínimos de momento que se presentan aparte no alimentan nuevas filas: `main_window._find_local_extrema_kgcm` (:1697) muestrea el diagrama (220 puntos por segmento y deduplicación de 10 mm) para presentación. No es un buscador de utilización y no debe reutilizarse como certificado resistente. `sections/check.py:28` tampoco es el consumidor activo: su única definición no tiene llamadas desde la UI inspeccionada.

### 26.3 Geometría, materiales y límites laterales ya definidos

`sections/longitudinal_profile.py:72–248,251–335` y `SectionCheckPanel.section_profile_snapshot` (:2258) permiten reconstruir el modelo longitudinal existente sin inventar una regla:

| Elemento | Regla vigente |
|---|---|
| Estaciones | El snapshot ordena por x; la última fila válida en una coordenada repetida prevalece. Las filas inválidas se omiten en evaluación legacy y dejan diagnósticos para el adaptador estricto. La tabla puntual, en cambio, no deduplica. |
| Altura / espesor del alma | Interpolación lineal de dimensiones (`np.interp`), luego construcción de sección y cálculo de propiedades; no interpolación de I ni FS. h es la **altura libre del alma**, pese al encabezado h_viga. |
| Alas y opciones globales | Ancho 127 mm; espesores superior/inferior globales. Piso, bastidor y refuerzo tienen dimensiones globales, sin estaciones materiales propias. ISection representa un larguero; se multiplica por n_beams. CompositeSection ya contiene ambos largueros y elementos opcionales: multiplicador resistente 1. |
| Doble alma | Flag retenido desde la estación izquierda; en x exactamente igual a una estación se selecciona la nueva fila (`searchsorted(..., side="right")`). La distancia se interpola solo si ambos extremos tienen doble alma; si el siguiente no la tiene, se mantiene la distancia izquierda hasta el cambio. |
| Chapón | Activo en **0 ≤ x ≤ largo_chapón**, incluido el extremo exacto; inmediatamente a la derecha ya no está. Material SAE1010. Un cálculo solo en x=largo_chapón ve el lado reforzado. El perfil declara 0 y ese extremo como cambios conocidos. |
| Piso / bastidor / refuerzo | Flags efectivos excluyen lo que el contexto indique ya incluido en la geometría base (`_include_*`, panel :762,782). Refuerzo requiere bastidor efectivo; no tiene longitud propia y se aplica donde éste está activo. No hay una transición longitudinal nueva que decidir en esta etapa. |
| Materiales | Combos globales por ala superior, inferior, alma y piso; bastidor, su refuerzo y chapón usan SAE1010 (`_component_material_for_rect`, :871–885). Sin interpolación longitudinal ni cambio automático por espesor. Cambia el conjunto de componentes activos, no una ley de material entre filas. Las limitaciones de material/colaboración previas no se corrigen aquí. |
| Fuera de estaciones | El perfil legacy prolonga constantemente las dimensiones extremas; conserva la activación espacial del chapón. `prepare_ei` (:337) es otro contrato, exige cobertura declarada y rechaza extrapolación. Ninguno certifica por sí solo cobertura resistente. |

El modelo admite, por tanto, ambos ejemplos siguientes: el primero ni siquiera depende de la interpolación; el segundo usa exactamente alturas lineales y espesores constantes del perfil actual. No se necesita decidir suspensión, EI o contacto para reproducirlos.

**Discontinuidades:** `engine/diagrams.py:49–104` usa el corte derecho en cargas puntuales/pares (`x >= x_i`); M salta −C y V no salta por el par. Las distribuidas uniformes cambian la expresión en sus extremos. `_breakpoints` (:109) contiene extremos de dominio, fuerzas (incluidas reacciones), pares y extremos de distribuidas. El perfil agrega estaciones y extremo de chapón. Hoy la verificación toma un único valor por fila: no consulta automáticamente x− y x+. Además, en un punto compartido por un par y fin de chapón, M usa el lado derecho y el chapón conserva su inclusión exacta: no se debe confundir ese valor puntual convencional con ambos estados laterales físicos del tramo.

**Límites existentes:** §22.7 reproduce doble alma válida en estaciones pero inválida entre ellas por d+t>127/2. No se corrige ni se omite una zona así para declarar cumplimiento. Duplicados conflictivos, datos parciales y cobertura insuficiente requieren diagnóstico explícito antes de una futura conclusión longitudinal; las comprobaciones locales existentes pueden conservarse con su alcance.

### 26.4 Reproducciones ejecutadas y referencias independientes

Nuevo archivo: `tests/test_longitudinal_verification_diagnostic.py`, dos pruebas diagnósticas. Ejecutan la pestaña «Cálculo y verificación», dos apoyos fijos en 0/8000 mm, sin componentes opcionales. Todos los componentes son F24, σ_adm=2396,333 kgf/cm², FS exigido 2,9, dos largueros I. Las expectativas se obtienen por equilibrio y suma de rectángulos, **sin llamar al motor ni a props_mm para generarlas**. Las llamadas posteriores al perfil/verificador son contrastes con la referencia, no su fuente.

Con b=127, t_f=12,7 y t_w=6,35 mm:

\[
I(h)=\frac{2}{10^4}\left[2\left(\frac{bt_f^3}{12}+bt_f(h/2+t_f/2)^2\right)+\frac{t_wh^3}{12}\right]\ [\mathrm{cm}^4],
\quad c(h)=\frac{h/2+t_f}{10}\ [\mathrm{cm}],
\quad \sigma(x)=\frac{|M(x)|c(h(x))}{I(h(x))},\quad FS(x)=\frac{2396.333}{\sigma(x)}.
\]

**A. Carga central, sección constante, UI y DOCX real.** h=450 mm, I=44183,51815213332 cm⁴, c=23,77 cm. Carga descendente P=8908,575734459917 kgf en x=4000. Reacciones analíticas P/2=4454,2878672299585 kgf; M(x)=P·min(x,8000−x)/20 kgf·cm. Estaciones: **0,1000,2000,3000,5000,6000,7000,8000 mm**.

| Resultado | Estaciones más exigidas (3000 y 5000) | Centro omitido (4000) |
|---|---:|---:|
| M [kgf·cm] | 1336286,3601689874 | 1781715,1468919832 |
| σ [kgf/cm²] | 718,8999 | 958,5332 |
| FS | 3,333333333333333 | **2,5** |
| Regla FS≥2,9 | Cumple | **No cumple** |

El proveedor real coincide con la estática; V antes/después es ±P/2. Las ocho filas y ocho tarjetas exportadas cumplen; las seis estaciones interiores tienen demanda no nula. Se abre el DOCX temporal generado por el handler y servicio reales: contiene **ocho conclusiones locales CUMPLE**, mismas posiciones/demandas que pantalla y figuras. No se añadió una tarjeta de x=4000. Consultar explícitamente allí la sección constante y el verificador da FS=2,5. Es una omisión longitudinal, no una mezcla de estados ni una regresión de precisión.

**B. Altura lineal: el máximo |M| también cumple y no gobierna.** h(x)=250+400x/8000 mm; misma geometría restante/material. Distribuida uniforme q=1,8559532780124828 kgf/mm en [0,8000]. En la UI se introduce **carga total qL≈14847,62622409986 kgf**, centro 4000 y longitud 8000, no q como magnitud total. Estaciones: **0,500,1000,4000,5000,6000,7000,8000 mm**, con sus alturas exactas de esa recta.

Referencia: M=q·x(8000−x)/20 kgf·cm, R_A=R_B=qL/2. Sea t=x/L, m(t)=t(1−t), N(t)=m(t)c(h(t)). El mínimo FS interior satisface:

\[
N'(t)I(t)-N(t)I'(t)=0.
\]

El test construye esos polinomios **desde la fórmula de rectángulos anterior** y calcula sus raíces con numpy.polynomial, independientemente del motor. Hay una sola raíz real en (0,1): t≈0,3591132834061183. La carga se eligió analíticamente para FS(4000)=3,0.

| Magnitud | Resultado independiente y contraste ejecutado |
|---|---|
| Menor FS entre las ocho estaciones | **3,0**; todas cumplen. |
| Máximo M | x=4000 mm; esa sección cumple. |
| Mínimo FS continuo de esta referencia | **2,7692426781303596**, x=**2872,9062672489467 mm**; no cumple. |
| Diagrama en x crítico | M menor que en 4000 y V=q(4000−x)>0; no es un extremo de M. |
| Geometría | `section_at(x)` devuelve h=250+400x/8000; la evaluación resistente coincide con el esperado. |

Para este benchmark el signo del polinomio derivado y su única raíz interior, junto con M=0 en ambos extremos, permiten identificar el máximo de utilización. No se extrapola esta demostración a perfiles arbitrarios.

Tolerancias: comparación puntual M relativa 10^-13 y absoluta 10^-9 kgf·cm; σ relativa 10^-13 y absoluta 10^-10 kgf/cm² para cancelaciones de borde; FS de estaciones relativa 10^-13. Raíz de B: 10^-8 mm absoluto y FS relativo 10^-12, coherentes con raíces de polinomio de bajo grado en t normalizado. Márgenes respecto a 2,9 son mucho mayores que esas tolerancias; la clasificación usa la comparación vigente, sin banda permisiva.

**Estas pruebas pasan al confirmar que falta la comprobación intermedia.** No son tests que certifiquen una corrección. Una implementación futura debe conservar las referencias y sustituir las aserciones de omisión por el resultado longitudinal esperado, sin alterar los xfail de F03.

### 26.5 Magnitud que debe gobernar

Para flexión, conservar por componente i las fórmulas de §25 y la comparación FS_i≥FS_exigido. Una magnitud conveniente para buscar es:

\[
U_i(x)=\frac{FS_{exigido}}{FS_i(x)},\qquad U_F(x)=\max_i U_i(x).
\]

Con demanda ordinaria y admisible positivo, U_i=FS_exigido·|M|c_i/(I·σ_adm,i). Para reproducir exactamente el contrato se debe obtener de los FS numéricos existentes, incluidos sus umbrales/pisos: sin demanda U=0; dato ausente/inválido no es U=0. `|M|≤10^-9 kgf·cm` y pisos 10^-12 permanecen intactos; no son tolerancias del buscador. Un material faltante debe dejar alcance no evaluado, no desaparecer de la envolvente.

El máximo puede cambiar de componente, material activo o fibra extrema. Buscar cada componente/fibra y tomar la envolvente evita suponer diferenciabilidad del mínimo de FS. En sección/material constante basta investigar extremos de |M| y bordes; en perfil variable no basta V=0, como demuestra B.

**Cortante separado:** el estado/color actual de la fila es de flexión. El DOCX exige FS_cortante≥1 (:818), no ≥FS_exigido. Una extensión longitudinal de cortante debe conservar esa regla y su resultado separado U_V=1/FS_cortante; no se propone una interacción nueva ni colorear filas por una regla combinada. La propuesta inicial recomendada abajo cubre flexión longitudinal; cortante seguirá explícitamente por estaciones hasta que tenga búsqueda y referencias propias. Deformación, pandeo, contacto y suspensión no se integran en este índice.

### 26.6 Estrategia única recomendada: envolvente de flexión por tramos y candidatos críticos controlados

**Propuesta, no código implementado ni autorización adicional.** Añadir un resultado longitudinal separado de la tabla, mediante un servicio puro pequeño que reutilice el perfil y la evaluación resistente actual. Para las reglas geométricas actuales, priorizar candidatos estacionarios por tramos sobre un optimizador de caja negra.

1. Capturar una sola revisión: dominio estructural solicitado, diagrama numérico resuelto, snapshot geométrico, materiales/admisibles efectivos, n_beams y FS exigido. No leer celdas calculadas ni canvas. Conservar las filas como comprobaciones locales; no llenarlas ni moverlas automáticamente.
2. Declarar dominio y cobertura. Usar la longitud estructural del caso para solicitar [0,L], incluidos voladizos; no inferirla del rango gráfico. Identificar zonas sin estaciones suficientes, duplicados conflictivos o geometría inválida. Para una conclusión de toda la longitud, proponer cobertura explícita mediante estaciones; conservar la extrapolación legacy para sus consumidores actuales, pero **no certificarla silenciosamente** como geometría declarada. Estudios incompletos conservan sus resultados locales y un longitudinal «no evaluado/parcial» con zonas faltantes.
3. Partir en la unión ordenada de extremos del dominio, apoyos/fuerzas, pares, extremos de distribuidas, estaciones y cambios del perfil (incluido chapón). No fusionar coordenadas diferentes por una tolerancia arbitraria de dibujo. Evaluar cada límite lateral dentro de su propio tramo y también el valor puntual definido por el contrato. No aproximar un salto con el promedio ni con un único epsilon global. Un par coincidente con cambio de sección exige dos estados laterales coherentes, además del valor puntual convencional rotulado.
4. Dentro de cada tramo válido, usar las reglas afines de dimensiones actuales. Con sección constante, obtener los ceros de V (M es a lo sumo cuadrático con las cargas vigentes), extremos y ambos lados de saltos. Con geometría variable, aislar **todos** los candidatos estacionarios de utilización de cada fibra de componente, no solo uno por intervalo. El desarrollo algebraico siguiente permite acotar esta operación al modelo existente sin un optimizador global general.
5. Refinar raíces/candidatos ambiguos en coordenada normalizada, con verificación de residuo y cobertura de raíces; reevaluar siempre el resultado final mediante el evaluador resistente numérico compartido. Si no se logra aislar todas las raíces relevantes, aparece una degeneración o se agota el presupuesto, devolver mejor candidato encontrado **y cobertura no acreditada**. No llamarlo mínimo global ni emitir CUMPLE longitudinal. Una violación encontrada sí acredita NO CUMPLE en ese punto, aunque la cobertura restante sea incompleta.
6. Informar U máximo, FS mínimo, x y lado, componente/material, M/V numéricos en ese punto, intervalo analizado, cobertura, método, tolerancias y advertencias. Para un salto el extremo puede ser un **supremo lateral** no alcanzado con la convención puntual; esa distinción debe conservarse en UI/DOCX. Empates: conservar todos los críticos equivalentes o elegir establemente menor x/lado, sin alterar aceptación.

**Por qué pueden enumerarse candidatos en este modelo.** Es una derivación propuesta, no una segunda fórmula resistente ya implementada. En cada tramo de topología fija, los rectángulos construidos por el perfil tienen dimensiones/ordenadas afines o constantes. Sus áreas A_j, primeros momentos y segundos momentos respecto al origen son polinomios. Definiendo para el conjunto estructural:

\[
A=\sum A_j,\quad S=\sum A_j y_j,\quad
J=\sum(I_{j,c}+A_j y_j^2),\quad D=AJ-S^2,\quad I=D/A,
\]
\[
N_f=M_{kgf\,mm}(y_f A-S),\quad
\sigma_{f,kgf/mm^2}=|N_f|/D,\qquad
N_f'D-N_fD'=0.
\]

Considerar las fibras superior/inferior de cada rectángulo del componente reproduce su máxima distancia, sin suponer una única fibra gobernante. Los factores materiales y conversiones constantes no cambian las raíces. Usar el alcance completo de la sección: ISection con multiplicidad existente, CompositeSection sin duplicarla. Con las dimensiones afines actuales, A tiene grado ≤2, S≤3, J≤4, D≤6, N≤5 y la ecuación estacionaria grado ≤10; muchas ramas tienen grados menores. D debe ser positivo; no dividir antes de validar. Ramas degeneradas que activan pisos numéricos o cambian validez deben tratarse explícitamente, no resolver el cociente regular como si siempre aplicara.

La representación por tramos debe provenir del **mismo generador geométrico**, no mantener dos juegos de fórmulas/opciones. Se propone extraer descriptores afines mínimos del perfil y reutilizar sus rectángulos; comprobar contra `section_at` en estaciones, interiores y límites. No estimar un polinomio suponiendo exactitud a partir de una malla de muestras. La ecuación anterior sirve para localizar candidatos; las tensiones, FS y estados finales siguen siendo los del verificador compartido.

Para raíces de polinomios con grado/condicionamiento variable, un simple `numpy.roots` sin comprobación de exhaustividad no acredita cobertura. El diseño debe usar aislamiento de raíces reales por intervalos/subdivisión y comprobar las raíces múltiples o casi coincidentes; si no puede acreditar su conteo, marcar ese tramo incompleto. No introducir SciPy u otra dependencia sin demostrar necesidad. La primera implementación puede habilitar cobertura completa solo en las ramas cuyo aislamiento esté validado; las restantes deben quedar explícitamente estimadas/no acreditadas. **Encontrar un máximo estable al refinar no es una cota rigurosa del error.**

Tolerancias propuestas para validar esa implementación, aún no valores productivos: x_tol=max(10^-6 mm,10^-10·longitud_del_tramo), comparaciones de utilización de referencia 10^-10+10^-8·|U| y residuo del polinomio escalado por sus coeficientes. Refinamiento normalizado con límite explícito (p.ej. 60 bisecciones por intervalo aislado y presupuesto total declarado de 10000 evaluaciones); agotarlo no habilita aceptación. Estos números deben justificarse con condicionamiento y benchmarks al implementar, no aumentarse tras un fallo. La regla FS≥límite no se sustituye por U≤1+tolerancia: si la incertidumbre numérica puede cruzar el límite, informar indeterminado/refinar. Costo proporcional a tramos × fibras × aislamiento; las propiedades y demandas de una posición pueden reutilizarse dentro de esa única ejecución, sin cache de widgets entre revisiones.

**Alternativas evaluadas:**

| Alternativa | Motivo para no elegirla como solución |
|---|---|
| Añadir solo el máximo \|M\| o raíces V=0 | Resuelve A, falla B; ignora variación de resistencia y componentes. |
| Más filas o malla uniforme más densa | Mejora resolución, pero puede omitir picos estrechos y lados de saltos; no aporta cobertura continua ni cota de error. |
| Minimización local única por tramo | Exige unimodalidad no demostrada; puede perder otro mínimo o un cambio de componente. |
| Muestreo adaptativo hasta estabilidad | Útil como contraste o estimación; no acredita que no existe otro extremo entre muestras. No permite una conclusión global favorable por sí solo. |
| Usar únicamente `prepare_ei` o I(x) | EI valido no aporta materiales, FS, fibras gobernantes ni búsqueda de resistencia. Tampoco se debe activar otro modelo de reacciones. |
| Solver nuevo/general o interacción resistente nueva | Excede F11 y duplicaría reglas físicas; innecesario para evaluar la solución existente. |

### 26.7 Cambios mínimos futuros, coherencia y compatibilidad

Nombres de módulos nuevos a continuación **propuestos**, no archivos existentes ni creados en esta etapa:

| Ubicación/responsabilidad | Cambio futuro acotado |
|---|---|
| `ui/section_check_panel.py` → helper puro en `sections/` | Extraer la evaluación puntual por componentes y el mapa material efectivo a un contrato numérico que reciba sección, M y admisibles capturados. Tabla y buscador delegan en la misma función. Mantener compute_flex_row para presentación donde siga siendo necesario. No copiar el verificador a otra clase. |
| `sections/longitudinal_profile.py` | Reutilizar snapshot, section_at y breakpoints; exponer solo datos mínimos del tramo/lado para localizar candidatos sin duplicar reglas. Preservar interpolación, inclusiones exactas y diagnósticos. |
| Nuevo servicio `sections/longitudinal_check.py` (nombre propuesto) | Dominio/cobertura, candidatos por tramos, evaluaciones compartidas, resultado inmutable y estados completo/incompleto/invalidado. Sin Qt, sin solver de reacciones, sin búsqueda de configuración. |
| Proveedores en `main_window.py` / `reactions_tab.py` | Entregar diagrama vigente, cortes y dominio estructural a esa ejecución. M/10 únicamente al entrar al contrato resistente; V sin cambio; no recuperar extremos del canvas. Invalidar resultado ante cargas, apoyos/modelo, sección, componentes, materiales o FS exigido. No recalcular mecánica si solo cambian admisibles. Respetar la invalidación EI variable ya existente cuando cambia geometría. |
| Exportación/panel privado y `memoria_calculo_docx.py` | Usar el mismo servicio y snapshot validado de F05/F06, antes de construir documento. Añadir resumen longitudinal rotulado y tarjeta crítica, conservar tablas locales; no recalcular desde etiquetas. Si está incompleto, declararlo, nunca presentar las ocho filas favorables como cumplimiento continuo. |
| `services/study_storage.py` y export_state/import_state | No requieren cambio de esquema para un resultado derivado; no persistir extremos, callbacks ni cache. Estudios v1/v2 conservan geometría/materiales/modelo actuales. Si en el futuro se decidiera agregar una nueva hipótesis de cobertura persistida, necesitaría autorización y tratamiento de versión específico, fuera de esta propuesta mínima. |

No se necesita aprobar un nuevo modelo físico entre estaciones para A/B: las reglas ya están ejecutadas y cubiertas por tests. **Decisiones concretas antes de habilitar una conclusión longitudinal:** confirmar que se informará flexión por componentes con su alcance, manteniendo cortante separado; y aprobar que el nuevo certificado requiera cobertura de estaciones declarada en [0,L], dejando fuera/etiquetando extrapolación legacy. Si se pretende certificar esa prolongación como sección real, la pregunta es: «¿Se autoriza considerar constante la sección extrema hasta cada extremo estructural sin una estación que lo declare?». El código legacy la calcula, pero eso no demuestra que describa el vehículo. No se elige esa interpretación silenciosamente.

La discrepancia de filas repetidas debe aparecer como diagnóstico si sus geometrías difieren, sin modificar el estudio ni redefinir cuál fila gana. La limitación de doble alma de §22.7 debe impedir certificar la zona afectada. Ninguna de estas decisiones bloquea el diagnóstico ya ejecutado ni autoriza corregir otros hallazgos.

### 26.8 Pruebas y aceptación de una futura implementación

1. Conservar A y B como benchmarks: resultado longitudinal crítico 4000/FS2,5 y 2872,906267…/FS2,769242678…, aunque todas las filas originales sigan cumpliendo. A debe verse igual en pantalla y DOCX, con alerta longitudinal nueva y sin cambiar los valores locales.
2. Sección constante: puntual central/excéntrica, distribuidas total/parcial, voladizo, pares ± interiores/en extremo. Comparar raíces V=0, equilibrio y límites laterales con expresiones analíticas; distinguir par coincidente con apoyo/cambio de sección.
3. Extremo de chapón justo en estación y entre filas, doble alma que cambia de estado, espesores/altura variables, piso/bastidor/refuerzo y materiales distintos. Verificar x−/x/x+ y cambio de componente gobernante; no interpolar materiales ni promediar saltos.
4. Dos extremos interiores en un mismo tramo, raíces dobles/casi coincidentes, picos estrechos, demanda nula y ambos signos. Aislamiento frente a referencia algebraica independiente; contrastar también con integración/evaluación independiente según el caso. Un máximo estable en una malla no será el oráculo.
5. Material faltante, geometría inválida interior, filas vacías/parciales, duplicados iguales/conflictivos, estaciones que no cubren voladizos, cargas fuera del dominio y ausencia de resultado. Deben informar zona no evaluada/cobertura insuficiente, sin recuperar un resultado anterior.
6. Umbral 10^-9 kgf·cm y precisión de §25 intactos; estados próximos al límite, formato visible alterado, mínimos empatados. Las tolerancias del algoritmo no cambian el criterio de aceptación.
7. Independencia de muestreo gráfico y orden de consulta; subdividir un tramo geométricamente idéntico no cambia crítico/FS. Verificar convergencia e indicadores de cobertura, presupuesto agotado e intervalo donde no se acredita aislamiento: no CUMPLE global por fallback.
8. Editar sección/material/FS/cargas/apoyos/modelo y exportar inmediatamente, cambiar pestaña, recargar estudios antiguos. UI/DOCX mismo resultado numérico/posición/lado/cobertura y misma revisión. No persistir resultados derivados.
9. Conservar rutas mecánicas (62), F01, cuadratura, EI variable optativo y xfail históricos F03. La envolvente es posproceso del mismo diagrama, no una nueva reacción, carga ni optimización.

Orden recomendado: extracción puntual con paridad → contrato de dominio/lados → candidatos exactos en sección constante → candidatos controlados de geometría variable y casos degenerados → UI y DOCX con el mismo resultado → regresiones y aceptación del alcance declarado. **F11 no se cierra con un buscador que solo aumenta muestras ni con estas pruebas diagnósticas.**

### 26.9 Validaciones de esta etapa y conservación

Ejecución con .venv, RTK, Qt offscreen, `PYTHONDONTWRITEBYTECODE=1`, `python -B` invocando pytest.main (equivalente a python -m pytest), `--noconftest -p no:cacheprovider --basetemp <temporal externo> -q --tb=short`. MPLCONFIGDIR/tempfile.tempdir externos. Se evita el conftest que crea `.pytest_tmp` y sustituye temporales del proyecto. DOCX de diagnóstico solo en temporal de test; no se genera un entregable binario ni se intenta limpiar la carpeta previamente rechazada.

| Validación | Resultado ejecutado |
|---|---|
| Existentes relacionadas: test_section_demand_precision, test_section_check_panel, test_longitudinal_profile, test_longitudinal_profile_ui | **105 aprobadas**, 13,55 s, sin fallos. |
| Diagnósticos nuevos, primera ejecución | A pasó; B falló por preparación inválida del test: repr de un escalar NumPy produjo texto `np.float64(...)` y F09 lo rechazó correctamente. Se corrigió únicamente la construcción del dato del test a repr(float(...)); ninguna tolerancia ni expectativa se cambió. |
| Diagnósticos nuevos corregida su preparación | **2 aprobadas**, 4,26 s: ambos confirman el defecto abierto. |
| Focalizada final: diagnóstico nuevo + test_variable_ei_ui + test_export_state_consistency + test_reliability_stage1_mechanics | **67 aprobadas, 2 xfail estrictos históricos F03**, 68,89 s; cero fallos, ningún XPASS inesperado. Incluye la conservación de precisión de exportación y rutas EI optativas. |
| DOCX de A | Documento real temporal abierto: ocho conclusiones locales favorables, datos numéricos iguales a pantalla y figuras presentes. Sin revisión visual de paginación en Word. |
| Git / estática / conservación | status, diff --stat, diff --name-only y diff --check; AST del test nuevo y whitespace de ambos entregables. Solo este plan cambia entre los 122 archivos iniciales; los otros **121 quedan idénticos**, más un test nuevo. |

No se repite la suite completa ni la huella de 62 rutas porque no se modifica producción, fixtures ni configuración; su conservación en esta intervención se respalda mediante hashes, y los resultados previos permanecen identificados como tales. Las ejecuciones focalizadas anteriores no se suman para anunciar un total de suite completa. No hay regresiones nuevas detectadas en el alcance ejecutado.

Archivos de esta etapa: **este plan (§26)** y **tests/test_longitudinal_verification_diagnostic.py (nuevo)**. El diff contra HEAD sigue incluyendo las 17 modificaciones versionadas previas y no muestra por sí solo las adiciones a este plan aún sin seguimiento. Se preservaron las auditorías, backups, ejecutable, producción, pruebas y correcciones anteriores. No se modificaron dependencias/configuración ni se hicieron commit, push, merge o rebase. **F11 permanece abierto en alcance longitudinal; la precisión corregida en §25 se conserva.**

## 27. Implementación de F11: envolvente de flexión longitudinal con cobertura explícita

### 27.1 Estado inicial, autorización y alcance

2026-11-17, `main`, HEAD `f04813e71cc7817851c91b321874cd39fe46b1de`. Se confirmaron las 17 modificaciones versionadas y los 24 archivos sin seguimiento previos, incluidas auditorías, backups y correcciones acumuladas. Se registraron huellas de **123 archivos iniciales**. No se repitió la auditoría completa: se contrastaron §26, los dos contraejemplos y los contratos activos de perfil, diagrama, verificación, UI y DOCX.

El usuario autorizó implementar búsqueda longitudinal, manteniendo separados resultado resistente y cobertura: sin extrapolación resistente, un incumplimiento válido se informa aunque otra zona no esté acreditada; sin incumplimientos encontrados y sin cobertura completa, se informa incompleta. **Cortante permanece separado.** No se modifican cargas, reacciones, V/M, deformación, materiales, fórmulas de aceptación ni modelos físicos. Los xfail históricos de F03 siguen siendo los mismos.

La implementación conserva las ocho filas como verificaciones locales y agrega una envolvente de **flexión por componentes**. Se conecta a todas las rutas que entregan un diagrama resuelto al panel, incluido el modelo optativo EI variable ya existente; no activa ese modelo en otras rutas ni cambia búsquedas mecánicas.

### 27.2 Archivos y responsabilidades

| Archivo (rutas bajo src/semi_beam salvo indicación) | Intervención exclusiva de esta etapa |
|---|---|
| `sections/component_check.py` (nuevo) | Extracción del mapeo de componente/material, rectángulos base y cálculo puntual de FS desde el widget. Sin Qt. Conserva expresiones, multiplicidad, orden, umbral y pisos numéricos existentes. |
| `sections/longitudinal_check.py` (nuevo) | Servicio puro `evaluate_longitudinal`, opciones/presupuesto, resultado inmutable, críticos, intervalos acreditados, diagnóstico y texto común de UI/DOCX. No calcula reacciones. |
| `sections/longitudinal_profile.py` | Retiene `source_stations`, copia inmutable de estaciones originales para detectar duplicados conflictivos. No altera ordenamiento, interpolación, extrapolación legacy ni contrato EI. El campo no participa de igualdad geométrica legacy. |
| `ui/section_check_panel.py` | Delega cálculo puntual al helper; captura materiales numéricos; recibe contexto longitudinal explícito; presenta resultado y lo incluye en el payload del informe. Cache de una sola instantánea numérica para evitar repetir búsqueda por formato/redibujado. |
| `ui/reactions_tab.py` | Transmite el diagrama resuelto y dominio estructural [0,L]. |
| `ui/main_window.py` | Transmite dominio del caso resuelto en unidades y en ambos flujos DOCX. Vista de entradas sin motor no habilita conclusión longitudinal. |
| `services/memoria_calculo_docx.py` | Presenta el resultado recibido, sin buscar extremos ni calcular FS. Añade resumen longitudinal e identificación explícita de las comprobaciones locales; conserva el formato general y sus tablas. |
| `tests/test_longitudinal_check.py` (nuevo) | 41 casos de referencia/contrato numérico y cobertura. |
| `tests/test_longitudinal_check_ui.py` (nuevo) | 13 casos de estado, edición/exportación, cache, dominio y compatibilidad de entradas guardadas. |
| `tests/test_longitudinal_verification_diagnostic.py` | Conserva referencias independientes y aserciones de filas locales; exige ahora que el nuevo resultado longitudinal detecte las dos omisiones y coincida con DOCX. No se relajaron tolerancias. |
| Este plan | §27 registra implementación, pruebas y límites. §26 permanece como diagnóstico histórico. |

No se modifican `study_storage.py`, dependencias, configuración, formato .sbeam, solver mecánico, optimizadores, motor de flecha ni tests históricos de F03. Los cambios globales contra HEAD en esos archivos corresponden a etapas previas.

### 27.3 Dominio, cobertura y validez geométrica

`VMDiagram.x_start/x_end` es un rango de **dibujo**, por lo que no se usa como dominio resistente. Se transmite explícitamente el dominio estructural:

- Cálculo y verificación: [0, `state.beam.L_mm`], igual a L del caso resuelto.
- Acoplado/semirremolque: longitud de `SessionCache.beam_plot` de la solución.
- **Bitren:** el motor vigente usa `x_t+2070 mm` como extremo de viga, no necesariamente Lc. Pantalla toma esa longitud del cache resuelto; DOCX la toma de su solución capturada. La prueba existente de geometría produce L=12788,46846846847 mm con Lc=10000 mm: estaciones solo hasta Lc dejan cobertura parcial, sin extensión automática.
- Vista de entradas de unidades: puede dibujar solicitaciones sin resolver, pero no entrega contexto longitudinal válido. Se muestra incompleta; exportar resuelve/valida según el flujo existente de F05/F06.

La cobertura de estaciones se intersecta con el dominio objetivo. No se evalúan secciones extrapoladas para acreditar resistencia. Un único punto puede confirmar una violación, pero no cubrir un intervalo. Si faltan estaciones, se indican los límites; si se omitieron filas inválidas al construir el perfil, se conservan fallos puntuales válidos pero no se acredita interpolación que pudiera atravesar datos desconocidos. Duplicados conflictivos producen diagnóstico explícito y no certifican interpolación; duplicados idénticos conservan su semántica.

Se divide en estaciones, cambios de chapón/componentes, apoyos/fuerzas, pares y extremos de distribuidas, recortados al dominio cubierto. Para cada tramo de topología constante se reconstruyen los rectángulos afines de la **implementación existente**, con dos evaluaciones interiores, y se contrastan con el punto medio y los límites laterales. No se ajusta una nueva ley geométrica ni se infiere afinidad de una malla arbitraria: la capacidad está restringida a la clase concreta `LongitudinalSectionProfile` y sus reglas ya inspeccionadas. Dimensiones no positivas/no finitas, cambios de topología inesperados y limitación de doble alma dan cobertura incompleta para el tramo.

En cada tramo, las dimensiones son afines: positividad de anchuras/alturas y restricciones afines de doble alma en los extremos acreditan esos límites en su interior. Los materiales de cada componente son constantes allí y deben tener admisible positivo finito. Chapón activo sin largo válido es error. La inercia en el régimen degenerado del piso numérico se declara no respaldada; no se cambia el piso de las verificaciones locales.

Se evalúan ambos límites con su propia geometría y momento del tramo, además del valor puntual convencional vigente. Para seleccionar la topología lateral se usa `nextafter` hacia el interior, no una distancia fija que pueda saltar otro evento. Las dimensiones en ese límite se aproximan a precisión de coma flotante; el momento lateral se recupera del polinomio de su tramo, evitando mezclar el M derecho con una geometría izquierda. Los puntos interiores consultan `diag.eval_M/10` y `diag.eval_V` directamente.

### 27.4 Método numérico y respaldo de la búsqueda

Se reutiliza `component_flex_checks` para **todos los valores decisorios**. La selección de resultado compara FS sin formateo; el estado usa `is_fs_compliant` vigente. M llega en kgf·cm, V en kgf; I del conjunto conserva la multiplicidad de ISection y CompositeSection. No se divide la carga otra vez entre largueros. Se mantienen |M|≤10^-9 kgf·cm y pisos 10^-12 existentes.

Para localizar y acotar críticos se utiliza la derivación de §26.6: en un tramo de topología fija, las dimensiones/ordenadas de rectángulos son afines, M es cuadrático y la utilización de cada fibra tiene la forma:

\[
U_f(t)=\left|\frac{N_f(t)}{D(t)}\right|,\quad t\in[0,1],
\qquad D=A J-S^2>0.
\]

En el numerador se incorporan FS exigido, admisible del componente y conversión kgf/mm²→kgf/cm² (factor 100). La suma A,S,J representa el mismo alcance estructural que el verificador. Estas expresiones **solo ubican/acotan candidatos**; no sustituyen las tensiones/FS compartidos ni cambian propiedades.

Las raíces de N'D−ND' aportan candidatos iniciales. **No se supone que numpy encuentre todas las raíces reales ni se usa una sola minimización local.** La cobertura se obtiene con la representación de Bernstein del numerador y denominador, elevados al mismo grado:

\[
N=\sum n_k B_k(t),\quad D=\sum d_k B_k(t),\quad d_k>0
\quad\Longrightarrow\quad
|N/D|\le\max_k |n_k/d_k|.
\]

El cociente es una combinación con pesos no negativos de los cocientes de coeficientes. La cota cubre **todo el intervalo**, no solo puntos muestreados. Se subdivide con de Casteljau el intervalo con mayor cota hasta cerrar la brecha frente al peor valor evaluado. Si alguna representación tiene coeficientes de denominador no positivos, no se acepta esa cota; se refina o se declara incompleta. Así una raíz omitida, múltiple o casi real no basta para provocar una aceptación silenciosa.

Este respaldo sustituye la propuesta preliminar de depender del aislamiento exhaustivo de raíces de §26: las raíces ahora aceleran la búsqueda, mientras las cotas por intervalos controlan lo no muestreado. Es una implementación acotada al perfil y cargas actuales, sin optimizador mecánico nuevo ni dependencia adicional.

**Coma flotante:** se conserva una estimación de incertidumbre de construcción de coeficientes, 512·epsilon·suma de valores absolutos de coeficientes, durante todas las subdivisiones; se agrega 16·epsilon·máximo del coeficiente por subdivisión. No se permite que esa incertidumbre desaparezca al reducir un intervalo. Se resta al denominador y suma al numerador para evaluar la cota; un denominador sin margen positivo queda sin acreditar. Esto proporciona un resguardo numérico práctico para estas operaciones y escalas, **no una prueba formal por aritmética de intervalos con redondeo dirigido**. Casos mal condicionados o presupuestos agotados deben terminar incompletos.

Valores predeterminados de `LongitudinalOptions`: brecha de utilización ≤10^-10+10^-8·|U_encontrada|, máximo 5000 evaluaciones puntuales, profundidad máxima 45. Coordenada normalizada por tramo evita usar milímetros grandes en potencias. La estimación de cota incluye también el piso de tensión del FS vigente; no se suprime por considerarlo un efecto de presentación.

No se amplía la aceptación a U≤1+tolerancia. Para una conclusión favorable, la cota debe quedar ≤1; si está a ambos lados del límite, se refina y, sin acreditación, se informa incompleta. Una violación puntual según FS interno conserva el NO CUMPLE aunque otro tramo falle. La incertidumbre muy próxima al límite puede producir un resultado longitudinal incompleto, manteniendo intacta la decisión local; no se oculta redondeándola.

**Refinamiento ejecutado, referencia B de §26** (q=1,8559532780124828 kgf/mm):

| rtol de utilización | Evaluaciones | U encontrada | Cota superior | Posición / FS |
|---|---:|---:|---:|---|
| 10^-5 | 17 | 1,0472177187294835 | 1,0472272525319173 | x=2872,9062672489417 mm; FS=2,7692426781303587 |
| 10^-8 (predeterminada) | 23 | 1,0472177187294835 | 1,0472177275033643 | Mismos x y FS |
| 10^-10 | 27 | 1,0472177187294835 | 1,0472177187900031 | Mismos x y FS |

Cada ejecución cumple su tolerancia y coincide con la raíz/FS calculados independientemente en el test. No es una demostración de exactitud para toda configuración; se suman pruebas de discontinuidades, compuestos y fallos explícitos. No se amplió una tolerancia tras observar discrepancias.

### 27.5 Resultado, UI, invalidación y exportación

`LongitudinalResult` diferencia dominio objetivo, intervalos acreditados, `complete`, crítico, FS exigido, cota superior (solo cuando está completa), número de evaluaciones, método y diagnósticos. El crítico identifica x, lado (puntual/interior/izquierdo/derecho), componente/material, FS, utilización y M/V numéricos. Una condición lateral puede ser un supremo, no el valor puntual convencional; se conserva su lado.

| Condición | Mensaje |
|---|---|
| Se encuentra FS<FS exigido | **No cumple longitudinalmente**, aun con cobertura parcial. Se muestra la limitación aparte. |
| Cobertura geométrica/material y búsqueda completas, sin violación y cota favorable | **Cumple longitudinalmente**; exclusivamente flexión en ese modelo/dominio. |
| No hay violación confirmada y falta cobertura, datos o respaldo numérico | **Verificación longitudinal incompleta**. |

Con cobertura completa se informa «Extremo acotado». En búsqueda parcial se informa «Peor condición encontrada (búsqueda parcial)»; no se anuncia mínimo global. Cortante permanece por estaciones con su criterio propio; no se presenta esta conclusión como aprobación estructural general.

El panel recibe contexto explícito del diagrama y dominio resueltos; un callback de momento aislado no describe los eventos mecánicos y no habilita búsqueda completa. Al reemplazar el proveedor se retira ese contexto hasta que el consumidor entrega el nuevo. Editar entradas limpia el resultado expuesto y muestra pendiente de validar, siguiendo el timer existente. Ante errores se devuelve incompleta sin reusar resultado anterior.

Se reutiliza una sola evaluación cuando coinciden perfil (incluidas estaciones originales), arrays numéricos del diagrama, dominio, mapa de materiales/admisibles y FS exigido. Cambiar cargas, apoyos, geometría, componentes, materiales o límite cambia la clave. No se cachea texto ni se introduce una revisión resistente persistida. Operaciones de formato y redibujado con las mismas entradas no repiten búsqueda, comprobado mediante spy que falla si se llama al servicio otra vez.

El DOCX usa el panel privado y el diagrama capturados por el flujo F05/F06. `build_verification_export_payload` añade `longitudinal`; el generador se limita a presentar ese resultado con las mismas líneas que la UI. No lee etiquetas, no usa canvas ni espera eventos para garantizar consistencia. Conserva las ocho conclusiones locales y agrega su alcance explícito, más el resumen longitudinal. El texto resistente incompleto no se oculta por tener filas verdes.

No se modifica persistencia: el resultado es derivado y no se guarda. Los estudios v1/v2 conservan reglas y modelo anteriores; al recalcular obtienen la nueva comprobación. No se añade geometría, se completan estaciones ni se cambia su significado al cargar.

### 27.6 Pruebas y diferencias esperadas

Los dos diagnósticos de §26 mantienen sus expectativas analíticas, geometría, cargas y resultados locales:

- **A:** filas con mínimo FS=3,333333333333333; nuevo crítico x=4000, FS=2,5, cobertura completa y NO CUMPLE. El DOCX real mantiene ocho conclusiones locales favorables y añade la longitudinal desfavorable, con datos iguales a pantalla.
- **B:** filas con mínimo FS=3,0; nuevo crítico x≈2872,90626724894, FS≈2,76924267813036, cobertura completa y NO CUMPLE. No se sustituye por el máximo M de x=4000.

El cambio de contrato de los tests diagnósticos se explica en su docstring: ya no basta confirmar que falta una evaluación; se exige que el servicio detecte el fallo. No se retiran ni reescriben xfail históricos.

La revisión final añadió tres casos sobre filas omitidas: con datos parciales solo se pueden confirmar fallos en **estaciones válidas explícitas**, no en un evento mecánico cuya sección se obtuvo interpolando a través de una fila inválida. La UI conserva esas violaciones válidas si el error es de otra fila; si el error es de un parámetro global, no evalúa ninguna sección. Se conserva el bloqueo de exportación de entradas numéricas inválidas de F09. No se reutilizan resultados previos.

La batería nueva cubre: cero y signo de cargas, FS configurable, momentos ± interiores y extremos cargados, chapón y doble alma con límites laterales, par coincidente con fin de chapón, geometría variable con piso/bastidor/refuerzo, materiales inválidos, fallo confirmado en otra zona válida, dominios parciales/vacíos, duplicados conflictivos, diagramas inválidos, precisión a ambos lados del límite y presupuestos/refinamiento insuficientes. Compara subdivisión mecánica adicional sin carga y cambio del rango gráfico: el extremo no depende del muestreo de dibujo.

Pruebas de UI: cambio de sección, carga, apoyo, material o FS y exportación inmediata; resultados/UI/DOCX iguales; entrada inválida elimina resultado anterior; búsqueda no acreditada no reutiliza un cumplimiento previo; formato/redibujado reutiliza la evaluación numérica; roundtrip de sección sin campos derivados; vista sin resolver incompleta; dominio resuelto de Bitren igual en pantalla y DOCX.

En una primera prueba de límite de refinamiento, un caso monotónico ya quedaba acotado sin subdividir: su cumplimiento era correcto. Se reemplazó **el estímulo de esa prueba nueva** por la distribuida sobre sección variable de B, que sí necesita refinamiento; no se cambió tolerancia ni producción para forzar el fallo esperado. El caso de respuesta inmediata permanece cubierto por las demás referencias.

### 27.7 Validaciones y estado final

Comandos del entorno existente: RTK con `.venv`, `python -B` invocando pytest.main, Qt offscreen, `PYTHONDONTWRITEBYTECODE=1`, `--noconftest -p no:cacheprovider --basetemp <temporal externo> -q --tb=short`. Los temporales y MPLCONFIGDIR están fuera del repositorio; no se activa el conftest que crea caches locales. No se instala ninguna herramienta.

| Validación | Resultado |
|---|---|
| Extracción del verificador: precisión + panel existentes | 49 aprobadas, 14,35 s. |
| Evaluador inicial y perfil puro/UI | 89 aprobadas, 3,64 s. |
| Integración, diagnósticos y precisión/panel | 61 aprobadas, 31,02 s. |
| Evaluador ampliado + EI variable UI + consistencia DOCX | 82 aprobadas, 64,79 s. |
| Evaluador final + los dos contraejemplos | 41 aprobadas, 4,73 s. |
| Nuevos evaluador/UI, incluidos dominio Bitren y vista sin resolver | 51 aprobadas, 22,88 s. |
| Suite completa antes del ajuste final de filas omitidas | **680 aprobadas, 2 xfail históricos**, cero fallos, 283,85 s. Las 62 rutas conservan la huella previa. |
| Focalizada tras ese ajuste: evaluador/UI + contrato F09 + precisión | **136 aprobadas**, cero fallos, 33,38 s. Incluye los tres casos adicionales. |
| DOCX real | Contenido, datos, estados, posición y cobertura comprobados en temporales; se preservan figuras y conclusiones locales. No se hizo revisión visual de paginación en Word. |
| Suite completa final, tras el ajuste de filas omitidas | **683 aprobadas, 2 xfail estrictos históricos F03, cero fallos**, 280,67 s, exit 0; ningún XPASS inesperado. |
| Huella de 62 rutas mecánicas | Coincide en ambas ejecuciones completas con la anterior: `cb2e0d12310d9067b0243cc12ea504de0833b1ce8599b54ddeaad6890db34dce`. Se registran geometría, cargas y V/M en las mismas 31 posiciones por ruta del instrumento previo. |
| Revisión estática/Git | AST y whitespace de los diez archivos Python de esta etapa correctos. status, diff --stat, diff --name-only y diff --check revisados; sin errores. |
| Conservación | De los 123 archivos iniciales, **116 idénticos**, siete modificados dentro del alcance; cuatro archivos nuevos. Producción mecánica, persistencia, instrucciones, auditorías, backups, ejecutable y pruebas históricas conservados. |

El total final se explica por 627 aprobadas de §25 + 2 diagnósticos de §26 + 54 casos nuevos de esta implementación = 683. Los dos diagnósticos cambian su contrato de omisión a detección longitudinal, conservando las referencias; ningún xfail se elimina. Se repitió la suite completa por el ajuste final de datos parciales, no para ocultar un fallo o relajar expectativas.

Los siete archivos previos modificados son este plan, longitudinal_profile.py, section_check_panel.py, reactions_tab.py, main_window.py, memoria_calculo_docx.py y test_longitudinal_verification_diagnostic.py. Los cuatro nuevos son component_check.py, longitudinal_check.py, test_longitudinal_check.py y test_longitudinal_check_ui.py. El diff global contra HEAD sigue incluyendo trabajo previo; esta lista y las huellas distinguen la intervención actual. No se tocaron build/dist, caches del proyecto, empaquetados ni la carpeta temporal cuya limpieza había sido rechazada. No se hicieron commit, push, merge ni rebase.

**Estado de F11:** resuelto en el alcance de envolvente de flexión longitudinal para las geometrías por tramos respaldadas y el dominio declarado, con salida explícita cuando no puede acreditarse. La precisión de §25 permanece. No se convierte una cobertura parcial en aprobación global. Siguen fuera de este alcance la envolvente longitudinal de cortante, interacción resistente, fenómenos no modelados y los pendientes de F03/materiales/colaboración. No se declara validación estructural general ni certificación matemática por redondeo dirigido.

## 28. Revisión del cierre de F11: dictamen y defecto de vigencia de pantalla

### 28.1 Estado y dictamen

Revisión del 2026-11-17 sobre `main`, HEAD `f04813e71cc7817851c91b321874cd39fe46b1de`, con **17 archivos versionados modificados y 28 sin seguimiento previos**. Se contrastaron los SHA-256 de los 127 archivos registrados con la captura final de §27: **ninguna diferencia**. Por eso sigue aplicando la evidencia de 683 aprobadas, dos xfail históricos de F03 y las 62 rutas mecánicas sin variación. El commit solo no identifica este estado local.

**Dictamen: cierre integrado de F11 bloqueado por F11-R1, reproducido abajo.** No se encontró en las comprobaciones realizadas un defecto del evaluador que invalide las dos referencias o permita aceptar cobertura parcial. Se considera respaldada la evaluación de flexión de §27 dentro de sus hipótesis y límites numéricos; falta corregir la vigencia de la conclusión visible en la ruta histórica de Cálculo y verificación. No se reabre F11 por cortante, contacto, F03 u otros fenómenos fuera de alcance. No se modifica producción en esta revisión.

### 28.2 Contraste del método, resistencia y cobertura

Referencias a líneas del estado revisado, bajo `src/semi_beam/`:

| Punto revisado | Evidencia y conclusión |
|---|---|
| Perfil y dominio | `sections/longitudinal_profile.py:273,294,300,318`: orden y estaciones originales, altura/espesor afines, opciones discretas a derecha, chapón con extremo propio. `longitudinal_check.py:291–318` intersecta estaciones y dominio estructural, sin usar extensión legacy para acreditar resistencia. Omisiones/duplicados conflictivos impiden certificar interpolación. |
| Expresiones por tramo | `longitudinal_check.py:103,142,153`: rectángulos afines del perfil concreto y M cuadrático del diagrama concreto; materiales constantes por componente. Se acota cada fibra, no solo el máximo de M. Para cada fibra U=|N/D|, D=AJ−S²; la multiplicidad y conversión ×100 corresponden al verificador existente. |
| Denominadores, extremos y raíces | `:185–207,341–386`: Bernstein de igual grado, coeficientes del denominador con margen positivo; sin ese margen se refina o queda incompleto. Raíces de N'D−ND' son semillas, no prueba de exhaustividad. La prueba nueva elimina todas esas semillas y conserva el extremo dentro de la brecha declarada. Se cubren cambios de fibra/componente mediante todas las razones; el FS decisorio lo da el helper compartido. |
| Discontinuidades | `:299,328–339`: límites por eventos mecánicos y perfil; cada lado usa su momento polinómico y geometría lateral. Casos existentes de par ±, chapón, doble alma y par coincidente con chapón siguen pasando. No se impone M=0 en extremos cargados. |
| Tolerancias y terminación | `:31–36,345–386`: t normalizado, resguardo de coma flotante, brecha 10⁻¹⁰+10⁻⁸·|U|, 5000 evaluaciones y profundidad 45. La condición favorable exige además cota ≤1 (`:364`), no U≤1+tolerancia. Agotamiento/expresión no respaldada agrega diagnóstico y no completa cobertura. No es una certificación formal con redondeo dirigido, tal como declara §27. |
| Verificador extraído | `sections/component_check.py:36–102`, contrastado con `_component_flex_checks` del HEAD histórico: misma agrupación, materiales, |M|, multiplicidad, conversiones, umbral 10⁻⁹ kgf·cm, pisos 10⁻¹² y orden. Los cambios de §25 en transporte numérico permanecen: los valores no salen del texto visible. `flex_check.py:12` decide con FS crudo. |
| Resistencia versus cobertura | `longitudinal_check.py:64–71,249–318,387`: un FS desfavorable ya confirmado prevalece; falta de geometría/material o búsqueda acreditada impide cumplimiento global. Datos inválidos y omisiones se prueban sin sustituirlos por cero o extrapolación. Cortante sigue explícitamente separado. |
| UI y DOCX | `section_check_panel.py:714–737,2053`, `main_window.py:2818–2848,2890–2901,3216–3224`, `memoria_calculo_docx.py:1143–1149`: mismo servicio y texto compartido, exportación con panel privado y solución vigente. El cache incluye perfil original, arrays mecánicos, dominio, materiales/admisibles y FS; el spy existente descarta búsqueda extra por formato/redibujado. La salvedad confirmada de invalidación se detalla en F11-R1. |

Las pruebas focalizadas mantienen los dos contraejemplos: A, x=4000 mm y FS=2,5; B, x≈2872,90626724894 mm y FS≈2,76924267813036. También pasan cumplimiento con cobertura completa, parcial sin aprobación, fallo conservado con otra zona inválida, presupuesto agotado, datos no finitos y precisión a ambos lados del límite. Las mallas de contraste no se utilizan como única evidencia de cobertura.

### 28.3 F11-R1 — cumplimiento longitudinal anterior visible tras editar carga

**Defecto confirmado de integración; impide aceptar el cierre completo declarado en §27.** Alcance reproducido: modelo histórico de dos apoyos en Cálculo y verificación. El código de invalidación condicionada también comprende la ruta histórica de tres apoyos, pero no se presenta esa extensión como ejecución adicional. La opción EI variable ya invalida por otra rama; las pestañas de unidades tienen su propio mecanismo. No se afirma que toda la aplicación tenga el defecto.

**Caso mínimo:** L=8000 mm, apoyos en 0 y 8000, carga puntual central P, dos largueros idénticos con b=127 mm, alas de 12,7 mm, alma de 450×6,35 mm, material F24 admisible 2396,333 kgf/cm², FS exigido 2,9. Estaciones en 0,1000,2000,3000,5000,6000,7000,8000 mm. Referencia independiente por suma de rectángulos y equilibrio:

\[
 I=\frac{2[2(bt_f^3/12+bt_f(h/2+t_f/2)^2)+t_w h^3/12]}{10^4}
 =44183,51815213332\ \mathrm{cm^4},\quad c=23,77\ \mathrm{cm},
 \quad M_{\max}=PL/40\ \mathrm{kgf\,cm},\quad FS=2396,333I/(M_{\max}c).
\]

| Estado del estudio | P [kgf] | M máximo [kgf·cm] | FS independiente | Resultado esperado |
|---|---:|---:|---:|---|
| Inicial resuelto | 1000 | 200000 | 22,27143933614979 | Cumple |
| Carga editada válida | 10000 | 2000000 | 2,227143933614979 | No cumple; pendiente hasta disponer de la solución nueva |
| Texto manual editado inválido | `1e3` | No corresponde | No corresponde | Sin resultado vigente / incompleta |

**Ejecución observada:**

1. Cambiar la celda de magnitud a `10000` inicia el timer de 180 ms pero conserva el mismo objeto longitudinal y el texto «Cumple longitudinalmente», sin marca de pendiente.
2. Ejecutar `recompute_now()` obtiene RA=RB=5000 kgf, pero todavía conserva el FS=22,27144 y su cumplimiento anterior. El nuevo diagrama se transmite al panel al redibujar; recién entonces informa FS=2,22714 y NO CUMPLE.
3. Cambiar a `1e3` también conserva la aprobación anterior hasta validar. Al ejecutar el recálculo, F09 rechaza la entrada, borra la solución y deja incompleta. No se reprodujo que exporte esa entrada inválida.
4. Exportar inmediatamente con P=10000 genera un **DOCX real correcto**: NO CUMPLE, x=4000 mm, FS=2,22714393361, figuras presentes. Con los diálogos automatizados sin bucle de eventos anidado, el panel visible todavía dice CUMPLE. Después del redibujado, ambos resultados coinciden exactamente. Esto demuestra dependencia temporal de la sincronización de pantalla, **no cifras/figuras viejas dentro del DOCX** ni una regresión confirmada del snapshot de F05/F06.

No se usan sleeps ni esperas arbitrarias para provocar el caso. La duración visible en operación depende del bucle de eventos y redibujado; normalmente es transitoria. No se afirma que el documento final sea erróneo ni que el resumen permanezca obsoleto una vez completada la actualización.

**Causa:** `ui/reactions_tab.py:737–742` solo invalida inmediatamente cuando EI variable está activo o era la solución anterior. En la rama histórica agenda el recálculo conservando el contexto del panel. `:1172–1175` actualiza estado/reacciones pero solo entrega diagrama inmediatamente para EI variable. `main_window.py:1625–1629` agenda el redibujado posterior; `reactions_tab.py:550–554` recién entonces transmite el nuevo diagrama/contexto y recalcula el panel. El nuevo resumen longitudinal hereda esta ventana sin identificarlo como resultado anterior.

**Vacío de cobertura anterior:** `tests/test_longitudinal_check_ui.py:52–56` compara la exportación con pantalla después de llamar explícitamente `_plot_reactions_tab` y `refresh_results_from_context`. Es una prueba válida de acuerdo eventual, pero no acredita invalidación antes del redibujado. No se alteró esa prueba.

**Corrección mínima propuesta, no implementada:** invalidar el resultado/contexto longitudinal también al cambiar entradas mecánicas en la ruta histórica, con mensaje pendiente, antes de iniciar el timer. No basta limpiar la etiqueta si un refresh del panel puede reutilizar el diagrama anterior. Volver a publicar una conclusión solo al recibir el diagrama de la nueva solución; una entrada inválida debe dejarla incompleta. Reutilizar los contratos existentes, sin recalcular la envolvente en cada evento de formato, sin modificar el motor ni exigir esperas/Resolver. Para aceptar: antes del redibujado no hay un cumplimiento obsoleto; después, UI/DOCX coinciden con P=10000 y FS=2,227143933614979; con `1e3` no hay aprobación vigente. Ampliar esos contratos a edición de apoyos y modos históricos al implementar la corrección.

### 28.4 Evidencia ejecutada y conservación

Se agregó únicamente `tests/test_longitudinal_closure_review.py`:

- Una prueba numérica de aceptación: se suprimen las semillas de raíces; la cota y el valor encontrado siguen conteniendo/reproduciendo U=2,9/2,7692426781303596 dentro de la brecha configurada. El monkeypatch se restaura por test.
- Tres casos diagnósticos de F11-R1 (dos funciones, una parametrizada): carga válida, inválida y exportación real antes de redibujar. **Pasan porque reproducen el defecto; no son validaciones satisfactorias de invalidación.** El docstring y los nombres `reproduces` lo explicitan. Al corregir, deberán convertirse en regresiones del contrato deseado, conservando la referencia independiente. No se cambian ni agregan xfail para disimular el hallazgo.

| Validación de esta revisión | Resultado |
|---|---|
| Evaluador, UI/DOCX, dos diagnósticos, precisión y panel: `test_longitudinal_check.py`, `test_longitudinal_check_ui.py`, `test_longitudinal_verification_diagnostic.py`, `test_section_demand_precision.py`, `test_section_check_panel.py` | **105 aprobadas**, cero fallos, 35,45 s. Incluye DOCX reales y cambio de sección/cargas/apoyos/material/FS. |
| Nuevo archivo de revisión | **4 ejecutadas correctamente**, cero fallos de ejecución, 5,26 s: una aceptación numérica y tres reproducciones del defecto. |
| Evidencia completa de §27 reutilizada | **683 aprobadas, 2 xfail estrictos de F03, cero fallos**, 280,67 s. Los 127 SHA-256 coinciden al iniciar la revisión. No se declara que esta suite contenga los cuatro casos nuevos ni se infiere el cierre por su resultado. |
| Huella de 62 rutas reutilizada | `cb2e0d12310d9067b0243cc12ea504de0833b1ce8599b54ddeaad6890db34dce`. Código, pruebas y datos correspondientes sin cambios desde aquella ejecución; no se recalculan automáticamente en esta revisión sin cambios productivos. |
| Estado, diff y conservación finales | `git status`, `git diff --stat`, `git diff --name-only`, `git diff --check`: sin errores de whitespace. AST del test válido; comprobación explícita de whitespace de ambos archivos propios, también sin errores (son archivos sin seguimiento y el diff normal no los incluye). SHA-256: de los 127 archivos iniciales, solo cambia el plan; se agrega el test, total 128. Los 17 cambios versionados y los demás 27 archivos previos sin seguimiento permanecen intactos. |

Comandos: entorno `.venv`, RTK, `python -B` con `pytest.main`, Qt offscreen, `--noconftest -p no:cacheprovider --basetemp <temporal externo> -q --tb=short`. Se evita el conftest que crea caches del proyecto; temporales DOCX y MPLCONFIGDIR externos. Contenido de DOCX comprobado mediante python-docx; **no revisión visual de paginación en Word**. Las 109 ejecuciones focalizadas no incluyen los dos xfail históricos; estos siguen intactos.

La intervención propia se limita al nuevo test, esta sección y el encabezado de estado del plan. Se preservan producción, auditorías, backups, ejecutable ajeno, configuración y todos los cambios previos. No se toca la carpeta temporal cuya limpieza fue rechazada. No se hacen commit, push, merge ni rebase.

**Próximo paso:** corregir exclusivamente F11-R1 con las regresiones de invalidación indicadas y volver a dictaminar el cierre integrado. No reimplementar la búsqueda longitudinal. Mantener separados los pendientes F03 históricos y los estados de F02/F04/F07/F08/F10/F14/F16 de §20.8; en particular, contacto/suspensión y admisibilidad de materiales no se resuelven por esta envolvente. Las cotas numéricas siguen siendo un respaldo práctico del modelo declarado, no una certificación estructural general.

## 29. Corrección de F11-R1: invalidación inmediata y publicación independiente del dibujo

### 29.1 Estado inicial y reproducción

2026-11-17, `main`, HEAD `f04813e71cc7817851c91b321874cd39fe46b1de`. Se registraron SHA-256 de los **128 archivos iniciales**: 17 modificaciones versionadas y 29 archivos sin seguimiento previos, incluidos auditorías, backups, ejecutable ajeno y correcciones locales. Frente a la captura de §28 solo difería la última fila documental de conservación añadida al finalizar esa revisión; código y pruebas coincidían. Se mantienen los dos xfail históricos de F03.

Antes de editar, `test_longitudinal_closure_review.py` ejecutó sus cuatro casos: **4 pasaron en 5,15 s**, de los cuales tres confirmaban el defecto de §28, no su corrección. Se conservaron la prueba independiente sin semillas de raíces y las referencias numéricas. No se repitió la auditoría ni se cambió la búsqueda longitudinal.

### 29.2 Causa y cambio focalizado

La ruta histórica solo agendaba el recálculo y conservaba estado/diagrama/contexto antiguos; luego actualizaba reacciones, pero entregaba el diagrama al panel recién al dibujar. La invalidación inmediata ya existía para EI variable. Se reutiliza ese mecanismo para las ediciones mecánicas compartidas:

| Archivo | Cambio propio de esta etapa |
|---|---|
| `src/semi_beam/ui/reactions_tab.py` | `_invalidate_variable_solution` pasa a `_invalidate_solution` y se usa en toda programación de recálculo. Retira `_plot_state`, `_last_result`, diagrama y proveedores, limpia resultados y marca pendiente. `valueChanged` de geometría/apoyos conecta al mismo recorrido en ambos modelos; se conservan `inputEdited`, modos, offset y señales de tabla. Al terminar una resolución válida, construye el diagrama con `build_V_M` existente o toma el de EI variable y llama `set_diag` antes de emitir la solicitud de dibujo. |
| `src/semi_beam/ui/section_check_panel.py` | Estado booleano transitorio `_longitudinal_pending` y `set_longitudinal_pending`: retiran resultado/contexto y muestran «pendiente de cálculo; sin resultado vigente». Un refresh mientras se espera no consulta el cache ni fabrica un resultado de cobertura. El nuevo proveedor/contexto resuelto termina ese estado. |
| `src/semi_beam/ui/main_window.py` | Un redibujado con estado inexistente no reinicializa un diagrama ya retirado: preserva el estado pendiente del panel. No se modifica el flujo DOCX. |
| `tests/test_longitudinal_closure_review.py` | Las tres caracterizaciones de defecto pasan a exigir invalidación, recuperación y acuerdo UI/DOCX sin dibujo. Agrega nueve casos de geometría/modo, ediciones consecutivas y entrega diferida de búsqueda. Total: 13 casos, incluida la prueba numérica independiente original. |
| `tests/test_active_deflection_supports.py` | Dos parametrizaciones conservan comprobaciones de vínculos activos, reacción cero y apoyos posteriores al recálculo. Durante una edición ahora esperan ausencia de snapshot/flecha, en lugar de conservar el snapshot anterior; así no se puede volver a presentar su conclusión resistente. No cambian los apoyos ni la referencia mecánica. |
| Este plan | §29, estado del encabezado y fila F11 del inventario. §28 permanece como registro del defecto. |

El cache numérico previo del panel no se expone durante el estado pendiente: falta el contexto y se retorna sin evaluarlo. Solo puede reutilizarse después de recibir una solución válida con la misma clave numérica ya definida en §27. No se introduce otro cache, versión persistida ni infraestructura asíncrona. La prueba de ediciones consecutivas verifica **una resolución y una evaluación longitudinal**, sin una segunda búsqueda al redibujar/refrescar.

**Respuestas diferidas:** el cálculo directo es síncrono en el hilo de UI; su QTimer único agrupa ediciones y lee las entradas actuales. El worker de optimización sí puede terminar después de una edición. Se incorpora únicamente una bandera por búsqueda (`_search_inputs_changed`), reiniciada al arrancar: si cambió una entrada de su configuración, `_on_search_finished` descarta la respuesta con explicación y no aplica el candidato. No se cambia el optimizador, su objetivo, cancelación ni resultado matemático. No se impide publicar un cálculo directo nuevo mientras el worker anterior termina. No se requiere un contador general de revisiones.

### 29.3 Estados y evidencia antes/después

| Evento | Antes (§28) | Después comprobado |
|---|---|---|
| Editar P=1000→10000 kgf | Sigue visible CUMPLE, FS≈22,27144 | Inmediatamente: resultado/contexto longitudinal ausentes, snapshot/diagrama anteriores retirados y mensaje pendiente, antes del timer. |
| Finalizar recálculo válido | Reacciones nuevas, conclusión anterior hasta dibujar | RA=RB=5000 kgf y NO CUMPLE, FS=2,227143933614979, publicados sin redibujar. |
| Escribir `1e3` | Cumplimiento anterior visible hasta validar | Retiro inmediato. La validación F09 rechaza el texto; no queda solución vigente, se conserva diagnóstico de carga y el panel puede informar incompleta por ausencia de solución. No se cambia sintaxis. |
| Corregir `1e3` a `10000` | No estaba acreditada esa recuperación inmediata | Nuevo pendiente y después NO CUMPLE con el mismo FS independiente, sin interacción de dibujo. |
| Redibujado/refresh atrasado | Podía volver a usar estado anterior | Con estado retirado no repone contexto, resultado ni cumplimiento. Se mantiene pendiente. |
| Cuatro ediciones antes del timer | Sin garantía de invalidación | `10000→1e3→2000→3000`: solo se resuelve la última; FS=2396,333·I/(3000·200·c), con I/c de §28. Un solver y una búsqueda longitudinal contados por spies. |
| Worker responde después de editar | Podía aplicar el candidato previo a la edición | Se recibe la señal real con un candidato del solver real, pero se descarta; se conservan carga 10000 y conclusión vigente. La prueba controla el momento de entrega, sin sleeps ni un thread competitivo. |
| Exportación inmediata | DOCX correcto, pantalla anterior hasta redibujar | DOCX real y UI contienen exactamente el mismo resultado/posición/cobertura antes de dibujar: x=4000 mm, FS=2,22714393361 mostrado, NO CUMPLE; figuras presentes. |

La referencia independiente sigue siendo I=44183,51815213332 cm⁴, c=23,77 cm, M=PL/40 kgf·cm y FS=2396,333·I/(M·c), no una llamada al evaluador auditado. Se conservan precisión, umbral de demanda y criterios resistentes.

### 29.4 Validaciones

Se usa el entorno y mecanismo de §28: RTK, `.venv`, Qt offscreen, `python -B` con `pytest.main`, `--noconftest -p no:cacheprovider --basetemp <temporal externo> -q --tb=short`, sin escribir caches del proyecto. DOCX y MPLCONFIGDIR quedan en temporales externos. No se instala ninguna herramienta.

| Validación | Resultado |
|---|---|
| Reproducción antes del cambio | 4 casos pasaron, 5,15 s; tres reproducían la conducta incorrecta. |
| Primera focalizada: F11-R1, integración longitudinal, apoyos, consumidor de optimización y EI variable UI | **46 aprobadas**, 53,75 s, sin fallos. |
| Focalizada ampliada: F11-R1, dos contraejemplos, precisión y panel | 60 aprobadas y 4 fallos de configuración en las nuevas pruebas de tres apoyos: usaban x_t=8000 con máximo vigente L−500=7500. Se corrigió exclusivamente ese estímulo a x_t=7000, conservando las aserciones y tolerancias; no era un fallo de producción. |
| F11-R1 completo después de corregir las entradas de prueba | **13 aprobadas**, 12,62 s, sin fallos. Los tres casos antes diagnósticos son ahora regresiones del comportamiento corregido. |
| Suite completa final | **696 aprobadas, 2 xfail históricos de F03, cero fallos y ningún XPASS inesperado**, 310,05 s. Incluye los dos contraejemplos longitudinales, precisión, panel, EI variable, consistencia DOCX y las nuevas regresiones. |
| Huella mecánica ejecutada de nuevo con la suite | **62 rutas**, SHA-256 `cb2e0d12310d9067b0243cc12ea504de0833b1ce8599b54ddeaad6890db34dce`, idéntico a §27/§28. Se registran geometría, cargas y V/M; no se infiere conservación resistente solo de esa huella. |
| Comprobación final del diagnóstico de carga | **2 aprobadas**, 2,79 s. Después de la suite se fortaleció la aserción del test para exigir «Fila 1» en el diagnóstico, y se actualizó su docstring. Producción sin cambios posteriores a la suite; no se repite toda por esa aserción ya ejecutada. |

La suite completa y la huella mecánica se ejecutaron nuevamente porque cambió el flujo compartido. Las 696 aprobadas son las 683 de §27, los cuatro casos añadidos en §28 (tres ahora convertidos en regresiones) y nueve casos nuevos de esta corrección. No se modifican los xfail históricos de F03. La revisión de DOCX es de contenido real mediante python-docx, **no revisión visual de paginación en Word**.

### 29.5 Límites y próximo pendiente

El alcance sigue siendo flexión longitudinal según §27: no se modifican Bernstein, raíces, fórmulas resistentes, materiales, unidades, criterios, cobertura ni geometría. No se implementan cortante longitudinal, interacción, contacto o suspensión. Los límites de coma flotante siguen declarados; no es certificación formal general del método ni de la estructura.

**Estado final:** F11-R1 cerrado en el recorrido de edición, invalidación y publicación comprobado. F11 queda resuelto para flexión longitudinal en el alcance respaldado de §27, incluida la precisión de §25; los datos incompletos y los tramos no acreditados no se convierten en cumplimiento global. No se reabre ni se cierra F03 como efecto de este cambio de UI.

La intervención propia comprende los seis archivos de §29.2, todos ya existentes; sin altas ni bajas. El cotejo SHA-256 preserva los otros 122 archivos iniciales. Se revisan `git status`, `git diff --stat`, `git diff --name-only`, `git diff --check`, AST de los cinco Python afectados y whitespace explícito de tests/documentación sin seguimiento. No se modifican dependencias, configuración, persistencia, motor mecánico, evaluador longitudinal ni archivos de empaquetado. No se tocan caches del proyecto ni la carpeta temporal cuya limpieza había sido rechazada. No se hacen commit, push, merge ni rebase.

Consultado el inventario de §20.8 y el orden de §12, el siguiente pendiente recomendado es **F07: definir y comprobar admisibilidad de reacciones según vínculo unilateral/bilateral**. Antes de implementar hace falta determinar qué apoyos del vehículo admiten tracción y qué representa físicamente la suspensión/reparto. No recortar reacciones ni cambiar el sistema automáticamente. Los dos xfail históricos de F03 y F02/F04/F08/F10/F14/F16 conservan su estado; F15 mantiene la corrección de selección de candidatos. No se implementa ninguno en esta etapa.

## 30. Diagnóstico y propuesta de contrato F07 — 2026-11-17

### 30.1 Alcance y estado comprobado

**F07 permanece abierto. Esta etapa no implementa validación física.** La definición original está en `auditoria_2026-11-16.md:747–755`: las búsquedas pueden llamar factible a un candidato con reacción negativa; eso no garantiza contacto si el apoyo es unilateral. No afirma que toda reacción negativa sea un error de equilibrio ni que todos los apoyos sean unilaterales. §7 ya reproduce RA=−20, RB=120 y distingue este problema del solver. §20.8 conserva F07 pendiente; §29 recomienda definir el contrato antes de cambiarlo.

Estado inicial: `main`, HEAD `f04813e71cc7817851c91b321874cd39fe46b1de`, **17 archivos versionados modificados y 29 sin seguimiento previos**. Los SHA-256 de los 128 archivos iniciales coinciden con la captura final de §29, incluidas sus correcciones y pruebas. No se restaura ni se cambia de commit. La suite de 696 aprobadas/2 xfail y la huella de 62 rutas de §29 son evidencia anterior aplicable al código conservado, no una ejecución nueva de esta etapa.

Se inspeccionaron `domain/{supports,cases,labels,results,loads}.py`, `engine/{equilibrium,reactions,optimizer_loads,variable_ei}.py`, las rutas de `ui/{main_window,reactions_tab}.py`, preparación y generación DOCX, contrato de almacenamiento, documentación mecánica y pruebas relacionadas. Las referencias siguientes son relativas a `src/semi_beam/`, salvo indicación contraria.

### 30.2 Convenciones y representación: qué prueba el código

`domain/labels.py:6–40` y `docs/modelo_estructural.md:23–39`: x en mm; fuerzas en kgf aunque muchas etiquetas digan kg. Rp1/RA/RB/Rk/Rd/Rt positivos son ascendentes; P, q y **Rp2 positivos son descendentes**. Par externo positivo antihorario. Para una carga descendente P en x, con apoyos a<b:

\[
R_A+R_B=P,\quad R_Aa+R_Bb=Px,\quad
R_B=P\frac{x-a}{b-a},\qquad R_A=P-R_B.
\]

Una R negativa exige una fuerza descendente **sobre la viga modelada**. La conclusión «incompatible con contacto sin adherencia» requiere identificar esa interfaz física; no se puede deducir una ley completa de suspensión del nombre de un eje.

`domain/supports.py:7–32` contiene etiquetas, coordenadas, reacción y límites opcionales de posición. **No contiene leyes unilateral/bilateral ni límites de tracción**. `FixedSupport` significa posición conocida, no empotramiento. `BeamCase` incluso guarda Rp2 en un campo `hitch: FixedSupport` (`domain/cases.py:39–44`), pero su signo y uso efectivo lo convierten en carga, no vínculo. Los solvers directos reciben coordenadas y cargas, sin esos metadatos físicos. `ReactionsResult` conserva reacciones, residuos y notas (`engine/reactions.py:16–21`).

### 30.3 Inventario de vínculos y límites

En la tabla, «equivalente» significa reacción prescrita y solución de q/x_t por equilibrio; «real» significa reacción calculada para cada x_t candidato, usando los valores de entrada como límites. Ninguna capacidad tabulada acredita por sí misma resistencia a tracción.

| Configuración y vínculo | Representación y signo | Origen de R / límites existentes | Evidencia de tracción y validación actual | Decisión pendiente |
|---|---|---|---|---|
| Acoplado: tren delantero y grupo posterior | Dos resultantes Rp1/Rt, UP+; no reacción individual por rueda | Prescritas en equivalente; calculadas en real. Defaults delantero/posterior: 9200/9200 (2 ejes), 9200/15800 (3), 15800/15800 (4 conv), 16700/16700 (4 neum), kgf | No ley física declarada. Real compara valores absolutos con límites. Nombres de tren/ejes sugieren contacto, pero no definen la interfaz chasis/suspensión/suelo | Confirmar qué interfaz representan y si ambas resultantes deben ser no negativas |
| Semirremolque: perno rey Rp1 | Resultante vertical UP+, posición conocida | Equivalente prescrita; real calculada. Default 15000 Escalado / 9000 Estándar; editable | No prueba de capacidad vertical de tracción, ni dato separado para ella. No confundir retención longitudinal del enganche con capacidad vertical | ¿El modelo autoriza fuerza descendente en el perno? Si sí, ¿qué límite y evidencia? |
| Semirremolque: grupo Rt sin direccional | Segundo apoyo agregado UP+ | Rt defaults: 9400 (1 eje Estándar), 15800 (2), 22200 (3 conv), 23475 (3 neum) | Sin ley de contacto. Real: dos apoyos por equilibrio | Definir admisibilidad de la resultante agregada; no deducir contacto de cada rueda |
| Semirremolque: Rd y Rt con direccional | Tres posiciones Rp1, Rd, Rt; x_d=x_t−offset efectivo; UP+ | Rd default 9200. Rt 15800 (1+2), 18800 (1+1+1), 22200 (1+3, solo Escalado). Equivalente prescribe las tres; real usa redundante EI constante | Ninguna suspensión/resorte/contacto representado. Rd admite entrada negativa en su widget, incluso en equivalente; esto es aceptación sintáctica, no definición física | ¿Compatibilidad de apoyos rígidos o reparto de suspensión? ¿Restricción de signo por grupo? No resolver F03 aquí |
| Bitren: perno delantero Rp1 y Rt | Dos apoyos UP+; sin direccional en las opciones actuales | Defaults 14500/22200; prescripción/equilibrio según modo | Mismas omisiones de ley/capacidad de tracción. Solo se calcula la unidad modelada | Definir por separado el vínculo delantero y el grupo de ejes |
| Bitren: enganche posterior Rp2 | **Carga transferida descendente**, no apoyo activo | Entrada conocida ≥0; no reacción calculada de la segunda unidad | Excluido de la factibilidad de candidatos; la tabla histórica de usos puede compararlo consigo mismo. No es capacidad independiente (F14) | No incluirlo en un validador de apoyos. Un eventual contrato de transferencia requeriría otra tarea |
| Levante manual | Se conserva el caso efectivamente resuelto; no se elimina por R<0 | Direccional: se añade P=1300 en x_d y se resuelve con apoyo delantero/Rt. Primer eje: P=1200; grupos siguen como resultantes | No es algoritmo de pérdida de contacto. Apoyo con R=0 sigue activo. Ayuda histórica tiene discrepancias documentadas en F04 | Conservar esta rama; no usar F07 para cambiar levante ni redistribuir |
| Cálculo y verificación, dos apoyos RA/RB | Coordenadas fijas, fuerzas UP+; rotación libre | Calculadas por equilibrio. Límites `R_A_max`, `R_B_max` ≥0 | Solución matemática admite ambos signos. UI pinta porcentaje firmado; optimizador comprueba (C−R)/C. Ley física no seleccionada | ¿Mantener modelo matemático con admisibilidad desconocida o declarar vínculos del estudio? |
| Cálculo y verificación, tres apoyos histórico Rk/Rd/Rt | Tres apoyos verticales, redundante mediante EI constante | Calculadas; límites máximos por reacción. Búsqueda modifica posiciones/cargas según contrato existente | No elimina reacción negativa, añade nota. Bilateralidad algebraica no demuestra capacidad física | Misma definición de vínculo; F03/EI variable histórico sigue separado |
| Opción «Tres apoyos rígidos — EI variable» | **Explícitamente bilateral rígido**, sin asientos/deformación inicial, Euler-Bernoulli | Calculadas por compatibilidad con EI(x); no participa en búsquedas | R<0 matemáticamente admisible. UI/DOCX advierten que requiere vínculo capaz de resistir ese sentido y que no comprueban contacto/suspensión | Ninguna para conservar la solución ideal; capacidad física de tracción continúa sin verificar |

Evidencia del inventario: `ui/main_window.py:422–462,621–745,927–1023,1784–1833,1942–1987,2491–2553`; `ui/reactions_tab.py:263–280,909–919,1197–1261`; `engine/reactions.py:193–299`; `engine/equilibrium.py:76–195`; `engine/variable_ei.py:114–132,183–195,308–313`. La UI agrega el offset entre segundo eje y centro del grupo (`main_window.py:659–679`); no identifica cada rueda como apoyo independiente. La tabla enumera todas las familias de vínculo, agrupando variantes que conservan el mismo contrato.

### 30.4 Flujo actual y consumidores que pueden inducir una interpretación excesiva

1. Configuración de unidad → `BeamCase` y etiquetas. En equivalente, `solve_equilibrium` usa fuerzas prescritas; resuelve q y x_t sin comprobar contacto. Levante puede recalcular las reacciones después. No confundir una prescripción con capacidad certificada.
2. En real, `_evaluate_real_load_candidate` llama al solver de dos o tres apoyos; no recibe una ley de contacto. `_real_load_candidate_usage` (`main_window.py:1918–1940`) compara **abs(R)/C**, omite Rp2 y límites ausentes/no positivos. `_solve_real_loads_equilibrium:2055–2076` llama a las posiciones «admisibles», aunque también conserva las notas de reacción negativa.
3. En la búsqueda de Cálculo y verificación, `_limit_margin`/`_evaluate_config` (`engine/optimizer_loads.py:71–140`) usan **(C−R)/C**, omitiendo C≤0 mediante margen infinito. `feasible` significa satisfacer esas desigualdades; no evalúa contacto. F15 conserva correctamente el mejor candidato según ese criterio; no corrige F07.
4. `ReactionsTab._set_result_style:1242–1249` presenta una R negativa con porcentaje negativo verde si no excede el límite superior. Su nota sí incluye la advertencia del solver (`:1098–1101`). `main_window._reaction_limit_usages:2091–2141` usa valor absoluto, y C≤0 se muestra «no definido». **El significado de cero no es uniforme entre bandera de búsqueda y presentación**; no significa capacidad física ilimitada acreditada.
5. DOCX histórico: `main_window.py:3281–3347` transmite capacidades, apoyos y cargas correctamente diferenciados (F05/F06), pero `MemoriaCaso/Resultados` no transmiten una evaluación física por vínculo. La reproducción de §30.5 comprueba R negativa en el archivo sin advertencia de contacto. La opción EI variable sí tiene esa advertencia específica (`services/memoria_calculo_docx.py:836–848`). Los resultados resistentes locales/longitudinales siguen siendo de sección: no certifican los vínculos. F11 no se reabre por esta limitación.

### 30.5 Referencias independientes y reproducciones ejecutadas

Todos los valores siguientes son kgf, posiciones mm. Las referencias se obtienen con las dos ecuaciones de equilibrio anteriores, **no del motor auditado**. Casos simples: L=1500, a=0, b=1000, P=100. El solver y las entradas de cálculo directo admiten voladizo; los ensayos del solver no prueban por sí solos navegación UI. El último caso sí recorre configuración UI, búsqueda real, solución y DOCX.

| Caso | Esperado independiente / resultado actual | Lectura correcta |
|---|---|---|
| P en x=500 | RA=50, RB=50 | Compatible con dos vínculos que solo admitan compresión, **si esa es la ley adoptada**; no prueba límites no declarados |
| P en x=1200; C_A=C_B=200 | RA=−20, RB=120; ambas búsquedas lo aceptan por capacidades: uso real60%, margen mínimo0,4 | Equilibrio correcto; requiere fuerza descendente en A. Incompatible si A es contacto sin adherencia; desconocido si no se define el vínculo |
| Mismo caso, C_A=5, C_B=200 | Búsqueda firmada: factible, margen0,4. Real: no factible, uso400% | Diferencia confirmada entre contratos aritméticos; **ninguno demuestra** capacidad de tracción de A |
| Mismo caso, C_A=200, C_B=100 | Ambas lo rechazan por RB=120; margen−0,2 / uso120% | Exceso de capacidad configurada, independiente de la indeterminación física en A |
| Mismo caso, C_A=C_B=0 | Búsqueda firmada: factible/margen∞; real: factible/uso0% | Omisión de límites; no se puede concluir capacidad suficiente |
| P en x=1000 | RA=0, RB=100, sin nota negativa | Cero no elimina un vínculo activo; tampoco prueba estabilidad ante perturbaciones |
| P en x=999,999 /1000,001 | RA=+0,0001 /−0,0001; RB=99,9999 /100,0001 | Signo conservado, nota solo para el negativo |
| P en x=1000,00000001 | RA≈−10⁻⁹, RB≈100+10⁻⁹; también genera nota negativa | Sensibilidad sin tolerancia de signo. Este estímulo diminuto es del motor, no se afirma precisión de posicionamiento del widget |
| UI Semirremolque Escalado, 2 ejes, real: L=12000, perno1500, P=100 en0, límites200/200 | Búsqueda [6000,15000], paso50: 181/181 «admisibles»; elige15000. Rp1=1000/9=111,111111…, Rt=−100/9=−11,111111… | Tándem requiere tracción sobre la viga. Nota negativa en pantalla; DOCX contiene «R=-11.11 kg» y capacidad200, sin advertencia de contacto |

Para el último caso, equilibrio da Rt=−150000/(x_t−1500), Rp1=100+150000/(x_t−1500). Con límites iguales200, el mayor uso es Rp1/200 y decrece estrictamente con x_t: la posición15000 se deduce sin ejecutar el optimizador. A esa posición, suma de reacciones=100 y momento111,111111…·1500−11,111111…·15000=0. Se verifican residuos tanto en solución como exportación. **No se transforma este caso en un cálculo aceptable de vehículo.**

`tests/test_reaction_admissibility_diagnostic.py` agrega 11 casos: seis de signo/cero, cuatro combinaciones de capacidades y uno integral. Las expectativas que conservan la omisión son caracterizaciones explícitas; deben cambiar cuando se implemente F07, no cuentan como evidencia de corrección. La prueba previa de §7 y las pruebas bilaterales de EI variable se conservan.

### 30.6 Tolerancias: separar aritmética y decisión física

Actualmente los avisos del solver usan R<0 exacto (`reactions.py:215–218,288–293`); no hay banda neutra. La coincidencia de apoyos usa 10⁻⁹ **mm** y flexibilidad casi nula 10⁻¹² en la integral con EI factorizado: no son tolerancias para clasificar reacciones. El candidato real admite uso≤100+10⁻⁹ **puntos porcentuales**; la tabla de usos compara >100 exacto. El optimizador firmado compara margen≥0 exacto y el color directo usa R>C+10⁻⁹ **kgf**. Las diferencias se documentan, no se cambian aquí. El chequeo visual de equilibrio del2% (`main_window.py:1772`, `reactions_tab.py:1086`) tampoco acredita contacto ni debe reutilizarse como tolerancia de signo.

Las nuevas pruebas usan abs10⁻¹² kgf y abs10⁻⁸ kgf·mm para el caso de100 kgf/1000 mm; la integral UI usa rel10⁻¹², abs10⁻¹⁰ kgf y abs10⁻⁷ kgf·mm para la cancelación de momentos de orden10⁵. Estas son tolerancias de contraste de punto flotante, **no bandas de admisibilidad física**.

Propuesta numérica para la implementación posterior: conservar R y residuos originales; evaluar por separado `epsilon_R = atol_kgf + rtol * escala_fuerzas`, documentando escala de acciones/reacciones y error estimado del solver. Para equilibrio directo, un punto de partida a validar es atol10⁻⁹ kgf y rtol10⁻¹² (no2%); para redundantes, considerar también la incertidumbre de reacción acreditada por integración. Si esa incertidumbre es grande, el estado debe ser «signo no concluyente», no aumentar una tolerancia hasta dar cumplimiento. R<−epsilon_R requiere tracción; |R|≤epsilon_R significa cercano a cero, no fuerza recortada ni contacto robusto demostrado. Para un contacto unilateral y R negativa dentro de la banda, informar incertidumbre de signo, sin afirmar capacidad de tracción ni pérdida de contacto resuelta.

### 30.7 Contrato mínimo propuesto, todavía no implementado

**Recomendación única:** una evaluación pura y común de admisibilidad posterior a la solución, independiente de Qt y DOCX, que no resuelva de nuevo el equilibrio. Recibiría los apoyos activos **del caso resuelto**, sus reacciones numéricas originales, origen calculado/prescrito, significado físico confirmado o desconocido, límites con sentido explícito si existen y diagnóstico/tolerancias del solver. No inferir vínculos de una lista de cargas, de signos, de nombres abreviados ni de extremos geométricos. Reutilizar `active_supports` ya existente; Rp2 queda fuera.

Separar cuatro resultados por apoyo y a nivel de estudio:

| Eje de evaluación | Estados / significado |
|---|---|
| Solución matemática | Residuos y convergencia del modelo empleado; compatibilidad cuando el solver la acredita. «Equilibrio válido» no implica ley de vínculo válida |
| Admisibilidad del vínculo | Compatible con la ley declarada / incompatible / desconocida o signo no concluyente. Bilateral ideal admite ambos signos matemáticos, sin certificar resistencia física |
| Capacidad | Cumple / excede / no evaluada, por sentido de fuerza y límite aplicable. Un C positivo actual no se reutiliza automáticamente como límite de tracción |
| Cobertura de información | Qué apoyos y sentidos tienen ley/capacidad definida y cuáles faltan. Un incumplimiento confirmado se mantiene aunque otro apoyo sea desconocido |

Con evidencia actual ya se puede conservar el resultado bilateral ideal, reportar la necesidad de fuerza descendente, distinguir capacidad omitida y retirar la equivalencia verbal entre «pasa límites» y «físicamente admisible». Para declarar incompatibilidad por contacto en las rutas de vehículo falta la definición física siguiente. La propuesta no recorta R, no elimina apoyos, no cambia q ni redistribuye. La solución de un contacto que se abre sería otra etapa con autorización de modelo.

Puntos mínimos de integración futura:

- Un módulo acotado nuevo en `engine/` para esa evaluación y su resultado; sin segundo solver ni framework de contactos. Los contratos actuales de `domain/supports.py`/`results.py` son candidatos para transportar significado, no obligación de rediseñarlos.
- `ui/main_window.py`: `_evaluate_real_load_candidate`, `_real_load_candidate_usage`, `_reaction_limit_usages`, solución final/levante y preparación DOCX. Usar el mismo evaluador al clasificar candidatos y el elegido, evitando que una interfaz vuelva a llamar «admisible» a un resultado desconocido. La decisión sobre descartar candidatos incompatibles requiere aprobar antes las leyes; desconocido no equivale a rechazo automático del cálculo.
- `engine/optimizer_loads.py`: separar su margen objetivo existente de la admisibilidad y de límites no definidos; no cambiar objetivos/pasos como parte incidental. Definir expresamente cuándo una incompatibilidad física impide llamar factible al candidato. Conservar selección F15, cancelación y reacciones.
- `ui/reactions_tab.py`: texto/color y resumen por vínculo; advertencia de tensión requerida, sobrecapacidad o información insuficiente. `services/memoria_calculo_docx.py` y ambos preparadores de `main_window.py`: consumir el mismo resultado de la instantánea exportada, sin recalcular admisibilidad desde texto formateado.
- No hace falta hoy añadir una opción ni migrar `.sbeam`. Si luego se autorizan leyes/capacidades editables por estudio, se deberá definir su persistencia y compatibilidad; mientras falten, estudios antiguos deben conservar datos y quedar «sin definición física», sin inventar capacidades.

### 30.8 Decisiones físicas exactas antes de implementar

1. **¿Rp1/Rd/Rt de cada vehículo representan contacto rueda-suelo o fuerzas entre chasis y suspensión?** En el primer caso, confirmar contacto sin adherencia permite rechazar como incompatible R<0 significativa. En el segundo, hace falta la ley del conjunto y su relación con contacto; una suspensión que transmita fuerza en ambos sentidos no acredita por sí sola contacto de ruedas. No se inventa rigidez ni reparto.
2. **¿El perno rey delantero de semirremolque y bitren admite fuerza vertical descendente sobre la viga en este modelo?** Si no, R<0 significativa es incompatible. Si sí, es admisible por sentido, pero la resistencia a tracción queda no evaluada hasta disponer de capacidad vertical y procedencia. Esa capacidad no se obtiene de15000/9000/14500 por simetría.
3. **¿Qué significan los límites Rp/Rt/Rd y R_max actuales: máximos ascendentes, límites normativos de grupo u otra magnitud? ¿C=0 indica ausencia de definición o capacidad nula?** La respuesta determina comparación por sentido, estados de capacidad y uso de estos datos en búsquedas. La lógica actual trata C≤0 como omisión, no como apoyo incapaz de cargar.
4. **¿La pestaña genérica histórica debe declarar un modelo bilateral ideal o representar los vínculos de una unidad concreta?** En el primer caso conservar reacciones negativas con limitación física explícita; en el segundo exigir el mapeo confirmado. La opción EI variable ya declara el primer modelo; no hay motivo para cambiarla.
5. **Una vez definidas las leyes, ¿las búsquedas deben excluir soluciones incompatibles y mantener visibles las de información insuficiente como no certificadas?** Recomendado: sí excluir incompatibilidad confirmada, nunca presentarla como factible; distinguir «sin candidato físicamente acreditado» de fallo numérico. No activar otra topología ni resolver contacto automáticamente. Esta decisión cambia clasificación de candidatos, no el equilibrio ni la función objetivo.

Estas preguntas bloquean una implementación física general, **no este diagnóstico**. No se requiere elegir ahora suspensión, asientos o contacto activo: se mantienen pendientes y fuera del contrato mínimo propuesto.

### 30.9 Pruebas de aceptación futuras y orden

1. Acordar tabla de leyes/sentidos/capacidades y significado de cero; conservar desconocido donde falte evidencia.
2. Evaluador puro: positivos, cero y ambos lados de tolerancia; bilateral negativo válido matemáticamente; unilateral negativo incompatible; capacidad de tracción ausente no evaluada; exceso de compresión/tracción separados; entradas no finitas/residuos fallidos no dan cumplimiento; no mutar reacciones ni residuos.
3. Consumidores y búsquedas: mismo resultado en UI/DOCX, incluyendo casos equivalentes prescritos, reales calculados, directo histórico y bilateral explícito; conservar objetivos y F15. Ensayar candidato matemáticamente válido pero incompatible y ninguno físicamente acreditado; límites desconocidos no producen aprobación global.
4. Levante y bitren: validar exclusivamente vínculos activos, R=0 no elimina; Rp2 no es apoyo. Contrastar que V/M/reacciones y archivos guardados no cambien por la evaluación. No usar F07 para resolver F03/F04/F14.
5. Integración: editar datos, resolver/exportar inmediatamente, comprobación de texto y figuras desde misma instantánea; advertencias no desaparecen al mostrar cumplimiento de sección. Sustituir entonces las caracterizaciones de omisión por criterios físicos aprobados; conservar referencias independientes y xfail ajenos.

### 30.10 Validaciones y conservación

Entorno `.venv`, RTK, Qt offscreen, `python -B` con `pytest.main`, `--noconftest -p no:cacheprovider --basetemp <temporal externo> -q --tb=short`; `PYTHONDONTWRITEBYTECODE=1`, MPLCONFIGDIR y tempfile en temporal externo. Se evita el conftest que crea temporales/caches del proyecto. No instalaciones ni limpieza de la carpeta previamente rechazada.

| Validación ejecutada | Resultado |
|---|---|
| Diagnósticos nuevos, primera ejecución | 10 aprobados y 1 error del test: acceso al cache inexistente en FBDApp. Se usa el contrato vigente `tab.get_cache()` |
| Segunda ejecución | 10 aprobados y 1 expectativa textual errónea del test: `_fmt_plain` usa punto decimal, no coma. Se corrige solo la expectativa documental; referencia numérica intacta |
| Diagnósticos completos | **11 aprobados**, 6,66 s |
| Focalizada ampliada | **106 aprobadas, cero fallos/xfail/XPASS**, 14,80 s: diagnósticos nuevos, F07 previo, reacciones2/3, optimizador y consumidor, apoyos activos, API EI variable y su caso UI bilateral negativo |
| DOCX real | Incluido en el diagnóstico integral: capacidades y R negativa, residuos, posición elegida, figuras presentes y ausencia del diagnóstico físico. Es revisión de contenido, no paginación visual en Word |

No se repite la suite completa ni las62 rutas: producción, fixtures existentes y entradas históricas no cambian; la captura inicial coincide con §29. Los dos xfail históricos siguen intactos y no se incluyen en esta focalizada; no se anuncia un nuevo total de suite completa. Las pruebas de caracterización aprobadas **reproducen la omisión**, no demuestran su corrección.

Cambios propios: este plan (§30) y alta de `tests/test_reaction_admissibility_diagnostic.py`. No se modifica código productivo, auditoría histórica, dependencias, configuración, persistencia ni pruebas anteriores. F11/F11-R1 conservan su cierre acotado; F03 y el resto del inventario conservan su estado. Próximo paso: responder §30.8 y aprobar el contrato mínimo antes de implementar F07.

Control final: SHA-256 conserva los otros 127 archivos iniciales; solo cambia el plan y se agrega el diagnóstico. `git status`, `git diff --stat`, `git diff --name-only` y `git diff --check` revisados: las 17 modificaciones versionadas son previas; ahora hay 30 archivos sin seguimiento, frente a29 iniciales. Como el plan y la prueba son no versionados, se comprueban además AST y whitespace explícitos: sin errores. Git informa avisos LF/CRLF en archivos previamente modificados, sin errores de whitespace. No se hacen commit, push, merge ni rebase.

## 31. Implementación F07: contrato de diseño ascendente — 2026-11-17

### 31.1 Contrato autorizado y conservación

Esta etapa implementa la decisión posterior del usuario: tren delantero, direccional, tándem/trídem y perno rey delantero deben ejercer reacción ascendente sobre el chasis. Una reacción descendente significativa es incompatible con **este modelo de diseño**, aunque el equilibrio de un solver bilateral sea correcto. No se resuelve pérdida de contacto, suspensión, levantamiento automático ni redistribución.

Se confirmó `main`, HEAD `f04813e71cc7817851c91b321874cd39fe46b1de`, con 17 modificaciones versionadas y 30 archivos sin seguimiento iniciales. Se registraron SHA-256 de los 129 archivos. Frente a la captura de §30 solo difería el cierre documental agregado al finalizar esa etapa; código y tests coincidían. Se preservan correcciones locales, auditorías, ejecutable y backup ajenos. Antes de editar se ejecutaron nuevamente las62 rutas: 62 aprobadas, 77,28 s; SHA-256 `cb2e0d12310d9067b0243cc12ea504de0833b1ce8599b54ddeaad6890db34dce`, idéntico a §29.

Las capacidades de las rutas que reciben límites son máximos, nunca objetivos para ajustar la reacción. **No se modifica el modo equivalente**, donde las fuerzas son prescripciones explícitas del contrato existente: se evalúa su sentido, pero la capacidad queda no acreditada porque no hay un máximo independiente. Comparar una fuerza prescrita consigo misma certificaría algo que ese dato no demuestra.

Se conserva la lectura histórica de capacidad cero o negativa como **máximo no definido**, comprobada en ambas búsquedas y en la UI de §30. No se interpreta como capacidad infinita ni como capacidad física nula. La nueva clasificación es no acreditada. El guardado/carga conserva el cero y el esquema/versionado anterior; no se serializa la evaluación derivada.

El ejemplo físico aportado por el usuario, 25500−3300=22200 disponibles para la fuerza transmitida por el chasis, no genera código de descuento ni constantes nuevas: el máximo ingresado ya representa esa disponibilidad. No se vuelve a restar tara. Rp2 posterior sigue siendo una carga transferida y queda fuera de los apoyos evaluados.

### 31.2 Evaluador común y estados

Nuevo `src/semi_beam/engine/reaction_admissibility.py`, sin Qt ni cambios al solver:

- `evaluate_reactions`: recibe reacciones de los vínculos activos, máximos disponibles y disponibilidad de solución. Conserva los valores originales en resultados inmutables; no recorta, invierte, redondea ni redistribuye fuerzas.
- `evaluate_support_points`: adaptador del contrato existente de apoyos activos y fuerzas resueltas. No infiere vínculos de máximos/mínimos de coordenadas ni del signo. Los consumidores suministran los apoyos del caso efectivamente resuelto; Rp2 no entra.
- `evaluate_variable_reactions`: interpreta físicamente el resultado bilateral y su estimación de incertidumbre, sin modificar `engine/variable_ei.py` ni activarlo en búsquedas.
- `ReactionAssessment` separa reacción/capacidad originales, dirección, condición de capacidad, validez de datos y tolerancias. `ReactionAdmissibility` agrega indicadores independientes `incompatible`, `overloaded`, `unaccredited` y `admissible`.
- `summary_lines` y la descripción por vínculo son comunes a pantalla y DOCX. Siempre explican que flexión es un control separado y que su cumplimiento no aprueba el conjunto.

| Condición | Resultado de apoyo / agregado |
|---|---|
| R ascendente y R≤C, C positivo finito | Admisible respecto de sentido y máximo, sin afirmar contacto efectivo ni estabilidad global |
| R>C | Excede capacidad; no admisible |
| R descendente significativa | Incompatible; no admisible, aun con capacidad suficiente según una comparación aritmética |
| R=0 | Sin carga; permanece activo; no acredita contacto efectivo ni estabilidad. Capacidad se comprueba por separado |
| R próxima a cero por punto flotante | Se identifica la proximidad sin cambiar R; no se afirma contacto efectivo |
| Máximo ausente/no positivo | Capacidad no acreditada; no se incluye en conjunto admisible |
| Reacción ausente/no finita, capacidad no finita o solución no disponible | Datos inválidos/información insuficiente; no se acredita cumplimiento |
| Incumplimiento en un apoyo e información insuficiente en otro | Se muestran ambos; el encabezado conserva NO ADMISIBLE, sin ocultarlo como simple desconocimiento |

Se comparan fuerzas numéricas, no textos de celdas. Los porcentajes son presentación firmada y los objetivos históricos de búsqueda se conservan como puntuaciones; ninguno sustituye al dictamen común.

### 31.3 Tratamiento numérico

Para clasificación de signo se usa por apoyo:

\[
\epsilon_R=10^{-9}\;\mathrm{kgf}+10^{-12}|R|.
\]

Es una banda local de punto flotante, no un mínimo positivo, una tolerancia de contacto ni una corrección de equilibrio. La reacción grande de otro apoyo no amplía la banda de este. Se distingue cero exacto de un valor próximo a cero; una demanda descendente de−0,0001 kgf continúa siendo significativa. En las escalas reproducidas de100–5000 kgf, la banda está varios órdenes por debajo de las diferencias físicas ensayadas. No se reutiliza el chequeo visual del2%. No se proclama una cota universal de error para geometrías mal condicionadas o todas las escalas admitidas por el motor.

La comparación de máximo es **R>C sin tolerancia de aceptación**: incluso el siguiente float sobre C se clasifica excedido. No se conserva la antigua discrepancia entre margen exacto, porcentaje100+10⁻⁹ y color C+10⁻⁹ como reglas de factibilidad; se reemplazan por la misma comparación en el evaluador. Las puntuaciones de búsqueda y los resultados mecánicos no se redondean.

EI variable ya aporta una estimación de error de reacción por diferencias de cuadraturas sucesivas. Se toma conservadoramente esa estimación de la redundante para los tres apoyos: los coeficientes de recuperación de los exteriores por equilibrio tienen magnitud≤1. Si la estimación excede la banda de punto flotante y no permite acreditar el sentido, o deja incierto un margen inferior al máximo, el estado es **no acreditado**, no «cumple» obtenido agrandando epsilon. Si R ya supera C, el exceso confirmado permanece visible. Se rotula expresamente «estimación, no cota rigurosa». Un fallo de convergencia continúa bloqueado por la ruta vigente, sin publicar la solución anterior.

### 31.4 Integración y selección de candidatos

| Archivo | Cambio propio de F07 |
|---|---|
| `engine/optimizer_loads.py` | Cada evaluación incorpora el resultado común; `feasible` requiere admisibilidad. Se mantiene margen firmado, recorrido, pasos, presupuesto, cancelación y desempate estricto. En ambos modos, un candidato admisible tiene precedencia sobre uno incompatible/no acreditado; entre admisibles se conserva el máximo margen. `feasible_best` sigue reservado a candidatos factibles, conservando F15. Se informan conteos de evaluaciones y sus motivos; pueden superponerse e incluyen reevaluaciones |
| `ui/main_window.py` | Candidatos reales y usos de apoyos consultan el evaluador; la búsqueda conserva mínimo uso máximo y desempate por cercanía al centro **dentro del conjunto admisible**. Si está vacío se conserva un candidato diagnóstico según la puntuación previa, nunca presentado como admisible. Conteos separados de incompatibles, sobrecargados y no acreditados. `SessionCache` transporta la evaluación de los apoyos resueltos; resúmenes y ambas preparaciones DOCX usan el mismo contrato |
| `ui/reactions_tab.py` | Evalúa el resultado vigente y sus máximos, también cuando el solver es bilateral EI variable. Publica diagnóstico al resolver, separado de flexión y del dibujo. Colores dependen del resultado común. Al aplicar una búsqueda, conserva el diagnóstico de la solución realmente publicada y agrega conteos/estado de búsqueda; no lo sustituye por notas anteriores |
| `services/memoria_calculo_docx.py` | `MemoriaCaso` admite una evaluación derivada opcional. El documento consume sus líneas comunes después del resumen; no vuelve a calcular fuerzas ni admisibilidad desde strings. Sin evaluación, informa no acreditado. Conserva estructura general, figuras y verificaciones |

Las reacciones negativas matemáticas del modelo EI variable permanecen disponibles, con sus diagramas y deformación. El diagnóstico del diseño ascendente puede ser incompatible sin convertir en unilateral al solver. Las búsquedas continúan usando las rutas históricas de EI constante.

**Invalidación:** `ReactionsTab._invalidate_solution` retira también `_admissibility`; el recálculo inválido no recupera el estado anterior. `UnitTab.set_cache(None)` retira el resumen y nota de apoyos inmediatamente. Se utilizan las señales existentes de carga, capacidad, geometría, modo y levante. No se agrega sistema de versiones, worker, timer, persistencia ni segundo cache de cálculo. F11-R1 conserva su flujo. En unidades, exportar sigue construyendo una instantánea independiente: tras editar, la pantalla no conserva una aprobación vieja; puede quedar sin solución hasta resolver, y al resolver las mismas entradas coincide con el diagnóstico exportado. La pestaña de cálculo directo resuelve y publica antes de exportar, sin redibujado adicional.

En equivalente no se generan máximos nuevos. Los valores prescritos y q/x_t originales se conservan; aparece un diagnóstico explícito de capacidad no acreditada. El requerimiento ascendente sí se aplica a los vínculos activos, incluso si una reacción fue prescrita. No se convierte todo ese modo en cálculo por cargas reales.

### 31.5 Evidencia independiente antes/después

| Caso | Antes (§30) | Después |
|---|---|---|
| a=0,b=1000,P=100 en1200; máximos200/200 | RA=−20,RB=120; ambas rutas factibles | **Mismas reacciones**; ambas incompatibles en RA, no admisibles |
| Mismo caso, máximo delantero5 | Ruta firmada factible, ruta absoluta no factible | Ambas incompatibles por sentido. No se interpreta el5 como capacidad de tracción |
| P=100 en500, mismos apoyos, máximos200 | Fuerzas50/50 | Admisible respecto de sentido y máximos |
| Mismo caso, máximo delantero40 | Sobrecarga | Conserva50/50; excede capacidad en RA, UI y DOCX coincidentes |
| P sobre apoyo posterior / ligeramente antes y después | Cero o reacción pequeña firmada | Conserva valores; cero «sin carga», proximidad identificada, negativo significativo incompatible |
| Máximos0/0 | Factible por omisión de límites | No acreditado; se conservan ceros guardados, puntuación y desempate de candidato diagnóstico |
| UI real, P=100 en0, perno1500, máximos200/200 | 181/181 «admisibles», x_t15000, Rp1=1000/9,Rt=−100/9 | **0/181 admisibles**,181 incompatibles. Mismo candidato diagnóstico y mismas fuerzas, advertencia en pantalla y DOCX real |
| EI constante mediante opción EI variable; apoyos0/4000/8000, P=1000 en1000 | Solver bilateral con reacción posterior negativa | Solver convergente conserva Rk=691,40625,Rd=367,1875,Rt=−58,59375 kgf; interpretación del diseño incompatible, sin cambiar compatibilidad |

En los casos de dos apoyos, los esperados provienen de RB=P(x−a)/(b−a), RA=P−RB. Para el último, referencia analítica de fuerza redundante con vanos iguales: r=1000/4000=1/4, Rd=P·r(3−r²)/2, Rt=(P·1000−Rd·4000)/8000, Rk=P−Rd−Rt. No se obtienen esperados mediante el evaluador auditado. Se verifican residuos y compatibilidad por separado, conservando tolerancias mecánicas de la etapa anterior.

### 31.6 Pruebas y cambios de expectativas

Altas: `tests/test_reaction_admissibility.py` (contrato puro, incertidumbre y selección de candidatos) y `tests/test_reaction_admissibility_ui.py` (señales reales, edición consecutiva, entrada inválida/recuperación, DOCX, estudios con cero, equivalente y bilateral).

Se actualizan exclusivamente expectativas relacionadas:

- `test_reaction_admissibility_diagnostic.py`: conserva los esperados independientes; las banderas que reproducían la omisión ahora deben rechazar reacciones incompatibles. El DOCX debe incluir el mismo diagnóstico que pantalla, en lugar de acreditar su ausencia.
- `test_reliability_stage1_ui.py`: el antiguo caso F07 conserva−20/120 y60% como puntuación, pero exige `feasible=False` y diagnóstico incompatible. No se alteran las62 configuraciones ni los xfail.
- `test_optimizer_loads.py`: máximos0/0 conservan candidato inicial123 mm y empate infinito, pero ahora no acreditan capacidad. Las demás referencias F15, cancelación y límites de trabajo permanecen.
- `test_study_storage.py`: mantiene números/cargas/formato; adapta textos al diagnóstico común. En equivalente se espera resumen no acreditado, antes oculto. Rp2 continúa como carga pero deja de compararse consigo mismo como apoyo. No se agrega una capacidad de transferencia ni un cálculo acoplado (F14 no recibe cierre general).

Se comprueba con un registro de candidatos efectivamente evaluados que la selección real coincide con el mejor margen entre candidatos de reacciones independientes no negativas y bajo máximos. Una prueba controlada adicional impide que una puntuación incompatible artificialmente alta desplace al mejor admisible, en ambos modos. No se afirma optimalidad global.

### 31.7 Validación y límites de cierre

Mismo entorno que §30: `.venv`, RTK, Qt offscreen, `python -B`, pytest sin cacheprovider ni conftest que escribe temporales del proyecto, basetemp/MPLCONFIGDIR/tempfile externos. No instalaciones. Se conservan los dos xfail históricos.

Validaciones previas a la suite final: 48 aprobadas en18,50 s; ampliación de contrato/UI:83 aprobadas en29,83 s; ampliación con almacenamiento/exportación/EI:174 aprobadas y1 fallo por expectativa histórica de «límite13200» de Rp2. Se actualizó esa expectativa para exigir su exclusión como apoyo, manteniendo la carga. Focalizada final de contrato, UI/DOCX, F15, F11-R1 y ese caso: **89 aprobadas**,33,63 s. AST y `git diff --check` sin errores; avisos LF/CRLF preexistentes, sin normalización masiva.

El cierre de F07 se limita al contrato confirmado: sentido ascendente, máximos definidos, información insuficiente y diagnóstico coherente. No acredita contacto efectivo, estabilidad, rigidez de suspensión, resistencia de uniones ni validez estructural general. No resuelve los pendientes históricos F03 ni la interpretación de q negativa F08. La exclusión de Rp2 del control de apoyos no añade capacidad de la segunda unidad.

El siguiente pendiente recomendado, conforme al orden mecánico de §12, es **F03 en las rutas históricas todavía no integradas**: decidir si se restringe explícitamente la combinación de reacciones EI constante y deformación EI(x), o se autoriza integrar un modelo compatible en cada familia. El contrato ascendente de F07 no decide por sí solo suspensión, compatibilidad ni precurvatura. No se implementa esa decisión aquí; F02/F04/F08/F10/F14/F16 mantienen sus alcances pendientes.

### 31.8 Resultado final y comparación de las62 rutas

**Suite completa:747 aprobadas,2 xfail históricos F03, cero fallos y ningún XPASS inesperado,317,44 s.** Son las696 de §29,11 diagnósticos de §30 convertidos en regresiones y40 casos nuevos de esta etapa. No se retiran ni modifican xfail. La suite incluye F11/F11-R1, precisión, F15, referencias mecánicas, ambas búsquedas, guardado/carga y DOCX reales. Después se corrigió únicamente el texto de ayuda de Rp2 que todavía prometía compararlo como límite; el caso Bitren y el adaptador de apoyos ejecutaron **2 aprobadas adicionales,2,43 s**. No hubo cambio de comportamiento posterior a la suite.

La captura mecánica completa produce SHA-256 `97232e9007e88328741829637350c175530fc8cda448902af95ff468a767e157`. No se reemplaza a ciegas la huella anterior: se compararon los62 registros con la captura previa de esta misma etapa. **57 son idénticos**, incluida geometría, fuerzas, distribuidas, pares y31 muestras V/M; **5 corresponden a selección distinta en Cargas reales, tres apoyos, sin levante**:

| Configuración UI | x_t antes → después (mm) | Incompatibilidad del candidato anterior | Reacciones nuevas Rp1/Rd/Rt (kgf) |
|---|---:|---|---|
| Escalado índice3 / Estándar índice4,1+2 | 6000→7600 | Rp1=−518,768768769 | 0,859594225 /2106,690939250 /892,449466525 |
| Escalado índice4 / Estándar índice5,1+1+1 | 6000→7600 | Rp1=−486,199867152 | 12,814484465 /2101,178678847 /886,006836688 |
| Escalado índice5,1+3 | 15000→10700 | Rt=−501,397995550 | 540,948876838 /2449,145521836 /9,905601326 |

Son cinco rutas porque las dos primeras filas abarcan dos variantes cada una. Cargas idénticas en todos los pares: P=1000 en3000 y distribuida total2000 sobre[5000,7000], perno1500, L carrozable12000. Se conservan offsets, máximos, grilla y criterio; cambia el conjunto admisible por el contrato autorizado. Los candidatos anteriores son incompatibles; los nuevos tienen reacciones ascendentes y están dentro incluso de los menores máximos correspondientes a estas variantes.

Para separar selección de ecuaciones, se recalcularon las **10 geometrías fijas** (cinco anteriores y cinco nuevas) con el solver actual y se contrastaron contra sus fuerzas capturadas: **diferencia máxima0,0 kgf**, residuos de fuerza<10⁻⁸ kgf y de momento<10⁻⁶ kgf·mm. Además se reconstruyeron los diagramas de las **62 soluciones anteriores**, manteniendo sus geometrías y fuerzas originales: las31 muestras V/M de cada una son **idénticas bit a bit**. Esta es evidencia de conservación, no referencia de corrección física; las referencias analíticas independientes permanecen en los tests. No cambian `engine/{equilibrium,reactions,diagrams,variable_ei}.py` durante esta etapa.

Los DOCX comprobados son archivos reales temporales: sus párrafos incluyen vínculo, valor original, máximo y diagnóstico idéntico al evaluador vigente; conservan figuras y verificaciones resistentes. Se comprueban edición/exportación inmediata y snapshots de unidad. No se hizo revisión visual de paginación en Word.

**Archivos propios:** alta de `engine/reaction_admissibility.py` y los dos tests nuevos de §31.6; modificaciones de `engine/optimizer_loads.py`, `ui/main_window.py`, `ui/reactions_tab.py`, `services/memoria_calculo_docx.py`, los cuatro tests existentes enumerados en §31.6 y este plan. Total12 archivos, de los cuales9 existían y3 son nuevos. Todos los demás120 archivos iniciales conservan SHA-256. De los existentes afectados, `test_study_storage.py` era limpio; las demás modificaciones locales anteriores se preservan y se amplían de manera focalizada.

Se revisan `git status`, `git diff --stat`, `git diff --name-only`, `git diff --check`, AST y whitespace de archivos sin seguimiento. No se cambian dependencias, persistencia, entradas mecánicas, motores de equilibrio/deformación, búsqueda longitudinal, configuración ni auditorías históricas. No se toca la carpeta temporal cuya limpieza fue rechazada ni los outputs/caches del proyecto. No se hacen commit, push, merge ni rebase.

**Dictamen:** F07 cerrado en el alcance de clasificación del contrato de diseño confirmado y sus consumidores comprobados. Permanecen explícitos los límites de §31.7 y los pendientes del inventario; una solución matemática incompatible sigue disponible como diagnóstico, nunca como aprobación física.


## 32. F03 histórico: diagnóstico actual y decisión técnica propuesta — 2026-11-17

### 32.1 Alcance, estado y conservación

**Diagnóstico y diseño; ninguna alternativa implementada.** Rama main, HEAD f04813e71cc7817851c91b321874cd39fe46b1de. Al iniciar: 18 archivos versionados modificados y 33 sin seguimiento, todos previos. Los SHA-256 de los 132 archivos registrados coinciden con la captura final de §31. El commit por sí solo no describe estas correcciones locales.

Se preservan los cambios previos en AGENTS.md, modelo_estructural.md, domain/loads.py, engine/{diagrams,optimizer_loads,reactions}.py, services/{memoria_calculo_docx,study_storage}.py, ui/{main_window,number_parsing,numeric_delegate,reactions_tab,section_check_panel}.py, view/renderer_vm.py y los cuatro tests versionados de geometría compuesta, normalización, panel y almacenamiento. También se preservan módulos/tests nuevos de etapas anteriores, auditorías, ejecutable ajeno y backup; no se toca la carpeta temporal cuya limpieza fue rechazada. El inventario anterior se conserva en §31 y en el estado Git, no se atribuye a esta etapa.

Se aplicaron AGENTS.md, RTK global y skills locales RTK-Codex/Caveman. Se consultaron definición original de F03 (auditoria_2026-11-16.md:707), §§6,17,20–23 y cierres posteriores §§29–31. Las referencias de línea siguientes corresponden al working tree actual; las citas antiguas se mantienen como registro histórico. Rutas de producción relativas a src/semi_beam/.

Etiquetas: **C** confirmado por código, **E** ejecutado, **P** propuesta no aplicada, **I** inferencia condicionada.

### 32.2 Definición exacta y causas pendientes

F03 original agrupa la incongruencia entre modelo de apoyos y flecha:

1. Rp2 usado como apoyo y direccional levantado retenido como condición de borde: **corregido en §17**. El estado actual conserva vínculos activos aparte de las dos referencias de integración; una reacción cero no borra un vínculo. No se reabre esa corrección.
2. Reacciones hiperestáticas obtenidas suponiendo EI uniforme, combinadas después con deformación que usa I(x): **pendiente en rutas históricas, reproducido**.
3. Modo equivalente con tres reacciones prescritas: el equilibrio no impone compatibilidad; puede fallar incluso con EI uniforme. Era una limitación identificada en §20.5; ahora se aporta reproducción integral UI/DOCX.
4. Precurvatura/montaje: pendiente de definición física. Los dos xfail **no** prueban un fallo de precurvatura: usan camber=0 y comprueban desplazamiento elástico. No se propone cambiar la ley sinusoidal en esta etapa.

“Histórico” es concreto: selector **Modelo histórico** y constante HISTORICAL_REACTION_MODEL en ui/reactions_tab.py:247,468; su rama de tres apoyos llama solve_reactions_3support en :1160. También son históricos los solvers de las unidades y ambas búsquedas: no reciben perfil de rigidez. La opción explícita **Tres apoyos rígidos — EI variable** usa otra rama (:1137) y NO está afectada por esos xfail.

**Causa matemática C/E.** engine/reactions.py:228–299 no recibe E ni I. Construye un sistema primario con apoyos k/t y una fuerza unitaria ascendente en d; calcula:

\[
 R_d^{hist}=-\frac{\int M_0(x)m(x)\,dx}{\int m(x)^2\,dx}.
\]

Con EI constante el factor común se cancela y esta ecuación es válida para la viga continua ideal sin asientos. Con EI(x) general la ecuación compatible sería:

\[
 R_d^{EI}=-\frac{\int M_0(x)m(x)/EI(x)\,dx}
                  {\int m(x)^2/EI(x)\,dx},\qquad
 v_d=\int [M_0+R_dm]m/EI(x)\,dx=0.
\]

M0 es el momento del sistema primario, m el momento por unidad de fuerza ascendente. R en kgf, M en kgf·mm, x en mm, EI en kgf·mm²; la flexibilidad tiene unidad mm/kgf. La cuadratura constante ya corregida integra por tramos; **no falta densidad de puntos en esa cuadratura**. Falta la ponderación longitudinal por la misma rigidez.

engine/deflection.py:69–98 integra M/(EI) dos veces por trapecios y resta una recta para v(k)=v(t)=0. No hay tercera ecuación ni ajuste del tercer cero. Con reacciones equivocadas para ese EI, refinar esa integración converge al desplazamiento incompatible, no a cero (§32.5).

### 32.3 Flujo actual, rigidez y alcance de resultados

**C. Rigidez:** ambas pestañas devuelven E=21000 kgf/mm² (ui/main_window.py:1140, ui/reactions_tab.py:516). Los materiales resistentes aportan admisibles, no un E longitudinal. SectionCheckPanel.section_profile_snapshot (:2250) captura geometría numérica; build_inertia_profile_mm4 (:2273) delega en sections/longitudinal_profile.py.

El perfil interpola alturas y espesores de alma, construye las secciones y evalúa I; no interpola directamente I. Opciones discretas proceden de la estación izquierda, con estado derecho exactamente en la estación; chapón activo hasta su extremo incluido. Fuera de estaciones, el consumidor histórico prolonga los valores extremos (longitudinal_profile.py:294–339). Filas incompletas/descartadas dejan diagnósticos para el adaptador estricto; la vía histórica puede seguir con las restantes. No se cambia esa política.

I es del **conjunto**: doble T simple multiplicada por n_beams=2; CompositeSection ya contiene el conjunto, factor 1 (:246,337). E·I se expresa en kgf·mm². M para deformación es kgf·mm; el proveedor resistente convierte M/10 a kgf·cm (main_window.py:1109). No se introduce otro reparto por dos.

La vía histórica de flecha (main_window.py:2111–2144) toma 600 puntos uniformes de [0,L_viga], consulta M e I en ellos e invoca compute_total_deflection con las dos referencias activas exteriores y camber=30 mm. Sin perfil utilizable devuelve ausencia de deformación. No inserta necesariamente las fronteras o apoyos en esa malla. Su error de integración es distinto de la incompatibilidad F03.

La vía explícita captura el perfil, exige dominio completo y datos válidos mediante prepare_ei (:341–420), y usa el mismo EI para reacciones y campo elástico (variable_ei.py:183–307). El dominio de compatibilidad es [xk,xt]; para recuperar toda la deformación exige [0,L], incluidos voladizos. Sin extrapolación ni fallback. Su residuo central se controla; no se fuerza gráficamente. Las hipótesis son apoyos rígidos bilaterales, sin asientos ni deformaciones iniciales impuestas.

**Flujo C:** entrada → solve_equilibrium o solver histórico/variable → estado con cargas/reacciones y apoyos activos → build_V_M o diagrama del resultado variable → proveedores numéricos de sección/F11 → deformación correspondiente → representación y snapshot de exportación. En la exportación se recalcula y captura el estudio vigente: main_window.py:2770,2812,2847–2878 (Cálculo y verificación), :3068,3147,3181–3205 (unidades). Por tanto el DOCX histórico puede reproducir fielmente un modelo incompatible: **no es mezcla de estados F06**.

El contexto histórico de flecha guarda vmin de la **curva total**, utilizado, admisible y ok, pero no residuo del tercer apoyo (section_check_panel.py:761–791). El DOCX distingue la ruta variable, con compatibilidad y límite no evaluado, de la histórica, que publica “Conclusión parcial por flecha” según ok (services/memoria_calculo_docx.py:832–893). El giro histórico theta_rad corresponde a la parte elástica; la suma de precurvatura no es una solución de montaje.

| Ruta y opción visible | Vínculos / datos | Solver y EI | Resultados publicados y limitación confirmada | Cobertura existente |
|---|---|---|---|---|
| Cálculo y verificación, dos apoyos | A/B fijos; cargas conocidas; RA/RB incógnitas; límites F07 posteriores | solve_reactions_2support, sin EI; flecha usa E uniforme e I(x) | R/V/M independientes de EI por equilibrio. v/θ compatibles con dos ceros para rigidez válida y dominio suficiente, dentro del error del integrador. Precurvatura/criterio geométrico no acreditan montaje | test_reactions_2support, test_deflection, stage1_mechanics::test_variable_ei_two_support_deflection_converges_to_independent_fe |
| Cálculo y verificación, tres apoyos, Modelo histórico | k/d/t fijos; R incógnitas | solve_reactions_3support, EI uniforme implícito; flecha con I(x) | R/V/M correctos para hipótesis uniforme; no respaldados como solución de la misma viga rígida con EI variable. v/θ no satisfacen necesariamente el tercer vínculo | Dos xfail stage1_mechanics; diagnóstico directo nuevo |
| Cálculo y verificación, Tres apoyos rígidos — EI variable | Tres posiciones fijas; perfil explícito completo | solve_three_support_variable_ei + prepare_ei | R/V/M/v/θ coherentes con la misma EI; sin precurvatura; límite de flecha no evaluado. F07 interpreta aparte los signos/capacidades | test_variable_ei_api, test_variable_ei_ui, reference_proposal |
| Buscar cumplir límites / Buscar mejor margen | Dos o tres apoyos; se mueven cargas y posiciones según contrato | optimizer_loads.py:100,138,201, solvers históricos, sin perfil | En tres apoyos la selección y margen corresponden a EI uniforme; agregar EI puede cambiar candidato. La opción variable deshabilita ambas búsquedas. F15 y F07 no suministran compatibilidad | test_optimizer_loads, test_optimizer_loads_ui, reaction_admissibility |
| Acoplado, todos sus grupos, ambos modos | Dos vínculos efectivos: tren delantero/tándem | Equivalente: R prescritas, q/xt incógnitas; real: dos reacciones calculadas por posición candidata | No hay redundante de tres apoyos; número de ejes no es número de vínculos. Flecha histórica con dos referencias; validez condicionada a dominio y perfil | Matriz 62 rutas, active_deflection_supports |
| Semirremolque Escalado/Estándar sin direccional, ambos modos | Perno/tándem, dos vínculos | Igual distinción equivalente/real; sin EI en equilibrio | No reproduce el defecto hiperestático; no prueba suspensión ni geometría de montaje | Matriz 62 rutas; active_deflection_supports |
| Semirremolque 1+2, 1+1+1 y 1+3 donde disponible, direccional activo, Cargas reales | k/d/t; xd=xt−offset efectivo; entradas R son máximos F07; búsqueda de xt | main_window.py:1935–1991 → solve_reactions_3support; no EI en candidatos | Mismo defecto combinado que histórico directo; R y clasificación válidas bajo hipótesis uniforme, no automáticamente para perfil variable | Matriz de rutas y tests de búsqueda; mismo solver que xfail. No se afirma benchmark independiente de cada configuración |
| Esas configuraciones, Carga distribuida equivalente | Rk/Rd/Rt prescritas; q y xt por equilibrio | equilibrium.py:76–175, sin compatibilidad ni EI | R/q/xt/V/M son solución de equilibrio para las prescripciones; incluso EI constante puede no satisfacer v(d)=0 | reference_proposal::test_imposed_reactions_can_balance_but_violate_rigid_supports; diagnóstico UI/DOCX nuevo |
| Levante direccional activo | Elimina Rd del caso resuelto, mantiene carga automática | Solución final de dos vínculos; q/xt previo en equivalente, carga incluida en búsqueda real | No debe restringirse como “tres apoyos” por el nombre de configuración. En otros levantes, atender al conjunto activo real, no al flag aislado | active_deflection_supports; stage1_ui::test_lifted_directional_does_not_constrain_elastic_deflection |
| Bitren, ambos modos | Perno y tándem; Rp2 es carga transferida posterior | Dos apoyos; largo mostrado xt+2070 | Referencia de voladizo de §17 sigue válida; no es resolución acoplada de ambas unidades. Rp2 no crea redundante ni cero de v | active_deflection_supports::test_bitren_overhang_against_independent_elastic_reference |

Las familias con dos apoyos se consideran válidas **para esa incompatibilidad**, no certificadas para cualquier dato. El integrador histórico no valida cobertura estricta como la API nueva; apoyos fuera de la malla, perfiles incompletos y discontinuidades necesitan respetar sus límites documentados. No se ensayan aquí todas esas combinaciones ni se propone otra corrección.

**Separación F07/F11:** compatibilidad no es admisibilidad de sentido/capacidad. Los ejemplos de §32.5 tienen reacciones ascendentes y aun así pueden ser incompatibles. En equivalente, F07 no acredita máximos usando las propias prescripciones. Verificación de sección/F11 sigue siendo correcta para las solicitaciones recibidas; eso no hace que dichas solicitaciones representen otro modelo de rigidez. No hay evidencia nueva que reabra F07 o el evaluador F11.

### 32.4 Dos xfail: qué prueban y qué no

En tests/test_reliability_stage1_mechanics.py:

- :155–159, test_three_support_variable_ei_reactions_match_independent_reference: exige coincidencia con la referencia Hermite de 64 elementos para EI variable. Falla en las tres reacciones.
- :162–168, test_three_support_variable_ei_elastic_compatibility: exige v_elástica(600)=0 con atol=10⁻⁷ mm y luego compara la curva. Falla ya en el cero central. No es fallo de Rp2, levante, precurvatura ni selección incorrecta del par exterior.
- El helper three_support_current (:115) conecta expresamente solve_reactions_3support con compute_total_deflection usando otra I(x). Los tests son del **contrato combinado**. No implican que una función cuyo contrato no admite EI deba adivinarlo.
- No prueban la rama optativa ni todos los casos de vehículos. El diagnóstico directo nuevo confirma que la combinación también es alcanzable desde la UI real, sin sustituir las pruebas históricas.

### 32.5 Reproducciones ejecutadas y referencias independientes

**A. Dos xfail históricos, datos completos.** L=1200 mm; apoyos 0/600/1200; q descendente=0,1 kgf/mm en todo L; sin cargas puntuales, pares, asientos ni precurvatura. E=21000 kgf/mm², I(x)=10⁶(1+3x/1200) mm⁴. M se obtiene por corte independiente de las R devueltas. Malla de flecha 1201 puntos.

| Magnitud | Actual E | Esperado independiente |
|---|---:|---:|
| Rk [kgf] | 22,5 | 22,1913359651502 (analítico) |
| Rd [kgf] | 75 | 75,6173280696995 (analítico) |
| Rt [kgf] | 22,5 | 22,1913359651502 (analítico) |
| Residuos ΣF / ΣM0 | 0 kgf / 0 kgf·mm | Cero; no distinguen los repartos |
| v_elástica(600) [mm] | −0,000440385731151 | 0 en el apoyo rígido |
| Integración analítica con las R históricas [mm] | — | −0,000440407159733; confirma incompatibilidad, no error que desaparezca con malla |

Referencias: Hermite cúbico energético independiente (stage1_mechanics.py:78–112), contrastado con solución cerrada uniforme; antiderivadas polinómicas/logarítmicas de test_variable_ei_reference_proposal.py:50–103. No generan esperados con el motor auditado. La referencia analítica calcula las dos integrales de compatibilidad por tramos en t=x/L y usa la recurrencia de la integral de t^n/(1+3t).

| Refinamiento | Rd Hermite [kgf] | Malla histórica | v(600) histórico [mm] |
|---:|---:|---:|---:|
| 8 elementos | 75,616267245488 | 301 puntos | −0,000440064299866 |
| 16 | 75,617253924490 | 601 | −0,000440321445277 |
| 32 | 75,617323295426 | 1201 | −0,000440385731151 |
| 64 | 75,617327769039 | 2401 | −0,000440401802590 |

Hermite converge a la reacción analítica; la flecha histórica converge a un valor distinto de cero. Los xfail conservan sus tolerancias originales: R rtol=4·10⁻⁵ y atol=10⁻⁶ kgf; cero central atol=10⁻⁷ mm. No se ajustan al defecto.

**B. UI histórica con sección válida variable.** Nuevo test test_historical_direct_keeps_constant_ei_reactions_with_variable_section. Cálculo y verificación; L=8000, k/d/t=0/4000/8000; uniforme 800 kgf en [0,8000]. Dos perfiles I sin componentes opcionales: b=127 mm, alas t=12,7 mm, alma h=450 mm; espesor de alma 6,35/9,525/12,7 mm en estaciones 0/4000/8000. E=21000. Selector cambiado explícitamente a Modelo histórico.

Actual: R=(150;500;150) kgf, equilibrio cerrado; v_elástica central no nula (>10⁻⁵ mm en magnitud). Esperado para tres apoyos rígidos con ese perfil: (149,951434801455;500,097130397089;149,951434801455) kgf y cero central. Referencia independiente existente de test_variable_ei_ui.py:40–63: fórmula analítica de dos perfiles I y Gauss-Legendre 64 por vano, contrastado con 32. La opción compatible sigue pasando su comparación; el test nuevo no redirige el histórico para simular su corrección.

**C. Equivalente admitido por UI, EI constante, DOCX real.** Nuevo test test_equivalent_three_prescriptions_incompatible_even_constant_ei_docx. Semirremolque Escalado 1+2, sin levante; Carga distribuida equivalente; Lc=8000 mm, perno=0; Rp1=150, Rd=300, Rt=150 kgf. Offset visible=3375 mm desde segundo eje; offset del solver=3375+625=4000. Sin cargas manuales ni Rp2. Sección: mismo doble I del caso B pero alma de 6,35 mm constante y estaciones 0/8000; sin elementos opcionales.

Equilibrio manual:
\[
 q=(150+300+150)/8000=0,075\ \mathrm{kgf/mm},
 \quad 300(x_t-4000)+150x_t=q\,8000\,4000,
 \quad x_t=8000,\ x_d=4000.
\]
La inercia independiente por ejes paralelos del conjunto es:
\[
 I=2\left[2\left(\frac{127(12,7)^3}{12}
 +127(12,7)(450/2+12,7/2)^2\right)
 +\frac{6,35(450)^3}{12}\right]
 =441835181,521\ \mathrm{mm^4}.
\]
Integrando por tramos
\(M=(qL/4)x-qx^2/2+(qL/2)\langle x-L/2\rangle\)
con ceros exteriores:
\[
 v(L/2)=-qL^4/(384EI)=-0,0862204724487\ \mathrm{mm}.
\]

Actual: mismos R/q/posiciones, v_elástica central=−0,086220948244 mm. Referencia de **tres apoyos rígidos compatibles**: R=(3qL/16;5qL/8;3qL/16)=(112,5;375;112,5) kgf y v(L/2)=0. La diferencia no se resuelve variando EI: ya es constante.

Tolerancia diagnóstica del campo existente: cota conservadora O(h²), 4qL⁴/[EI·599²], para doble trapecio/interpolación del momento cuadrático por tramos. Se compara con la solución de las **prescripciones**, no se usa esa tolerancia para aceptar compatibilidad. R/posiciones se comprueban directamente; valores de sección independientes.

La curva histórica añade 30 sin(πx/L): v_total mínima=0 mm, utilizado=30 mm, admisible=60 mm, ok=True. Se abre un DOCX real temporal: contiene “Conclusión parcial por flecha: la viga CUMPLE”, el mismo contexto numérico y al menos tres figuras. Esto prueba la propagación del alcance no advertido, **no un fallo de actualización o datos antiguos**. No se hizo revisión visual de paginación en Word.

Estas dos pruebas nuevas son **diagnósticas de la omisión vigente**, no evidencia de corrección. Al implementar una restricción autorizada deberán exigir el diagnóstico público/no conclusión en esa ruta, conservando los datos y referencias independientes.

### 32.6 Comparación de alternativas y recomendación única

| Alternativa | Qué corrige / conserva | Cambios posteriores necesarios | Costo, riesgos y compatibilidad |
|---|---|---|---|
| **Restricción explícita de la conclusión no respaldada** | Evita presentar como verificación de una viga de tres vínculos una flecha incompatible. Conserva R/q/posiciones/V/M históricos y verificaciones resistentes condicionadas a ese modelo. Mantiene casos isostáticos y opción variable ya integrada | Política común de alcance basada en procedencia del solver, apoyos activos y perfil; consumidor de flecha y snapshot exportado transmiten estado/motivo. No basta cambiar una etiqueta ni apagar toda la aplicación | Cambio acotado de presentación/alcance, sin otro solver ni migración de fuerzas. Retira una conclusión de flecha en combinaciones antes mostradas; requiere aprobación explícita. No “corrige” R para EI variable: lo declara fuera de soporte |
| Integrar EI compatible en las rutas calculadas históricas | R/V/M/v/θ representarían el mismo perfil bajo modelo rígido aprobado; podría incluir búsquedas | Reutilizar prepare_ei y solve_three_support_variable_ei por candidato; snapshot inmutable al worker; invalidación de R/V/M/búsqueda/exportación al editar sección; manejo de cobertura/no convergencia, costo y cancelación | Cambia R, candidato y FS al abrir/resolver estudios históricos. Se necesita elección explícita/versionado semántico; no fallback. Cada búsqueda multiplica el costo adaptativo; hay candidatos fuera del dominio estricto. No soluciona por sí sola el equivalente |
| Integrar equivalente con compatibilidad | Podría producir tres ceros con EI común | Liberar una prescripción o cambiar incógnitas/cargas/posiciones; o definir suspensión y sus desplazamientos | **No es un reemplazo de función.** Cambia el problema físico y el contrato guardado. Faltan decisiones; no autorizada por F07 ni por la opción fija de §23 |

**Recomendación principal P: restricción explícita y localizada del alcance de deformación en rutas históricas no soportadas.** No se elige por rapidez: la reproducción C demuestra que ninguna integración de EI que conserve simultáneamente tres reacciones prescritas garantiza los tres ceros, y ya existe una opción compatible explícita para cálculo directo. La restricción hace veraz la salida sin convertir capacidades en resortes, cambiar prescripciones ni imponer el modelo ideal a la suspensión.

Contrato propuesto para una implementación posterior, sujeto a aprobación:

1. Conservar cálculo de equilibrio, fuerzas originales, V/M, búsqueda histórica y controles F07. Rotular la hipótesis de reacciones de cada resultado. No certificar con ese resultado una rigidez diferente. El cierre acotado F11 sigue referido al M/V del modelo identificado.
2. Dos vínculos realmente activos: conservar su recorrido; no restringir Rp2 ni un direccional ya levantado. No convertir una configuración nominal de tres ejes en “tres apoyos”.
3. Tres vínculos **calculados con EI uniforme** y perfil geométrico que acredita EI uniforme sobre el dominio: conservar alcance uniforme y los controles numéricos existentes. No deducir constancia mediante dos muestras o por igualdad de extremos: inspeccionar las reglas por tramos y componentes. Perfil faltante, ambiguo o variable: declarar “Deformación de tres apoyos no evaluada con este modelo/perfil”; no publicar OK/Cumple de flecha ni una curva total presentada como compatible.
4. Tres reacciones **prescritas**: conservar equilibrio y prescripciones; marcar compatibilidad no evaluada, incluso si el perfil es uniforme. Para el cambio mínimo recomendado, no emitir conclusión de flecha de tres apoyos en esta familia. No elegir automáticamente otra incógnita. Si se requiere conservar la curva como dato diagnóstico, eso debe aprobarse y rotularse con su alcance de dos referencias, sin aceptación ni presentación como deformada compatible.
5. La opción explícita variable existente permanece: mismo resultado compatible, sin precurvatura añadida, residuo controlado y límite de flecha no evaluado. Se puede orientar al usuario hacia ella para posiciones/cargas fijas; no convertir ni transferir un estudio equivalente silenciosamente.
6. Mantener separados los estados de solución mecánica, compatibilidad, F07 y flexión. Información insuficiente no debe convertirse en “no cumple” numérico ni en un resultado falso. Restricción no implica recorte de reacciones o pérdida automática de contacto.

**Responsabilidades mínimas futuras (no archivos creados ahora):**

- ui/reactions_tab.py: procedencia histórica/calculada frente a explícita, tres vínculos y snapshot actual. Reutilizar invalidación/recompute de §29.
- ui/main_window.py: pasar esa procedencia y active_supports desde SessionCache/ReactionsPlotState al cálculo/presentación y snapshot DOCX. Distinguir equivalente prescrito de cargas reales. Integrar el estado en _compute_deflection_result y los consumidores, sin duplicar políticas entre exportación y dibujo.
- Una evaluación pura pequeña de alcance, independiente de Qt, junto al contrato de deformación: entradas explícitas de procedencia, vínculos y perfil; salida evaluable/no evaluable y motivo. Es una **responsabilidad propuesta**, no un símbolo existente ni un framework.
- sections/longitudinal_profile.py: reutilizar geometría/cambios conocidos para acreditar el caso uniforme; no cambiar interpolación/extrapolación. Validar cobertura requerida antes de concluir.
- ui/section_check_panel.py y services/memoria_calculo_docx.py: transportar y publicar el mismo diagnóstico; eliminar solo la conclusión de flecha no respaldada, conservando conclusiones locales/longitudinales de flexión y F07 independientes.
- engine/reactions.py, equilibrium.py, optimizer_loads.py: no necesitan cambiar ecuaciones ni búsqueda bajo la alternativa recomendada. engine/variable_ei.py queda disponible sin activarse en otras rutas.
- Persistencia: restricción derivada de datos/modelo actual, sin guardar resultados ni añadir otro selector obligatorio. Estudios antiguos siguen cargando histórico y conservan fuerzas; al abrir/resolver deben mostrar claramente la limitación nueva. Una migración a EI variable sería otra etapa con autorización y contrato de versiones, no un efecto de esta.

### 32.7 Decisiones exactas pendientes y criterios de cierre

**Pregunta necesaria antes de implementar la recomendación:** ¿se aprueba retirar la curva y la conclusión “Cumple/No cumple” de flecha como resultado compatible en (a) tres apoyos históricos calculados con perfil no acreditado como uniforme y (b) equivalente de tres reacciones prescritas, manteniendo visibles equilibrio/R/V/M y verificaciones condicionadas al modelo, con un diagnóstico explícito y acceso manual a la opción compatible ya existente? La recomendación es **sí**. Es un cambio visible de una capacidad actual; esta etapa no lo aplica.

Si se necesita mantener deformación compatible en esas rutas en lugar de restringirla, las decisiones son otras, no implícitas:

- Para cargas reales/búsquedas: ¿se autoriza el modelo de tres apoyos rígidos sin asientos y EI del perfil en cada candidato, aceptando que cambien reacciones y posición elegida? F07 define el sentido permitido y máximos, **no** rigideces de suspensión.
- Para equivalente: ¿qué dato deja de ser prescripción y qué variables/objetivo quedan fijados? Mantener simultáneamente las tres R, q y posiciones de la solución de equilibrio puede ser incompatible; no hay una respuesta automática de EI.
- Para geometría total: ¿los 30 mm representan forma libre de tensiones o una forma impuesta al montar? Sin esa definición no se incorporan esfuerzos de montaje ni se convierte la curva total en prueba de compatibilidad. Asientos/suspensión requerirían datos adicionales, no constantes inventadas.

**Aceptación de una futura restricción:** controles públicos de UI y DOCX para ambos xfail combinados y ambos diagnósticos nuevos; ausencia de conclusiones/curvas compatibles cuando no evaluado; conservación de casos de dos apoyos, levante/Rp2 y tres apoyos calculados uniformes respaldados; coherencia de edición/invalidez/exportación inmediata; no resultados obsoletos; F07/F11/F15 conservados. No borrar los xfail para aparentar corrección: mantenerlos hasta que las regresiones públicas prueben el rechazo y documentar entonces la sustitución del contrato, como ya exigía §6.

**Aceptación si se autoriza después integración:** referencias uniforme, por tramos y continua de §20–23; misma EI para R/v; equilibrio y residuo central; perfiles/voladizos sin cobertura y no convergencia explícitos; cambios de sección recalculan búsqueda y V/M; guardado/carga no seleccionan otro modelo; cancelación no publica candidatos de una revisión anterior. No aceptar tres ceros forzados ni aprobar una búsqueda solo por F07.

**Estado:** F03 permanece abierto. Se confirma la validez del solver histórico bajo su hipótesis uniforme y del modo equivalente como equilibrio; se rechaza inferir de ellos compatibilidad con cualquier perfil. Los pendientes de montaje/suspensión quedan separados. Esta recomendación no declara cierre general de F03, de F07 fuera de su contrato ni de toda la auditoría.

### 32.8 Validaciones y archivos de esta etapa

Entorno .venv; Qt offscreen; bytecode deshabilitado; pytest mediante rtk proxy python -B - y pytest.main. Flags: --noconftest -p no:cacheprovider --basetemp en TemporaryDirectory externo -q --tb=short. tempfile.tempdir y MPLCONFIGDIR también externos para no ejecutar el conftest que escribe .pytest_tmp dentro del proyecto. No se instala nada.

| Comprobación ejecutada | Resultado / alcance |
|---|---|
| stage1_mechanics + variable_ei_reference_proposal, -rx | **38 aprobadas, 2 xfail, 0 fallos**, 0,54 s. |
| Los dos xfail con --runxfail, solo para inspeccionar aserciones | **Dos fallos diagnósticos esperados**, 0,28 s: diferencias de R y cero central arriba. Sin editar marcas ni expectativas; no son regresiones nuevas. |
| Nuevo test_historical_f03_diagnostic.py, -s | **2 aprobadas**, 4,35 s. Confirman omisiones presentes, incluida memoria DOCX real; no acreditan corrección. |
| Focalizada final: los dos archivos mecánicos anteriores + diagnóstico nuevo + test_active_deflection_supports + test_deflection + test_variable_ei_api + test_variable_ei_ui | **126 aprobadas, 2 xfail históricos, 0 fallos y ningún XPASS inesperado**, 29,93 s. Incluye la rama compatible, recuperaciones y DOCX de esa rama, apoyos corregidos e invariantes independientes. |
| Experimento numérico, sin archivos de proyecto | Cuatro mallas históricas y cuatro refinamientos Hermite; cifras §32.5. Refutar “más puntos resuelve F03”. |
| Evidencia anterior §31 | Producción idéntica por huellas; se reutilizan **747 aprobadas + 2 xfail** y conservación mecánica con entradas idénticas (57 huellas iguales, 5 candidatos F07 distintos justificados). No se vuelve a ejecutar suite completa/62 rutas, pues solo se agregan tests aislados y documentación. No se afirma que la suite anterior incluya estos dos tests. |
| Conservación y revisión final | git status, diff --stat y diff --name-only: siguen las 18 modificaciones versionadas previas; 34 archivos sin seguimiento, uno nuevo de esta etapa. git diff --check: exit 0, solo avisos LF/CRLF de archivos previos. SHA-256: de los 132 archivos iniciales solo cambia este plan; se agrega un test, sin eliminaciones ni diferencias productivas. AST del test y whitespace de ambos entregables: correctos. Git diff no incluye por sí solo estos entregables sin seguimiento; se inspeccionaron también directamente. |

Qt emite aviso de directorio de fuentes ausente en PySide6; no impide los tests ni la apertura/comprobación de contenido DOCX. No se realizó revisión visual de paginación en Word ni certificación formal de todas las combinaciones numéricas.

Archivos propios: actualización de este plan (cabecera y §32), alta de tests/test_historical_f03_diagnostic.py. No se modifica ningún archivo productivo, dependencia, configuración, persistencia, auditoría histórica ni test preexistente. Próximo paso: aprobar el alcance explícito de §32.7 e implementar únicamente esa política con sus regresiones; no activar EI en otras familias silenciosamente.


## 33. F03: restricción localizada autorizada de deformación histórica — 2026-11-17

### 33.1 Autorización, estado y límite de intervención

El usuario autorizó retirar la curva y la conclusión de flecha compatible en las combinaciones no respaldadas de §32. No se volvió a pedir aprobación ni se eligió otro modelo físico. Se conservan equilibrio, reacciones, DCL, V/M, búsqueda, F07, verificaciones resistentes y la opción explícita EI variable.

Estado inicial: main, HEAD f04813e71cc7817851c91b321874cd39fe46b1de; 18 archivos versionados modificados y 34 sin seguimiento previos. Los 133 SHA-256 coinciden con el cierre de §32. Se preservan esas correcciones, auditorías, ejecutable ajeno y backups. AGENTS.md, RTK global y skills locales RTK-Codex/Caveman aplicados. No se tocan dependencias, persistencia, solvers ni la carpeta temporal rechazada.

**Esta es una mitigación por restricción de alcance, no una corrección matemática de solve_reactions_3support ni una integración adicional de EI.** La fórmula histórica y su incompatibilidad con otra rigidez siguen disponibles como evidencia en los dos xfail.

### 33.2 Decisión común y condiciones exactas

Nuevo módulo independiente de Qt: services/deflection_scope.py. historical_deflection_restriction recibe vínculos activos del caso resuelto, procedencia prescrita/calculada, snapshot geométrico, E y dominio. No recibe magnitudes de reacción ni desplazamientos: no puede confundir R=0 con un vínculo eliminado ni aceptar una carga accidentalmente favorable.

| Caso resuelto | Disponibilidad aplicada |
|---|---|
| Dos vínculos activos, cualquiera de las rutas históricas | Conserva el contrato anterior de deformación; no impone aquí condiciones nuevas al perfil isostático. Rp2 sigue siendo carga. |
| Direccional eliminado por levante, quedan dos vínculos | Conserva la deformación del caso final. No usa el número nominal de ejes/configuración para restringir. |
| Tres reacciones prescritas, modo equivalente | Retira curva y conclusión de flecha compatible siempre, incluso con EI uniforme y equilibrio cerrado. No libera una prescripción ni cambia q/xt. |
| Tres reacciones históricas calculadas, perfil válido, completo y geométricamente uniforme | Conserva la deformación histórica y su criterio existente; identifica la hipótesis de reacciones con EI uniforme. |
| Tres calculadas, geometría longitudinal variable o uniformidad no acreditada | Retira curva y conclusión. No cambia las reacciones de EI uniforme. |
| Tres calculadas, perfil incompleto/inválido, EI no positivo/finito, cobertura insuficiente o apoyos fuera del dominio | Sin deformación; diagnóstico de perfil/dominio no acreditado. No extrapola para acreditar el caso hiperestático. |
| Tres apoyos rígidos — EI variable | Conserva íntegramente resultado compatible, residuo y campo elástico; no pasa por la restricción histórica ni suma precurvatura. |

Para tres calculadas, se reutiliza prepare_ei del perfil como **validador**, sin llamar al solver variable. Declara [0,L_viga], E escalar vigente y cobertura suficiente. No se inventan estaciones ni se copian fórmulas geométricas. Se conservan las políticas de interpolación y estaciones repetidas del perfil existente.

LongitudinalSectionProfile.has_uniform_geometry (sections/longitudinal_profile.py:324) comprueba firmas de los parámetros geométricos en todos los cambios conocidos y sus dos límites laterales: h, espesor de alma, doble alma, separación activa y estado del chapón. Altura/espesor/separación son afines dentro de cada tramo, y el resto de las dimensiones son globales. Firmas idénticas en todos esos extremos acreditan geometría constante según esas reglas, no solo I coincidente en los extremos de la viga. El chapón que termina dentro del dominio se detecta; si cubre todo el dominio, no introduce variación. No se usa una tolerancia para convertir variación en uniformidad.

Es una condición **suficiente y conservadora**, no necesaria para I constante: si dos geometrías distintas produjeran accidentalmente la misma inercia, no se certifica uniformidad con muestras. Se informa “no acredita EI uniforme”. La doble alma que falla la geometría existente continúa no acreditada; no se corrige su ambigüedad ni se afirma validación física de colaboración por esta comprobación.

Las dos referencias de integración siguen procediendo de los vínculos resueltos. En SessionCache se agrega solamente reactions_prescribed, derivado del modo y de la resolución final; no se persiste. Con levante que recalcula dos reacciones deja de describirlas como prescripciones para esta decisión. ReactionsPlotState directo conserva su procedencia calculada, sin nuevo selector.

### 33.3 Estado no disponible, UI y exportaciones

DeflectionUnavailable contiene status, reason y assumption; su contexto tiene únicamente kind=unavailable, status y reason. **No tiene v=0, extremos, admisible ni ok=False.** No se equipara a incumplimiento de flecha.

Mensajes principales compartidos literalmente entre UI y DOCX:

- “Deformación no respaldada: tres reacciones prescritas no acreditan compatibilidad, aun con EI uniforme.”
- “Deformación no respaldada: el perfil no acredita EI uniforme para los tres apoyos históricos. Use explícitamente el modelo EI variable para posiciones fijas.”
- “Deformación no disponible: perfil/dominio no acreditado.”, seguido del diagnóstico específico del validador.

Se agrega la hipótesis de la ruta y “Se conservan equilibrio, DCL y V/M.” No se selecciona la opción variable ni se transfieren entradas a otra pestaña automáticamente. “Use explícitamente…” se refiere a la opción ya disponible para posiciones fijas, no habilita búsquedas variables.

main_window._compute_deflection_result (:2134) consulta esta política **antes de evaluar M o integrar la deformación** en el caso restringido. Transporta el diagnóstico por el contrato de payload existente hacia pantalla y snapshot DOCX. El contexto de section_check_panel.set_deflection_context (:762) conserva ese estado sin cifras. No se almacena un campo elástico ni se suma precurvatura para una salida restringida.

_render_deflection_axis (:2194) retira líneas, extremos, leyenda y etiquetas de flecha, muestra el motivo y devuelve ausencia de curva para hover. Las curvas V/M y sus verificaciones siguen independientes. La información y ley de precurvatura existente no se alteran.

**Vigencia:** _invalidate_deflection (:1673) limpia de inmediato contexto, resumen, artistas y curva del inspector, y solicita un repintado sin esperar al timer del recálculo. Se conecta a las ediciones de entradas, levante y geometría mediante los mecanismos existentes. La recuperación usa el estado actual al consumir el redraw diferido; no se guarda otro cache, versión general ni tarea asíncrona. Los callbacks posteriores consultan el caso vigente y no pueden rescatar el campo retirado. F11-R1 mantiene su invalidación independiente.

Se distingue “Deformación pendiente: entradas modificadas” del diagnóstico definitivo de modelo/perfil no respaldado y de los errores de entrada F09. Al volver a una configuración respaldada se ejecuta el cálculo anterior con los datos actuales.

**DOCX:** ambas rutas de exportación pasan vínculos y procedencia capturados, incluidos los estudios resueltos en un snapshot independiente. Se omite Deflection.jpg cuando el payload es un diagnóstico. MemoriaResultados conserva None en cifras y aceptación de flecha. memoria_calculo_docx._add_deflection_section (:834) escribe el motivo y termina antes de cualquier fallback a cifras; también se omite la ecuación de aceptación geométrica en la base teórica de ese documento restringido. El generador descarta una imagen de flecha si el contexto indica unavailable. DCL, V/M, figuras de sección, controles F07 y conclusiones de flexión se conservan.

**JPG:** la ruta activa _export_plots_jpg_1200 (:2724) termina la edición y actualiza la representación vigente antes de exportar. Sin deformación vigente no genera ni actualiza Deformada.jpg; informa expresamente esa omisión. No borra un archivo previo del usuario en el destino. La ruta legacy solo exportaba DCL/V/M; no se modifica. No se detectó otro consumidor activo de la curva fuera de estos recorridos y el renderizador común.

Los cambios de disponibilidad son derivados del estudio: no hay campos nuevos en .sbeam, migración ni reinterpretación silenciosa de un estudio histórico como EI variable.

### 33.4 Evidencia antes/después y pruebas

Las entradas y referencias independientes completas de §32.5 se conservan:

| Caso | Antes | Después |
|---|---|---|
| Directo histórico, L=8000, q=0,1, k/d/t=0/4000/8000; alma lineal 1/4→1/2 in | R=(150;500;150) kgf y campo incompatible, frente a referencia compatible R≈(149,951435;500,097130;149,951435) | Mismas R y V/M; sin curva ni aprobación de flecha; diagnóstico EI uniforme no acreditado |
| Equivalente 1+2, L=8000, Rp1/Rd/Rt=150/300/150 kgf, EI constante | v central≈−0,086221 mm y “CUMPLE” del criterio total con precurvatura; referencia rígida exige R=112,5/375/112,5 | Prescripciones/q=0,075/posiciones intactas; UI y DOCX retiran curva/cifras/conclusión, muestran el mismo motivo |
| Tres calculadas, sección uniforme válida | Deformación histórica de EI uniforme | Mismo campo numérico, criterio y figura; se explicita la hipótesis uniforme |
| Dos apoyos, Rp2 o direccional levantado | Campos históricos bajo dos vínculos | Conservados; el número de vínculos activos gobierna la restricción |
| Opción explícita EI variable | Resultado compatible integrado | Conservado, sin nueva conexión a las búsquedas |
| Carga nula en tres apoyos históricos con perfil variable | Podía dar v=0 por accidente | Sigue restringido: cero de una carga no acredita el modelo |

Pruebas nuevas:

- tests/test_deflection_scope.py: **16 casos**. Componentes uniformes, altura/espesor variable con extremos iguales, chapón interior o completo, estados de doble alma, cobertura/filas/datos no finitos, prescripciones y dos vínculos.
- tests/test_deflection_scope_ui.py: **12 casos**. Conexiones reales de sección en cálculo directo y unidad real; retirada antes de eventos diferidos; recuperación idéntica del campo; V/M sin cambio; exportación inmediata por perfil variable/incompleto/chapón; DOCX respaldado de dos/tres apoyos; levante y cambio de modo; carga cero; snapshot de equivalente tras desactivar levante y edición durante diálogo; JPG omite curva y conserva archivo previo ajeno.
- tests/test_historical_f03_diagnostic.py: los dos casos de §32 ahora exigen la restricción pública. Se conservan las reacciones esperadas independientes y, para el equivalente, se calcula directamente el campo incompatible del integrador sin publicarlo como salida UI. No se cambian las referencias para ocultar la limitación.
- tests/test_main_canvas_partial_invalidation.py: un cambio de expectativa documentado: dos repintados (retirada inmediata + campo vigente) en lugar de uno. Sigue exigiendo **un solo** render de deformación, un cálculo de sección y preservación de los artistas DCL/V/M. No se toleran recálculos duplicados.
- tests/test_export_state_consistency.py: el helper de comprobación DOCX ahora distingue un campo de un diagnóstico. Para el segundo exige ausencia del renderizador/imagen/cifras y presencia del motivo exacto; para campos respaldados mantiene las comparaciones numéricas anteriores. No se retiran las comprobaciones DCL/V/M, cargas, verificaciones ni contenido del paquete.

Los dos xfail de stage1_mechanics.py:155,162 permanecen estrictos y sin cambios: las funciones matemáticas históricas siguen reproduciendo la incompatibilidad si se combinan directamente. Las regresiones ordinarias nuevas prueban que la aplicación no publica esa combinación como respaldada.

### 33.5 Validaciones

Entorno .venv, QT_QPA_PLATFORM=offscreen, PYTHONDONTWRITEBYTECODE=1 y python -B mediante rtk proxy. pytest.main con --noconftest -p no:cacheprovider --basetemp en TemporaryDirectory externo; tempfile.tempdir y MPLCONFIGDIR externos. Se evita escribir caches/outputs en el proyecto. DOCX de prueba exclusivamente temporales.

| Ejecución | Resultado |
|---|---|
| Primer contraste de los diagnósticos previos tras restringir | 39 aprobadas y 1 fallo esperado de contrato: el diagnóstico intentaba leer ok de un contexto ahora no disponible. Se actualizó la expectativa conservando el oráculo independiente. |
| Nuevas regresiones + invalidación parcial | 39 aprobadas y 1 diferencia de contrato de repintado: dos draw_event frente a uno. Se documentó la retirada inmediata sin aumentar el número de renderizados/cálculos. |
| Focalizada final: alcance/UI/diagnóstico, invalidación parcial, F11-R1, F07, F15, precisión, apoyos, EI variable e históricos mecánicos | **206 aprobadas, 2 xfail históricos, cero fallos y ningún XPASS inesperado**, 112,59 s. |
| Primera suite completa | **776 aprobadas, 2 xfail y 1 fallo**, 380,84 s: el helper DOCX anterior exigía render_deflection también para el nuevo diagnóstico sin campo. Reproducido aisladamente (1 fallo, 3,80 s) y adaptado al contrato autorizado como se describe arriba. Las 62 rutas ya coincidían; el guardado auxiliar de su JSON falló después por apuntar a un temporal ya cerrado, sin afectar la comparación. El runner final usa un temporal externo válido. |
| Exportación y alcance después de adaptar el helper | **53 aprobadas, cero fallos**, 81,04 s. Se reutiliza el mismo snapshot validado para evaluar la inercia de tres apoyos; no se vuelve a leer el widget durante esa recuperación. |
| Evaluación aislada sin Qt | Perfil uniforme y política ejecutados en proceso Python sin importar PySide6 ni crear QApplication. |
| Suite completa final y captura de las 62 rutas | **777 aprobadas, 2 xfail históricos, cero fallos y ningún XPASS inesperado**, 383,66 s. Comparación de las 62 rutas contra la referencia posterior a F07: **62/62 idénticas, ninguna diferencia** en entradas, reacciones y muestras V/M. SHA-256 del conjunto: `97232e9007e88328741829637350c175530fc8cda448902af95ff468a767e157`. JSON auxiliar `semi_beam_f03_scope_mechanical_0mgh2uot.json` en el temporal externo del sistema. |

Se comprobó contenido de DOCX reales respaldados y restringidos: motivos, ausencia/presencia de cifras y figuras, datos de renderizadores y coherencia con UI. **No se hizo revisión visual de paginación en Word.** El aviso del entorno PySide6 sobre su directorio de fuentes no impide estas verificaciones.

### 33.6 Estado y pendientes del inventario

**F03 mitigado por restricción de alcance en las rutas autorizadas:** se retira la publicación de deformación compatible no respaldada; no se afirma que el solver histórico admita EI variable ni que se resolvió la suspensión del vehículo. Continúan los límites matemáticos explícitos, los dos xfail, la definición de precurvatura/montaje y cualquier futura reformulación de tres prescripciones. La rama optativa ya compatible conserva su alcance y sus estimaciones numéricas.

F07 conserva sentido/máximos/información insuficiente, sin contacto no lineal. F11/F11-R1 conservan cierre exclusivo de flexión longitudinal respaldada y vigencia; F15 conserva selección de candidatos. No se cambian sus criterios.

Inventario todavía pendiente de §20.8:

| Hallazgo | Pendiente concreto |
|---|---|
| F02 | Documentación que niega búsqueda automática aunque la ruta real la realiza |
| F04 | Ayuda de levante discrepante con eliminación de direccional y búsqueda real; no definir suspensión por corregir texto |
| F08 | Interpretación/admisibilidad de q equivalente negativa |
| F10 | Aplicación de rangos de espesor de materiales; selección de admisible y alcance físico de colaboración |
| F14 | Capacidad independiente de transferencia Rp2/cálculo acoplado, si se requiere; la exclusión como apoyo ya está corregida |
| F16 | Peso propio/tara/carga útil sin balance automático; requiere contrato físico, no constantes inventadas |

**Próximo paso recomendado:** diagnóstico focalizado de F10, empezando por Material.covers_thickness y la selección del admisible efectivo según espesor por componente. El método existe pero no se aplica en el panel; hay evidencia concreta para estudiar rechazo/diagnóstico sin alterar resistencia por defecto. No implementarlo como parte de F03. Suspensión, asientos y geometría impuesta siguen decisiones de modelo separadas, no requisitos que esta restricción pretenda haber resuelto.

### 33.7 Archivos propios y conservación

| Archivo | Cambio exclusivo de esta etapa |
|---|---|
| src/semi_beam/services/deflection_scope.py | Nuevo: política de alcance y diagnóstico sin magnitudes ficticias |
| src/semi_beam/sections/longitudinal_profile.py | Prueba suficiente de geometría uniforme por tramos, sin cambiar su evaluación |
| src/semi_beam/ui/main_window.py | Procedencia derivada en sesión; política previa a integrar, retirada inmediata, render/exportación coherentes |
| src/semi_beam/ui/section_check_panel.py | Contexto de deformación no disponible, sin valores ni aprobación |
| src/semi_beam/services/memoria_calculo_docx.py | Motivo en lugar de cifras/curva/aceptación de flecha restringida |
| tests/test_deflection_scope.py | Nuevo: 16 comprobaciones del contrato |
| tests/test_deflection_scope_ui.py | Nuevo: 12 regresiones UI/exportación |
| tests/test_historical_f03_diagnostic.py | Referencias conservadas; exige retirada autorizada en la aplicación |
| tests/test_export_state_consistency.py | Comprueba tanto campo respaldado como diagnóstico, manteniendo trazabilidad mecánica |
| tests/test_main_canvas_partial_invalidation.py | Dos repintados justificados, un cálculo/renderizado |
| docs/confiabilidad_etapa1_2026-11-16.md | Cabecera y §33; registros anteriores preservados |

El diff global contra HEAD incluye las etapas previas y no representa esta intervención aislada. El contraste final de 136 huellas frente a las 133 iniciales identifica exclusivamente los 11 archivos listados: tres nuevos, ocho modificados y ninguno eliminado. Los demás archivos previos, incluidos auditorías, backups, ejecutable y las regresiones matemáticas estrictas, permanecen idénticos. Después de iniciar la suite final solo cambió este documento. Estado final: 19 archivos versionados modificados y 37 sin seguimiento, acumulando las etapas anteriores. Se revisaron git status, git diff --stat, git diff --name-only y git diff --check; este último terminó sin errores de whitespace (solo avisos de conversión LF/CRLF de Git). No se hace commit, push, merge ni rebase.

## 34. F10: diagnóstico de rangos de espesor y admisibles por componente — 2026-11-17

### 34.1 Alcance, estado inicial y evidencia

**F10 permanece abierto. Esta etapa no modifica producción, propiedades resistentes, criterios, geometría ni persistencia.** La definición original es “Rango de espesor/material no condiciona selección” (auditoria_2026-11-16.md:777–785): covers_thickness existe pero no se utiliza; la consulta por ID aplica el mismo valor fuera del rango; las columnas sigma_g1_40/50/60 no participan. La mención a sección transformada por E es una limitación física distinta: no se propone resolverla mediante el selector de espesor.

Se recuperaron también §20.8, §31–33 y los consumidores actuales. Rama main, HEAD f04813e71cc7817851c91b321874cd39fe46b1de. Estado inicial: 19 archivos versionados modificados y 37 sin seguimiento, con **136 huellas idénticas al cierre de §33**. No se restaura el working tree. AGENTS.md, RTK global y skills locales RTK-Codex/Caveman aplicados; alerta CodeBurn WARNING histórica de septiembre, alcance actual explicitado antes de editar.

Se distingue **C** (lectura de código), **E** (reproducción ejecutada), **P** (pendiente de definición o respaldo) e **I** (consecuencia inferida). Los tests diagnósticos que pasan demuestran omisiones actuales, no una corrección ni seguridad estructural.

### 34.2 Recorrido real y causa raíz

1. MaterialDB.from_txt lee semi_beam/data/materials_kgcm2.txt; default_materials_path contempla desarrollo y empaquetado (materials/material_db.py:56–173,176–197).
2. El panel ofrece todos los IDs cargados, sin filtrar por espesor; defaults F36 para alas/piso y F24 para alma (ui/section_check_panel.py:621–655). No hay edición de valores resistentes ni carga de certificado en ese panel.
3. _mat_sigma recibe **solo ID** y devuelve sigma_adm_kgcm2 (:657–663). No recibe componente, espesor, tipo de producto, dirección ni condición de suministro. Los tooltips muestran únicamente el valor.
4. _flex_materials (:937–943) produce un mapa ID→número. component_flex_checks (sections/component_check.py:36–102) obtiene geometría, agrupa por nombre de componente/material y calcula con ese número. No llama a covers_thickness ni conserva el espesor de producto en el resultado.
5. El evaluador longitudinal recibe el mismo mapa (:725–749; sections/longitudinal_check.py:153–177,265–280). Acredita el cálculo del campo resistente bajo esos admisibles, pero **no la aplicabilidad del material a cada espesor**. Su control de finitud/positividad no comprueba rangos ni sigma_basis.
6. _collect_section_export_cards (:1774 en adelante) reutiliza el cálculo numérico vigente; DOCX escribe σ adm, FS y CUMPLE a partir del payload (services/memoria_calculo_docx.py:475–503,773–806). No hay una selección alternativa de material en exportación ni mezcla de estados que explique F10.
7. export_state/import_state del panel (:2290–2416), UnitTab y ReactionsTab guardan IDs, geometría y FS requerido. services/study_storage.py guarda JSON, no catálogo, certificado ni fila normativa. Un archivo válido puede conservar una combinación material/espesor fuera de rango sin advertencia.

**Causa confirmada:** el contrato de transporte reduce el material a un escalar por ID antes de conocer/aplicar su espesor. No hay un selector de intervalos activo ni un espesor global equivocado utilizado como argumento: el argumento de espesor está ausente. La búsqueda longitudinal y DOCX heredan la misma falta de información. La consistencia entre consumidores no acredita el dato resistente.

### 34.3 Inventario resistente por componente

“Espesor” en esta tabla es el del producto físico que aporta el rectángulo; hoy **ninguno se consulta para seleccionar σ**. No debe sustituirse por altura de alma, ancho eficaz, suma de dos chapas o espesor total compuesto.

| Componente real | Material y procedencia | Espesor de producto disponible | Rango y valor actual | Consumidores y tratamiento |
|---|---|---|---|---|
| Ala superior de las dos vigas | Combo global material_top; default F36 | t_top_in ×25,4; opciones 7,9375–19,05 mm | Fila del ID; siempre sigma_adm_kgcm2, aunque fuera de rango | Flexión local/longitudinal/DOCX; sin diagnóstico de espesor |
| Ala inferior | Combo global material_bot; default F36 | t_bot_in ×25,4; independiente del ala superior | Igual contrato por ID | Flexión local/longitudinal/DOCX |
| Alma simple de cada viga | Combo global material_web; default F24 | t_web_in por estación ×25,4; opciones 4,7625–15,875 mm | Igual contrato; también σ/sqrt(3) en cortante | Flexión local/longitudinal y cortante local/DOCX |
| Cada chapa de doble alma | Mismo material_web | Cada chapa usa t_web; no 2t ni separación entre almas | Agrupadas como alma; ninguna consulta de espesor | Alcance sujeto además a validación geométrica existente; no se corrige aquí |
| Piso | Combo global material_piso; default F36 | 2;3;4;3,175;4,7625 mm | Fila del ID. **2 mm queda fuera de todos los rangos cargados** | Flexión compuesta cuando está activo; local/longitudinal/DOCX |
| Bastidor lateral, alas y alma | SAE1010 fijo por etiqueta bastidor* | 4,7625 mm fijo | [3;19] mm; 1835,489 kgf/cm², base TYPICAL_HR | Grupo Bastidor lateral; flexión local/longitudinal/DOCX |
| Refuerzo de bastidor | SAE1010 fijo; sus etiquetas también empiezan bastidor | 4,7625;6,35;7,9375;9,525 mm | Mismo valor de SAE1010 | Se agrupa con bastidor aunque el producto tenga otro espesor; requiere bastidor activo |
| Chapón | SAE1010 fijo | 6,35;7,9375;9,525 mm | [3;19] mm; 1835,489 kgf/cm² | Solo donde está activo según longitud/posición; flexión local/longitudinal/DOCX |

Evidencia: component_material_for_rect (component_check.py:11–25), base_component_rects (:27–34), SectionGeometry y rectángulos (longitudinal_profile.py:18–26,71–104,106–197); opciones del panel (:71–85,193–194). Los elementos opcionales conservan sus condiciones de colaboración existentes. E no pertenece a Material; el verificador usa inercia geométrica compartida, sin sección transformada ni módulos diferenciados. Esto se documenta como límite, no como defecto nuevo corregido.

El agrupamiento bastidor+refuerzo pierde el espesor individual antes del FS. Una futura consulta debe hacerse **por pieza antes de agrupar**, manteniendo el componente y material de origen; no basta con añadir un único espesor a cada grupo actual.

### 34.4 Qué contiene y qué no acredita el catálogo

Valores literales de materials_kgcm2.txt:2–14. Unidades declaradas kg/cm², interpretadas por el cálculo como **kgf/cm²**. El propio archivo identifica varias cifras con fluencia nominal/típica; el nombre sigma_adm no garantiza una reducción normativa aplicada.

| ID | Intervalo interno [mm] | sigma_adm [kgf/cm²] | Base declarada, sin validación externa automática |
|---|---:|---:|---|
| STR700MC | [3;10] | 7138,013 | MIN_GUARANTEED; Strenx 700MC sin sufijo D/E ni edición |
| STR700PLATE | [4;19] | 7138,013 | MIN_GUARANTEED; texto mezcla Strenx plate y clase S690QL/QL1 |
| STR900MC | [3;10] | 9177,446 | MIN_GUARANTEED |
| HDOX400 | [3;19] | 10197,162 | TYPICAL_NOT_GUARANTEED |
| HDOX450 | [3,2;19] | 12746,453 | TYPICAL_NOT_GUARANTEED |
| HDOX500 | [4;19] | 14276,027 | TYPICAL_NOT_GUARANTEED |
| MLC380 | [3;12,5] | 3874,922 | MIN_GUARANTEED |
| MLC420 | [3;12,5] | 4282,808 | MIN_GUARANTEED |
| MLC500 | [3;12,5] | 5098,581 | TARGET_MIN_CONFIRMED_BY_MTC; disponibilidad a confirmar |
| F24 | [3;100] | 2396,333 | NOMINAL_BY_STANDARD; nota fy=235 MPa, sin norma/edición/producto precisos |
| F36 | [3;100] | 3619,993 | NOMINAL_BY_STANDARD; nota fy=355 MPa, misma carencia de identificación |
| SAE1010 | [3;19] | 1835,489 | TYPICAL_HR; nota fy típico 180 MPa dependiente de condición |

DOMEX_PLACEHOLDER tiene rango [3;19] pero σ vacío: el loader lo omite. No hay series multirrango del mismo ID en el catálogo enviado. Por tanto no existen fronteras compartidas o huecos internos entre filas de un mismo material en ese archivo; fuera de su único intervalo no hay dato. La superposición entre IDs diferentes no constituye una regla de sustitución: STR700PLATE no es fallback de STR700MC.

**Procedencia:** tabla incluida en el repositorio; no contiene URL, edición normativa, certificado por colada ni número de ficha. sigma_basis, rm_basis y notas son metadatos cargados pero no intervienen en aceptación ni se trasladan al detalle resistente. No se encontró otro selector ni un certificado cargado por UI.

Contraste primario consultado el 2026-11-17, sin modificar datos:

- [SSAB, Strenx 700MC D/E, Mechanical Properties, nota 1](https://www.ssab.com/en/brands-and-products/strenx/product-offer/700/mc-d-e): producto laminado termomecánicamente para conformado en frío, rollos/flejes/hojas cortadas, EN 10149-2 S700MC. Publica 700 MPa y advierte reducción posible de 20 MPa para t>8 mm. El rango comercial publicado es 2–10 mm. La página consultada no identifica una edición de EN 10149-2 ni acredita el producto concreto del estudio. El ID genérico del proyecto no basta para asignarle silenciosamente esa ficha.
- [SSAB, Hardox 450, Mechanical Properties](https://www.ssab.com/en/brands-and-products/hardox/product-program/450): distingue sheet/plate y declara 1250 MPa como fluencia **típica, no garantizada**. Para plate muestra 3,2–80 mm entre sus intervalos. La coincidencia numérica con HDOX450 no transforma el valor en admisible certificado. La referencia a EN ISO 6506-1 corresponde al ensayo de dureza; no acredita una fluencia mínima de diseño.

No se obtuvo una fuente primaria suficiente que vincule las otras filas a **producto, grado, norma, edición y espesor** concretos, ni un MTC del usuario. La búsqueda sobre Ternium/IRAM no dio evidencia suficiente para adoptar valores; no se usaron tablas genéricas de distribuidores ni equivalencias recordadas. F24/F36 requieren identificar la norma aplicable al producto real (no inferirla del nombre); SAE1010 requiere condición de suministro y propiedad acreditada. Todas esas verificaciones quedan P. Incluso para SSAB, la fuente consultada no valida automáticamente la fila completa del proyecto.

### 34.5 Fronteras, validación y fallbacks

**E/C, catálogo/helper:**

- covers_thickness compara extremos cerrados con tolerancia absoluta **10⁻⁹ mm**: t>=min−ε y t<=max+ε (material_db.py:36–37). No es tolerancia de fabricación y no cambia la geometría. 10+5·10⁻¹⁰ pasa; 10+2·10⁻⁹ no. El consumidor activo ignora ambos resultados.
- Para STR700MC, t=3 y 10 pasan; cero, negativos, NaN e infinito no. None provoca TypeError. No existe control independiente de t>0 en el helper: una fila con mínimo cero podría cubrir cero.
- Conversiones: fracciones de pulgada ×25,4; milímetros de piso/chapón directos. 3/4 in=19,05 mm queda fuera de un máximo 19; 1/2 in=12,7 queda fuera de 12,5. No redondear esos valores para hacerlos entrar.
- Las opciones manuales de espesor son combos discretos con valores positivos: las pruebas de cero, negativos y no finitos del helper/loader no se presentan como entradas manuales admitidas por esos combos. Las combinaciones fuera de rango de la tabla de reproducciones sí son accesibles con opciones normales.
- El loader usa float, admite notación científica y no finitos en el **archivo interno**, contrato separado de edición F09. sigma cero/negativo/NaN/inf se cargan. No están presentes en el catálogo enviado; la reproducción usa archivos sintéticos temporales.
- Mínimo ausente, ilegible o cero termina en 0; máximo ausente, ilegible **o cero** termina en 10¹² por el operador or (:126–127). Es ampliación silenciosa del dominio del dato, no una extrapolación física justificada.
- sigma_adm_kgcm2 ausente/ilegible permite fallback a sigma_adm_mpa; si falta, fy_mpa ×10,197162129779, sin factor de reducción (:129–146). Si no hay ninguna propiedad, omite la fila. Rm se carga como dato auxiliar; no interviene en estas verificaciones.
- Filas sintéticas duplicadas conservan ambas entradas en materials pero by_id retiene la **última** (:41–49). Dos filas TEST=[3;10]/1000 y [10;20]/900 dan siempre 900 al consultar ID, incluso para t=5. En t=10 el helper cubre ambas; no hay política de ambigüedad. No es un defecto observado con duplicados reales del catálogo actual.
- Si falta todo el archivo o falla la carga, el panel deja mat_db=None (:506–511); material sin ID devuelve None. Para demanda no nula se produce ERR MAT. La ausencia de demanda conserva “Sin demanda a flexión”, no una certificación del material.
- Longitudinal rechaza σ no positivo/no finito (longitudinal_check.py:162–164,269–280). El verificador puntual no ofrece esa misma validación fuerte: missing_material solo detecta None. Es una asimetría de guardas confirmada por lectura, no una afirmación de fallo integral reproducido con la base enviada.

### 34.6 Criterio numérico vigente

Para cada componente i, con M numérico en kgf·cm, I total en cm⁴ y c_i en cm:

\[
\sigma_i=|M|c_i/I,\qquad
FS_i=\sigma_{\mathrm{tabla},i}/\max(\sigma_i,10^{-12}),\qquad
FS=\min_i FS_i.
\]

La UI compara FS sin redondeo con n_min (default **2,9**, editable 1–100); igualdad cumple. El nombre histórico “σ adm” es el escalar de tabla. No hay cálculo normativo adicional de admisible en ese recorrido. Algebraicamente, el criterio vigente limita σ_i a σ_tabla,i/n_min. Activar además sigma_g1_40/50/60 introduciría otra reducción: no se propone hacerlo ni se atribuye intención física a columnas sin consumidor.

M con |M|<=10⁻⁹ kgf·cm mantiene el contrato legítimo de demanda nula y FS infinito. Las tolerancias 10⁻¹² de denominador son las existentes; esta etapa no las altera. Cortante local usa tau_adm=σ_tabla,alma/sqrt(3) y FS_cortante=tau_adm/tau, a partir del material de alma; no hay búsqueda longitudinal de cortante. No se usa Rm, dureza, criterio de rotura ni E por material.

Evidencia: component_check.py:43,45–51,77–94; flex_check.py:10–15; section_check_panel.py:243–247,1668–1688,1969–2056. Verificación principal y exportación conservan precisión numérica de F11; el problema no es una lectura de texto ni un nuevo redondeo.

### 34.7 Reproducciones con referencias independientes

Nuevo tests/test_material_thickness_diagnostic.py. No hay corrección ni xfail nuevo: las expectativas describen explícitamente la omisión. La geometría y equilibrio esperados se calculan con áreas rectangulares, ejes paralelos y PL/4, no con el selector ni con props_mm.

**Caso integral admitido por UI, repetido con STR700MC y MLC420.** Viga simplemente apoyada L=8000 mm, apoyos 0/8000, P=1000 kgf en 4000; dos vigas I idénticas, b=127, h libre=450, alas=12,7, almas=6,35 mm; estaciones 0/4000/8000; FS requerido=2,9. Todos los tres componentes principales seleccionan el ID indicado.

\[
I_{total}=2\{2[bt_f^3/12+bt_f(h/2+t_f/2)^2]+t_wh^3/12\}/10^4
=44183{,}51815213332\;\mathrm{cm^4}.
\]
\[
M_c=PL/40=200000\;\mathrm{kgf\,cm},\quad
c=23{,}77\;\mathrm{cm},\quad \sigma_c=107{,}596683080577\;\mathrm{kgf/cm^2}.
\]

| Reproducción ejecutada | Esperado independiente / alcance | Resultado actual |
|---|---|---|
| STR700MC, alas 12,7, alma 6,35 mm | Alas fuera de [3;10]; alma dentro. Aplicabilidad de alas no acreditable con esa fila | σ=7138,013 aplicado a todo; FS crítico=66,340455817346; cumple local y longitudinal completo; DOCX real también CUMPLE sin advertencia de rango |
| MLC420, mismas dimensiones | Alas fuera de [3;12,5], alma dentro | σ=4282,808; FS=39,804275349201; misma aprobación UI/DOCX |
| STR700MC, alas 9,525 mm | Dentro de la fila [3;10]; no demuestra validez normativa | Conserva 7138,013 y FS conforme a fórmula independiente |
| STR700PLATE, alas 19,05 mm | Fuera de máximo 19 por 0,05 mm | Usa 7138,013 y publica cumplimiento para M=200000 |
| HDOX450, alas 9,525 mm | Dentro del rango, dato marcado típico/no garantizado | Usa 12746,453, sin diagnóstico de base del dato |
| Todos los opcionales activos, piso MLC420 de 2 mm, ala sup STR700MC de 12,7; ala inf F36, alma F24 | Piso y ala sup fuera de rango; materiales y espesores distintos por pieza | Ningún material_error; mapeo por ID se mantiene; refuerzo de 9,525 y bastidor de 4,7625 se agrupan en SAE1010 |
| Alma STR700MC lineal 6,35→15,875 mm en 0→8000, alas F36 | Cruza 10 mm en x=3065,616797900263 mm por interpolación independiente | Perfil cruza el límite; longitudinal sigue completo y “Cumple” sin diagnóstico de espesor |

En los casos fuera de rango **no se inventa un FS verdadero alternativo**: no hay propiedad respaldada fuera del dominio interno. El defecto probado es la conclusión acreditada sin comprobar aplicabilidad, no un incumplimiento físico demostrado por esos dos casos de carga pequeña.

**Contraste de impacto condicionado a producto identificado.** STR700MC, alas 3/8 in=9,525 mm; alma 6,35; h=450; M=3630824,763247235 kgf·cm (proveedor numérico puntual); I=35191,60827980624 cm⁴, c=23,4525 cm. La tabla produce σ_calc=2419,665423728813 y FS=**2,95**, “Cumple”. Si el producto es realmente el SSAB 700MC D/E referido y solo se dispone del mínimo reducido indicado para t>8, 680 MPa×100/9,80665 da FS=**2,865714482775**, menor que 2,9. Es evidencia cuantitativa de posible cambio de conclusión por una propiedad distinta acreditada; **no una elección automática de 680 MPa para el ID genérico** ni un cambio ejecutado en producción. La pertenencia al producto/certificado es P.

Los DOCX se abren y comprueban en párrafos/tablas; también se comprueba el resultado longitudinal numérico transportado. La repetición import/export_state conserva los IDs y dimensiones de los casos. Sin revisión visual de paginación en Word.

### 34.8 Estrategia principal recomendada, sin implementar

**Agregar una resolución común y explícita de aplicabilidad por pieza/material/espesor, previa al verificador existente.** Mantener los valores actuales intactos hasta su respaldo; impedir acreditar cumplimiento cuando el dato necesario sea inválido, ambiguo o esté fuera de rango. No sustituir por otro material, no extrapolar propiedades y no multiplicar/dividir por gamma automáticamente.

Contrato mínimo propuesto:

1. Entrada: ID conservado, espesor de producto en mm, identidad de pieza/componente y registro del catálogo. Resultado inmutable con estado, rango utilizado, valor original, sigma_basis/procedencia y motivo. Separar dato válido dentro de la tabla de propiedad acreditada para diseño.
2. Validar t positivo/finito; límites finitos y coherentes; propiedad positiva/finita. No usar 0/10¹² para ocultar límites ilegibles. En las filas actuales conservar extremos cerrados; mantener explícita la tolerancia técnica existente de 10⁻⁹ mm solo como tratamiento de representación, nunca como tolerancia industrial. En las fronteras de futuras filas, selección única; múltiples coincidencias o huecos producen información insuficiente, no “última fila gana”. No se necesita agregar bandas nuevas ahora.
3. Resolver cada chapa con su propio espesor antes de agrupar. No usar min(ancho,alto) indiscriminadamente para inferir producto: reutilizar etiquetas y snapshot con semántica de ala/alma/piso/chapón/refuerzo. Bastidor y refuerzo pueden seguir bajo el mismo encabezado, pero conservar cada registro resistente si aplicabilidad o valor difieren.
4. Reutilizar component_flex_checks y los criterios numéricos existentes; transportar estados de aplicabilidad sin duplicar fórmulas. Fuera de rango: FS numérico, si se conserva como diagnóstico bajo el valor anterior, debe estar identificado como **no acreditado** y no conducir a CUMPLE. Un incumplimiento con material válido debe seguir visible aunque otra pieza carezca de dato. Demanda nula se informa separada de acreditación del material.
5. En longitudinal, incorporar al particionado existente los cruces de límites de espesor de cada pieza (alma afín entre estaciones) y componentes activos. No extrapolar propiedades. Dentro de un tramo de dato constante siguen válidas las expresiones actuales; el control de cobertura debe marcar zonas sin material aplicable. No reimplementar Bernstein ni buscar un espesor “medio”. Una futura ley continua de resistencia requeriría nuevo respaldo, fuera de esta propuesta mínima.
6. UI y DOCX consumen el mismo resultado: pieza, t real, ID, intervalo, propiedad/base y diagnóstico. Mantener disponibles las selecciones previas para explicarlas; no cambiarlas silenciosamente al cargar. La edición de material/espesor debe invalidar el resultado mediante las señales vigentes.
7. Cortante local recibe la misma resolución del producto de alma; no añadir otro selector ni afirmar cortante longitudinal. Conservar el resto de sus hipótesis.
8. Persistencia: se puede derivar aplicabilidad de IDs y geometría existentes sin migrar .sbeam ni guardar FS derivados. Si después se autoriza catálogo multirrango/certificados, estudiar identificación/versionado por separado; hoy un estudio no fija una versión de la tabla. El import actual ignora ID desconocido y conserva selección anterior/default (:2324–2327); un endurecimiento futuro no debe convertir una restricción de rango en sustitución silenciosa. Esta observación se registra sin modificar importación.

Archivos/responsabilidades posteriores (rutas existentes, no compromiso de crear una jerarquía nueva):

| Archivo | Cambio mínimo que se requeriría |
|---|---|
| materials/material_db.py | Resolver/validar dato por ID y espesor; diagnosticar límites/duplicados/base, sin inventar propiedades |
| sections/longitudinal_profile.py | Exponer espesor de producto por pieza reutilizando snapshot/rectángulos; conservar geometría |
| sections/component_check.py | Recibir resoluciones por pieza, mantener fórmula, preservar detalle antes de agrupar |
| sections/longitudinal_check.py | Consumir las mismas resoluciones; añadir fronteras de aplicabilidad al particionado/cobertura, sin sustituir método numérico |
| ui/section_check_panel.py | Reemplazar transporte ID→escalar por el contrato común, controles locales/cortante y cache longitudinal; mensajes y edición |
| services/memoria_calculo_docx.py | Mostrar diagnósticos/rangos/procedencia del payload y limitar conclusiones |
| tests de materiales, perfil, componente, longitudinal, precisión y DOCX | Regresiones del contrato, conservación numérica dentro del alcance respaldado |

**Alternativas descartadas:** filtrar combos solamente no cubre archivos existentes ni interpolación del alma; llamar covers_thickness únicamente en estaciones no cubre los cruces interiores; elegir el material/intervalo “más cercano” altera entradas; activar gamma 1,4/1,5/1,6 sin definición puede duplicar reducciones; reemplazar todo por una tabla normativa genérica confunde productos.

### 34.9 Decisiones necesarias antes de cambiar resistencia o aceptación

No hay implementación dependiente en esta etapa. Preguntas concretas para autorizar el siguiente alcance:

1. **¿Se autoriza conservar las combinaciones fuera de rango como diagnósticas, retirando su aprobación hasta contar con propiedad aplicable?** Recomendación: sí, sin cambiar ID, espesor ni valor guardado. Ejemplos afectados: piso 2 mm, MLC420 12,7 mm, STR700MC 12,7 mm, STR700PLATE 19,05 mm. No reducir dimensiones ni elegir otro material automáticamente.
2. **¿Qué producto, norma/edición o certificado respalda cada ID utilizado, especialmente STR700MC/STR700PLATE, F24/F36, MLC y SAE1010?** Sin esa identificación solo se puede acreditar coincidencia con la tabla interna, no resistencia normativa. La nota SSAB sobre >8 mm obliga a aclarar producto/certificado antes de confirmar 700 MPa en ese tramo.
3. **¿Los valores típicos/objetivo (Hardox, SAE1010, MLC500) pueden usarse solo para resultados indicativos, o existe un certificado que autorice un valor de diseño?** Recomendación: mantener cálculo diagnóstico claramente limitado y no llamarlo propiedad acreditada. Bloquearlos indiscriminadamente afectaría bastidor/chapón fijos SAE1010; esa consecuencia debe ser explícita.
4. **¿sigma_adm del catálogo representa una resistencia de referencia a dividir únicamente mediante el FS requerido vigente, o un admisible ya reducido?** Recomendación para el cambio mínimo: conservar exactamente el cálculo vigente y denominar/explicar la propiedad según su fuente; no usar columnas gamma sin autorización y respaldo. Definir otra combinación de factores sería cambio de criterio, no arreglo de un selector.

No se pide adoptar nuevos E, sección transformada ni colaboración distinta como condición para corregir el control de rango. Son hipótesis separadas y siguen fuera de alcance.

### 34.10 Pruebas, validación y cierre de esta etapa

Las pruebas propuestas para implementar después deberán exigir: selección válida por pieza; fronteras y próximos vecinos; fuera de dominio sin aprobación; dos piezas del mismo ID con espesores distintos; bastidor/refuerzo separados; cruce interior del alma; dato típico/no acreditado; ID ausente/duplicado; límites/propiedades no finitos; demanda nula separada de aplicabilidad; fallo válido visible con cobertura parcial; igualdad UI/DOCX; edición e importación sin sustitución; conservación de FS dentro de los dominios válidos y de precisión junto al límite. No ajustar propiedades para forzar una suite verde.

**Ejecuciones de diagnóstico:**

- Primera ejecución del archivo nuevo: 28 aprobadas y 4 errores de preparación de pruebas: dos contaban filas vacías como verificadas; uno comparaba exactamente una conversión binaria 3/8×25,4; otro contenía un literal decimal manual erróneo en la referencia condicionada. Se corrigieron las pruebas, no producción: filas 0–2 verificadas y 3–7 sin resultado; tolerancia relativa 10⁻¹⁴ para la conversión; fórmula analítica explícita para el FS condicionado.
- Segunda ejecución: **32 aprobadas, 5,82 s**. Luego se agregaron cruce longitudinal y fallback de unidades.
- Validación focalizada ampliada en 11 archivos (materiales nuevos, secciones, demanda nula, geometría compuesta, panel, longitudinal/UI, DOCX, precisión, históricos mecánicos y persistencia): **253 aprobadas, 2 xfail y 1 fallo**, 82,31 s. El único fallo era la nueva prueba de fallback MPa: exigía error relativo 10⁻¹⁴ a un coeficiente almacenado con 12 decimales, cuya diferencia de representación es mayor. Se reemplazó esa expectativa por el presupuesto independiente de redondeo **700×0,5×10⁻¹² kgf/cm²** respecto de 700×100/9,80665; no se cambió el convertidor ni ninguna propiedad.
- Reejecución final del archivo diagnóstico completo: **34 aprobadas, cero fallos**, 6,32 s. Las otras 220 pruebas aprobadas y los dos xfail de la ejecución ampliada no cambiaron. Cobertura final combinada: **254 pruebas distintas aprobadas y 2 xfail**, sin fallos pendientes ni XPASS. No se presenta como una nueva ejecución de la suite completa.

Entorno .venv, Qt offscreen, Python -B / pytest.main por rtk proxy, --noconftest -p no:cacheprovider, basetemp/tempfile/MPLCONFIGDIR externos. No se escribe el cache del proyecto ni se usa el conftest que crea temporales internos. Tolerancias mecánicas relativas 10⁻¹³–10⁻¹² por operaciones en doble precisión; no derivadas del error que se intenta ocultar. La conversión MPa histórica usa un coeficiente decimal almacenado de precisión finita; no es una corrección de propiedad.

No se repite automáticamente la suite completa ni las 62 rutas: producción coincide por huella con §33. La evidencia anterior de **777 aprobadas, 2 xfail y 62 rutas idénticas** sigue vinculada a los mismos archivos productivos; no incluye estos diagnósticos nuevos. F03 mantiene su restricción y dos xfail matemáticos; F07/F11/F15 conservan sus cierres acotados.

**Entregables propios:** tests/test_material_thickness_diagnostic.py y esta cabecera/§34 del plan. Auditoría original, tabla de materiales, código productivo, tests previos y backups permanecen sin cambios. F10 sigue abierto hasta acordar el tratamiento de aplicabilidad/base del dato, implementar y validar. Siguiente paso: resolver las preguntas anteriores y autorizar la resolución común por pieza; no cambiar tablas desde valores recordados. F02/F04/F08/F14/F16 mantienen sus pendientes.

Contraste final: **137 archivos frente a 136 iniciales; solo los dos entregables propios difieren y no se elimina ningún archivo**. Estado acumulado: 19 versionados modificados y 38 sin seguimiento. Se revisaron git status, git diff --stat, git diff --name-only y git diff --check; sin errores de whitespace, únicamente avisos LF/CRLF preexistentes. Sintaxis y whitespace de los entregables comprobados. No se hizo commit, push, merge ni rebase.

## 35. F10: trazabilidad del catálogo y contraste de productos — 2026-11-17

### 35.1 Contrato confirmado y alcance aplicado

El usuario confirmó que **sigma_adm_kgcm2 contiene límite de fluencia SIN reducir** y que el FS requerido se aplica en la verificación. Queda contestada la pregunta 4 de §34.9: no corresponde agregar una reducción ni activar las columnas sigma_g1. Esta confirmación no convierte una fluencia típica en mínima garantizada ni valida los intervalos actuales.

Se inspeccionó el archivo local src/semi_beam/data/materials_kgcm2.txt, el lector, covers_thickness, consumidores local/longitudinal/DOCX y tests. main sobre f04813e71cc7817851c91b321874cd39fe46b1de; **137 huellas iniciales coincidentes con §34**, 19 archivos versionados modificados y 38 sin seguimiento previos. El catálogo aún coincidía con HEAD al empezar; el resto del árbol incluía las correcciones locales. No se asumió publicación en GitHub, no se cambió de commit ni se restauró el árbol.

Se aplicaron AGENTS.md y skills locales RTK/Caveman. La alerta CodeBurn histórica se trató con contexto acotado: solo procedencia/rangos, tests y documentación, sin alterar fluencias, motor, UI, persistencia ni criterios.

**Resultado: actualización de metadatos y advertencias de procedencia, sin cambios numéricos de rangos o propiedades.** Ninguna ampliación propuesta quedó inequívocamente respaldada para el ID histórico exacto. El caso ya inequívoco STR900MC conserva su rango correcto. Se consultó la identificación de STR700MC como D/E antes de tocar su límite; mientras no exista confirmación permanece pendiente. Las notas de contraste no reasignan ese ID.

### 35.2 Semántica del archivo y limitación de representación

El archivo tiene un intervalo por ID y una fluencia escalar, no columnas separadas de disponibilidad comercial y aplicabilidad resistente. Material.covers_thickness (material_db.py:36–37) interpreta los límites como cobertura de esa fila con extremos cerrados y tolerancia absoluta 10⁻⁹ mm; no como disponibilidad de todos los productos de la familia. El verificador activo sigue consultando solo ID, como documenta §34; esta tarea no implementa el bloqueo de F10.

El lector (material_db.py:61–69,106–109) divide literalmente por punto y coma, **no procesa comillas CSV**. Diez notas antiguas contenían ese delimitador dentro de comillas y tenían 15–17 campos en lugar de 14; el lector solo retenía el primer fragmento. Se reescribieron las notas sin delimitadores internos, conservando exactamente los primeros trece campos de todas las filas. Así la procedencia completa llega a Material.notes sin cambiar el lector ni el esquema. DOMEX sigue omitido por carecer de fluencia.

Se añadieron comentarios ignorados por el lector: significado confirmado de sigma_adm, ausencia de reducción adicional y alcance de los intervalos. Las nuevas notas clasifican VERIFICADO_FICHA o PENDIENTE_*, registran fecha, fuente de contraste y documento faltante. Los campos históricos sigma_basis/grade se conservan; una etiqueta MIN_GUARANTEED anterior no prevalece sobre una advertencia de identificación pendiente ni constituye validación de esta revisión.

**Limitación:** un escalar no representa la nota de 700MC para >8 mm ni las bandas de 700 E/F. No se agregan IDs o filas duplicadas: by_id conserva la última fila y no selecciona por espesor. Propuesta posterior mínima: producto identificado y resolución por bandas explícitas antes de evaluar cada componente, con procedencia y tratamiento de ambigüedad según §34. Sin una fuente para cada banda no se inventan intervalos ni se interpolan fluencias. No hace falta migrar estudios para documentar estas limitaciones.

### 35.3 Fuentes primarias contrastadas

Consultadas en línea el 2026-11-17. Son páginas actuales de producto; no se atribuye una edición normativa que no esté identificada. Una coincidencia con ficha no certifica el suministro o colada del estudio.

| Ref. | Producto y sección exacta de la fuente | Evidencia relevante |
|---|---|---|
| S1 | [SSAB Strenx 700MC D/E — Dimension Range y Mechanical Properties, nota 1](https://www.ssab.com/en/brands-and-products/strenx/product-offer/700/mc-d-e) | 2–10 mm. 700 MPa con posibilidad de 20 MPa menos para t>8 mm. No identificar automáticamente el ID genérico con D/E. |
| S2 | [SSAB Strenx 700 E/F — Dimension Range y Mechanical Properties](https://www.ssab.com/en/brands-and-products/strenx/product-offer/700/e-f) | E: 4–160 mm; F: 4–130 mm. Tabla: 4–53 mm con 700 MPa, 53,1–100 y 100,1–160 con 650 MPa. No resolver por tolerancia los pequeños huecos de presentación ni extender 700 a todo el rango comercial. |
| S3 | [SSAB Strenx 900MC — Mechanical Properties y nota 1](https://www.ssab.com/en/brands-and-products/strenx/product-offer/900/mc) | 3–10 mm y 900 MPa mínimos, ensayo longitudinal, ReH o Rp0,2. Rango/fluencia de la fila coinciden a su precisión decimal. |
| H4 | [SSAB Hardox 400 — Mechanical Properties](https://www.ssab.com/en/brands-and-products/hardox/product-program/400) | Sheet 2–8 mm y plate 4–130 mm. Fluencia típica no garantizada: 1100 MPa. Difiere de los aproximadamente 1000 MPa históricos; no se corrige la cifra en esta etapa. |
| H45 | [SSAB Hardox 450 — Mechanical Properties](https://www.ssab.com/en/brands-and-products/hardox/product-program/450) | CR sheet 0,8–2,10 mm, sheet 2–8, plate con bandas 3,2–80 / 80,1–103 / 103,1–160. Fluencia típica no garantizada 1250 MPa; cambian bandas de dureza. No son mínimos de fluencia. |
| H5 | [SSAB Hardox 500 — Dimension Range y Mechanical Properties](https://www.ssab.com/en/brands-and-products/hardox/product-program/500) | Sheet 2–7 mm, plate 4–103 con bandas de dureza en 32/32,1 mm. Fluencia típica no garantizada 1400 MPa. |
| T1 | [Ternium Argentina, Laminados en caliente — Dimensiones](https://ar.ternium.com/es/productos/aceros-planos/laminados-en-caliente) | Rango comercial general 2–12,50 mm para bobinas. No publica en esa página una propiedad por grado/espesor que respalde las filas MLC, F24/F36 o SAE1010. |

Los contrastes de Hardox separan sheet, plate y CR sheet donde la fuente lo hace. No se supone una variante CR para Hardox 400/500 a partir de la ficha de 450. Para S2 la mención histórica “S690QL/QL1 class” no acredita equivalencia de resistencia con el producto comercial SSAB.

### 35.4 Matriz ID → producto → antes/después → propiedad → decisión

Todos los intervalos están en mm. “Sin cambio” significa preservación de un dato histórico, **no validación por omisión**. Las cifras de fluencia, Rm, columnas gamma, IDs, brand, grade y sigma_basis permanecen idénticas.

| ID | Identidad histórica y contraste | Intervalo antes → después | Fluencia original [kgf/cm²] | Metadato nuevo / fuente / justificación |
|---|---|---|---:|---|
| STR700MC | SSAB Strenx 700MC, sin sufijo | 3–10 → 3–10 | 7138,013 | PENDIENTE_IDENTIDAD, S1. Consultada confirmación D/E. Si se acredita, 3→2 es candidato válido para el mínimo, sin ampliar máximo ni ocultar la nota >8. |
| STR700PLATE | Mezcla Strenx plate y clase S690QL/QL1 | 4–19 → 4–19 | 7138,013 | PENDIENTE_IDENTIDAD, S2 comparativa. No elegir E/F ni ampliar a 130/160 con 700 constante. Se retira de notes la afirmación no sustentada de garantía genérica. |
| STR900MC | SSAB Strenx 900MC | 3–10 → 3–10 | 9177,446 | VERIFICADO_FICHA, S3: intervalo y fluencia coinciden; no requiere corrección numérica. Verificar MTC del suministro sigue separado. |
| HDOX400 | Hardox 400 sin forma de suministro inequívoca | 3–19 → 3–19 | 10197,162 | PENDIENTE_PRODUCTO_Y_DATO, H4. 3 mm no es plate en la ficha actual; no formar una unión comercial como garantía. Discrepancia de fluencia documentada, valor conservado. |
| HDOX450 | Hardox 450 sin selección sheet/plate/CR | 3,2–19 → 3,2–19 | 12746,453 | PENDIENTE_PRODUCTO, H45. Coincidencia de cifra típica no acredita mínimo garantizado ni autoriza ampliar el ID. |
| HDOX500 | Hardox 500 sin selección sheet/plate | 4–19 → 4–19 | 14276,027 | PENDIENTE_PRODUCTO, H5. Mismo límite de acreditación de fluencia típica. |
| MLC380 | MLC-380 Ternium | 3–12,5 → 3–12,5 | 3874,922 | PENDIENTE_ESPECIFICACION_GRADO. T1 solo comercial. Necesaria especificación vigente por grado/producto o MTC. |
| MLC420 | MLC-420 Ternium | 3–12,5 → 3–12,5 | 4282,808 | Mismo pendiente específico para MLC-420; no convertir 12,5 en 12,7. |
| MLC500 | MLC500 objetivo, disponibilidad no acreditada | 3–12,5 → 3–12,5 | 5098,581 | PENDIENTE_ESPECIFICACION_GRADO; especificación, disponibilidad y MTC. T1 no aporta esa garantía. |
| F24 | IRAM F24 sin producto/edición | 3–100 → 3–100 | 2396,333 | PENDIENTE_NORMA_PRODUCTO. Distinguir chapa, planchuela y perfil antes de consultar norma/tabla. No adoptar rango T1. |
| F36 | IRAM F36 sin producto/edición | 3–100 → 3–100 | 3619,993 | PENDIENTE_NORMA_PRODUCTO, misma necesidad para el producto F36 concreto. |
| SAE1010 | SAE1010 HR, dato típico | 3–19 → 3–19 | 1835,489 | PENDIENTE_CONDICION_Y_MTC. Designación/condición general insuficiente para rango de fluencia garantizada. |
| DOMEX_PLACEHOLDER | Sin grado | 3–19 → 3–19 | Vacío → vacío | PENDIENTE_GRADO. Producto/grado/norma/MTC necesarios; no inventar propiedad, sigue fuera de la base cargada. |

La igualdad exacta 1/2 in=12,7 mm no amplía el intervalo documental 12,5. La tolerancia 10⁻⁹ mm existente sigue sin cambios; la diferencia de 0,2 mm es ajena al error de representación.

### 35.5 Documentación pendiente y decisiones

- **STR700MC:** confirmación de que el ID histórico de los estudios identifica SSAB D/E; certificado o especificación de suministro para cualquier afirmación de 700 MPa en >8 mm. No se ha recibido confirmación durante la preparación de esta revisión. Se conservan el ID genérico, rango y cifra.
- **STR700PLATE:** ficha/certificado que identifique SSAB 700 E, F u otro producto, o la norma/edición/grado S690QL/QL1 realmente suministrado. No es lícito elegirlo por semejanza del nombre.
- **Hardox:** forma de suministro y ficha aplicable a cada ID, más MTC/criterio autorizado para un dato resistente de diseño. Para HDOX400, documento que explique el valor histórico frente a la ficha actual; no reemplazarlo de oficio.
- **MLC380/420/500:** especificación técnica vigente de Ternium para ese grado, producto y espesores, o certificado del suministro. La página comercial no resuelve esta ausencia. Para 500 también falta acreditar disponibilidad.
- **F24/F36:** producto concreto y norma IRAM/IAS con edición y tabla aplicable, o certificado. No trasladar tablas entre chapas y perfiles/planchuelas.
- **SAE1010:** producto, estado metalúrgico/condición de suministro y propiedad respaldada por certificado. **Domex:** primero grado exacto, luego su ficha/norma y certificado.

No se atribuyen números de norma o ediciones a registros que no los contienen. La falta de documentos bloquea cambios en esas propiedades/intervalos, no el registro de pendientes ni el contraste independiente de S3.

### 35.6 Pruebas y conservación

Nuevo tests/test_material_catalogue_traceability.py, **18 casos**:

- SHA-256 de los primeros trece campos, excluyendo notes y comentarios: `b4575797fc6b5c7b7a8eebade3c0b10678fe472f4abbd4c3cc786b9fd428e454`, capturado antes del cambio. Garantiza conservación textual de IDs, productos, rangos, propiedades, bases, Rm y gammas.
- Trece filas, doce materiales cargados, DOMEX omitido como antes; todos los registros ahora tienen catorce campos y el lector recupera cada nota completa.
- Estado de procedencia de cada material; extremos cerrados y vecinos a ±2·10⁻⁹ mm para contrastar la tolerancia histórica, sin incrementarla.
- Conversión decimal exacta de media pulgada y rechazo de 12,7 respecto del máximo 12,5 en los tres MLC.
- Fluencia sin nueva reducción, contraste independiente de conversión de 900 MPa con redondeo de catálogo a 0,001 kgf/cm², discrepancia Hardox 400 y advertencias de identidad/tipicidad.

Los tests previos de diagnóstico no cambian de expectativa: siguen demostrando la omisión de F10, no un bloqueo nuevo. Las pruebas son offline, no dependen de que una web cambie. Fuentes y fecha se documentan arriba; los tests no certifican la validez normativa del catálogo.

| Validación | Resultado |
|---|---|
| Trazabilidad nueva + diagnósticos F10 previos | **52 aprobadas, cero fallos**, 6,47 s; incluye DOCX reales de los diagnósticos existentes |
| Consumidores de sección, precisión, longitudinal/UI, DOCX y persistencia | **121 aprobadas, cero fallos**, 77,93 s |

Entorno .venv, rtk proxy, Python -B/pytest.main con Qt offscreen, sin cacheprovider ni conftest que escriba temporales en el repositorio. basetemp/tempfile/MPLCONFIGDIR externos. No revisión visual de paginación en Word. No se repite la suite completa ni las 62 rutas: no cambia código ejecutable ni un solo dato usado por los cálculos, acreditado por contraste de campos y huellas.

Archivos propios: catálogo materials_kgcm2.txt (comentarios/notes), nuevo test de trazabilidad y cabecera/§35 de este plan. Sin dependencias nuevas ni migración. F10 **permanece abierto**: trazabilidad mejorada no sustituye la evaluación de aplicabilidad por componente ni resuelve los datos pendientes. F03/F07/F11/F15 y los dos xfail históricos mantienen su estado. No se hizo commit, push, merge ni rebase.

Revisión final: 138 huellas frente a 137 iniciales, solo los tres archivos propios diferentes y ninguno eliminado. Estado acumulado: 20 versionados modificados y 39 sin seguimiento; los cambios previos ajenos, auditorías, ejecutable y backups se preservan. git status, git diff --stat, git diff --name-only y git diff --check revisados, sin errores de whitespace (avisos LF/CRLF de Git). Sintaxis de la prueba y whitespace de los tres entregables correctos. Después de las pruebas solo se completó la documentación.

## 36. Inventario consolidado y diagnóstico de F04 — 2026-11-17

### 36.1 Estado comprobado y alcance de esta intervención

Rama **main**, HEAD **f04813e71cc7817851c91b321874cd39fe46b1de**, sin restaurar ni cambiar de commit. Al iniciar: **20 archivos versionados modificados y 39 sin seguimiento; 138 huellas de archivos idénticas al cierre de §35**. El commit no identifica por sí solo las correcciones locales. Se preservan AGENTS.md modificado previamente, auditorías, ejecutable/backup ajenos, catálogo y todos los cambios acumulados de motor, UI, servicios y pruebas. Las listas de Git son acumuladas, no un diff atribuible a esta etapa.

Se aplicaron AGENTS.md, RTK global y skills locales RTK/Caveman. La alerta CodeBurn histórica del 2026-09-03 se atendió con contexto acotado antes de editar: inventario, diagnóstico F04, pruebas y documentación, sin cambios productivos. Se recuperaron los 16 hallazgos originales de auditoria_2026-11-16.md:683–845, el orden de §12, inventario de §20.8 y actualizaciones hasta §35. No se repitió la investigación externa de materiales: las fuentes y fechas de §35 siguen siendo la evidencia documental utilizada, no una nueva consulta normativa.

**Convenciones de evidencia:** C = inspección del código vigente; E = ejecución de esta etapa; H = validación histórica identificada por sección; P = decisión o validación pendiente. Una prueba diagnóstica aprobada acredita la reproducción, no una corrección. Las referencias de producción de esta sección son relativas a src/semi_beam/ y corresponden a este working tree.

### 36.2 Inventario completo de los hallazgos originales

Esta tabla consolida el estado actual; no cambia retrospectivamente los resultados históricos. «Cerrado» se limita al contrato citado, no certifica el programa ni todos los modelos físicos.

| ID | Problema original | Estado actual | Evidencia trazable | Pendiente / próximo paso |
|---|---|---|---|---|
| F01 | Signo de par en equilibrio y salto de M | **Cerrado en alcance verificado** | §15; engine/diagrams.py; test_point_moment_consistency.py y test_reliability_stage1_mechanics.py. Cuadratura adicional corregida en §16/test_three_support_quadrature.py (H) | Conservar ΔM=−C y regresiones; no confundirlo con EI variable histórico. |
| F02 | README niega búsqueda automática real | **Cerrado documentalmente en §42** | README.md:75–79 corregido; main_window.py:1437,1926–2127,2555–2560; test_real_load_search_documentation.py recorre el botón y contrasta los 181 candidatos por caso con equilibrio independiente (C/E) | Mantener trazabilidad de la ruta activa y del candidato diagnóstico. No certifica óptimo continuo ni contacto; no modifica búsqueda. |
| F03 | Apoyos y EI de reacciones/deformación incompatibles | **Mitigado por restricción de alcance**; correcciones parciales previas | §§17,21–23,32–33; services/deflection_scope.py; tests de disponibilidad/UI. Dos xfail mecánicos estrictos conservados y ejecutados en esta etapa (H/E) | Solvers históricos no corregidos matemáticamente. Mantener retirada de deformación no respaldada; ampliación exige modelo autorizado. Opción explícita EI variable y selección de apoyos sí implementadas. |
| F04 | Ayuda de levante contradice apoyos y posición del tándem | **Cerrado descriptivamente en §37** | §36.5 conserva reproducción y referencias históricas; services/axis_lift_description.py y test_axis_lift_help_diagnostic.py verifican explicación común UI/DOCX y números conservados (C/E, 2026-11-18) | Mantener regresiones. No acredita suspensión/contacto ni cambia mecánica de levante. |
| F05 | DOCX confunde capacidades, reacciones, pesos y q | **Cerrado para semántica corregida** | §19; tests de memoria/exportación; §31 distingue prescripciones de máximos (H) | Mantener etiquetas y regresiones. El texto de levante se registra en F04, no demuestra una regresión en cifras de F05. |
| F06 | Cifras nuevas mezcladas con gráficos/estado anterior | **Cerrado para recorridos comprobados** | §19/test_export_state_consistency.py y sucesivas integraciones; dos DOCX F04 reproducen fuerzas vigentes (H/E) | No equivale a revisión visual de paginación Word ni a todo escenario futuro. |
| F07 | Factibilidad sin admisibilidad de reacciones | **Cerrado para contrato de diseño de §31** | engine/reaction_admissibility.py, búsquedas/UI/DOCX; tests homónimos (H), regresión de prescripciones ejecutada aquí (E) | No resuelve contacto/suspensión ni elimina reacciones negativas del solver bilateral. Conservar fuerzas originales y estados no acreditados. |
| F08 | q equivalente negativa aceptada | **Abierto; presentación corregida** | §40 reproduce equilibrio/V/M correctos y omisiones; §41 corrige descripción compartida y flechas de q automática nula (C/E) | Oficina Técnica debe definir acción ascendente de balance frente a carga adicional exclusivamente descendente. No se implementa bloqueo físico ni se modifica el equilibrio. |
| F09 | Normalización cambia significado numérico | **Cerrado para gramática manual acordada** | §18; number_parsing.py/numeric_delegate.py; test_numeric_input_contract.py y números de etapa 1 (H) | Mantener separación entrada manual/JSON numérico. No acredita materiales ni magnitudes físicas. |
| F10 | Propiedad por ID sin controlar espesor/base por pieza | **Abierto; pendiente de información y contrato de aplicación** | §§34–35, diagnósticos y trazabilidad del catálogo; sin bloqueo implementado (H/C) | Documentos de §36.3 y decisiones de §34.9; después resolución común por componente. Rangos históricos no son límites resistentes acreditados. |
| F11 | Demanda redondeada y omisión entre estaciones | **Cerrado para flexión longitudinal respaldada** | §§25,27,29; component_check.py/longitudinal_check.py, pruebas de precisión, cobertura y vigencia F11-R1 (H) | No abarca cortante longitudinal, interacción ni acreditación del catálogo F10. Conservar cobertura separada del resultado resistente. |
| F12 | Implementaciones coexistentes y riesgo de consultar otro recorrido | **Abierto, severidad baja; mapa documental completado en §45** | [Mapa de rutas](rutas_ejecucion.md): lanzadores, empaquetado, cálculo, estado y exportación; referencias internas diferenciadas de usos externos. 39 pruebas focalizadas (E), incluida la acción real de búsqueda y las APIs PDF/check_sections. No hay consumidores internos encontrados para CaseState ni section_check_panel-2; PDF sí tiene llamada en main_window copy y test. | Confirmar usos manuales/externos antes de proponer aislamiento o retiro en otra tarea. No se autoriza eliminar ni marcar APIs como obsoletas. La coexistencia continúa. |
| F13 | Centro válido permite distribuida con inicio negativo | **Cerrado para ingreso con inicio negativo** | §38 reproduce; §39 valida x_inicio>=0 con input_dist_interval compartido por ambas tablas, bloquea cálculo/DOCX y conserva filas/estudios; 42 regresiones y suite completa (E) | Extremo estructural derecho pendiente de definición separada en rutas históricas que admiten x>Lc. No imponer un máximo universal; conservar contrato estricto EI variable. No cambia el motor para acciones exteriores. |
| F14 | Rp2 sin capacidad independiente | **Abierto respecto de verificación física; presentación corregida** | §§19,31,43–44; autocotejo retirado y Rp2 separado de reacciones en resumen; test_rp2_transfer_diagnostic.py conserva equilibrio y búsqueda para0/2000/4000, y contrasta UI/DOCX real (C/E). main_window.py:2647–2665 | Decidir si solo se informa transferencia o se requiere control independiente con dato de diseño acreditado. No inventar máximo ni cálculo acoplado. |
| F15 | Búsqueda devuelve candidato anterior sin factibles | **Cerrado en búsqueda local afectada** | §24; optimizer_loads.py y test_optimizer_loads.py/UI; integración F07 conservó seguimiento de factibles (H) | No afirmar óptimo global; conservar mejor evaluado/diagnóstico y reglas vigentes. |
| F16 | Sin balance automático tara/carga útil/peso propio | **Abierto como limitación informativa; diagnóstico actualizado §46** | Caso Lambert: +5200 kgf a 6000 mm produce +2600/+2600 kgf a geometría fija; sección, reapertura y DOCX conservan cargas (E). Equivalente reduce q al agregar tara explícita; no identifica carga útil. No se reproduce duplicación programática de una entrada. | Decidir si se mantiene el inventario manual documentado o se diseña trazabilidad por componente físico. Requiere inclusión de masas, centros/distribuciones y relación con levante/Rp2. No automatizar por igualdad numérica de filas. |

**Balance actualizado tras §42: diez cierres acotados, una mitigación principal (F03) y cinco hallazgos abiertos**, varios dependientes de información: F08, F10, F12, F14 y F16. F14 tiene además mitigación parcial. F12 y F13 estaban en la auditoría original pero no en el listado abreviado de §20.8/§33: su omisión no significaba resolución. F13 cierra solo el inicio negativo; la definición derecha de §38.5 sigue pendiente aparte. Los dos xfail no cuentan todos los pendientes. Las reproducciones y propuesta de §36.4–36.7 se conservan como registro anterior a la corrección.

### 36.3 F10: documentos que faltan y decisiones que habilitan

Se conserva la confirmación del usuario: sigma_adm contiene **fluencia sin reducir**, el FS requerido ya se aplica; no añadir reducción. Tampoco se equiparan 12,50 y 12,70 mm. Fuentes exactas y limitaciones de producto: §35.3–35.5. La tabla siguiente enumera el documento faltante, sin volver a buscar o sustituir propiedades.

| ID | Documento o identificación concreta pendiente | Qué permite decidir; qué no permite asumir |
|---|---|---|
| STR700MC | Confirmación ID→SSAB 700MC D/E; especificación/certificado de suministro si se pretende sostener 700 MPa para t>8 mm | Evaluar mínimo 2 mm en vez de 3 solo con identidad acreditada; resolver nota de reducción potencial >8. No reasignar automáticamente estudios. |
| STR700PLATE | Ficha/certificado que identifique 700 E, F u otro producto; si es S690QL/QL1, norma, edición y grado realmente suministrado | Seleccionar dominio y bandas del producto exacto. No extender 700 MPa a todo rango comercial ni copiar propiedades de SSAB a un grado genérico. |
| STR900MC | Para el catálogo no falta ficha: S3 acredita producto/rango/fluencia publicados; MTC del suministro si se pretende acreditar la pieza real | Mantener 3–10 y cifra documentada; coincidencia de ficha no certifica la colada del estudio. |
| HDOX400 | Forma sheet/plate y ficha aplicable; certificado/base de diseño y documento que explique aproximadamente 1000 MPa históricos frente a 1100 típicos actuales | Resolver identidad y discrepancia; una fluencia típica no se convierte en mínima garantizada. |
| HDOX450 | Forma sheet/plate/CR y ficha aplicable; certificado/base autorizada para resistencia de diseño | Determinar rango específico y carácter de 1250 MPa típicos; no formar unión de rangos comerciales como garantía. |
| HDOX500 | Forma sheet/plate y ficha aplicable; certificado/base de diseño | Mismo control para 1400 MPa típicos; no inferir variante CR ni garantía. |
| MLC380 | Especificación vigente Ternium MLC-380 por producto/espesor o certificado del suministro | Acreditar intervalo resistente y propiedad; página comercial general 2–12,50 no basta. |
| MLC420 | Especificación vigente Ternium MLC-420 por producto/espesor o certificado | Resolver aplicabilidad de cada espesor; 1/2 pulgada no amplía el máximo documental 12,5. |
| MLC500 | Especificación de grado/producto, disponibilidad efectiva y certificado | Distinguir objetivo del catálogo de producto suministrado con propiedad acreditada. |
| F24 | Producto concreto (chapa/planchuela/perfil), norma IRAM/IAS con edición y tabla aplicable, o certificado | Determinar bandas por espesor de ese producto; no copiar tablas entre formas. |
| F36 | Misma identificación documental para F36, independiente de F24 | Determinar bandas y propiedad del grado/producto realmente usado. |
| SAE1010 | Producto, estado metalúrgico/condición de suministro y certificado de propiedad | Distinguir cifra típica de valor respaldado; composición SAE no acredita fluencia por espesor. |
| DOMEX_PLACEHOLDER | Grado exacto, producto, ficha/norma/edición y certificado | Decidir si corresponde un registro resistente; hoy falta fluencia y el lector lo omite. |

**Pregunta exacta de la etapa anterior todavía sin responder:**

> El ID histórico STR700MC dice “Strenx 700MC”, sin variante D/E. ¿Confirmás que los estudios que lo usan corresponden al producto SSAB Strenx 700MC D/E? Esa identificación permitiría evaluar bajar el mínimo de 3 a 2 mm; la nota de fluencia para >8 mm seguirá documentada y no cambiaré valores resistentes.

Bloquea la reasignación de ese ID y su mínimo, no F04 ni la consolidación. No hay respuesta que autorice el cambio. También permanecen las decisiones de §34.9, cuyo texto se conserva:

1. «¿Se autoriza conservar las combinaciones fuera de rango como diagnósticas, retirando su aprobación hasta contar con propiedad aplicable?» Bloquea implementar la política de aprobación; no habilita tratar un rango histórico no acreditado como rango físico certificado.
2. «¿Qué producto, norma/edición o certificado respalda cada ID utilizado, especialmente STR700MC/STR700PLATE, F24/F36, MLC y SAE1010?» Bloquea acreditar propiedades/productos y bandas, según la matriz anterior.
3. «¿Los valores típicos/objetivo (Hardox, SAE1010, MLC500) pueden usarse solo para resultados indicativos, o existe un certificado que autorice un valor de diseño?» Bloquea la interpretación de cumplimiento; afectaría también bastidor/chapón SAE1010.

La pregunta 4 de §34.9 sí fue contestada: fluencia sin reducir. No hay una nueva petición de permiso para trabajo ya autorizado; se registran las decisiones para una futura implementación de F10. No se cambia el catálogo ni se activa bloqueo alguno.

### 36.4 Selección del siguiente diagnóstico

La prioridad documentada se recupera de la auditoría original: **F02, F04, F08 y F14 son de severidad media; F16 es informativo**. §12 priorizaba signos/apoyos/compatibilidad/admisibilidad antes de ampliaciones; no fija un desempate entre estos cinco pendientes. Por tanto, no existe base para afirmar que F04 tenga una prioridad numérica superior por su ID.

| Candidato | Dependencias y alcance ejecutable | Decisión de esta etapa |
|---|---|---|
| F02 | Discrepancia documental comprobable; búsqueda activa contradice README | Ejecutable, pero de menor alcance físico inmediato que explicar qué apoyos elimina levante. Se conserva abierto. |
| F04 | Discrepancia sobre vínculos y posición, visible en uso normal; independiente de materiales y de decidir una suspensión nueva | **Seleccionado dentro de la máxima severidad pendiente empatada**, por riesgo de interpretar mal el modelo realmente calculado, presencia en UI/DOCX y reproducción sencilla con equilibrio manual. |
| F08 | Diagnóstico algebraico viable; falta contrato para interpretar q negativa como carga útil | Permanece pendiente; no elegir rechazo de una carga ascendente sin decisión. |
| F14 | Parte engañosa del autocotejo retirada en F07; capacidad independiente/acoplamiento necesitan definición | Menor necesidad de nueva reproducción que F04; no inventar capacidad. |
| F16 | Limitación informativa, sin inventario físico de tara/cargas para automatizar | Requiere datos/contrato antes de diseño funcional. |

Esta es una recomendación técnica de desempate explícita, no una prioridad histórica inventada. F12/F13 se reincorporan al inventario completo sin ampliar esta intervención fuera de los cinco candidatos solicitados.

### 36.5 F04: flujo, alcance y reproducciones actuales

**Código inspeccionado:** UnitTab._axis_lift_mode y _apply_axis_lift_ui (main_window.py:625–645), axis_lift_load/axis_lift_description (:680–713), señales (:1450,1700), solver final equivalente (:1800–1849), candidato/barrido real (:1958–2114), apoyos activos/notas (:2541–2585,2625–2637), snapshot DOCX y texto de carga (:3198–3220,3319–3388); MemoriaCaso/Resultados y generador servicios/memoria_calculo_docx.py; README.md:75,128–137; pruebas de apoyos/levante/disponibilidad/exportación. No se usa _solve_real_loads_equilibrium_legacy_unused como evidencia de la ruta activa.

| Ruta activa | Comportamiento confirmado por código | Contradicción / límite |
|---|---|---|
| Semirremolque direccional, equivalente | Resuelve q y x_t con reacciones de entrada; después añade P=1300 en x_d y recalcula dos reacciones en perno/tándem. Conserva q/x_t. Rd desaparece de vínculos activos | Ayuda dice que no cambia apoyos. Es falso para el direccional. No es compatibilidad de tres apoyos ni simulación de suspensión. |
| Semirremolque direccional, cargas reales | Cada candidato x_t incorpora P=1300 en x_d; rama de tres apoyos pasa a dos cuando hay levante. Barrido selecciona candidato con F07 y criterio de uso | Pueden cambiar vínculos **y x_t**. No se busca primero sin levante para mantener luego aquella posición. |
| Primer eje en configuraciones de dos/tres ejes de Acoplado, Semirremolque y Bitren | Añade P=1200. Acoplado la ubica en apoyo delantero; Semi/Bitren en x_t−625 o x_t−1250 según configuración. Mantiene apoyos agregados delantero/tándem | No se elimina un vínculo individual del grupo porque el solver no modela cada rueda/eje como apoyo separado. En equivalente conserva x_t; en reales participa del barrido y no se garantiza invariancia. Rp2 sigue como carga. Alcance inspeccionado C, no nueva batería integral de todas las configuraciones. |
| Configuración sin levante aplicable | Checkbox desactivado, sin carga automática | Debe conservarse; no inventar eliminación de apoyos. |

**Reproducción E, equivalente:** pestaña Semirremolque, Escalado, «1 + 2 ejes», L=12000 mm, perno x_k=1500 mm, entradas Rp1=15000, Rd=9200, Rt=15800 kgf, distancia direccional desde segundo eje=3075 mm (offset del solver 3075+625=3700). Sin cargas manuales. Se cambia el checkbox real y se invoca Resolver con los mismos datos; no se espera un temporizador para construir la referencia.

Por equilibrio independiente, Q=15000+9200+15800=40000 kgf, q=Q/12000=3,3333333333333335 kgf/mm y:

\[
x_t=\frac{40000(6000)-15000(1500)+9200(3700)}{15800+9200}=10061,6\;\mathrm{mm},\qquad x_d=6361,6\;\mathrm{mm}.
\]

Sin levante están activos Rp1/Rd/Rt, con las reacciones prescritas. Con levante, P_l=1300 kgf en x_d y:

\[
R_t=\frac{40000(6000-1500)+1300(6361,6-1500)}{10061,6-1500}
=21762,296766959447\;\mathrm{kgf},\qquad R_{p1}=41300-R_t=19537,703233040553\;\mathrm{kgf}.
\]

El motor coincide; **Rd ya no es apoyo**. La pantalla todavía dice «No modifica x_t ni los apoyos». Se conserva un resultado de equilibrio correcto y una explicación incorrecta. No se interpreta la coincidencia como validación física de los 1300 kgf añadidos ni del modelo de levante.

**Reproducción E, reales:** misma geometría/capacidades, P=5000 kgf en x=3000 mm, sin distribuida automática. Sin levante, el barrido elige x_t=6700, x_d=3000; la carga coincide con el apoyo intermedio. Referencia independiente: R=(0,5000,0), M=0, compatible en el modelo ideal uniforme. Valores actuales: Rp1=1,2691·10⁻¹², Rd=4999,999999999998, Rt=5,4989·10⁻¹³ kgf (residuos flotantes, no necesidad de recorte).

Con levante, para cada candidato x de la malla documentada 6000,6050,…,15000 mm:

\[
R_t(x)=\frac{5000(3000-1500)+1300(x-3700-1500)}{x-1500},\quad
R_{p1}(x)=6300-R_t(x).
\]

La prueba enumera **independientemente** esas posiciones y filtra 0≤Rp1≤15000, 0≤Rt≤15800; minimiza max(Rp1/15000,Rt/15800) y luego distancia al centro 10500, sin llamar al evaluador auditado para obtener el esperado. Selecciona **x_t=6000 mm**, x_d=2300; Rt=1897,7777777777778 y Rp1=4402,222222222223 kgf. El motor coincide. Por tanto, la afirmación universal de invariancia de x_t queda refutada por 6700→6000. No se afirma óptimo continuo/global: se verifica el criterio sobre la malla efectiva.

**DOCX E:** se generan dos documentos temporales mediante el handler real de exportación (diálogos automatizados, renderizado existente a resolución menor). Los apoyos y cifras numéricas corresponden a los casos levantados anteriores; el archivo contiene figuras. Sin embargo, el párrafo de carga repite «No modifica la posicion calculada del tandem; las reacciones se recalculan con apoyos fijos…» (main_window.py:3340). Es correcto respecto de conservar x_t en equivalente, pero no como explicación del modo real. Esto confirma extensión documental de **F04**, no una mezcla de snapshots F06. Se comprueba contenido de tablas/párrafos y datos de exportación, no paginación visual en Word.

Tolerancias: posiciones 10⁻⁹ mm, fuerzas relativa 10⁻¹²/absoluta 10⁻⁸ kgf, equilibrio de momentos absoluta 10⁻⁶ kgf·mm para escala de 10⁸. Cubren redondeo de doble precisión, no relajan capacidades ni esconden la diferencia de apoyos/700 mm. Todos los esperados se derivan de equilibrio manual; la selección levantada se comprueba con enumeración independiente.

### 36.6 Causa, propuesta mínima y aceptación futura

**Causa confirmada C/E:** el tooltip genérico (:411), axis_lift_description (:711), README (:135) y el texto DOCX separado (:3340) describen la operación como una carga añadida a vínculos/posición invariables. La ejecución actual tiene dos fases en equivalente y un barrido con levante incorporado en reales. Además elimina el vínculo direccional, aunque conserva su coordenada para ubicar la carga. El texto no distingue ni esa coordenada del vínculo activo ni ambos recorridos. No se detectó un fallo de equilibrio en estas reproducciones.

**Única estrategia principal recomendada:** corregir la descripción del comportamiento existente, dependiente del modo y configuración. Reutilizar/extender la responsabilidad acotada de UnitTab.axis_lift_description para emitir el mismo relato en notas UI y preparación DOCX; ajustar tooltip breve y README. No crear otro motor o cambiar recorrido/objetivo de búsqueda. No tratar el flag de levante como modelo de contacto automático.

- Direccional + equivalente: «Se añade la carga automática en la posición del direccional y se retira ese apoyo del cálculo final. Se conservan q y x_t obtenidos en el cálculo equivalente; se recalculan las reacciones delantero/tándem».
- Direccional + reales: «Se retira el apoyo direccional; su carga automática participa en cada candidato de la búsqueda. La posición elegida del tándem puede cambiar».
- Primer eje: explicar carga automática y conservación de **apoyos resultantes de los grupos**; distinguir x_t conservado en equivalente de nueva selección posible en reales. No afirmar que se resuelve suspensión individual de cada eje.
- En ambos: cifras automáticas y posiciones tomadas de la carga efectiva; Rp2 conserva su rol de transferencia. No cambiar kg/kgf en toda la aplicación como efecto lateral; aclarar unidades del cálculo en documentación.

Archivos posteriores: ui/main_window.py (tooltip, descripción y consumo exportador), README.md y pruebas relacionadas. servicios/memoria_calculo_docx.py ya imprime los datos preparados: no requiere duplicar reglas ni rediseñar el formato. Persistencia y solvers no necesitan cambios. No modificar en esta etapa la discrepancia F02, q negativa F08, ni decidir nuevas leyes físicas por proximidad de código.

**Aceptación para implementar después:**

1. Convertir las aserciones diagnósticas de texto incorrecto en expectativas de descripción correcta; conservar sus referencias mecánicas independientes.
2. Cubrir equivalente/real, direccional/primer eje/no aplicable, Acoplado/Semi/Bitren; no atribuir apoyos individuales a resultantes de grupo.
3. Activar/desactivar levante y cambiar modo mediante señales reales; descripción/ayuda/datos publicados deben corresponder a la ruta vigente, incluida exportación inmediata.
4. Comprobar DOCX reales: vínculos activos, carga de levante, posición y explicación coherentes, sin negar efectos demostrados. Conservar snapshot F06 y diagnóstico F07/F03.
5. Confirmar igualdad de q, reacciones, posiciones seleccionadas y V/M para mismas entradas respecto de esta etapa; no cambiar físicamente el levante para ajustarlo al texto antiguo. No exigir constancia de x_t al alternar levante en reales.

No hace falta una nueva decisión física para describir con exactitud lo que ya hace el código. Si se desea que levante signifique otra operación —por ejemplo retirar solo el peso de un eje, preservar x_t también en reales o resolver suspensión/contacto— habrá que especificarla y autorizarla aparte. **No se implementa siquiera la corrección documental productiva ahora: F04 sigue abierto con diagnóstico y propuesta.**

### 36.7 Validaciones, conservación y próximo paso

Nuevo tests/test_axis_lift_help_diagnostic.py: cuatro casos, dos mecánicos/UI y dos DOCX. Prueban una omisión todavía presente; no acreditan su corrección. Se conservan todas las pruebas y xfail anteriores.

- Exploración temporal inicial: confirmó ambas transiciones y las fuerzas indicadas; solo warning del entorno Qt por directorio de fuentes de su distribución, sin impedir resolución.
- Primera ejecución nueva: **2 aprobadas y 2 fallos de preparación**, por intentar leer solved_point_forces de MemoriaResultados (campo inexistente). Se corrigió únicamente la instrumentación del test para consultar MemoriaCaso.admissibility y el contrato real de exportación; no se cambió producción ni el esperado mecánico.
- Reejecución de las cuatro: **4 aprobadas, cero fallos**, 8,92 s.
- Validación focalizada final: **14 aprobadas y 2 xfail estrictos**, cero fallos/XPASS, 20,91 s. Incluye archivo nuevo, test_active_deflection_supports.py, dos casos lifted_directional de test_reliability_stage1_ui.py, transición de levante/modo de test_deflection_scope_ui.py, separación de prescripciones/capacidad de test_reaction_admissibility_ui.py y los dos xfail históricos de test_reliability_stage1_mechanics.py:155–169. Estos últimos siguen documentando reacciones EI constante frente a referencia EI variable y no anulación de deformación en apoyo intermedio.

Comando equivalente utilizado: .venv Python -B mediante rtk proxy, pytest.main con --noconftest -p no:cacheprovider --basetemp externo, Qt offscreen/PYTHONDONTWRITEBYTECODE=1 y tempfile/MPLCONFIGDIR externos. Es la misma precaución existente para no crear caches/temporales del proyecto. Los DOCX de prueba se generan exclusivamente allí. No se instaló ninguna dependencia.

No se repite suite completa ni las 62 rutas: no cambia producción, entradas mecánicas ni fixtures compartidos. Se reutiliza la evidencia histórica de §33 (**777 aprobadas, 2 xfail; 62 rutas idénticas**) en ese alcance; no se presenta como suite actual ejecutada ni se suman los tests posteriores para inventar un conteo global. §34–35 conservan sus validaciones focalizadas propias. Los campos numéricos del catálogo no cambiaron en §35, acreditados por su prueba de huella; esta etapa no modifica siquiera sus metadatos.

Entregables propios: esta §36 y nuevo test_axis_lift_help_diagnostic.py. Próximo paso recomendado: autorizar e implementar la corrección acotada de **F04** de §36.6. F10 continúa por documentación/contrato independientes; F12/F13 vuelven a quedar visibles en el inventario. No se cierra toda la auditoría ni se contabiliza la mitigación F03 como corrección matemática. No se hizo commit, push, merge ni rebase.

Revisión final de conservación: **139 huellas frente a 138 iniciales; solo cambió el plan y se agregó el archivo diagnóstico; ningún archivo eliminado**. Los 20 modificados versionados previos siguen idénticos a su estado inicial, incluidos catálogo y producción. Ahora hay 40 archivos sin seguimiento por el único test añadido. Se revisaron git status, git diff --stat, git diff --name-only y git diff --check, sin errores de whitespace. Como ambos entregables están sin seguimiento, se complementó el diff de Git con huellas y comprobación de sintaxis/whitespace de sus contenidos. No se modificaron xfail ni fixtures compartidos.

## 37. F04: corrección descriptiva de levante en UI y DOCX — 2026-11-18

### 37.1 Estado inicial, causa y alcance autorizado

Se confirmó main sobre f04813e71cc7817851c91b321874cd39fe46b1de, con **20 archivos versionados modificados y 40 sin seguimiento previos**. Las **139 huellas iniciales coinciden exactamente con el cierre de §36**, incluidos catálogo, correcciones locales, auditorías y backups. No se restauró ni cambió el commit. Se releen AGENTS.md, RTK global, skills locales RTK/Caveman, definición original F04 y §36; la alerta CodeBurn histórica se atiende acotando el contexto antes de editar.

La causa se conserva tal como se reprodujo: tooltip, notas, README y texto DOCX describían una carga añadida sin cambio de apoyos/posición, aunque el direccional levantado deja de ser vínculo activo y, en reales, levante participa del barrido. El modelo equivalente primero obtiene q/x_t y después recalcula reacciones con la carga de levante; no es el mismo recorrido que el real. No se trata de un defecto del equilibrio demostrado por estas pruebas.

**Intervención exclusivamente descriptiva:** helper pequeño independiente de Qt, sus consumidores, texto README y regresiones. No se modifican cargas, reacciones, q, apoyos, búsqueda, invalidación, persistencia, materiales ni criterios. Se cierra la discrepancia F04; no se certifica físicamente la simulación manual ni se adopta una ley de suspensión/contacto.

### 37.2 Explicación común y comportamiento por contexto

services/axis_lift_description.py::describe_axis_lift recibe solo tipo de levante, activación y modo real/equivalente. No consulta widgets, resultados, cachés ni estado global, no importa Qt y no calcula ninguna magnitud mecánica. Devuelve una descripción de estado y otra de modo, más la aclaración: **«El levante es una selección manual; no simula automáticamente contacto ni suspensión»**.

| Contexto | Texto/alcance publicado |
|---|---|
| Direccional apoyado | «Direccional apoyado: participa como apoyo activo en x_d, cuya posición geométrica se define respecto del tándem». No se confunde coordenada con carga de levante. |
| Direccional levantado | «Direccional levantado: no participa como apoyo activo. Su posición geométrica x_d sigue definiendo dónde se aplica la carga puntual descendente de levante». No se afirma que x_d numérico sea invariable al cambiar la posición elegida. |
| Equivalente, levante activado | «En modo equivalente se conservan q y x_t obtenidos antes de añadir la carga de levante; se recalculan las reacciones en los apoyos activos». No se afirma conservación de todos los vínculos. |
| Reales, levante activado | «En cargas reales, la carga de levante participa en cada candidato de la búsqueda; esta puede seleccionar otra posición x_t». No afirma que cambie necesariamente. |
| Equivalente, levante desactivado | «En modo equivalente, q y x_t se obtienen por equilibrio con las reacciones de entrada». |
| Reales, levante desactivado | «En cargas reales, la búsqueda selecciona x_t con los apoyos activos y las cargas ingresadas». |
| Primer eje sin direccional | Activado: carga descendente añadida, conserva los apoyos delantero/tándem del modelo; los ejes agrupados no son apoyos individuales. Desactivado: sin esa carga automática. Se combina con la explicación del modo. Aplica a Acoplado, Semi y Bitren en las configuraciones admitidas. |
| No aplicable | «Levante no aplicable a esta configuración». No describe una operación que el control no admite. |

UnitTab.axis_lift_context_description captura las opciones actuales y delega en el helper. El tooltip se actualiza mediante dos conexiones exclusivamente descriptivas (modo y checkbox); las configuraciones actualizan la ayuda desde _apply_axis_lift_ui, incluso al desactivar y desmarcar un levante no aplicable con señales bloqueadas. No se llama a resolver, invalidar ni dibujar desde estas conexiones.

La nota de solución reutiliza ese contexto a través de axis_lift_description. Si hay carga de levante, conserva el prefijo numérico existente, obtenido de la posición/valor del caso vigente; con levante desactivado también informa el estado del direccional. El título de reacciones pasa a «Reacciones recalculadas con levante en los apoyos activos», evitando sugerir invariancia del conjunto anterior.

DOCX incorpora **el mismo texto** en la descripción de configuración, capturado junto con modo/configuración al preparar el estudio y **antes del diálogo** de destino. La fila de la carga conserva posición y magnitud del resultado exportado; se retira de ella la afirmación fija incorrecta. El generador servicios/memoria_calculo_docx.py no se modifica: imprime el contrato existente. No se añade otra lectura tardía de widgets ni cálculo exclusivo del informe. La prueba de edición durante el diálogo confirma que el texto sigue perteneciendo a la instantánea original.

README se modifica solo en el apartado de levante para reflejar estos recorridos; la discrepancia F02 en su descripción general del modo real permanece identificada, sin ampliación de alcance. Las citas históricas de las frases defectuosas de §36 y la auditoría no se borran.

### 37.3 Pruebas y evidencia mecánica conservada

tests/test_axis_lift_help_diagnostic.py conserva su nombre y las referencias independientes de §36, pero deja de exigir las frases defectuosas. Ahora exige las explicaciones corregidas. No se cambian las tolerancias ni los esperados de reacciones/posición/equilibrio. Se amplía a **16 casos**:

- Direccional equivalente y real, apoyado→levantado: checkbox y conexiones reales, notas y tooltip; reacciones y posiciones de §36. Además V/M por corte izquierdo en x=1000,2000,4000,8000,11000 mm, alejados de discontinuidades, con las fuerzas analíticas y q conocidas. No se usa el motor para construir el esperado.
- DOCX levantado y apoyado en ambos modos: explicación, fuerzas de la instantánea, texto realmente generado y coincidencia semántica UI/DOCX.
- Primer eje en Acoplado/Semi/Bitren, ambos modos: conserva dos vínculos agregados y carga de 1200 del contrato actual, texto apropiado y DOCX. No se infiere otro esquema de suspensión.
- Secuencias de cambios modo/levante/configuración para 1+2, 1+1+1 y 1+3; actualización inmediata del tooltip sin procesar eventos ni llamar manualmente al helper. Paso a primer eje y a configuración estándar de un eje sin levante aplicable.
- Edición de modo y levante durante el diálogo de exportación: el DOCX mantiene el contexto capturado, mientras el tooltip visible refleja las nuevas opciones.

Se generan **11 DOCX reales dentro de estos 16 casos**, usando el helper de test existente, diálogos automatizados y renderizado vigente a menor resolución. Las comprobaciones son de contenido/tablas/párrafos y datos asociados; **no hay revisión visual de paginación en Word**. No se agregan archivos de informe al proyecto.

| Referencia independiente conservada | Resultado vigente |
|---|---|
| Equivalente antes de levante | q=40000/12000 kgf/mm; x_t=10061,6 mm; x_d=6361,6 mm; Rp1=15000, Rd=9200, Rt=15800 kgf |
| Equivalente levantado | Mismos q/x_t; Rd deja de ser apoyo; P_l=1300 en x_d; Rp1=19537,703233040553 y Rt=21762,296766959447 kgf |
| Reales apoyado | x_t=6700, x_d=3000 mm; P=5000 en el apoyo intermedio; R=(0,5000,0) salvo residuos flotantes |
| Reales levantado | La enumeración independiente de la malla sigue eligiendo x_t=6000, x_d=2300 mm; Rp1=4402,222222222223 y Rt=1897,7777777777778 kgf |

El contraste de AST de main_window antes/después confirma que no se modificaron _solve_final_equilibrium_with_axis_lift, _evaluate_real_load_candidate, _search_real_load_tandem_position, axis_lift_load ni las funciones de invalidación/programación. Cambian únicamente constructor/conexiones de ayuda, _apply_axis_lift_ui para actualizar tooltip, axis_lift_description, una etiqueta en _solve_for_tab y preparación de textos en _export_memoria_docx; se agregan dos adaptadores descriptivos. Todos los archivos del motor mantienen su huella inicial.

### 37.4 Validaciones ejecutadas en esta etapa

| Validación | Resultado real de esta ejecución |
|---|---|
| Diagnósticos originales antes de editar | **4 aprobadas**, 11,97 s; reproducían las frases incorrectas y los números correctos |
| Regresiones F04 después de la corrección | **16 aprobadas**, 34,81 s; sin fallos |
| Ampliación final a consumidores, incluyendo V/M independiente | **61 aprobadas, 2 xfail estrictos**, cero fallos/XPASS, 99,89 s |
| Helper en proceso independiente | 12 combinaciones de contexto evaluadas sin importar PySide6 ni crear QApplication |

La ejecución ampliada incluye el archivo F04, test_export_state_consistency.py, test_memoria_docx.py, test_active_deflection_supports.py, transiciones de levante/modo y snapshot tras deslevante de test_deflection_scope_ui.py, prescripciones/capacidad de test_reaction_admissibility_ui.py y los dos xfail de test_reliability_stage1_mechanics.py. Los dos xfail matemáticos F03 siguen intactos; no pasan por una ruta alternativa para ocultarlos. Los 16 casos F04 están incluidos en los 61, no se suman como pruebas distintas.

Entorno .venv, rtk proxy Python -B/pytest.main, Qt offscreen, PYTHONDONTWRITEBYTECODE=1, --noconftest -p no:cacheprovider y basetemp/tempfile/MPLCONFIGDIR externos, conforme al mecanismo previo que evita caches/outputs del proyecto. Sin dependencias instaladas. Búsqueda de las afirmaciones antiguas en consumidores activos y README: no quedan allí; se conservan en el registro histórico. Se amplió por el helper compartido y la preparación DOCX, sin repetir indiscriminadamente suite completa ni 62 rutas. No se atribuyen los conteos históricos de §33 a esta ejecución.

### 37.5 Archivos propios, cierre y pendientes

Cambios propios:

1. Nuevo src/semi_beam/services/axis_lift_description.py: descripción pura por contexto.
2. src/semi_beam/ui/main_window.py: ayuda contextual, nota y captura del texto DOCX; sin cambios mecánicos.
3. README.md: explicación de levante, sin abordar F02.
4. tests/test_axis_lift_help_diagnostic.py: expectativas corregidas, referencias anteriores conservadas y cobertura de consumidores/transiciones.
5. Este plan: §37, cabecera e inventario F04 actualizados; historia conservada.

**F04 cerrado exclusivamente como discrepancia descriptiva del levante vigente en UI/DOCX/documentación.** No modifica ni valida un nuevo modelo físico. F03 sigue mitigado por restricción y conserva dos xfail; F07/F11/F15 mantienen sus cierres acotados. F02, F08, F10, F12, F13, F14 y F16 continúan abiertos, con la distinción entre defecto, limitación y falta de información de §36.2. Las preguntas F10 y los rangos históricos siguen sin interpretarse como autorizados/acreditados. Próximo paso independiente sugerido: corrección documental F02 tras contrastar sus afirmaciones sobre búsqueda real; no implementada aquí.

Revisión final: **140 huellas frente a 139 iniciales**, solo los cinco entregables indicados difieren (cuatro modificados y un helper añadido); ningún archivo eliminado. Estado acumulado: 21 versionados modificados y 41 sin seguimiento. Se preservan los cambios previos de main_window y del test/plan; los demás archivos anteriores, incluidos catálogo, motor, auditorías y backups, permanecen idénticos. git status, git diff --stat, git diff --name-only y git diff --check revisados; sin errores de whitespace. Se complementó con sintaxis/huellas para los archivos sin seguimiento, que Git diff no muestra. No se hizo commit, push, merge ni rebase.

## 38. F13: diagnóstico de distribuida cuyo centro válido deja un extremo negativo — 2026-11-18

### 38.1 Estado, alcance y dictamen

Se confirmó **main, HEAD f04813e71cc7817851c91b321874cd39fe46b1de**, sin restaurar ni cambiar de revisión. Estado inicial: **21 archivos versionados modificados y 41 sin seguimiento**; las 140 huellas coinciden con el cierre de §37. Se preservan auditorías, backups, ejecutable ajeno y correcciones acumuladas. Se leyeron AGENTS.md, RTK global, skills locales RTK/Caveman, README, definición original F13 y §§36–37. La alerta CodeBurn histórica se atendió acotando el contexto a este diagnóstico antes de editar.

**F13 sigue abierto y se reproduce en las rutas históricas.** La auditoría original lo clasifica de severidad media: «Centro distribuido válido puede producir carga en x<0», con ex_negative_start, centro 0, total 100, longitud 100, inicio −50 y errores vacíos (auditoria_2026-11-16.md:634,807–815; mismo ejemplo en JSON). No afirmaba haber demostrado una pérdida de resultante ni una discrepancia analítica de flecha.

Esta etapa confirma la aceptación incoherente con README, completa la trazabilidad y aporta una distinción: **equilibrio y V/M conservan toda la distribuida; no se demostró un recorte de esa carga en la flecha elástica sobre el dominio publicado**. El nuevo modelo optativo EI variable sí rechaza los extremos exteriores. Aprobar los tests diagnósticos siguientes acredita estas observaciones, no el cierre del defecto ni la validez física de una carga aplicada fuera de la viga definida.

Solo se agrega tests/test_distributed_origin_diagnostic.py y esta sección del plan. No se modifica producción, tests anteriores ni los dos xfail matemáticos F03. Los estados del inventario §36.2 permanecen: ocho cierres acotados, F03 mitigado, F02/F08/F10/F12/F13/F14/F16 abiertos. No se reabren F07/F11/F15.

### 38.2 Contrato de coordenadas y contradicciones verificables

| Concepto | Contrato/evidencia vigente | Consecuencia para F13 |
|---|---|---|
| Origen x=0 | El DCL dibuja la viga entre 0 y L_total (view/renderer_fbd.py:324–325). La flecha histórica muestrea de 0 a L_viga (ui/main_window.py:2166). | Es la referencia longitudinal del dibujo/integración; no se traslada al primer apoyo. |
| Primer apoyo | x_front_or_kp en unidades; x_a o x_k en cálculo directo, ingresados separadamente del largo. Geometría valida coordenadas no negativas y orden (ui/reactions_tab.py:924–961; main_window.py:2496–2535). | Un tramo antes del primer apoyo pero con x>=0 es distinto de un tramo con x<0. En la reproducción principal se elige x_A=0 para aislar F13, sin redefinir el origen general. |
| Largo carrozable y extensión estructural | README:99: «En varios flujos L representa el largo carrozable, no necesariamente todo el dominio estructural…». README:101–105 permite x>L si físicamente válido. En Bitren x_Rp2=Lc+relativo y la viga dibujada usa x_t+2070; las otras unidades usan Lc (main_window.py:2532–2535,2566–2571). | No puede imponerse universalmente extremo final<=Lc. La clase Beam solo contiene L_mm, no un dominio físico completo separado (domain/beam.py). |
| Regla izquierda documentada | README:102: «Una posicion x < 0 no debe aceptarse». | El centro no negativo no basta para acreditar toda una carga distribuida. |
| Extremos de la distribuida manual | README:90–93: total en kg, centro y longitud mm; q=total/longitud. constraints.dist_interval:6–10 calcula centro±longitud/2; exige longitud positiva. UnitTab valida centro>=0, no ambos extremos (main_window.py:1032–1083); la pestaña directa repite esa omisión (reactions_tab.py:846–909). | Centro 0 o 49 y longitud 100 pasan, aunque el extremo inicial sea −50 o −1. No hay mensaje ni fila señalada por ese extremo. |
| Contrato matemático histórico | normalize.py:42 declara «mantener el tramo real, aunque exceda [0,L]»; equilibrium._sum_known_contributions y reactions._as_internal_loads conservan extremos y resultante. | **Contradicción de alcance** con la regla negativa de README si se interpreta que el motor acredita entradas de UI. Mantener una acción matemática exterior no demuestra que exista viga o sección allí. |
| Contrato optativo nuevo | variable_ei.py:189–192 define viga física [0,L]; :215–222 valida los dos extremos y rechaza exterior sin recortar. | Es un contrato explícito más estricto, no una corrección global de la tabla histórica ni una autorización para aplicar [0,Lc] a las demás rutas. |

No se encontró una regla global que acredite todas las cargas manuales únicamente por estar dentro de [0,Lc], ni datos que definan automáticamente la prolongación resistente hacia x<0. Los tests existentes de estudios aceptan posiciones positivas exteriores y rechazan posiciones negativas: test_study_storage.py:675–834. Eso impide resolver la contradicción imponiendo un límite derecho universal como efecto lateral.

### 38.3 Recorrido de la carga e impacto por ruta

Todas las referencias siguientes son relativas a src/semi_beam salvo tests/docs. **C** = confirmado por código; **E** = ejecutado en esta etapa. No se extrapola cobertura integral a todas las configuraciones de vehículo.

| Ruta | Intervalo que recibe y resultado | Flecha/DOCX y alcance comprobado |
|---|---|---|
| UnitTab: Acoplado, Semi, Bitren | _build_loads_from_table produce DistUniform(x0=c−50,Lq=100,q=1), sin error para los cuatro centros. C en las tres unidades; E en Semi para los cuatro, Acoplado/Bitren para 0 y 50. | Comparten el parser; no se ejecutó todo el inventario de configuraciones, direccionales o levantes para este diagnóstico. |
| Equivalente histórico | equilibrium.py:26–73 suma −q*Lq y −q*Lq*c completos. solve_equilibrium obtiene además q automática en [0,Lc] (:120–145). E: los cuatro centros, sin levante ni direccional. | La carga manual exterior no se confunde con la automática ni se recorta por su dominio. DOCX real en centro 0 conserva x0=−50,L=100,q=1 y la q automática independiente. |
| Cargas reales / barrido de x_t | main_window.py:1923–1942,1973 en adelante evalúa candidatos con las mismas acciones; reactions.py:44–97 conserva distribuida y resultante. E: cuatro centros y selección contrastada con enumeración independiente. | Cambian las reacciones/posición por las acciones completas; la admisibilidad F07 de vínculos no valida el dominio de las cargas. DOCX real en centro 0 conserva la distribuida exterior y q automática ausente. |
| Cálculo directo histórico de dos apoyos | reactions_tab.py:1152–1158 → solve_reactions_2support:193–225; toda la acción. E: cuatro centros, reacciones/V/M analíticos. | Seis DOCX en total en esta etapa: cuatro de esta ruta y dos de unidades. Flecha independiente contrastada en esta ruta de dos apoyos, con ambos dentro de [0,L]. |
| Tres apoyos históricos | Mismo parser; reactions_tab.py:1159–1167 → reactions.py:228 en adelante, misma conversión de cargas. C; no se agrega otro ensayo hiperestático en esta etapa. | F03 restringe salidas según §33, pero no añade validación de extremo de carga. No se atribuye a F13 la incompatibilidad histórica EI variable ni se altera esa restricción. |
| Tres apoyos rígidos — EI variable | La tabla inicialmente construye la misma carga, pero la API rechaza centros 0/49 por extremo negativo. E en UI, con perfil válido y apoyos 0/4000/8000. Centros 50/51 resuelven. | Estado/diagrama se retiran ante error de modelo, sin fallback (reactions_tab.py:1137–1173). Es protección posterior a la auditoría, implementada en §§21/23, confirmada aquí. No se exportó un DOCX fallido como válido. |
| Búsqueda local de cargas | optimizer_loads.py:159–169 limita nuevos x0 candidatos a [0,max(0,L−Lq)], pero :227 evalúa primero las cargas iniciales completas. C, no se ejecuta una búsqueda adicional. | Esa cota no corrige el ingreso inválido original y no acredita por sí sola todo el dominio, por ejemplo si Lq>L. No se cambia recorrido, objetivo ni selección. |

V/M: normalize_inputs:42–62 conserva [c−50,c+50] con w_up=−1. build_V_M:199–211 incluye extremos negativos en su dominio; _eval_V_array y _eval_M_array integran el tramo a la izquierda del corte (diagrams.py:49–104). El clip usado para la longitud acumulada de V **no es un recorte de la carga a [0,L]**. Existen helpers llamados _clip_dist_to_beam que no son llamados por estas sumas; su nombre no acredita un recorte activo.

DCL: renderer_fbd.py:327–343 construye el rectángulo desde el x1 real, y :389–402 extiende la vista. La línea azul de viga comienza en 0, pero la parte de carga negativa sigue dibujada. V/M también se muestran a la izquierda del origen; no se detectó un recorte gráfico que explicara una pérdida de resultante.

Flecha histórica: _compute_deflection_result:2144–2188 toma **M completo**, lo evalúa en 600 posiciones de [0,L_viga], usa I del perfil y dos referencias físicas, e integra por trapecios. No calcula ni informa v(x<0). La salida combina después precurvatura existente; el contraste analítico usa exclusivamente v_load, no v_total ni el estado de aceptación de geometría total.

DOCX: _export_reactions_memoria_docx:2862–2895 resuelve nuevamente y captura el estado; :3020–3054 registra x0, longitud, q, reacciones calculadas, extremos y métricas de deformación. La ruta UnitTab vuelve a parsear/resolver (:3145–3165 y siguientes; carga manual :3354). _save_memoria_diagrams:2784–2807 genera figuras desde esa solución. servicios/memoria_calculo_docx.py:352–360 imprime apoyos/cargas; :859–890 informa desplazamiento **total** y criterio existente. Por ello la omisión de validación también llega al documento, **sin evidencia de cifras o figuras obsoletas**: un snapshot coherente F05/F06 no convierte en válida una geometría aceptada indebidamente.

### 38.4 Reproducciones y referencias independientes

Ingreso normal: se crea una fila **Distribuida**, Magnitud **100**, Posición/centro **c**, Longitud **100**. La magnitud es el total, no 100 kgf/mm. La UI histórica rotula kg; el motor usa esa cifra como kgf, sin multiplicar por g. q=100/100=1 kgf/mm descendente. No se inyecta una DistUniform directamente para eludir el parser.

Caso directo: modo **2 apoyos**, L=1200 mm, A=0, B=1000; voladizo derecho 200 mm. Perfil definido desde 0 a1200, constante, dos largueros I: b=127, tf superior/inferior=12,7, tw=6,35, h_alma=450 mm; sin piso, bastidor, chapón, refuerzo ni doble alma. Material F24 seleccionado; E fijo vigente=21000 kgf/mm². Propiedad independiente, teorema de ejes paralelos:

\[
I=2\left[2\left(\frac{b t_f^3}{12}+b t_f(h_w/2+t_f/2)^2\right)
+\frac{t_w h_w^3}{12}\right]=441835181{,}5213332\ \mathrm{mm^4}.
\]

Es la inercia del **conjunto de dos largueros**, con cargas del mismo conjunto, sin reparto adicional. EI=9,278538811948×10¹² kgf·mm². El test contrasta el perfil de producción con esta expresión independiente.

Resultante descendente P=q(b_c−a_c)=100 kgf en c=(a_c+b_c)/2; fuerza interna vertical F_y=−100, momento externo CCW+ respecto de 0: M_ext,0=−100c kgf·mm. Equilibrio manual: R_B=100c/1000 y R_A=100−R_B.

| Centro mm | Intervalo mm | Referencia: F_y; M_ext,0 | R_A; R_B kgf esperados **y observados** | Validación histórica observada / esperada según README |
|---:|---|---|---|---|
| 0 | [−50,50] | −100; 0 | 100; 0 | Acepta sin error / debe señalar extremo negativo |
| 49 | [−1,99] | −100; −4900 | 95,1; 4,9 | Acepta sin error / debe señalar incluso invasión de 1 mm |
| 50 | [0,100] | −100; −5000 | 95; 5 | Acepta / extremo exactamente en 0 admisible respecto de esta regla |
| 51 | [1,101] | −100; −5100 | 94,9; 5,1 | Acepta / control interior |

Los primeros dos resultados son matemáticos del conjunto extendido de acciones; **no son un respaldo físico del tramo negativo**. Recortar hipotéticamente el primer caso a [0,50] dejaría solo 50 kgf en25, M_ext,0=−1250 y R=(48,75;1,25), valores distintos de los observados. Esa comparación identifica que el motor no hizo ese recorte; no se propone hacerlo.

Para V/M y v se emplea \(\langle t\rangle=\max(t,0)\), \(a_c=c-50\), \(b_c=c+50\), B=1000, q=1:

\[
M(x)=R_A\langle x\rangle+R_B\langle x-B\rangle
-\frac q2\left(\langle x-a_c\rangle^2-\langle x-b_c\rangle^2\right).
\]
\[
V(x)=R_A H(x)+R_B H(x-B)
-q\left(\langle x-a_c\rangle-\langle x-b_c\rangle\right),\quad H(0)=1.
\]
\[
F(x)=\frac{R_A\langle x\rangle^3+R_B\langle x-B\rangle^3}{6}
-\frac q{24}\left(\langle x-a_c\rangle^4-\langle x-b_c\rangle^4\right),
\quad v(x)=\frac{F(x)-F(0)-x[F(B)-F(0)]/B}{EI}.
\]

\(\theta=v'\), \(dM/dx=V\) en tramos regulares y v(0)=v(B)=0. Para c<50 estas expresiones suponen, solo como referencia matemática, una continuación de viga de EI constante hasta a_c. No se inventa esa sección para el programa. M(0)=−1250,−0,5,0,0 kgf·mm para los cuatro centros, respectivamente; no se impone M=0 indebidamente en un apoyo que queda interior al sistema extendido. V(0+)=50,94,1,95,94,9 kgf.

La integración que empieza en0 puede recuperar la **misma v en [0,1200]**: integrar desde un extremo negativo distinto cambia las primitivas solo en una constante y un término lineal, que desaparecen al fijar los dos ceros. Esta es la razón matemática para no inferir automáticamente un error de flecha a partir del dominio de muestreo.

| Centro | v(500) independiente, mm | Máxima diferencia de v_load frente a referencia en los 600 nodos, mm |
|---:|---:|---:|
| 0 | +1,4033280021×10⁻⁸ | 8,57683208724×10⁻¹¹ |
| 49 | −3,27905896046×10⁻⁵ | 3,18915568155×10⁻¹⁰ |
| 50 | −3,34553395699×10⁻⁵ | 3,25664285415×10⁻¹⁰ |
| 51 | −3,41198200941×10⁻⁵ | 3,31185885929×10⁻¹⁰ |

Presupuesto conservador a priori para trapecios e interpolación de la referencia B: h=1200/599=2,003338898 mm, variación de fuerzas <=200 kgf; atol_v=2Lh²(200)/EI=2,07620625906×10⁻⁷ mm, atol_theta=2h²(200)/EI rad. El factor2 cubre la corrección afín y su amplificación L/B=1,2. No se amplía en función de los errores observados; se informan estos además del presupuesto para no ocultar la escala pequeña del primer caso. Equilibrio: atol fuerzas10⁻¹⁰ kgf, momentos10⁻⁷ kgf·mm en el caso directo; V/M evaluados exactamente con rtol10⁻¹², atol10⁻¹⁰/10⁻⁷ respectivamente. No se atribuye a F13 el error ordinario de cuadratura.

Los gráficos de M usan valores laterales evaluados en b−epsilon y dibujados en b, epsilon=10⁻⁶ del ancho de vista (diagrams.sample:144–179). En puntos regulares se exige la misma precisión del evaluador; en esos puntos dibujados, la diferencia se acota por 100*epsilon+epsilon²/2 kgf·mm, derivada de |V|<=100 y |q|<=1. No se modifica tolerancia ni expectativa del motor para acomodar un desplazamiento de muestreo gráfico. Esta aproximación aparece también en los controles interiores, no es una pérdida de carga F13.

**Unidades, ambos modos:** Semirremolque Escalado, configuración de dos apoyos, sin levante/direccional, Lc=12000 mm, perno en0, entradas delanteras/tándem100/100, mismo perfil constante definido hasta12000. En equivalente las entradas se prescriben; q_auto=(200−100)/12000=1/120 kgf/mm, x_t=6000+c, R=(100,100). Se conserva además la distribuida manual íntegra. En reales son máximos, sin q automática: candidatos6000..15000 cada50, reacción R_t=100c/x_t y R_p=100−R_t. Enumeración independiente del criterio de utilización y desempate elige x_t=10500 para c=0 (todas las utilizaciones empatan, gana el centro del rango); para c=49,50,51 elige6000, con R_t=0,8166666667;0,8333333333;0,85 kgf y R_p complementaria. Los resultados ejecutados coinciden; los apoyos seleccionados quedan dentro de la viga dibujada. No se parchea el buscador ni se fuerza un candidato.

**Ruta nueva:** caso válido existente de test_variable_ei_ui.prepare(taper=False), L=8000, apoyos0/4000/8000, perfil constante0..8000; se sustituye solo la fila por las cuatro entradas del diagnóstico. Centros0/49 dejan estado/diagrama vacíos con «Cargas finitas y contenidas en [0,L] requeridas; no se recortan». Centros50/51 convergen. Se respeta el rango real del editor de offset3075..4000, no se simula un offset500 fuera de contrato.

**Persistencia actual:** se guarda temporalmente el caso directo c=0 mediante save_study_file, se vacía la tabla y se reabre por load_study_file/_apply_study_state. Se conservan centro0/longitud100 y el solver vuelve a aceptar [−50,50], R=(100,0). No hay migración o corrección silenciosa posterior que haya cerrado F13.

### 38.5 Propuesta mínima y decisión pendiente

Estrategia recomendada para una etapa de implementación posterior: **validar la geometría de la acción antes de resolver, sin modificarla**. Con la evidencia actual puede corregirse el extremo izquierdo en ambas tablas sin elegir un modelo nuevo:

1. Reutilizar dist_interval y una validación común pequeña independiente de Qt, en engine/constraints.py o la capa equivalente existente. Tras parsear centro y longitud, comprobar los **dos extremos finitos y ordenados**, y exigir x_inicio>=0. No convertir −1 en0, desplazar el centro ni redistribuir el total. No añadir una tolerancia de 1 mm ni usar tolerancias de equilibrio para ocultar una invasión geométrica.
2. Si la ruta declara explícitamente un dominio físico cerrado, comprobar también x_fin<=extremo físico. Es el contrato vigente de variable_ei [0,L], que debe conservarse. **En las rutas históricas no usar automáticamente Lc como ese extremo**: README y tests admiten x>L. Evaluar el extremo final no significa inventar un límite físico que no está definido.
3. UnitTab._build_loads_from_table y SemiTrailerReactionsTab._build_loads deben asociar el error a la fila, conservando el texto ingresado. Mensaje propuesto: «Fila 1: la distribuida ocupa [−1,99] mm; el extremo inicial debe ser >=0. Revise centro49 y longitud100 mm». Reutilizar las marcas/diagnósticos de fila existentes, sin presentar resultados anteriores como actuales. La carga rechazada no debe seguir dentro de una lista parcial que pueda resolverse ignorando el error.
4. Hacer pasar resolución directa, barrido real, inicio de búsqueda local y las instantáneas de exportación por esa misma validación; DOCX ya revalida las entradas. No colocar otro selector ni otro motor en el generador. Verificar que la entrada inválida bloquea cálculo/exportación con diagnóstico, sin archivo parcial presentado como exitoso. La lógica de candidatos no cambia en esta corrección de ingreso.
5. Un estudio existente con esta geometría debe **abrirse conservando sus datos**, señalar la fila y requerir corrección explícita antes de publicar nuevos resultados o exportar. No cambiar el esquema .sbeam, migrar posiciones ni borrar cargas. Distinguir error de entrada de las restricciones de deformación F03 y de la admisibilidad de apoyos F07.

**Pregunta concreta antes de ampliar la validación derecha:** «En las rutas históricas que admiten x>Lc, ¿qué dato define el extremo estructural físico derecho, distinto del largo carrozable, y deben admitirse cargas cuyo extremo final lo supere?». Si debe ser una viga finita, hace falta identificar ese dato/cobertura; si se admiten acciones transmitidas desde una extensión, hace falta definirla y respaldar su geometría/EI/representación antes de informar deformación o resistencia de ella. No se adopta ninguna de esas alternativas ni se propone una migración en este diagnóstico. La pregunta no impide corregir posteriormente el extremo negativo ya prohibido por README; esa corrección funcional todavía no está autorizada en esta etapa.

Si se quisiera admitir también x<0, habría que cambiar explícitamente el contrato documentado y definir la prolongación física, apoyos, perfil y dominio de todas las salidas. Que la estática de fuerzas exteriores cierre no basta. No se recomienda esa ampliación para resolver F13.

Pruebas de aceptación de la futura corrección: las filas de centros0/49 se rechazan con número de fila;50/51 se mantienen; V/M/reacciones de entradas válidas se conservan; error tanto al resolver como al exportar inmediatamente y después de reabrir un estudio; no queda un resultado anterior vigente; cargas anteriores al primer apoyo pero no negativas continúan admitidas; cargas positivas exteriores conservan el contrato histórico mientras no se defina otro; la ruta EI variable conserva su rechazo de ambos extremos fuera de [0,L]. Las pruebas diagnósticas que hoy exigen aceptación deberán cambiar su expectativa explícitamente, conservando las referencias de acción completa como evidencia histórica y sin recortar cargas para hacerlas pasar.

### 38.6 Validaciones y conservación

| Ejecución | Resultado |
|---|---|
| Primera construcción de diagnósticos | 12 aprobadas,8 fallos en las pruebas nuevas,31,61 s. Cuatro comparaban muestras laterales del gráfico como si se evaluaran exactamente en b; cuatro usaban un offset500 fuera del rango del editor. Se inspeccionaron ambos contratos y corrigieron únicamente las pruebas nuevas, sin modificar código productivo ni tolerancias mecánicas. |
| Diagnósticos ajustados y reapertura | 21 aprobadas,27,11 s; cero fallos. |
| Regresiones existentes seleccionadas | 19 aprobadas,5,13 s: dos apoyos, deformación, rechazo de acciones exteriores de API nueva y contratos de posiciones/estudios. |
| Validación final conjunta | **40 aprobadas, cero fallos/XPASS**,31,12 s. Incluye los21 nuevos y19 anteriores; no son40 adicionales independientes de las ejecuciones previas. La geometría final de unidades se fijó en Lc12000 para mantener dentro de la viga todos los apoyos elegidos en estas reproducciones. |

Archivos/nodos ejecutados: test_distributed_origin_diagnostic.py; test_reactions_2support.py; test_deflection.py; test_variable_ei_api.py::test_invalid_or_exterior_loads_are_not_reinterpreted; cinco tests de test_study_storage.py: test_unit_tab_accepts_positive_load_positions_beyond_visible_beam, test_unit_tab_rejects_negative_load_position, test_reactions_tab_accepts_positions_beyond_reference_length, test_reactions_tab_accepts_three_support_axis_beyond_reference_length y test_reactions_tab_rejects_negative_position_and_invalid_dist_length.

Comando equivalente del proyecto: rtk proxy python -B, pytest.main con --noconftest -p no:cacheprovider --basetemp externo -q --tb=short; Qt offscreen, PYTHONDONTWRITEBYTECODE=1, tempfile y MPLCONFIGDIR externos. El wrapper usa el Python de .venv. No se escriben caches ni informes en el proyecto. Qt advierte que falta su directorio de fuentes empaquetado; no bloquea pruebas ni generación. No se instala nada.

**Seis DOCX reales en la ejecución final**, cuatro de cálculo directo y dos de modos de unidad, en directorios temporales: lectura de tablas/párrafos, carga exterior, presencia de imágenes, datos de M y dominio de deformación, coherencia del payload de flecha. No se realizó revisión visual de paginación en Word. No se repiten suite completa ni62 rutas porque producción permanece idéntica; los conteos777/2 y huellas mecánicas de §33 son evidencia histórica, no resultado de esta etapa. Los dos xfail estrictos F03 permanecen intactos y no se usan para computar el diagnóstico.

Entregables propios: este añadido §38 y tests/test_distributed_origin_diagnostic.py. La conclusión es **omisión reproducida de validación de extremos en rutas históricas; F13 abierto**, con tratamiento mínimo propuesto y una definición derecha pendiente antes de ampliar alcance. El siguiente paso de F13 es implementar ese control compartido bajo autorización, no modificar un solver ni retirar la evidencia matemática.

Revisión final de conservación: **141 huellas frente a140 iniciales**; solo cambian este plan y el test nuevo, sin eliminaciones. Los139 archivos previos restantes, incluidos todos los productivos, tests anteriores, auditorías, backups y ejecutable ajeno, conservan su hash. Estado acumulado:21 versionados modificados (todos previos) y42 sin seguimiento (41 previos y el diagnóstico nuevo). git status --short, git diff --stat, git diff --name-only y git diff --check revisados; sin errores de whitespace. Como los dos entregables propios no tienen seguimiento, se comprobó además su contenido, sintaxis Python y espacios finales directamente. No se hizo commit, push, merge ni rebase.

## 39. F13: restricción de ingreso para distribuidas con inicio negativo — 2026-11-18

### 39.1 Contrato autorizado, estado inicial y cambio mínimo

Se confirmó **main / f04813e71cc7817851c91b321874cd39fe46b1de**, con21 archivos versionados modificados y42 sin seguimiento. Las **141 huellas iniciales coinciden exactamente con el cierre de §38**. Se revisaron AGENTS.md, RTK global, skills locales RTK/Caveman, §38, sus diagnósticos, ambas tablas y las rutas de invalidación, resolución, reapertura y exportación. La alerta CodeBurn histórica se atendió manteniendo el trabajo limitado a este contrato. No se restauró ni cambió de commit.

El usuario autorizó **rechazar x_inicio=centro−longitud/2<0**, admitir igualdad a0 respecto de esta regla y conservar las reglas derechas de cada ruta. El origen no es el primer apoyo. No se modifica el contrato matemático de los solvers ni se transforma una carga inválida en otra acción.

Nuevo helper independiente de Qt: engine/constraints.py::input_dist_interval. Reutiliza dist_interval para longitud e intervalo; comprueba estrictamente start<0 antes de devolverlo. No aplica round, tolerancia de equilibrio, recorte, desplazamiento, reparto ni máximo universal. El mensaje incluye el extremo numérico, formateado únicamente después de decidir el rechazo: «La carga distribuida empieza en -1 mm, antes del origen de la viga (x=0)».

Se sustituyen exclusivamente el import y la llamada de dist_interval por input_dist_interval en:

- ui/main_window.py::UnitTab._build_loads_from_table (:47,1067).
- ui/reactions_tab.py::SemiTrailerReactionsTab._build_loads (:35,881).

Se conserva dist_interval como operación geométrica; no cambian sus consumidores matemáticos ni su import histórico en optimizer_loads. Se conservan las comprobaciones existentes de campos numéricos F09, signo del centro, longitud positiva, solapamiento y unidades. No se modifica el tratamiento de cargas puntuales o momentos.

### 39.2 Diagnóstico por fila, vigencia y documentos

Los except existentes añaden «Cargas fila N» en UnitTab y «Fila N» en cálculo directo. Este último reutiliza además _row_error para marcar la fila. Ejemplo completo en unidades: **«Cargas fila 2: La carga distribuida empieza en -1 mm, antes del origen de la viga (x=0)»**. Se conservan tipo, magnitud, centro y longitud para su edición.

Los parsers pueden devolver otras filas junto con errores, como antes; **los consumidores no resuelven esa lista parcial**. UnitTab._validate_required_inputs/_solve_for_tab y parse_inputs bloquean el caso. Cálculo directo reúne los errores antes del solver en _recompute_now. También la preparación de búsqueda usa esa validación de entradas; no se modifican candidatos, objetivos ni recorridos.

La invalidación ya existente actúa al editar: _schedule_replot_tab(reset_solution=True) retira cache/diagrama de unidades; _schedule_recompute/_invalidate_solution retira estado y resultado en cálculo directo. Las regresiones comprueban esa retirada **antes de procesar eventos**, y después dejan correr los callbacks diferidos para comprobar que no reaparece el resultado anterior. No se agregan conexiones, cachés, versiones ni esperas productivas.

DOCX conserva su captura independiente F05/F06. _export_memoria_docx valida/parsea las entradas actuales; _export_reactions_memoria_docx recalcula y valida antes del destino. Las pruebas exigen que una fila inválida no llegue al selector de archivo ni al generador, no cree un archivo y mantenga el diagnóstico de fila. Después de corregir se exporta directamente, sin Resolver ni redibujado manual, y se comprueba el documento real. No fue necesario modificar el exportador o la preparación de snapshots.

Un estudio con centro0/longitud100 se guarda y reabre mediante el formato vigente: **conserva los tres valores originales**, pero ya no publica solución. Tras corregir el centro a50, vuelve a resolver/exportar. No se cambia persistencia, no se migra ni se borra automáticamente una fila. Se prueba en cálculo directo y unidades en ambos modos. No se confunde esta invalidez geométrica con F03, F07 o el estado de cobertura longitudinal F11.

### 39.3 Evidencia independiente y regresiones

Se mantiene tests/test_distributed_origin_diagnostic.py para conservar la trazabilidad de §38. Sus expectativas de aceptación negativa se convierten explícitamente en rechazo/bloqueo; las fórmulas independientes de resultante, reacciones, V/M, sección y flecha permanecen. Dos ensayos adicionales llaman al motor directamente con acciones exteriores y conservan la evidencia matemática original: no son entradas permitidas en la aplicación.

Caso de referencia: total100 kgf en longitud100 mm, L=1200, apoyos0/1000, perfil constante definido0..1200, E=21000 kgf/mm² e I=441835181,5213332 mm⁴, sin componentes opcionales; mismas hipótesis y tolerancias de §38.

| Centro mm | Intervalo mm | Antes (§38) | Después y evidencia |
|---:|---|---|---|
| 0 | [−50,50] | Ambas tablas históricas aceptaban; R=(100,0) | Ambas rechazan fila1/extremo−50; no cálculo ni DOCX. El motor aislado conserva R=(100,0), sin recorte. |
| 49 | [−1,99] | Ambas aceptaban; R=(95,1;4,9) | Ambas rechazan fila1/extremo−1; no cálculo ni DOCX. Motor aislado conserva su resultado. |
| 50 | [0,100] | Aceptaba | Se conserva R=(95;5) kgf, equilibrio, V/M y referencia elástica; DOCX real correcto. |
| 51 | [1,101] | Aceptaba | Se conserva R=(94,9;5,1) kgf y las mismas comprobaciones. |

Cobertura de las **42 regresiones F13**:

- Cuatro centros en cálculo directo y en Semirremolque equivalente/real; los inválidos bloquean ambas operaciones, los válidos conservan las fórmulas independientes y documentos.
- Cuatro centros en los parsers de Acoplado y Bitren que comparten UnitTab.
- Una fila2 inválida junto a una fila válida bloquea el caso completo en ambas tablas. Se prueba con primer apoyo en200 mm: una distribuida [0,100] anterior al apoyo es aceptada respecto del origen; no se usa la coordenada del vínculo como límite.
- Transición válido→inválido→válido en cálculo directo/equivalente/real; edición a49,9999999 no se redondea a50. El helper también rechaza np.nextafter(50,0), representable inmediatamente anterior a50, para longitud100. La tolerancia es exactamente la comparación start<0, no un umbral ajustado.
- Reapertura de estudios inválidos en esas tres rutas, preservación de la fila y recuperación con exportación inmediata.
- Modelo EI variable: los dos centros negativos se rechazan ahora antes de la API con diagnóstico de fila;50/51 convergen. Se conserva el control derecho: centro8000, longitud100, L8000 produce [7950,8050] y la API rechaza «contenidas en [0,L]», sin resultado anterior ni fallback.
- Bitren histórico con extensión derecha respaldada por su geometría vigente: Lc12000, Rp1=Rt=10000, perno0, Rp2=1000 en13000; distribuida100 en[12450,12550]. Equilibrio independiente q_auto=18900/12000=1,575 kgf/mm, x_t=(18900*6000+100*12500+1000*13000)/10000=12765 mm; viga dibujada14835 y perfil constante0..15000. Se resuelve y exporta con flecha disponible: el extremo12550 supera Lc, pero cargas y apoyos quedan dentro de la viga. No se introdujo un límite derecho igual al carrozable ni al último apoyo.

Se generan **11 DOCX reales** dentro de las42 regresiones: dos directos válidos, dos de modos de unidad, tres recuperaciones después de reabrir, tres después de editar y uno Bitren exterior derecho. Se comprueban tablas/párrafos, intervalo y resultados; las referencias de figura/deformación de §38 permanecen para los directos válidos. Los intentos inválidos no generan documentos. La revisión es de contenido y datos, **no visual de paginación en Word**.

### 39.4 Validaciones de esta etapa

| Validación | Resultado |
|---|---|
| Archivo diagnóstico original antes del cambio | **21 aprobadas**,32,63 s: reproduce la aceptación anterior, no la corrección. |
| Regresiones F13 después del cambio | **42 aprobadas**,50,23 s; cero fallos. |
| Consumidores pertinentes | **58 aprobadas**,57,37 s; cero fallos. |
| Suite completa Qt offscreen | **887 aprobadas, 2 xfail estrictos F03, cero fallos/XPASS**,474,38 s; proceso finalizado con código0. |

Las58 incluyen test_constraints_overlap.py, test_export_state_consistency.py, test_memoria_docx.py, test_reactions_2support.py, test_deflection.py, el rechazo de acciones exteriores de test_variable_ei_api.py, reapertura completa de estudio y los cinco contratos de posiciones de test_study_storage.py enumerados en §38.6. No se amplían tolerancias ni se cambian expectativas mecánicas para obtener aprobación.

Comandos: rtk proxy python -B ejecutando pytest.main, equivalente a python -m pytest, primero tests/test_distributed_origin_diagnostic.py, después los consumidores anteriores y finalmente tests. Opciones --noconftest -p no:cacheprovider --basetemp externo -q --tb=short; suite completa añade -rxX. Se usa .venv, QT_QPA_PLATFORM=offscreen y PYTHONDONTWRITEBYTECODE=1, con tempfile/MPLCONFIGDIR externos. --noconftest evita el fixture local que fuerza .pytest_tmp dentro del proyecto; no se modifica ese fixture. No se instalan dependencias ni se escriben informes/caches en el proyecto.

### 39.5 Conservación y alcance del cierre

Archivos propios: engine/constraints.py, ui/main_window.py, ui/reactions_tab.py, tests/test_distributed_origin_diagnostic.py y este plan. Los dos widgets conservan todos sus cambios anteriores: solo se sustituyen el import y la llamada del helper, incluso preservando los finales de línea originales. No se modifican equilibrio, cargas calculadas, solvers, fórmulas, búsquedas, perfiles, exportador, materiales, persistencia ni xfail históricos F03.

**F13 cerrado exclusivamente para ingreso de distribuidas con inicio negativo:** ambas tablas y la exportación cumplen el contrato autorizado, con recuperación y conservación de resultados válidos. Permanece separada la pregunta de §38.5 sobre el extremo estructural derecho en rutas históricas. No se impone una respuesta ni un máximo universal, y no se presenta el catálogo de materiales o el resto de la auditoría como validado por estas pruebas.

Los dos xfail conservados son test_three_support_variable_ei_reactions_match_independent_reference y test_three_support_variable_ei_elastic_compatibility, en test_reliability_stage1_mechanics.py. Documentan la limitación matemática histórica F03, no errores del nuevo control. La suite actual incluye las etapas posteriores al último conteo completo de §33: no se atribuye toda la diferencia con777 a F13. El archivo propio pasa de21 diagnósticos a42 regresiones/referencias; sus resultados están incluidos en887, no se suman otra vez.

Revisión final: las141 huellas se conservan salvo los cinco archivos propios, sin altas ni eliminaciones. Los136 archivos restantes, incluidos solvers, exportador, persistencia, catálogo, auditorías, tests previos y backups, permanecen idénticos. La reconstrucción binaria de ambos widgets sustituyendo únicamente el nombre del helper recupera exactamente sus hashes iniciales; el contraste AST de constraints sin el helper nuevo reproduce el módulo anterior. El helper se importó y evaluó en un proceso sin PySide6/QApplication. Estado Git acumulado:22 versionados modificados y42 sin seguimiento; constraints es el único versionado que se añade a la lista inicial de modificados. Se revisaron status --short, diff --stat, diff --name-only y diff --check; sin errores de whitespace. Se revisó también sintaxis/contenido de los entregables sin seguimiento, que Git diff no enumera. No se hizo commit, push, merge ni rebase.

## 40. F08: diagnóstico de q equivalente positiva, nula y negativa — 2026-11-18

### 40.1 Alcance, revisión y contrato recuperado

Se confirmó **main / f04813e71cc7817851c91b321874cd39fe46b1de**, con **22 archivos versionados modificados y 42 sin seguimiento** al inicio. Las141 huellas iniciales coinciden con el cierre de §39, incluidos producción, auditorías, tests y backups. Se leyeron AGENTS.md, instrucciones RTK globales, skills RTK/Caveman, definición original F08, ejemplo JSON, README, modelo estructural y actualizaciones del plan. La alerta histórica CodeBurn se atiende manteniendo el contexto limitado a este diagnóstico. No se restaura el repositorio.

La auditoría original, docs/auditoria_2026-11-16.md:757–765, define F08 como **«q equivalente negativa admitida»**, severidad media: si las cargas conocidas superan las reacciones impuestas, q es ascendente y no se rechaza; el riesgo es interpretarla como carga útil descendente disponible. **No afirma que el equilibrio algebraico sea incorrecto.** El ejemplo ex_negative_equivalent del JSON original conserva L1000, Rp1=100@0, Rt=100, P1=300@500, q=−0,1 y x_t=1000, residuos0.

README.md:46–54 describe q como carga equivalente para cerrar equilibrio, sin limitarla a valores positivos. docs/modelo_estructural.md:25–39 declara fuerzas en kgf, rotuladas históricamente kg, y q positiva hacia abajo. No se encontró un contrato que autorice interpretar cualquier q negativa como carga útil transportable, ni una regla vigente que la prohíba. La definición física sigue pendiente; F07 decide admisibilidad de reacciones, no existencia de una acción ascendente de balance.

### 40.2 Recorrido y dictamen por ruta

Todas las rutas citadas están bajo src/semi_beam/:

| Ruta | Contrato y consumidores vigentes | Dictamen y evidencia |
|---|---|---|
| engine/equilibrium.py::solve_equilibrium (:97–145,157–195) | Suma acciones conocidas y reacciones prescritas; obtiene q por fuerzas y x_t por momentos. q usa convención descendente positiva; no exige q>=0. Agrega la distribuida incluso si q=0. | C/E: coincide con las tres referencias. q<0 no es por sí misma un error numérico. La nota del motor dice «usuario: down+». |
| Tramo de la incógnita (:115–129) | Interseca el tramo solicitado de unknown_uniform con [0,L], y avisa si lo recorta. En UnitTab se solicita [0,L_carrozable] (:2537); no se cambia por la posición del primer apoyo. | C/E: en los casos de §40.3 utiliza exactamente [0,1000], sin recorte. No se generaliza esta regla a las distribuidas manuales ni al extremo derecho pendiente de F13. |
| Acoplado/Semirremolque/Bitren, equivalente | Comparten UnitTab y FBDApp._solve_for_tab (:2496–2688); usan solve_equilibrium y transportan solved_dist_loads al cache, diagrama y DCL. La exportación independiente usa la misma rama (:3208–3232). | C: alcance compartido en las tres unidades. E: recorrido completo en Semirremolque, los tres signos, sin bloqueos. No se ejecutaron todas las combinaciones de ejes. |
| Equivalente con levante | _solve_final_equilibrium_with_axis_lift (:1810–1857) conserva q y sus distribuidas, añade la carga de levante y recalcula reacciones. Sin levante retorna base_result. | C: no añade una regla de admisibilidad de q. No se modifica ni se vuelve a validar el modelo de levante en esta etapa. |
| Normalización, V/M y deformación | labels.py:65–74 convierte w_up=−q; normalize.py:42–63 conserva valor y tramo, incluido cero; diagrams.py:49–94 integra w_up. _compute_deflection_result (:2144–2188) toma M del diagrama, sin reconvertir q a positiva. | E: fuerzas, momentos y V/M conservados con referencia independiente. C: flecha consume ese M; no se atribuye ni se prueba un error numérico de flecha en F08. Se conserva la restricción histórica F03. |
| UI equivalente | main_window.py:2623–2627 muestra «q calculada»; solo el modo real incorpora res.notes. La nota «down+» de solve_equilibrium no llega al resumen equivalente. | E: cifra y signo correctos, sentido no explícito en texto. «Chequeo equilibrio ... OK» es correcto como equilibrio, no acredita una carga útil física. |
| DCL de pantalla y DOCX | renderer_fbd.py:327–366 dibuja hacia abajo si w_up<0; en cualquier otro caso dibuja hacia arriba. :450–457 imprime q con su signo. Ambos consumidores reutilizan el renderer. | E: sentidos correctos para ±0,1. **q=0 recibe flechas ascendentes**, una representación de acción nula incorrecta; no se convierte en fuerza no nula en V/M. |
| DOCX equivalente | main_window.py:3330–3370 distingue reacciones impuestas y q calculada; memoria_calculo_docx.py:349–367 publica la tabla. El esquema de estabilidad :3304–3317 repite q. | E: q firmada correcta, sin texto que explique hacia arriba/abajo ni aprobación específica de q. Se exporta el caso negativo. No se encontró una afirmación activa literal «q negativa es carga útil descendente»; el riesgo confirmado es ambigüedad/ausencia de contrato. |
| Cargas reales | _solve_real_loads_equilibrium (:2076–2124) calcula reacciones mediante búsqueda; q_user_kg_per_mm=0 es un campo de compatibilidad del resultado, **no una distribuida generada**. solved_dist_loads contiene solamente las manuales. | C/E: UI dice «no aplicada», DOCX usa None. No pertenece al mismo origen físico que q faltante; no reproducir F08 usando ese cero. |
| Cálculo y verificación | reactions_tab construye cargas ingresadas y usa solvers de reacciones; no llama solve_equilibrium. DOCX directo entrega q_user_kgmm=None (main_window.py:3030–3041). | C: no genera q equivalente; una distribuida manual firmada no es este hallazgo. No se impone una prohibición nueva a cargas manuales. |

Se excluyen main_window copy.py y el generador PDF legado: la búsqueda de consumidores activos de solve_equilibrium y las acciones UI inspeccionadas conducen a main_window.py y DOCX. No se confunde la nota histórica PDF «down+» con información efectivamente recibida en el DOCX actual.

### 40.3 Referencia independiente y reproducción por la entrada normal

Unidades: mm, kgf y kgf·mm. Signo global: fuerzas ascendentes y momentos antihorarios positivos. q es descendente positiva; su resultante ascendente firmada es F_q=−qL, aplicada en x=L/2.

Para L=1000, Rp1=Rt=100, perno en0 y P descendente en500:

\[
100+100-P-1000q=0,\quad
100x_t-500P-500(1000q)=0,
\qquad q=\frac{200-P}{1000},\quad x_t=1000.
\]

Los esperados no llaman al motor. Entre discontinuidades se contrasta además el corte izquierdo:

\[
V(x)=100-qx-PH(x-500),\qquad
M(x)=100x-\frac{qx^2}{2}-P\max(x-500,0),\quad 0<x<1000.
\]

Se prueban x=125,250,499,501,750,875, ambos momentos extremos nulos y residuos de equilibrio. Tolerancias de comparación: 10⁻¹² kgf/mm para q, 10⁻⁹ mm para x_t, 10⁻¹⁰ kgf y 10⁻⁷ kgf·mm para fuerza/momento: son presupuestos de punto flotante muy inferiores a las escalas100 kgf/100000 kgf·mm, no reglas nuevas de aceptación física.

| P kgf | Referencia q kgf/mm | Resultante de q y M0 (signo ascendente/antihorario) | Motor: q; x_t; residuos Fy/M0 | UI exacta | DOCX: valor de «Carga distribuida equivalente automática q» | Sentido del DCL en ambos |
|---:|---:|---|---|---|---|---|
| 100 | +0,1 | −100 kgf en500; −50000 kgf·mm | 0,1;1000;0/0 | `q calculada = 0.1 kg/mm (en [0, L_carrozable])` | `0,1 kg/mm (calculada)` | Hacia abajo, correcto |
| 200 | 0 | 0;0 | 0;1000;0/0 | `q calculada = 0 kg/mm (en [0, L_carrozable])` | `0 kg/mm (calculada)` | Hacia arriba pese a ser nula |
| 300 | −0,1 | +100 kgf en500; +50000 kgf·mm | −0,1;1000;0/0 | `q calculada = -0.1 kg/mm (en [0, L_carrozable])` | `-0,1 kg/mm (calculada)` | Hacia arriba, correcto para la acción firmada |

La UI admite **el mismo ejemplo**, sin cambiar geometría: Semirremolque→Escalado→«2 ejes — Rt 15800» (configuración0), reemplazando los valores editables Rp1/Rt por100; L_carrozable1000, perno0, sin direccional, Rp2 ni levante. Tabla: Puntual, magnitud100/200/300 kg, posición500 mm. Resultado: dos vínculos0/1000 y viga1000. Perfil completo en0/1000, altura de alma450 mm, alas1/2 in, alma1/4 in, material F24 y FS requerido2,9 mediante el fixture vigente. Es un ejemplo mecánico de prueba admitido por la UI, no un diseño de vehículo real ni una acreditación nueva del material F10.

En los tres signos el resumen contiene **«Chequeo equilibrio (tol 2%): OK»**; los residuos medidos son cero, no solo menores al2%. En equivalente también aparece, correctamente respecto de capacidades independientes ausentes, **«Admisibilidad de apoyos: NO ACREDITADO: solución o información insuficiente»**. Rp1/Rt figuran como reacciones impuestas, no máximos que el test inventa para acreditarlas.

Los tres DOCX contienen **«Flexión longitudinal: Cumple longitudinalmente»** y **«Estabilidad longitudinal: no evaluada (esquema)»**, además de la no acreditación de apoyos. En el caso negativo se registran las conclusiones locales exactas **«Conclusión: la sección 1 CUMPLE la verificación a flexión respecto del FS mínimo exigido de 2,9.»** (análoga sección2), **«Conclusión parcial por cortante: la sección 1 CUMPLE en la zona de alma.»** y **«Conclusión parcial por flecha: la viga CUMPLE el criterio adoptado de deformación.»** Estas comprobaciones son condicionales al sistema de acciones usado, incluida q ascendente; no prueban que esa acción exista físicamente. No se reabre F11 por presentar su resultado resistente acotado, ni se altera F07.

### 40.4 Control de Cargas reales y origen de una distribuida manual

Se repite la misma geometría e ingreso de P cambiando solamente el modo; ahora100/100 son máximos, no prescripciones. La búsqueda selecciona x_t=1000 en los tres casos. Referencia independiente: Rt=P·500/x_t y Rp1=P−Rt. El mínimo de max(Rp1,Rt)/100 está en el reparto igual, posición1000 incluida en la grilla vigente500..4000 con paso50.

| P kgf | Reacciones esperadas y observadas Rp1/Rt | q automática | Diagnóstico observado |
|---:|---|---|---|
| 100 | 50/50 | Ausente | Equilibrio cierra; reacciones ascendentes dentro de máximos |
| 200 | 100/100 | Ausente | Equilibrio cierra; reacciones en los máximos |
| 300 | 150/150 | Ausente | 0/71 posiciones admisibles; todas sobrecargadas. Se conserva candidato diagnóstico. |

En los tres: UI **«q equivalente automática = no aplicada»** y DOCX **«No aplicada en este modo; las distribuidas manuales se detallan como cargas»**. Para P300, pantalla y documento dicen **«Admisibilidad de apoyos: NO ADMISIBLE: máximo admisible excedido»**; UI añade **«ATENCION: no se encontro posicion admisible; se conserva un candidato diagnóstico no admisible o no acreditado segun el criterio de menor uso maximo.»** No se bloquea la exportación diagnóstica; no se agrega una q negativa para disimular la sobrecarga. La imposibilidad se demuestra también por P300>100+100.

Control adicional real, sin P: distribuida manual de **magnitud total100 kgf**, centro500, longitud1000. El parser obtiene q1=100/1000=+0,1 kgf/mm, no por diferencia de reacciones. Resultados esperados y observados: Rp1=Rt=50, V=50−0,1x, M=50x−0,05x². DOCX conserva simultáneamente la ausencia de q automática y la fila **«q1 | q: x0=0 mm; L=1000 mm; q=0.1 kg/mm»**. El prefijo q en una carga manual no demuestra un origen equivalente. Se conserva la diferencia cero calculado/ausencia de cálculo.

### 40.5 Causas, propuesta mínima y decisión pendiente

**Demostrado:** no se reprodujo discrepancia numérica de q, x_t, residuos o V/M en los casos pedidos. Sí se reproduce la aceptación sin diagnóstico físico específico de q negativa; el convenio del motor se pierde en la preparación del resumen equivalente, y el DOCX se limita a «calculada». La cifra firmada es correcta, pero requiere conocimiento externo para interpretar el sentido. Además, el `else` de renderer_fbd.py:351 incluye w_up=0: produce flechas ascendentes aun cuando la resultante es exactamente nula. Esta última es una representación incorrecta comprobada por instrumentación del renderer real de pantalla y exportación, no una hipótesis deducida de un hash de imagen.

**Pregunta concreta para Oficina Técnica, sin respuesta asumida:** «En el modo Carga distribuida equivalente, ¿q debe representar exclusivamente carga adicional descendente disponible, de modo que q<0 identifique un caso no realizable bajo esa hipótesis; o se permite una acción ascendente de balance, que deberá estar físicamente identificada para usar sus resultados?»

La respuesta cambia la regla de uso y eventual habilitación de conclusiones/exportación válida, no las ecuaciones. En la primera alternativa se conservaría q negativa como diagnóstico de incompatibilidad de las prescripciones con las cargas conocidas; no como carga disponible ni mediante recorte a0. En la segunda se conservaría la solución firmada con advertencia/identificación de la acción ascendente. No se introduce ahora un campo nuevo, cambio de persistencia o migración, ni se presume que una reacción positiva F07 respalde esa acción.

**Estrategia mínima recomendada para una etapa autorizada:** conservar solve_equilibrium y separar cálculo de interpretación/uso. Compartir una descripción pequeña y sin Qt del resultado q: intensidad firmada, intervalo, resultante y sentido («descendente», «sin carga adicional» o «ascendente de balance; no equivale a carga útil descendente disponible»). Consumirla en el resumen equivalente y la preparación del DOCX, manteniendo «no aplicada» para cargas reales y las distribuidas manuales por separado. Hacer explícita la condicionalidad de los resultados con q negativa; resolver la habilitación final según la respuesta anterior. Corregir separadamente el dibujo de la acción exactamente nula, sin modificar su valor ni introducir una tolerancia mecánica.

Archivos previsiblemente afectados después: ui/main_window.py (preparación de contexto/textos), services/memoria_calculo_docx.py (presentación compartida), un helper pequeño en services si no hay uno adecuado y view/renderer_fbd.py (representación nula). No se necesitan cambios en solvers, F07, cargas manuales, materiales, búsqueda longitudinal ni persistencia para el tratamiento descriptivo. La eventual restricción de uso deberá diseñarse con contrato confirmado; no se implementa aquí.

Criterios para esa implementación: conservar los tres oráculos mecánicos; explicar signo/unidades/resultante sin clasificar una carga ascendente como carga útil; q=0 no dibujada como acción; diferenciar None de0; mismo contexto en UI y DOCX, incluso después de editar; conservar cargas manuales y controles F07; actualizar las expectativas de presentación de estos diagnósticos con explicación explícita. No elegir tolerancias para convertir q negativa pequeña en cero. La geometría derecha F13 queda fuera de esta decisión.

### 40.6 Validaciones, conservación y estado

Se agrega únicamente **tests/test_equivalent_load_sign_diagnostic.py** y se actualiza este plan (cabecera, fila F08 del inventario y §40). Sus10 pruebas son diagnósticas: tres del motor con oráculos independientes, seis UI/DOCX (tres P por dos modos) y una distribuida manual real. Se generan **siete DOCX reales temporales** por ejecución final; se inspeccionan tablas, párrafos, figuras presentes y los datos/sentidos utilizados por renderizadores. No se hizo revisión visual de paginación en Word.

| Validación ejecutada | Resultado |
|---|---|
| Diagnósticos finales F08 | **10 aprobadas**,20,43 s; sin fallos. |
| Consumidores existentes focalizados | **53 aprobadas**,58,31 s; sin fallos. |
| Suite completa y62 rutas | No repetidas: producción y fixtures existentes intactos, sin causa para repetirlas.887 aprobadas/2 xfail de §39 es evidencia histórica, no resultado de esta ejecución. |

Las53 corresponden a test_point_moment_consistency.py, test_export_state_consistency.py, test_memoria_docx.py y cuatro tests de test_study_storage.py: test_real_load_mode_uses_table_loads_without_equivalent_q, test_real_load_mode_does_not_call_equivalent_geometry_solver, test_equivalent_load_mode_reports_prescriptions_without_certifying_capacity y test_bitren_real_load_mode_keeps_rp2. Se reutiliza así evidencia de las rutas existentes sin duplicar su cobertura. Ningún xfail se modifica o ejecuta en estas selecciones; no hubo XPASS.

Comandos: `.venv` en PATH; `QT_QPA_PLATFORM=offscreen`, `PYTHONDONTWRITEBYTECODE=1`; `rtk proxy python -B -` ejecutando `pytest.main`, equivalente a `python -m pytest`, con `--noconftest -p no:cacheprovider --basetemp <temporal externo> -q --tb=short` (diagnóstico añade `-s`). tempfile y MPLCONFIGDIR externos evitan el fixture que fuerza .pytest_tmp en el repositorio, como en §39. Primer borrador:7 aprobadas/2 fallos por haber esperado punto decimal en DOCX; se contrastó _fmt_num (:104–114), se corrigió exclusivamente el esperado literal a coma y se añadieron los controles finales. No fue fallo numérico productivo ni se ajustó una tolerancia. Qt advirtió ausencia de su directorio de fuentes; no impidió ejecución ni documentos y no se instaló nada.

**F08 sigue abierto**, con defecto descriptivo/representación nula confirmado y decisión de uso físico pendiente; un test que reproduce la omisión no acredita su corrección. No se cierra la auditoría: inventario §36.2 conserva F02/F08/F10/F12/F14/F16 abiertos, F03 mitigado y los nueve cierres acotados. No se altera ningún otro alcance ni las preguntas de materiales/F13.

Revisión final:142 archivos frente a141 iniciales; solo cambia este plan y se agrega el diagnóstico. Los140 archivos previos restantes conservan exactamente sus hashes, incluidos todos los archivos productivos, tests anteriores, auditorías y backups. Estado acumulado22 versionados modificados/43 sin seguimiento. `rtk git status --short`, `rtk git diff --stat`, `rtk git diff --name-only` y `rtk git diff --check` revisados; sin errores de whitespace. Como los dos entregables propios no están seguidos, se comprobaron además sintaxis AST del test y whitespace de ambos archivos. No se hizo commit, push, merge ni rebase.

## 41. F08: explicación compartida de q y omisión de flechas nulas — 2026-11-18

### 41.1 Alcance autorizado y conservación inicial

Se confirmó **main / f04813e71cc7817851c91b321874cd39fe46b1de**, con22 versionados modificados/43 sin seguimiento. Las142 huellas iniciales coinciden exactamente con §40. Se revisaron AGENTS.md, RTK global, skills RTK/Caveman, alerta histórica CodeBurn, §40, sus10 diagnósticos y los consumidores de q y del renderer compartido. El contexto de trabajo se limitó a presentación, transporte del tramo, flechas y pruebas. No se restauraron archivos ni se cambió de commit.

El usuario autorizó exclusivamente explicar q y su resultante/sentido, omitir las flechas de la automática nula y conservar cargas reales/manuales. **No autorizó decidir la admisibilidad física de q<0; no se bloquea cálculo ni exportación.** §40 se conserva como registro del diagnóstico, incluidos textos y resultados anteriores.

### 41.2 Causa y cambio mínimo

El resumen equivalente preparaba un texto propio sin incorporar el convenio del motor; DOCX solo decía «calculada». El renderer usaba `else` para cero y signo ascendente. Se corrigen esas presentaciones sin tocar la solución:

| Archivo propio bajo src/semi_beam/ | Responsabilidad y cambio |
|---|---|
| services/equivalent_load_description.py, nuevo | describe_equivalent_load recibe q numérica o None, intervalo efectivo y formateador. Devuelve una explicación común; no lee widgets, no calcula equilibrio ni decide admisibilidad. |
| ui/main_window.py | SessionCache incorpora equivalent_q como contexto derivado de presentación. En equivalente procede de la distribuida que solve_equilibrium agrega al final de solved_dist_loads; el levante conserva esa lista. En reales y entradas es None. El resumen usa el helper y la exportación captura el mismo dato de su solución independiente vigente. |
| services/memoria_calculo_docx.py | MemoriaResultados incorpora q_span_mm opcional al final, sin afectar llamadas anteriores. La tabla de q usa el mismo helper con _fmt_num. Este objeto es de exportación, no del formato .sbeam. |
| view/renderer_fbd.py | Nuevo argumento opcional equivalent_load_label, alimentado explícitamente desde el cache resuelto en pantalla y snapshot DOCX. Solo si coincide la etiqueta y w_up==0 se omiten esas flechas. No cambia el valor, normalización, rectángulo, etiqueta, cotas ni las otras cargas. |

La identificación de la equivalente proviene de la rama resuelta, **no de ver una q=0 o del nombre de una carga manual**. Las tablas activas nombran sus distribuidas q1/q2/…; la q automática agregada por el solver tiene su etiqueta propia. El renderer sin identificación explícita conserva el comportamiento anterior, incluso si una entrada manual se denomina q. Cálculo directo no recibe esa identificación. No se introduce un estado persistido, conexiones de señales, cálculo adicional o caché numérico alternativo.

El intervalo se toma del objeto resuelto: `[x0_mm, x0_mm+Lq_mm]`. No se sustituye por largo carrozable, largo de viga o distancia entre apoyos. El dato viaja hasta ambos constructores DOCX (con y sin deformación disponible). Si un consumidor antiguo del generador aporta q pero no el tramo nuevo, el documento indica **«Resultante no disponible: falta el tramo efectivo de aplicación.»** en lugar de inventar una longitud; las rutas UI actuales sí lo aportan.

### 41.3 Textos y estados

Para el caso L1000, Rp1=Rt=100, P@500 de §40, la fila DOCX «Carga distribuida equivalente automática q» y el resumen UI comparten estas explicaciones. UI conserva punto decimal; DOCX conserva coma decimal. Las nuevas explicaciones usan kgf/mm y kgf, coherentes con el modelo, sin cambiar unidades numéricas. Las etiquetas gráficas históricas kg/mm permanecen.

| P kgf | Explicación DOCX; UI equivalente con punto decimal | Flechas de q |
|---:|---|---|
| 100 | «q = 0,1 kgf/mm. El equilibrio requiere 100 kgf hacia abajo en el tramo [0, 1000] mm.» | Descendentes |
| 200 | «q = 0 kgf/mm. No se requiere carga distribuida adicional. Resultante: 0 kgf.» | Ninguna; permanecen intervalo y etiqueta q=0 |
| 300 | «q = -0,1 kgf/mm. El equilibrio requiere 100 kgf hacia arriba en el tramo [0, 1000] mm. Es una acción ascendente de balance; no representa carga útil descendente disponible ni acredita admisibilidad física.» | Ascendentes |

Se conserva el prefijo UI «Carga distribuida equivalente (q calculada):». Para Cargas reales permanece «q equivalente automática = no aplicada» y DOCX «No aplicada en este modo; las distribuidas manuales se detallan como cargas». None es ausencia de generación automática;0 es un resultado calculado nulo. Las distribuidas manuales, sus magnitudes totales y densidades no se reinterpretan.

El estado se obtiene del número original: comparación exacta q==0 / signo de q, sin umbral nuevo. Para magnitudes no nulas que el formato habitual de seis decimales reduciría visualmente a0, el helper amplía únicamente los decimales necesarios de esa cifra, conservando el separador del consumidor. No redondea antes de calcular la resultante, no cambia valores usados en V/M ni transforma una q pequeña en nula. El dibujante también compara el número original; ±10⁻¹⁰ conserva flechas y sentido. No se altera la política de entrada manual sobre notación científica.

### 41.4 Regresiones y referencias independientes

Se conserva tests/test_equivalent_load_sign_diagnostic.py para trazabilidad, convirtiendo expresamente los antiguos esperados de presentación y flechas nulas. Los oráculos de fuerzas/momentos/V/M de §40 no cambian ni se amplían tolerancias:

- P100/200/300 conserva q=+0,1/0/−0,1 kgf/mm, x_t=1000 mm, Rp1=Rt=100 y residuos cero. Se mantienen los seis cortes interiores y condiciones de borde de M. Cargas reales conserva R=P/2, ausencia de q automática y diagnóstico F07 de sobrecarga para P300.
- Se instrumenta _draw_arrow sin reemplazar su dibujo: signos y ausencia se verifican tanto en la figura de pantalla como en la generada para DOCX. Las pruebas inspeccionan también el texto y la carga numérica entregada al renderer, no solo imágenes/hash.
- La nula omite únicamente sus flechas; un control explícito comprueba que la carga puntual sigue dibujándose y que el rectángulo de intervalo y la etiqueta siguen presentes. Se separan las flechas de cota de las de cargas.
- Diez controles del renderer compartido cruzan ±0,1,0,±10⁻¹⁰ con contexto manual/equivalente. La manual conserva el comportamiento previo; no se usa una comparación de magnitud para determinar el modo.
- Ocho controles de formato cruzan ±10⁻¹⁰ y ±0 con los formateadores UI/DOCX; clasifican antes del redondeo, conservan el signo no nulo y diferencian ausencia de resultante de dirección.
- Dos controles de intervalo usan el solver sin modificarlo: tramo solicitado[-100,400] en viga1000, tramo efectivo[0,400], P100 y prescripciones100/100. Referencia independiente: resultante adicional100 kgf, q=100/400=0,25. La descripción informa100, no los250 kgf que resultarían de multiplicar por el largo de viga. Se verifica también el diagnóstico del consumidor legado sin tramo.
- La transición por señales equivalente negativa→Cargas reales→equivalente nula invalida el cache y exporta inmediatamente sin Resolver manualmente. No reaparece la explicación anterior; la resolución posterior publica el contexto vigente. No se cambia cuándo se invalida o recalcula.

Las31 regresiones propias incluyen **nueve DOCX reales temporales**: seis para los tres signos/modos, uno para la distribuida manual real y dos para cambios de modo con exportación inmediata. Se comprueba contenido, figuras y entradas del renderer; no se realizó revisión visual de paginación en Word. El helper se importó y ejecutó además en un proceso sin PySide6/QApplication.

### 41.5 Estado y límites

**Corregido el alcance descriptivo y gráfico de F08; F08 sigue abierto en admisibilidad física de q<0.** Permanece la pregunta de §40.5 para Oficina Técnica: acción ascendente de balance físicamente identificada frente a carga adicional exclusivamente descendente. Ninguna alternativa se adopta silenciosamente. Los resultados de flexión/flecha son condicionales a las acciones resueltas; la nueva explicación no constituye una aprobación física del vehículo.

No se modifican solver, signos, tolerancias, búsquedas, F07, F11, F15, restricciones F03/F13, persistencia, materiales o dependencias. Se conservan los dos xfail históricos. Inventario sin nuevos cierres globales: nueve cierres acotados, F03 mitigado y seis abiertos. No se hace commit, push, merge ni rebase.

### 41.6 Validaciones ejecutadas y revisión final

| Validación | Resultado |
|---|---|
| Diagnósticos §40 antes de editar producción | **10 aprobadas**,20,79 s. Reproducen la omisión anterior; no acreditan la corrección. |
| Regresiones F08 finales | **31 aprobadas**,33,73 s. Cero fallos. |
| Consumidores compartidos y mecánica de referencia | **140 aprobadas**,183,95 s. Cero fallos. |
| Helper sin Qt | Importación/ejecución en proceso independiente; ningún módulo PySide6 cargado. |
| Sintaxis y whitespace | AST de los cinco Python propios y comprobación de entregables sin seguimiento correctos; git diff --check sin errores. |

Los140 comprenden test_point_moment_consistency.py, test_export_state_consistency.py, test_memoria_docx.py, test_main_canvas_partial_invalidation.py, test_main_canvas_invalidation.py, test_variable_ei_ui.py, test_distributed_origin_diagnostic.py y test_deflection_scope_ui.py; además los cuatro tests de test_study_storage.py enumerados en §40.6. Cubren el renderer en cálculo directo/histórico/EI variable, redibujado, actualización parcial, DOCX independientes del canvas, restricciones de flecha y cargas reales/manuales. **Total final de estas dos selecciones:171 aprobadas, cero fallos/XPASS; no incluyen los xfail F03**, que permanecen intactos. No se repitió indiscriminadamente la suite completa ni las62 rutas: las ecuaciones/solvers no cambiaron y se amplió la selección por los consumidores efectivamente compartidos.887/2 de §39 sigue siendo un conteo histórico, no el de esta ejecución.

Comandos: `.venv` en PATH, `QT_QPA_PLATFORM=offscreen`, `PYTHONDONTWRITEBYTECODE=1`; `rtk proxy python -B -` con `pytest.main`, equivalente a `python -m pytest`, opciones `--noconftest -p no:cacheprovider --basetemp <temporal externo> -q --tb=short`. Se mantuvieron tempfile/MPLCONFIGDIR externos y el mecanismo de §39–40 para no escribir caches del proyecto. Qt mantuvo su advertencia de directorio de fuentes, sin impedir los tests o DOCX; no se instaló nada.

Primer ensayo de las regresiones ampliadas:21 aprobadas y10 fallos en una aserción nueva que contaba todos los patches de Matplotlib como si fueran el único rectángulo de carga. Se inspeccionó el renderer: también agrega FancyArrowPatch para cotas. Se corrigió la prueba para identificar Rectangle y verificar su origen/ancho; las comprobaciones de flechas, valores mecánicos y tolerancias no cambiaron. No hubo un fallo productivo ocultado por ajustar esperados numéricos.

Archivos propios: los cuatro de producción enumerados en §41.2, tests/test_equivalent_load_sign_diagnostic.py y este plan. Estado final acumulado:23 versionados modificados/44 sin seguimiento. **143 archivos frente a142 iniciales: cinco previos modificados exclusivamente para esta etapa y un helper nuevo; los137 restantes conservan sus hashes**, incluidos engine/, domain/, sections/, persistencia, catálogo, auditorías, xfail y backups. No hay eliminaciones. Se revisaron `rtk git status --short`, `rtk git diff --stat`, `rtk git diff --name-only` y `rtk git diff --check`. El diff acumulado contiene trabajos anteriores; no se atribuye a F08. No se hizo commit, push, merge ni rebase.

## 42. F02: búsqueda real vigente y corrección del README — 2026-11-18

### 42.1 Alcance, estado y evidencia recuperada

Rama **main**, HEAD **f04813e71cc7817851c91b321874cd39fe46b1de**, sin restaurar ni cambiar de commit. Estado inicial: **23 archivos versionados modificados y 44 sin seguimiento**. Los 143 archivos registrados por hash coinciden con el cierre de §41; no se confunde ese árbol local con el commit publicado. Se preservan AGENTS.md, correcciones acumuladas, auditorías, ejecutable y backup ajenos. Se leen AGENTS.md, RTK global, skills locales RTK/Caveman y la alerta histórica de CodeBurn; no se cambia configuración.

Definición original: auditoria_2026-11-16.md:697–705, **F02, severidad media, README describe una ruta real histórica**. Los ejemplos ex_real_search/ex_real_over están en las líneas 600–601. README.md:75 todavía afirmaba «No hay todavia un optimizador automatico nuevo de posicion admisible de tandem para este modo». La discrepancia sigue presente antes de esta edición y **es documental en los recorridos comprobados**, no una regresión demostrada del cálculo. Las citas históricas se conservan.

### 42.2 Ruta activa y contrato comprobado (C/E)

Referencias siguientes relativas a src/semi_beam/; producción no cambia en esta etapa:

1. ui/main_window.py:1437 conecta el botón `Resolver equilibrio` de Acoplado, Semirremolque y Bitren con `_solve_for_tab`. La rama real, :2555–2560, llama `_solve_real_loads_equilibrium` (:2079–2127), que siempre llama `_search_real_load_tandem_position` (:2030–2077). El snapshot DOCX usa la misma entrada real en :3210.
2. `_real_load_search_range` (:1926–1935) usa paso 50 mm, inferior `max(Lc/2, x_k+50)` y, si existe direccional, también `x_k+offset+50`; superior `max(inferior, Lc+3000)`. `_iter_real_load_xt_candidates` (:1937–1945) recorre en orden creciente y añade el extremo superior si no cae en la malla. No se deduce el rango del máximo admisible ni se trata de una optimización continua.
3. `_evaluate_real_load_candidate` (:1971–2028) calcula reacciones por equilibrio a cada geometría. Usa dos apoyos o el procedimiento histórico de tres según direccional/levante; mantiene Rp2 como carga. F07 evalúa sentido y máximos por vínculo, además del porcentaje `100*abs(R)/C` para capacidades positivas. Capacidad cero/ausente no acredita cumplimiento; no es un máximo físico ilimitado.
4. La búsqueda descarta evaluaciones que generan excepción; si no queda ninguna calculable, informa error. Si hay admisibles, selecciona entre ellas el menor porcentaje máximo de uso. Si no las hay, selecciona entre los candidatos calculados y **lo identifica como diagnóstico no admisible o no acreditado**. En ambos grupos desempata por distancia al centro del intervalo; una igualdad completa conserva el primero del recorrido creciente (:2062–2064). Los conteos corresponden a candidatos calculados, no a todas las combinaciones posibles.
5. `_solve_real_loads_equilibrium_legacy_unused` (:1864–1924) conserva la ruta anterior con posición tomada de otra solución, pero no tiene llamadas vigentes. El test nuevo hace fallar cualquier intento de usarla o de ejecutar `solve_equilibrium` equivalente desde el botón real.
6. F15 corresponde a **otra búsqueda**, engine/optimizer_loads.py::search_configuration, llamada desde ui/reactions_tab.py:191. No se atribuye su seguimiento local de candidatos al barrido de UnitTab. Se conservan ambas implementaciones; esta revisión contrasta la selección real después de F07/F15 sin modificarlas.

Los máximos no imponen las reacciones a geometría fija; sí pueden cambiar la posición seleccionada y, por esa vía, las reacciones publicadas. No se altera la interpretación de prescripciones del modo equivalente.

### 42.3 Referencia independiente y reproducción desde el botón (E)

Configuración: Semirremolque Escalado, primera configuración sin direccional, modo Cargas reales, Lc=12000 mm, Rp1 en x=0; P1=6000 kgf descendentes en x=3000 y P2=4000 kgf descendentes en x=7000; sin distribuidas, pares ni levante. Perfil de estaciones 0/12000 mm y altura de alma 450 mm del fixture existente; no interviene en este equilibrio isostático. Intervalo efectivo de búsqueda [6000,15000] mm, paso 50: **181 posiciones**.

Con reacciones ascendentes positivas, el equilibrio manual da:

\[
R_A+R_B=10000\ \mathrm{kgf},\qquad
R_B x_t=6000(3000)+4000(7000)=46\,000\,000\ \mathrm{kgf\,mm}.
\]

Por tanto, `RB=46000000/xt`, `RA=10000−RB`. A **xt=8000 mm**, RA=4250 y RB=5750 kgf, independientemente de los máximos; se reutiliza también la prueba existente de esa geometría. El test nuevo calcula estas referencias para cada posición efectivamente evaluada y aplica independientemente la selección sobre esos resultados.

| Ejemplo / máximos Rp1–Rt (kgf) | x_t elegido (mm) | RA (kgf) | RB (kgf) | Uso máximo | Admisibles / evaluadas | Interpretación actual |
|---|---:|---:|---:|---:|---:|---|
| ex_real_search / 7000–6000 | 9950 | 5376,884422 | 4623,115578 | 77,051926 % | 147/181 | Admisible respecto de los controles F07 |
| ex_real_over / 1000–1000 | 9200 | 5000 | 5000 | 500 % | 0/181 | Diagnóstico no admisible: ambos máximos excedidos |

Coinciden con los ejemplos originales; F07 no cambia su selección porque las reacciones son ascendentes en todo este intervalo. En el primer caso la igualdad continua de usos está en x≈9966,666667 mm, que **no es un nodo**: no se afirma optimalidad continua. En el segundo, RA+RB=10000 supera la suma de máximos 2000, por lo que ninguna posición puede cumplir; x=9200 iguala los usos, pero sigue sobrecargada.

La regresión atraviesa la conexión `clicked`, registra una llamada al solver activo, una al barrido y 181 evaluaciones por caso, y comprueba reacción, puntuación, factibilidad, residuos y cache publicado. Tolerancias absolutas: 1e-8 kgf en fuerzas, 1e-5 kgf·mm en momentos (escalas 1e4/4,6e7); 1e-10 puntos porcentuales en uso. Son tolerancias de comprobación aritmética, no nuevos límites físicos. No se generan esperados mediante el selector ni el solver auditados.

### 42.4 Corrección documental y cobertura añadida

README.md:75–79 reemplaza exclusivamente la negación del barrido por tres párrafos: rango/paso y papel de máximos; selección/desempates/alcance discreto; candidato diagnóstico o ausencia de candidatos calculables. Frase central: **«Si ninguna posicion es admisible, se muestra expresamente esa ausencia y se conserva un candidato diagnostico no admisible o no acreditado»**. Las reacciones/diagramas de ese candidato no se describen como aprobación. El apartado mantiene que no se genera q automática y que Rp2 conserva su participación como carga.

Se agrega únicamente tests/test_real_load_search_documentation.py (dos casos parametrizados). Los tests previos ya verificaban geometría fija y búsqueda directa, pero no los dos ejemplos exactos desde el botón ni el bloqueo explícito de la ruta legacy. No se cambian tests anteriores, expectativas mecánicas o xfail. No se modifica producción, persistencia ni dependencias.

### 42.5 Validaciones ejecutadas y límites

| Ejecución | Resultado |
|---|---|
| Nueva regresión inicial, dos ejemplos desde UI | **2 aprobadas**, 4,78 s |
| Selección final, incluidos residuos del motor | **22 aprobadas**, 20,28 s; cero fallos, xfail o XPASS |

Selección final: nuevo archivo (2); ocho tests de test_study_storage.py: `test_real_load_mode_uses_table_loads_without_equivalent_q`, `test_real_load_mode_does_not_call_equivalent_geometry_solver`, `test_real_load_manual_fixed_tandem_candidate_matches_two_support_equilibrium`, `test_real_load_tandem_search_finds_admissible_position_by_documented_criterion`, `test_real_load_search_range_is_lc_half_to_lc_plus_3000_for_all_unit_tabs`, `test_real_load_tandem_search_reports_no_admissible_position`, `test_bitren_real_load_search_allows_tandem_before_rp2_and_keeps_rp2`, `test_real_load_reaction_fields_explain_limit_semantics_without_breaking_equivalent_mode`; test_reaction_admissibility_diagnostic.py (11); y test_reaction_admissibility_ui.py::test_real_search_without_configured_limits_is_not_accredited (1).

Comando: `.venv` en PATH, `QT_QPA_PLATFORM=offscreen`, `PYTHONDONTWRITEBYTECODE=1`; `rtk proxy python -B -` con `pytest.main` (equivalente al módulo pytest) y `--noconftest -p no:cacheprovider --basetemp <temporal externo> -q --tb=short`, seleccionando los archivos/nodos anteriores. tempfile/MPLCONFIGDIR externos evitan caches del proyecto, siguiendo §41. La prueba F07 genera y lee **un DOCX real temporal**: candidato de Rt negativo conservado con diagnóstico, capacidades y figuras; no es una revisión visual de Word ni un DOCX nuevo de los dos ejemplos F02.

No se repite suite completa ni huella de 62 rutas: no hay cambios productivos ni fixtures compartidos. 887 aprobadas/2 xfail de §39 son evidencia histórica; los dos xfail F03 permanecen intactos y no se seleccionaron aquí. No se certifica el optimizador ni todo caso físico por aprobar estas pruebas.

### 42.6 Dictamen y conservación

**F02 cerrado exclusivamente como contradicción documental de la ruta activa.** No se encontró un defecto funcional nuevo en los casos examinados. Inventario §36.2: diez cierres acotados, F03 mitigado, F08/F10/F12/F14/F16 abiertos; F08 mantiene su decisión física pendiente, F10 no acredita intervalos históricos ni autoriza reducir fluencia. La definición del extremo derecho F13 sigue pendiente aparte. No se decide ninguno en esta etapa.

Archivos propios: README.md, este plan y tests/test_real_load_search_documentation.py nuevo. Los dos primeros conservan su trabajo previo y reciben únicamente la modificación F02. La comparación de hashes confirma **144 archivos finales: dos previos modificados, uno nuevo y los otros 141 iniciales intactos**, sin eliminaciones. Se ejecutaron `rtk git status --short`, `rtk git diff --stat`, `rtk git diff --name-only` y `rtk git diff --check`; este último sin errores. Además se comprobó AST del test nuevo y ausencia de whitespace final en los tres entregables, incluidos los no versionados que git diff no cubre. Estado acumulado final:23 versionados modificados/45 sin seguimiento; el diff acumulado no se atribuye a esta etapa. No se hizo commit, push, merge ni rebase.

## 43. F14: transferencia Rp2, controles efectivos y ambigüedad residual — 2026-11-18

### 43.1 Estado y alcance recuperado

Rama **main**, HEAD **f04813e71cc7817851c91b321874cd39fe46b1de**; estado inicial **23 versionados modificados / 45 sin seguimiento**, 144 archivos registrados por hash. Se trabaja sobre el árbol posterior a §42, preservando correcciones locales y archivos ajenos. Se releen AGENTS.md, RTK global, skills locales RTK/Caveman, alerta histórica CodeBurn, definición original F14, §31 y ruta real §42. No se restaura ni cambia de commit.

Original: auditoria_2026-11-16.md:817–825, **severidad media**: Rp2 es carga descendente conocida, excluida del objetivo; la antigua etiqueta de uso la dividía por el mismo campo, obteniendo 100 % si era positiva. No verificaba capacidad independiente ni un sistema acoplado. Se contrasta también el código de HEAD mediante `git show`: `_reaction_limit_usages`, líneas 2077–2103 de esa revisión, incluía Rp2 en `ordered_labels` y calculaba `abs(reactions[label])/limit*100`; ambos datos provenían de Rp2. **Ese defecto histórico de porcentaje no se reproduce en el árbol actual**: §31 lo retiró sin añadir una capacidad.

### 43.2 Recorrido vigente (C: código; E: ejecución)

Referencias de producción relativas a src/semi_beam/, sin modificaciones en esta etapa:

| Etapa | Evidencia / comportamiento |
|---|---|
| Configuración | ui/main_window.py:1371: «Bitren - primera especie»; :945–949 ofrece «3 ejes — Rt 22200». Ese grupo se representa como un apoyo agregado, más el perno delantero; `_config_uses_directional` (:625) excluye Bitren. Sin levante hay dos vínculos activos, no un apoyo por cada eje. |
| Entrada Rp2 | :447–453,482–483: `Rp2 [Kg] (DOWN+)`, rango numérico 0..1e12; tooltip «En Bitren se conserva como carga conocida descendente; no es apoyo ni capacidad independiente.» Campo obligatorio; vacío no equivale a cero (:774–798). El cero se acepta y conserva (E). |
| Coordenadas | :2537–2539: `x_Rp2_abs=Lc+x_rp2_rel`. «x_Rp2 relativo a L [mm]» se refiere al largo carrozable, no al perno ni al tándem. Todos los momentos usan el mismo origen. La longitud dibujada posterior es `x_t+2070` (:2570–2573), no redefine esa coordenada. |
| Representación | `case.hitch=FixedSupport(...reaction_user=Rp2)` es un contenedor histórico; no demuestra que sea un vínculo activo. En `_evaluate_real_load_candidate` (:1991–2010) se transforma en `PointForce` y se añade **una vez** a `real_loads`. `known_support_points` es otro nombre histórico que mezcla semánticas. |
| Signo/unidad | domain/labels.py:8,54–62 convierte Rp2 positivo a Fy interno negativo; engine/reactions.py:50–53 lo incorpora como fuerza. Los números son kgf aunque formulario/resumen/DOCX conserven kg/Kg; docs/modelo_estructural.md:25–32 lo declara. No se multiplica por g. |
| Búsqueda real | ui/main_window.py:1947–1969 excluye Rp2 de factibilidad/puntuación; :2016–2018 evalúa solamente los apoyos calculados. Cambiar Rp2 sí cambia sus fuerzas y puede cambiar el candidato elegido. §42 describe el barrido y la prioridad de admisibles; no se activa la variante legacy. |
| Solución/pantalla | :2577–2599 construye `active_supports` con Rp1/Rt, sin Rp2; carga y V/M conservan Rp2. :2645–2646 publica admisibilidad de esos vínculos. Sin embargo :2647–2655 vuelve a incluir Rp2 bajo «Reacciones resultantes de cargas reales:», con prefijo `R=`. **Ambigüedad descriptiva confirmada**, no pérdida ni inversión de carga. |
| DOCX | :3191–3210 captura el Rp2 vigente y vuelve a resolver. :3340–3351 separa apoyos activos de cargas; :3397–3410 solo asigna capacidades a perno/direccional/grupo. services/memoria_calculo_docx.py:348–359 imprime tablas separadas; :1151 usa el diagnóstico común. Rp2 aparece en «Cargas consideradas», sin fila de capacidad ni aprobación propia (E). |

En equivalente, por inspección y regresión existente, engine/equilibrium.py:102–105 suma `Fy_hitch` y su momento, y :165–166 conserva la fuerza; el DOCX sigue describiendo transferencia. No se reinterpretan las reacciones prescritas como capacidades ni se resuelve la segunda unidad.

### 43.3 Qué significa cada porcentaje o estado

| Magnitud / estado | Numerador y denominador / alcance vigente |
|---|---|
| Antiguo 100 % de Rp2 | `abs(Rp2 aplicado)/Rp2 ingresado`. Autocotejo sin independencia, retirado por F07. Para Rp2=0 la versión antigua ni siquiera producía ese porcentaje: trataba el límite como no definido. |
| Puntuación del candidato real | Máximo de `100*abs(R_i)/C_i` para capacidades positivas de los apoyos, excluyendo Rp2. C_i es el campo delantero/grupo, R_i la reacción calculada. Admisibilidad F07 se evalúa además, no se deduce de esa puntuación. |
| Porcentaje de apoyo en UI/DOCX | engine/reaction_admissibility.py:38–41,57–72: `100*R_i/C_i`, firmado, sin porcentaje si falta máximo válido. Solo Rp1/Rt en este caso. No hay numerador/denominador ni estado de capacidad independiente para Rp2. |
| «ADMISIBLE respecto de los controles de sentido y máximo» | Agregado exclusivo de apoyos activos. No incluye enganche posterior, estabilidad/contacto ni aprobación estructural general; el resumen común lo limita expresamente (:174–181). |
| «Chequeo equilibrio (tol 2%): OK» | main_window.py:1769–1801,2667–2672: `100*abs(residual_Fy)/max(sum(abs(Fy_i)),1)` y análogo de momentos, incluyendo el aporte Rp2 en las sumas. Es un control del balance, **no capacidad del enganche**. No se modifica esa tolerancia visual; las referencias de esta etapa usan tolerancias aritméticas mucho menores. |

Detalle de mantenimiento: `UnitTab.reaction_limit_values` (:748–757) todavía devuelve una entrada `Rp2` cuyo valor es la carga. Los consumidores activos examinados la filtran por identidad o por `active_supports`; `_reaction_limit_usages` (:2129–2140) ya no produce una fila Rp2. El diccionario no constituye un catálogo de capacidades físicas. Su nombre/entrada residual podrían inducir un uso erróneo futuro; no se limpian ni refactorizan aquí.

### 43.4 Reproducción independiente desde la UI (E)

Bitrén primera especie, «3 ejes — Rt 22200», Cargas reales, sin levante; **máximos editados** delantero=10000 y grupo=20000 kgf (la descripción de configuración conserva su valor predeterminado). Lc=12000 mm; perno x_a=1500 mm; P1=6000 kgf descendentes en7000 y P2=4000 en9000; relativo Rp2=1000 mm, por tanto x_Rp2=13000. Perfil del fixture: estaciones0/16000, altura de alma450 mm; no genera carga propia ni interviene en este equilibrio isostático. Se prueban Rp2=0,2000,4000 mediante campos normales y botón `Resolver equilibrio`.

Para un mismo candidato x_b=12000 mm, equilibrio manual respecto del perno:

\[
R_a+R_b=10000+P_r,\qquad
R_b(12000-1500)=6000(7000-1500)+4000(9000-1500)+P_r(13000-1500).
\]

Así, `RB=(63000000+11500*Pr)/10500` y `RA=10000+Pr−RB` (kgf, mm). El test registra ese candidato durante el barrido real, sin cambiar las posiciones de otras cargas ni crear una ruta de solver para esperados.

| Rp2 (kgf) | RA a x_b=12000 | RB a x_b=12000 | x_t seleccionado por UI | RA seleccionada | RB seleccionada | Admisibles/evaluadas | Uso máximo elegido |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 4000 | 6000 | 10950 | 3333,333333 | 6666,666667 | 145/181 | 33,333333 % |
| 2000 | 3809,523810 | 8190,476190 | 12250 | 4000 | 8000 | 127/181 | 40 % |
| 4000 | 3619,047619 | 10380,952381 | 13150 | 4643,776824 | 9356,223176 | 115/181 | 46,781116 % |

**Esperado y observado coinciden** en fuerzas a geometría fija y en la enumeración independiente de candidatos admisibles del intervalo[6000,15000], paso50. Por cada aumento de2000 kgf de Rp2, a geometría fija: ΔRA=−190,476190; ΔRB=2190,476190 kgf. Se verifican ΔRA+ΔRB=2000 y ΔRB·10500=2000·11500=23000000 kgf·mm. No aplicar estas diferencias directamente entre las soluciones seleccionadas: allí también cambia x_t.

Los tres casos admiten dos apoyos ascendentes bajo máximos; Rp2=0 no se convierte en capacidad cero de un apoyo ni bloquea la solución. Las longitudes dibujadas elegidas son13020/14320/15220 mm, por lo que x_Rp2=13000 queda dentro en los tres ejemplos. Se constata una única fuerza Rp2, sin doble conteo. Residuos por debajo de1e-8 kgf/1e-5 kgf·mm. Tolerancias de test absolutas a escalas de1e4 kgf/1e8 kgf·mm; no se introducen tolerancias productivas ni de admisibilidad.

### 43.5 Texto efectivamente observado

- Campo: `Rp2 [Kg] (DOWN+)`. Tooltip: **«En Bitren se conserva como carga conocida descendente; no es apoyo ni capacidad independiente.»**
- Nota: **«Bitren: x_Rp2_abs = 13000 mm»**. Bajo **«Reacciones resultantes de cargas reales:»**, aparecen respectivamente `  Rp2: x=13000 mm -> R=0 kg`, `  Rp2: x=13000 mm -> R=2000 kg` y `  Rp2: x=13000 mm -> R=4000 kg`. El valor es el ingresado, no una reacción resuelta ni máximo. Se verifica el texto del QLabel real, no solo un helper.
- Bloque de admisibilidad: solo Rp1/Rt, con máximo10000/20000 kgf y sus porcentajes; **ninguna fila Rp2 ni autocotejo100 %**. El agregado admisible se refiere a esos dos apoyos.
- DOCX real del caso Rp2=4000: fila Rp2 en cargas, **«Carga transferida descendente: x=13000 mm; P=4000 kg. No es apoyo ni cálculo acoplado de ambas unidades.»** Las tablas de apoyos y capacidades solo contienen Rp1/Rt; diagnóstico igual al de UI, figuras presentes y residuos comprobados. No aparece `Capacidad admisible Rp2` ni un estado `Rp2: R=...` en el documento. No se afirma revisión visual de paginación Word.

Dictamen separado: **(1)** carga correctamente aplicada en los casos ensayados; **(2)** máximos comprobados únicamente en perno delantero y grupo; **(3)** no existe ni se acredita un máximo independiente del enganche posterior. La ambigüedad de agrupación en UI no invalida los números ni demuestra que el DOCX afirme una capacidad inexistente.

### 43.6 Propuesta mínima y decisión física pendiente

**Propuesta descriptiva posterior:** en `_solve_for_tab`, limitar la lista «Reacciones resultantes…» a los vínculos activos y presentar Rp2 por separado como **carga transferida descendente conocida**, con P y posición absoluta vigentes, «capacidad del enganche no evaluada». Reutilizar esa descripción para UI y preparación de `MemoriaCaso.cargas`, conservando el texto correcto actual del DOCX; mantener sin cambios ecuaciones, búsqueda, fuerzas y admisibilidad de apoyos. No reintroducir Rp2 en los controles F07 ni dividirlo por sí mismo. Esta corrección no necesita decidir una capacidad, pero **no se implementa en este diagnóstico**.

**Pregunta concreta para Oficina Técnica:** «¿El alcance seguirá informando Rp2 como transferencia conocida, sin verificar el enganche posterior, o debe verificar además su capacidad? Si debe hacerlo, ¿cuál es el máximo vertical admisible independiente, para qué conjunto de perno/enganche/anclajes, sentido y condición de diseño, con qué documento o certificado y unidades?» La primera opción permite cerrar el alcance descriptivo dejando explícita la no evaluación; la segunda necesita ese dato antes de afirmar cumplimiento. No usar el propio Rp2, el máximo del grupo ni una cifra por defecto como capacidad. Tampoco deducir ese máximo del FS de flexión del larguero.

Si se autoriza la segunda opción, el control debe residir en una evaluación de transferencia independiente de Qt, reutilizando diagnósticos de validez/máximo donde corresponda; sus consumidores serían el candidato, UI y DOCX con el mismo dato validado. **No** debe convertir la carga descendente en un apoyo incompatible bajo el contrato ascendente F07. Antes de integrarlo en factibilidad de búsqueda debe acordarse ese alcance; no se introduce ahora configuración ni migración. Calcular Rp2 desde una segunda unidad acoplada exigiría además sus cargas, geometría, apoyos y ley de transferencia: es otra extensión, no consecuencia de este hallazgo.

Pruebas futuras: descripción separada y coincidente UI/DOCX para cero/positivos; no capacidad/porcentaje ficticios; conservación de las ecuaciones y selección de esta sección. Si se autoriza capacidad independiente: ausente/inválida/cero, dentro/en/sobre máximo, cambio de dato y exportación inmediata, sin modificar Rp2 ni equilibrio y sin ocultar falta de información con un «cumple».

### 43.7 Validaciones, cambios y dictamen

- Diagnóstico nuevo inicial: **1 aprobado, 5,11 s**, tres casos UI y un DOCX real temporal.
- Selección final: **8 aprobadas, 13,76 s**, cero fallos/xfail/XPASS. Incluye tests/test_rp2_transfer_diagnostic.py; test_study_storage.py::{test_bitren_real_load_search_allows_tandem_before_rp2_and_keeps_rp2,test_bitren_real_load_mode_keeps_rp2}; test_export_state_consistency.py::test_export_uses_active_supports_from_new_solution_not_live_cache[bitren]; test_reaction_admissibility.py::test_only_resolved_active_supports_are_evaluated_rp2_is_load; test_active_deflection_supports.py::test_bitren_overhang_against_independent_elastic_reference; test_real_load_search_documentation.py (dos casos F02).
- La selección final produce **dos DOCX temporales**: el diagnóstico real nuevo y la regresión equivalente con edición inmediata de Rp2. Comprobación de contenido/datos, no inspección visual en Word. El test de voladizo existente conserva referencia analítica de flecha sin ampliar el diagnóstico F14 a F03.

Comandos: `.venv` en PATH, `QT_QPA_PLATFORM=offscreen`, `PYTHONDONTWRITEBYTECODE=1`; `rtk proxy python -B -` con `pytest.main` (equivalente a python -m pytest), `--noconftest -p no:cacheprovider --basetemp <temporal externo> -q --tb=short` (primer diagnóstico además `-s`). tempfile y MPLCONFIGDIR externos evitan caches del proyecto conforme a §42; aviso Qt de directorio de fuentes ausente, sin impedir ejecución. No se instala nada. Las búsquedas de texto iniciales con un glob literal de Windows y un nombre supuesto de archivo dieron error; se corrigieron usando `rg -g` y la definición de configuraciones localizada en main_window.py, sin afectar validaciones.

No se repite la suite completa ni las62 rutas: producción y fixtures existentes permanecen intactos. Los dos xfail históricos F03 se conservan sin seleccionarlos. Un diagnóstico aprobado que caracteriza la agrupación ambigua acredita su reproducción, **no su corrección**. F14 **permanece abierto con mitigación parcial confirmada de F07**; los demás estados no cambian y no se decide F08, F10 o el extremo derecho F13.

Archivos propios: tests/test_rp2_transfer_diagnostic.py nuevo y este plan (cabecera, inventario F14 y §43). No se modifican README, producción, fórmulas, búsqueda, UI, exportador, persistencia, dependencias ni tests anteriores. Hashes finales: **145 archivos, solo este plan modificado frente a144 iniciales y un test nuevo; otros143 intactos, sin eliminaciones**, incluidos archivos sin seguimiento y backups. Estado final acumulado:23 versionados modificados/46 sin seguimiento. Se ejecutaron `rtk git status --short`, `rtk git diff --stat`, `rtk git diff --name-only`, `rtk git diff --check` y `rtk gain`; whitespace sin errores. AST del test nuevo y revisión explícita de whitespace de los dos entregables correctos (ambos sin seguimiento, no incluidos por git diff). El diff acumulado sigue correspondiendo al trabajo anterior. No se hizo commit, push, merge ni rebase.

## 44. F14: presentación separada de Rp2 en el resumen — 2026-11-18

### 44.1 Estado inicial y cambio acotado

Confirmados **main**, HEAD **f04813e71cc7817851c91b321874cd39fe46b1de**, 23 versionados modificados/46 sin seguimiento; 145 archivos registrados por hash. Se releen instrucciones y skills RTK/Caveman, §43 y su diagnóstico. Se preserva el árbol local sin restaurarlo. La alerta histórica CodeBurn se atiende manteniendo el contexto limitado al resumen, su regresión y esta documentación; no se modifica configuración.

La causa era la lista fija de etiquetas `{Rp1,Rd,Rt,Rp2}` al construir «Reacciones resultantes…», aun cuando `cache.active_supports` ya identificaba correctamente los vínculos. Se sustituye esa selección **solo para el texto** por las etiquetas de los apoyos activos. No se filtra ni modifica `cache.points` ni ninguna colección que consume el motor.

En src/semi_beam/ui/main_window.py:2647–2665, cuando hay resultado de reacciones y `case.hitch`, se toma la fuerza correspondiente desde `cache.points` vigente y se agrega una línea independiente **antes** del encabezado de reacciones. Posición y fuerza se presentan con `_fmt_plain` (0 y2 decimales), mm/kg históricos; mecánicamente kgf según §43. La referencia x es la ya resuelta, sin nueva suma, conversión ni cálculo.

Texto de pantalla para el caso Rp2=4000 de §43:

> Rp2: carga transferida conocida y descendente sobre la primera unidad; x=13000 mm; P=4000 kg. Capacidad del enganche posterior no evaluada.

Después aparece «Reacciones resultantes de cargas reales:», con **Rp1 y Rt solamente**. Rp2=0 conserva la misma línea con `P=0 kg`, respetando la visualización explícita previa de la carga nula; no se omite ni cambia su fuerza. Sin enganche no se publica una línea de transferencia. El tooltip y la preparación/exportación DOCX ya eran correctos y permanecen intactos; el documento conserva «Carga transferida descendente… No es apoyo ni cálculo acoplado de ambas unidades.»

El constructor es compartido: la misma separación también se aplica al resumen de reacciones recalculadas con levante del bitrén equivalente. No se cambia cuándo se resuelve, invalida o dibuja. El equivalente sin levante, sin `reaction_result`, conserva su presentación anterior. Para Acoplado/Semirremolque y direccional apoyado/levantado, solo figuran los vínculos de su solución; no se incorpora una transferencia inexistente.

### 44.2 Regresión y evidencia mecánica conservada

Se convierte la aserción diagnóstica de tests/test_rp2_transfer_diagnostic.py en una regresión: recorre las conexiones reales del botón, extrae las filas indentadas del apartado de reacciones, exige exactamente los apoyos activos, prohíbe cualquier línea Rp2 con `-> R=`, exige una sola línea de transferencia fuera de ese apartado y conserva la comprobación del diagnóstico F07.

Se mantienen sin cambios los esperados independientes de equilibrio, diferencias ΔRp2, enumeración de181 candidatos por caso y selección de §43. A grupo fijo en12000 mm: RA/RB=4000/6000, 3809,523810/8190,476190 y 3619,047619/10380,952381 kgf para Rp2=0/2000/4000. La búsqueda sigue eligiendo **10950/12250/13150 mm**, respectivamente. No se ajustan tolerancias, fuerzas ni criterios para obtener esos resultados.

La prueba lee un DOCX real del mismo caso Rp2=4000: mismo x_t y evaluación de apoyos que pantalla, Rp2 presente solo como carga, sin máximo, porcentaje ni aprobación propia. Se agregan seis controles del constructor compartido: Semirremolque real de dos apoyos; Acoplado real; direccional real apoyado y levantado; equivalente con direccional levantado; bitrén equivalente con levante. Los dos xfail históricos F03 permanecen intactos.

Antes de editar producción, la prueba diagnóstica original pasó (**1 aprobada,4,86 s**). Tras sustituir su expectativa por el contrato corregido, falló como se esperaba: las filas reales eran `{'Rp1','Rp2','Rt'}` en vez de `{'Rp1','Rt'}` (**1 fallo,3,08 s**). Es evidencia del defecto anterior, no una regresión nueva ni una expectativa debilitada. Después de la corrección: **7 pruebas F14 aprobadas,11,61 s**.

### 44.3 Alcance de cierre y pendientes

**Corregida la presentación ambigua de Rp2 en el resumen compartido. F14 permanece abierto respecto de una capacidad física independiente del enganche posterior.** No se agrega máximo, autocotejo, porcentaje de uso, restricción, modelo acoplado ni aprobación. La pregunta de Oficina Técnica de §43.6 sigue pendiente: informar solamente transferencia o verificar capacidad con dato independiente acreditado. No es necesario resolverla para esta corrección descriptiva ya autorizada.

Se conservan los estados de F03, F07, F11, F15 y los demás hallazgos. No se modifica solver, búsqueda, persistencia, materiales ni dependencias. Archivos propios: src/semi_beam/ui/main_window.py, tests/test_rp2_transfer_diagnostic.py y este plan; todos tenían trabajo previo, que se preserva. No se hace commit, push, merge ni rebase.

### 44.4 Validación final y conservación

- **F14:7 aprobadas,11,61 s.** Incluye cero, dos positivos, ausencia de enganche, apoyos activos y el DOCX real leído para la misma solución.
- **Consumidores compartidos:34 aprobadas,61,77 s; cero fallos/XPASS.** Se ejecutan test_axis_lift_help_diagnostic.py y test_reaction_admissibility_ui.py completos; test_real_load_search_documentation.py; test_reaction_admissibility.py::test_only_resolved_active_supports_are_evaluated_rp2_is_load; test_active_deflection_supports.py::test_bitren_overhang_against_independent_elastic_reference; test_export_state_consistency.py::test_export_uses_active_supports_from_new_solution_not_live_cache[bitren]; y cuatro de test_study_storage.py: test_bitren_real_load_search_allows_tandem_before_rp2_and_keeps_rp2, test_bitren_real_load_mode_keeps_rp2, test_bitren_axis_lift_keeps_rp2_in_final_equilibrium, test_real_load_mode_uses_table_loads_without_equivalent_q.

**Total final:41 aprobadas**, sin xfail seleccionados. Se amplía la selección por el constructor compartido, cubriendo las otras unidades, levante, actualización y exportación. No se repite indiscriminadamente suite completa ni62 rutas: el cambio de producción está confinado a la construcción de texto y las referencias mecánicas conservan sus resultados. Comprobación de contenido y datos de DOCX temporales; **no revisión visual de Word**.

Comandos reales: `.venv` en PATH, `QT_QPA_PLATFORM=offscreen`, `PYTHONDONTWRITEBYTECODE=1`; `rtk proxy python -B -` con `pytest.main`, equivalente a python -m pytest, `--noconftest -p no:cacheprovider --basetemp <temporal externo> -q --tb=short`. tempfile/MPLCONFIGDIR externos según §43 evitan caches del proyecto. El aviso Qt de directorio de fuentes no impidió pruebas ni DOCX; no se instalaron dependencias.

Revisión final: `rtk git status --short`, `rtk git diff --stat`, `rtk git diff --name-only`, `rtk git diff --check` sin errores de whitespace; AST de ambos Python propios correcto y whitespace revisado explícitamente en test/plan sin seguimiento. Comparación contra inicio: **145 archivos, solo los tres propios modificados y142 intactos; ninguna adición o eliminación**. El cambio propio de main_window.py está únicamente en el bloque de texto2648–2663; el resto del archivo conserva su contenido anterior. Tooltip, exportador, solvers, F07, persistencia, backups y xfail mantienen sus hashes. Estado acumulado sigue en23 versionados modificados/46 sin seguimiento; no se atribuye ese diff previo a esta intervención. No se hizo commit, push, merge ni rebase.


## 45. F12: mapa verificable de recorridos y consumidores — 2026-11-18

### 45.1. Alcance y estado encontrado

Se recuperó F12 original de la auditoría (§12, líneas 797–805): riesgo de mantenimiento **bajo** por coexistencia de implementaciones con contratos diferentes. No es un contraejemplo nuevo del motor. Se contrastaron §§42 y 44 y los consumidores actuales, sin ejecutar ni modificar backups, lanzadores alternativos o empaquetado.

Rama **main**, HEAD **f04813e71cc7817851c91b321874cd39fe46b1de**. Inicio: **23 archivos versionados modificados y 46 sin seguimiento**. Se registraron huellas de **145 archivos** para separar el trabajo propio de las correcciones acumuladas; README ya tenía cambios y el plan ya existía sin seguimiento. AGENTS.md, RTK global y skills locales RTK/Caveman leídos; se conserva el alcance funcional del usuario frente al reporte compacto. La alerta histórica CodeBurn no motivó cambios de herramientas/configuración.

### 45.2. Evidencia y entregable para mantenimiento

El [mapa de recorridos](rutas_ejecucion.md) contiene dos tablas con módulo/símbolo, consumidor y evidencia **C/E**, referencias de línea y límites de la búsqueda estática. Cubre:

- Arranque desde ambos __main__.py y scripts/run_app.py; calculeitor.spec selecciona este último. No se acredita el contenido de un EXE preexistente por leer el spec.
- Equivalente, levante, barrido de cargas reales, cálculo directo de dos/tres apoyos, opción EI variable, búsqueda local y políticas separadas de admisibilidad/deformación.
- Proveedores numéricos, perfil y verificadores vigentes, estado/snapshots, DOCX y JPG.
- Los ocho elementos solicitados: main_window copy.py, section_check_panel-2.py, case_state.py, ambos fbd_desktop.py, variante legacy_unused, check_sections y exportador PDF.

**Distinciones comprobadas:** el PDF tiene consumidor interno en la ventana copy y una prueba que genera el archivo; no está conectado al botón de exportación de la ventana lanzada actualmente. check_sections se ejecuta en una prueba, pero no se encontraron llamadas desde esa UI. CaseState y section_check_panel-2 no tienen referencias internas encontradas. La copia de ventana importa el panel actual, no el -2. Los scripts fbd autónomos tienen contenido idéntico y guard ejecutable; la ventana copy define main pero no lo invoca con un guard final. No se ejecutaron esas ventanas alternativas ni se concluye que sean eliminables.

Los scripts fbd usan **cm / kgf/cm / kgf·cm**, convierten P exterior sólo en momento y recortan distribuidas; no describen el recorrido actual en **mm / kgf/mm / kgf·mm**. check_sections usa n_beams y redondeo superior de campos; el panel -2 relee celdas y tiene un criterio fijo. La UI vigente usa proveedores numéricos, verificación por componente y evaluación longitudinal compartida. Son diferencias de contrato confirmadas por lectura, no una nueva validación física de esos recorridos alternativos.

### 45.3. Corrección documental acotada

Archivos propios:

| Archivo | Cambio de esta etapa |
|---|---|
| docs/rutas_ejecucion.md | Guía nueva con rutas, consumidores, unidades, diferencias y límites de evidencia. |
| README.md | Enlace a la guía; eliminación de la negación residual de la búsqueda real bajo «No implementado», incompatible con su apartado «Cargas reales» y la regresión de §42; fecha/alcance del conteo histórico 174. Se preservan los párrafos de F02/F04 ya modificados. |
| Este plan | §45, encabezado e inventario F12 actualizados; registros anteriores conservados. |

No se agregan tests de nombres de archivos o frases: las pruebas existentes ya recorren las acciones que motivaban la confusión. No se modifica código productivo, tests, imports, fórmulas, persistencia, dependencias ni empaquetado. No se marca ninguna API como obsoleta.

### 45.4. Validaciones realmente ejecutadas

**39 aprobadas en 23,32 s; cero fallos; ningún xfail seleccionado.** Se ejecutaron:

- tests/test_real_load_search_documentation.py completo: botón real, candidatos y retorno diagnóstico; prohíbe entrar a la variante legacy_unused o al solver equivalente en ese recorrido.
- tests/test_sections_check.py y tests/test_memoria_pdf.py completos: ejecución directa de ambas APIs separadas. PDF comprueba existencia/tamaño, sin atribuirle cobertura de contenido o integración con la ventana vigente.
- tests/test_section_demand_precision.py completo: proveedor numérico, umbral, signos, invalidación y DOCX de la sección actual.
- tests/test_variable_ei_ui.py::test_integral_model_matches_independent_reference_and_same_result_everywhere y ::test_model_switch_and_two_support_search_availability: modelo explícito y disponibilidad de búsquedas.
- tests/test_export_state_consistency.py::test_export_from_inputs_renders_current_solution_and_numeric_verifications y ::test_reactions_tab_exports_its_own_solution: DOCX desde las dos familias de pestañas y datos vigentes.

Comando usado: `rtk proxy python -B -`, con wrapper que llama a `pytest.main` (equivalente a `python -m pytest`), argumentos `--noconftest -p no:cacheprovider --basetemp <temporal externo>/pytest -q --tb=short` y la selección anterior. Se antepuso .venv/Scripts al PATH y se usaron QT_QPA_PLATFORM=offscreen, PYTHONDONTWRITEBYTECODE=1, MPLCONFIGDIR y tempfile.tempdir externos, según el mecanismo ya usado en estas etapas para evitar caches del proyecto. Los DOCX/PDF se generan en directorios temporales de tests. **Contenido DOCX y datos de figuras comprobados; no revisión visual de paginación en Word.**

Se inspeccionaron llamadas/imports con rg y archivos de entrada/configuración, además de `rtk git status --short`, `rtk git diff --stat`, `rtk git diff --name-only` y `rtk git diff --check`. No se repite suite completa ni 62 rutas: no cambian producción, fixtures o tests. Los conteos históricos del plan conservan su fecha y no se presentan como resultados de esta ejecución.

### 45.5. Dictamen e inventario

**Mejora documental F12 completada; riesgo de coexistencia todavía abierto.** Hay evidencia suficiente para identificar qué implementación consultar para las acciones vigentes inspeccionadas. La ausencia de llamadas internas no demuestra ausencia de uso externo, imports dinámicos externos o ejecución manual. Antes de proponer aislamiento/retiro hace falta confirmar esos consumidores y su contrato; esta revisión no autoriza ese cambio ni lo implementa.

Inventario §36.2: **diez cierres acotados, F03 mitigado y cinco abiertos (F08, F10, F12, F14, F16)**. No se reclasifican F03 como corrección matemática ni F14 como capacidad comprobada. Próximo paso independiente posible: diagnóstico de F16 según su definición original; el destino de APIs coexistentes requiere confirmación de uso y autorización aparte. No se modifican las decisiones pendientes de F08/F10/F14 ni el extremo derecho de F13.

Comprobación final de conservación: **145 archivos iniciales; 143 intactos, sólo README y plan modificados, y una adición (docs/rutas_ejecucion.md); ninguna eliminación**. Estado acumulado: 23 versionados modificados y 47 sin seguimiento, de los cuales 46 ya existían. Producción, tests, auditorías, backups y ejecutable previo conservan sus huellas. Revisión de whitespace de los tres documentos (incluidos los no seguidos), rutas de código de la guía y git diff --check sin errores. No se hizo commit, push, merge ni rebase.


## 46. F16: diagnóstico de pesos explícitos y balance manual — 2026-11-18

### 46.1. Alcance, versión y contrato recuperado

La definición original es **informativa**, no un error numérico demostrado: auditoría F16 (:837–847), «No hay balance automático de tara/carga útil/peso propio». Sus condiciones son cargas genéricas sin identidad física, sección que no genera peso y defaults de ejes que no son operaciones runtime sobre masas.

Estado inicial confirmado: **main / f04813e71cc7817851c91b321874cd39fe46b1de**, **23 versionados modificados / 47 sin seguimiento**; se registraron huellas de **146 archivos**. Se preservan §45, auditorías, correcciones, backups y archivos ajenos. Leídos AGENTS.md, RTK global, skills RTK/Caveman, alerta histórica CodeBurn, mapa de rutas y contratos §§31/41/43/44. El contexto antes de editar se limitó a cargas explícitas, caso Lambert, pruebas y documentación; no se modifican herramientas ni configuración.

Se mantienen las distinciones vigentes:
- **F07:** máximos de diseño aplicados en rutas que reciben límites, sin recortar fuerzas; el equivalente conserva reacciones prescritas y no acredita un máximo independiente. 22200 ya disponibles no vuelven a descontarse.
- **F08:** q de equilibrio firmada, incluida q negativa; no es automáticamente carga útil ni aprobación física. La política de q ascendente sigue pendiente.
- **F14:** Rp2 es carga transferida sobre la primera unidad, fuera del conjunto de apoyos evaluados; no hay capacidad independiente del enganche ni cálculo acoplado de ambas unidades.

Evidencia **C**: lectura de código; **E**: ejecución descrita abajo; **P**: información/decisión pendiente. No se certifica el reparto real de masas de un vehículo Lambert.

### 46.2. Recorrido y tabla de acciones por modo

Referencias actuales bajo src/semi_beam/, por símbolo además de línea:

| Dato / origen | Cargas reales de UnitTab | Equivalente de UnitTab | Evidencia y tratamiento |
|---|---|---|---|
| Puntuales manuales | Cada fila válida aporta su fuerza a todos los candidatos | Las mismas fuerzas entran antes de resolver q/x_t | C: main_window.py::_build_loads_from_table (:1035–1086), _evaluate_real_load_candidate (:1971–2027); engine/equilibrium.py::_sum_known_contributions/solve_equilibrium. Posición absoluta mm; valor positivo de P descendente. |
| Distribuida manual | Fuerza total W y longitud l se convierten a q=W/l, sobre [centro−l/2, centro+l/2] | Igual conversión; se conserva además de la equivalente automática | C/E: main_window.py:1065–1077. Magnitud del formulario rotulada kg = **kgf totales**, no intensidad. Se entregan kgf/mm al motor. |
| Tara / peso del chasis que desea representar el usuario | No existe una categoría física de tara: debe estar representada mediante las filas anteriores | No se identifica como tara; cualquier fila manual reduce o modifica el balance que determina q | C/E: solo tipo/magnitud/posición/longitud; no se infiere tara de sección/material. No asignar automáticamente los 5200 a la longitud completa. |
| Peso del grupo de ejes | No hay campo de masa ni resta automática; el máximo ingresado llega sin descontar tara | No se descuenta: ese campo interviene como fuerza prescrita del modo histórico | C/E: _apply_config_defaults (:978–1030) asigna constantes como 22200; _real_load_candidate_usage/evaluate_support_points recibe máximos; solve_equilibrium (:98–145) recibe prescripciones. No hay operación 25500−3300 en ejecución. |
| Rp2 del bitrén | Una carga conocida descendente añadida a la lista antes de resolver cada candidato | Contribución conocida al equilibrio y lista resuelta; se conserva en recálculo de levante | C/E: main_window.py:1991–2001,2535–2539,1825–1839; equilibrium.py:102–105,165–166. x_Rp2 = Lc + distancia relativa ingresada, mm. Fuerza kgf, cero conservado. §43/44 y prueba reutilizada. |
| Levante manual activado | Agrega una P en cada candidato; si se levanta direccional, ese apoyo deja de participar | q y x_t de la primera resolución se conservan; agrega la P y recalcula reacciones finales | C/E: _axis_lift_mode (:627–634): **1300** para direccional, **1200** para primer eje en configuraciones habilitadas; axis_lift_load (:694–715). Son fuerzas configuradas que sí se agregan, no descuento del peso total del grupo. Ubicación en x_d, tren delantero de acoplado o x_t menos offset del primer eje, según rama. §37, pruebas de ambos modos. |
| q equivalente automática | No se agrega. El campo interno q=0 de EquilibriumResult es un marcador; la lista contiene solamente las distribuidas manuales. DOCX utiliza None/«no aplicada» | Se agrega una sola distribuida firmada después de las manuales sobre el tramo efectivo [0,Lc] de este consumidor | C/E: _solve_real_loads_equilibrium (:2079–2125), equilibrium.py:115–145,171–178; contextos F08 de §41. q positiva descendente, negativa ascendente; no clasifica componentes físicos. |
| Sección, materiales, E e I | No generan fuerzas gravitatorias | Tampoco generan peso propio ni modifican automáticamente filas | C/E: preparación de BeamCase solo con acciones explícitas (:2541–2552); perfil en sections/longitudinal_profile.py devuelve geometría/propiedades/EI. Cambiar sección puede cambiar verificaciones/deformación; la invariancia de reacciones aquí comprobada es la de **dos apoyos y cargas/posiciones fijas**. |

La pestaña independiente **Cálculo y verificación** no es otro modo «Cargas reales» de UnitTab. Su _build_loads (reactions_tab.py:846–905) hace la misma conversión de total a intensidad y entrega la lista a dos/tres apoyos o EI variable (:1116–1167). No incorpora Rp2, levante o q automática por controles de UnitTab; si el usuario quiere una acción allí debe representarla en su tabla. El optimizador recibe esa lista mediante _build_optimizer_config (:1267–1285), sin construir un peso a partir del perfil. EI variable puede cambiar reacciones hiperestáticas al cambiar sección **sin cambiar las fuerzas aplicadas**: no confundir ambos efectos.

**Unidades y signos:** docs/modelo_estructural.md:25–37 documenta kgf mecánicos aunque UI/DOCX impriman kg; domain/labels.py:6–16,54–74 convierte signos, no multiplica masas por gravedad. P, q y Rp2 positivos son descendentes; reacciones positivas ascendentes; interno Fy positivo hacia arriba. Una masa declarada de 5200 kg y una fuerza de 5200 kgf son magnitudes distintas; en este caso se representa el peso bajo gravedad estándar como 5200 kgf (1 kgf = 9,80665 N). No ingresar 50994,58 como «kg»: eso sería introducir el valor en N en un campo de kgf. El programa no realiza esa conversión ni tiene un parámetro de gravedad.

### 46.3. Caso Lambert: balance previo a la entrada

Datos **aportados para este caso**, no constantes generales:

| Dato del caso / operación manual | Entrada o efecto que corresponde | Qué no hace el programa |
|---|---|---|
| Máximo bruto equivalente 25500; peso del trídem 3300 kg | Máximo neto adoptado Rt = **22200 kgf** para la fuerza del chasis | No resta nuevamente 3300; el default 22200 coincidente no demuestra una resta runtime ni su validez para otra unidad |
| Tara total 8500 kg que incluye ese mismo trídem | Masa restante a representar sobre la viga: **5200 kg**; en el ejemplo de cargas, peso **5200 kgf** | No transforma automáticamente 8500 en 5200 ni sabe qué contiene la tara |
| Distribución de esos 5200 | Para el diagnóstico se elige [2000,10000] mm, centro 6000, longitud 8000; q manual = **0,65 kgf/mm** | No se afirma que ésta sea la distribución física de Lambert; hace falta medir/definir sus centros de masa o distribución real |
| Otras acciones de referencia | P1=6000 kgf en 3000 mm, P2=4000 kgf en 7000 mm | Son cargas elegidas para el contraste, no datos comerciales o masas certificadas del vehículo |

El descuento en el máximo y la exclusión del peso del grupo de la tara de la viga corresponden a dos lados distintos del cuerpo libre: máximo de reacción transmitida por el chasis y acciones sobre ese chasis. Bajo la inclusión declarada del caso, **no son dos restas al mismo dato**. Volver a descontar 3300 de Rt=22200 daría 18900 sin respaldo; cargar 8500 en la viga cuando 3300 corresponden al grupo ya excluido representaría otro modelo. No se automatiza ninguna de estas decisiones.

### 46.4. Reproducción independiente desde la UI

Nuevo tests/test_weight_accounting_diagnostic.py. Entrada normal: Semirremolque Escalado, configuración «3 ejes conv — Rt 22200», Lc=12000 mm, apoyo delantero x=0, dos apoyos activos, sin levante, sin Rp2. Máximos 15000/22200 kgf; estaciones de sección en 0/16000 mm con altura de alma 450 mm. La cobertura de sección se elige para incluir el barrido; no convierte esa extensión en una carga.

Se pulsa **btn_solve** y se registran tanto candidatos como listas realmente entregadas a solve_reactions_2support, sin sustituir resultados ni cambiar la búsqueda. Se extrae el candidato **x_t=12000 mm** que el barrido efectivamente evalúa; no se finge una opción visible para fijar esa posición en UnitTab.

Referencia manual, kgf y mm:
- Base: W=10000; M0=6000×3000+4000×7000=46 000 000 kgf·mm.
- Con tara: ΔW=5200; ΔM0=5200×6000=31 200 000 kgf·mm; W=15200, M0=77 200 000.
- RB=M0/12000; RA=W−RB. Por tanto ΔRA=ΔRB=2600; ΔRB×12000=ΔW×6000.
- Tolerancias: 1e−8 kgf, 1e−5 kgf·mm; solo redondeo binario a estas escalas, no tolerancias físicas.

| Caso ejecutado | Cargas entregadas / máximo usado | RA/RB en x_t=12000, esperado = observado [kgf] | Búsqueda normal, registrada aparte |
|---|---|---|---|
| Base sin fila de tara | P1+P2 =10000; máximos 15000/22200 | 6166,666666667 / 3833,333333333 | x_t=7700; RA=4025,974025974; RB=5974,025974026 |
| Agregar una sola distribuida de 5200 | P1+P2+q1 =15200; mismos máximos, sin descuento | 8766,666666667 / 6433,333333333 | x_t=8500; RA=6117,647058824; RB=9082,352941176 |
| Cambiar solo alturas 450→600 mm | Lista de acciones idéntica a la anterior | Iguales | x_t=8500, mismas reacciones y muestras de M |
| Guardar/reabrir el estudio | Fila 5200/6000/8000 conservada, mismas cargas/máximos | Iguales | x_t=8500, mismo total 15200 |

También se enumera independientemente la malla 6000…15000, paso 50, con equilibrio y el criterio vigente de máximo uso y desempate; no se obtiene la selección esperada del selector auditado. Los residuos de fuerza y momento en el candidato fijo cumplen las tolerancias. Se registra **exactamente una** q1 de 0,65 en [2000,10000]; no hay q automática en la solución real ni peso extra generado por la sección.

El DOCX real temporal, después de reabrir, contiene filas P1=6000, P2=4000 y «q: x0=2000 mm; L=8000 mm; q=0.65 kg/mm». Se leen las tablas del archivo y se reconstruye **6000+4000+8000×0,65=15200 kgf**. El resultado exportado conserva x_t=8500, máximos 15000/22200 y q equivalente no aplicada. Hay figuras. Esto comprueba contenido, no paginación visual en Word ni un inventario físico que el formato no contiene.

### 46.5. Qué se omite, qué puede duplicarse y qué no se reprodujo

1. **Omisión por expectativa de automatismo (E/C):** si se espera que la sección añada los 5200 sin introducirlos, el caso real base sigue teniendo 10000 kgf. Faltan 5200 respecto del modelo físico deseado, pero el solver cumple exactamente las acciones recibidas. La corrección mínima inmediata es la aclaración de uso y la representación explícita con posición/distribución justificadas; no un factor o peso oculto.
2. **Dos entradas del usuario para una misma acción (E/P):** dos puntuales de 5200 kgf en 6000 mm se admiten y suman 10400. Las reacciones coinciden con RA=10400−10400×6000/x_t y RB=10400×6000/x_t. Es duplicación física **solo si** ambas representan el mismo objeto/transferencia. También podrían ser dos cargas legítimas coincidentes. No hay identidad/procedencia para decidirlo. Distribuidas manuales solapadas reciben el rechazo geométrico ya existente (main_window.py:1079–1084, reactions_tab.py:901 y siguientes); ese control no detecta identidad física y no permite afirmar que toda pareja igual se acepte.
3. **Duplicación introducida por programa desde una entrada (no reproducida):** en el recorrido Lambert la única fila distribuida llega una sola vez al solver, reapertura y DOCX. Se conserva además la evidencia de Rp2 de §43/44: 0/2000/4000, una transferencia por solución, sin uso como apoyo/capacidad independiente. No se ha demostrado duplicación programática que requiera corregir el motor.
4. **Interacción con controles automáticos (C/P):** si una tara manual ya incluye exactamente la acción que representa Rp2 o la carga de levante, el control correspondiente la agrega además; el programa no puede saberlo. No basta que dos valores se parezcan ni que la tara incluya alguna parte del grupo. Debe definirse qué componente queda sobre el chasis y cómo cambia al levantar el eje. No se concluye que 1200/1300 sean por sí mismos toda la masa del grupo ni se los resta del caso sin levante.
5. **Equivalente (E):** con prescripciones 15000+22200 y las mismas dos puntuales, q=(37200−10000)/12000=2,266666667, resultante 27200. Agregando la tara centrada en 6000, q=(37200−15200)/12000=1,833333333, resultante 22000. Total descendente **37200 en ambos casos**. Se conserva x_t=(46 000 000+27200×6000)/22200=9423,423423423 porque coinciden los centros de la tara agregada y del balance retirado. Esto es particular de este ejemplo: otras posiciones pueden cambiar x_t/V/M. La q puede absorber una tara omitida en el total pero no acreditar su distribución ni distinguirla de carga útil. No es una prueba de que el inventario físico esté completo. Con levante se aplica además el recálculo final documentado arriba.

### 46.6. Propuesta mínima y decisiones de producto

**No hay corrección funcional automática justificada por estos casos.** Se agrega una aclaración breve al README sobre fuerza total de la distribuida, tara explícita, ausencia de peso de sección/descuento, controles Rp2/levante y alcance de q. No se agregan campos, filtros de duplicados ni cálculos de masa.

Para Oficina Técnica/producto queda esta decisión concreta: **¿se mantiene el inventario manual de acciones con responsabilidad explícita del usuario, o se quiere una función de balance físico por componente?** La segunda opción necesitaría definir antes:
- Qué incluye cada tara declarada, a qué unidad corresponde y qué masas están fuera del cuerpo libre del chasis.
- Centro de gravedad o distribución longitudinal de los 5200 del caso real; la uniforme elegida es solo referencia numérica.
- Si las fuerzas de levante representan componentes ya incluidos en la tara y qué parte cambia de transferencia en esa configuración.
- Qué incluye Rp2 y qué cargas de la segunda unidad se excluyen de las filas de la primera para no representarlas también como acciones directas.
- Procedencia y alcance bruto/neto de cada máximo. No derivarlos de un default ni trasladar los 3300 a otros grupos.

Una eventual implementación tendría que definir ese contrato y pruebas de conservación antes de tocar los puntos de composición de cargas de ambas pestañas, manteniendo solvers independientes del inventario. No detectar duplicados por igualdad numérica ni interpretar q como un inventario. Estas preguntas no bloquean el diagnóstico ejecutado ni constituyen autorización para nuevas funciones.

### 46.7. Validaciones, conservación y estado

Archivos propios: **tests/test_weight_accounting_diagnostic.py** nuevo (tres diagnósticos), **README.md** (un párrafo) y este plan (encabezado, fila F16 y §46). No se modificaron producción, otros tests ni xfail F03.

Ejecuciones:
- Primer diagnóstico Lambert + filas puntuales: **2 aprobadas, 18,82 s**.
- Selección final, incluyendo los tres nuevos: **18 aprobadas, 82,71 s; cero fallos, sin xfail seleccionados**. Los dos iniciales están incluidos; no son veinte pruebas distintas.
- Reutilizados: test_rp2_transfer_diagnostic.py::test_bitren_rp2_variation_fixed_candidate_search_ui_and_docx; test_axis_lift_help_diagnostic.py::test_directional_lift_help_agrees_with_resolved_supports y ::test_first_axle_keeps_group_support_description_in_ui_and_docx (ambos modos/configuraciones parametrizadas); test_equivalent_load_sign_diagnostic.py::test_real_manual_distributed_load_is_not_automatic_q y ::test_original_equivalent_example_and_two_controls; test_real_load_search_documentation.py completo.

Comando efectivo: `rtk proxy python -B -` con `pytest.main` (equivalente a python -m pytest), `--noconftest -p no:cacheprovider --basetemp <temporal externo>/pytest -q --tb=short`, más selección indicada; primera ejecución con -s para registrar cifras. .venv en PATH, QT_QPA_PLATFORM=offscreen y PYTHONDONTWRITEBYTECODE=1; MPLCONFIGDIR/tempfile externos según mecanismo de etapas anteriores. DOCX y .sbeam de prueba únicamente temporales. El aviso Qt de directorio de fuentes ausente no impidió pruebas/documentos; no se instalaron fuentes ni dependencias.

No se repite suite completa ni 62 rutas: producción y fixtures compartidos permanecen intactos. Los tests diagnósticos confirman el contrato/limitación, **no acreditan su corrección ni cierran F16**. Inventario sin reclasificar: diez cierres acotados, F03 mitigado, F08/F10/F12/F14/F16 abiertos. F16 queda documentado y reproducido como limitación informativa, pendiente de decisión de producto/información física para cualquier automatización.

Revisión final: `rtk git status --short`, `rtk git diff --stat`, `rtk git diff --name-only` y `rtk git diff --check`, sin errores de whitespace. AST del test y whitespace de los tres archivos propios (incluidos los no seguidos) correctos. Comparación de huellas: **146 archivos iniciales; 144 intactos, solo README/plan modificados y un test nuevo; ninguna eliminación**. Estado acumulado final: 23 versionados modificados / 48 sin seguimiento. Los cambios productivos previos y los 47 archivos previamente sin seguimiento se conservan; el plan preexistente solo recibe las actualizaciones documentales descritas. No se hizo commit, push, merge ni rebase.


## 47. Validación integrada del árbol posterior a §46 — 2026-11-18

### 47.1. Identificación y alcance de esta ejecución

**Rama main; HEAD f04813e71cc7817851c91b321874cd39fe46b1de.** El commit no identifica por sí solo las correcciones locales: al iniciar había **23 archivos versionados modificados y 48 sin seguimiento**, todos previos. Se registró el SHA-256 de **147 archivos** del árbol, incluidos auditorías, pruebas, ejecutable y backup ajenos, para comprobar su conservación.

Se leyeron AGENTS.md, RTK global, skills locales RTK/Caveman, el inventario §36.2 actualizado hasta §46 y [el mapa de recorridos](rutas_ejecucion.md). Las entradas inspeccionadas siguen conduciendo a main_window.py; las pruebas atraviesan UnitTab y la pestaña independiente de cálculo, sus motores, verificadores y exportación DOCX. No se usa una ventana alternativa como representación de la aplicación vigente.

La alerta CodeBurn encontrada es el WARNING histórico de septiembre: el contexto se mantuvo limitado a ejecutar la suite, comparar evidencia y agregar esta sección. **Único cambio autorizado y realizado dentro del repositorio: esta §47.** No se modifican encabezados históricos, inventarios anteriores, producción, tests, tolerancias, xfail, referencias, dependencias ni configuración. La tabla consolidada actual está abajo.

### 47.2. Entorno, comando y resultado completo

Entorno existente: **Python 3.11.9, pytest 9.0.3, PySide6 6.11.0, numpy 2.4.4, matplotlib 3.10.8 y python-docx 1.2.0**. No se instala nada.

Se ejecutó `rtk proxy python -B -` con un runner que llama a `pytest.main`, equivalente al ejecutor `python -m pytest`, con estos argumentos:

```text
--noconftest -p no:cacheprovider --basetemp <temporal externo>/pytest
-q --tb=short -ra --junitxml <temporal externo>/junit.xml
```

Sin selección de archivos, -k ni exclusiones adicionales: se usa testpaths=tests de pytest.ini y se ejecuta la suite completa. .venv/Scripts precede el PATH; QT_QPA_PLATFORM=offscreen y PYTHONDONTWRITEBYTECODE=1. MPLCONFIGDIR, TMP, TEMP y tempfile.tempdir apuntan a un directorio externo nuevo. Se conserva el mecanismo de §13: **--noconftest evita que tests/conftest.py cree .pytest_tmp y sustituya tmp_path/TemporaryDirectory dentro del proyecto**; se usan las fixtures estándar de pytest con basetemp externo. No se omiten pruebas por ese motivo.

| Resultado efectivo | Cantidad |
|---|---:|
| Aprobadas | **930** |
| Fallidas | **0** |
| Omitidas ordinarias | **0** |
| Xfail esperados | **2** |
| XPASS | **0** |
| Errores de preparación/teardown/colección | **0** |
| Total | **932** |
| Duración informada por pytest | **1050,56 s (17 min 30 s)** |

El proceso terminó con código **0**. El XML JUnit representa los xfail como skipped; la tabla anterior los separa mediante wasxfail/estadísticas de pytest, sin contarlos como dos omisiones. Ambos se ejecutaron y fallaron en sus comparaciones previstas.

**Evidencia histórica separada:** §39 había ejecutado 887 aprobadas y 2 xfail. La diferencia de 43 aprobadas corresponde a los archivos posteriores ahora incluidos: 31 casos F08, 2 F02, 7 F14 y 3 F16. Los conteos focalizados de §§40–46 no se suman entre sí como pruebas únicas. 930/2 es el resultado de esta ejecución integrada, no una inferencia de esos reportes.

Se conserva evidencia auxiliar en el temporal del sistema **semi_beam_integrated_s47_etdg3lhr**: runner.py (código exacto del runner), inputs_sha256.json, junit.xml, summary.json, reports.json, mechanical.json y comparison.json. No son nuevos archivos del repositorio. El runner registra resultados sin alterar los tests; su hook de teardown captura las rutas antes de liberar la fixture de UI. La reproducción usa el mismo entorno y `rtk proxy python -B <temporal>/runner.py`; crea otro temporal y exige la referencia histórica con el hash indicado en §47.4. Si en el futuro se elimina ese archivo temporal de referencia, faltará ese insumo para repetir la comparación histórica exacta; no debe sustituirse por una nueva captura sin justificarlo.

### 47.3. Dos xfail históricos de F03: resultado efectivo

Ambos siguen en **tests/test_reliability_stage1_mechanics.py**, con **strict=True, raises=AssertionError**. No se cambian marcas ni esperados.

| Prueba ejecutada | Resultado observado | Referencia / causa |
|---|---|---|
| test_three_support_variable_ei_reactions_match_independent_reference (:155–159) | **XFAIL**: reacciones [22,5; 75; 22,5] kgf | Referencia independiente FE64: [22,19133611543475; 75,6173277690391; 22,191336115538434] kgf. Diferencia máxima 0,617327769039 kgf. El solver histórico calcula reacciones con EI uniforme; no recibe el I(x) variable usado después. |
| test_three_support_variable_ei_elastic_compatibility (:162–168) | **XFAIL**: v(600)=−0,00044038573115107 mm | Esperado 0 ±1e−7 mm en el apoyo central. Falla en esa primera comparación, no por excepción de preparación ni error de UI/exportación. |

Caso subyacente: viga de 1200 mm, apoyos en 0/600/1200, q=0,1 kgf/mm, E=21000 kgf/mm², I(x)=10⁶(1+3x/1200) mm⁴. El oráculo y su convergencia se mantienen en el mismo archivo; el caso de EI constante y la nueva API tienen sus propias referencias aprobadas.

**Interpretación:** permanecen las limitaciones matemáticas históricas. La mitigación F03 consiste en retirar las salidas no respaldadas en UI/DOCX y conservar equilibrio/V/M, no en haber corregido esos solvers. Las regresiones ordinarias de restricción y la opción explícita EI variable pasan en esta corrida. No hubo diferencia inesperada que requiriera ejecutar una reproducción focalizada adicional ni retirar un xfail.

### 47.4. Comparación reproducida de las 62 rutas mecánicas

Mecanismo existente: **tests/test_reliability_stage1_ui.py::test_all_unit_routes_select_solver_and_balance**, parametrizado por ROUTES (:309–318). Comprueba UI → parser → solver → cache, ramas activas, apoyos y equilibrio independiente. El registro descrito en §17.6 captura viga, puntos resueltos incluidas reacciones, distribuidas, momentos y V/M en **31 posiciones uniformes por viga**. Se reprodujo ese registro mediante hook externo, sin modificar el test. build_V_M se usa para registrar salidas a comparar, **no como generador de una referencia analítica independiente**.

Referencia encontrada y verificada antes de comparar:
- **semi_beam_f03_scope_mechanical_0mgh2uot.json**, temporal externo documentado en §33.
- 62 registros; SHA-256 del archivo y de su JSON canónico: **97232e9007e88328741829637350c175530fc8cda448902af95ff468a767e157**.
- Es la referencia **posterior a F07**, cuyo cambio de cinco candidatos respecto de la anterior se justificó en §31.8. No se usa la referencia anterior a F07 como contrato actual.

Resultado de esta ejecución:
- **62/62 pruebas de ruta aprobadas y 62/62 registros exactamente iguales**, sin ausentes, extras ni errores de captura.
- SHA-256 actual: **97232e9007e88328741829637350c175530fc8cda448902af95ff468a767e157**.
- **0 cambios de candidato, 0 cambios de admisión de estas entradas y 0 diferencias numéricas en sus geometrías/fuerzas idénticas.**
- No se regeneró ni sobrescribió la referencia.

Alcance: la igualdad de estas muestras no es certificación matemática continua ni valida por sí sola deformación, cobertura resistente, textos o gráficos. F13 cambió legítimamente la admisión de distribuidas con inicio negativo, pero las 62 entradas usan una distribuida válida sobre [5000,7000]; esa restricción se comprueba con sus 42 regresiones propias, no con esta huella.

### 47.5. Coherencia de motor, UI y DOCX comprobada ahora

Los siguientes conteos son **subconjuntos de las 930 aprobadas**, no pruebas adicionales:

| Hallazgo / recorrido | Evidencia ejecutada en la suite | Alcance respaldado |
|---|---|---|
| F03 | test_deflection_scope.py **16**, test_deflection_scope_ui.py **12**; además API EI variable **56** y UI EI variable **20** | Retirada inmediata y exportación sin deformación no respaldada; recuperación de casos respaldados; modelo explícito variable usa su solución compatible. Dos xfail históricos permanecen separados. |
| F07 | test_reaction_admissibility.py **31**, diagnostic **11**, UI **9**; optimizador y sus tests también aprobados | Conservación de fuerzas; sentido, máximo y falta de información distinguidos; misma evaluación al editar/exportar. No resuelve contacto ni suspensión. |
| F08 | test_equivalent_load_sign_diagnostic.py **31** | q firmada, resultante/sentido compartidos, flechas nulas omitidas solo para q automática identificada, modo real sin q automática. No decide admisibilidad física de q negativa. |
| F11 / R1 | test_longitudinal_check.py **41**, UI **13**, closure_review **13**, section_demand_precision **28** | Contraejemplos interiores, cobertura separada, precisión, invalidación inmediata, resultado vigente sin depender de redibujado y DOCX coherente. |
| F13 | test_distributed_origin_diagnostic.py **42** | Rechazo de inicio negativo en ambas tablas, recuperación/reapertura, DOCX inmediato y conservación de extremos admitidos. No resuelve el dominio derecho físico pendiente. |
| F14 | test_rp2_transfer_diagnostic.py **7** | Rp2 0/2000/4000 como carga una sola vez, equilibrio independiente, búsqueda, resumen separado y DOCX. Capacidad independiente no evaluada. |
| F16 | test_weight_accounting_diagnostic.py **3** | Lambert, cargas entregadas al solver, sección/reapertura/DOCX, filas iguales como acciones distintas y balance equivalente. Confirma un contrato manual, no automatización. |
| Exportación compartida | test_export_state_consistency.py **23**, test_memoria_docx.py **12** | Instantáneas vigentes, cambios de modo/sección/carga, entradas inválidas y contenido de documentos reales. |

**DOCX reales:** al finalizar quedaron 105 archivos .docx dentro del basetemp de pytest. No se usa ese número como cantidad de estudios únicos ni como cobertura por sí mismo; algunos tests generan otras salidas temporales que limpian al concluir. Se aprovecharon las comprobaciones de contenido y datos de renderizadores de la suite y se volvieron a leer cuatro documentos retenidos:

1. **Lambert** (test_lambert_explicit_tare_fix0/reliability.docx): 15 figuras; P1=6000, P2=4000 y q1 con x0=2000, L=8000 y q=0.65 kg/mm; máximo Rt=22200 kgf y reacción seleccionada Rt=9082,35294118 kgf.
2. **Histórico restringido** (test_immediate_docx_after_sect0): 9 figuras y «Deformación no respaldada: el perfil no acredita EI uniforme para los tres apoyos históricos…». El documento conserva equilibrio/DCL/V/M y flexión como controles separados; las pruebas verifican ausencia de campo/cifras de flecha restringida.
3. **Histórico respaldado** (test_supported_historical_docx0): 10 figuras y campos de flecha conservados conforme al contrato existente. No se confunden elásticos/precurvatura/total ni se modifica ese contrato.
4. **F11 actualizado sin redibujado** (test_current_docx_matches_scre0): «No cumple longitudinalmente», x=4000 mm, ala inferior F24, **FS=2,22714393361; U=1,30211611213**, coherente con el resultado vigente de la prueba.

**No hubo revisión visual en Word ni validación de paginación.** Offscreen y lectura de DOCX acreditan las comprobaciones de datos/contenido descritas; no apariencia en otro entorno o visor.

### 47.6. Lambert: contraste actual y límite de la conclusión

Para x_delantero=0 y **x_grupo fijo=12000 mm**, sin levante/Rp2:
- P1=6000 kgf en 3000 y P2=4000 kgf en 7000 → W=10000; M0=46 000 000 kgf·mm.
- Se agrega una única distribuida **5200 kgf en [2000,10000]**, centro 6000, q=0,65 kgf/mm → W=**15200**; M0=77 200 000.
- Referencia independiente: RB=M0/12000, RA=W−RB.

| Estado | RA [kgf] | RB [kgf] | Máximo del grupo |
|---|---:|---:|---:|
| Antes | 6166,666666667 | 3833,333333333 | 22200 kgf |
| Con distribuida | 8766,666666667 | 6433,333333333 | 22200 kgf |
| Incremento | **2600** | **2600** | Sin otro descuento |

Esperados y observados coinciden dentro de 1e−8 kgf / 1e−5 kgf·mm. La búsqueda normal, comprobada aparte, cambia x_t de 7700 a 8500; para el segundo caso publica RA=6117,647058824 y RB=9082,352941176 kgf. No se atribuye ese cambio al solver a geometría fija. Cambiar sección 450→600 y guardar/reabrir conserva cargas y selección. El DOCX permite reconstruir **6000+4000+8000×0,65=15200 kgf** y conserva el máximo independiente 22200.

**Límite explícito observado en ese DOCX:** «Verificación longitudinal incompleta», dominio [0,12000], estaciones 3–8 con posición o altura incompleta. El caso diagnóstico configura las dos primeras posiciones; no se completaron las restantes para producir una aprobación. Se acredita su balance de cargas y apoyos respecto de máximos, **no un cumplimiento resistente integral de Lambert**. La distribución uniforme de los 5200 es una referencia elegida de §46, no una distribución de masas del vehículo acreditada. Los 25500/3300/8500 siguen siendo datos del caso, no constantes generales ni operaciones automáticas del programa.

### 47.7. Inventario consolidado de los 16 hallazgos

«Cerrado» siempre significa el alcance demostrado que se indica; **10 cierres acotados, F03 mitigado y 5 abiertos**. Las pruebas diagnósticas que confirman una limitación no la convierten en corregida.

| ID | Estado | Alcance demostrado | Evidencia actual e histórica | Pendiente concreto |
|---|---|---|---|---|
| F01 | Cerrado acotado | ΔM=−C coherente con equilibrio, sin salto artificial de V; cuadratura por tramos corregida | Regresiones de pares, mecánica y 26 casos de cuadratura aprobados; §§15–16 | Conservar contrato y referencias; no extender este cierre a modelos EI no integrados. |
| F02 | Cerrado documental | README describe barrido real y candidato diagnóstico | Dos casos de botón/búsqueda aprobados; §42 y mapa §45 | No afirmar óptimo global ni contacto; mantener trazabilidad de la ruta activa. |
| F03 | **Mitigado por restricción** | Apoyos activos corregidos, opción explícita EI variable y retirada de deformación histórica no respaldada | §47.3/47.5, §§17/21–23/33 | Dos limitaciones matemáticas históricas siguen. Ampliar rutas exigiría modelo autorizado/compatibilidad; suspensión, asientos y precurvatura no se resuelven aquí. |
| F04 | Cerrado descriptivo | Explicación de levante según modo/configuración compartida por UI/DOCX | 16 regresiones aprobadas; §37 | No constituye modelo automático de contacto/suspensión. |
| F05 | Cerrado semántico | Etiquetas distinguen máximos, prescripciones, reacciones y cargas | Memoria/exportación y casos F07/F08/F14 aprobados; §19 | Mantener esa distinción; no atribuir peso/capacidad independiente donde faltan datos. |
| F06 | Cerrado en rutas comprobadas | Cifras, figuras y verificaciones desde una instantánea validada | 23 regresiones de estado/exportación y DOCX reales; §19 | Paginación visual y escenarios externos no examinados no quedan certificados. |
| F07 | Cerrado para contrato acordado | Sentido ascendente y máximos evaluados sin alterar fuerzas | Evaluador, dos búsquedas/UI/DOCX aprobados; §31 | No resuelve pérdida de contacto, suspensión ni redistribución; capacidad ausente sigue no acreditada. |
| F08 | **Abierto**, presentación corregida | q firmada y resultante/sentido claros; cero automático sin flechas | 31 regresiones aprobadas; §41 | Oficina Técnica debe decidir si admite acción ascendente de balance o solo carga adicional descendente. |
| F09 | Cerrado para gramática acordada | Entrada inválida no se transforma silenciosamente; decimales coma/punto y contratos internos preservados | Parser/delegado/UI y persistencia aprobados; §18 | Conservar separación entre entrada manual y números serializados; no acredita magnitudes físicas. |
| F10 | **Abierto**, información/contrato pendientes | Catálogo trazado; diagnósticos por espesor conservan la evidencia de limitaciones | 18 pruebas de trazabilidad y 34 diagnósticos aprobados; §§34–35/36.3 | Identificar producto/norma/certificado y rango resistente por pieza, decidir tratamiento fuera de rango/típicos. Fluencia sin reducir confirmada; no agregar otra reducción ni equiparar 12,5/12,7. No hay bloqueo general implementado. |
| F11 | Cerrado para flexión respaldada | Precisión numérica, búsqueda longitudinal con cobertura y vigencia inmediata F11-R1 | Evaluador/UI/R1/precisión aprobados; §§25/27/29 | No cubre cortante longitudinal, interacción o acreditación material de F10. Cobertura incompleta no aprueba globalmente. |
| F12 | **Abierto**, mejora documental completada | Mapa de entradas y consumidores; APIs separadas diferenciadas | §45; búsqueda real, panel y APIs PDF/check_sections ejecutados en suite | Confirmar usuarios externos/manuales antes de aislar o retirar implementaciones coexistentes. |
| F13 | Cerrado para **inicio negativo** | Ambas tablas rechazan x_inicio<0 y preservan fila/recuperación; exportación bloqueada ante invalidez | 42 regresiones aprobadas; §39 | **Definición del extremo derecho separada y pendiente** en rutas históricas; no introducir máximo universal ni debilitar EI variable. |
| F14 | **Abierto** para capacidad física | Rp2 carga descendente única, separada de reacciones; sin autocotejo de 100 % | 7 regresiones UI/equilibrio/DOCX aprobadas; §§43–44 | Decidir si solo se informa transferencia o se verifica enganche con capacidad independiente acreditada. No hay cálculo acoplado de ambas unidades. |
| F15 | Cerrado en búsqueda local afectada | Mejor evaluado/factible/diagnóstico separados, conserva mejoras posteriores y cancelación | 21 pruebas de optimizador y 3 UI aprobadas; §24 | No afirmar óptimo global ni alterar objetivos/recorridos sin otra tarea. |
| F16 | **Abierto** como limitación informativa | Balance manual trazable; no se reproduce duplicación automática de una entrada | Tres diagnósticos, Lambert/reapertura/DOCX de esta corrida; §46 | Decidir inventario manual frente a balance por componente; faltan inclusiones físicas/centros/distribuciones y relación con Rp2/levante. No detectar duplicados por igualdad numérica. |

### 47.8. Dictamen integrado y límites

**No se detectó una regresión nueva en esta ejecución.** No hubo fallos ni diferencias mecánicas que exigieran una corrección o reproducción focalizada adicional. Se mantienen los cierres acotados y la mitigación; no se convierten los dos xfail en aprobadas.

Están respaldados, dentro de los contratos y casos comprobados, el equilibrio y V/M, la selección de candidatos vigente, el modelo explícito compatible de EI variable, la retirada de deformación no respaldada, la clasificación de apoyos y la flexión con cobertura declarada, y la coherencia de UI/DOCX. La suite aprobada **no certifica seguridad estructural general**, propiedades materiales pendientes, suspensión/contacto, capacidad de enganche ni inventario real de masas.

El próximo paso requiere resolver un pendiente concreto con su información, no corregir un fallo nuevo inexistente: por ejemplo, el contrato de F10 y documentación por producto de §36.3 antes de acreditar propiedades/aprobaciones. Siguen sin respuesta/autorización implícita las decisiones de q negativa (F08), capacidad del enganche (F14), automatización de masas (F16), usos externos (F12) y dominio derecho (F13). No se implementa ninguna en esta etapa.


**Conservación final:** git status --short, diff --stat, diff --name-only y diff --check revisados; sin errores de whitespace. Los 23 modificados versionados y 48 sin seguimiento siguen siendo los iniciales. De 147 archivos registrados, 146 conservan exactamente su SHA-256; solo cambió este plan, que ya era un archivo sin seguimiento. Su contenido previo a §47 conserva exactamente el hash inicial. Se comprobó también el whitespace de la sección nueva, porque git diff --check no inspecciona archivos sin seguimiento. No se hicieron commit, push, merge ni rebase.

## 48. F10: aplicabilidad por pieza y alcance de la conclusión resistente — 2026-11-18

### 48.1 Contrato autorizado y versión

Esta etapa implementa el contrato confirmado por Oficina Técnica: una pieza puede cumplir **para el producto especificado** cuando una fuente aplicable respalda la fluencia utilizada para su forma, condición y espesor. La afirmación sobre el suministro real requiere además trazabilidad de la pieza/partida. Un valor típico sin respaldo adicional solo permite cálculo indicativo. No se exige un certificado de suministro para acreditar el diseño especificado ni se inventa uno para estudios anteriores.

Se trabaja sobre **main, HEAD f04813e71cc7817851c91b321874cd39fe46b1de**, con los cambios locales acumulados posteriores a §47: al comenzar había 23 archivos versionados modificados y 48 sin seguimiento. Se registraron SHA-256 de los 147 archivos versionados o sin seguimiento para separar la intervención propia. Se leyeron AGENTS.md, RTK y las skills locales RTK/Caveman; entorno `.venv`, Qt offscreen, bytecode y cacheprovider deshabilitados, temporales de pruebas fuera del repositorio. No se restaura el árbol ni se cambia de commit.

**Se conservan** catálogo, IDs, límites de espesor, fluencias, selección de materiales, geometría, fuerzas, solvers, FS requerido y persistencia. `sigma_adm_kgcm2` sigue conteniendo **fy sin reducir**; flexión conserva `FS = fy / |sigma|` y la comparación con el FS requerido, aplicada una sola vez. Cortante conserva `tau_adm = fy_alma / sqrt(3)` y su comparación histórica `FS_cortante >= 1`; no se impone allí un factor nuevo. El umbral de demanda de flexión de 10⁻⁹ kgf·cm y las tolerancias mecánicas/F11 no cambian.

### 48.2 Resolución común y piezas efectivas

Nuevo módulo independiente de Qt: `materials/applicability.py`, con `resolve_applicability`, `material_boundaries`, `thickness_dimension` y `assess_checks`. Separa identificación/fuente, cobertura de espesor y respaldo de la fluencia. Una coincidencia con `covers_thickness` o con la etiqueta histórica `MIN_GUARANTEED` no basta para acreditar el producto. La resolución no sustituye datos ni selecciona otro material.

Se reutilizan `sections/component_check.py` y el perfil de `sections/longitudinal_profile.py`: la aplicabilidad se resuelve para **cada rectángulo de producto antes de agrupar componentes**. Se conservan las tensiones y FS de cada pieza, además del resultado agrupado; una pieza respaldada que incumple no queda oculta por otra pieza sin respaldo en el mismo grupo.

| Pieza actual | Material vigente, sin reasignar | Espesor consultado |
|---|---|---|
| Ala superior / inferior principal | Selección independiente `top` / `bot` | Altura de cada chapa, por separado |
| Alma principal, incluidas las chapas de doble alma | Selección `web` | Ancho de **cada chapa**, no espesor total/equivalente |
| Piso | Selección `piso` | Espesor del piso |
| Alas/alma del bastidor lateral | SAE1010, como en el recorrido anterior | Espesor de cada rectángulo correspondiente |
| Refuerzo del bastidor | SAE1010, como antes | Espesor de la chapa de refuerzo |
| Chapón | SAE1010, como antes | Espesor del chapón mientras está activo |

En la sección I simple, los rectángulos representan la geometría idéntica de los largueros y se mantiene su multiplicidad resistente existente. En la sección compuesta están presentes los rectángulos de ambos largueros, incluidas las cuatro chapas de alma cuando corresponde. No se incorpora colaboración nueva ni se modifica la geometría.

`component_flex_checks(..., material_records=...)` agrega resolución y diagnóstico a los resultados numéricos existentes. El panel siempre pasa el catálogo explícito, incluso un mapa vacío si falta. Los llamadores analíticos que solo proporcionan escalares conservan el contrato numérico condicional; **ese contrato por sí solo no acredita un producto ni el suministro**. La aplicación no utiliza esa omisión como vía para aprobar un catálogo desconocido. Una discrepancia entre la fluencia utilizada y la del registro documentado también retira la acreditación.

### 48.3 Fuentes aceptadas y pendientes

Se reutiliza el contraste documental de §35, sin una investigación normativa nueva ni cambios del catálogo. La única combinación inequívoca actualmente revisada es **SSAB Strenx 900MC**, ID STR900MC, 3–10 mm, 9177,446 kgf/cm², fuente S3 de §35.3: [ficha de producto, Mechanical Properties y nota 1](https://www.ssab.com/en/brands-and-products/strenx/product-offer/900/mc). El evaluador exige coincidencia de ID, marca, grado, intervalo, valor y base con el registro revisado; no acredita un registro modificado solo por conservar el ID. Estos números actúan como comprobación documental; no reemplazan los números usados para calcular.

| Registro | Dictamen de diseño vigente / información que falta |
|---|---|
| STR900MC | Respaldado dentro de la fila revisada y con espesor positivo/finito. El suministro sigue sin acreditar. |
| STR700MC | Identidad D/E pendiente incluso para t <= 8 mm. Para t > 8 mm se añade la advertencia condicional de S1; el máximo de la fila sigue siendo 10 mm. No se aplica automáticamente 680 MPa ni se amplía el mínimo a 2 mm. |
| STR700PLATE | Producto E/F o norma/grado/condición de placa realmente especificados pendientes; no se identifica por semejanza. |
| MLC380/420/500 | Especificación por grado/producto y espesor pendiente. El rango comercial general de Ternium no acredita la fluencia. 12,7 mm sigue fuera de 12,5 mm. |
| F24/F36 | Producto y norma/edición/tabla aplicables pendientes. No se trasladan datos entre chapa, perfil y planchuela. |
| HDOX400/450/500 | Forma de suministro y respaldo adicional para usar una fluencia de diseño pendientes; el dato típico no se convierte en mínimo. Conservada también la discrepancia documental de HDOX400. |
| SAE1010 | Condición y propiedad garantizada pendientes; el dato típico sigue indicativo. Esto afecta también bastidor, refuerzo y chapón que lo usan actualmente. |
| DOMEX_PLACEHOLDER | Sin grado/fluencia; el lector sigue sin incorporarlo como material calculable. |

La tolerancia histórica de `covers_thickness`, 10⁻⁹ mm, se conserva; no equipara 12,5 y 12,7 mm. Faltas de identidad, alcance o garantía se comunican como motivos distintos aunque puedan coexistir. Ampliar la lista acreditada requiere revisar una fuente de producto aplicable; cambiar solamente una nota, un ID o un valor de estudio no acredita esa ampliación.

### 48.4 Resultado, cobertura y longitudinal

`assess_checks` publica:

- **No cumple** cuando existe al menos un incumplimiento respaldado. La falta de cobertura de otra pieza se mantiene visible.
- **Verificación incompleta** si no hay incumplimiento respaldado y falta alguna comprobación necesaria.
- **Cumple** solo si todas las piezas participantes están respaldadas y satisfacen el criterio vigente.

Se conservan geometría, solicitaciones, tensiones y FS numéricos. Los FS que dependen de fluencias sin respaldo se rotulan **indicativos**; no se usan para justificar una aprobación ni para afirmar un incumplimiento demostrado. Demanda nula sigue siendo una condición mecánica independiente: no acredita el material ni transforma una comprobación incompleta en cumplimiento. Se distingue también FS no disponible de cero real.

En `sections/longitudinal_check.py` la partición existente se amplía con los cruces afines del espesor de cada pieza con los límites del registro y con 8 mm para STR700MC. Se conservan eventos mecánicos, cambios geométricos, extremos de componentes y límites laterales. No cambia el algoritmo de raíces, cotas de Bernstein, refinamiento, presupuesto ni tolerancias de F11. La búsqueda sigue calculando extremos indicativos, pero un intervalo sin respaldo material no cuenta como cubierto para una aprobación longitudinal.

Se conservan por separado la menor condición numérica encontrada (`critical`, marcada indicativa cuando corresponde) y la peor condición respaldada comprobada (`verified_critical`). Un incumplimiento respaldado permanece visible con cobertura parcial. Los diagnósticos identifican pieza, material, espesor y punto o intervalo; la mera partición no acredita los tramos de STR700MC anteriores a 8 mm. Tampoco se extrapola geometría ni se cambia el dominio resistente.

### 48.5 UI, cortante local, DOCX y vigencia

`ui/section_check_panel.py` proporciona el mismo catálogo y dictamen a las verificaciones locales, longitudinales y tarjetas de exportación. El cache longitudinal incluye los registros de material; las conexiones de invalidación vigentes se conservan. Una edición válida o una reapertura mantienen las selecciones originales y recalculan el dictamen; no se guardan certificados ni resultados derivados nuevos.

El cortante local conserva su cálculo numérico y se condiciona por el respaldo de cada chapa del alma. No se convierte la comprobación local de cortante en una envolvente longitudinal. Tampoco la aprobación de flexión acredita apoyos, contacto, flecha o el conjunto del vehículo.

`services/memoria_calculo_docx.py` consume los dictámenes del panel y la evaluación común; detalla las piezas y motivos, rotula FS indicativos y retira las conclusiones positivas no acreditadas. En un caso mixto distingue el menor FS indicativo de la pieza respaldada que demuestra el incumplimiento. No se obtiene la demanda desde texto formateado ni se recalcula con un motor alternativo. El documento explicita: **«Alcance: diseño para el producto especificado. Suministro real no acreditado: falta trazabilidad de pieza o partida.»** No se amplía persistencia; una futura acreditación de recepción requeriría vínculo documental explícito con pieza/partida y alcance del documento, fuera de esta etapa.

### 48.6 Referencias y resultados observados

Para los tres DOCX de diseño se usa viga de dos apoyos 0/8000 mm y carga puntual central, dos largueros, ala de 127 mm y alma de 450 mm. Las propiedades de referencia se calculan mediante áreas rectangulares y ejes paralelos, no mediante el selector auditado; M = P L/4, convertido de kgf·mm a kgf·cm. FS requerido 2,9 configurable, sin fijarlo en producción.

| Caso | Resultado numérico conservado | Nuevo dictamen observado en UI y contenido DOCX |
|---|---|---|
| STR900MC, alas 3/8 in (9,525 mm), alma 1/4 in, P=1000 kgf | x crítico=4000 mm; FS=68,8560035478 | Cumple longitudinalmente; locales y cortante respaldados para diseño especificado; suministro no acreditado |
| MLC420, alas 1/2 in (12,7 mm), alma 1/4 in, P=1000 kgf | I=44183,51815213332 cm⁴; sigma=107,596683080577 kgf/cm²; FS=39,8042753492 | Verificación incompleta; FS indicativo; ala fuera de fila 12,5 mm y fuente por producto pendiente; cortante también incompleto por respaldo del alma |
| Ala superior MLC420 de 3/8 in; inferior/alma STR900MC; P=27542,40141913013 kgf, elegida analíticamente para FS inferior=2,5 | sigma=3670,9784 kgf/cm²; FS mínimo indicativo superior=1,16666663035; FS inferior respaldado=2,5 | No cumple con cobertura parcial; identifica el ala inferior STR900MC como incumplimiento respaldado, sin atribuir ese dictamen al menor FS indicativo |
| Alma STR700MC lineal de 6,35 a 15,875 mm en 0/8000 mm | Cruces independientes: t=8 en x=1385,82677165354; t=10 en x=3065,61679790026 mm | Intervalos diferenciados y diagnóstico de identidad pendiente, condición >8 y fuera de fila >10; no se acredita automáticamente ninguna banda |

Las referencias de F11 se conservan: sección constante x=4000 mm/FS=2,5 y altura lineal x≈2872,906267 mm/FS≈2,769242678. Con el F24 histórico siguen siendo contraejemplos numéricos a verificar solo estaciones, pero su conclusión de diseño pasa a incompleta/indicativa por F10. Los tests integrales de vigencia F11-R1 que necesitan un cumplimiento inicial real usan ahora STR900MC y espesores cubiertos, con nuevas referencias analíticas independientes; se conserva la secuencia de edición, entrada inválida y recuperación. No se cambia el criterio ni se relajan tolerancias.

Se mantiene la regresión de precisión F11 con sus demandas y números originales, separando comparación matemática del FS de acreditación del producto. Además se agregan dos casos STR900MC a ambos lados de FS=2,9 con diferencia de momento de ±0,0001 kgf·cm: ambos muestran «2.9», pero la clasificación interna y el DOCX distinguen correctamente cumplimiento e incumplimiento.

### 48.7 Pruebas, archivos propios y validación

Nuevo `tests/test_material_applicability.py`: 20 casos sobre fronteras, identidad/fuente, registros alterados, espesores por pieza (incluida doble alma y componentes opcionales), DOCX respaldado/incompleto/mixto, cruces 8/10 mm, precisión y transición/reapertura sin reasignar materiales. `test_material_thickness_diagnostic.py` mantiene las referencias y transforma las expectativas de la omisión en regresiones de retirada de aprobación. Las caracterizaciones del lector y la trazabilidad histórica del catálogo permanecen.

Archivos productivos propios: nuevo `materials/applicability.py`; ajustes en `sections/component_check.py`, `sections/longitudinal_check.py`, `ui/section_check_panel.py` y `services/memoria_calculo_docx.py`. Además de los dos tests anteriores, se adaptan expectativas/fixtures de `test_section_demand_precision.py`, `test_section_check_panel.py`, `test_study_storage.py`, `test_longitudinal_check_ui.py`, `test_longitudinal_closure_review.py`, `test_longitudinal_verification_diagnostic.py`, `test_equivalent_load_sign_diagnostic.py` y `test_ui_performance_regressions.py`. En F08 se conserva exactamente la carga, q, búsqueda y referencia de flechas, retirando únicamente la aprobación longitudinal del F24 histórico; en rendimiento se conserva el material y los tiempos, esperando el estado incompleto en vez del fondo verde. No se modifican xfail, catálogo, lector, perfil geométrico, solvers ni persistencia. Este plan se actualiza únicamente agregando §48.

Ejecuciones durante el desarrollo: la primera focalizada mostró 42 aprobadas/9 fallos por expectativas de aprobación anteriores; la ampliación mostró 202/44, luego 229/19. Se corrigió la presentación de FS ausente y se mantuvo el contrato anterior del error de chapón; las demás discrepancias se resolvieron cambiando explícitamente expectativas de acreditación o fixtures de cumplimiento (selección real de combo por `findData`, sin ampliar tolerancias). La ejecución relacionada final aprobó **248 pruebas**; trazabilidad más pruebas nuevas, **38**; después del ajuste del texto mixto, aplicabilidad más DOCX, **32**. Estos conteos son ejecuciones superpuestas, no se suman como pruebas distintas. Un primer intento integral se interrumpió deliberadamente para corregir el rótulo del caso mixto; no se presenta como validación completa.

La primera ejecución integral completada (`semi_beam_f10_integrated_rv4l8ltr`) dio **942 aprobadas, 8 fallos, 2 xfail**, sin omitidas ni XPASS. Siete fallos correspondían a las expectativas antiguas de F08/color de tabla descritas arriba; corregidas esas expectativas, las **31 pruebas F08** y las **5 de rendimiento UI** pasan. El octavo fue `test_section_geometry_only_rerenders_deflection_and_preserves_other_axes`: observó una pintura de canvas en vez de dos. Las **13 pruebas focalizadas de invalidación/canvas** pasan sin modificar código, tiempos ni expectativas. Durante esa primera ejecución hubo ejecuciones focalizadas simultáneas; una interferencia de planificación gráfica es una hipótesis, no una causa demostrada. La comparación mecánica de esa ejecución dio **62/62 idénticas**, sin cambios de candidato, fuerzas ni V/M.

Se repite la suite completa final sin otra ejecución de pruebas simultánea. Se usa `rtk proxy python -B -` para ejecutar un arnés con `pytest.main`, equivalente a:

```text
python -B -m pytest --noconftest -p no:cacheprovider --basetemp <temporal externo>/pytest -q --tb=short -ra --junitxml <temporal externo>/junit.xml
```

Se antepone `.venv/Scripts` al PATH, `QT_QPA_PLATFORM=offscreen`, `PYTHONDONTWRITEBYTECODE=1`; TMP/TEMP y MPLCONFIGDIR apuntan fuera del repositorio. `--noconftest` evita que el conftest local cree su temporal interno. El arnés conserva el mecanismo de §47: captura `beam_plot`, puntos, distribuidas y momentos antes del teardown de los 62 casos existentes, y V/M en 31 coordenadas; no cambia sus entradas ni la referencia. También conserva la lista de resultados, JUnit y hashes de archivos de entrada. El script reproducible queda en el temporal de validación, no en producción ni en tests del proyecto.

**Resultado final: 950 aprobadas, 0 fallidas, 0 omitidas, 2 xfail estrictos, 0 XPASS y 0 errores; 531,95 s; exit code 0.** Frente a §47 son 20 casos nuevos; no se eliminan pruebas ni se alteran xfail. Los dos xfail efectivos siguen en `test_reliability_stage1_mechanics.py`: `test_three_support_variable_ei_reactions_match_independent_reference` y `test_three_support_variable_ei_elastic_compatibility`. El test de pintura fallido en la primera integral pasa en esta repetición completa sin modificaciones; se conserva el incidente como limitación de reproducibilidad temporal, no como un defecto mecánico corregido.

**62/62 huellas idénticas** a `semi_beam_f03_scope_mechanical_0mgh2uot.json`, la referencia comparable de §47. Sin rutas faltantes/extra, errores de captura, cambios de candidatos ni diferencias en fuerzas, geometría o V/M. SHA-256 de la huella canónica y referencia: `97232e9007e88328741829637350c175530fc8cda448902af95ff468a767e157`. No se regenera ni modifica la referencia.

Evidencia final externa: `%LOCALAPPDATA%/Temp/semi_beam_f10_integrated_b_gwx7j2/`, con `summary.json`, `reports.json`, `junit.xml`, `comparison.json`, `mechanical.json`, `inputs_sha256.json` y `validation_runner.py`. La suite genera 111 DOCX temporales; las pruebas inspeccionan contenido y coherencia con la solución, incluidas las memorias respaldada, incompleta y mixta. Se revisó adicionalmente el contenido de las tres memorias focalizadas: 20 tablas y 8 imágenes por archivo, dictamen local/longitudinal correcto y alcance de suministro explícito. **No hubo revisión visual de paginación en Word.** Desde el inicio de la suite final solo cambió este plan; producción y pruebas corresponden exactamente a los hashes validados.

Conservación propia: 14 archivos preexistentes modificados (4 productivos, 9 tests y este plan), 2 nuevos (evaluador y tests). Los otros 133 de los 147 archivos iniciales conservan su hash; ninguno se elimina. Los 20 archivos protegidos revisados de solvers, catálogo, lector, geometría, persistencia, UI mecánica, AGENTS y xfail F03 permanecen idénticos al inicio. Se conserva exactamente el texto previo a §48. Estado final: 24 versionados modificados y 50 sin seguimiento, incluyendo los cambios históricos; esas cantidades no se atribuyen completas a esta etapa. `git status --short`, `git diff --stat`, `git diff --name-only` y `git diff --check` revisados; sin errores de whitespace. También se revisaron sintaxis AST y whitespace de los archivos Python propios y de §48, incluidos los sin seguimiento.

### 48.8 Estado y límites

**Tratamiento funcional F10 implementado para diseño: no se acredita una conclusión dependiente de material sin respaldo.** El hallazgo no se declara cerrado respecto de completar/verificar el catálogo ni del suministro real. Los documentos pendientes de §35.5/§36.3 siguen pendientes; el contrato de uso ya fue autorizado y aplicado. No se han cambiado valores resistentes para obtener aprobación, ni convertido rangos comerciales históricos en garantías.

Se conservan F03 mitigado con sus dos xfail matemáticos, F07/F11/F15 en sus alcances, y las decisiones abiertas de F08, F12, F14, F16 y extremo derecho F13. Próximo paso: incorporar documentación aplicable a los productos realmente usados —en particular producto/norma de F24/F36, especificación MLC y confirmación STR700MC D/E— antes de acreditar más combinaciones. Una recepción certificada es otro alcance y no se infiere de guardar o reabrir un estudio. No se hizo commit, push, merge ni rebase.

## 49. F10: evidencia documental de planchuelas Acindar F36 para Lambert — 2026-11-18

### 49.1 Alcance, fuente localizada y método de cotejo

Actualización exclusivamente documental sobre `main`, HEAD `f04813e71cc7817851c91b321874cd39fe46b1de`. Estado inicial: 24 archivos versionados modificados y 50 sin seguimiento, incluidos este plan, las correcciones anteriores y archivos ajenos. Se registraron hashes de los 149 archivos versionados o sin seguimiento. Se aplicaron AGENTS.md y skills RTK/Caveman; contexto limitado a F36, certificados y trazabilidad por ala. No se modifica el catálogo ni se habilita una nueva combinación en el evaluador.

Se localizaron los originales escaneados en el PDF externo **`LCM tren retractil bitren/Certificado de calidad/Certificados de calidad de material.pdf`**, relativo al Escritorio del entorno revisado. Tiene nueve páginas; SHA-256 `40e39aeb26a792d8759a4b1f04d8d993a9054fbd0b6be226e3abc2dc8cb4a59d`. Los tres certificados Acindar ocupan las páginas 1–3, cada uno rotulado internamente `1/1`. No se incorporó el PDF ni sus imágenes al repositorio. Las demás páginas no se utilizan para acreditar F36.

`pdftotext -layout` no recupera el texto de esas tres páginas escaneadas. Se renderizaron con `pdftoppm` en un temporal externo y se **cotejaron visualmente** número, Material/Tipo, columna **Min** de **TENSION FLUE**, unidad **MPa**, colada, encabezado y observaciones. Se amplió además el encabezado de la página 1 para resolver el código del producto. Es inspección de las copias disponibles, no autenticación de firma ni comprobación de una pieza física.

### 49.2 Transcripción comprobada y alcance de las normas

Emisor visible en los tres documentos: **ACINDAR Industria Argentina de Aceros S.A., Grupo ArcelorMittal**. Los tres indican «Certificamos a solicitud de: … LAMBERT REMOLQUES S. R. L.». La compra para Lambert fue informada por Oficina Técnica; el destinatario del certificado no demuestra por sí solo qué ala fabricada recibió ese material.

| Certificado (sin ceros iniciales) | Página PDF / fecha | Código leído en Material/Tipo | Producto y dimensiones nominales [mm] | TENSION FLUE / Min / Un | Colada | Lotes consignados |
|---|---|---|---|---|---|---|
| 3514164 | 3 / 27.10.2026 | 164696 | PLA F36 1RA; 127,0 × 12,7 × 9600 | 355,000 MPa | 37226 | 1126043722, 1126043724, 1126043725 |
| 3514165 | 2 / 27.10.2026 | 200241 | PLA F36 1RA; 127,0 × 15,9 × 9400 | 355,000 MPa | 37325 | 1126043112, 1126043114, 1126043116 |
| 3508685 | 1 / 07.10.2026 | **27276R** | PLA F36 1RA; 127,0 × 19,0 × 14500 | 345,000 MPa | 37229 | 1126042663, 1126042664, 1126042668, 1126042674, 1126042675, 1126042676, 1126042677, 1126042681, 1126042682, 1126042683, 1126042686, 1126042692 |

**Diferencia frente a la referencia aportada:** para 3508685 se había indicado código `272768`; la ampliación del original permite leer **`27276R`**. Se conserva esta discrepancia explícita: confirmar el código en la documentación comercial antes de usarlo como identificador automatizado. Coinciden el certificado, dimensiones, mínimo de fluencia y colada. No se encontró ilegibilidad en esos campos de los tres originales.

Lectura común, comprobada en las tres páginas:

- Campo **Norma** del encabezado: `IRAM IAS U500 - 657 - F36`.
- Recuadro de sello: declara conformidad del producto con `IRAM-IAS U 500-657`.
- **Observaciones:** atribuyen a `IRAM-IAS U-500-503 Grado F36` las **características mecánicas y composición química**, y a `IRAM-IAS U-500-657` las **tolerancias dimensionales**. Esta distinción del propio certificado se conserva; no se cita solamente U500-657 como fuente de la fluencia.
- No consta año/edición de ninguna de las dos normas. Tampoco se identifica explícitamente una condición metalúrgica o tratamiento de suministro. `PLA F36 1RA` se conserva como designación literal; no se convierte `1RA` en una condición metalúrgica supuesta. Esos datos quedan pendientes para una especificación de diseño general.

Los valores 355/345 están en la columna **Min**, no son resultados medidos individuales de tracción ni promedios de colada. La tabla también muestra TENSION ROT Min/Max 490/630 MPa y alargamiento mínimo 22 %, pero esta etapa no los incorpora al programa. El documento certifica conformidad del material identificado; no aporta una tabla general de intervalos de espesor ni un rango comercial completo. Las normas se registran tal como figuran en la fuente, sin afirmar que se haya inspeccionado su texto normativo o edición.

### 49.3 Contraste con la fila F36 y separación de geometría

La fila actual `src/semi_beam/data/materials_kgcm2.txt:19` mantiene ID F36, intervalo histórico 3–100 mm, base `NOMINAL_BY_STANDARD` y **3619,993 kgf/cm² de fluencia sin reducir**. Los certificados no acreditan ese intervalo completo, otros productos F36, chapas cortadas ni perfiles distintos de estas planchuelas.

Conversión independiente mediante aritmética decimal y definición de kgf: `1 kgf = 9,80665 N`, por tanto `1 kgf/cm² = 0,0980665 MPa`. No se introduce reducción ni FS adicional.

| Certificado / producto | Mínimo [MPa] | Conversión independiente [kgf/cm²] | Contraste con 3619,993 kgf/cm² |
|---|---:|---:|---|
| 3514164 / 164696 | 355 | 3619,992556071645 | Coincide al redondeo de tres decimales de la fila: 3619,993 |
| 3514165 / 200241 | 355 | 3619,992556071645 | Misma coincidencia para este producto identificado |
| 3508685 / 27276R | 345 | 3518,020934773852 | La fila supera el mínimo en 101,972065226148 kgf/cm², aproximadamente 2,898563 % |

La conversión inversa de la fila da **355,0000435345 MPa**; la pequeña diferencia frente a 355 procede de su representación decimal. La diferencia frente a 345 MPa es aproximadamente **10 MPa**, no redondeo. Para una misma tensión no nula, el FS calculado con la fila es aproximadamente 1,028985633 veces el obtenido con 345 MPa; eso no demuestra por sí solo un cambio de cumplimiento de un estudio concreto. **El certificado de 19,0 mm no respalda utilizar 355 MPa por ser F36.** No se sustituye la fluencia ni se interpola una ley entre los tres espesores.

| Nominal comercial del certificado | Selección en pulgadas, si es la empleada en el estudio | Geometría exacta del modelo [mm] | Diferencia que debe conservarse |
|---|---|---:|---|
| 12,7 mm | 1/2 | 12,700 | Coincidencia exacta de la conversión |
| 15,9 mm | 5/8 | 15,875 | Nominal comercial 0,025 mm mayor |
| 19,0 mm | 3/4 | 19,050 | Modelo 0,050 mm mayor que el nominal comercial |

No se alteran dimensiones, tolerancias ni `covers_thickness`. La mención de una norma de tolerancias dimensionales no permite inventar aquí sus valores ni acreditar automáticamente la equivalencia entre nominal comercial, selección del modelo y medida de una pieza. Oficina Técnica debe identificar qué producto se especifica y justificar la geometría adoptada; el certificado no es una medición de espesor de cada ala terminada.

### 49.4 Diseño especificado frente a trazabilidad de cada ala

El recorrido vigente distingue las alas antes de agrupar: `sections/component_check.py:13–34` relaciona `*_ala_sup` con `material_ids['top']` y `*_ala_inf` con `material_ids['bot']`; utiliza cada espesor geométrico. En `component_flex_checks`, cada rectángulo se remite a `resolve_applicability` antes de la conclusión agregada. `materials/applicability.py:33–68` no acredita actualmente F36: el ID genérico no identifica producto/forma/condición y fuente aplicable. No se modifica esa regla en esta etapa documental.

`ui/section_check_panel.py:940–961,2296–2315` obtiene y guarda las selecciones `material_top`, `material_bot`, `t_top_in` y `t_bot_in`; no registra proveedor, código de planchuela, norma/edición, certificado, lote ni colada. No se ha aportado un estudio/plan de fabricación que asigne estos tres certificados a alas determinadas. No se infiere esa asignación por grado, ancho o espesor.

| Pieza del modelo | Qué identifica hoy el estudio | Dato pendiente para el diseño especificado | Vínculo pendiente para el suministro real |
|---|---|---|---|
| Ala superior (`top`, `*_ala_sup`) | ID F36 y espesor elegido para esa ala | Producto/código exacto y fuente aplicable, forma de planchuela y geometría adoptada; aclarar edición/condición no explicitadas. Elegir justificadamente el producto, sin asignar un certificado por semejanza dimensional | Identificación del ala física y larguero, registro de corte/fabricación o equivalente que enlace la pieza con lote, colada y certificado de recepción |
| Ala inferior (`bot`, `*_ala_inf`) | ID F36 y su espesor independiente | Misma identificación, **independiente del ala superior**; si corresponde a 19,0 mm, el mínimo documental de 345 MPa no acredita el fy de la fila | Su propio enlace pieza → producto/lote → colada → certificado; no heredar la colada del ala superior ni de otra pieza |

Si un rol del estudio representa más de una pieza física, el enlace documental debe cubrir cada pieza fabricada. Los certificados identifican lotes/coladas del suministro descrito, pero no acreditan la asignación posterior a una unidad o larguero específico. Un registro de recepción/corte puede dar ese enlace fuera de la aplicación; guardarlo dentro requeriría un alcance de producto/persistencia separado, no autorizado aquí.

**Dictamen conservado de §48:** con solo «F36» en el estudio, los FS dependientes siguen siendo indicativos y la cobertura es incompleta, tanto local como longitudinal y DOCX. Si otra pieza respaldada incumple, se mantiene **«No cumple» con cobertura parcial**; la carencia de trazabilidad o de aplicabilidad de F36 no oculta ese incumplimiento. Estos tres certificados no cambian automáticamente la selección, la aprobación del diseño ni la acreditación del suministro de estudios anteriores.

### 49.5 Validaciones, evidencia reutilizada y pendiente

- **Ejecutado en esta etapa:** estado Git, rama y HEAD; lectura de AGENTS/skills, §§35/48, catálogo, identificación de alas y resolver; localización del PDF mediante `rg --files`; `rtk proxy pdfinfo`, `rtk proxy pdftotext -layout` y `rtk proxy pdftoppm`; inspección visual de las tres páginas y ampliación del código 27276R. Los mínimos, unidades, coladas y productos se cotejaron individualmente; la discrepancia del código se informa en §49.2.
- **Conversión ejecutada:** `rtk proxy python -B -` con `decimal.Decimal`, sin importar el selector auditado; confirma las dos coincidencias a tres decimales, la diferencia de 345 MPa, la conversión inversa y 1/2, 5/8, 3/4 pulgadas. No se alteran tolerancias para igualar espesores nominales.
- **Conservación:** único cambio propio, adición de §49 a este plan previamente sin seguimiento. Se verifica el prefijo documental anterior byte a byte mediante SHA-256 y que los otros 148 archivos conservan sus hashes; también se conserva el hash del PDF externo. `rtk git status --short`, `rtk git diff --stat`, `rtk git diff --name-only` y `rtk git diff --check`, más revisión del bloque añadido porque Git no incluye este archivo sin seguimiento en su diff ordinario. Sin modificaciones de producción, catálogo, pruebas o originales y sin fotos copiadas al repositorio.
- **Evidencia histórica reutilizada, no reejecutada:** contrato de §35; resolución por pieza, propagación UI/DOCX y conservación de incumplimientos respaldados de §48. La suite histórica de §48 dio 950 aprobadas y dos xfail, con 62/62 huellas mecánicas iguales. Es evidencia histórica del comportamiento conservado, no una ejecución nueva atribuida a esta revisión. No se ejecuta pytest ni se generan DOCX por esta adición exclusivamente documental.

**Estado:** se incorpora evidencia específica de tres suministros, sin cerrar F10 respecto del catálogo y la trazabilidad. Quedan pendientes la confirmación del código comercial 27276R frente a 272768 aportado, edición/condición no explicitadas y, para cada ala, la especificación inequívoca de producto y su enlace físico a lote/colada. Los productos 164696 y 200241 tienen mínimos coincidentes con la fila; el producto de 19,0 mm exige una decisión separada si se quisiera incorporar su menor fluencia al modelo. No se extrapola este respaldo a todos los usos del ID F36. No se hizo commit, push, merge ni rebase.

## 50. F10: criterio de diseño aprobado para alas de planchuela F36 de 127 mm — 2026-11-18

### 50.1 Decisión y alcance

Oficina Técnica **autorizó explícitamente** aplicar, mediante la selección existente de material y espesor de cada ala, 355 MPa sin reducir a 1/2 y 5/8 pulgadas, y 345 MPa a 3/4 pulgadas. Esta decisión resuelve el criterio de diseño pendiente de §49 para esas alas; no atribuye una colada a una pieza ni acredita otros productos F36. Se conserva §49 como registro de la evidencia documental, incluido el código leído 27276R y los datos de suministro pendientes.

Estado inicial comprobado: `main`, HEAD `f04813e71cc7817851c91b321874cd39fe46b1de`, 24 archivos versionados modificados y 50 sin seguimiento. Se registraron hashes de 149 archivos preexistentes y se leyeron AGENTS.md, skills RTK/Caveman, §§48–49, catálogo, perfil, resolución de aplicabilidad, verificador por componentes, búsqueda longitudinal, panel y exportador. No se restauró ni cambió de commit el árbol.

| Pieza y material | Selección nominal del estudio | Geometría conservada [mm] | Fluencia efectiva sin reducir | Referencia independiente a sigma=120 MPa; FS requerido=2,9 |
|---|---|---|---|---|
| Cada ala superior o inferior F36, ancho 127 mm | 1/2 in | 0,5 ×25,4 = 12,7 | 355 MPa ≈3619,992556071545 kgf/cm² | FS=355/120≈2,958333333333; cumple ese control |
| Cada ala superior o inferior F36, ancho 127 mm | 5/8 in | 0,625 ×25,4 = 15,875 | 355 MPa ≈3619,992556071545 kgf/cm² | FS≈2,958333333333; cumple ese control |
| Cada ala superior o inferior F36, ancho 127 mm | 3/4 in | 0,75 ×25,4 = 19,05 | 345 MPa ≈3518,020934773755 kgf/cm² | FS=345/120=2,875; no cumple ese control |

Los valores internos reutilizan `materials/material_db.py::MPA_TO_KGCM2` (10,197162129779); su diferencia relativa respecto de la conversión decimal exacta de §49 es aproximadamente 2,8·10⁻¹⁴. No se redondea la fluencia a tres decimales antes de verificar. Tampoco se convierte 15,875 en 15,9 ni 19,05 en 19,0 para calcular geometría o elegir una banda. Las expresiones en coma flotante se comparan con las mismas multiplicaciones de la geometría, **sin tolerancia de admisión**: un vecino representable del espesor seleccionado no entra en la regla. No se crea una función interpolada ni un intervalo de fy entre tamaños.

### 50.2 Recorrido único de fluencia efectiva

- `materials/applicability.py::resolve_applicability` incorpora el ancho de pieza opcional y `effective_fy_kgcm2` en su resultado. La regla está únicamente allí: ID F36, ancho exactamente 127 mm y uno de los tres espesores exactos para los rectángulos de ala principal `base_ala_sup/inf` o `viga_izq/der_ala_sup/inf`. Registra la decisión de Oficina Técnica y §§49–50 como fuente de diseño; conserva validaciones de datos y el diagnóstico del resto de combinaciones.
- `sections/component_check.py::component_flex_checks` transmite ancho y espesor reales; utiliza fy efectivo antes de agrupar, en el FS por pieza, FS respaldado y propiedades resistentes derivadas del componente. Las alas superior e inferior pueden tener espesores/fluencias distintos sin compartir la cifra global F36. Tensiones, inercia y geometría no cambian. Los llamadores analíticos sin registros de material conservan su contrato escalar condicionado, sin acreditación de catálogo.
- `sections/longitudinal_check.py` recibe las mismas fluencias por pieza para los candidatos y para los numeradores de utilización acotados, incluido el término que representa el piso numérico de tensión existente, cuyo valor no cambia. No se cambia Bernstein, raíces, refinamiento, tolerancias ni criterio de aceptación. Los espesores de ala y su ancho son constantes globales en el perfil vigente: no aparecen nuevas fronteras longitudinales por esta regla discreta. Las variaciones longitudinales existentes del alma y sus particiones conservan su tratamiento.
- `ui/section_check_panel.py` reutiliza la evaluación por componente para las magnitudes auxiliares de las fibras superior/inferior y las tarjetas de exportación. El selector de ala F36 dice «F36 - fluencia por pieza»; su tooltip consulta el resolver común y muestra la fluencia efectiva sin reducir y el alcance de suministro. Conserva el ID seleccionado. El piso conserva su selección/cifra histórica. El DOCX ya consume esas mismas tarjetas y resultado longitudinal: no requiere otra regla ni una modificación del generador.

Se mantiene `FS = fy / |sigma|` y la comparación con el FS requerido vigente, **una sola vez**. No cambian cortante del alma, materiales seleccionados, cargas, reacciones, V/M, deformaciones ni solvers. La fila global F36 sigue siendo 3619,993 kgf/cm² con su rango histórico, íntegramente conservada. Piso F36, otras piezas, anchos y tamaños no autorizados siguen indicativos donde ya lo eran.

### 50.3 Estudios existentes, cobertura y suministro

Al recalcular un estudio existente con F36 en un ala y el tamaño autorizado se aplica la decisión de diseño, sin reselección, certificado ni migración. No se añaden campos persistidos. La reapertura usa los mismos IDs y cadenas de espesor del esquema vigente. El cambio esperado respecto de §48 es la acreditación de estas alas y, para 3/4, el uso de la menor fluencia; no una modificación del equilibrio.

Con alma STR900MC de 1/4 in y las dos alas F36 autorizadas, el caso de referencia de dos apoyos 0/8000 mm, carga central y altura de alma 450 mm puede tener cobertura completa. Si el alma conserva F24 pendiente, las alas de 355 MPa a 120 MPa no permiten acreditar toda la sección: **Verificación incompleta**. Con alas de 345 MPa a esa tensión se conserva **No cumple** con cobertura parcial. El mismo dictamen debe aparecer localmente, en flexión longitudinal y en DOCX. Demanda nula no acredita una pieza pendiente.

El mensaje «Suministro real no acreditado: falta trazabilidad de pieza o partida» permanece. La aprobación de diseño no confirma que un ala fabricada procede de una colada particular. Fuera del alcance continúan F36 de otros tamaños/anchos/componentes, la documentación general del catálogo pendiente de §35 y la recepción de piezas/partidas. No se exige resolver esos pendientes para aplicar la decisión de diseño aquí autorizada.

### 50.4 Regresiones y validación

Nuevo `tests/test_f36_flange_design.py`: 29 casos con referencias independientes. Cubre los tres tamaños y ambos signos del momento a sigma=120 MPa; vecinos inmediatos de cada espesor; ancho y roles fuera de alcance; tamaños comerciales 15,9/19,0 excluidos; alas de distinto espesor con inercia calculada por áreas rectangulares y ejes paralelos; piso F36 y demanda nula; cinco casos UI/longitudinal/DOCX completos o parciales; reapertura de `.sbeam` sin metadatos nuevos; precisión de FS y cota de utilización. Los DOCX se generan e inspeccionan realmente en temporales externos, incluidas sus tablas de fluencia/estado y conclusión de la sección central. No se declara revisión visual de paginación en Word.

Se adapta una expectativa de `test_material_thickness_diagnostic.py`: el ala inferior F36 de 1/2 ahora queda respaldada y usa 355 MPa convertidos sin el redondeo global anterior; las otras cinco piezas conservan exactamente sus valores y pendientes. No se relajan tolerancias, xfail ni esperados mecánicos. Las comprobaciones independientes usan `1 kgf/cm² = 0,0980665 MPa`; tolerancia relativa 2·10⁻¹³ para conversión/aritmética, sin trasladarla a selección dimensional ni clasificación resistente.

Primera focalizada: 77 aprobadas y seis fallos, cinco por esperar punto en vez de la coma de presentación del DOCX y uno por la expectativa histórica del ala F36. Ajustadas esas expectativas, la ampliación de materiales, sección, precisión, longitudinal y persistencia dio **251 aprobadas**. Al agregar el tooltip se detectó y corrigió una conversión de la cadena fraccionaria del combo mediante el parser existente; luego se corrigió una expectativa de formato del propio test (tooltip usa punto, DOCX coma). Última focalizada de F36 y aplicabilidad, con reapertura real: **49 aprobadas**. Son ejecuciones superpuestas; sus conteos no se suman como tests distintos.

Suite completa ejecutada mediante `rtk proxy python -B -`, con el arnés de §48 y opciones equivalentes a `python -B -m pytest --noconftest -p no:cacheprovider --basetemp <temporal externo>/pytest -q --tb=short -ra --junitxml <temporal externo>/junit.xml`. Se usan `.venv`, `QT_QPA_PLATFORM=offscreen`, `PYTHONDONTWRITEBYTECODE=1` y TMP/TEMP/MPLCONFIGDIR externos; `--noconftest` evita la creación del temporal interno del proyecto. No hubo pruebas simultáneas durante la integral.

**Resultado: 979 aprobadas, 0 fallidas, 0 omitidas, 2 xfail estrictos, 0 XPASS y 0 errores; 528,55 s; exit code 0.** Son 29 pruebas nuevas respecto de las 950 de §48. Los xfail efectivos conservados son `test_three_support_variable_ei_reactions_match_independent_reference` y `test_three_support_variable_ei_elastic_compatibility`, ambos en `tests/test_reliability_stage1_mechanics.py`; no se cambia su evidencia matemática.

**62/62 rutas mecánicas idénticas**, capturadas durante esa misma suite, contra la referencia existente `semi_beam_f03_scope_mechanical_0mgh2uot.json`: sin diferencias, rutas faltantes/extra ni errores de captura. SHA-256 canónico de referencia y resultado: `97232e9007e88328741829637350c175530fc8cda448902af95ff468a767e157`. Se conservan candidatos, fuerzas, geometría y V/M; no se regenera la referencia para acomodar resultados.

Evidencia externa: `%LOCALAPPDATA%/Temp/semi_beam_f36_integrated_d66fn05j/`, con arnés, hashes de entradas, resultados por test, JUnit, resumen y comparación mecánica. La suite generó **116 DOCX** externos. La focalizada final quedó en `semi_beam_f36_final_focus_y_gkeyel/`: se inspeccionaron además sus cinco DOCX F36, cada uno con diez imágenes. Las tablas centrales muestran sigma=1223,66 kgf/cm², fy=3619,99/3518,02 y FS=2,958/2,875 según corresponda; las conclusiones locales y longitudinales son las descritas en §50.3. Se verificó contenido, no paginación visual en Word. Desde el inicio de la suite solo cambió este plan; producción y tests finales coinciden con los hashes ejecutados.

**Archivos propios:** cuatro productivos preexistentes (`materials/applicability.py`, `sections/component_check.py`, `sections/longitudinal_check.py`, `ui/section_check_panel.py`), adaptación focalizada de `tests/test_material_thickness_diagnostic.py`, nuevo `tests/test_f36_flange_design.py` y esta adición al plan. El exportador, solvers, catálogo, perfil geométrico, persistencia, dependencias y xfail permanecen sin modificaciones propias. Los otros **143 archivos iniciales** conservan sus hashes; ninguno se elimina. Se conserva byte a byte el plan anterior a §50. Estado final acumulado: 24 versionados modificados y 51 sin seguimiento; no se atribuyen todos a esta etapa.

Se revisaron `rtk git status --short`, `rtk git diff --stat`, `rtk git diff --name-only` y `rtk git diff --check`, AST de los seis archivos Python propios y whitespace del bloque documental nuevo y Python nuevo. Sin errores de sintaxis o whitespace. Como los módulos comunes y el plan ya estaban sin seguimiento, se complementa el diff Git con hashes y lectura de los cambios propios. Los avisos Git sobre conversión futura LF/CRLF no constituyen modificaciones ejecutadas ni errores del chequeo.

**Estado final:** criterio de diseño implementado y validado para las alas F36 de 127 mm y los tres tamaños autorizados. F10 continúa abierto para los demás productos/tamaños/piezas y para la trazabilidad del suministro real; no se infieren certificados ni se condiciona este diseño autorizado a una nueva aprobación. Se mantienen los estados de los otros hallazgos. No se hizo commit, push, merge ni rebase.

## 51. F08, F10, F12, F14 y F16: controles comunes, aislamiento y trazabilidad — 2026-11-19

### 51.1 Alcance autorizado y estado encontrado

Se trabaja sobre `main`, HEAD `f04813e71cc7817851c91b321874cd39fe46b1de`, sin restaurar ni cambiar de commit. El registro inicial comprende 24 archivos versionados modificados y 52 sin seguimiento; incluye correcciones anteriores, documentación, estudios, ejecutable y backup ajenos a esta etapa. La comparación propia utiliza hashes iniciales, además del diff Git, porque varios módulos y tests ya estaban sin seguimiento. Se preservan los registros históricos de este plan.

Decisiones recibidas de Oficina Técnica en esta etapa:

- **F08: «q siempre es descendente».** Se conserva la solución matemática de q negativa y su exportación diagnóstica; no se la acredita como diseño físicamente admisible. La regla ascendente de F07 sigue correspondiendo a apoyos.
- **F16: inventario manual confirmado.** Se registran procedencia de tara, geometría de referencia y pesos incluidos, sin generación automática por componentes.
- **F14:** se autoriza un control parametrizable con máximo vertical independiente, procedencia y condición identificables. La falta de ficha del enganche real no impide implementar el control; sí impide acreditar físicamente esa unidad.

No se repite el estudio paramétrico del Porta. No se cambian cargas, ecuaciones, recorridos de búsqueda, solvers, catálogo, factores resistentes, selección de materiales ni xfail históricos.

### 51.2 F08: dictamen de q, compartido por pantalla y DOCX

`services/equivalent_load_description.py::assess_equivalent_load` clasifica el valor numérico antes del formato: positiva → descendente compatible respecto del sentido; cero → sin carga adicional; negativa → **incompatible con el contrato de diseño**; `None` → no aplicada; no finito → dato inválido. No incorpora tolerancias de signo ni modifica q.

`describe_equivalent_load`, ya compartido por UI y DOCX, comunica la resultante del tramo efectivo y agrega ese dictamen. Para q negativa mantiene la intensidad firmada, el sentido ascendente y la advertencia: «Resultado matemático diagnóstico; no constituye una solución físicamente admisible». La ausencia de tramo en un llamador antiguo impide informar resultante, pero no oculta la incompatibilidad de una q negativa. Cero sigue sin flechas; las distribuidas manuales de cargas reales no se reclasifican como q automática.

Se conservan las referencias independientes de `test_equivalent_load_sign_diagnostic.py`: L=1000 mm, Rp1=Rt=100 kgf, P=100/200/300 kgf en 500 mm producen q=0,1/0/−0,1 kgf/mm y x_t=1000 mm, con los mismos residuos y V/M. Sus expectativas descriptivas pasan a exigir la política aprobada en UI y DOCX reales. `test_design_traceability.py` agrega los estados y q=−10⁻¹⁶ para comprobar que el redondeo no concede aceptación. No se impide calcular/exportar un diagnóstico ni se afirma aprobación estructural del conjunto cuando q>0.

### 51.3 F10: revisión primaria y documentos concretos pendientes

Se reutilizan la resolución por pieza, las fronteras de aplicabilidad y la propagación local/longitudinal/DOCX de §§48–50. **Ninguna nueva combinación ambigua quedó acreditada por la búsqueda documental de esta etapa.** No se cambian valores, intervalos, criterios ni la regla aprobada de alas F36 de 127 mm (355 MPa a 1/2 y 5/8; 345 MPa a 3/4). STR900MC mantiene el respaldo específico existente. Tampoco se convierte una fluencia típica en mínima.

Cambio concreto: `materials/documentation.py::required_evidence` identifica por ID el documento faltante; `materials/applicability.py` incorpora ese diagnóstico a la evaluación común existente. Se ve por pieza en flexión local, cortante local del alma, intervalos longitudinales y memoria. No añade una segunda fuente de fluencia. La falta de respaldo sigue dando verificación incompleta o, cuando otra pieza respaldada incumple, **No cumple con cobertura parcial**.

| ID / prioridad | Fuente primaria consultada y alcance observado | Documento o identificación que falta para acreditar la combinación |
|---|---|---|
| **F24, alma del Porta** | El ID no distingue chapa de planchuela/perfil ni edición/condición. No se obtuvo una tabla primaria completa aplicable que justifique automáticamente el valor histórico. El catálogo industrial de Acindar localizado no pudo leerse como documento técnico completo mediante el acceso disponible. | Identificar fabricante, producto y forma de la chapa; especificación aplicable y edición (distinguir IRAM/IAS U 500-42 de U 500-503, sin intercambiar formas), condición de suministro y tabla de fluencia mínima por espesor. Para recepción: certificado y enlace de cada chapa a partida. Los espesores del caso Porta no identifican por sí solos el producto. |
| **SAE1010, chapón del Porta** | [SAE J403, revisión 2014-06](https://saemobilus.sae.org/standards/j403_201406-chemical-compositions-sae-carbon-steels) identifica composiciones químicas; [SAE J401, 2000-04](https://saemobilus.sae.org/standards/j401_200004-selection-use-steels) distingue designación química de propiedades mecánicas. La revisión enlazada [J403_202402](https://saemobilus.sae.org/standards/j403_202402-chemical-compositions-sae-carbon-steels) no fue accesible para leer su contenido completo. | Especificación del fabricante para chapa laminada en caliente, forma/condición y espesor real, con fluencia **mínima garantizada** que respalde el valor utilizado (180 MPa históricos). La designación química no basta. Certificado y trazabilidad del chapón para suministro real. |
| F36 fuera de las alas aprobadas | Se conservan certificados y decisión específica de §§49–50; no se extienden a piso, otras piezas, anchos o espesores. | Identificación de producto/forma, edición/condición, tabla aplicable y vínculo al diseño. El enlace pieza–partida sigue separado de la decisión aprobada para las alas. |
| MLC380/420/500 | [Ternium Argentina, laminados en caliente](https://ar.ternium.com/es/productos/aceros-planos/laminados-en-caliente): rango **comercial general** 2–12,50 mm. Las noticias primarias de [MLC420](https://ar.ternium.com/es/novedades/noticias/se-probo-el-bitren-en-planta-ensenada--03625179719) y [MLC500](https://ar.ternium.com/es/novedades/noticias/expoagro--10732855718) no aportan una tabla resistente por espesor. | Especificación vigente por grado exacto, producto, forma y condición; rango resistente y mínimo garantizado. No se amplía 12,5 a 12,7 mm ni se usa el rango comercial como garantía. |
| STR700MC | [SSAB 700MC D/E](https://www.ssab.com/en/brands-and-products/strenx/product-offer/700/mc-d-e): producto específico, 2–10 mm; nota de fluencia que permite 20 MPa menos por encima de 8 mm. | Confirmar identidad D/E del producto especificado. Para t>8 mm, respaldo expreso de los 700 MPa utilizados. El umbral de 8 mm sigue particionado, pero no acredita automáticamente el tramo anterior. |
| STR700PLATE | [SSAB 700 E/F](https://www.ssab.com/en/brands-and-products/strenx/product-offer/700/e-f): E 4–160 mm, F 4–130 mm; 700 MPa hasta 53 mm y 650 MPa por encima. | Identificar si el estudio especifica ese producto o S690QL/QL1, norma/edición y condición. No se transfieren valores a un ID genérico ni se amplía su rango. |
| STR900MC | [SSAB 900MC](https://www.ssab.com/en/brands-and-products/strenx/product-offer/900/mc): chapa cortada, 3–10 mm y mínimo 900 MPa. | Se conserva el respaldo de diseño ya implementado; falta vínculo a suministro real cuando se pretenda acreditar una pieza fabricada. |
| HDOX400/450/500 | Fichas primarias [400](https://www.ssab.com/en/brands-and-products/hardox/product-program/400), [450](https://www.ssab.com/en/brands-and-products/hardox/product-program/450), [500](https://www.ssab.com/en/brands-and-products/hardox/product-program/500); se distingue sheet/plate/CR y fluencia **típica no garantizada**. Para 450 se reutiliza además la lectura documentada en §35; el acceso de búsqueda a su detalle no permitió una nueva transcripción completa. | Forma/producto exactos y garantía adicional de fluencia mínima por espesor/condición. No acreditar el catálogo por una cifra típica ni copiar rangos entre variantes. |
| DOMEX_PLACEHOLDER | No especifica grado ni producto. | Grado, producto, forma/condición, ficha aplicable y mínimo por espesor. No elegir una variante en nombre del usuario. |

La consulta web no reemplaza la especificación de compra ni el certificado de una partida. El acceso localizado al [catálogo industrial de Acindar](https://www.acindar.com.ar/wp-content/uploads/2018/11/%20Catalogo-de-productos-para-la-industria.pdf) no permitió verificar una tabla completa: queda limitación explícita, no evidencia positiva. No se adoptan tablas de repositores terceros ni valores recordados. `test_material_evidence_requirements.py` comprueba los pendientes por ID y su propagación real al alma F24, cortante, longitudinal y DOCX; las pruebas existentes conservan fronteras, cruces interiores, mezclas respaldadas/incompletas, precisión y regla F36.

### 51.4 F12: aislamiento de selección y compatibilidad de APIs

Los tres lanzadores (`semi_beam/__main__.py`, `src/semi_beam/__main__.py`, `scripts/run_app.py`) delegan en `semi_beam.entrypoint.main`. Antes de iniciar se comprueba el origen de `FBDApp`, `SectionCheckPanel` y `export_memoria_docx`; una sustitución por otra implementación falla explícitamente. No hay búsqueda por nombres de archivo ni fallback a las copias históricas.

`calculeitor.spec` excluye de la aplicación las dos ventanas alternativas, `case_state` y los scripts `legacy.fbd_desktop` / `scripts.legacy_fbd_desktop`. No se eliminan archivos ni se cambian interfaces de importación externa. La ruta activa de cargas reales y la protección ya existente de `legacy_unused` se conservan.

Las APIs públicas `sections.check.check_sections` y `services.memoria_calculo_pdf.export_memoria_pdf` permanecen importables. Se documenta su contrato mediante `API_CONTRACT`, sin modificar cálculo: check_sections recibe mm y M en kgf·cm, entrega propiedades en cm y conserva su redondeo superior y escala de largueros; PDF mantiene sus dataclasses distintas del DOCX y recibe valores ya resueltos. **No se equiparan estas APIs al verificador longitudinal ni al exportador de la aplicación vigente.**

`test_entrypoint_isolation.py` ejecuta los tres lanzadores con entrada interceptada, detecta sustituciones de las tres implementaciones, ejecuta la especificación con Analysis/EXE sustituidos sin construir binarios, comprueba un rectángulo compuesto por cálculo independiente (ambos signos, uno/dos largueros) y genera un PDF real con inspección de los datos enviados al documento. No se certifica un EXE existente ni se afirma inexistencia de usos externos; estos se preservan.

### 51.5 F14: máximo independiente del enganche posterior

En la pestaña Bitren, el bloque «Trazabilidad de pesos y controles independientes» permite declarar máximo vertical en kgf, unidad/enganche, fuente y condición de aplicación. `services/transfer_check.py::evaluate_transfer` es independiente de Qt y lo consumen UI y DOCX. Rp2 sigue siendo exactamente una carga descendente, separada de reacciones. No se agrega a los apoyos de F07 ni se altera la búsqueda.

| Entrada | Dictamen común |
|---|---|
| Máximo vacío | Verificación incompleta; no se inventa capacidad |
| Máximo explícito 0 | Capacidad declarada nula; cualquier Rp2>0 excede |
| Rp2=0 | Transferencia nula, sin demanda; se informa separadamente cualquier dato faltante |
| Rp2< máximo o igualdad, con unidad/fuente/condición declaradas | Cumple **el máximo declarado**; no certifica montaje, suministro ni segunda unidad |
| Rp2> máximo | No cumple el máximo declarado, aunque falte otra identificación |
| Dato no finito/negativo o sintaxis manual inválida | No evaluado; la UI invalida y bloquea exportación hasta corregir la entrada |

Los conteos de posiciones admisibles quedan explícitamente referidos a **apoyos**; el enganche posterior se controla por separado porque su demanda Rp2 es prescrita y común a los candidatos. No se usa un máximo de compresión de otro apoyo ni el propio Rp2 como denominador. Fuente/condición son declaraciones del usuario, no comprobación automática de un certificado. Para la unidad real falta identificar el enganche instalado, su ficha de máximo vertical y el montaje/condición a que corresponde; no se asigna una ficha hipotética al Bitren de Lambert.

`test_transfer_capacity.py` comprueba ausencia, cero, igualdad, exceso, no finitos, procedencia faltante, edición/invalidez/recuperación, UI/DOCX y guardado/reapertura. Los mismos puntos/cargas y x_t se conservan al variar únicamente el máximo. `test_rp2_transfer_diagnostic.py` conserva los casos independientes 0/2000/4000 kgf y sus momentos/equilibrio; solo se adapta la expectativa textual que afirmaba ausencia incondicional de control.

### 51.6 F16: inventario manual, vigencia y persistencia

Las pestañas de unidad incorporan cuatro declaraciones opcionales: tara con valor/unidad/procedencia, geometría o revisión de referencia, filas/pesos incluidos, y descuentos ya realizados para máximos netos. `services/weight_traceability.py` enumera desde la solución vigente las fuerzas manuales, Rp2 transferido, levante automático y q equivalente, sus posiciones/tramos y la suma firmada en kgf. Excluye reacciones y pares de esa suma. La masa declarada en kg no se convierte por un campo narrativo en una nueva fuerza.

No se generan cargas desde la sección, no se descuenta otra vez el peso del grupo y no se identifica duplicación por igualdad de filas. Se conserva el caso Lambert de §46: 8500 kg de tara que incluye 3300 kg del trídem implica 5200 kgf manuales sobre el chasis bajo su convención; el máximo neto declarado 22200 kgf es independiente de esas fuerzas. Las declaraciones no acreditan por sí solas la completitud física del inventario ni sustituyen un plano o pesaje.

La edición de estos campos reutiliza la invalidación existente: retira caché y diagnósticos, muestra pendiente y requiere una solución vigente para republicarlos. La exportación independiente captura los metadatos **antes del diálogo de guardado**, junto con los datos del estudio; una edición durante ese diálogo no mezcla revisiones. Las regresiones de instantánea comprueban tanto el máximo de Rp2 como la declaración de tara y luego la nueva solución de pantalla.

Se añade únicamente `design_context` a los estados de las pestañas. Los estudios antiguos abren con sus campos sin especificar, también cuando falta por completo una pestaña; no heredan datos del estudio anterior. Sin metadatos no vacíos se conserva el criterio de versión 1/2. Guardar nuevos controles o declaraciones requiere `.sbeam` **versión 3**: lectores anteriores lo rechazan mediante el contrato de versión existente, para evitar que descarten silenciosamente los nuevos controles. No se guardan certificados, evaluadores ni resultados derivados. `test_design_traceability.py` ejercita inventario, cargas invariantes, levante, q, DOCX, reapertura y rechazo explícito de la nueva versión por un lector limitado a versión 2.

### 51.7 Validaciones de esta etapa

Entorno real: `.venv`, `QT_QPA_PLATFORM=offscreen`, `PYTHONDONTWRITEBYTECODE=1`; TMP, TEMP y MPLCONFIGDIR externos. Se utilizan `rtk proxy python -B` y `pytest.main` con `--noconftest -p no:cacheprovider --basetemp <temporal externo>/pytest`, como en §§47–50, para no ejecutar la fixture local que crearía temporales/cachés dentro del proyecto. No hubo pytest simultáneos durante la integral. No se construyó un EXE.

| Ejecución | Archivos / propósito | Resultado observado |
|---|---|---|
| Primera focalizada | transfer_capacity, design_traceability, entrypoint_isolation, equivalent_load_sign_diagnostic, rp2_transfer_diagnostic, weight_accounting_diagnostic, sections_check, memoria_pdf | **74 aprobadas**, 67,87 s |
| Materiales y consumidores | material_evidence_requirements, material_applicability, material_thickness_diagnostic, material_catalogue_traceability, f36_flange_design, longitudinal_closure_review, section_demand_precision, study_storage, real_load_search_documentation | **203 aprobadas y un fallo**, 99,66 s. El test de ruta real prohibía la subcadena «geometr» en toda la nota; ahora aparece legítimamente en «Geometría/revisión» de la trazabilidad. Se acota esa afirmación al resumen del solver. Se conserva el spy que hace fallar cualquier ejecución del solver equivalente en esa ruta; no cambian esperados mecánicos. |
| Aislamiento ampliado y regresión anterior | siete casos entrypoint_isolation, incluido PDF real y referencia rectangular, y test corregido de ruta real | **8 aprobadas**, 7,08 s |
| Vigencia y exportación final focalizada | transfer_capacity, design_traceability, export_state_consistency, reliability_stage1_ui | **122 aprobadas**, 190,65 s; incluye edición durante el diálogo, recuperación y metadatos ausentes |
| Suite completa definitiva | Todos los tests, JUnit, captura de las 62 rutas durante teardown | **1027 aprobadas, 0 fallidas, 0 omitidas, 2 xfail estrictos, 0 XPASS, 0 errores; 577,60 s; exit code 0** |

Los conteos focalizados se superponen y no se suman. Una primera integral fue interrumpida voluntariamente durante la revisión para completar la captura de metadatos antes del diálogo; no se presenta como validación terminada. La integral definitiva incluye ese ajuste y el caso adicional de q negativa sin tramo en un llamador antiguo. Respecto de las 979 aprobadas de §50, se incorporan **48 pruebas nuevas**, sin retirar xfail ni relajar tolerancias.

Los dos xfail efectivos siguen siendo `tests/test_reliability_stage1_mechanics.py::test_three_support_variable_ei_reactions_match_independent_reference` y `::test_three_support_variable_ei_elastic_compatibility`. Fallan en sus comparaciones previstas; no acreditan corrección del solver histórico.

**62/62 rutas mecánicas idénticas**, sin diferencias, faltantes, extras ni errores de captura, contra `semi_beam_f03_scope_mechanical_0mgh2uot.json`. SHA-256 canónico: `97232e9007e88328741829637350c175530fc8cda448902af95ff468a767e157`. La comparación incluye geometría, candidatos seleccionados, puntos, distribuidas, pares y 31 valores de V/M por ruta; no se regenera la referencia. Los cambios de dictamen/texto no se confunden con cambios de equilibrio.

El diagnóstico Lambert ejecutado en esta suite conserva el total 10000 → **15200 kgf** al añadir una sola distribuida de 5200 kgf. A geometría fija: RA 6166,666666666666 → 8766,666666666668 y RB 3833,3333333333335 → 6433,333333333333 kgf, es decir **+2600 kgf en cada apoyo**. La búsqueda normal conserva sus posiciones 7700 → 8500 mm para esos dos casos; cambiar únicamente sección no añade fuerzas. El máximo del grupo permanece **22200 kgf**, independiente de los pesos aplicados. Reapertura y contenido DOCX conservan ese total. Son ejecuciones nuevas de las referencias de §46, no supuestos sobre el Porta paramétrico.

Evidencia externa definitiva: `%LOCALAPPDATA%/Temp/semi_beam_five_integrated_wm39uja_/`, con `inputs_sha256.json`, `junit.xml`, `reports.json`, `summary.json`, `mechanical.json` y `comparison.json`; arnés en `semi_beam_five_findings_ud0pb9__/integrated.py`. Se retienen **120 DOCX** y el PDF de compatibilidad en los temporales de test. Las pruebas comprueban contenido y datos de figuras; no se declara revisión visual de paginación en Word ni del EXE.

Además se inspeccionó el XML de los DOCX de la focalizada final `semi_beam_five_focal_5yaa1sym`: la exportación congelada informa Rp2=2000 kgf, máximo=2500 kgf, «Cumple el máximo declarado», tara original y total de fuerzas=12000 kgf, aunque durante el diálogo se haya editado el máximo a 1000 y la tara. La siguiente solución UI informa el exceso. La memoria del inventario manual conserva 5200 kgf aplicados, sin convertir la declaración «tara 8500 kg» en otra carga. Ambos documentos contienen ocho imágenes.

Se ejecutaron `rtk git status --short`, `rtk git diff --stat`, `rtk git diff --name-only`, `rtk git diff --check`, análisis AST de los **21 Python propios** y revisión de whitespace de los 25 archivos propios. Sin errores. Producción y tests finales coinciden con los hashes capturados al iniciar la integral; después solo se completa este plan. El prefijo documental anterior a §51 conserva su hash. Las cifras de §§47–50 se mantienen como evidencia histórica separada.

### 51.8 Inventario de los cinco frentes y límites de cierre

| ID | Defecto original | Cambio de esta etapa | Evidencia de regresión | Estado y pendiente concreto |
|---|---|---|---|---|
| F08 | q negativa calculada sin contrato físico de aceptación | Dictamen común de sentido; q negativa incompatible y exportable solo como diagnóstico | `test_equivalent_load_sign_diagnostic.py`, estados y límite de formato en `test_design_traceability.py` | **Cerrado en el contrato descendente autorizado.** Se preservan equilibrio y fuerzas; no acredita otros controles por ser q positiva. |
| F10 | Propiedad por ID sin cobertura suficiente del producto/espesor | Se conserva el control por pieza de §§48–50 y se añade identificación específica de la evidencia faltante, común a los consumidores | `test_material_evidence_requirements.py`, `test_material_applicability.py`, `test_material_thickness_diagnostic.py`, `test_f36_flange_design.py` | **Control funcional vigente; catálogo aún abierto por documentación.** F24 y SAE1010 del Porta no reciben nuevo respaldo; documentos exactos en §51.3. No se modifica ni retira la aprobación de las alas F36 autorizadas. |
| F12 | Riesgo de seleccionar/consultar implementación histórica; APIs distintas | Entrada única con comprobación de origen, exclusiones de empaquetado explícitas y contratos de APIs preservados | `test_entrypoint_isolation.py`, pruebas existentes de búsqueda activa, `test_sections_check.py`, `test_memoria_pdf.py` | **Cierre funcional acotado a selección interna y configuración de empaquetado.** No se certifican binarios distribuidos ni se retiran APIs externas desconocidas. |
| F14 | Rp2 comparado contra sí mismo, sin máximo independiente | Máximo separado parametrizable, con unidad/fuente/condición y dictamen común UI/DOCX; reacciones y transferencia intactas | `test_transfer_capacity.py`, `test_rp2_transfer_diagnostic.py` | **Control funcional implementado; acreditación física pendiente.** Hace falta ficha de máximo vertical y condición del enganche efectivamente instalado en la primera unidad. No hay modelo acoplado de segunda unidad. |
| F16 | Ausencia de inventario trazable de tara/carga útil/peso propio | Inventario manual confirmado, declaraciones persistidas, acciones y totales explícitos desde la solución vigente | `test_design_traceability.py`, `test_weight_accounting_diagnostic.py`, instantánea en `test_transfer_capacity.py` | **Cierre del alcance manual autorizado.** El usuario debe completar la procedencia e inclusiones de cada estudio; no se afirma balance físico automático ni recepción certificada. |

Los otros hallazgos conservan su estado: F03 está mitigado por restricción de alcance, con dos xfail que documentan la limitación matemática; F07, F11/F11-R1 y F15 conservan sus cierres acotados. F13 conserva separado el inicio negativo corregido del contrato pendiente del extremo derecho. No se transforma esta tabla en una validación estructural integral del vehículo.

### 51.9 Archivos propios y conservación

Modificaciones sobre archivos preexistentes: `README.md`, `docs/rutas_ejecucion.md`, este plan, `calculeitor.spec`, los tres lanzadores, `sections/check.py`, `materials/applicability.py`, `services/equivalent_load_description.py`, `services/memoria_calculo_pdf.py`, `services/memoria_calculo_docx.py`, `services/study_storage.py`, `ui/main_window.py`, y expectativas focalizadas en `test_equivalent_load_sign_diagnostic.py`, `test_rp2_transfer_diagnostic.py`, `test_study_storage.py`.

Archivos nuevos: `src/semi_beam/entrypoint.py`, `materials/documentation.py`, `services/transfer_check.py`, `services/weight_traceability.py`, `tests/test_design_traceability.py`, `tests/test_entrypoint_isolation.py`, `tests/test_material_evidence_requirements.py`, `tests/test_transfer_capacity.py`.

Se distinguen estos 17 archivos preexistentes modificados y ocho nuevos del diff acumulado. Los otros 134 archivos iniciales conservan sus hashes. El original `Porta escalable.sbeam` conserva SHA-256 `e86ab61c88da996b4b6ea49747d30d0cba0657139edb154c4b0021d9b2fc6dd6`. Se conservan catálogo, geometría, solvers, búsquedas, auditores históricos, backups y xfail. No se hacen builds, instalaciones ni operaciones de limpieza. No se hizo commit, push, merge ni rebase.

## 52. Validación de entrega de Calculeitor V3.0 en Windows (2026-11-19)

### 52.1 Árbol validado, versión y cambio propio

Se trabajó en `main`, HEAD `f04813e71cc7817851c91b321874cd39fe46b1de`, conservando el árbol acumulado, archivos sin seguimiento, auditorías y backups. El inventario inicial de 162 archivos protegidos y sus SHA-256 está en `C:/Users/OFT13/Desktop/Calculeitor_V3_validacion_waijw848/baseline.json`. Los archivos de producción y pruebas coincidían con los hashes de la integral de §51; la documentación del plan se había completado después. No se tomó HEAD como representación suficiente de la aplicación.

La aplicación todavía declaraba `APP_VERSION = "1.0.0"`, mientras el lector de estudios ya admitía versión 3. Se corrigió **únicamente esa constante a 3.0.0** en `ui/main_window.py`. La versión de aplicación y el esquema son contratos distintos: un estudio sin metadatos nuevos conserva su versión mínima necesaria; no se fuerza una migración de todos los archivos a v3. `tests/test_release_identity.py` agrega dos regresiones sobre el botón Acerca de, el arranque y esa separación.

Cambios propios respecto del inicio: una línea en `src/semi_beam/ui/main_window.py`, nuevo `tests/test_release_identity.py` y esta sección del plan. Los demás cambios visibles en Git son previos. No se cambian solvers, fuerzas, materiales, factores, tolerancias, xfail, dependencias ni la configuración de empaquetado.

### 52.2 Distribución construida y efectivamente ejecutada

Los ejecutables anteriores de la raíz y de `dist/` eran de septiembre y no tenían procedencia vinculable a §51. No se utilizaron ni sobrescribieron. Se copiaron **158 archivos** del árbol actual a una carpeta externa, incluidos los módulos y pruebas nuevos sin seguimiento y los recursos necesarios. El manifiesto `evidence/source_manifest.json` identifica cada archivo por hash; antes de agregar esta sección todos coincidían con el repositorio. No se construyó desde un checkout de HEAD.

Raíz de entrega/evidencia: `C:/Users/OFT13/Desktop/Calculeitor_V3_validacion_waijw848/`.

Desde su subcarpeta `source/`, con el Python de la .venv existente y PyInstaller 6.19.0, se ejecutó:

```powershell
rtk proxy python -B -m PyInstaller .\calculeitor.spec --noconfirm --clean --distpath "C:\Users\OFT13\Desktop\Calculeitor_V3_validacion_waijw848\distribution" --workpath "C:\Users\OFT13\Desktop\Calculeitor_V3_validacion_waijw848\build"
```

`TEMP`, `TMP`, `MPLCONFIGDIR` y `PYINSTALLER_CONFIG_DIR` se dirigieron a carpetas externas; no se instalaron dependencias. Build finalizado con código 0. `--clean` actúa sobre ese entorno aislado, no sobre build/dist/cachés preexistentes del repositorio.

**Copia probada:** `distribution/Calculeitor.exe`, distribución one-file del spec vigente, **78.469.590 bytes**. SHA-256:

```text
8ade6f44ddf9a8b758c544a40be06cee76f4fd3450af0a9926ce9d22c6e9b762
```

Se ejecutó ese archivo en Windows y se comprobó «Versión 3.0.0» en Acerca de. Las acciones de aceptación se realizaron sobre sus controles reales mediante Windows UI Automation y los diálogos de archivos; no se sustituyó el ejecutable por un import del código. `evidence/ui.ps1` y las capturas de accesibilidad JSON registran ese recorrido. El log de aplicación queda aislado en `env/local/Lambert/Calculeitor/logs/`.

### 52.3 Estudio anterior, guardado v3 y reapertura

Los estudios anteriores disponibles no contenían un bitrén completo. Se empleó una copia externa de **Porta escalable.sbeam**, versión 1, Semirremolque equivalente con direccional levantado, sin redimensionamiento. Desde el EXE: Cargar estudio → Resolver equilibrio → Guardar estudio → cerrar proceso → iniciar de nuevo el mismo EXE → Cargar la copia → Resolver equilibrio → Exportar memoria.

Para ejercitar el guardado v3 se agregó solamente la declaración «Estudio Porta escalable original; geometria sin modificar. Procedencia de tara sin especificar.» en el campo existente de geometría de referencia. No se atribuyó procedencia de tara ni certificado. Copia guardada y reabierta: `studies/estudio_20261119_090144.sbeam`. Comparación recursiva: **todos los valores presentes en el estudio v1 permanecen idénticos**, salvo versión y fecha; aparecen defaults compatibles (modo equivalente, refuerzo desactivado, modelo histórico) y las declaraciones opcionales de v3.

| Magnitud | Antes de cerrar / después de reabrir |
|---|---|
| q | 3,225806 kgf/mm mostrado; resultante 40000 kgf descendentes en [0,12400] mm |
| Grupo | x_t = 10792,4 mm; presentación resumida 10792 mm |
| Perno / grupo | 18861,6848805 / 22438,3151195 kgf |
| Fuerzas descendentes | 41300 kgf = 40000 de q + 1300 de levante |
| Equilibrio mostrado | ΣFy = 0; ΣM0 = 0 |
| Flexión longitudinal | No cumple; cobertura parcial/no acreditada |
| Control respaldado | Ala inferior F36, x=7000 mm derecho, FS=2,01627231793 |
| Control indicativo | Alma F24, x=7000 mm derecho, FS=1,50421944477 |

El resumen longitudinal antes y después es **idéntico**. F24 y chapón SAE1010 conservan el diagnóstico de material no acreditado. Falta geometría antes de 500 y después de 12000 mm; no se extrapola. Las prescripciones del equivalente no se convierten en máximos físicos independientes: los apoyos se informan sin máximo definido.

El EXE produjo `studies/Memoria - Semirremolque - 20261119.docx`: las mismas reacciones, conclusión, cobertura y FS; 14 figuras. La restricción F03 y las verificaciones independientes mantienen su alcance.

### 52.4 Bitrén real: F10 y Rp2 de 0 a 16000 kgf

Se reutilizó la configuración de `test_transfer_capacity.py::configure_bitren` para preparar una entrada externa reproducible, luego **se cargó y resolvió en el EXE**. Archivo de entrada: `studies/Bitren_regresion_Rp2_0_v3.sbeam`. Primera unidad, Cargas reales, L carrozable=12000 mm, perno x=1500 mm, máximos de apoyos 10000/20000 kgf, P1=6000 kgf en 7000 mm, P2=4000 kgf en 9000 mm, x_Rp2=13000 mm, sin levante. Perfil definido entre 0 y 16000 mm, alma SAE1010; no se presentó ese material como garantizado.

Se editó únicamente Rp2 en el formulario del EXE y se volvió a resolver:

| Rp2 [kgf] | x_t seleccionado [mm] | Rp1 [kgf] | Rt [kgf] | Suma [kgf] |
|---:|---:|---:|---:|---:|
| 0 | 10950 | 3333,33333333 | 6666,66666667 | 10000 |
| 16000 | 15000 | 7703,7037037 | 18296,2962963 | 26000 |

Contraste independiente para cada geometría seleccionada: Rt = [6000·5500 + 4000·7500 + Rp2·11500]/(x_t−1500), Rp1=10000+Rp2−Rt. Coinciden dentro de 10⁻⁷ kgf, tolerancia de cotejo del texto numérico, sin cambiar tolerancias productivas. Incremento de la suma: **16000 kgf exactos**; ambos residuos mostrados son cero. El cambio de x_t es selección de búsqueda, no una alteración de fuerzas para geometría fija.

Rp2 aparece separado de «Reacciones resultantes», como transferencia descendente. La tabla de cargas del DOCX contiene **una sola fila Rp2**; el DCL inspeccionado muestra una única flecha descendente de 16000 en x=13000. Su repetición explicativa en el inventario no agrega una segunda fuerza.

El máximo, identificación y fuente del enganche se dejaron vacíos. En la condición se consignó únicamente el **requisito** Lambert de 16000 kgf verticales y D de 120–125 kN; no se lo usó como capacidad documentada del equipo. Pantalla y DOCX: «Verificación incompleta: falta máximo o identificación/fuente/condición», máximo independiente sin especificar. Para Rp2=0 se agrega «Transferencia nula (sin demanda)». Igualdad/exceso frente a un máximo declarado se vuelven a validar en la suite con `test_transfer_capacity.py`; no se inventa una ficha del enganche instalado.

Con Rp2=16000, pantalla y DOCX conservan simultáneamente:
- Alma SAE1010 indicativa: FS=0,787362733491 en x=9000 mm izquierdo.
- Incumplimiento respaldado del ala inferior F36: FS=1,46988745431, misma posición.
- «No cumple longitudinalmente» y cobertura parcial/no acreditada; dominio objetivo [0,17070] frente a geometría [0,16000].
- Total aplicado 26000 kgf y q automática **no aplicada**.

No se incorporaron 195 MPa como garantía. El valor histórico SAE1010 sigue siendo indicativo y no se modificó.

### 52.5 Validaciones ejecutadas en esta etapa

| Validación | Resultado observado |
|---|---|
| Focal: identidad, aislamiento de entradas y persistencia | **56 aprobadas**, 44,28 s |
| Suite completa del árbol actual, Qt offscreen | **1029 aprobadas, 2 xfail, 0 fallos, 0 omitidas, 0 XPASS, 0 errores**, 609,55 s |
| Huella mecánica sobre la misma ejecución | **62/62 idénticas**, sin diferencias/faltantes/extras/errores |
| Aceptación del EXE y comparación de evidencias | `verify_acceptance.py`: todas las aserciones satisfechas |
| Apertura de los dos DOCX en Microsoft Word 16.0, solo lectura | Ambos abiertos sin reparación; 21 y 10 páginas calculadas, 32/17 tablas y 14/9 figuras |
| Contenido UI/DOCX | Reacciones, FS, cobertura, incumplimiento respaldado y capacidad no acreditada coincidentes |
| Build aislado | Código 0; recursos y módulos locales incluidos |
| Revisión Git/whitespace y conservación | Sin errores de whitespace; cambios propios delimitados abajo |

Las dos pruebas nuevas explican 1027 → **1029**; no se cambia ninguna expectativa anterior. Los xfail estrictos son:
- `tests/test_reliability_stage1_mechanics.py::test_three_support_variable_ei_reactions_match_independent_reference`: histórico [22,5;75;22,5] frente a referencia aproximada [22,191336;75,617328;22,191336].
- `tests/test_reliability_stage1_mechanics.py::test_three_support_variable_ei_elastic_compatibility`: desplazamiento −0,00044038573115107 frente a cero±10⁻⁷ mm.

Siguen siendo fallos matemáticos conocidos, mitigados en los consumidores según F03; no son aprobaciones.

Comandos de pruebas: `rtk proxy python -B .../focal.py tests/test_release_identity.py tests/test_entrypoint_isolation.py tests/test_study_storage.py` y `rtk proxy python -B .../evidence/suite_runner.py`. Ambos arneses llaman a pytest con `--noconftest -p no:cacheprovider --basetemp <externo>`; se evita el conftest que crea temporales dentro del proyecto. Python no escribe bytecode, Qt offscreen, TEMP/TMP/MPLCONFIGDIR externos. No se atribuyen estos controles desde código al EXE.

Integral nueva: `C:/Users/OFT13/AppData/Local/Temp/semi_beam_five_integrated_rxr606vd/`, con junit, informes, hashes, summary y comparación; conserva 120 DOCX de tests. Focal nueva: `semi_beam_five_focal_n5sf9aqy`. Referencia mecánica conservada, no regenerada: `semi_beam_f03_scope_mechanical_0mgh2uot.json`, SHA-256 canónico `97232e9007e88328741829637350c175530fc8cda448902af95ff468a767e157`.

Evidencia del EXE en la raíz externa: `evidence/exe_acceptance.json`, `word_open_check.json`, JSON de controles antes/después, DOCX y textos extraídos en `studies/`. La referencia de §51 se reutiliza para procedencia y alcance, pero los conteos anteriores no se presentan como ejecución nueva.

### 52.6 Dictamen y límites de la entrega

**Calculeitor V3.0 lista para distribución**, referida exclusivamente al ejecutable identificado por ruta y SHA-256 en §52.2. No se detectó un bloqueo de lectura, guardado, reapertura, cálculo o exportación en el recorrido de aceptación. No equivale a certificar otros binarios anteriores ni el comportamiento en todos los equipos Windows.

Se comprobó contenido y apertura real en Word; se inspeccionó el DCL extraído del DOCX. **No se declara revisión visual completa de paginación.** Observación de presentación no bloqueante: la imagen redundante de la tabla-resumen de secciones usa celdas fijas y puede superponer textos largos de FS/«Verificación incompleta»; el dictamen completo permanece legible en los párrafos y tablas nativas del DOCX. No se altera el verificador ni se abre un rediseño documental en esta aceptación.

Esta entrega no acredita la fluencia de F24/SAE1010 pendientes, la recepción del suministro, el enganche instalado ni los máximos independientes no declarados. Se conservan los cierres acotados de §51, F03 mitigado con sus dos xfail, el extremo derecho pendiente de F13 y las advertencias de cobertura. No se retomó el estudio paramétrico del Porta.

Se preservaron los estudios originales, ejecutables previos, build/dist/cachés/backups del repositorio y cambios ajenos. Solo se agregaron artefactos de prueba/build en la raíz externa y temporales externos. No se hizo commit, push, merge ni rebase.

## 53. Mantenimiento de ingreso, materiales y legibilidad de Windows

### 53.1 Alcance y estado conservado

Trabajo sobre `main`, HEAD `f04813e71cc7817851c91b321874cd39fe46b1de`, con los cambios acumulados de §52. No se restauró ningún archivo. Se registraron hashes iniciales de los archivos versionados y sin seguimiento; los cinco archivos preexistentes editados en esta etapa coincidían inicialmente con la copia fuente aislada de §52. Se preservan solvers, catálogo, criterios resistentes, esquema `.sbeam` v3 y los dos xfail históricos de F03.

El ejecutable entregado de §52 **no se reconstruyó ni se reemplazó**. Estas correcciones pertenecen al árbol fuente actual; no deben atribuirse al binario anterior. Se mantiene su SHA-256 `8ade6f44ddf9a8b758c544a40be06cee76f4fd3450af0a9926ce9d22c6e9b762`.

### 53.2 Pérdida de datos: reproducción y corrección común

Se escribieron caracteres reales mediante Qt en la altura de alma del panel, una carga de `UnitTab` y una carga de `SemiTrailerReactionsTab`: `123,`, pausa de 350 ms (superior a los temporizadores existentes), continuación `5`, confirmación mediante Enter, Tab o clic en otra celda. **Las nueve reproducciones fallaron antes del cambio**: el editor conservaba `123,` durante la pausa, pero la confirmación recuperaba el valor anterior (450, 5000 o 500, respectivamente).

Causa común en `NullableFloatDelegate` y `SpinBoxDelegate`: `_retain_invalid_cell` escribía ayudas/colores en el modelo antes de terminar de leer el editor. La señal síncrona `dataChanged` volvía a ejecutar `setEditorData`, reemplazaba el texto por el valor previo y ese valor terminaba confirmado. La exportación ya tenía una protección local contra esa secuencia; no protegía la edición normal.

La base pequeña `NumericInputDelegate` publica valor y metadatos atómicamente, con una sola notificación final. `setEditorData` inicializa una vez cada editor y no reemplaza texto, cursor ni selección por refrescos de metadatos. Se conserva el contrato numérico y su precisión por campo, coma/punto, texto inválido visible y Escape. No se aumentó el debounce.

La señal de escritura real retira inmediatamente los resultados afectados mediante la invalidación existente. Los temporizadores de sección y de cálculo directo respetan el editor abierto. `finish_table_edit` reutiliza el cierre normal antes de Resolver, guardar o exportar: se usa el token visible y válido o se informa la entrada inválida, sin recuperar el dato anterior. La anterior protección exclusiva de exportación queda reemplazada por el mismo mecanismo común.

Se comprobó además un segundo efecto de los callbacks: después de invalidar por escritura de una altura, la pausa permitía volver a publicar la deformación de la geometría todavía no confirmada; en EI variable también reaparecía la solución anterior. Los callbacks existentes de recálculo, redibujado y resize ahora esperan mientras esté abierto cualquiera de los editores de tabla relevantes. No cambian sus intervalos ni los solvers. Antes: contexto de deformación ausente al escribir y presente tras 350 ms con el token aún abierto; después: permanece ausente y muestra «Deformación pendiente: entradas modificadas». Al confirmar o cancelar se recupera el cálculo con el estado correspondiente. Cuatro regresiones adicionales cubren ambas rutas y Enter/Escape.

Regresiones con teclado: pausa y continuación, los tres medios de confirmación en las tres tablas, refresco de roles con cursor intermedio, Escape, publicación única, Resolver con editor abierto, inválido/recuperación, retirada del resumen durante la edición y guardado/reapertura desde los botones reales. Solo se automatizan los diálogos de archivo; no se simula la escritura asignando directamente el valor esperado al modelo.

### 53.3 Materiales y controles de ingreso

Los cuatro selectores de material conservan el ID en `itemData`/estudio y muestran una etiqueta corta obtenida con `resolve_applicability`, conversión MPa existente y el espesor propio de la pieza:

- Ala F36 de 127 mm, ½″ o ⅝″: **`F36 · fy 355 MPa`**.
- Ala F36 de 127 mm, ¾″: **`F36 · fy 345 MPa`**.
- Propiedad no acreditada para la combinación: cifra seguida de **`(ref.)`**, por ejemplo `F24 · fy 235 MPa (ref.)` y `SAE1010 · fy 180 MPa (ref.)`.
- Si la evaluación de los espesores considerados produce diferentes fluencias, se muestra **`fy según espesor`**; no se inventa una cifra única.

Lista abierta y selección usan la misma etiqueta; el ancho del popup admite el texto completo, sin elipsis. Notas, fuentes y dictámenes detallados se mantienen en la verificación. No se alteró ningún valor resistente, acreditación material ni selección guardada. Se actualizaron cinco expectativas de texto de `test_f36_flange_design.py`; sus referencias numéricas y DOCX permanecen.

Se retiró el bloque desplegable independiente «Trazabilidad de pesos y controles independientes» (no era una nueva pestaña de cálculo). Se ocultan del ingreso habitual las cuatro anotaciones narrativas `tare_source`, `reference_geometry`, `included_weights` y `net_limits`. Se conservan sus valores mediante el contrato existente de importación/exportación del estado y en el DOCX; no se eliminan del archivo anterior ni se exigen a un estudio nuevo.

En Bitrén permanecen editables junto a Rp2: **máximo vertical independiente [kgf]**, **unidad/modelo o identificación**, **fuente del máximo**, **condición de aplicación al montaje**. Mantienen la semántica de vacío/0 y la comprobación F14. No aparecen campos de enganche en configuraciones sin él. La prueba de roundtrip v3 conserva las cuatro anotaciones previas y demuestra que cambiar el máximo cambia el dictamen del enganche, sin cambiar fuerzas.

Sus etiquetas admiten varias líneas para conservar el texto completo en el panel lateral angosto; se comprobó en la ventana nativa, incluido «vacío: no definido; 0: nulo».

### 53.4 Legibilidad y evidencia Windows

Se reprodujo en ventana nativa Windows (`windows11`, esquema oscuro del sistema) el título expandido negro sobre fondo oscuro: ambas clases `CollapsibleBox` fijaban `color: black` al marcarse. Se comparte un estilo con pares de roles de paleta. Tablas, editores y combos usan pares fondo/texto y selección de la paleta; los colores semánticos de solo lectura, éxito/error y diagnósticos tienen variantes contrastantes en oscuro. Se mantiene el esquema claro y la selección del sistema.

Se abrieron ventanas reales desde código con los esquemas claro y oscuro, sin `offscreen`, y se inspeccionaron capturas de títulos, pestañas, tabla de sección, ambas tablas de cargas, editor mientras escribe, editor inválido y lista de materiales abierta/seleccionada. Los textos resultaron legibles y los nombres completos. No equivale a una certificación de todos los temas de accesibilidad, equipos o escalas de Windows. Al cambiar el tema con una ventana ya creada, Qt puede conservar algunos colores del tema anterior en widgets estilizados; los pares permanecen legibles. La inspección de cada esquema se hizo además con ventanas nuevas.

Evidencia temporal externa de esta etapa: `C:/Users/OFT13/AppData/Local/Temp/calculeitor_ui_maintenance_sf5eyy90/`, con hashes iniciales, diferencias respecto de la fuente §52 y capturas `before_*`, `fresh_*`, `tables_*`. No se agregan imágenes ni documentos generados al repositorio.

### 53.5 Archivos propios y validación

Producción: `src/semi_beam/ui/numeric_delegate.py`, `section_check_panel.py`, `main_window.py`, `reactions_tab.py`. Pruebas nuevas: `tests/test_editing_maintenance.py`, `tests/test_ui_presentation_maintenance.py`. Ajuste de etiqueta existente: `tests/test_f36_flange_design.py`. Documentación: esta sección. El resto del estado acumulado permanece ajeno a esta intervención.

Comandos desde el entorno del proyecto con `PYTHONDONTWRITEBYTECODE=1`, Qt offscreen y TEMP/TMP/MPLCONFIGDIR externos: `rtk proxy python -B -m pytest --noconftest -p no:cacheprovider --basetemp <externo> ... -q --tb=short`. Se omite el conftest que crea temporales en el árbol. Las capturas nativas se ejecutaron por separado, sin Qt offscreen. No se instaló ninguna dependencia.

La primera corrección del delegado pasó **63 pruebas** (edición y contrato numérico). La focal de los dos archivos nuevos, antes de agregar las cuatro regresiones del callback, pasó **29 pruebas en 56,25 s**; la comprobación posterior del ajuste de etiquetas del enganche y DOCX pasó **1 prueba en 6,03 s**. En las focales intermedias se ajustaron las expectativas del rótulo antiguo F36 y la preparación de la prueba de paleta: comparar el texto de un widget ya estilizado con el fondo de otra paleta no representa el par que realmente dibuja. La prueba final crea la ventana bajo la paleta elegida; conserva la selección nativa de Qt. No se relajaron tolerancias mecánicas ni xfail. Dos inicios de suite integral se interrumpieron voluntariamente para incorporar la corrección de etiquetas observada en Windows y la protección adicional del callback; no se computan como suites aprobadas.

| Validación final realmente ejecutada | Resultado |
|---|---|
| Focal: `test_editing_maintenance.py`, `test_ui_presentation_maintenance.py`, `test_ui_performance_regressions.py`, `test_main_canvas_partial_invalidation.py` | **50 aprobadas**, 88,18 s |
| Suite completa mediante el arnés externo `suite_runner.py`, mismo pytest y entorno | **1062 aprobadas, 2 xfail, 0 fallos, 0 omitidas, 0 XPASS, 0 errores**, 666,78 s |
| Comparación mecánica en esa misma suite | **62/62 idénticas**; sin diferencias, faltantes, extras ni errores de captura |
| DOCX real de metadatos anteriores y máximo del enganche | 17 tablas y 9 figuras; cuatro declaraciones previas conservadas, dictamen independiente correcto |
| Inspección Windows nativa, claro/oscuro | Texto de edición, errores, títulos, tablas y lista de materiales legibles; etiquetas del enganche completas |
| Sintaxis de los siete archivos Python propios y `git diff --check` | Sin errores |
| Conservación contra hashes iniciales | Ningún archivo previo fuera del alcance cambió; contenido anterior del plan conservado byte por byte; EXE §52 intacto |

Los **33 casos nuevos** explican 1029 → 1062. Permanecen exactamente los xfail estrictos `test_three_support_variable_ei_reactions_match_independent_reference` y `test_three_support_variable_ei_elastic_compatibility`, ambos en `tests/test_reliability_stage1_mechanics.py`. No se modifica la mitigación de F03 ni se presenta su fallo esperado como corrección del solver.

Integral final: `C:/Users/OFT13/AppData/Local/Temp/calculeitor_ui_maintenance_sf5eyy90/calculeitor_ui_integrated_lom_1ny0/`, con `inputs_sha256.json`, `junit.xml`, `reports.json`, `summary.json`, `mechanical.json` y `comparison.json`. No hubo cambios de archivos durante esta suite; después se añadió únicamente este registro documental. Referencia conservada: `semi_beam_f03_scope_mechanical_0mgh2uot.json`; SHA-256 de la comparación canónica `97232e9007e88328741829637350c175530fc8cda448902af95ff468a767e157`, igual a §52. Se comprobaron los DOCX por contenido, sin una nueva revisión visual de paginación en Word.

Dictamen: corregidos los cuatro problemas de ingreso/presentación en el árbol fuente, con la precisión y resultados mecánicos conservados. No se reconstruyó la distribución anterior; aplicar estas correcciones al ejecutable requiere un empaquetado separado. No se tocó build/dist/cachés/backups del proyecto ni se hizo commit, push, merge o rebase.

## 54. Retiro de bloques extensos de texto de la pantalla (2026-11-19)

Pedido expl?cito de Oficina T?cnica: retirar el texto inferior de la tabla de
verificaci?n de secci?n y el apartado ?Notas?. Se trabaja sobre main,
HEAD f04813e71cc7817851c91b321874cd39fe46b1de, preservando los cambios acumulados.

Se retira del layout el detalle longitudinal en SectionCheckPanel, compartido
por las cuatro pesta?as. Se elimina el bloque desplegable ?Notas? de UnitTab
y ReactionsTab. Los receptores de diagn?sticos permanecen ocultos para conservar
sus consumidores internos, la invalidaci?n y la exportaci?n, sin ocupar espacio
ni reaparecer al actualizar resultados. No se modifican c?lculos, propiedades,
criterios, persistencia ni contenido t?cnico del DOCX. Esta decisi?n cambia la
informaci?n visible en pantalla; no suprime las limitaciones de los resultados.

Archivos propios: src/semi_beam/ui/main_window.py,
src/semi_beam/ui/reactions_tab.py, src/semi_beam/ui/section_check_panel.py,
tests/test_ui_presentation_maintenance.py y esta secci?n del plan.

Validaci?n ejecutada con Qt offscreen y temporales externos:

    python -B -m pytest --noconftest -p no:cacheprovider --basetemp <externo>
      tests/test_ui_presentation_maintenance.py tests/test_longitudinal_check_ui.py
      tests/test_longitudinal_closure_review.py tests/test_reaction_admissibility_ui.py
      tests/test_export_state_consistency.py -q --tb=short

Resultado: **67 aprobadas en 138,76 s**.
Dos regresiones nuevas comprueban ausencia de los bloques tras resolver y
cambiar de pesta?a, y conservaci?n de un incumplimiento longitudinal en un
DOCX real. No se repite la suite integral ni las 62 rutas para este cambio
exclusivamente de layout. Las cifras integrales de ?53 son evidencia anterior,
no ejecuciones nuevas. No se declara revisi?n visual de paginaci?n en Word.

Evidencia de pruebas: C:/Users/OFT13/AppData/Local/Temp/calculeitor_compact_ui_z30ilzls/.

Build externo con el spec vigente: C:\Users\OFT13\Desktop\Calculeitor_V3_interfaz_limpia_laolrc7t/distribution/Calculeitor.exe. PyInstaller finaliz? con c?digo 0. Se abri? el EXE en Windows, se expandi? la verificaci?n y se comprob? por accesibilidad y captura la tabla sin el bloque inferior ni Notas. SHA-256: 6cfcd0253abd59db70d7899d8559917bdba1ae40ece4c6048f8597e605604cbe. Se preservan las distribuciones anteriores; no se hizo commit, push, merge ni rebase.

## 55. Tooltips breves y uniformes de materiales (2026-11-19)

Por pedido de Oficina T?cnica se retira el texto extenso especial de F36 al
posicionar el cursor sobre el selector. Todos los selectores de material usan
como tooltip exactamente su r?tulo breve vigente: denominaci?n, fy en MPa y
marca (ref.) cuando corresponde. Se reutiliza la resoluci?n por pieza ya usada
para el r?tulo, sin otra consulta o valor alternativo. No cambian cat?logo,
fluencia, factores, c?lculos, cobertura ni DOCX.

Archivos propios: src/semi_beam/ui/section_check_panel.py,
tests/test_f36_flange_design.py, tests/test_ui_presentation_maintenance.py y
esta secci?n. Las expectativas de tooltip se actualizan sin alterar las
referencias num?ricas ni las comprobaciones de persistencia y DOCX.

Validaci?n Qt offscreen, temporales externos y cach? deshabilitada:
python -B -m pytest --noconftest -p no:cacheprovider --basetemp <externo>
tests/test_f36_flange_design.py tests/test_ui_presentation_maintenance.py -q --tb=short.
Resultado: **38 aprobadas en 30,80 s**. No se repite la suite completa por este
cambio de texto de presentaci?n. Evidencia:
C:/Users/OFT13/AppData/Local/Temp/calculeitor_material_tooltips_1igfamkf/.

Build externo: C:\Users\OFT13\Desktop\Calculeitor_V3_materiales_a4loca9k\distribution\Calculeitor.exe. PyInstaller finaliz? con c?digo 0; arranque nativo Windows comprobado. SHA-256: 1a60a40f9edf6dbceea28351d56e627350ead5e342a6c86c60d7e148669bf425. La comprobaci?n del texto de tooltip proviene de las regresiones Qt; HelpText de Windows UI Automation no expone ese texto y no se usa como evidencia de ausencia o presencia del tooltip. Se conservan los ejecutables previos.
