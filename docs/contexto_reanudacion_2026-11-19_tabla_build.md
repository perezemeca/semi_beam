# Contexto para retomar — Calculeitor V3.0, tabla simplificada y build

Actualizado: 2026-11-19. Este archivo resume el chat y el estado de continuidad; no sustituye el código, las pruebas ni el plan de confiabilidad. Diferencia comprobaciones de este cierre de evidencias anteriores.

## 1. Punto de reanudación

- Proyecto: `C:/Users/OFT13/Desktop/semi_beam`, Python/PySide6 en Windows.
- Rama comprobada: `main`. HEAD: `f04813e71cc7817851c91b321874cd39fe46b1de`.
- Hay numerosas correcciones locales acumuladas, tanto versionadas modificadas como archivos sin seguimiento. **HEAD solo no representa esta versión.**
- Último trabajo funcional: simplificación de la tabla de sección y eliminación de las acciones manuales «Volver a entradas» y «Reset» de las pestañas de unidad.
- Último pedido: generar el build y un `.md` de contexto. Ambos están completados en este cierre.
- No hay una nueva tarea funcional pendiente asignada. No repetir la auditoría ni los ensayos paramétricos del Porta sin una nueva solicitud.
- El usuario inicialmente creyó ver una diferencia de FS con V2.0 y luego confirmó: «Me brinda el mismo factor. Fue equivocación mía». No queda un defecto abierto por esa observación.

## 2. Ejecutable más reciente: usar esta copia

`C:/Users/OFT13/Desktop/Calculeitor_V3_tabla_ckvbpl4a/distribution/Calculeitor.exe`

- SHA-256: `5ee16ee6f4e909cbf1b2fbc302423ab1f77bfe8f36660132d42dc206dae25206`.
- Tamaño: 78.472.480 bytes.
- Construido en este cierre con PyInstaller 6.19.0, usando el spec vigente y una instantánea de **151 archivos** del árbol local, incluidos módulos nuevos sin seguimiento.
- Build terminado con código 0. Aplicación abierta realmente en Windows desde ese EXE y cerrada al terminar la comprobación.
- Accesibilidad Windows: en Bitren está «Resolver equilibrio» y no están «Volver a entradas» ni «Reset». En la tabla, primera cabecera `x [mm]`, sin `Sección`, y margen numerado 1–8.
- La captura nativa comprueba apertura de la ventana. La tabla completa se contrastó por accesibilidad; no atribuir a esa captura una inspección visual completa de las filas, que estaban más abajo en el panel desplazable.
- `distribution/Calculeitor.exe.sha256` contiene el hash. El EXE es el artefacto standalone del spec onefile; puede copiarse por separado.
- La carpeta superior NO es sólo la distribución: `source/` conserva la fuente usada; `build/`, `env/` y `evidence/` contienen trabajo y evidencia del empaquetado. `LEEME.txt` lo explica.
- `evidence/`: `source_manifest.json`, `baseline.json`, `gitstatus.txt`, `branch.txt`, `head.txt`, `build.log`, `validation.json`, capturas/dumps UI y `ui.ps1`.

La comparación previa a crear este Markdown comprobó **163 archivos anteriores intactos** y exactamente el mismo estado Git inicial. Este documento es el único archivo del repositorio agregado durante el pedido de build/contexto. No se tocó producción en ese pedido.

Distribución anterior conservada:

- `C:/Users/OFT13/Desktop/Calculeitor_V3_bitren_676hxshr/distribution/Calculeitor.exe`
- SHA-256: `663bdd129418a9a28c115702bb2ee14557e2ec5c971070c8b5265895c1a7c0b0`.
- No contiene la última simplificación de tabla/botonera. No confundirla con el build nuevo.

La V2.0 indicada por el usuario era `C:/Users/OFT13/Desktop/Calculeitor.exe`. No reemplazarla automáticamente. Algunas carpetas de builds históricos citadas en el plan pueden haberse movido: verificar existencia antes de reutilizarlas.

## 3. Instrucciones para la próxima sesión

1. Leer `AGENTS.md`, `C:/Users/OFT13/.codex/RTK.md` y las skills locales `.agents/skills/rtk-codex/SKILL.md` y `caveman-codex/SKILL.md`.
2. Revisar rama, HEAD, `rtk git status --short`, diff y archivos sin seguimiento. No restaurar ni limpiar el árbol acumulado.
3. Preservar estudios originales, auditorías, backups, binarios previos y los dos xfail históricos de F03. No hacer commit, push, merge ni rebase sin una instrucción nueva explícita.
4. Preparar `.venv/Scripts` en PATH; usar RTK y Python con `-B`, `PYTHONDONTWRITEBYTECODE=1`, Qt offscreen para tests, temporales externos y caché de pytest deshabilitada.
5. No crear builds, caches o outputs dentro del repositorio. Compilar en copia externa si se pide otro build. No hacer checkout de HEAD como sustituto del árbol acumulado.
6. No usar `tests/conftest.py` indiscriminadamente: el procedimiento de validación anterior usa `--noconftest` porque ese conftest crea temporales dentro del árbol. Reutilizar el arnés externo de la suite cuando corresponda.
7. La alerta CodeBurn existente es antigua (2026-09-03), WARNING por contexto pesado; no indica un fallo funcional. Mantener contexto focalizado y reportes breves.

Comando de build realmente utilizado desde la copia externa `source/`:

```powershell
$env:Path = 'C:\Users\OFT13\Desktop\semi_beam\.venv\Scripts;' + $env:Path
$env:PYTHONDONTWRITEBYTECODE = '1'
# TEMP, TMP, MPLCONFIGDIR y PYINSTALLER_CONFIG_DIR apuntan a env/ externo.
rtk proxy python -B -m PyInstaller .\calculeitor.spec --noconfirm --clean --distpath ..\distribution --workpath ..\build
```

## 4. Fuentes de verdad y mapa de implementación

- `docs/confiabilidad_etapa1_2026-11-16.md`: diagnóstico original, referencias, decisiones, cambios y validaciones. El plan actual llega a §55; las simplificaciones posteriores de Bitren y tabla tienen pruebas/evidencia, pero no una sección nueva del plan.
- `docs/rutas_ejecucion.md`: rutas activas, APIs y distinciones frente a copias históricas.
- `docs/contexto_continuidad_2026-11-19.md`: contexto anterior, especialmente cálculos del Porta; se preservó sin sobrescribirlo. Este documento actualiza los acontecimientos posteriores.
- Entrada activa: `scripts/run_app.py`, los dos `__main__.py` y `src/semi_beam/entrypoint.py`.
- UI: `src/semi_beam/ui/main_window.py` (`FBDApp`, `UnitTab`), `reactions_tab.py`, `section_check_panel.py`, `numeric_delegate.py`, `number_parsing.py`.
- Resistencia: `sections/component_check.py`, `sections/longitudinal_check.py`, `sections/longitudinal_profile.py`.
- Materiales: `materials/applicability.py`, `materials/documentation.py`, `data/materials_kgcm2.txt`.
- Motor: `engine/diagrams.py`, `reactions.py`, `optimizer_loads.py`, `variable_ei.py`, `reaction_admissibility.py`.
- Servicios: `memoria_calculo_docx.py`, `study_storage.py`, `deflection_scope.py`, `equivalent_load_description.py`, `transfer_check.py`, `weight_traceability.py`.
- No consultar `main_window copy.py`, `section_check_panel-2.py` o `legacy_unused` como si fueran las rutas activas. No eliminarlos: se preservan interfaces/usos externos desconocidos. PDF y `check_sections` tienen contratos distintos al recorrido UI/DOCX.

## 5. Contratos y estado de los 16 hallazgos

Este resumen no reemplaza la matriz y los límites documentados del plan.

| ID | Estado y contrato que debe conservarse |
|---|---|
| F01 | Corregido: par externo positivo antihorario, salto interno ΔM = −C, sin salto artificial de V; dM/dx = V entre discontinuidades. |
| F02 | Documentación corregida según la búsqueda activa de cargas reales: máximos influyen en x_t; un candidato diagnóstico no equivale a uno admisible. |
| F03 | Mitigado por restricción de alcance, NO corrección general de solvers históricos. Se retira deformación no respaldada donde no se acredita compatibilidad. Se conservan dos xfail matemáticos. |
| F04 | Descripciones de levante corregidas por modo: se elimina el apoyo direccional activo; en reales la búsqueda puede cambiar x_t. No simula contacto/suspensión automáticamente. |
| F05/F06 | DOCX coherente desde estado validado; diferencia capacidades, prescripciones, cargas y resultados; no reutiliza figuras obsoletas. |
| F07 | Evaluador común de apoyos: reacción ascendente, máximo independiente y cobertura separados; negativa significativa incompatible con contrato de vehículo. Fuerzas originales intactas. Rp2 no es apoyo. |
| F08 | OT confirmó «q siempre es descendente». q negativa se conserva como solución matemática diagnóstica/exportable, pero incompatible con diseño; cero no lleva flechas; reales usa «no aplicada» para q automática. |
| F09 | Coma/punto decimal; sin separadores de miles, notación científica manual ni recuperación silenciosa de texto inválido; internos/JSON no se confunden con entrada manual. |
| F10 | Control por pieza implementado; falta de respaldo produce incompleto/indicativo. Un incumplimiento respaldado prevalece con cobertura parcial. Documentación de varios productos sigue pendiente. |
| F11 | Precisión y flexión longitudinal implementadas en el alcance respaldado. Cobertura y resistencia separadas; no es aprobación estructural general ni cortante longitudinal. F11-R1 invalida al editar y publica al resolver, sin depender del dibujo. |
| F12 | Mapa y aislamiento de lanzadores/imports/empaquetado implementados; APIs públicas PDF/check_sections preservadas. Usos externos desconocidos no se declaran inexistentes. |
| F13 | Inicio negativo de distribuida rechazado en ambas tablas y exportación, sin recortar/omitir. Inicio cero válido. Extremo derecho no tiene una política universal nueva. |
| F14 | Rp2 sigue siendo carga transferida descendente única. Evaluador de máximo vertical independiente implementado; sin documento del enganche no se acredita capacidad real. Campos de ingreso posteriormente retirados a pedido del usuario, conservando datos previos del estudio. |
| F15 | Búsqueda devuelve el mejor evaluado según contrato si no hay factibles; no guarda un no factible como mejor factible ni declara óptimo global. |
| F16 | OT confirmó inventario manual. No hay generación automática de peso propio desde sección ni descuentos automáticos de pesos de ejes. Metadatos anteriores se conservan aunque se retiraron del ingreso habitual. |

Otros contratos importantes:

- El motor EI variable es bilateral ideal, lineal Euler–Bernoulli, tres apoyos rígidos sin asientos. Opción explícita «Tres apoyos rígidos — EI variable» sólo para cálculo directo con posiciones fijas de «Cálculo y verificación»; no búsquedas, equivalente ni rutas de unidades.
- Solución matemática, admisibilidad de apoyos, cobertura material y flexión son conclusiones distintas.
- Se usa fy **sin reducir**, FS = fy / |σ| y FS requerido una sola vez. No reducir otra vez la propiedad ni ajustar criterios al texto redondeado.
- No extrapolar geometría resistente para declarar cobertura; los intervalos sin estaciones permanecen incompletos.
- Igualdad del FS con el requerido satisface el criterio. El umbral numérico legítimo de demanda no se confunde con redondeo de presentación.

## 6. F36 y materiales pendientes

Decisión aprobada para cada ala F36 de planchuela de **127 mm de ancho**, usando su propio espesor exacto:

| Espesor nominal | Geometría exacta | fy de diseño |
|---|---:|---:|
| ½ pulgada | 12,7 mm | 355 MPa |
| ⅝ pulgada | 15,875 mm | 355 MPa |
| ¾ pulgada | 19,05 mm | 345 MPa |

- Regla única por pieza en `materials/applicability.py`; no cambia la fila global F36 ni se extiende a piso, otros anchos o espesores vecinos.
- Designaciones comerciales 15,9 y 19,0 mm no redondean la geometría modelada. No interpolar una ley de fy entre esos tamaños.
- A σ=120 MPa y FS requerido2,9: 355/120≈2,95833 cumple; 345/120=2,875 incumple.
- Certificados F36 documentados en §49: 3514164, código164696,127×12,7, mínimo355MPa,colada37226; 3514165,código200241,127×15,9,mínimo355MPa,colada37325; 3508685,código272768,127×19,0,mínimo345MPa,colada37229. El diseño aprobado no certifica trazabilidad pieza–partida de estudios antiguos.
- F24 (alma Porta) y SAE1010 (chapón) siguen necesitando identificación de producto/forma/condición/espesor y fluencia mínima garantizada. Una composición SAE o cifra orientativa no acredita fluencia. No convertir 195 MPa orientativos en garantía.
- MLC: no equiparar 12,5 y12,7mm; falta especificación por grado. STR700MC: identidad D/E y nota >8mm, distintos del máximo10mm. Hardox: fy típica sigue indicativa. STR900MC conserva respaldo específico documentado. Ver matriz §51 para restantes IDs.

## 7. Últimos cambios de uso y presentación

### Mantenimiento de ingreso y tema (§53)

- Se corrigió la pérdida de texto durante refrescos mientras el editor está abierto: teclado real, pausas, Enter/Tab/clic, Escape, Resolver/guardar/exportar usan token visible o diagnóstico de invalidez.
- Callbacks de dibujo/recálculo esperan ediciones abiertas; no vuelven a publicar resultados antiguos durante una pausa.
- Combos: denominación y fy MPa, `(ref.)` si indicativa, `fy según espesor` si no hay valor único; IDs guardados iguales.
- Estilos claro/oscuro con pares coherentes de paleta. Violeta corresponde a foco/selección, no a fallo resistente.
- Se retiró la sección independiente de trazabilidad del ingreso habitual. Metadatos manuales antiguos siguen preservados en .sbeam v3 y DOCX.

### Pedidos posteriores de simplificación

- §54: se retiró el bloque extenso inferior y «Notas» del layout; receptores internos ocultos conservan consumidores e informe. No reintroducirlos sin pedido.
- §55: tooltip de material igual al rótulo corto, sin mensaje especial extenso F36.
- En Bitren se retiraron además cuatro filas junto a Rp2: máximo vertical, unidad/modelo, fuente y condición. Sin panel alternativo. Datos anteriores conservados por estado de estudio, incluida diferencia ausente/0; nuevo estudio deja máximo sin definir, permite cálculo/exportación. No se cambia el esquema v3.

### Última simplificación funcional, ahora empaquetada

Archivos cambiados en esa tarea, anteriores al build de este cierre:

1. `src/semi_beam/ui/section_check_panel.py`.
2. `src/semi_beam/ui/main_window.py`.
3. `tests/test_section_table_presentation.py` (nuevo).
4. `tests/test_section_check_panel.py`.
5. `tests/test_study_storage.py`.
6. `tests/test_transfer_capacity.py`.

Detalles para no deshacerla:

- Tabla de 13 columnas; `COL_X=0`, `COL_HWEB=1`, `COL_TWEB=2`, `COL_DOUBLE_WEB=3`, offset4,FS5,M6,Jx7,ybar8,cmax9,Wdisp10,Wnec11,sigma12. Ver nombres exactos en código antes de editar.
- Se eliminó `COL_SEC`, cabecera y celdas «Sección». Numeración del margen permanece1–8. IDs lógicos de sección se derivan de fila+1.
- Ante fallo respaldado, la celda FS usa el mínimo `verified_fs` del verificador; sólo esa celda roja, texto numérico habitual. No usa el FS menor de una pieza indicativa para identificar el incumplimiento respaldado.
- Sin fallo respaldado y con falta de respaldo: fondo normal y «Verificación incompleta» con cifra indicativa cuando existe. Cumplimientos conservan tratamiento vigente.
- Se retiraron tooltips largos repetidos de FS/Wdisp/Wnec; otras ayudas y detalle técnico DOCX se conservan.
- Exportadores JPG siguen el color semántico. **DOCX conserva su contrato de columnas**: `build_verification_export_payload` agrega `Sección` y fila+1 sólo en el payload documental, evitando desplazar índices del generador. No reintroduce la columna visible.
- UnitTab conserva sólo `btn_solve`. Eliminados `btn_clear`, `btn_reset`, conexiones y métodos exclusivos `UnitTab.reset_tab_inputs` y `FBDApp._reset_tab`.
- Se conservan `_clear_motor_inputs` y `_plot_inputs_for_tab`: tienen consumidores compartidos de inicio/invalidation. No eliminarlos por confundirlos con las acciones retiradas.
- No se alteraron verificador resistente, unidades, materiales, criterios, solvers ni persistencia.

## 8. Evidencia y resultados de pruebas: distinguir fechas y alcance

### Históricos del plan, no ejecutados otra vez durante este build

- §51: 1027 aprobadas,2xfail,62/62 rutas conservadas.
- §52: entrega Windows; ver esa sección para recorrido completo de abrir/guardar/reabrir/exportar. No adjudicar ese recorrido completo al EXE nuevo por una simple prueba de apertura.
- §53: **1062 aprobadas,2xfail,0fallos,0omitidas,0XPASS,0errores**, 666,78s; **62/62 mecánicas idénticas**. Última suite integral documentada en el plan.
- Xfail estrictos en `tests/test_reliability_stage1_mechanics.py`: `test_three_support_variable_ei_reactions_match_independent_reference` y `test_three_support_variable_ei_elastic_compatibility`. Son evidencia de limitaciones históricas, no retirar para obtener verde.
- §54:67aprobadas,138,76s. §55:38aprobadas,30,80s. No son nuevas suites integrales.

### Validación inmediatamente anterior de tabla/botonera

Directorio externo: `C:/Users/OFT13/AppData/Local/Temp/calculeitor_table_simplify_ty6f2jab/`.

- `before.log`: tres reproducciones esperadas: tooltip largo, columna extra, FS visible indicativo1,89 frente a fallo respaldado2,56.
- Prueba ampliada: **271 aprobadas y3fallos**, 294,50s (`regressions.log`). Los fallos fueron expectativas de presentación: dos formatos DOCX4000/4000.0 y450/450.0; uno exigía el tooltip eliminado.
- Se ajustaron esas expectativas según el contrato solicitado sin cambiar valores resistentes. Una repetición intermedia encontró tuple/list en el test, también corregido.
- `final_verified.log`: **14 aprobadas**,17,48s; incluye los tres fallos anteriores. Son **274 casos distintos validados** en conjunto, no285 y no una nueva suite integral verde.
- Cubre teclado real, fila2/estación correcta, guardado/reapertura, solver→editar→solver, máximo del enganche preservado, paleta y DOCX reales con dictámenes completos.
- Archivos del grupo: `test_section_table_presentation`, `test_section_check_panel`, `test_transfer_capacity`, `test_editing_maintenance`, `test_section_demand_precision`, `test_f36_flange_design`, `test_material_applicability`, `test_ui_presentation_maintenance`, `test_study_storage`, `test_memoria_docx`, `test_longitudinal_check_ui`, `test_longitudinal_closure_review`, `test_ui_performance_regressions`, `test_main_canvas_partial_invalidation`.
- Capturas offscreen `table_light_font.png`/`table_dark_font.png`: texto, FSrojo y selección distinguibles. No afirmar revisión de Word.
- `baseline.json`, `own_changes.json`, `own_diff.patch` permiten separar cambios propios de los acumulados.

### Este cierre de build

- PyInstaller código0; EXE nativo abierto, controles comprobados por UIAutomation, cierre normal.
- Hash del EXE registrado, fuente snapshot conservada; hash de163archivos previos sin alteración antes de agregar este documento.
- `git diff --check` sin errores antes del documento; repetir al cierre documental.
- No se repitió pytest ni62rutas sólo por empaquetar. No declarar una nueva validación integral ni una revisión visual de DOCX.

## 9. Porta escalable: estudio concluido, referencias para no repetirlo

Estas cifras proceden del historial de la conversación y del contexto anterior; **no se recalcularon durante el build**. Localizar temporales/evidencias originales antes de reutilizarlas en una entrega técnica nueva.

- Caso: `Porta escalable.sbeam`, Semirremolque, equivalente, direccional levantado; dos alas F36 de127×19,05mm,fy345MPa,FSrequerido2,9.
- Dominio resistente definido500–12000mm. Antes500 y después12000 falta geometría; almaF24 y chapónSAE1010 indicativos. Salto del chapón2000mm; doblealma→simple5000mm, evaluar ambos lados.
- Alturas libres originales en3200/5000/7000mm:270/500/400mm.
- Primera variante360,3/541,9/551,7mm: mínimo≈2,732501 en2370,454mm; no bastó revisar sólo estaciones.
- Incremento común27,8mm produjo388,1/569,7/579,5mm; cargas guardadas sin peso adicional: mínimo≈2,90001954 en2178,83mm.
- Peso adicional respecto del original, densidad nominal7850kg/m³:97,998939kg en4605,855mm. Cada mm común adicional suma0,864854kg en4407,205mm. Contar ambos largueros una sola vez.
- H1: q y posiciones fijas, apoyos800/10792,4mm, levante fijo; añadir sólo peso diferencial y recalcular equilibrio.
- H2: ingresar peso diferencial por flujo normal equivalente, vuelve a resolver q,x_t y posición de levante.
- En incremento adicional s=0: FS≈2,8869995(H1),2,8966748(H2).
- Variante común s=2,5mm: alturas libres390,6/572,2/582,0mm; exteriores428,7/610,3/620,1mm (se suman dos alas de19,05mm). Masa diferencial integrada100,161074kg.
- Referencias integradas: H1FSmín2,900457314 en2163,301mm; H2FSmín2,910396308 en2163,066mm. H1demandas18923,74kgf perno/22476,42kgf grupo. Son demandas, no capacidades físicas acreditadas.
- Existió además copia H2s=0,7mm; conservarla separada de la común. Verificar ruta real y redondeo del editor0,01kgf antes de atribuir resultados a una copia guardada concreta.
- Hipótesis explícita: tara ingresada representa perfil original. No sumar masa de nuevo si ya está incluida. Gálibo, materiales pendientes y máximos físicos independientes siguen separados del control de alas.
- No reutilizar15000/22200kgf de otro caso como capacidades confirmadas de éste. EjemploLambert general:25500bruto−3300peso trídem=22200neto; tara8500incluido trídem→5200a representar en viga. Son datos de caso, no constantes generales.

## 10. Para continuar sin perder trabajo

- Abrir esta nota y los documentos específicos que correspondan al nuevo pedido. No confundir los cambios de interfaz con cambios de resistencia.
- El ejecutable actual es el de `Calculeitor_V3_tabla_ckvbpl4a`, no el antiguo Desktop/Calculeitor.exe ni las distribuciones previas.
- Cualquier cambio fuente posterior exige un nuevo build si el usuario quiere verlo en el EXE; editar Python no actualiza binarios existentes.
- Si se requieren pruebas integrales, recuperar el arnés/evidencia del plan y usar temporales externos. No presentar la última focal como suite completa.
- No cambiar `README`, plan ni otros archivos únicamente para sincronizarlos con esta nota sin un alcance solicitado. Esta nota es el entregable explícito de continuidad.
- Durante este cierre no se hizo commit, push, merge ni rebase. El histórico de Git sigue sin contener todas las correcciones locales.
