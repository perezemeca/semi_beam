# Laboratorio de cargas — especificación y trazabilidad

## Cantidad de almas (2026-11-25)

El editor compartido incorpora la columna **Alma**, entero 1–3 por sección,
con 90 mm fijos entre caras interiores de las almas laterales. La definición
resistente se guarda ahora en **DCL v4**; siguen leyendo v1/v2/v3. La migración
de la separación antigua se avisa al cargar y deshacer carga restaura también
las cantidades triples. Contrato y compatibilidad: [almas_seccion.md](almas_seccion.md).
Las referencias a DCL v3 y 13 columnas de las revisiones siguientes son históricas.

## Decisión de cálculo por material y validación (2026-11-25)

Por decisión del usuario se aceptan los valores definidos de los materiales.
Se calcula cada componente activo y gobierna el menor FS numérico, sin filtrar
por procedencia ni respaldo documental. El dictamen compara el FS crudo con el
requerido (`>=`: Cumple; `<`: No cumple); el redondeo queda limitado a presentación.
Pantalla, colores, resumen longitudinal, laboratorio y DOCX usan este criterio.
Tensión, Wdisp y Wnec asociados al FS gobernante corresponden a ese componente.
Se conservan caso, posición, lados y empates del laboratorio.

Se retiraron las categorías «indicativo», falta de justificación/acreditación de
fluencia y sus explicaciones, incluida la marca `(ref.)` de los selectores. No
se agrega una categoría sustitutiva. Los campos internos antiguos se conservan
como compatibilidad, pero no seleccionan otro FS ni modifican el dictamen.

No cambian materiales, reglas por espesor/producto (incluida la selección F36),
fórmulas, unidades, reparto de largueros, FS requerido, cargas o tándem. Siguen
detectándose material ausente, fluencia no positiva/no finita, espesor fuera de
rango, geometría inválida y cobertura insuficiente. La ausencia de demanda
conserva su tratamiento previo. No se cambian DCL v3 ni `.sbeam`, ni se migran
estudios. Los reportes de builds previos son históricos y sus EXE no incorporan
esta modificación de fuente.

### Cambios de esta revisión

Fuente: `materials/applicability.py`, `sections/component_check.py`,
`sections/longitudinal_check.py`, `sections/shear_check.py`,
`ui/section_check_panel.py`, `services/memoria_calculo_docx.py`, bajo
`src/semi_beam/`. Se inspeccionó además `laboratory/verification.py`: reutiliza
el motor y conserva los empates sin necesitar una modificación propia.

Prueba nueva: `tests/test_material_fs_decision.py`. Se actualizaron únicamente
expectativas afectadas en `test_material_applicability.py`,
`test_material_evidence_requirements.py`, `test_material_thickness_diagnostic.py`,
`test_f36_flange_design.py`, `test_section_table_presentation.py`,
`test_section_demand_precision.py`, `test_section_check_panel.py`,
`test_longitudinal_check_ui.py`, `test_longitudinal_verification_diagnostic.py`,
`test_study_storage.py`, `test_ui_presentation_maintenance.py`,
`test_ui_performance_regressions.py` y `test_equivalent_load_sign_diagnostic.py`.
La documentación modificada es este archivo.

### Evidencia y límites

HEAD inicial: `f04813e71cc7817851c91b321874cd39fe46b1de`, working tree con cambios
previos. Se registraron 191 archivos por hash y el diff inicial; los 171 archivos
fuera de los 20 existentes intervenidos conservaron sus hashes. El único archivo
nuevo del repositorio es la prueba indicada. Se preservaron cambios previos en
AGENTS, README, spec, catálogo, motores físicos, otras pestañas y servicios.

Evidencias externas:
`C:/Users/OFT13/AppData/Local/Temp/calculeitor_material_fs_navsduqq`.
Se usó Python de `.venv`, `rtk proxy python -B .../run_tests.py`, equivalente a
`python -m pytest -p no:cacheprovider`. El wrapper invoca pytest y redirige los
temporales del conftest y Matplotlib fuera del repositorio, con bytecode
deshabilitado y `QT_QPA_PLATFORM=offscreen`.

- Focales: 256 pruebas; segunda pasada 253 aprobadas y tres expectativas antiguas
  pendientes. Reejecución de los archivos ajustados: 20 aprobadas y dos pendientes;
  esas dos aprobaron después en `final_longitudinal.xml`.
- Regresión de persistencia, secciones compuestas, DOCX/PDF, exportación y
  laboratorio: 253 pruebas, 251 aprobadas y dos expectativas antiguas de
  «indicativo»; ambas aprobaron en `final_presentation.xml` (11 aprobadas,
  incluyendo nueve de presentación).
- Regresión adicional de señales y cargas equivalentes: inicialmente 29 aprobadas
  y siete expectativas antiguas. `final_extra.xml`: **51 aprobadas**, las 36
  anteriores y las 15 pruebas del contrato numérico nuevo.
- Consolidado por identidad de test y última ejecución: **558 pruebas distintas
  aprobadas**, sin fallos pendientes, errores ni skipped. No es una ejecución de
  toda la suite. `summary.json` registra el desglose sin sumar reejecuciones.
- Oráculos independientes: alma FS=1,184; comparación sintética con alas 2,071;
  tensiones y módulos por rectángulos; umbral exacto y ±1e-12; momentos de ambos
  signos; cambio de material que desplaza el gobernante; empates entre casos;
  fluencias cero, negativas, NaN e infinitas sin aprobación. La tabla mantiene
  sus dos decimales visibles y el DOCX y resumen conservan su precisión propia;
  las decisiones siempre usan el mismo FS sin redondear.
- DOCX real generado y leído por las pruebas; colores claro/oscuro y señales
  comprobados con PySide6 offscreen. No se realizó interacción real de escritorio
  para esta revisión ni se atribuyen pruebas anteriores del EXE a este código.
- `llm-toolkit env`: Env OK; status/doctor conservan aviso fingerprint STALE.
  No se regeneraron registros ni se desactivaron controles. `git diff --check`
  aprobado.

No hubo cambios de dependencias, build, distribuciones, binarios o web; no se
generó un ejecutable ni se hicieron commit, push, merge o rebase. Los dos defectos
históricos de tres apoyos no fueron modificados ni contabilizados como aprobados.

## Contrato de integración resistente (2026-11-25)

El recorrido del laboratorio es estado de caso → `resolve_case` → `Result`
(fuerzas de reacción/cargas, distribuidas, V/M) → comparación por dominios.
El recorrido resistente existente es `SectionCheckPanel` → instantánea
`LongitudinalSectionProfile`/materiales → `evaluate_longitudinal` y
`component_flex_checks` → FS por componente, validez de datos y cobertura.
La integración reutiliza esos recorridos, sin resolver de nuevo las reacciones.

- Origen x=0 en el frente del vehículo, posiciones mm. Fuerzas internas positivas
  hacia arriba; M sagante positivo y dM/dx=V. El laboratorio conserva M en kgf·mm,
  muestra kgf·m (÷1000); el verificador recibe kgf·cm (÷10). V queda en kgf,
  incluidos ambos lados de los saltos. El adaptador de diagrama conserva signos.
- Solicitaciones del vehículo completo. `SectionCheckPanel.n_beams=2`: la sección
  I básica multiplica I/W por dos; la sección compuesta ya incorpora ambos
  largueros y usa multiplicidad uno. No se introduce un factor 1/2 adicional.
- Geometría/materiales compartidos por estudio, con editor e instancias propias.
  Se mantienen las ocho estaciones, interpolación de altura/espesor, doble alma,
  piso, bastidor, refuerzo y chapón limitado desde x=0. No se extrapolan propiedades
  para aprobar zonas sin estaciones, incluida la extensión del bitren.
- Flexión por componente/material y FS mínimo configurado, con cobertura
  longitudinal del motor actual y sus límites numéricos. Por decisión del usuario,
  los valores definidos de material son datos aceptados de cálculo: gobierna el
  menor FS numérico de todos los componentes activos, sin filtros documentales.
  `assess_checks` compara sin redondear con el FS requerido y conserva errores
  de datos y rangos de espesor. Cortante separado con FS≥1, evaluado
  en estaciones y puntos de cambio/carga, con sus límites laterales; esos puntos
  no constituyen una certificación continua de cortante en geometría variable.
  No se incorporan estabilidad, fatiga, soldaduras, interacción M–V ni deformada.
- Se conserva cada caso físico: no se mezclan M/V de casos diferentes ni se usa
  el máximo M global para todas las secciones. Advertencias de apoyos permanecen
  separadas de los resultados resistentes. Cobertura incompleta, sección ausente
  o caso inválido impiden una aprobación global completa.
- Persistencia: DCL v3 añade `beam` (regla de dos largueros y estado del
  editor); v1/v2 siguen siendo legibles sin sección inventada. No se guardan
  resultados calculados, se recalcula al cargar y Deshacer restaura todo.

Las secciones históricas siguientes describen la implementación y validaciones
anteriores; la ampliación resistente y retirada de exportaciones las actualizan.

## Uso y alcance vigentes

1. Abrir **Verificación de viga · definición y resultados**. El editor es una
   instancia independiente de `SectionCheckPanel`; inicialmente no hay estaciones
   ni sección asignadas. Definir posiciones y geometrías que cubran el dominio
   completo de los casos, además de materiales y refuerzos necesarios.
2. En vista individual se verifica el caso activo. **Comparar casos seleccionados**
   verifica todos los casos marcados, incluidos los inválidos como resultados
   «No calculable». No elegir casos sólo por el mayor momento ni mezclar esfuerzos
   de casos diferentes. Las advertencias del perno/tándem no impiden verificar
   una sección con esfuerzos calculables.
3. El resumen resistente queda visible fuera de los plegables. La tabla resistente
   identifica cada caso, punto/lado, componente/material, comprobación, M en
   kgf·cm, V en kgf y FS/exigido. Conserva empates numéricos entre casos,
   componentes y puntos evaluados (tolerancias relativas 1e-8 y absolutas 1e-10
   en utilización). La tabla original del editor corresponde al caso activo.
   «No cumple» conserva fallos numéricos aun con cobertura parcial; «Cumple»
   requiere completar todos los casos seleccionados dentro del alcance indicado.
4. **Detalle de resultados** agrupa cursor x/V−/V+/M, gobernantes de envolvente y
   tabla de extremos. Arranca contraído, admite clic, Tab y Espacio, libera el
   espacio y conserva su estado al recalcular. Abrir/cerrar no cambia los datos
   ni dispara cálculo físico. Errores y resumen resistente quedan fuera.
5. **Guardar estudio**, **Cargar estudio** y **Deshacer carga** conservan los casos
   y la definición resistente. Ya no existen las cuatro acciones Caso/Comparación
   SVG/JSON. Comparación, cursor, envolventes y backend gráfico compartido siguen
   disponibles. La prueba del backend SVG conserva los oráculos independientes;
   no representa una exportación accesible del laboratorio.

La búsqueda resistente trabaja con instantáneas sin widgets en un worker,
con un trabajo activo y la última solicitud pendiente. Cambios físicos,
selección, materiales o geometría invalidan inmediatamente resultados previos.
La cancelación se comprueba entre casos; un caso ya iniciado termina antes de
procesar la siguiente solicitud. Se descartan respuestas de revisiones antiguas.
No se alteraron el solver físico, el automático ni su prioridad.

### Evolución mínima de DCL

`format` sigue siendo `lambert-dcl-study`. Versión 3 añade:

```json
"beam": {"n_beams": 2, "section": {"...": "estado completo del editor existente"}}
```

`section` conserva ocho filas (x/altura/espesor/doble alma/separación), materiales
por componente, alas, FS mínimo, piso, bastidor/refuerzo y chapón. Se valida la
estructura, opciones, números finitos, catálogo y reparto antes de reemplazar el
estudio. No se persisten resultados. Los materiales se identifican por ID y se
resuelven con el catálogo instalado: no se congela otro catálogo dentro del DCL.
El chapón con longitud cero permanece cero y no obtiene una aprobación.

V1/V2 siguen leyéndose sin agregar sección. Si no se edita definición resistente,
se conserva V2; al editarla se guarda V3. Deshacer carga restaura el estudio completo
y recalcula. V3 no implica compatibilidad con el importador web V2, que no fue
modificado. No cambió el formato `.sbeam`.

### Cambios de esta ampliación

Nuevos: `laboratory/beam_state.py`, `laboratory/verification.py`,
`sections/shear_check.py`, `ui/laboratory_verification.py` y
`tests/test_laboratory_verification.py` (rutas de producción bajo `src/semi_beam/`).

Modificados: `laboratory/study.py`, `ui/laboratory_tab.py`,
`ui/section_check_panel.py`, `sections/longitudinal_check.py`, `ui/main_window.py`,
`view/laboratory.py`, `tests/test_laboratory_qa.py` y este documento.
Retirados: `laboratory/exports.py` y sus cuatro pruebas exclusivas en
`tests/test_laboratory_exports.py`, tras comprobar consumidores.

La extracción de cortante conserva las fórmulas y delega desde el panel original.
El motor longitudinal sólo añade un observador opcional de comprobaciones para
recuperar empates: no cambia búsqueda, cotas, criterios ni resultados originales.
Guardar/Cargar generales se encaminan al DCL cuando Laboratorio está activo.
Se reprodujo `AttributeError: QWidget ... tbl` al invocar el exportador general
desde ese contexto. La barra general está oculta en esa vista: era un problema
de entrada programática; el guardado DCL visible ya tenía su propio flujo.
El exportador `.sbeam` también omite finalizar editores ajenos cuando la pestaña
activa es Laboratorio; se conserva la aserción exacta que antes fallaba y se
comprueba que los datos exportados de las cuatro pestañas anteriores no cambian.

## Evidencia de esta ampliación (fuente, no ejecutable)

Entorno: Windows, `.venv` Python 3.11, PySide6/Matplotlib instalados, HEAD
`f04813e71cc7817851c91b321874cd39fe46b1de`, incluidos los cambios locales previos.
Se registraron hashes de 187 archivos al inicio. Fuera de los ocho modificados y
dos retirados indicados arriba, los otros 177 archivos iniciales permanecen
idénticos. Los cinco nuevos son los indicados arriba. No se tocaron distribución,
binarios, `.spec`, dependencias ni fuentes web.

Evidencias temporales:
`C:/Users/OFT13/AppData/Local/Temp/calculeitor_beam_qa_q7a09d44`.

- `validation.xml`: regresión ampliada con **374 passed, 1 failed, 2 xfailed**.
  El fallo fue la invocación del exportador general con Laboratorio activo,
  descrita y corregida arriba. Los dos `xfail(strict=True, raises=AssertionError)`
  son F03 histórico: reacciones de tres apoyos con I(x) y compatibilidad elástica
  del apoyo central. No se corrigieron ni se cuentan como éxitos.
- Tras corregir el encaminamiento y el foco de cabeceras:
  `validation_after_ui.xml`, **79 passed**. La prueba adicional del automático
  y regreso a manual dio **1 passed**. La ejecución focalizada completa dio
  **80 passed**, registrada en `validation_final.xml`. Después se añadió el
  resguardo de `_export_study_state` para repetir también la invocación exacta
  que había fallado (además del flujo público DCL): la revalidación de aislamiento
  y persistencia dio **48 passed**, en `validation_storage_final.xml`. No se atribuye ese
  último resguardo a la ejecución previa de 80 pruebas ni a la sesión de escritorio.
- `shear_extraction_equivalence.json`: **48 comparaciones exactas** con los tres
  métodos extraídos del archivo previo conservado en `before/`, para sección I y
  compuesta, 1/2/3 largueros, antes/después del chapón, V nulo/cero/positivo/negativo.
  Las pruebas nuevas añaden equilibrio e inercia/Q independientes, signos de M
  producidos por voladizo físico, unidades, reparto, materiales/componentes,
  empates, sección variable, cobertura exterior, casos inválidos, selección,
  invalidación y persistencia/undo. No se usaron pesos negativos inválidos para
  probar momentos negativos.
- La primera llamada a pytest sin `PYTHONPATH=src` falló en recolección; se corrigió
  el entorno, sin modificar dependencias. Las pruebas iniciales que usaban pesos
  negativos se corrigieron para usar cargas positivas en voladizo.
- `git diff --check`: sin errores. `llm-toolkit env`: **Env OK**.
  `status/doctor` conservan aviso **STALE**: fingerprint del 2026-09-03 con Codex
  0.152.1 frente a 0.172.0 actual; llm-toolkit 0.3.0 y RTK 0.39.0. No se borraron
  registros ni se regeneró el fingerprint para silenciar el aviso. Los seis hashes
  de AGENTS, configuración, hooks y skills coinciden con ese fingerprint.

Preparación de las ejecuciones automáticas:

```powershell
$env:Path = "$PWD\.venv\Scripts;$env:Path"
$env:PYTHONPATH = "$PWD\src"
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:QT_QPA_PLATFORM = 'offscreen'
rtk pytest -p no:cacheprovider tests/test_laboratory_verification.py tests/test_laboratory_ui.py tests/test_laboratory_qa.py tests/test_study_storage.py --junitxml=C:/Users/OFT13/AppData/Local/Temp/calculeitor_beam_qa_q7a09d44/validation_final.xml -q
rtk pytest -p no:cacheprovider tests/test_laboratory_verification.py::test_independent_editor_and_main_save_load_routing tests/test_study_storage.py --junitxml=C:/Users/OFT13/AppData/Local/Temp/calculeitor_beam_qa_q7a09d44/validation_storage_final.xml -q
```

La regresión ampliada también incluyó laboratorio engine/study, section_check_panel,
section_demand_precision, longitudinal_check/check_ui/profile/profile_ui/closure_review,
material_applicability/evidence_requirements/catalogue_traceability,
composite_section_geometry y los dos casos F03 de reliability_stage1_mechanics.
No se repitió toda la suite general de 1.201 pruebas del cierre anterior.

### Escritorio Windows real

Aplicación iniciada desde `scripts/run_app.py` mediante host temporal, plataforma
Qt `windows`, directorio de trabajo temporal. Entrada por Win32 `SendInput`;
lecturas de estado y preparación de archivos mediante instrumentación. Es una
sesión distinta de las pruebas offscreen. Archivos de usuario no utilizados.

`desktop_results.jsonl` y capturas `native_*` registran:

- Inicio con cinco pestañas, detalle contraído y «Sección no definida».
- Carga DCL V3 de tres casos, edición real de altura 450→500 mm, FS del caso
  activo 4.0536523766; controles y resultados legibles en oscuro.
- Comparación de tres casos; clic y Espacio contraen el detalle **266→27 px**
  sin cambiar revisión física (2). Se corrigió el foco de clic de las dos
  cabeceras locales, sin alterar el patrón de otras pestañas.
- Escritura de L=13000 conserva la carga en x=3583 y deja la cobertura incompleta;
  L=12400 recupera la verificación. No reaparece el recorte por prefijos escritos.
- Arrastre todavía sostenido: x=4509, campo=4509, FS cambia
  **4.0536523766→3.4370497929 antes de soltar**. El detalle conserva su estado.
- Desmarcar el primer caso cambia el conjunto verificado a IDs [2,3]. Cambiar
  material superior a F24 producía entonces «Verificación incompleta» por
  acreditación. Ese comportamiento histórico queda sustituido por la regla
  actual de FS numérico, descrita al inicio de este documento.
- Guardar/reabrir tres casos con altura 500, cargar otro estudio con 450 y
  deshacer restituye 500. Cancelación y JSON inválido preservan el estudio.
- Revisión de contraste con estilo Fusion y paleta clara explícita
  (`Window=#eeeeee`, `WindowText=#202020`), tres casos y cabeceras con teclado.
  Capturas finales: `native_beam_light_final.png`, `native_details_light_final.png`;
  oscuro: `native_beam_dark.png`, `native_governing_dark.png`.
  Una primera paleta parcial y la paleta estándar del sistema seguían mezclando
  estilos oscuros: no se toman como evidencia de un tema claro completo.

Límites: cortante sólo en los puntos declarados, sin certificación continua para
geometría variable; no estabilidad/fatiga/soldaduras/interacción M–V/flecha.
No se hizo una prueba de rendimiento exhaustiva con el máximo de 100 casos y
200 cargas por tipo. No se generó ejecutable ni se validó una nueva distribución.
El empaquetado anterior es evidencia histórica y no contiene esta ampliación.

---

## Historial anterior a la ampliación resistente

Referencia: Lambert DCL Sites v8, commit `afcce5bc4566f035e68e808ecfb0f2280e0b3512`.
ZIP original en Descargas; extracción independiente en
`C:/Users/OFT13/Downloads/Referencia_web_Lambert_DCL_v8/Referencia_web_Lambert_DCL_v8`.
Los fuentes y tests de referencia se mantienen intactos. No son dependencias de ejecución.

## Auditoría y decisiones

La aplicación vigente usa `src/semi_beam/ui/main_window.py`, PySide6 y Matplotlib.
Antes de esta implementación tenía cuatro pestañas, sin laboratorio. Los momentos del motor
están en kgf·mm y la presentación histórica en kgf·cm. El laboratorio usa mm/kgf
internamente y divide momentos por 1000 para mostrarlos en kgf·m. No convierte ni
modifica los resultados de otras pestañas.

`engine/optimizer_loads.py` busca también cargas y tiene objetivos, pasos y límites
distintos. `engine/reactions.py` incluye modelos de tres apoyos distintos de Rd
impuesta. No se reutilizan esos solvers. Se implementa un paquete Python aislado
`laboratory`, con el esquema web como estado y sin JavaScript/Node en producción.
Se reutilizan PySide6, Matplotlib y el parser decimal de la aplicación.
La persistencia `.sbeam`, los verificadores y los informes existentes quedan fuera
del cambio. Los cambios previos del working tree se preservan (31 archivos
versionados modificados y numerosos archivos nuevos al iniciar).

## Plan y matriz

| RF | Evidencia web | Componente desktop | Prueba | Estado |
|---|---|---|---|---|
| 01 | engine.mjs solve | laboratory/engine.py | test_laboratory_engine: test_analytic, test_rear_load_and_linked_directional, test_node_parity_manual_and_auto | implementado; pruebas OK |
| 02 | app.mjs controls/input; compare.mjs changeLength | laboratory/study.py; ui/laboratory_tab.py | test_length_preserves_totals_and_exterior; test_overlap_jumps_and_derivative; test_import_ranges_preserved_and_file_cancel_invalid_undo | implementado; pruebas OK |
| 03 | engine.mjs extremos; app.mjs chart/probe | laboratory/engine.py; view/laboratory.py | test_live_slider_decimal_invalid_and_recovery; test_cases_comparison_cursor_and_no_selected; paridad de curvas/extremos | implementado; pruebas OK; capturas revisadas |
| 04 | tandem.mjs completo | laboratory/tandem.py | test_optimization_constraints_and_fallback; test_moment_objective_against_independent_dense_scan; test_auto_fractional_link_disable_and_stale; paridad Node | implementado; pruebas OK |
| 05 | app.mjs initial/cases/addCase | laboratory/study.py | test_isolation_delete_reset_and_load_undo; test_cases_comparison_cursor_and_no_selected | implementado; pruebas OK |
| 06 | compare.mjs; app.mjs renderComparison | laboratory/compare.py; view/laboratory.py | test_envelopes_cross_tie_and_domains; test_domain_disappearance_has_right_limit_without_fictitious_ramp; tests UI | implementado; pruebas OK |
| 07 | study.mjs; app.mjs exportStudy | laboratory/study.py; laboratory/exports.py | test_laboratory_study; test_laboratory_exports; test_import_ranges_preserved_and_file_cancel_invalid_undo | implementado; pruebas OK |

Orden: motor/estado → vista individual → automático → casos/comparación → archivos,
con pruebas por incremento y regresión final. El optimizador conserva candidatos
analíticos, barrido `max(1,(hi-lo)/12000)`, refinamientos y tolerancias web
(factibilidad/desempates de utilización 1e-10; momento 1e-7). No se afirma
optimalidad global demostrada. El trabajo automático debe ejecutarse sobre copias
con descarte de resultados obsoletos, sin bloquear el arrastre.

## Validación de referencia inicial

`node test.mjs`, `node auto-test.mjs`, `node study-test.mjs`, `node smoke.mjs`:
los cuatro pasaron. Smoke usa un DOM simulado, no es validación visual.

## Uso y flujo desktop

La pestaña «Laboratorio de cargas» se crea al seleccionarla por primera vez. Los
controles ocupan el panel izquierdo; sus resultados y comandos de archivo ocupan
el derecho. Al volver a otra pestaña se recupera su panel existente. No se agrega
contenido de laboratorio a `.sbeam`; se usa «Guardar .dcl.json» dentro del laboratorio.

1. Elegir caso y unidad; editar geometría y cargas mediante texto (coma/punto),
   botones de paso 1 y sliders. Cada carga distribuida mantiene su total.
2. Activar automático y elegir prioridad; bitren permite editar el recorrido.
   La búsqueda no modifica las cargas ni calcula carga útil máxima.
3. Marcar los casos deseados y activar comparación/envolventes. La tabla incluye
   advertencias y diagnósticos; los casos inválidos se excluyen de los diagramas,
   los sobrecargados calculables se incluyen. El cursor muestra ambos lados de V.
4. Guardar estudio completo v2 o exportar datos v1/SVG del activo o seleccionados.
   Cargar valida todo antes de sustituir; Deshacer carga recupera el anterior.

Los cambios numéricos actualizan estado inmediatamente y el render se agrupa cada
65 ms (throttle, no espera a soltar el slider). Búsquedas automáticas usan copias
en QThreadPool y caché de entradas; una revisión obsoleta no puede actualizar
estado ni publicar resultados. Mientras busca, se dibujan **entradas actuales en
la última posición b**, identificadas como provisionales. Al terminar se conserva
la posición exacta, incluso fraccionaria. Exportar recalcula desde una copia
validada y no usa gráficos provisionales ni resultados serializados.

Los rangos de sliders son los de la web. El texto conserva valores importados
fuera de esos rangos; la sincronización visual del slider nunca cambia el dato.
Como los controles HTML numéricos de referencia, el texto permite escribir un
valor fuera del rango sugerido; se aplican la validación física del motor y,
al guardar/importar, los límites estructurales del esquema. No se recortan datos
válidos de archivos para acomodarlos a un slider.

## Validación anterior de la implementación (offscreen)

Entorno existente, sin instalar dependencias ni empaquetar:

```powershell
$env:Path = "$PWD\.venv\Scripts;$env:Path"
$env:PYTHONPATH = "$PWD\src"
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:QT_QPA_PLATFORM = 'offscreen'
rtk proxy python -m pytest -p no:cacheprovider tests/test_laboratory_engine.py tests/test_laboratory_study.py tests/test_laboratory_exports.py tests/test_laboratory_ui.py -q
```

Resultado focalizado: **55 passed in 12.31s** (incluye cambios rápidos durante
búsqueda automática y aplicación exacta del último estado). Se usó el fallback documentado en
README y docs/validacion: `rtk pytest` devolvió `No tests collected`; la ejecución
directa del Python de `.venv` sí ejecuta los tests. El primer intento sin
PYTHONPATH falló al importar `semi_beam`; se corrigió el entorno de ejecución.

La paridad usa Node solamente como oráculo de desarrollo: 41 estados manuales y
automáticos, reacciones, geometría final, posiciones/valores de extremos y 81
secciones por estado (V izquierda/derecha, M). Tolerancias: absoluta 1e-6 kgf o
kgf·m en curvas/reacciones y 1e-5 en extremos/posiciones, relativa 1e-10. Cubren el
redondeo de operaciones IEEE-754 y desempates sin tolerar desviaciones de 1 mm.
Además hay soluciones analíticas independientes y barrido denso de momento
cada 2 mm. Para ejecutar paridad fuera de esta máquina, configurar
`LAMBERT_DCL_REFERENCE` con la carpeta que contiene `dist/engine.mjs`; sin Node
o fuente local solo se omite el test de paridad, nunca el motor productivo.

Capturas offscreen de la ventana completa, individual y comparada, revisadas en
1600×1000. El plugin offscreen devuelve una base de fuentes vacía: para esas
capturas se registró `C:/Windows/Fonts/segoeui.ttf` en el proceso de validación;
no se cambió la tipografía global de la aplicación. Archivos de captura en
Descargas: `laboratorio_individual.png`, `laboratorio_comparacion.png`,
`laboratorio_tabla.png`. SVG individual y comparado también se renderizaron con
QtSvg para inspección, usando la fuente DejaVu Sans registrada en ese proceso.
Los tests ejercitan movimiento con slider presionado, sincronización, cursor,
entrada inválida/recuperación, selección de pestañas y archivos con diálogos
simulados. No equivalen a una sesión manual de ratón sobre el escritorio físico.

Regresión completa, comando `rtk proxy python -m pytest -p no:cacheprovider -q`:
**1201 passed, 2 xfailed, 1 failed in 921.52s**. El único fallo fue
`test_about_action_is_single_button_at_top_bar_right`, cuya aserción esperaba
exactamente las cuatro pestañas anteriores. Se actualizó únicamente esa lista
para incluir «Laboratorio de cargas» y su reejecución dio **1 passed in 1.53s**.
No se repitió la suite entera por esa actualización de expectativa.

Durante la corrida general se añadieron cuatro pruebas de motor y una prueba de
arrastre automático, y se ajustaron cancelación/etiquetas. La suite focalizada
final de 55 pruebas verificó esas revisiones; tras el último ajuste visual de
flechas verticales, los cuatro tests de exportación volvieron a pasar
(`4 passed in 1.69s`). En esa revisión no quedaron fallos funcionales conocidos;
los hallazgos posteriores de QA se detallan al final de este documento.
`rtk git diff --check`: sin errores. Las validaciones no generan un ejecutable.

Interoperabilidad adicional: lectura sin modificar los cuatro `.dcl*.json`
existentes en Descargas (`Completo`, sus dos comparativos y `Escalable_1_2…`):
10 + 12 + 12 + 3 = **37 casos calculables**. Seis roundtrips
Python → `parseStudy/serializeStudy` de la web → Python conservaron íntegramente
los datos normalizados (esos cuatro estudios, inicial v2 y exportación v1).

## Diferencias deliberadas y límites

**Defecto visual web comprobado:** caso vacío con L=b=10.000 y caso bitren con
L=10.000, a=0, b=12.000, P=1.200 en x=14.000. `comparisonGrid` web entrega muestras
M consecutivas x=10.000 (envolvente superior 0) y x=10.125 (-2.025 kgf·m), pero
`envelopeAt(...,10001)` devuelve -2.000,2. La polilínea web dibuja una rampa
artificial después de desaparecer el caso corto. Desktop agrega `nextafter(end,
+infinity)` para mostrar el límite por derecha y el salto de dominio, sin
introducir un cero fuera del caso ni cambiar ecuaciones. También evita calcular
intersecciones de pares fuera de sus dominios. Prueba específica en
`test_domain_disappearance_has_right_limit_without_fictitious_ramp`.

El importador limita bytes UTF-8 reales a 5 MiB y rechaza NaN/Infinity; además
respeta 100 casos, 200 cargas por tipo, magnitud absoluta 1e9, IDs seguros únicos,
unidades y longitudes de texto UTF-16 del esquema web. Los borradores de geometría
inválida pero finita se pueden guardar/importar. La entrada de un archivo inválido
no sustituye el estudio ni su opción de deshacer.

No hay prueba de óptimo global para la búsqueda de momento: se conserva el método
de la referencia. No hay cálculo resistente, de estabilidad, de flecha ni reparto
por largueros. SVG/JSON de resultados bloquean cualquier seleccionado inválido y
permiten advertencias de reacción. La aplicación ejecuta todo en Python/PySide6,
sin Node, webview ni Internet. Los 11 SHA-256 de la referencia se verificaron OK.

## Archivos de esta implementación

- `src/semi_beam/laboratory/{__init__,engine,tandem,study,compare,exports}.py`.
- `src/semi_beam/ui/laboratory_tab.py` y `src/semi_beam/view/laboratory.py`.
- Integración mínima en `src/semi_beam/ui/main_window.py`: pestaña diferida, stack
  de resultados y guardas para separar el render histórico.
- `tests/test_laboratory_{engine,study,exports,ui}.py` y este documento.
- Una aserción en `tests/test_study_storage.py` actualiza la lista esperada de
  cuatro pestañas para incluir la quinta. Se preservan las modificaciones previas
  de ese archivo.

No se cambiaron dependencias, solvers compartidos, `.sbeam`, verificadores ni
exportadores DOCX/PDF. No se ejecutaron commit, push, merge, rebase, build de
ejecutable ni modificaciones/publicaciones del sitio.

## Cierre de QA del código fuente — 2026-11-25

Alcance: contrastar el reporte anterior, validar interacción nativa y respaldar la
envolvente con valores independientes. Se leyeron AGENTS.md, RTK.md y las skills
locales RTK-Codex/Caveman-Codex. Se inspeccionaron integración diferida, señales,
revisiones/cancelación del trabajo automático, comparación, render, exportación,
persistencia y pruebas. No se modificaron ecuaciones ni dependencias.

### Integración

`main_window.py` registra una sola pestaña de laboratorio. Su creación diferida
está protegida por `self.laboratory is None`. El cambio previo de
`test_about_action_is_single_button_at_top_bar_right` conserva una comparación
exacta de las cinco etiquetas y su orden; no sustituye igualdad por inclusión ni
relaja cantidad. Se dejó intacto. En Windows se recorrieron los índices
1,2,3,4,3,2,1,0,1,2,3,4: las cinco pestañas siguieron accesibles y el stack de
resultados permaneció en dos páginas después de reabrir el laboratorio.

### Envolvente: causa y reproducción independiente

Caso A vacío: L=10.000, a=0, b=10.000, modo 3. Caso B bitren: L=10.000,
a=0, b=12.000, modo 3, única carga P=1.200 kgf en x=14.000 mm. Sin distribuidas.
Por equilibrio, B tiene Rp=-200 y Rt=1.400 kgf. Sus valores independientes son:

- M=-0,2x kgf·m hasta x=12.000; después M=1,2x-16.800 hasta x=14.000.
- V=-200 kgf entre 0 y 12.000; V=1.200 entre 12.000 y 14.000.
- En x=12.000, V−=-200 y V+=1.200; en x=14.000, V−=1.200 y V+=0.
- La envolvente superior M es cero hasta x=10.000 inclusive. Al desaparecer A,
  debe seguir B: en x=10.001 vale -2.000,2 y en x=10.050 vale -2.010 kgf·m.

La causa de la rampa de referencia es interpolar desde el último punto que incluye
A (10.000,0) hasta la siguiente muestra sin A (10.125,-2.025). El muestreo cambia
de conjunto de casos entre ambos puntos. El `nextafter(end,+inf)` existente en
Python representa el límite derecho sin prolongar A fuera de su dominio. No hizo
falta modificar `compare.py` ni la web; no se exige reproducir su defecto.

Las nuevas pruebas verifican máximos/mínimos punto a punto, exclusión fuera del
dominio, ambos lados de V, interpolación de las líneas realmente dibujadas y
coordenadas de los paths del SVG (tolerancia 0,002 por redondeo de coordenadas).
También verifican cruces no coincidentes con la grilla: cargas 1.000@2.500 y
1.300@7.500 sobre apoyos 0/10.000, cruce x=2.500/0,575=4.347,82608696 mm;
empate, segmentos a ambos lados y selección/deselección hasta cero casos.
Los valores esperados proceden de equilibrio, no de la función corregida ni de
Node. La captura nativa `15_envolvente_sin_rampa_windows.png` confirma el salto.

### Defectos reproducidos y correcciones mínimas

1. En el tema oscuro de Windows, los extremos de la tabla tenían texto blanco
   sobre verde claro: contraste medido 1,15. Se fijó el primer plano `#203e49`
   para las celdas resaltadas, manteniendo fondo y criterios de selección.
2. El campo numérico inválido heredaba blanco sobre rosa claro: contraste 1,24.
   Se agregó el mismo primer plano únicamente al estilo de error. Ambas pruebas
   fallaron antes y pasan después con contraste mínimo 4,5; se revisaron capturas
   nativas antes y después.
3. Al reemplazar L=12.400 por «14000», cada prefijo aplicaba el recorte del modelo:
   «1» dejaba permanentemente a=1 en vez de 800 y perdía posiciones originales.
   Se reprodujo con eventos de teclado antes de corregir. Cada edición textual
   de L ahora previsualiza desde una copia de los casos al comenzar esa edición;
   al terminar se descarta la copia. La actualización sigue siendo continua.
   Confirmar 6.000 y luego ampliar a 14.000 conserva el recorte confirmado.
   No se cambió la regla de `change_length`, ni el comportamiento de otros campos.
   La regresión y el teclado real verificaron apoyos 800/10.300 y cargas
   3.583/9.440 después de escribir 14.000 en los tres ejemplos.

Cambios de esta revisión: `src/semi_beam/ui/laboratory_tab.py`, nuevo
`tests/test_laboratory_qa.py` (nueve pruebas parametrizadas incluidas), y este
documento. Los cambios de implementación y otros trabajos ya presentes se
preservaron; no deben confundirse con este delta de QA.
La comparación SHA-256 contra los 173 archivos registrados al iniciar solo
detectó cambios en la UI del laboratorio y este documento; el test QA es nuevo.
`main_window.py`, la aserción previa de pestañas y AGENTS.md quedaron intactos
respecto del inicio de esta revisión.

### Interacción en escritorio disponible

Aplicación iniciada desde `.venv` mediante `scripts/run_app.py`, plugin Qt
**windows**, ventana visible 1720×980. Automatización de ratón/teclado con Win32
`SendInput`, lectura del estado Qt y capturas de su ventana. Es interacción real
automatizada sobre el escritorio, no una sesión humana ni ejecución offscreen.
Los diálogos de archivo de esta sesión fueron nativos, sin reemplazarlos por mocks.
Instrumentación y estudios sintéticos en TEMP; no se guardaron estudios del usuario.

| Comprobación | Resultado concreto |
|---|---|
| 1. Apertura y navegación | Cinco pestañas accesibles, laboratorio único; secuencia indicada arriba. |
| 2. Arrastre continuo | P1 de 3.583 a 4.612 mm: Rp de 14.304,579 a 12.625,684 kgf antes de soltar. Tándem arrastrado hasta 10.850 mm, con resultados actualizados mientras seguía presionado. |
| 3. Slider/campo/paso | Valor del campo coincide durante arrastre; flecha de 10.850 a 10.851 mm. Coma decimal «4200,25» aceptada. Longitud comprobada otra vez tras la última corrección. |
| 4. Cursor | En x=4.200,25: V−=12.990,354; V+=-2.509,646 kgf; M=46.152,210 kgf·m; salto de 15.500 kgf. |
| 5. Automático/prioridades/manual | Caso uniforme independiente: L=10.000, a=0, W=30.000. Prioridad momento b=7.071,070 (10.000/√2); capacidad b=6.756,756757 (150.000.000/22.200). Al desactivar se conserva la posición exacta. |
| 6. Direccional 1+2 | b=10.000, offset=2.500 → d=7.500 mm, Rd=9.200 kgf. |
| 7. Casos independientes | Duplicación a cuatro casos; editar fuerza de copia a 12.000 deja original en 15.500 kgf. |
| 8. Comparación/envolventes | Activar/desactivar envolventes y excluir caso actualiza curvas; caso mínimo sin rampa verificado en ventana nativa. |
| 9. Exterior bitren | b=13.000 y carga x=15.000 sobre L=12.400; M final aproximadamente 1,49e-11 kgf·m. |
| 10. Persistencia | Guardado v2 exacto; cancelar conserva edición; JSON inválido `{}` muestra error y conserva estudio; carga restaura guardado; Deshacer carga recupera edición; hash del archivo fuente intacto. |
| 11. Exportación | SVG individual/comparado y JSON individual/comparado creados mediante diálogos, XML y versión 1 de datos verificados. |
| 12. Cambios rápidos | 16 movimientos con automático activo y botón sostenido. Última W=31.983; Rp=9.225,865385 y Rt=22.757,134615, verificadas por equilibrio. b=7.027,027027; revisión 26 estable tras 0,7 s, resultado no provisional; separación máxima observada del temporizador de 50 ms: 0,313 s. Sin bloqueo persistente ni bucle observado. |

Hubo intentos de automatización interrumpidos por foco/movimiento ajeno a la ventana
y un conflicto transitorio del archivo de comunicación del harness. No se contaron
como aprobados. La fase de cambios rápidos se repitió satisfactoriamente después
de que el usuario confirmó disponibilidad del teclado/ratón. En la comprobación
adicional de longitud se seleccionó la pestaña por instrumentación, tras dos
intentos de navegación del harness sin efecto; la escritura sí usó teclado Win32.
La navegación completa ya estaba comprobada en la primera fase. Las instancias de
prueba se cerraron normalmente.

### Ejecuciones y límites de la evidencia

| Momento | Resultado y alcance |
|---|---|
| Reporte previo: suite general antes del ajuste de pestañas | 1.201 passed, 1 failed, 2 xfailed, 921,52 s. No es una suite general verde posterior. |
| Reporte previo: después de actualizar la aserción | Una prueba de pestañas aprobada; focalizada de 55 aprobada; cuatro de exportación aprobadas tras ajuste visual, según el registro anterior. |
| QA: reproducciones | Dos pruebas de contraste fallaron antes de corregir; después, prueba de escritura L falló con `1.0 != 800`. |
| QA: después del contraste | 64 passed, 2 xfailed en 11,05 s. |
| QA: después del último cambio de longitud | **65 passed, 2 xfailed en 11,27 s**; 55 existentes del laboratorio + 9 nuevas QA + 1 contrato de pestañas + 2 diagnósticos xfail. |
| Referencia externa | 11 hashes SHA-256 comprobados intactos nuevamente. Los cuatro scripts web, seis roundtrips y 37 casos son evidencia anterior; no se presentan como nuevas ejecuciones. |

Comando final, desde la raíz y el entorno habitual:

```powershell
$env:Path = "$PWD\.venv\Scripts;$env:Path"
$env:PYTHONPATH = "$PWD\src"
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:QT_QPA_PLATFORM = 'offscreen'
rtk proxy python -m pytest -p no:cacheprovider tests/test_laboratory_engine.py tests/test_laboratory_study.py tests/test_laboratory_exports.py tests/test_laboratory_ui.py tests/test_laboratory_qa.py tests/test_study_storage.py::test_about_action_is_single_button_at_top_bar_right tests/test_reliability_stage1_mechanics.py::test_three_support_variable_ei_reactions_match_independent_reference tests/test_reliability_stage1_mechanics.py::test_three_support_variable_ei_elastic_compatibility --junitxml=C:\Users\OFT13\AppData\Local\Temp\calculeitor_qa_zf27mszv\validation_final.xml -q -rx
```

Los dos resultados esperados son **xfail estrictos**, `raises=AssertionError`,
no éxitos ordinarios. JUnit los identifica como `skipped type="pytest.xfail"`:
`test_three_support_variable_ei_reactions_match_independent_reference` (F03:
reacciones de tres apoyos ignoran I(x)) y
`test_three_support_variable_ei_elastic_compatibility` (F03: desplazamiento no
cumple compatibilidad del apoyo central con I variable). Son ajenos al laboratorio
y continúan pendientes. No se repitió la suite completa por el ajuste de pestañas.

También se usó `rtk pytest -p no:cacheprovider` en las pruebas QA y
`rtk git diff --check` sin errores. `llm-toolkit status/doctor` detectaron RTK y
skills correctos, con aviso de fingerprint STALE; `llm-toolkit env` devolvió
**Env OK**, versión 0.3.0. No se reinstaló ni modificó configuración. Los avisos
de Flutter/Dart ausentes no corresponden al stack Python de este proyecto.

Evidencias locales temporales:
`C:/Users/OFT13/AppData/Local/Temp/calculeitor_qa_zf27mszv/` contiene
`desktop_results.jsonl`, `validation_final.xml`, fixtures `envelope_minimal.dcl.json`
y `automatic_uniform.dcl.json`, scripts de escritorio y capturas. Destacan
`15_envolvente_sin_rampa_windows.png`, `16_auto_cambios_rapidos_windows.png`,
`17_longitud_teclado_windows.png` y las capturas `14_*` del contraste corregido.
No son archivos versionados y pueden desaparecer con la limpieza de TEMP.

Repetición manual breve: iniciar `.venv\Scripts\python.exe scripts\run_app.py`
sin `QT_QPA_PLATFORM=offscreen`; abrir Laboratorio; escribir L=14.000 en los
ejemplos y verificar posiciones; cargar el fixture mínimo y recorrer x≈10.050
(evitar el ajuste del cursor al extremo de 10.000); cargar el uniforme y alternar
prioridades, arrastrar sin soltar y regresar a manual; guardar, cancelar carga,
cargar y deshacer la carga, y exportar en una carpeta temporal.

La validación solicitada del código fuente queda cerrada con las correcciones
anteriores y sin defectos reproducidos pendientes dentro del alcance revisado.
La prueba de respuesta no certifica todas las combinaciones ni el volumen máximo
de importación. No se validó un binario empaquetado. El siguiente paso es el
procedimiento existente de build en una tarea posterior; aquí no se generó
ejecutable, ni se modificaron web, build/dist, dependencias o estudios del usuario,
ni se hicieron commit, push, merge o rebase.

## Distribución posterior

El 2026-11-25 se generó y validó un ejecutable nuevo en una tarea de empaquetado
autorizada posteriormente. El [informe de empaquetado](empaquetado_laboratorio_2026-11-25.md)
registra ruta, SHA-256, corrección mínima del backend SVG en el spec y pruebas
realizadas sobre el EXE. Esas evidencias son distintas de las pruebas de fuente
de las secciones anteriores.
