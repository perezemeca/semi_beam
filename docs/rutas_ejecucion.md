# Mapa de recorridos y consumidores de Calculeitor

**Protección añadida el 19 de noviembre de 2026 (§51 del plan):** los tres
lanzadores delegan en `semi_beam.entrypoint.main`. Este importa explícitamente
la ventana vigente y comprueba el origen de `FBDApp`, `SectionCheckPanel` y
`export_memoria_docx` antes de iniciar. Una sustitución por una implementación
alternativa falla de forma explícita, sin fallback. `calculeitor.spec` excluye
las ventanas alternativas, `case_state` y los dos scripts de dibujo históricos
del paquete de la aplicación. No se borran ni cambian sus interfaces originales.

Las APIs `sections.check.check_sections` y `services.memoria_calculo_pdf` siguen
siendo importables directamente; sus contratos de unidades/alcance se identifican
con `API_CONTRACT`. Las pruebas ejercitan lanzadores, selección incorrecta,
configuración de Analysis sin construir un EXE, conversiones con referencia
rectangular independiente y generación real de PDF. No se certifican ejecutables
preexistentes ni se presupone ausencia de consumidores externos.

Revisión F12: **18 de noviembre de 2026**, rama `main`, HEAD `f04813e71cc7817851c91b321874cd39fe46b1de`, con correcciones locales acumuladas hasta §44 del [plan](confiabilidad_etapa1_2026-11-16.md). Las referencias de línea corresponden a ese árbol; los símbolos permiten localizarlo después de nuevas ediciones. **C**: comprobado leyendo código/consumidores internos. **E**: recorrido ejecutado por pruebas, detalladas en §45 del plan. No se inspeccionó el contenido de ejecutables distribuidos ni se generó un paquete.

Este mapa ayuda a elegir dónde investigar un cambio. No reemplaza los contratos del [modelo estructural](modelo_estructural.md), el apartado «Cargas reales» del [README](../README.md) ni las limitaciones del plan. La coexistencia de un archivo o una API no demuestra que una acción de la aplicación lo ejecute.

## Entradas y recorridos vigentes

Las rutas de código de las tablas son relativas a `src/semi_beam/`, salvo las que comienzan con `scripts/`, `semi_beam/`, `legacy/` o `tests/`.

| Acción / responsabilidad | Implementación que consultar | Consumidor y evidencia |
|---|---|---|
| Ejecutar `python -m semi_beam` | `semi_beam/__main__.py:3–7` → `ui/main_window.py::main` (:3494). El bootstrap `semi_beam/__init__.py:6–11` incorpora `src/semi_beam` al paquete | C: el `__main__.py` de `src/semi_beam` también importa el mismo `main`; no seleccionan una copia por configuración. |
| Arranque alternativo y empaquetado | `scripts/run_app.py:6–25` prepara el path, logging y llama al mismo `main`; `calculeitor.spec:15–24` declara ese script en `Analysis`, con `pathex` de raíz y `src` | C: configuración inspeccionada, sin ejecutar PyInstaller. Los comandos operativos siguen en README. No implica que cualquier EXE preexistente contenga este árbol. |
| Resolver Acoplado, Semirremolque o Bitrén en equivalente | `ui/main_window.py::_solve_for_tab` (:2555–2569), `engine/equilibrium.py::solve_equilibrium`, `_solve_final_equilibrium_with_axis_lift` (:1813) | C/E: botón de `UnitTab` conectado en :1437. El levante puede llevar el resultado final al solver de dos apoyos; consultar la rama activa y la explicación compartida, no sólo el equilibrio inicial. |
| Resolver esas unidades en «Cargas reales» | `_solve_real_loads_equilibrium` (:2079) → `_search_real_load_tandem_position` (:2030) → `_evaluate_real_load_candidate` (:1971) → `engine/reactions.py::solve_reactions_2support/3support` | C/E: `tests/test_real_load_search_documentation.py` pulsa el botón, registra candidatos y hace fallar una llamada a la variante `legacy_unused` o al solver equivalente. §42 y README documentan barrido, máximos, admisibilidad y candidato diagnóstico cuando ninguno cumple. |
| Cálculo directo de «Cálculo y verificación» | `ui/reactions_tab.py::SemiTrailerReactionsTab._recompute_now` (:1108–1160) | C/E: señales/timer en :418–444. Dos apoyos y tres apoyos históricos usan `engine/reactions.py`; la opción explícita «Tres apoyos rígidos — EI variable» llama a `engine/variable_ei.py::solve_three_support_variable_ei`. No activa EI variable en las otras unidades ni búsquedas. |
| «Buscar cumplir límites» / «Buscar mejor margen» de esa pestaña | `reactions_tab.py::_start_search` (:437–438, conexiones), worker (:191) → `engine/optimizer_loads.py::search_configuration` | C: búsqueda local distinta del barrido de `UnitTab` en cargas reales. Mantiene los contratos de F15/F07; no consultar una como sustituto de la otra. La opción EI variable restringe estas búsquedas; E: prueba de cambio de modelo. |
| DCL, cortante y momento | `engine/normalize.py::normalize_inputs`, `engine/diagrams.py::build_V_M`, `view/renderer_fbd.py::render_fbd`, `view/renderer_vm.py::render_shear/render_moment` | C/E: consumidores en `main_window.py` y exportación. El DCL normalizado y el evaluador V/M tienen contratos separados: no reconstruir el solver leyendo sólo el dibujo. |
| Deformación | `main_window.py::_compute_deflection_result` (:2147); `services/deflection_scope.py::historical_deflection_restriction`; `engine/deflection.py::compute_total_deflection`; resultado propio de `variable_ei` en la opción explícita | C: la política F03 restringe tres reacciones prescritas y tres calculadas sin EI uniforme acreditado. Conserva equilibrio/DCL/V/M. La deformada no está disponible universalmente. E: opción EI variable; restricciones históricas validadas en §33, no repetidas íntegramente aquí. |
| Geometría, flexión local y longitudinal | `ui/section_check_panel.py::SectionCheckPanel`, `sections/longitudinal_profile.py`, `sections/component_check.py`, `sections/flex_check.py`, `sections/longitudinal_check.py::evaluate_longitudinal` | C/E: `main_window.py:79` y `reactions_tab.py:43` importan este panel. `_recompute_all` (:1567) actualiza filas y resumen longitudinal; `_update_longitudinal_result` (:725) usa el evaluador común. No llama a `check_sections`. |
| Admisibilidad de apoyos | `engine/reaction_admissibility.py` | C: evaluación común de F07, separada de equilibrio y flexión. Para el contrato y sus consumidores consultar §31. Rp2 es carga transferida, no un apoyo evaluado contra sí mismo (§44). |
| Guardar/cargar estudio y estado de sesión | `ui/main_window.py::SessionCache`, `UnitTab.export_state/import_state` (:1176/:1233), `FBDApp._export_study_state` (:1572), `services/study_storage.py`; estado propio de la pestaña independiente | C: no se instancia `ui/case_state.py::CaseState` en estos recorridos. No confundir caché derivado con formato `.sbeam`. |
| Memoria DOCX de la pestaña activa | `main_window.py::_export_memoria_docx` (:3155), que despacha a `_export_reactions_memoria_docx` (:2856) para la pestaña independiente; `services/memoria_calculo_docx.py::export_memoria_docx` | C/E: botón conectado en :1474. Preparación desde entradas validadas/instantáneas y figuras con datos explícitos; `SectionCheckPanel` comparte verificación/exportación de secciones. Las pruebas generan DOCX temporales y verifican contenido/datos, no paginación visual. |
| Figuras JPG | `main_window.py::_export_plots_jpg_1200` (:2751), `section_check_panel.py::_export_table_jpg` (:1705) | C: botones :1473 y panel :444. Existe también `_export_plots_jpg_1200_legacy`; el botón principal apunta al primero. No deducir el consumidor sólo por proximidad del método en el archivo. |

## Implementaciones coexistentes señaladas por F12

Se buscaron imports, llamadas y símbolos en el código Python de `src`, `semi_beam`, `scripts`, `legacy` y `tests`, y referencias en README/configuración de entrada. «Sin referencia interna encontrada» está limitado a ese árbol y búsqueda estática: no prueba ausencia de consumidores externos, carga dinámica externa o uso manual.

| Módulo / símbolo | Recorrido y consumidor encontrado | Evidencia / alcance |
|---|---|---|
| `ui/main_window copy.py` | Define otro `FBDApp` y `main`; su botón PDF (:758) llama a `_export_memoria_pdf` (:1045), que llama al servicio PDF (:1343). Importa el panel **actual** (:46) | C: ningún lanzador inspeccionado lo importa. Define `main` (:1382), pero no tiene guard final que lo invoque al ejecutar el archivo. No se ejecutó esta ventana ni se acredita su compatibilidad completa con APIs actuales. No es correcto afirmar que el PDF carece de consumidores internos. |
| `ui/section_check_panel-2.py` | Define otro `SectionCheckPanel`; `_recalc_row` (:376) calcula propiedades y FS | C: no se encontraron importadores internos, ni siquiera desde `main_window copy.py`. Sus reglas no describen la verificación actual. No se ejecutó. |
| `ui/case_state.py::CaseState` (:8) | Dataclass alternativa con `motor`, tablas separadas, `section_state`, `cached` y notas | C: sin importaciones/instanciaciones internas encontradas. Su docstring no demuestra uso como estado de las pestañas vigentes; consultar los métodos y caché de la tabla anterior. |
| `legacy/fbd_desktop.py` | Script autónomo con `main` y guard (:870/:877); `_redraw_now` (:819) → `normalize_inputs` → `render_fbd` | C: sin llamadas desde los lanzadores actuales. No ejecuta los solvers actuales de equilibrio/V/M. Posible uso manual externo pendiente de confirmar. |
| `scripts/legacy_fbd_desktop.py` | Mismo recorrido autónomo | C: contenido idéntico byte a byte al anterior en el árbol revisado. Duplicación comprobada; no se infiere cuál usa alguien fuera del repositorio. No se ejecutó ninguno. |
| `FBDApp._solve_real_loads_equilibrium_legacy_unused` (:1864) | Conserva una variante con posición procedente de otra solución; no es el barrido real actual | C/E: sólo definición y referencia del test que la reemplaza por un fallo. El test ejecuta la acción real y confirma que esa variante no interviene. No se renombra ni elimina. |
| `sections/check.py::check_sections` (:28) | API de tabla resistente con `ISection`, entradas `(x_mm, M_kgcm)`, `sigma_adm` y `n_beams`; llamada por `tests/test_sections_check.py:15` | C/E: test ejecuta la función, no sólo la importa. No se encontraron llamadas desde la UI vigente. Eso no autoriza retirar una API potencialmente consumida fuera del árbol. |
| `services/memoria_calculo_pdf.py::export_memoria_pdf` (:58) | API ReportLab que recibe datos y figuras; llamada por `main_window copy.py:1343` y `tests/test_memoria_pdf.py:41` | C/E: el test crea un PDF temporal y comprueba existencia/tamaño; no demuestra uso por el botón de la ventana vigente, ni verifica todo su contenido. Sus dataclasses no son las clases homónimas del DOCX. |

## Contratos que no deben intercambiarse

- **Ruta actual:** coordenadas en mm; fuerzas en kgf (aunque algunos identificadores antiguos dicen `kg`), q en kgf/mm y momento del motor en kgf·mm. Los proveedores del panel convierten M numérico a kgf·cm dividiendo por 10 (`main_window.py:1118–1129`, `reactions_tab.py:556–558`); V permanece numérico en kgf. El panel vigente no reconstruye la demanda a partir del texto redondeado. El [modelo estructural](modelo_estructural.md) desarrolla unidades y alcance resistente.
- **Los dos `fbd_desktop.py`:** posiciones en cm, q en kgf/cm, momentos en kgf·cm. `normalize_inputs` (:200–286) convierte una `P` exterior en un momento y suprime esa fuerza de la lista; lleva otras fuerzas exteriores al borde y recorta distribuidas a `[0,L]`. No trasladar ese tratamiento a la ruta actual ni interpretarlo como equivalencia mecánica de fuerza y par conservados. Son scripts de dibujo autónomos, sin los solvers vigentes. La copia de `main_window` sí importa el dominio actual en mm: no todos los archivos alternativos usan cm.
- **`section_check_panel-2.py`:** relee M de la celda, construye dos vigas, calcula `Wn=M/Fy`, devuelve FS=0 cuando `|Wn|≤1e−12` y compara contra 2,9 (:379–429). Esas reglas difieren del proveedor numérico, tolerancia y criterio configurable del panel vigente. No usarlas para explicar los resultados actuales.
- **`check_sections`:** multiplica I/W de una `ISection` por `n_beams` (por defecto 2), convierte a cm y usa `|M|/sigma_adm`; devuelve infinito para demanda cero y aplica redondeo superior a los campos devueltos, incluido `n` (:51–86). Es una API separada, no el verificador por componente ni la búsqueda longitudinal. Su test comprueba coherencia con las propiedades actuales de `ISection`, no certificación física de todo el catálogo.
- **PDF y DOCX:** ambos aceptan resultados preparados; el PDF no calcula reacciones. Que existan `MemoriaCaso`, `MemoriaResultados` y `MemoriaSeccion` en ambos módulos no los hace contratos intercambiables. Para cambios en la memoria del botón vigente consultar el DOCX y sus preparadores de `main_window.py`.

## Scripts y verificación del mapa

`scripts/solve_equilibrium_demo.py` llama directamente al motor equivalente con un caso construido en código; no prueba el recorrido del botón real. `scripts/smoke_check.py` importa el motor, renderizadores y DOCX y genera salidas sin UI; no sustituye las regresiones de selección de pestaña/instantánea. No se ejecutaron esos scripts en esta revisión: las pruebas seleccionadas generan artefactos únicamente en directorios temporales externos.

La evidencia ejecutada y el dictamen de F12 están en **§45 del plan**. No se agregaron pruebas que sólo busquen nombres de archivo o frases del README: se reutilizaron las que atraviesan los consumidores relevantes. Queda documentado el mapa; aislar código, decidir el destino de APIs o confirmar sus usuarios externos requiere otra tarea. Ningún archivo queda marcado como obsoleto ni autorizado para eliminación por esta revisión.
