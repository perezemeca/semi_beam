# Calculeitor / semi_beam — contexto para Claude y revisión por Codex

Fecha de preparación: **4 de diciembre de 2026**. Idioma del producto: español.

Este documento reúne el contexto funcional, técnico y de interfaz necesario para mejorar la UI del proyecto. Está pensado para compartirlo con Claude, junto con el código cuando deba implementar cambios. **Claude trabajará en el diseño y la implementación de la UI; Codex revisará los cambios, sus regresiones y su coherencia con el funcionamiento existente.**

El pedido actual es preparar este traspaso. Este documento no significa que el rediseño esté implementado, probado ni aprobado. Las propuestas de UX se identifican como propuestas, separadas del comportamiento existente.

## 1. Lectura rápida

- Es una aplicación **de escritorio Windows, Python + PySide6 + Matplotlib**, para cálculo estructural preliminar de chasis y carrocerías de acoplados, semirremolques y bitrenes.
- Nombre visible: **Calculeitor**. Paquete Python: `semi_beam`. Versión declarada en el código: **3.0.0**.
- Hay cinco pestañas: **Acoplado**, **Semirremolque**, **Bitren**, **Cálculo y verificación** y **Laboratorio de cargas**.
- Se calculan equilibrio, reacciones, diagramas de cuerpo libre/cortante/momento, deformada donde corresponde y verificación resistente de secciones. Se guardan estudios y se exportan memorias DOCX en los recorridos principales.
- El laboratorio tiene estado, motor de cargas, comparación de casos y persistencia propios. Reutiliza el motor resistente compartido. No debe tratarse como una copia de las pestañas de unidades.
- La mejora buscada es facilitar navegación, ingreso de datos, lectura de resultados y comprensión de errores. **Conservar el significado físico, la precisión interna, las validaciones y la compatibilidad de archivos.**
- No se pidió migrar a web, React, Electron, una API ni otro stack. La implementación de partida es el escritorio actual.
- Hay numerosos cambios locales y archivos nuevos sin commit. Un checkout del último commit no representa el proyecto actual.

## 2. Estado de referencia y alcance de esta inspección

Directorio de trabajo original: `C:\Users\OFT13\Desktop\semi_beam`.

HEAD observado: `f04813e71cc7817851c91b321874cd39fe46b1de`. Esta identidad **no incluye** las modificaciones locales posteriores: hay cambios en motores, materiales, persistencia, exportación, UI, pruebas y documentación; también módulos nuevos como `laboratory/`, `entrypoint.py` y verificadores especializados.

Se revisaron estructura, documentación técnica, lanzadores, componentes principales de UI, contratos numéricos, formatos de estudio y pruebas relevantes. Se consultaron las versiones instaladas. Para esta entrega documental no se ejecutó la suite de pruebas, no se abrió la aplicación para una inspección visual nueva y no se construyó un EXE. Las observaciones de layout provienen del código y de antecedentes documentados.

Al iniciar el trabajo de Claude, registrar el estado local y una referencia de los archivos que vaya a modificar. Comparar su entrega contra **esa referencia**, no atribuirle todo el diff contra HEAD. Preservar archivos no relacionados, estudios del usuario y ejecutables existentes. Si se trabaja en otra carpeta, incluir los módulos locales sin seguimiento necesarios; copiar solo archivos versionados omitiría funcionalidad vigente.

## 3. Qué problema resuelve y cómo se utiliza

El usuario define una unidad y su geometría longitudinal, apoyos o capacidades, cargas y secciones resistentes. Examina el equilibrio, la posición del grupo de ejes, las reacciones y los diagramas; después verifica la sección y documenta el resultado.

El modelo representa el vehículo longitudinalmente como una viga. La sección resistente puede reunir dos largueros doble T y componentes adicionales. Es una herramienta técnica: una interfaz más sencilla debe permitir entender qué se está verificando, qué dato falta y qué resultado corresponde a la configuración actual.

Flujo principal existente:

1. Seleccionar la pestaña de unidad.
2. Definir configuración, longitud y geometría de apoyos.
3. Seleccionar modo de carga y cargar sus datos.
4. Resolver o recalcular; inspeccionar la posición de tándem y moverla cuando corresponda.
5. Definir materiales, componentes y estaciones de sección.
6. Consultar resultados y diagnósticos.
7. Guardar `.sbeam`, exportar gráficos o generar memoria DOCX.

Flujo del laboratorio:

1. Elegir, crear o duplicar casos y definir geometría/cargas.
2. Usar posición manual o búsqueda automática con su prioridad.
3. Consultar un caso o comparar los seleccionados con envolventes.
4. Definir la viga compartida del estudio y consultar la verificación por caso.
5. Guardar/cargar `.dcl.json`; deshacer una carga de estudio cuando corresponda.

## 4. Funciones por pestaña

| Pestaña | Función y particularidades |
| --- | --- |
| Acoplado | Configuración longitudinal de acoplado; carga equivalente o real; posición del grupo; verificación de sección. |
| Semirremolque | Configuraciones estándar/escaladas, con direccional y `1+1+1`; offset, levante, carga equivalente o real. |
| Bitren | Primera especie; incorpora la carga transferida del segundo perno rey `Rp2`; puede tener acciones fuera del largo carrozable. No mostrar controles de direccional ajenos a esta unidad. |
| Cálculo y verificación | Flujo independiente de dos/tres apoyos, cargas, límites y búsqueda. Tiene selección explícita del modelo de reacciones, incluida la variante de tres apoyos rígidos con EI variable. No tiene el selector equivalente/reales de las unidades. |
| Laboratorio de cargas | Varios casos, longitud común, unidades/configuraciones propias, movimiento de tándem, búsqueda por momento o capacidad, comparación y envolventes, verificación resistente compartida y archivo DCL. Se construye al seleccionarlo por primera vez. |

### 4.1. Carga distribuida equivalente

Modo histórico y predeterminado en las tres pestañas de unidad. Las reacciones prescritas determinan un caso base y se calcula una `q` equivalente para cerrar equilibrio. `q` no representa automáticamente carga útil disponible.

`q < 0` se mantiene como resultado diagnóstico, con su signo, pero se identifica como incompatible con el contrato de carga descendente. `q = 0` significa que no se necesita carga equivalente adicional.

Mover el tándem conserva la base de carga equivalente y recalcula cuando el modelo lo permite. Con tres apoyos fuera de la posición base, no se inventa un reparto: debe elegirse explícitamente el modelo existente de EI constante. Esta elección es de sesión. El archivo conserva la posición, pero no evita la confirmación del modelo al reabrir ese caso.

### 4.2. Cargas reales

Las cargas se ingresan directamente y no se agrega `q` equivalente automática. `Rp/Rt/Rd` ingresadas actúan como **máximos admisibles**, no como reacciones impuestas.

La sugerencia inicial y el botón de resolver buscan posiciones cada 50 mm en un intervalo nominal entre `Lc/2` y `Lc + 3000 mm`, ajustado por la geometría. Entre candidatos admisibles se minimiza el máximo porcentaje de uso de capacidades; los empates se resuelven por cercanía al centro del intervalo y después por orden de evaluación.

Si no hay candidatos admisibles puede mostrarse un candidato diagnóstico calculable. No convertirlo en una aprobación. Un máximo ausente o cero no acredita cumplimiento en esta evaluación de apoyos. La búsqueda no garantiza un óptimo continuo.

Tras obtener posición de trabajo, las ediciones ordinarias recalculan allí. Solicitar otra sugerencia es una acción diferente de mover manualmente el tándem. Los conteos de una búsqueda anterior no deben seguir apareciendo como si describieran una configuración editada.

### 4.3. Cargas, dominio y levante

- Tabla de unidades: `Tipo`, `Magnitud`, `Posición / centro [mm]`, `Longitud [mm]`.
- Tipos: puntual, distribuida y momento. La longitud corresponde a distribuidas.
- En una distribuida, la magnitud es la **fuerza total**: intensidad = fuerza / longitud. Se permiten superposiciones y filas idénticas; sus aportes se suman.
- No hay plantillas automáticas de contenedor o maquinaria ni interpretación del objeto transportado.
- `L` puede ser largo carrozable y no todo el dominio físico. No imponer universalmente `x <= L`; sí conservar las validaciones de coordenadas negativas y del modelo específico.
- El levante agrega la acción descendente implementada: 1300 kgf para direccional o 1200 kgf para el primer eje en los grupos correspondientes. Con direccional levantado se retira ese apoyo, conservando la posición geométrica donde actúa la carga.
- Conmutar levante conserva la posición de trabajo y recalcula. No debe iniciar una nueva búsqueda silenciosa.
- `Rp2` debe permanecer en el equilibrio y diagramas del bitren como acción transferida descendente. No evaluarlo como un apoyo contra su propia magnitud.
- Hay controles de trazabilidad de pesos y un máximo independiente del enganche posterior. Son datos manuales; no generan automáticamente tara, peso propio ni descuentos. En ese máximo independiente, vacío y cero tienen significados distintos.

## 5. Arquitectura y archivos que debe conocer Claude

Las rutas de la siguiente tabla son relativas a la raíz del repositorio.

| Archivo o carpeta | Responsabilidad |
| --- | --- |
| `semi_beam/__init__.py`, `semi_beam/__main__.py` | Bootstrap para ejecutar el paquete desde la raíz. |
| `src/semi_beam/__main__.py`, `src/semi_beam/entrypoint.py` | Entrada común; comprueba el origen de ventana, panel y exportador vigentes. |
| `scripts/run_app.py` | Lanzador alternativo y entrada de PyInstaller. |
| `src/semi_beam/domain/` | Viga, cargas, apoyos, casos, resultados y convenciones del dominio. |
| `src/semi_beam/engine/equilibrium.py` | Equilibrio con carga equivalente. |
| `src/semi_beam/engine/reactions.py` | Reacciones de dos y tres apoyos del recorrido histórico. |
| `src/semi_beam/engine/variable_ei.py` | Opción explícita de tres apoyos con EI variable. |
| `src/semi_beam/engine/diagrams.py` | Evaluación y muestreo de V/M; discontinuidades. |
| `src/semi_beam/engine/deflection.py` | Integración de deformación. |
| `src/semi_beam/engine/reaction_admissibility.py` | Admisibilidad de apoyos, separada del equilibrio. |
| `src/semi_beam/engine/optimizer_loads.py` | Búsqueda de la pestaña independiente; no es la búsqueda de las unidades ni la del laboratorio. |
| `src/semi_beam/sections/` | Geometría, perfil longitudinal, flexión por componentes, cortante y cantidad de almas. |
| `src/semi_beam/materials/`, `src/semi_beam/data/materials_kgcm2.txt` | Catálogo, aplicabilidad y reglas de propiedades de materiales. |
| `src/semi_beam/ui/main_window.py` | `FBDApp`, `UnitTab`, `CollapsibleBox`, caché de sesión, señales, solución, gráficos y exportaciones principales. |
| `src/semi_beam/ui/reactions_tab.py` | `SemiTrailerReactionsTab`: cálculo/verificación independiente. |
| `src/semi_beam/ui/section_check_panel.py` | `SectionCheckPanel`: editor compartido, preview, tabla, contexto resistente y exportación de secciones. |
| `src/semi_beam/ui/laboratory_tab.py` | Controles, estado visible, trabajadores y resultados del laboratorio. |
| `src/semi_beam/ui/laboratory_verification.py` | Integración de editor compartido y verificación de casos en segundo plano. |
| `src/semi_beam/ui/tandem_position.py` | Control sincronizado de posición y selección de modelo. |
| `src/semi_beam/ui/number_parsing.py`, `numeric_delegate.py`, `number_presentation.py` | Validación, edición, conservación de precisión y presentación numérica. |
| `src/semi_beam/view/` | Renderizadores FBD/V/M, hover, posición de etiquetas, estilo y vista del laboratorio. |
| `src/semi_beam/laboratory/` | Motor propio, estudio, comparación, búsqueda de tándem, definición de viga y adaptación resistente. |
| `src/semi_beam/services/study_storage.py` | Lectura/escritura y selección de versión `.sbeam`. |
| `src/semi_beam/services/memoria_calculo_docx.py` | Exportación vigente de memoria DOCX. |
| `src/semi_beam/services/` | Además: alcance de flecha, presentación de posición/carga equivalente, trazabilidad, transferencia, logging y branding. |
| `assets/branding/`, `assets/templates/` | Icono y plantilla DOCX utilizados también por el ejecutable. |
| `tests/` | 80 archivos `test_*.py` observados; pruebas físicas, UI, persistencia, exportación y rendimiento. |
| `calculeitor.spec` | Empaquetado Windows onefile; incluye recursos y backends Matplotlib QtAgg/SVG. |

Los archivos de UI son extensos: aproximadamente 3854 líneas en `main_window.py`, 2364 en `section_check_panel.py`, 1365 en `reactions_tab.py` y 689 en `laboratory_tab.py` al preparar este documento. Parte de la coordinación de cálculo vive dentro de la UI; modificar esos archivos no implica que el cambio sea puramente visual.

Recorrido conceptual principal:

```text
Widgets → validación → estado de pestaña → solver correspondiente
                                          ↓
                          solución / apoyos activos / diagnóstico
                                          ↓
                              diagramas numéricos V/M
                                  ↓               ↓
                           renderizadores    sección / flecha
                                  └──────┬────────┘
                              pantalla y memoria

Guardar estudio ← entradas y definición; no usar texto redondeado como modelo
```

### Código coexistente que no debe confundirse con la UI vigente

`src/semi_beam/ui/main_window copy.py`, `section_check_panel-2.py`, `case_state.py`, `legacy/fbd_desktop.py` y `scripts/legacy_fbd_desktop.py` no son los componentes elegidos por el lanzador actual. El spec excluye esas alternativas de la aplicación.

`sections/check.py` y `services/memoria_calculo_pdf.py` conservan APIs y consumidores específicos. La existencia de un exportador PDF no significa que el botón vigente lo utilice. No borrar estas implementaciones como parte de un rediseño ni copiar sus reglas al panel actual. Consultar [el mapa de recorridos](docs/rutas_ejecucion.md), teniendo en cuenta sus notas de actualización y las líneas que puedan haber cambiado.

## 6. Contratos físicos que el rediseño debe conservar

Esta sección describe el software inspeccionado; no constituye una validación normativa ni una nueva revisión del modelo de ingeniería.

### Unidades y signos

| Magnitud | Contrato |
| --- | --- |
| Posiciones y geometría | mm; algunos espesores comerciales se eligen en pulgadas. |
| Fuerza y reacción | kgf, aunque varios rótulos históricos dicen kg. |
| Distribuida interna | kgf/mm; la tabla recibe fuerza total. |
| Momento interno | kgf·mm. |
| Momento en panel resistente | kgf·cm: dividir el momento interno por 10. |
| Momento en gráficas del laboratorio | kgf·m: dividir el momento interno por 1000. |
| Inercia | mm⁴ en geometría; cm⁴ en tabla. |
| Módulo resistente | cm³ en tabla. |
| Tensión | kgf/cm² en verificaciones presentadas. |

Fuerzas internas positivas hacia arriba; cargas descendentes positivas para el usuario. Momento interno sagante positivo. Un par externo positivo antihorario produce un salto negativo en M. En tramos regulares, `dM/dx = V`. Mantener límites laterales de saltos; no suavizarlos ni interpolar a través de discontinuidades.

### Sección y resistencia

- Se consideran dos largueros simétricos. La I básica duplica su capacidad; la sección compuesta ya contiene ambos largueros. **No dividir nuevamente las solicitaciones ni duplicar otra vez la inercia.**
- La geometría compuesta usa rectángulos, centroide común y Steiner. Componentes: vigas, bastidor lateral C, piso, chapón inferior y refuerzo de bastidor.
- El bastidor activo es estructural. El refuerzo depende del bastidor y aporta su área neta; no contar dos veces sus intersecciones con las alas.
- El chapón inferior solo aporta en su tramo desde `x=0` hasta la longitud definida.
- El editor tiene ocho filas y doce columnas. Las entradas por estación incluyen posición, altura, espesor y **Alma**, cantidad entera de 1 a 3.
- Las almas laterales tienen **90 mm fijos entre caras interiores**. Tres almas agregan una central; no son tres secciones completas. Ver [cantidad de almas](docs/almas_seccion.md).
- La cantidad de almas cambia discretamente por estación. Altura/espesor se interpolan y se reconstruye la geometría; no se interpola directamente `I`.
- La cobertura necesaria para declarar verificación completa debe mantenerse. Que un proveedor geométrico pueda prolongar una sección extrema no autoriza aprobar dominio sin cobertura.
- Para cada componente, `sigma = |M|·|y|/I`, `Wnec = |M|/sigma_lim`, `Wdisp = I/|y|` y `FS = Wdisp/Wnec`, con unidades coherentes.
- Gobierna el **menor FS numérico** de los componentes activos válidos. Wnec, Wdisp y tensión mostrados deben corresponder a ese mismo componente.
- La decisión compara FS **sin redondear** con el requerido; valor inicial del panel: 2,9. Mostrar 2,90 no vuelve aprobatorio un resultado inferior a 2,9.
- Por decisión ya implementada, los valores definidos de materiales son datos aceptados de cálculo: no filtrar el FS por respaldo documental ni reintroducir estados retirados de «indicativo» o marcas `(ref.)`. Sí conservar errores de material ausente, valor no finito/no positivo, espesor fuera de rango y geometría inválida.
- «Sin demanda a flexión» es distinto de «faltan datos», «error» y «no cumple». No convertir ausencia de demanda o de datos en FS=0.
- Cortante y flexión tienen comprobaciones separadas. En laboratorio, cortante usa FS exigido 1 y puntos/lados evaluados; no es una certificación continua de cualquier geometría variable.

### Deformada y límites del modelo

El recorrido histórico integra M/EI y aplica sus condiciones de apoyo y precurvatura. Hay restricciones explícitas para ciertas configuraciones de tres apoyos. El modelo EI variable de la pestaña independiente es una selección específica, no una opción aplicada a todas las búsquedas. Consultar `services/deflection_scope.py` y las pruebas correspondientes antes de modificar mensajes o disponibilidad.

No anunciar deformada disponible universalmente. El laboratorio resistente no incorpora deformada. El software no acredita automáticamente fatiga, pandeo, torsión, soldaduras, acción compuesta real, distribución transversal desigual ni interacción M–V. Un resumen de UI debe indicar a qué comprobación pertenece su estado.

## 7. Edición numérica, precisión y estados

El código distingue **valor interno**, **texto visible** y **edición explícita del usuario**. Esa distinción es crítica para sliders, archivos, resultados y exportación.

El contrato actual no es «todos los campos aceptan cualquier decimal». `FlexibleDoubleSpinBox` tiene edición entera por defecto; determinados campos de sección habilitan dos decimales. Hay delegates con contratos propios. Algunas etiquetas usan `ceil_text` y otras `fixed_text`. Aunque ciertos nombres/documentos históricos hablan de decimales generales, la clasificación vigente está en el código y las pruebas.

Reglas a conservar:

- Consultar `input_decimals` y el delegate del campo antes de sustituir un widget.
- Donde se admiten decimales, aceptar coma o punto según el parser vigente. No interpretar separadores de miles como una cantidad distinta.
- Rechazar tokens malformados, exponentes/unidades cuando no están permitidos y NaN/Infinity; no «repararlos» silenciosamente.
- Conservar el texto inválido y una indicación comprensible. No restaurar un número anterior y publicar resultados como si fuera la nueva entrada.
- El foco, Enter sin edición, una actualización visual o un cambio de tamaño no deben redondear el valor interno.
- Los valores importados o calculados pueden conservar más precisión que la permitida en una edición manual. No truncarlos al refrescar widgets.
- No calcular desde una celda formateada; usar proveedores numéricos y estado original.
- Antes de guardar, resolver o exportar, confirmar las ediciones activas y validar. Un clic en exportar mientras una celda está en edición debe usar esa edición o informar su error.
- No reutilizar resultados de una configuración anterior después de un error o un cambio físico.

Referencias de regresión: `test_numeric_input_contract.py`, `test_integer_presentation.py`, `test_decimal_presentation.py`, `test_editing_maintenance.py`, `test_export_state_consistency.py`.

## 8. Persistencia y exportación

### Estudios `.sbeam`

JSON administrado por `services/study_storage.py` y los exportadores/importadores de estado de pestaña. `STUDY_FILE_VERSION = 5`; se selecciona la versión necesaria según datos:

| Versión | Dato que requiere esa evolución |
| --- | --- |
| 1 | Recorrido histórico. |
| 2 | Selección de modelo EI variable. |
| 3 | Trazabilidad y controles independientes no vacíos. |
| 4 | Posición de trabajo del tándem. |
| 5 | `web_count` por fila. |

Los estudios antiguos siguen teniendo rutas de lectura. Sin modo de carga se interpreta equivalente. Las cantidades de almas se validan antes de importar pestañas. La doble alma histórica se migra según `sections/web_configuration.py`; separaciones antiguas distintas de la actual generan aviso. Abrir no debe reescribir el archivo original.

### Estudios del laboratorio `.dcl.json`

Formato `lambert-dcl-study`. Lectura de v1/v2/v3/v4; la definición resistente con cantidades de almas usa v4. Sin definición resistente se conserva la compatibilidad correspondiente y no se inventan estaciones.

Incluye casos, longitud común, selección/vista y, cuando existe, definición compartida de viga. No se guardan resultados calculados como fuente de verdad. La carga valida antes de sustituir el estudio; deshacer restaura casos y definición.

El importador limita a 5 MiB UTF-8, 100 casos y 200 cargas por tipo, además de validar números finitos, identificadores y unidades. Los rangos visuales de sliders no deben recortar datos importados válidos. DCL y `.sbeam` son formatos distintos; el laboratorio no se agrega implícitamente a `.sbeam`.

### Salidas

Los recorridos principales tienen exportación de gráficos JPG, tabla de sección y memoria DOCX. La memoria debe usar la solución vigente y su posición, completar lo pendiente y ocultar marcadores hover. Exportar no debe iniciar otra búsqueda ni mezclar entradas nuevas con resultados anteriores.

En el laboratorio **se retiraron** las cuatro acciones Caso/Comparación SVG/JSON de resultados. Se conserva guardar/cargar estudio, comparación y envolventes. La presencia del backend SVG o de pruebas históricas no significa que esos botones sigan disponibles. No hay que reincorporarlos para reproducir una captura antigua.

Los archivos `Forestal.sbeam`, `Porta escalable.sbeam`, documentos, DXF, imágenes y EXE existentes son material del usuario/histórico. Usar copias para pruebas; no sobrescribirlos ni asumir que un EXE representa el código local actual.

## 9. UI actual y puntos de intervención

### Estructura observada en código

- Ventana `FBDApp` con tamaño inicial 1500×850 y splitter horizontal.
- Panel izquierdo con mínimo de 380 px; tamaño inicial del splitter 380/1120.
- Las cinco pestañas están en el panel izquierdo. El contenido de las unidades tiene scroll y bloques plegables.
- Bloques principales: equilibrio/posición, cargas y verificación de sección. Los bloques de unidad se inicializan contraídos.
- A la derecha hay acciones de archivo/exportación y cuatro ejes apilados: FBD, V, M y deformada. Canvas principal con mínimo de 980 px de altura dentro de scroll.
- El laboratorio ocupa el área derecha con su propio `results_widget`; utiliza un canvas con mínimo de 850 px y sus propios controles/estados.
- El editor de sección tiene formulario de dos columnas, preview manipulable y tabla de doce columnas. La altura adicional se destina a la tabla. El resumen longitudinal del panel está oculto en el layout actual, aunque sigue disponible para consumidores/exportación.
- El laboratorio mantiene un resumen resistente visible y un bloque «Detalle de resultados» contraído, que agrupa cursor y tabla de extremos.

Estas medidas y la concentración de controles explican áreas que conviene evaluar visualmente: navegación en ancho reducido, tablas extensas, recorrido vertical y descubrimiento de acciones. No afirmar que cada problema está reproducido en la máquina del usuario sin abrir la UI.

### Propuesta de prioridades para Claude

Estas son recomendaciones iniciales, no requisitos gráficos aprobados:

1. **Jerarquía y navegación.** Hacer evidente qué unidad/caso está activo y qué pasos faltan. Evaluar que las cinco áreas sean localizables sin depender de flechas de pestañas en un panel estrecho.
2. **Ingreso de datos.** Agrupar geometría, cargas y sección por tarea; colocar unidades junto a los campos; distinguir entradas editables de resultados sin depender solo del color.
3. **Resultados principales.** Facilitar la lectura de posición, reacciones, FS gobernante y diagnóstico. Mantener separados equilibrio calculable, admisibilidad de apoyos, flexión, cortante y cobertura.
4. **Espacio disponible.** Evitar controles recortados, botones inaccesibles y columnas perdidas. Usar layouts flexibles, scroll deliberado y tamaños basados en contenido/fuente.
5. **Errores accionables.** Indicar campo/fila y corrección necesaria; mantener visible el diagnóstico aunque un panel esté plegado. No reemplazar un error físico por una notificación que desaparece enseguida.
6. **Consistencia visual.** Espaciado, tipografía, botones, colores de estado, focus y tooltips compartidos. Compatibilidad con tema claro/oscuro y escala de Windows.
7. **Gráficos técnicos legibles.** Mejorar tamaño de etiquetas, márgenes y asociación de colores con casos sin cambiar datos, signos, saltos ni escalas de unidades.

La propuesta puede usar navegación por tareas, resúmenes compactos y detalles expandibles. Conservar acceso a toda la información técnica. Evitar un asistente que obligue al usuario experto a repetir pasos cada vez que cambia una carga.

## 10. Rendimiento, señales y actualización

El código ya contiene optimizaciones y pruebas que forman parte del comportamiento esperado:

- Cargas/apoyos/geometría longitudinal invalidan la solución y los gráficos correspondientes.
- Cambiar solo material actualiza resistencia sin reconstruir innecesariamente el canvas principal.
- En unidades, cambios geométricos de sección pueden conservar FBD/V/M y actualizar preview, resistencia y deformada. Sin caché/artists válidos se usa el replot completo.
- La pestaña independiente tiene su recorrido propio; EI variable puede hacer que cambiar sección afecte también a reacciones. No aplicar una optimización general que ignore esa dependencia.
- Cambiar de pestaña o terminar resize puede exigir replot completo; tiene prioridad sobre actualizaciones parciales pendientes.
- Durante arrastre de tándem se agrupan movimientos y se usa el más reciente. En unidades, la parte costosa de deformada/verificación longitudinal puede quedar pendiente hasta soltar.
- Los trabajadores del laboratorio operan con instantáneas, revisión/cancelación y descarte de respuestas obsoletas. No leer ni modificar widgets desde un worker.
- Plegar un bloque, redimensionar o cambiar presentación no debe alterar el modelo físico ni emitir señales de edición falsas.
- Preservar desconexión/reconexión de hover y gestión del cierre de trabajadores. No acumular conexiones con cada cambio de pestaña.

## 11. Stack y ejecución

Requisitos declarados: PySide6>=6.6, Matplotlib>=3.8, NumPy>=1.26, ReportLab>=4.0, python-docx>=1.1. Desarrollo: pytest>=8.0 y PyInstaller>=6.0. Los requisitos son mínimos, no un lockfile.

Entorno observado durante esta preparación:

| Componente | Versión local |
| --- | --- |
| Python | 3.11.9 |
| PySide6 | 6.11.0 |
| Matplotlib | 3.10.8 |
| NumPy | 2.4.4 |
| ReportLab | 4.4.10 |
| python-docx | 1.2.0 |
| pytest | 9.0.3 |
| PyInstaller | 6.19.0 |

Leer primero [AGENTS.md](AGENTS.md), incluidas sus referencias locales. En PowerShell, preparar PATH antes de comandos del proyecto:

```powershell
$env:Path = "$PWD\.venv\Scripts;$env:Path"
rtk git status --short
rtk git diff --stat
```

Arranque desde raíz, con el entorno existente:

```powershell
rtk proxy python -m semi_beam
# Alternativa:
rtk proxy python scripts/run_app.py
```

Si se prepara un entorno nuevo, instalar `requirements-dev.txt`, que incluye los requisitos de ejecución. No actualizar dependencias del entorno existente como efecto lateral de mejorar estilos.

Para pruebas sin ventana visible:

```powershell
$env:QT_QPA_PLATFORM = "offscreen"
rtk pytest -p no:cacheprovider
```

Hay antecedentes de fallos del wrapper RTK por imports o recolección. Si ocurre, conservar el error y usar el intérprete de `.venv` mediante:

```powershell
rtk proxy python -B -m pytest -p no:cacheprovider -q
```

`QT_QPA_PLATFORM=offscreen` corresponde a pruebas; quitar esa variable del proceso/terminal antes de comprobar la ventana real. `tests/conftest.py` dirige temporales a `.pytest_tmp` del checkout y redefine fixtures temporales; tenerlo presente al aislar evidencia.

Smoke y revisión de diff:

```powershell
rtk proxy python -B scripts/smoke_check.py
rtk git diff --check
```

El smoke genera artefactos y no reemplaza pruebas de interacción. Para documentación solamente no es necesario ejecutarlo.

Empaquetado, cuando la entrega lo requiera:

```powershell
rtk proxy python -m PyInstaller .\calculeitor.spec --noconfirm --clean
```

Salida habitual: `dist/Calculeitor.exe`. Usar una salida nueva si deben preservarse builds anteriores. No presentar un EXE viejo como resultado del rediseño. Validar recursos, inicio y recorridos en el ejecutable exacto entregado.

RTK se usa para inspecciones/validación; `.rtk/` no se versiona. CodeBurn es observabilidad, no validación funcional. Consultar la alerta local conforme a AGENTS; el aviso WARNING encontrado al preparar este documento era histórico. No cambiar hooks/configuración para ocultar avisos. No hacer commit, push, merge ni rebase como parte implícita de esta tarea.

## 12. Validación esperada del rediseño

Elegir pruebas según alcance. No cambiar expectativas físicas para que pase una modificación visual. Si una prueba de layout necesita adaptación deliberada, explicar el nuevo comportamiento y conservar la comprobación funcional.

| Cambio | Pruebas existentes que conviene consultar/ejecutar |
| --- | --- |
| Layout principal y gráficos | `test_main_plot_layout.py`, `test_main_canvas_invalidation.py`, `test_main_canvas_partial_invalidation.py`, `test_resize_performance.py` |
| Panel de sección | `test_section_panel_layout.py`, `test_section_table_presentation.py`, `test_section_check_panel.py`, `test_section_preview_renderer.py` |
| Edición y presentación | `test_numeric_input_contract.py`, `test_numeric_input_normalization.py`, `test_integer_presentation.py`, `test_decimal_presentation.py`, `test_editing_maintenance.py`, `test_ui_presentation_maintenance.py` |
| Movimiento/búsqueda/levante | `test_tandem_live_controls.py`, `test_tandem_position.py`, `test_optimizer_loads_ui.py`, `test_reaction_admissibility_ui.py`, `test_active_deflection_supports.py` |
| Laboratorio | `test_laboratory_ui.py`, `test_laboratory_qa.py`, `test_laboratory_verification.py`, `test_laboratory_study.py` |
| Archivos y memoria | `test_study_storage.py`, `test_export_state_consistency.py`, `test_memoria_docx.py`, `test_web_count.py` |
| Rendimiento/señales | `test_ui_performance_regressions.py`, `test_main_replot_performance.py`, `test_section_preview_performance.py` |
| Arranque | `test_entrypoint_isolation.py`, `test_release_identity.py` |

Todas las rutas de pruebas de esta tabla están dentro de `tests/`. Si el cambio toca conexiones, preparación de datos o proveedores resistentes, ampliar a los tests de motor implicados. La suite amplia es apropiada antes de dar por terminada una reestructuración transversal.

### Comprobación visual e interacción

Propuesta de matriz: ventana de 1366×768 y 1920×1080, ancho reducido mediante splitter, escalas Windows 100/125/150 % cuando el entorno lo permita, temas claro/oscuro y teclado. Son objetivos de validación del rediseño, no resultados ya obtenidos.

Comprobar al menos:

1. Acceso a las cinco pestañas y regreso sin pérdida de estado.
2. Crear/editar cargas, incluidas superpuestas, momento puntual y bitren exterior.
3. Cambio equivalente/reales con etiquetas correctas y diagnóstico de candidato no admisible.
4. Arrastrar tándem, escribir posición, usar flechas y conmutar levante; datos y gráficos coinciden.
5. Materiales, componentes y cantidades 1/2/3 de almas; resultado y preview coherentes.
6. Escribir un dato inválido, cambiar de foco y exportar: no publicar el valor anterior como vigente.
7. Guardar/reabrir copias de estudios actuales y antiguos; mantener precisión y avisos de migración.
8. Laboratorio: caso activo, selección múltiple, envolvente, cobertura incompleta, definición compartida y deshacer carga.
9. Generar DOCX desde la edición vigente; comprobar valores y legibilidad de figuras/tablas.
10. Resize y cambio de pestaña durante actualizaciones; no bloquear UI ni mostrar resultados de otra revisión.

Separar resultados de pruebas Qt offscreen de interacción real. Una captura bonita no demuestra que funcionen cálculos, foco, guardado o exportación.

### Evidencia histórica: cómo interpretarla

`docs/validacion.md` y los informes de etapas contienen ejecuciones de fechas distintas. Por ejemplo, `docs/almas_seccion.md` registra una regresión de 1265 passed, 22 failed y 2 xfailed, seguida de 58 passed focalizados después de corregir expectativas. No equivale a una ejecución completa final de 1323 pruebas ni a evidencia nueva de esta entrega.

Persisten antecedentes de xfail estrictos asociados a tres apoyos/EI variable. Leer su motivo y estado actual antes de interpretar una corrida. No ocultarlos, contarlos como aprobados ordinarios ni modificar el modelo para resolverlos dentro de un cambio cosmético.

## 13. Discrepancias documentales que no deben propagarse

| Texto histórico | Contexto actual a conservar |
| --- | --- |
| README describe cuatro pestañas principales | El código agrega Laboratorio de cargas como quinta pestaña. |
| Doble alma y separación editable | Editor vigente: Alma 1–3, 90 mm fijos entre caras interiores laterales. |
| Estudios actuales solo v3/v4 o DCL v3 | `.sbeam` soporta v5; DCL con la nueva definición usa v4. Hay selección por datos y compatibilidad anterior. |
| Materiales «indicativos» o sin acreditación no gobiernan | La decisión reciente usa el menor FS numérico de componentes activos, conservando errores de datos/rango. |
| Laboratorio sin resistencia | Ya integra verificación de viga por casos con motor compartido. |
| Cuatro exportaciones Caso/Comparación SVG/JSON | Se retiraron de la UI del laboratorio; guardar estudio permanece. |
| Toda presentación acepta/muestra decimales del mismo modo | Hay contratos actuales enteros y de dos decimales, con precisión interna preservada. |
| Deformada siempre disponible | Su disponibilidad depende del modelo y del alcance acreditado por el código; laboratorio no la incorpora. |
| PDF es la memoria del botón vigente | El recorrido principal utiliza DOCX. PDF es una API coexistente. |
| Un build de noviembre representa la fuente actual | Los informes de builds documentan instantáneas anteriores a cambios posteriores de materiales/almas/presentación. |

Para resolver contradicciones: inspeccionar el consumidor vigente, sus pruebas y la decisión documental más reciente. No resolver por fecha de un archivo aislado ni copiando código histórico. Este documento es una fotografía del estado inspeccionado y deberá actualizarse si el proyecto evoluciona.

## 14. Documentación de apoyo

- [README principal](README.md): operación y funcionalidades de unidades; tiene apartados históricos que requieren las salvedades anteriores.
- [Modelo estructural](docs/modelo_estructural.md): unidades, hipótesis, componentes y límites.
- [Rutas de ejecución](docs/rutas_ejecucion.md): consumidores vigentes y coexistentes.
- [Laboratorio](docs/laboratorio_cargas.md): leer primero las actualizaciones superiores; las secciones posteriores contienen historia.
- [Cantidad de almas](docs/almas_seccion.md): contrato actual, migración y evidencia.
- [Validación](docs/validacion.md): historial y referencias de pruebas.
- [Plan de confiabilidad](docs/confiabilidad_etapa1_2026-11-16.md): decisiones y seguimiento de hallazgos; consultar por tema, no asumir que todo sigue pendiente.
- [Auditoría inicial](docs/auditoria_2026-11-16.md): antecedentes, no lista automática de defectos actuales.
- [Continuidad de noviembre](docs/contexto_continuidad_2026-11-19.md) y [tabla/build](docs/contexto_reanudacion_2026-11-19_tabla_build.md): contexto anterior a ampliaciones posteriores.
- [Build de laboratorio](docs/empaquetado_laboratorio_2026-11-25.md) y [build de viga DCL3](docs/empaquetado_viga_dcl3_2026-11-25.md): evidencia de esos binarios concretos, no de una nueva distribución.

## 15. Trabajo entre Claude y Codex

### Alcance sugerido para Claude

Preparar una propuesta concreta de jerarquía visual y aplicarla de manera incremental a la aplicación PySide6 existente. Priorizar layouts, navegación, legibilidad, feedback y componentes visuales reutilizables. Si hace falta separar widgets de archivos grandes, conservar interfaces y dependencias verificadas; no mezclar con una reescritura del motor.

Entregar:

- Descripción breve del problema de uso resuelto y del nuevo comportamiento.
- Lista de archivos modificados y diff respecto del estado previo a su intervención.
- Capturas antes/después de las vistas afectadas, con tamaño/tema usados.
- Comandos y resultados reales de pruebas; indicar qué no pudo comprobar.
- Casos de interacción comprobados, límites conocidos y cambios deliberados de layout.
- Identificación expresa de cualquier modificación ajena a presentación: señales, validación, formatos, cálculo o dependencias.

No editar simultáneamente los mismos archivos desde Claude y Codex. Completar una entrega identificable y luego revisarla. Compartir este documento no establece por sí solo una conexión automática entre ambos agentes.

### Responsabilidad de Codex en la revisión posterior

Codex revisará el diff atribuible a Claude, ejecutará la validación pertinente y contrastará resultado funcional/visual con este contexto. Prestará especial atención a precisión, estado pendiente/obsoleto, migraciones, exportación de ediciones activas, dependencias EI/sección, workers y rendimiento.

La revisión deberá distinguir defectos bloqueantes, observaciones de UX y preferencias opcionales. Un cambio de UI no está listo si oculta estados no calculables, pierde datos, altera resultados o rompe archivos. Los tests verdes deben acompañarse de comprobaciones visuales de las pantallas modificadas cuando sea posible.

### Mensaje listo para iniciar el trabajo con Claude

> Estamos trabajando en Calculeitor / semi_beam. Lee CONTEXTO_PARA_CLAUDE.md y las instrucciones del repositorio. Quiero una UI más amigable, clara y consistente en la aplicación de escritorio PySide6 existente. Conserva los cálculos, la precisión, la persistencia y los comportamientos descritos. Usa el código local completo, que incluye cambios sin commit; registra una referencia antes de editar. Presenta una propuesta concreta de organización visual y trabaja en cambios incrementales verificables. Entrega el diff atribuible a tu intervención, capturas y resultados de pruebas, indicando límites pendientes. Codex revisará tu trabajo. No reintroduzcas controles ni reglas retirados por seguir documentación histórica, ni migres el proyecto a otro stack como parte implícita del rediseño.

Si Claude recibe solo este Markdown, podrá preparar una propuesta contextualizada. Para implementar y validar deberá disponer también del código actual y los recursos necesarios. El siguiente paso para la revisión de Codex será recibir esa implementación identificable o sus cambios en este workspace.
