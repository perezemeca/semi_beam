# Cantidad de almas por sección

La columna **Alma** sustituye «Doble alma» y «d alma [mm]». Cada fila conserva
un entero de 1 a 3, inicialmente 1. El espesor de esa fila se aplica a todas
sus almas. La tabla pasa de 13 a 12 columnas; no se retiran otros resultados.
Se conserva la altura libre `h_web_mm` y la regla vigente de `h_viga`.

La coordenada transversal local `u=0` es el centro de la planchuela de cada
larguero, independiente de la posición longitudinal `x`. Con espesor `e`:

| Alma | Intervalos transversales en mm |
|---|---|
| 1 | `[-e/2, e/2]` |
| 2 | `[-45-e, -45]` y `[45, 45+e]` |
| 3 | Los mismos laterales, más `[-e/2, e/2]` |

Los 90 mm se miden entre caras interiores laterales. Con tres almas, cada
espacio libre junto a la central mide `45-e/2`. Se rechazan espesores que
excedan las planchuelas o no dejen espacio libre para la central; no se
ensanchan las planchuelas. La cantidad es discreta por estación: se mantiene
desde la estación izquierda hasta la siguiente, donde rige la nueva fila.
Altura y espesor mantienen su interpolación existente; la separación no se interpola.

`sections/longitudinal_profile.py` construye los rectángulos consumidos por
propiedades, flexión/cortante existentes, perfil longitudinal, preview y DOCX.
Solo se añaden almas, no copias de alas ni accesorios. El Steiner de la flexión
vertical usa las coordenadas verticales existentes; el desplazamiento `u` no
se usa como altura. Se mantiene el menor FS numérico por componente, el umbral
sin redondear, los colores, unidades y el reparto vigente de dos largueros.

## Archivos y compatibilidad

Cada fila guarda `web_count` como entero. Los archivos nuevos con esa definición
usan **.sbeam v5** y **DCL v4**. El cambio de versión impide que un lector antiguo
ignore el dato y sustituya almas múltiples por una sola. DCL sin definición
resistente conserva su compatibilidad anterior; no se inventa una sección.

Se leen .sbeam anteriores y DCL v1/v2/v3. La conversión de filas se concentra en
`sections/web_configuration.py`:

- Un `web_count` presente debe ser entero 1, 2 o 3, sin aceptar booleanos,
  flotantes ni cadenas. Si es válido, prevalece sobre los campos antiguos.
- Sin el campo nuevo: booleano antiguo falso → 1, verdadero → 2; ausencia → 1.
  Los archivos del programa usaban booleanos JSON. Se reconocen además cadenas
  explícitas `true`/`false`/`1`/`0`, nunca su mera veracidad. Otros valores fallan.
- El antiguo `double_web_inner_face_offset_mm` era la distancia del centro a
  la cara interior; la separación libre era `2d`. Una doble alma con `d != 45`
  (o sin distancia utilizable) se normaliza a 90 mm interiores y muestra un
  aviso en el diálogo de carga .sbeam o el estado de carga del Laboratorio.
- La conversión no escribe el archivo abierto. Los campos antiguos se eliminan
  del estado normalizado y el nuevo formato se escribe solo al guardar.
- La cantidad inválida provoca error antes de modificar el estudio; no se
  limita silenciosamente al rango del spin box. Deshacer carga DCL restaura
  casos y definición, incluidas cantidades triples.

No se modifican motores de cargas, apoyos, diagramas ni búsqueda del tándem.
El modo existente de reacciones por EI variable sigue dependiendo del perfil
geométrico: cambiar material geométrico puede variar sus resultados como ya
ocurría al activar una doble alma. No se cambian sus ecuaciones ni criterios.

## Validación

`tests/test_web_count.py` cubre las cotas independientes con e=8 mm, simetría,
separación fija con distintos espesores, área/inercia analíticas, contribución
de la tercera alma, cambio por estación, widgets/señales, archivos inválidos,
roundtrip/compatibilidad, deshacer carga, preview y desglose DOCX.
Se actualizan las pruebas existentes que consumían las columnas o API retiradas.

Revisión del 2026-11-25, Python 3.11.9 de `.venv`, sobre el working tree de
`f04813e71cc7817851c91b321874cd39fe46b1de`, sin empaquetado:

- `rtk pytest -p no:cacheprovider` tuvo errores de importación de `semi_beam`;
  se usó el fallback documentado `rtk proxy python -B -m pytest
  -p no:cacheprovider -q`. La regresión se ejecutó sobre una copia externa
  verificada por SHA-256, con Qt offscreen, bytecode deshabilitado y temporales
  externos. El `conftest.py` ubica sus fixtures bajo `.pytest_tmp` de esa copia;
  las primeras ejecuciones focalizadas usaron el fixture temporal con limpieza
  automática del checkout antes de detectar esa particularidad.
- Regresión amplia: **1265 passed, 22 failed, 2 xfailed**, 872,02 s. Los 22
  fallos eran expectativas anteriores: 21 de versión/fixture de persistencia
  y uno de geometría inválida que dejó de serlo al retirar la separación
  variable. Se actualizaron los tests; los fixtures antiguos siguen siendo
  formatos antiguos reales. Los dos xfail son estrictos y corresponden a F03
  de tres apoyos con EI variable, sin cambios en esta tarea.
- Revalidación final: **58 passed**, 92,70 s; incluye los 22 casos anteriores
  y las 36 pruebas nuevas de `test_web_count.py`. No quedan fallos de esta
  modificación. No se repitió toda la suite tras ajustar únicamente los
  tests. Comando del runner: `rtk proxy python -B validate.py final_targeted`
  seguido por `tests/test_web_count.py` y los nodos fallidos de la regresión;
  el runner ejecuta el mismo `python -m pytest` indicado arriba.
- `rtk proxy python -B scripts/smoke_check.py`: **OK**, imágenes FBD/V/M y
  DOCX creados fuera del repositorio.
- **Escritorio real Windows, desde fuente**, mediante UI Automation y entrada
  de teclado/ratón: dos sesiones, temas oscuro y claro. En diseño, cambiar
  por teclado 2→3 almas en la fila x=4000 cambió FS visible 1,37→1,55; un
  incremento adicional mantuvo 3. Preview con tres almas por larguero,
  tabla de 12 columnas, guardado/reapertura .sbeam v5 y DOCX comprobados.
- Apertura de un .sbeam anterior: aviso de normalización a 90 mm visible,
  SHA del archivo abierto intacto y nueva copia con cantidades 1/2/2.
  Laboratorio guardó tres almas en DCL v4; el editor de diseño conservó sus
  propias cantidades 1/2/3. No hubo excepciones en los logs de ambas sesiones.
- `llm-toolkit env`: **Env OK**. `status`/`doctor` mantienen el aviso previo
  de fingerprint **STALE**; no se alteraron configuración, hooks ni skills
  ni se regeneró el fingerprint para ocultarlo.
- `rtk git diff --check`: sin errores. Inventario inicial de 194 archivos:
  160 intactos por SHA-256, 34 modificados dentro del alcance, ninguno eliminado;
  tres archivos nuevos. Los cambios previos ajenos permanecen intactos.

Evidencias (logs, XML, manifiestos SHA, capturas, archivos de prueba y scripts):
`C:/Users/OFT13/AppData/Local/Temp/calculeitor_almas_bek7vzq_`.
El archivo `evidence/executable_results.jsonl` conserva el nombre del harness
reutilizado, pero sus entradas de esta revisión corresponden a **fuente**,
no a un ejecutable empaquetado.

Archivos de implementación de esta tarea:

- `sections/web_configuration.py` (nuevo), `sections/longitudinal_profile.py`.
- `ui/section_check_panel.py`, `ui/main_window.py`, `ui/laboratory_tab.py`.
- `services/study_storage.py`, `services/memoria_calculo_docx.py`.
- `laboratory/beam_state.py`, `laboratory/study.py`.

Las rutas anteriores son relativas a `src/semi_beam/`. Se añade
`tests/test_web_count.py`; se adaptan pruebas de geometría, panel, preview,
perfil longitudinal, persistencia, DOCX, Laboratorio y sus consumidores de
versionado. El inventario exacto está en `final_inventory.json` junto a las
evidencias y el diff contra el estado inicial en `task.diff`. Documentación:
este archivo, `laboratorio_cargas.md`, `modelo_estructural.md` y `validacion.md`.

Se preservan los cambios locales anteriores, incluidos los del laboratorio,
criterio de FS, layout, motores, materiales, configuración de empaquetado,
documentación histórica y binarios. No se cambia ningún archivo de motor de
cargas ni material en esta tarea; no se elimina ningún archivo previo.

No se genera una distribución en esta tarea. El recorte previo del panel al
estrechar la ventana sigue fuera de alcance; no se modifica ese diseño.
