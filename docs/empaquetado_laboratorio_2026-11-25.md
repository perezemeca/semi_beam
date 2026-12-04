# Calculeitor 3.0.0 — empaquetado y QA del ejecutable, 2026-11-25

## Resultado entregable

Distribución nueva, externa al repositorio:

`C:/Users/OFT13/Desktop/Calculeitor_V3_laboratorio_20261125_l78xr3si/distribution/`

Ejecutable probado: `Calculeitor.exe`, **78.582.530 bytes**.

SHA-256 final:
`71abec2df2e953f51f40d2f5024ffea0f3632efdfb259131866959c219aea121`

Build final iniciado 2026-11-25 08:43:21 y terminado 08:44:41, UTC−03:00,
código de retorno **0**. «Acerca de Calculeitor» identifica **3.0.0**; no se cambió
la versión. El spec es **onefile**, sin consola: el EXE contiene sus módulos,
DLL y recursos, que extrae temporalmente al ejecutar. `distribution/` contiene
el EXE, su archivo SHA-256 y LEEME. `source/`, `build/`, `env/`, `qa/` y
`evidence/` son trazabilidad y trabajo de QA, no acompañantes necesarios del EXE.

## Fuente, entorno y procedimiento

Se leyeron AGENTS.md, RTK.md, skills locales RTK-Codex y Caveman-Codex,
README §Empaquetado, `docs/contexto_reanudacion_2026-11-19_tabla_build.md`,
`calculeitor.spec`, requisitos, launcher y documentación de QA del laboratorio.

- Rama `main`; HEAD `f04813e71cc7817851c91b321874cd39fe46b1de`.
- HEAD **no representa por sí solo** el artefacto: se incluyeron los cambios locales
  autorizados, incluidos archivos sin seguimiento y las correcciones del laboratorio.
- Instantánea de **170 archivos**, copiados del working tree y verificados por
  SHA-256; manifiesto `evidence/source_manifest.json`. Estado inicial registrado
  en `baseline.json` (186 archivos), `gitstatus.txt`, `local.patch`, `head.txt` y
  `branch.txt`. El manifiesto final incluye la corrección del spec indicada abajo;
  se conserva también el manifiesto previo.
- Intérprete: `C:/Users/OFT13/Desktop/semi_beam/.venv/Scripts/python.exe`,
  Python 3.11.9 x64. PyInstaller 6.19.0, hooks 2026.4, PySide6 6.11.0,
  Matplotlib 3.10.8, NumPy 2.4.4, ReportLab 4.4.10, python-docx 1.2.0.
  No hubo instalación ni actualización de dependencias; `python -m pip check` OK.

Desde la copia externa `source/`, se ejecutó el comando documentado con destinos
aislados, como en el procedimiento anterior del proyecto:

```powershell
$env:Path = 'C:\Users\OFT13\Desktop\semi_beam\.venv\Scripts;' + $env:Path
$env:PYTHONDONTWRITEBYTECODE = '1'
# TEMP/TMP = carpeta del build/env/tmp
# MPLCONFIGDIR = carpeta del build/env/mpl
# PYINSTALLER_CONFIG_DIR = carpeta del build/env/pyinstaller
rtk proxy python -B -m PyInstaller .\calculeitor.spec --noconfirm --clean --distpath ..\distribution --workpath ..\build
```

`--clean` actuó sobre el cache aislado de esta construcción. No se limpiaron los
outputs del repositorio ni las distribuciones anteriores. El runner externo
`evidence/build_runner.py` conserva stdout/stderr y el código de retorno en
`build_final.log` y `build_result.json`.

La evidencia reciente de fuente (65 passed y 2 xfailed estrictos) se reutilizó;
no se repitió la suite general. Esas pruebas **no se atribuyen al ejecutable**.

## Fallo reproducido y corrección de empaquetado

El primer wrapper PowerShell trató una línea `INFO` emitida por stderr como
`NativeCommandError` debido a `ErrorActionPreference=Stop`. Se preservó ese
artefacto no validado y se repitió el mismo comando mediante captura directa.
Fue un problema del runner de evidencia, no un cambio necesario en el proyecto.

En el primer EXE con build correctamente registrado, «Caso · SVG» falló dos
veces, con traceback en el log:

```text
ModuleNotFoundError: No module named 'matplotlib.backends.backend_svg'
```

La autodetección de PyInstaller solo encontró `matplotlib.use('QtAgg')`.
Matplotlib importa el backend SVG dinámicamente al ejecutar `savefig(format='svg')`.
Se inspeccionó el hook instalado `hook-matplotlib.backends.py` y se corrigió
únicamente la configuración del spec:

```python
hooksconfig={"matplotlib": {"backends": ["QtAgg", "SVG"]}},
```

Se mantuvieron las exclusiones y otros cambios locales previos. No se tocó código
funcional, fórmulas, interfaz ni dependencias. Se actualizó la copia del spec y su
hash, se reconstruyó y se repitieron A–J sobre el **EXE final**. Los artefactos y
logs fallidos se conservan fuera de `distribution/`, en `evidence/first_attempt/`,
`evidence/attempt_*/`, `evidence/pre_svg/` y `qa_before_svg/`.

## Validación del ejecutable final

Ejecución directa del EXE desde `qa/`, fuera del checkout y de `source/`.
PATH del proceso limitado a `C:\WINDOWS\System32;C:\WINDOWS`; sin variables
PYTHON*, QT_*, PYSIDE* o VIRTUAL_ENV heredadas. TEMP, LOCALAPPDATA y cache de
Matplotlib aislados en QA. No se modificaron PATH ni red globales.

Interacción en escritorio Windows visible: accesibilidad UI Automation para
navegación/lectura y Win32 SendInput para escritura, selección de prioridades,
arrastre y diálogos. Capturas de ventana nativa. Sin instrumentar ni modificar el
binario, sin imports de fuente dentro del proceso y sin presentar offscreen como
interacción real. Se usaron exclusivamente estudios sintéticos/copias en QA.

| Criterio | Resultado en el EXE final |
|---|---|
| A. Inicio | OK, ventana y gráficos sin errores de módulos, recursos o plugin Qt. |
| B. Pestañas | OK, cinco etiquetas exactas; selección y regreso entre Laboratorio, Acoplado, Semirremolque, Bitren y Cálculo y verificación. Se usaron las flechas de la barra cuando una pestaña estaba oculta. |
| C. Arrastre/sincronización | OK, b de 10.300 a 11.667 mm mientras el botón seguía presionado: Rp de 13.925,6316 a 16.639,5509 kgf y gráficos actualizados. Campo/slider coincidentes. Flecha posterior: 11.668 mm. |
| D. Longitud | OK, escritura real de 12.400 a 14.000; el archivo guardado conserva a=800, b=10.300 y cargas x=3.583/9.440 en los tres casos. |
| E. Automático/manual | OK, caso uniforme L=10.000 y W=30.000: menor momento b=7.071,070; capacidad b=6.756,756756756757. Regreso a manual conserva exactamente esa posición. |
| F. Comparación/envolvente | OK, caso mínimo vacío/bitren exterior: salto de dominio visible sin rampa. Cursor x=10.045,903 muestra M=-2.009,181, consistente con -0,2x; el caso corto ya no participa. |
| G. Tema oscuro | OK, campo inválido con texto oscuro sobre rosa y extremos de tabla con texto oscuro sobre verde claro. Capturas inspeccionadas. |
| H. Estudio múltiple | OK, guardado/reapertura de tres casos; comparación JSON exacta del roundtrip. También reabierto después del segundo inicio. |
| I. Exportaciones | OK, SVG y JSON de caso y comparación mediante diálogos nativos. XML válido; JSON versión 1 y cantidades de casos correctas. |
| J. Cierre/reinicio | OK, cierre normal, segundo inicio del mismo EXE, Laboratorio disponible y reapertura del estudio anterior; segundo cierre normal. |

SVG exportados por el EXE: 39.220 bytes individual y 48.540 comparado; JSON:
603 y 1.145 bytes. El SVG comparado se validó leyendo sus **paths y ticks reales**,
sin llamar al solver/render de fuente: **28 muestras independientes** de máximos
y mínimos V/M. Envolvente superior M(10.001)=-2.000,2 y M(10.050)=-2.010 kgf·m;
tolerancia 0,002 por redondeo SVG. Evidencia en `svg_independent_validation.json`.

El smoke recomendado por README también se ejecutó: carga de `.sbeam` de prueba,
resolver equilibrio (L=12.000, q=1 kgf/mm, Rp=4.000, Rt=8.000, b=9.000), FBD,
V/M/deformada y tabla; activación/desactivación de bastidor/refuerzo y preview;
exportación DOCX de 407.452 bytes con Wnec, Wdisp y componente gobernante; guardar
y reabrir `.sbeam`. «Acerca de» confirma 3.0.0. No se evaluó aquí nuevamente la
corrección física general de esos motores históricos.

Los intentos del harness que no seleccionaron una pestaña oculta, consultaron un
campo deshabilitado o enviaron teclas a un combo sin abrirlo no se contabilizaron
como aprobados. Se ajustó la automatización externa y se verificó el estado real.
El log aislado del EXE final solo contiene los dos inicios; no hay excepciones.

## Inclusión y autonomía comprobadas

Inspección del archivo PyInstaller: 64 módulos `semi_beam`, incluidos motor,
estado, tándem, comparación, exportación, UI y vista del laboratorio; backend SVG,
`qwindows.dll` y `python311.dll` presentes. Las rutas de módulos propios del
Analysis provienen de la instantánea, con entradas `-` para namespace packages.
Hashes de los tres recursos extraídos del paquete coinciden con la instantánea:
materiales, icono y plantilla DOCX. No se incluyó `node.exe`.

Los avisos `warn-calculeitor.txt` incluyen imports opcionales/de otras plataformas
(posix, Java, etc.), plugins de imagen opcionales y símbolos dinámicos de NumPy.
No se ocultaron. Los flujos finales probados no produjeron fallos por ellos.

Inventario de módulos cargados: ninguna DLL procedente del checkout o `.venv`.
Sin hijos Node; el laboratorio no contiene llamadas Node, HTTP ni al sitio web.
Con la ventana/laboratorio abiertos antes de diálogos hubo **0 conexiones TCP**.
Después de diálogos nativos aparecieron DLL de SOLIDWORKS PDM/Office/Autodesk del
equipo y una conexión a `192.168.0.135:1433`; es compatible con la extensión PDM
del shell, pero no se hizo trazado de llamadas para atribuirla definitivamente.
No se afirma ausencia de toda actividad de red del proceso ni se alteró esa red.
Las operaciones del laboratorio no usan el sitio web.

Esta máquina tiene herramientas de desarrollo y extensiones de shell instaladas.
**No se probó una instalación limpia** ni se desinstaló Python/Node para simularla.
El PATH restringido, el archivo PyInstaller y el inventario de módulos respaldan
la autonomía observada, sin sustituir esa prueba en otro equipo.

## STALE, preservación y límites

`llm-toolkit env`: Env OK, toolkit 0.3.0. `status/doctor/stale check` conservaron
STALE: fingerprint del 2026-09-03 registra Codex 0.152.1; actualmente 0.172.0.
Los seis archivos monitorizados (AGENTS, skills, config y hooks) coinciden por
hash. No hubo reinstalación ni modificación de instrucciones durante este trabajo.
Se trataron como informativos el fingerprint antiguo y la alerta CodeBurn antigua;
no se ejecutó `mark-clean`, no se borraron registros ni se desactivaron controles.

Cambios del repositorio de esta tarea: `calculeitor.spec`, este informe y un
enlace de continuidad en `docs/laboratorio_cargas.md`. Sin cambios funcionales.
`git diff --check` OK. Comparación de manifiestos y hashes de cuatro ejecutables
preexistentes registrada en `evidence/preservation_final.json`.

Los dos xfail estrictos históricos de tres apoyos con I variable siguen pendientes
y fuera de alcance; no son éxitos ordinarios ni se corrigieron en este build.
No se certifican todas las combinaciones de carga ni rendimiento máximo, ni una
instalación limpia. No quedan fallos de empaquetado reproducidos pendientes en los
flujos probados. No se hicieron commit, push, merge, rebase ni cambios/publicación web.

Evidencias persistentes: carpeta `evidence/` junto a la distribución. Ver
`executable_results.jsonl`, `bundle_validation.json`, `runtime_inventory.json`,
`runtime_before_dialogs.json`, `build_final.log`, `build_result.json` y capturas
`01_`, `03_` a `15_`. Las pruebas sobre fuente anteriores continúan documentadas
por separado en `docs/laboratorio_cargas.md`.
