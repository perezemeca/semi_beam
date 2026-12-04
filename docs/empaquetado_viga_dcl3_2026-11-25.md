# Distribución Windows: verificación de viga y DCL v3

## Resultado e identidad

Construcción y validación del ejecutable completadas el 2026-11-25. Se usó el
working tree actual, con sus modificaciones y módulos sin seguimiento. No hubo
correcciones de empaquetado ni cambios funcionales en esta tarea.

- HEAD: `f04813e71cc7817851c91b321874cd39fe46b1de`, rama `main`.
- Versión conservada: **3.0.0**, comprobada en «Acerca de» del EXE.
- Raíz externa nueva: `C:/Users/OFT13/Desktop/Calculeitor_V3_viga_DCL3_20261125_1495dz8r`.
- Distribución: `distribution/`, dentro de esa raíz.
- Ejecutable probado: `distribution/Calculeitor.exe`.
- Tamaño: **78.600.495 bytes**.
- SHA-256: `2d9bf1dce7387b20a38581dabfe087790a3ed02277c20e1ec233a85124389a64`.
- Inicio de build: `2026-11-25T10:22:22.701299-03:00`.
- Fin: `2026-11-25T10:23:55.580864-03:00`; salida **0**.

Es un empaquetado PyInstaller **onefile**, sin instalación ni carpeta de runtime
acompañante. Al ejecutar extrae sus recursos a un temporal. `LEEME.txt` y
`Calculeitor.exe.sha256` acompañan la entrega como información.

## Inspección, fuente y preservación

Se leyeron AGENTS.md, las instrucciones RTK globales, las skills locales RTK y
Caveman, README (empaquetado y smoke), `calculeitor.spec`, los scripts de inicio
y smoke, entrypoint, logging, requisitos y documentación del laboratorio y del
build anterior. Se contrastó el contrato resistente y DCL v3 documentado con los
módulos actuales y con la distribución construida.

El estado inicial tenía **31 archivos rastreados modificados**, además de
numerosos archivos sin seguimiento. Incluía cambios previos en AGENTS, README,
spec, materiales, motor, servicios, UI y pruebas; no se atribuyen a esta tarea.
El listado completo está en `evidence/gitstatus.txt`, con HEAD y diff en archivos
separados. `evidence/baseline.json` registra hashes de **190 archivos** existentes.

Se creó una copia nueva, no un checkout de HEAD ni una reutilización del build
anterior. `source_manifest.json` registra **174 archivos** de fuente, recursos,
scripts, pruebas y documentación necesarios; todos coinciden por SHA-256 con el
working tree inicial. Se incluyeron los módulos locales nuevos. El archivo
retirado `src/semi_beam/laboratory/exports.py` está ausente tanto de la copia como
del archivo de módulos del EXE.

La auditoría final confirmó los **190 archivos previos intactos**, los **174
archivos de la copia intactos** y los hashes de **cinco ejecutables anteriores
sin cambios**. No se intervinieron procesos de distribuciones anteriores.
El único archivo agregado al repositorio por esta tarea es este reporte.

## Entorno y comando

Intérprete: `C:/Users/OFT13/Desktop/semi_beam/.venv/Scripts/python.exe`, Python
3.11.9 x64. PyInstaller 6.19.0; PySide6 6.11.0; NumPy 2.4.4; Matplotlib 3.10.8;
ReportLab 4.4.10; python-docx 1.2.0. No se actualizaron dependencias.

Desde la carpeta externa `source/`, con `.venv/Scripts` al principio de PATH:

```powershell
rtk proxy python -B -m PyInstaller ./calculeitor.spec --noconfirm --clean --distpath ../distribution --workpath ../build
```

Se usó el spec existente, incluidos `QtAgg` y `SVG`. TEMP/TMP,
MPLCONFIGDIR y PYINSTALLER_CONFIG_DIR apuntaron a carpetas nuevas bajo `env/`.
`--clean` actuó sobre esa construcción y su caché aislada; no se hicieron
limpiezas globales ni se sobrescribieron distribuciones anteriores.
El comando, cwd, fechas y salida están en `evidence/build_result.json`; salida
completa en `build_final.log`. No hubo reconstrucciones.

El análisis de PyInstaller conserva avisos de importaciones opcionales de otras
plataformas, símbolos dinámicos de NumPy y plugins opcionales. No se identificó
un módulo requerido ausente. El inventario verificó **67 módulos semi_beam**,
los nuevos adaptadores de verificación, el motor longitudinal/por componentes,
cortante, `qwindows.dll`, Python y backend SVG. Los recursos de materiales,
icono y plantilla DOCX coinciden por hash con la copia. Los módulos de aplicación
de Analysis proceden de la copia nueva (o de su namespace).

## Comprobaciones sobre fuente: separadas del EXE

- `pip check`: aprobado.
- `llm-toolkit env`: **Env OK**. Se ejecutaron también status/doctor.
- Fingerprint **STALE**: registro anterior de Codex 0.152.1 frente al actual
  0.172.0; los seis archivos monitorizados conservan sus hashes. Aviso
  informativo para esta tarea; no se borraron registros, regeneraron fingerprints
  ni desactivaron controles para ocultarlo.
- `scripts/smoke_check.py`, ejecutado con Python de la venv desde la copia y
  temporales aislados: **aprobado**, FBD/V/M y DOCX. Log `source_smoke.log`.
- Evidencia reciente reutilizada: `validation_final.xml`, **80 passed**;
  `validation_storage_final.xml`, **48 passed**, ambos sin errores ni skipped.
  Son ejecuciones previas sobre fuente, copiadas de
  `C:/Users/OFT13/AppData/Local/Temp/calculeitor_beam_qa_q7a09d44`.
  No se repitió la suite completa ni se atribuyen esos tests al EXE.
- Se recalculó el fixture validado `native_saved.dcl.json` con el motor de la
  copia para preparar el oráculo de paridad (`source_fixture_reference.json`).
- `git diff --check`: aprobado antes y al cierre.

Los dos xfail estrictos históricos de tres apoyos pertenecen a validaciones
anteriores; no se corrigieron ni se contabilizan como éxitos de este build.

## Validación real del ejecutable final

Se ejecutó exactamente el EXE indicado, con cwd `qa/` fuera del repositorio,
PATH limitado a Windows/System32, sin variables heredadas PYTHON*, QT_*, PYSIDE*,
VIRTUAL_ENV* ni MPL*. Perfil, temporales y estudios de prueba se aislaron bajo
`qa/`. Se usaron ventanas reales de Windows, UI Automation, SendInput, diálogos
nativos y capturas; estas comprobaciones no son pruebas Qt offscreen.

| Comprobación | Resultado observado en el EXE |
| --- | --- |
| Inicio y navegación | Abrió las cinco pestañas: Acoplado, Semirremolque, Bitren, Cálculo y verificación, Laboratorio de cargas. Sin errores de Qt, recursos o módulos. |
| Controles actuales | «Guardar estudio» presente; cuatro exportaciones Caso/Comparación SVG/JSON ausentes; comparación y envolventes disponibles. |
| Sin sección | Inicio y carga de estudios antiguos muestran «Sección no definida», sin aprobación inventada. |
| Paridad resistente | 16 filas gobernantes, tres casos, con M/V/FS, posiciones, componentes y lados coincidentes con fuente a nueve cifras significativas. Repetida tras reiniciar y en tema claro. |
| Geometría y materiales | Altura inicial 500→550 mm actualizó FS a 4,44615889. Cambiar material superior a F24 produjo «Verificación incompleta», según acreditación del catálogo; no conservó aprobación obsoleta. |
| Selección y caso activo | Tres casos: gobierna Caso 1. Excluirlo: gobierna Caso 3. Dejar solo Caso 2: gobierna Caso 2. Vista individual: evalúa Caso 1 activo. |
| Panel plegable | Inicialmente cerrado; clic y Espacio funcionan. Rango de desplazamiento 301 cerrado y 540 abierto. JSON físico y resumen resistente iguales antes/después. |
| Longitud | Escritura 13000 mm conservó apoyos y cargas (3583/9440 mm), mostró cobertura incompleta; volver a 12400 recuperó cumplimiento. No hubo recorte permanente por valores intermedios. |
| DCL v3 | Guardado de tres casos y sección: igualdad del documento con el fixture. Cierre, nuevo inicio y reapertura: datos conservados y resultados recalculados, misma paridad. |
| DCL v1/v2 y deshacer | Cada formato cargó sin sección inventada. Deshacer recuperó casos y definición resistente; guardados de control iguales al v3 original. |
| Arrastre continuo | Con botón del mouse aún presionado, tándem pasó a 11226 mm y FS de 4,05365238 a 3,55652003; slider y campo coinciden. Paso posterior por teclado: 11227 mm, exactamente 1 mm. |
| Automático/manual | Prioridad momento: b=7071,07 mm; capacidad: b=6756,756756756757 mm. Volver a manual conservó esa posición y verificación calculada. |
| Envolvente por dominio | Caso vacío termina en 10000 mm; carga exterior continúa. La envolvente salta, sin rampa artificial. A x=10045,903 mm solo aporta Carga exterior: M=−2009,181 kgf·m, esperado independiente −0,2x=−2009,1806. |
| Temas | Capturas inspeccionadas en oscuro y claro; controles, editor, tabla resistente y detalle legibles. Claro con argumentos Qt `-platform windows:darkmode=0 -style Fusion`, sin cambiar configuración global. |
| Smoke README | Cargó .sbeam, resolvió L=12000/q=1/Rp=4000/Rt=8000/b=9000; FBD, V/M y deformada visibles; bastidor/refuerzo activado y desactivado; DOCX exportado y .sbeam guardado/reabierto. |
| Contenido DOCX | `qa/smoke_memory.docx`, 407453 bytes; contiene Wnec, Wdisp y gobernante. |
| Cierre e inicio | Tres lanzamientos de validación finalizados normalmente. Log aislado: tres entradas INFO de inicio, ninguna excepción/ERROR. |

FS de referencia por caso: **4,053652376602146**, **5,182858272371366** y
**4,94208847874045**. La paridad compara también las solicitaciones: M del
vehículo completo de kgf·mm a kgf·cm mediante división por diez, V en kgf y regla
existente de dos largueros, sin una segunda división. Los empates de puntos,
lados y componentes se conservaron en las 16 filas.

Evidencias principales, relativas a la raíz externa:

- `evidence/executable_results.jsonl`: aserciones y resultados de interacción.
- `evidence/parity_grid.json`, `light_parity.json`, `source_fixture_reference.json`.
- `evidence/03_beam_results.png`, `16_light_resistance.png`: temas y resultados.
- `evidence/18_envelope_cursor.png`: gráfica, salto de dominio y cursor.
- `evidence/11_exe_main_solved.png`: smoke gráfico anterior.
- `qa/exe_saved.dcl.json`, `undo_v1.dcl.json`, `undo_v2.dcl.json`.
- `qa/profile/Lambert/Calculeitor/logs/app.log`.
- `evidence/bundle_validation.json`, `preservation_final.json`.

La captura `10_comparison_envelope.png` documenta la activación de comparación,
no la inspección final de la curva: para esa evidencia usar `18_envelope_cursor.png`.
Se ajustaron esperas, manejo de modales y scroll del harness externo durante
la prueba. Una consulta de procesos mal entrecomillada inició una instancia
adicional del EXE; se cerró normalmente y no se cuenta como lanzamiento aislado
de validación. No motivó cambios de aplicación ni de empaquetado.

## Límites y cierre

No se probó un equipo limpio. Se ejecutó fuera del checkout con entorno
restringido y se inspeccionaron 276 módulos cargados: ninguno provenía del
checkout o de la venv. Esto no sustituye una instalación limpia ni una traza
exhaustiva de accesos a archivos. No se ejecutó un benchmark de 100 casos.

La captura de conexiones mostró una conexión local a `192.168.0.135:1433` después
de diálogos nativos. Había extensiones de shell instaladas; no se determinó el
origen exacto de la conexión ni se alteró la red para comprobarlo. No se afirma
ausencia total de tráfico. No se detectó Node en el paquete ni fue necesario
abrir el sitio web durante la validación.

El alcance resistente sigue siendo flexión longitudinal y cortante en puntos
evaluados; no acredita estabilidad, fatiga ni comprobaciones adicionales.
Las advertencias de apoyos se mantuvieron separadas del resultado resistente.
No se reprodujo un defecto nuevo de empaquetado o funcional en los recorridos
ejecutados. Queda como límite de entrega la comprobación en un Windows limpio.

No se modificaron fórmulas, materiales, interfaz, versión, dependencias ni web.
No se hicieron commit, push, merge o rebase. Se conservaron los cambios locales,
estudios del usuario y distribuciones anteriores.
