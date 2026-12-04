# Calculeitor (semi_beam)

Calculeitor / semi_beam es una aplicacion de escritorio para calculo estructural preliminar de vigas aplicadas a carrocerias y chasis de Acoplado, Semirremolque y Bitren. Tambien incluye una pestana independiente de `Calculo y verificacion` para analisis de reacciones y configuraciones.

La aplicacion permite cargar geometria longitudinal, apoyos, cargas y secciones; generar esquema de cuerpo libre (FBD), diagramas de corte `V(x)`, momento `M(x)`, deformada, verificacion de seccion a flexion y memoria de calculo DOCX.

## Documentacion tecnica

- [Modelo estructural, unidades, componentes, hipotesis y limitaciones](docs/modelo_estructural.md).
- [Validacion, benchmarks historicos y cierre de etapa](docs/validacion.md).
- [Mapa de recorridos vigentes y consumidores de implementaciones coexistentes](docs/rutas_ejecucion.md).

El README funciona como punto de entrada operativo. Las ecuaciones, decisiones de modelado y evidencias de validacion se mantienen en esos documentos para evitar duplicacion.

## Stack

- Python
- PySide6
- Matplotlib
- NumPy
- ReportLab
- python-docx

## Resumen del modelo estructural

- El equilibrio y los diagramas se resuelven sobre un modelo longitudinal estatico.
- La verificacion de flexion usa el momento total y la inercia total de dos vigas simetricas mas los componentes estructurales activados.
- La seccion compuesta se reconstruye con rectangulos, centroide comun y terminos de Steiner.
- En un taper se interpolan dimensiones geometricas y se recalcula `I(x)`; no se interpola `I` directamente.
- Wnec, Wdisp y FS pertenecen al mismo componente gobernante. La decision `OK/NO OK` usa el FS sin redondear.

La accion compuesta, la compatibilidad de deformaciones y el reparto simetrico entre largueros son hipotesis del modelo. Calculeitor no dimensiona las uniones necesarias para garantizar esa colaboracion ni sustituye verificaciones de pandeo, fatiga, torsion o concentraciones locales. Ver el [alcance mecanico completo](docs/modelo_estructural.md#qué-calcula-qué-supone-y-qué-no-verifica).

## Pestañas principales

- `Acoplado`: resuelve el caso longitudinal del acoplado y permite verificar secciones.
- `Semirremolque`: resuelve configuraciones de semirremolque, incluyendo configuraciones con direccional y `1+1+1`.
- `Bitren`: resuelve Bitren de primera especie, incluyendo el segundo perno rey `Rp2`.
- `Calculo y verificacion`: pestana independiente para calculo/verificacion de reacciones y busqueda de configuracion. Conserva su flujo propio y no usa el nuevo selector de modo de carga.

El modo `Cargas reales` aplica actualmente solo a `Acoplado`, `Semirremolque` y `Bitren`. No fue agregado a `Calculo y verificacion`.

## Modos de carga

Las pestanas `Acoplado`, `Semirremolque` y `Bitren` tienen un selector `Modo de carga` con dos opciones.

### Carga distribuida equivalente

Es el modo historico y el valor por defecto.

- Usa la configuracion de unidad/ejes y reacciones conocidas.
- Calcula una carga distribuida equivalente `q` para cerrar equilibrio.
- Usa las reacciones de entrada para definir el caso base; a posición manual recalcula las reacciones cuando el modelo determina el reparto.
- Los estudios `.sbeam` antiguos cargan por defecto en este modo.
- El levante de eje, cuando esta activo, se incorpora al equilibrio final y recalcula reacciones.

### Cargas reales

En este modo el usuario ingresa directamente las cargas reales en la tabla `Cargas`.

- No existen subcasos ni plantillas tipo contenedor, maquinaria o carga concentrada.
- La app no interpreta el objeto transportado.
- Solo interpreta:
  - `Tipo`
  - `Magnitud`
  - `Posicion / centro`
  - `Longitud`
- Tipos soportados:
  - `Puntual`
  - `Distribuida`
  - `Momento`
- No se genera `q` equivalente automatica.
- Las reacciones, FBD, `V(x)`, `M(x)` y verificacion se calculan desde las cargas reales ingresadas.
- En Bitren se conserva `Rp2` y su influencia en el resultado.

En `Acoplado`, `Semirremolque` y `Bitren`, la posición inicial y el botón «Resolver equilibrio» en `Cargas reales` buscan `x_t`: evalúan posiciones cada 50 mm en un intervalo nominal de `Lc/2` a `Lc + 3000 mm`, ajustado por la geometría del apoyo delantero y del direccional cuando existe. Para cada posición se calculan las reacciones desde las cargas. Los valores ingresados de `Rp/Rt/Rd` son máximos admisibles, no reacciones impuestas: intervienen en la admisibilidad y en la selección de posición; al solicitar una nueva sugerencia pueden cambiar `x_t`. Las ediciones ordinarias recalculan en la posición de trabajo conservada.

Entre las posiciones admisibles se elige la de menor porcentaje maximo de uso de los limites. En empate se prefiere la mas cercana al centro del intervalo de busqueda; si persiste, la primera evaluada en orden creciente de `x_t`. Se comprueban sentido ascendente y maximos configurados; una capacidad ausente o cero no acredita cumplimiento. El resultado es el mejor candidato de las posiciones evaluadas segun ese criterio, sin garantia de optimo continuo ni de contacto o estabilidad del vehiculo.

Si ninguna posicion es admisible, se muestra expresamente esa ausencia y se conserva un candidato **diagnostico no admisible o no acreditado**, elegido con el mismo criterio de menor uso maximo y desempate. Sus reacciones y diagramas siguen siendo resultados del equilibrio; no representan una aprobacion del caso. Si ninguna posicion puede calcularse, se informa el error y no se obtiene un candidato.

La primera posición se obtiene automáticamente al completar datos válidos. Desde entonces, «Posición del tándem [mm]» permite mover el grupo y «Resolver equilibrio» solicita expresamente otra sugerencia. El slider usa el intervalo de búsqueda vigente en reales; en equivalente admite desde después del apoyo delantero hasta `Lc + 3000 mm`, incluidos grupos del bitrén fuera del carrozable. Una geometría editada que invalide la posición produce un diagnóstico y conserva el valor para corregirlo.

Durante el arrastre se actualizan posición, reacciones, cuerpo libre y diagramas V/M a intervalos breves, tomando el último movimiento. La deformada y la verificación longitudinal quedan pendientes hasta soltar. El ajuste junto al slider acepta coma o punto decimal; sus flechas suman o restan exactamente 1 mm desde la posición vigente, sin ajustarla a la grilla de búsqueda. En equivalente se conserva la intensidad y el tramo de q; editar los datos del caso renueva esa base antes de publicar resultados. Los estudios con posición de trabajo usan formato `.sbeam` v4; los anteriores siguen abriendo y obtienen su posición inicial al resolver. El DOCX completa la última posición antes de exportar y usa esa misma solución.

En equivalente con tres apoyos, las reacciones prescritas sólo determinan la posición base. Al mover el grupo, se dibujan las cargas y los apoyos, pero se retiran las reacciones y resultados dependientes hasta elegir explícitamente «Tres apoyos: EI constante» en el selector de reparto. Se reutiliza el modelo histórico de cargas reales, sin imponer las tres reacciones de entrada ni tratarlas como máximos. La elección es de sesión: el formato v4 conserva la posición; al reabrir una posición equivalente con tres apoyos fuera de la base se debe confirmar nuevamente el modelo. Con dos apoyos activos el reparto se obtiene directamente por equilibrio.

El resumen distingue «Posición por reacciones prescritas» en equivalente, «Posición seleccionada por capacidades» en reales y la posición de trabajo elegida con el slider. Las entradas se rotulan como reacciones prescritas o máximos admisibles según el modo; el resultado identifica si las reacciones vigentes son prescritas o calculadas. Una búsqueda real muestra admisibles/evaluadas, candidato diagnóstico si no hubo admisibles y vínculo gobernante con su utilización. Los conteos pertenecen únicamente a esa búsqueda: al editar cargas, mover el grupo o conmutar el levante se retiran y se muestra la evaluación a posición fija. Exportar reutiliza esa solución y su resumen, sin ejecutar otro barrido.

Las filas no distinguen tara de carga util: represente explicitamente los pesos transmitidos a la viga, con su posicion o distribucion. Las fuerzas rotuladas `kg` se interpretan como `kgf`; en una fila distribuida la magnitud es la fuerza total, no kgf/mm. La seccion no genera peso propio y el programa no descuenta el peso del grupo de ejes de los maximos ingresados. Rp2 del bitren y el levante activado se incorporan por sus controles especificos: revise que la misma accion fisica no este incluida tambien en una fila de tara u otra carga. En equivalente, q completa el equilibrio con las reacciones prescritas; no identifica por si sola carga util disponible. El caso Lambert y los limites de este balance manual estan documentados en [el plan, §46](docs/confiabilidad_etapa1_2026-11-16.md).

## Tabla unica de cargas

En `Acoplado`, `Semirremolque` y `Bitren`, las cargas se ingresan en una tabla unica dentro del bloque colapsable `Cargas`.

Columnas:

- `Tipo`
- `Magnitud`
- `Posicion / centro [mm]`
- `Longitud [mm]`

Uso por tipo:

- `Puntual`: usa magnitud en kg y posicion.
- `Distribuida`: usa magnitud total en kg, centro y longitud. Internamente se convierte a intensidad uniforme usando `magnitud / longitud`.
- `Momento`: usa magnitud en kg*mm y posicion.
- `Longitud` aplica solo a cargas distribuidas.

La tabla se guarda y restaura en estudios `.sbeam`. Tambien se conserva compatibilidad con estructuras legacy de cargas separadas cuando existen.

En ambas tablas de cargas se admiten distribuidas superpuestas: cada fila aporta su fuerza total sobre su propia longitud, con intensidad `fuerza / longitud`. En el tramo común se suman las intensidades, incluso si dos filas son idénticas. Las filas se conservan separadas en pantalla, estudio y DOCX; en modo equivalente también se superponen con la `q` automática que completa el equilibrio. Se mantienen las validaciones de longitud positiva, inicio no negativo y dominio propias de cada modelo.

## Reglas de posicion respecto de L

En varios flujos `L` representa el largo carrozable, no necesariamente todo el dominio estructural donde puede actuar una carga o reaccion.

- Una posicion `x > L` puede ser valida si pertenece fisicamente al sistema.
- Una posicion `x < 0` no debe aceptarse.
- No debe usarse rigidamente `0 <= x <= L` como unica regla cuando `x > L` es fisicamente valido.

Esto aplica especialmente a Bitren y a `Calculo y verificacion`, donde una reaccion, carga o centro de ejes puede quedar mas alla del largo carrozable.

## Bitren y Rp2

Bitren incluye el segundo perno rey `Rp2`.

- `Rp2` se define mediante `x_Rp2 relativo a L [mm]` y `Rp2 [Kg]`.
- En el equilibrio base, `Rp2` participa como apoyo/reaccion del modelo.
- En levante de eje, el recalculo final de reacciones conserva `Rp2`; no debe desaparecer del FBD ni de `V(x)` / `M(x)`.
- En modo `Cargas reales`, `Rp2` tambien se conserva.

## Semirremolque 1+1+1

La configuracion `1+1+1` representa tres ejes individuales.

- Cada eje individual: `10500 kg`.
- Total bruto: `31500 kg`.
- Se resta peso de direccional: `1300 kg`.
- Se resta peso de dos ejes: `2200 kg`.
- Reaccion total resultante: `28000 kg`.
- Separacion entre ejes: `2450 mm`.
- Se integra con la logica existente de Semirremolque y con el levante de direccional.

## Levante de eje

El levante de eje simula una carga puntual descendente automatica.

- Configuraciones con direccional: agrega `1300 kg`.
- Configuraciones de 2 o 3 ejes: levante del primer eje agrega `1200 kg`.
- El levante entra en el equilibrio final.
- Con direccional levantado, se retira ese apoyo del cálculo final. Su coordenada geométrica `x_d` sigue definiendo dónde se aplica la carga de levante.
- En modo equivalente se conservan `q`, su tramo y `x_t` al conmutar el levante. Con tres apoyos y reacciones prescritas, fuera de la posición base se informa que el modelo no determina el reparto y se permite elegir explícitamente el modelo existente con EI constante.
- En ambos modos, levantar o bajar conserva exactamente la posición de trabajo `x_t`. Se recalculan las reacciones y se muestran sobrecargas o incompatibilidades en esa geometría; no se busca otra posición.
- En el levante del primer eje sin direccional se conservan los apoyos resultantes de los grupos; el modelo no elimina un apoyo individual de cada grupo.
- Es una selección manual; no simula automáticamente contacto ni suspensión.
- Si recalcula reacciones para cerrar `V(x)` y `M(x)`.
- En Bitren, el recalculo considera `Rp2`.

## Offset direccional

El offset del direccional se ingresa en la UI desde la posicion del segundo eje.

- Rango normativo permitido: `2400 mm` a `4000 mm`.
- El resumen de pantalla y DOCX muestra tanto el offset ingresado desde el segundo eje al direccional como la distancia efectiva del direccional al centro del grupo. Para 1+2, suma 625 mm: una entrada de 2.425 mm produce una distancia efectiva de 3.050 mm y `x_d = x_t - 3050 mm`.
- El selector identifica la configuración; los offsets predeterminados no se muestran como si fueran valores vigentes. Se conservan los identificadores de configuración de los estudios anteriores.
- Las posiciones del diagrama, slider, resumen y tablas de apoyos usan el mismo formato decimal, sin elevar las cotas al entero siguiente. El formato visual no modifica la precisión interna.

## Calculo y verificacion

`Calculo y verificacion` es una pestana independiente.

- Conserva su flujo propio.
- No recibe por ahora el modo `Cargas reales`.
- Su tabla de cargas y sus controles no fueron reemplazados por el selector de modo de las pestanas de unidad.
- Debe aceptar posiciones mayores que `L` cuando correspondan fisicamente al sistema.
- Debe seguir bloqueando posiciones negativas.

## Panel lateral y UI

- El bloque `Cargas` esta dentro de un `CollapsibleBox`.
- Las pestanas superiores permanecen visibles/fijas.
- `Bastidor lateral estructural` ya no es seleccionable: el bastidor lateral se considera siempre estructural cuando esta activo.
- El bloque `Deformada` ya no aparece como opcion visible; la deformada esta siempre activa en el flujo actual.
- En Bitren no aparecen opciones referentes al direccional.
- `Acerca de Calculeitor` aparece como boton unico en la barra superior, alineado a la derecha, sin menu `Ayuda`.

## Verificador de seccion

El verificador calcula una seccion resistente compuesta a partir de dos vigas doble T simetricas y componentes opcionales.

Componentes:

- Dos vigas doble T.
- Bastidor lateral con perfiles C.
- Piso superior.
- Chapon inferior SAE 1010.
- Doble alma por seccion/fila.
- Refuerzo de bastidor opcional.

El resultado final se toma desde el componente gobernante, es decir, el componente con menor factor de seguridad valido.

La tabla muestra `Wnec` (modulo resistente necesario) y `Wdisp` (modulo resistente disponible) del mismo componente gobernante. Para ese componente, `Wdisp/Wnec` coincide con el FS crudo. El redondeo visible no interviene en la decision. El desarrollo completo y la explicacion de la sintesis historica `max(Wnec_i)` con `I/cmax` estan en la [documentacion del modelo](docs/modelo_estructural.md#materiales-y-resistencia-a-flexión).

### Bastidor lateral

- Perfil C lateral.
- Espesor: `3/16"` (`4.7625 mm`).
- Alas: `45 mm`.
- Altura configurable: `130 mm` a `170 mm`.
- Ubicacion simetrica respecto del eje central: `X = -1250 mm` y `X = +1250 mm`.
- Apertura hacia el centro de la seccion.
- Cuando esta activo, se considera estructural.

### Refuerzo de bastidor

- Refuerzo vertical opcional paralelo al alma del bastidor lateral.
- Ubicacion fija: `40 mm` hacia el centro desde el eje del bastidor lateral (`x = -1210 mm` y `x = 1210 mm` con semiancho `1250 mm`).
- Requiere bastidor lateral activo para participar estructuralmente. Si se desactiva el bastidor, se conserva la seleccion del refuerzo pero se excluye del calculo.
- Su area adicional se cuenta entre las caras internas de las alas del bastidor: altura neta `h_bastidor - 2 * 4.7625 mm`. Las intersecciones con las alas ya pertenecen al perfil C y no se suman otra vez.
- Espesores disponibles: `3/16"`, `1/4"`, `5/16"` y `3/8"`.
- Aporta al calculo de centroide, inercia, modulo resistente y FS.

### Piso superior

- Puede incluirse o no.
- Cuando se incluye, aporta como componente estructural.
- Ancho editable, valor inicial `2430 mm`.
- Centrado en `X = 0`.
- Ubicado sobre la planchuela superior.
- Espesores disponibles: `2 mm`, `3 mm`, `4 mm`, `1/8"` y `3/16"`.

### Chapon inferior

- Ancho: `1050 mm`.
- Centrado en `X = 0`.
- Ubicado bajo la planchuela inferior.
- Material: SAE 1010.
- Espesores disponibles: `1/4"`, `5/16"` y `3/8"`.
- El usuario ingresa el largo del chapon en mm.
- Tramo longitudinal considerado: desde `x = 0` hasta `largo_chapon_mm`.

### Doble alma

- Se activa por seccion/fila.
- Reemplaza el alma central por dos almas simetricas respecto del centro geometrico de la planchuela.
- El usuario define la distancia desde el centro geometrico de la planchuela hasta la cara interna de cada alma.
- La configuracion se guarda/carga en `.sbeam` y se exporta a DOCX.

### Perfil longitudinal de inercia para flecha

- Las filas representan estaciones de una geometria continua: entre ellas se interpolan linealmente la altura y el espesor del alma. En cada posicion se reconstruye la seccion y se recalculan areas, centroide e `I`; no se interpola `I` directamente.
- La activacion de doble alma cambia abruptamente en la estacion correspondiente (intervalos `[x_i, x_siguiente)`). Su distancia a las caras internas se interpola solo entre dos estaciones con doble alma activa; antes de una desactivacion se conserva la distancia de la ultima estacion activa.
- Las filas se ordenan por posicion; si se repite una estacion, prevalece la ultima fila valida ingresada.
- Fuera del rango de estaciones se conserva la geometria base de la fila extrema. No se infiere un final de doble alma sin una fila que cambie su configuracion.
- El chapon se evalua en cada posicion consultada, solo en `0 <= x <= largo_chapon_mm`, aunque no haya filas en sus extremos o exista una sola fila.
- Los espesores de alas, dimensiones del piso y bastidor y espesor de refuerzo son globales; el ancho de alas es fijo. No tienen valores por fila que interpolar. Sus activaciones siguen siendo booleanas y las correcciones de dependencia y area neta del refuerzo se mantienen.
- Dentro de cada taper, `I(x)` es continua mientras no cambie la presencia de un componente. Las secciones uniformes conservan su inercia.

## Estados no verificables

El verificador distingue fallas resistentes numericas de secciones no verificables por falta de datos.

- `ERR MAT`: falta material admisible para un componente activo incluido en la seccion resistente.
- `ERR CHAPON`: el chapon esta activo, pero el largo ingresado no es valido.
- `ERR DOBLE ALMA`: la doble alma esta activa, pero la geometria no es verificable.

Estos estados tambien se exportan a la memoria DOCX sin convertirlos en `FS = 0`.

## Diagramas e inspeccion

Luego de resolver un caso, se puede mover el mouse sobre `V(x)`, `M(x)` o deformada para consultar el valor local.

- El marcador indica el punto inspeccionado.
- La caja fija del eje activo muestra posicion `X` y magnitud local.
- El FBD no tiene inspeccion hover.
- La inspeccion es solo visual.
- El hover se oculta antes de exportar JPG o DOCX.

### Estrategia de actualizacion del canvas

- Cambios de cargas, apoyos, reacciones o geometria longitudinal reconstruyen FBD, V, M y deformada.
- Cambios de material o tension admisible actualizan el verificador de seccion sin invalidar el canvas principal.
- En Acoplado, Semirremolque y Bitren, los cambios geometricos de la seccion conservan FBD/V/M y actualizan el preview, el verificador y la deformada cuando el estado resuelto y los diagramas existentes siguen siendo validos.
- En esas tres pestanas, si faltan cache, diagrama o artists V/M validos, la actualizacion parcial usa como fallback el replot completo.
- En `Calculo y verificacion`, los cambios geometricos de la seccion conservan su flujo actual de replot completo; no utilizan la ruta parcial anterior.
- Un cambio de tab o el final de un resize siempre ejecuta un replot completo. Ese replot tiene prioridad sobre cualquier actualizacion parcial pendiente.

La separacion responde a las dependencias fisicas: cargas y apoyos definen FBD/V/M, `I(x)` afecta la deformada y el material admisible afecta la verificacion resistente.

## Persistencia .sbeam

Los estudios `.sbeam` guardan/restauran:

- Entradas de unidad.
- Modo de carga activo.
- Tabla de cargas.
- Estado de levante.
- Posición de trabajo del tándem, incluida su precisión decimal (formato v4).
- Configuracion de verificador de seccion.
- Datos necesarios para restaurar estudios legacy.

Los estudios viejos sin `load_mode` cargan con `Carga distribuida equivalente`.

## Memoria DOCX

La exportacion DOCX documenta resultados principales del estudio y del verificador.

Incluye el resumen de posición vigente de pantalla, con la geometría efectiva y, sólo cuando corresponde a las entradas actuales, el resultado de la búsqueda ejecutada. Tras mover el slider o editar datos, actualiza la solución a posición fija antes de exportar; no busca otra posición ni reutiliza conteos anteriores.

- En modo `Carga distribuida equivalente`, mantiene la logica historica y reporta la `q` calculada.
- En modo `Cargas reales`, la `q` equivalente figura como no aplicada/no utilizada cuando corresponde.
- Incluye tablas de verificacion, componentes opcionales, componente gobernante, seccion compuesta y estados no verificables.

## Ejecucion local

Crear y activar entorno virtual:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Ejecutar desde source:

```powershell
.\.venv\Scripts\python.exe -m semi_beam
```

Entrada alternativa:

```powershell
.\.venv\Scripts\python.exe scripts\run_app.py
```

## Validaciones

Referencia historica del 18 de septiembre de 2026: `174 passed`, documentada en [docs/validacion.md](docs/validacion.md). Las validaciones posteriores y su alcance por etapa estan en [el plan de confiabilidad](docs/confiabilidad_etapa1_2026-11-16.md); ese conteo historico no describe por si solo el arbol local actual.

Instalar dependencias de desarrollo:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
```

Validacion principal:

```powershell
.\.venv\Scripts\python.exe -m pytest -p no:cacheprovider -q
```

Smoke check:

```powershell
.\.venv\Scripts\python.exe scripts\smoke_check.py
```

Chequeo de diff:

```powershell
git diff --check
```

Si RTK esta disponible:

```powershell
$env:Path = "$PWD\.venv\Scripts;$env:Path"
rtk pytest -p no:cacheprovider
```

En algunos entornos `rtk pytest -p no:cacheprovider` puede responder `Pytest: No tests collected`. Si ocurre, reportarlo como limitacion del entorno y usar `python -m pytest` como validacion principal.

## Empaquetado

Prerrequisitos:

- Windows con Python compatible con las dependencias del proyecto.
- Entorno `.venv` creado.
- `requirements-dev.txt` instalado; incluye PyInstaller.
- Assets versionados presentes en `assets/branding/` y `assets/templates/`.

Activar el entorno y generar el ejecutable con el mecanismo vigente:

```powershell
.\.venv\Scripts\Activate.ps1
python -m PyInstaller .\calculeitor.spec --noconfirm --clean
```

`calculeitor.spec` usa `scripts/run_app.py` como entrada y genera normalmente:

```text
dist\Calculeitor.exe
```

Smoke manual recomendado despues del build:

1. Abrir `dist\Calculeitor.exe` sin consola visible.
2. Resolver un caso simple y comprobar FBD, `V(x)`, `M(x)`, deformada y tabla de seccion.
3. Activar y desactivar bastidor/refuerzo y revisar el preview.
4. Exportar una memoria DOCX y confirmar Wnec, Wdisp y componente gobernante.
5. Cerrar y volver a abrir un estudio `.sbeam` de prueba.

Assets incluidos por el `.spec`:

- `src/semi_beam/data/materials_kgcm2.txt`
- `assets/branding/calculeitor.ico`
- `assets/templates/memoria_base.docx`

`build/`, `dist/`, caches, logs y salidas generadas estan excluidos por `.gitignore` y no deben versionarse. El `.spec` no requiere modificaciones para el build normal.

## Estructura clave

- `scripts/run_app.py`: arranque de la aplicacion.
- `scripts/smoke_check.py`: prueba minima sin abrir la UI.
- `scripts/prepare_release_assets.py`: genera icono y template si faltan.
- `src/semi_beam/`: paquete principal.
- `src/semi_beam/ui/main_window.py`: UI principal, tabs de unidad, modos de carga, FBD/V/M y DOCX.
- `src/semi_beam/ui/reactions_tab.py`: pestana independiente `Calculo y verificacion`.
- `src/semi_beam/ui/section_check_panel.py`: verificador de seccion.
- `src/semi_beam/engine/equilibrium.py`: equilibrio con `q` equivalente.
- `src/semi_beam/engine/reactions.py`: calculo de reacciones con apoyos conocidos.
- `src/semi_beam/engine/diagrams.py`: diagramas `V(x)` y `M(x)`.
- `src/semi_beam/services/study_storage.py`: lectura/escritura `.sbeam`.
- `src/semi_beam/services/memoria_calculo_docx.py`: exportador DOCX.
- `calculeitor.spec`: configuracion de PyInstaller.

## Controles y trazabilidad del estudio

En equivalente, **q debe ser descendente**. Un resultado q<0 se conserva para
diagnóstico, con su signo y equilibrio, pero UI y DOCX lo identifican como
incompatible con el contrato de diseño. q=0 no requiere carga adicional.

En las pestañas de unidad, «Trazabilidad de pesos y controles independientes»
registra la procedencia de la tara, geometría de referencia, pesos incluidos y
descuentos ya usados para máximos netos. Es un inventario manual: no genera peso
propio, no repite descuentos ni deduce duplicaciones por igualdad de filas.
La solución y el DOCX enumeran las acciones aplicadas y su origen.

En Bitren puede declararse además un **máximo vertical independiente del enganche
posterior**, con identificación de unidad/enganche, fuente y condición aplicable.
Vacío significa no definido; cero es un máximo nulo explícito. Rp2 sigue siendo
una única carga descendente. El control no sustituye el de los apoyos ni acredita
el enganche real: su conclusión se limita al máximo y condición declarados.

Los estudios anteriores abren con estos datos sin especificar. Al guardar
metadatos nuevos no vacíos se utiliza `.sbeam` versión 3; lectores anteriores
deben rechazarla para no perder los controles/trazabilidad. Sin esos datos se
conserva versión 1 o 2 según el modelo. No se guarda un certificado por escribir
una referencia documental.

## No implementado

No documentar como disponible:

- Subcasos o plantillas de contenedor, maquinaria o carga concentrada.
- Modo `Cargas reales` en `Calculo y verificacion`.

## Nota sobre README.txt

`README.md` es la documentacion principal para GitHub. `README.txt` se conserva como guia breve por compatibilidad e historial del proyecto.

## Licencia

Uso interno / privado.
