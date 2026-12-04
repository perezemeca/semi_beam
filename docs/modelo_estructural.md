# Modelo estructural de Calculeitor

Este documento describe el modelo implementado en el estado actual de Calculeitor. Su objetivo es permitir revisar los resultados, reproducir las verificaciones y distinguir con claridad lo que el programa calcula de las hipótesis que debe aceptar el usuario.

Las fuentes principales de implementación son:

- `src/semi_beam/engine/reactions.py` y `src/semi_beam/engine/diagrams.py`: equilibrio, reacciones y diagramas.
- `src/semi_beam/sections/i_section.py`: propiedades geométricas de secciones simples y compuestas.
- `src/semi_beam/ui/section_check_panel.py`: construcción de la sección, verificación por componente y perfil longitudinal de inercia.
- `src/semi_beam/engine/deflection.py`: integración de curvatura y flecha.
- `src/semi_beam/data/materials_kgcm2.txt`: propiedades resistentes empleadas.

## Alcance mecánico

Calculeitor resuelve modelos longitudinales de vigas para carrocerías y chasis de Acoplado, Semirremolque y Bitren. A partir de la geometría, los apoyos y las cargas obtiene reacciones, diagrama de corte `V(x)`, diagrama de momento `M(x)`, verificación de sección a flexión, una comprobación de cortante para la memoria y la deformada elástica.

El cálculo es estático y elástico lineal. La flexión se evalúa respecto del eje fuerte de una sección formada por rectángulos. La relación de curvatura usada para la flecha es:

\[
\kappa(x)=\frac{M(x)}{E\,I(x)}
\]

## Unidades y convenciones

La interfaz conserva la convención histórica de expresar fuerzas como `kg`. Mecánicamente esos valores representan kilogramo-fuerza (`kgf`), no masa. La documentación usa `kgf` al explicar el modelo y conserva `kg` cuando reproduce una etiqueta o un valor histórico de la aplicación.

| Magnitud | Uso interno | Presentación |
|---|---:|---:|
| Coordenada longitudinal `x` | mm | mm |
| Fuerzas y reacciones | kgf, rotuladas `kg` | kg |
| Carga distribuida | kgf/mm | kg/mm |
| Momento flector `M` | kgf·mm | kg·cm, dividiendo por `10` |
| Dimensiones de sección | mm | mm o pulgadas según la entrada |
| Momento de inercia `I` | mm⁴ | cm⁴ en la tabla |
| Módulo resistente `W` | conversión desde mm³ | cm³ |
| Tensiones | kgf/cm² | kg/cm² |
| Módulo elástico para flecha | `E = 21000 kgf/mm²` | `21000 kg/mm²` en la UI |

Los signos internos de fuerzas son positivos hacia arriba. Las cargas `P` y `q` positivas para el usuario actúan hacia abajo; las reacciones `RA`, `RB`, `Rk`, `Rt`, `Rd` y `Rp1` positivas actúan hacia arriba. El **par externo** puntual `C = M_user_kgmm` positivo es antihorario; la normalización conserva ese signo en `M_internal`. El **momento flector interno** `M(x)` positivo es sagante. No son la misma magnitud: un par externo positivo produce un salto negativo en `M(x)`. Las verificaciones resistentes usan `|M|`.

## Equilibrio y diagramas

El motor impone equilibrio de fuerzas verticales y momentos con precisión de punto flotante. Las reacciones resueltas se incorporan a las mismas listas de cargas que alimentan los diagramas. `V(x)` y `M(x)` se obtienen por superposición de fuerzas puntuales, cargas uniformes y momentos puntuales. Los saltos debidos a acciones concentradas se conservan explícitamente al muestrear los diagramas.

### Signos de los pares y equilibrio del corte (corrección F01, 2026-11-16)

Se toma `x` hacia la derecha e `y` hacia arriba. En el cuerpo libre **a la izquierda de un corte**, el cortante positivo actúa hacia abajo sobre la cara cortada y el momento interno positivo actúa antihorario sobre esa cara. Las acciones sobre el otro cuerpo libre son opuestas. Esquemáticamente:

```text
        Fy_i ↑       C_j ↺                  corte
   ──────────┴────────┴──────────────────────│
   x_i              x_j                    x│ ↓ V(x), ↺ M(x)
```

Con fuerzas puntuales `F_i` positivas hacia arriba, distribuida `w` positiva hacia arriba y pares externos `C_j` positivos antihorarios, el equilibrio global es:

\[
\sum_i F_i+\int w(\xi)\,d\xi=0,\qquad
\sum_i F_i x_i+\int w(\xi)\xi\,d\xi+\sum_j C_j=0.
\]

Las sumas incluyen las reacciones. En el corte izquierdo, la fuerza ascendente a su izquierda produce un momento horario respecto del corte:

\[
\sum_{x_i\le x}F_i+\int_{\xi\le x}w(\xi)\,d\xi-V(x)=0,
\]
\[
M(x)-\sum_{x_i\le x}F_i(x-x_i)
-\int_{\xi\le x}w(\xi)(x-\xi)\,d\xi+\sum_{x_j\le x}C_j=0.
\]

Por lo tanto cada par aporta **\(-C_j H(x-x_j)\)** al momento. El evaluador toma `H(0)=1`, es decir, el valor derecho. En tramos regulares `dM/dx=V` y `dV/dx=w`. Al cruzar un par aislado:

\[
M(x_j^+)-M(x_j^-)=-C_j,\qquad V(x_j^+)-V(x_j^-)=0.
\]

Si coincide una fuerza puntual, el salto de `V` proviene de esa fuerza. Para un par en el extremo izquierdo libre de acciones a su izquierda, `M(0+)=-C`; en el extremo derecho, `M(L-)=C` cuando no hay acciones a su derecha. Un apoyo interior con voladizo no exige `M=0`. Solo se exige cierre fuera del sistema completo equilibrado.

Evidencia: `engine/reactions.py::_sum_internal_contributions`, `engine/equilibrium.py::_sum_known_contributions` y `engine/diagrams.py::VMDiagram._eval_M_array/_jump_at`, bajo `src/semi_beam/`. El dibujo del par en `view/renderer_fbd.py::_draw_moment_px` ya representa valores positivos antihorarios. La corrección resta el par en ambos procedimientos de diagrama; no cambia su valor de entrada ni el formato de los estudios. Los resultados de estudios con pares pueden cambiar al recalcularlos. Para referencias independientes, tolerancias y limitaciones de integración hiperestática, consultar el [seguimiento F01 del plan de confiabilidad](confiabilidad_etapa1_2026-11-16.md#15-corrección-exclusiva-de-f01-2026-11-16).

## Propiedades de una sección compuesta

Cada pieza se representa como uno o más rectángulos. Para el rectángulo `i`, de área `A_i`, centroide vertical `y_i` e inercia centroidal `I_ci`, se calcula:

\[
\bar y=\frac{\sum_i A_i y_i}{\sum_i A_i}
\]

\[
I=\sum_i\left[I_{ci}+A_i\left(y_i-\bar y\right)^2\right]
\]

El segundo término es el aporte de Steiner o de ejes paralelos. Las distancias a fibras y componentes se miden desde el eje neutro común resultante.

Todos los rectángulos incluidos participan como una única sección solidaria. Esta es una **hipótesis del modelo**: supone compatibilidad de deformaciones, transmisión suficiente de esfuerzos, ausencia de deslizamiento relativo significativo y comportamiento compatible con la hipótesis de secciones planas. Calculeitor no dimensiona soldaduras, conectores ni uniones, ni demuestra por sí mismo que la acción compuesta pueda desarrollarse.

## Componentes de la sección

| Componente | Participación y posición | Variación longitudinal | Hipótesis estructural |
|---|---|---|---|
| Dos vigas principales doble T | Siempre presentes. Cada viga tiene alas de `127 mm`; las vigas se ubican simétricamente entre las caras transversales `-516/-389 mm` y `389/516 mm`. | La altura y el espesor del alma dependen de estación. Los espesores de alas son globales. | Ambas vigas reciben el momento total mediante la inercia total de la pareja. |
| Alas superior e inferior | Un rectángulo superior y uno inferior por viga. | Ancho fijo y espesor global seleccionado. Participación continua. | Solidarias con el alma y con los componentes activados. |
| Alma simple | Centrada bajo cada par de alas. | Altura y espesor interpolables entre estaciones. | Placa vertical solidaria con las alas. |
| Alma (1–3) | Por fila: una central; dos laterales con 90 mm entre caras interiores; o las mismas laterales más una central. Comparten el espesor de fila. | Cantidad discreta por estación; separación fija, sin interpolación. | Todas las almas colaboran con las alas como una sola sección. Ver [compatibilidad](almas_seccion.md). |
| Bastidores laterales | Dos perfiles C en `x = ±1250 mm`, abiertos hacia el centro. Espesor fijo `4,7625 mm`, alas de `45 mm` y altura global entre `130` y `170 mm`. | Activación global booleana; si están activos, participan en todo el perfil consultado. | Se consideran siempre estructurales y solidarios. Su material resistente se trata como SAE1010. |
| Refuerzo de bastidor | Dos chapas verticales en `x = ±1210 mm`, paralelas al alma del bastidor. Su espesor es global. | Activación global, condicionada a que el bastidor esté activo. | Solidario con el perfil C; no existe estructuralmente sin bastidor. |
| Piso | Placa centrada en `x = 0`, apoyada sobre las alas superiores. Ancho global editable, inicialmente `2430 mm`; espesor y material globales. | Activación global booleana y participación continua. | Se supone vinculado para actuar con la sección; la unión no se dimensiona. |
| Chapón inferior | Placa centrada de ancho fijo `1050 mm`, bajo las alas inferiores; material SAE1010. | Espesor y longitud globales. Participa exactamente en `0 <= x <= L_chapón`. | Se supone solidario dentro de ese intervalo; la unión no se dimensiona. |

No existen otros componentes resistentes en el constructor actual de la sección.

### Dependencia entre refuerzo y bastidor

El refuerzo del bastidor participa únicamente si el bastidor lateral está activo. Al desactivar el bastidor, la selección del refuerzo puede conservarse para persistencia y restauración de la UI, pero el control queda deshabilitado y el refuerzo no aporta área, centroide, `I`, tensiones ni resistencia.

El perfil C ya contabiliza sus propias alas. Por eso la chapa vertical adicional ocupa solamente la altura neta entre las caras internas de esas alas:

\[
h_{ref}=h_{bastidor}-2t_{bastidor}
\]

Con `h_bastidor = 170 mm`, `t_bastidor = 4,7625 mm` y `t_ref = 6,35 mm`, el modelo anterior superponía cuatro intersecciones de área `t_ref t_bastidor`. El total duplicado era:

\[
4(6,35)(4,7625)=120,9675\ \text{mm}^2
\]

La geometría actual recorta esas intersecciones; cada porción de material se contabiliza una sola vez.

## Materiales y resistencia a flexión

Los valores usados provienen de `src/semi_beam/data/materials_kgcm2.txt`. Para los materiales empleados habitualmente por el verificador, el archivo vigente contiene:

| Material | `sigma_adm_kgcm2` | Base registrada | Rango de espesor registrado |
|---|---:|---|---:|
| F36 | `3619,993 kg/cm²` | `NOMINAL_BY_STANDARD` | 3 a 100 mm |
| F24 | `2396,333 kg/cm²` | `NOMINAL_BY_STANDARD` | 3 a 100 mm |
| SAE1010 | `1835,489 kg/cm²` | `TYPICAL_HR` | 3 a 19 mm |

La base también contiene otros materiales. Los valores típicos o nominales deben sustituirse por datos certificados cuando el proyecto lo requiera; Calculeitor usa el valor almacenado sin inferir propiedades no presentes.

Para cada componente resistente `i`, la distancia `|y_i|` es la mayor distancia vertical desde el eje neutro hasta el contorno de ese componente. Con el momento total `M` y la inercia total `I`:

\[
\sigma_i=\frac{|M|\,|y_i|}{I}
\]

\[
W_{nec,i}=\frac{|M|}{\sigma_{lim,i}}
\qquad
W_{disp,i}=\frac{I}{|y_i|}
\]

\[
FS_i=\frac{\sigma_{lim,i}}{\sigma_i}
=\frac{W_{disp,i}}{W_{nec,i}}
\]

El componente gobernante es:

\[
FS_{gob}=\min_i(FS_i)
\]

`Wnec` significa **módulo resistente necesario** y `Wdisp`, **módulo resistente disponible**. La UI muestra ambos valores para el mismo componente gobernante. Por lo tanto, `Wdisp/Wnec` coincide con el FS crudo usado para decidir. El estado `OK/NO OK` compara ese FS sin redondear contra el FS mínimo; el redondeo a dos decimales solo afecta la presentación.

Las claves internas `Wreq` y `Wcrit` se conservan en algunos objetos y rutas de compatibilidad. No son la terminología presentada al usuario: `Wreq` transporta Wnec y `Wcrit` se usa como propiedad geométrica o respaldo legado. La ruta principal muestra la pareja Wnec/Wdisp del gobernante.

Con momento nulo dentro de la tolerancia numérica, el estado es `Sin demanda a flexión`, `Wnec = 0` y el FS se considera infinito; no se asigna un componente gobernante.

La síntesis antigua combinaba `max(Wnec_i)` con `I/c_max`. Esa pareja podía tomar la resistencia límite de un componente y la fibra extrema de otro, por lo que su cociente no representaba ningún `FS_i`. La corrección alinea la pareja mostrada con el componente que realmente gobierna. No cambia la fórmula resistente ni la verificación por componente, que ya determinaba el menor FS.

Materiales diferentes pueden producir factores de seguridad diferentes dentro de la misma sección. El material con menor tensión límite no gobierna necesariamente: también interviene su distancia al eje neutro común. El cálculo geométrico usa una única sección sin transformación y, por lo tanto, presupone módulos elásticos compatibles. Para materiales con módulos `E` sensiblemente diferentes se requeriría una sección transformada, procedimiento que no está implementado.

## Convención de dos vigas y momento total

`M` es el momento total del chasis o modelo. Cuando existen dos vigas principales idénticas, su capacidad se representa con la inercia total: para una sección simple se usa `I_total = 2 I_viga`; cuando hay componentes adicionales, la geometría compuesta ya contiene ambas vigas y no se vuelve a duplicar.

`Wnec` se calcula una sola vez con el momento total. No se multiplica por dos ni se divide artificialmente `M` para construir un requerimiento global. Para vigas idénticas con reparto simétrico:

\[
\frac{M_{total}}{2I_{viga}}
=\frac{M_{total}/2}{I_{viga}}
\]

Por eso verificar el momento total contra la capacidad total equivale a verificar `M_total/2` contra una viga. El modelo no representa reparto transversal desigual, torsión entre largueros ni diferencias de rigidez entre las dos vigas.

## Perfil longitudinal, taper y discontinuidades

Las filas de la tabla son estaciones longitudinales. El programa ordena las estaciones por `x`; si varias filas tienen la misma coordenada, prevalece la última fila válida. Fuera del rango tabulado se mantiene la geometría de la estación extrema más cercana.

Entre estaciones `x_1` y `x_2`, las magnitudes geométricas continuas se interpolan linealmente:

\[
t=\frac{x-x_1}{x_2-x_1}
\qquad
d(x)=d_1+t(d_2-d_1)
\]

Actualmente se interpolan:

- altura del alma;
- espesor del alma;
- separación de doble alma, únicamente si la doble alma está activa en ambas estaciones.

Calculeitor no interpola directamente la inercia. Para cada posición consultada:

1. interpola las dimensiones geométricas;
2. reconstruye todos los rectángulos activos;
3. recalcula áreas y centroide;
4. recalcula `I(x)` con Steiner.

En general:

\[
I\left(\text{geometría interpolada}\right)
\ne
\text{interpolación lineal}(I_1,I_2)
\]

El caso de validación con altura de alma `450 -> 300 mm`, espesor constante `6,35 mm` y alas `127 x 12,7 mm` da en el punto medio `h = 375 mm`:

- `I` reconstruida: `298.334.341,40 mm⁴`;
- interpolación directa entre inercias extremas: `314.104.169,52 mm⁴`.

El taper geométrico produce un perfil continuo mientras no cambie la presencia de un componente. Las activaciones booleanas representan discontinuidades físicas y no se suavizan:

- la doble alma se aplica por intervalos `[x_i, x_siguiente)` y cambia abruptamente en la estación que modifica su estado;
- el chapón participa en el intervalo inclusivo `0 <= x <= L_chapón` y desaparece inmediatamente después;
- los demás componentes booleanos globales conservan su estado en todo el perfil.

No se introduce una transición ficticia al final del chapón ni al activar o desactivar una doble alma.

## Flecha

La flecha usa el momento interno en `kgf·mm`, `E = 21000 kgf/mm²` y el perfil reconstruido `I(x)` en `mm⁴`. El flujo principal evalúa `M(x)` y `I(x)` en 600 posiciones uniformes entre `0` y el largo de viga.

El integrador calcula `kappa = M/(EI)` y aplica integración trapezoidal acumulada dos veces para obtener giro y desplazamiento. Luego resta una recta para imponer desplazamiento nulo en los dos apoyos indicados. Finalmente suma una precurvatura sinusoidal de `+30 mm` en el centro y evalúa el límite de la deformada total usado por la aplicación.

El método de integración de flecha no fue modificado en esta etapa. El cambio de esta etapa está en la fuente de `I(x)`: ahora refleja el taper mediante reconstrucción geométrica y conserva los saltos de los cambios físicos discretos.

## Verificación de cortante

La memoria de cálculo incluye una comprobación elástica de cortante en las estaciones exportadas cuando existe un valor de `V`:

\[
\tau=\frac{|V|Q}{I\,t_{EN}}
\qquad
\tau_{adm}=\frac{\sigma_{adm,alma}}{\sqrt{3}}
\qquad
FS_{cortante}=\frac{\tau_{adm}}{\tau}
\]

`Q` es el primer momento del área por encima del eje neutro y `t_EN` es el ancho total de material que cruza ese eje. En una sección compuesta ambos se obtienen de los rectángulos activos. La tensión admisible de referencia es la del material del alma. Este resultado se informa separado de la verificación de flexión y no se combina con `FS_gob`.

## Qué calcula, qué supone y qué no verifica

### Calculeitor calcula o verifica

- equilibrio vertical y de momentos para los casos implementados;
- reacciones y diagramas `V(x)` y `M(x)`;
- propiedades geométricas de la sección formada por los rectángulos activos;
- tensiones elásticas de flexión y FS por componente;
- `Wnec`, `Wdisp` y componente gobernante;
- comprobación elástica de cortante en la memoria;
- flecha elástica con `I(x)` variable y precurvatura configurada por la implementación.

### Calculeitor supone

- comportamiento estático y elástico lineal;
- secciones planas y compatibilidad de deformaciones;
- acción compuesta completa entre todos los elementos incluidos;
- transmisión suficiente de esfuerzos sin deslizamiento relativo significativo;
- módulos elásticos compatibles para usar un único eje neutro e inercia geométrica;
- reparto simétrico del momento total entre dos vigas idénticas.

### Calculeitor no verifica automáticamente

- pandeo local;
- pandeo lateral-torsional;
- fatiga;
- torsión global;
- concentraciones locales de tensiones;
- plastificación o reserva plástica;
- dimensionamiento de soldaduras, conectores o uniones;
- capacidad real de transferencia de esfuerzos entre componentes;
- distribución transversal desigual, torsión o interacción entre largueros;
- validez de la acción compuesta o de la compatibilidad de módulos elásticos;
- efectos dinámicos, impacto o inestabilidad que no estén expresamente modelados.

La aprobación de flexión, cortante o flecha no sustituye la revisión de esos modos de falla.
