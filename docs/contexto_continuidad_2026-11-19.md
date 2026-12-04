# Contexto de continuidad — semi_beam / Calculeitor

Fecha de consolidación: **2026-11-19**. Documento solicitado para recuperar el trabajo de este chat en una sesión posterior. No sustituye al código, a la auditoría ni al plan; no autoriza nuevas modificaciones funcionales.

## 1. Lectura rápida para retomar

1. El repositorio está en `main`, HEAD `f04813e71cc7817851c91b321874cd39fe46b1de`, con muchas correcciones **locales sin commit**. El commit solo no identifica la versión estudiada. No restaurar archivos ni cambiar de commit.
2. El registro técnico principal es [confiabilidad_etapa1_2026-11-16.md](confiabilidad_etapa1_2026-11-16.md), actualizado hasta **§50**. La arquitectura activa está en [rutas_ejecucion.md](rutas_ejecucion.md). Auditorías originales: [Markdown](auditoria_2026-11-16.md) y [JSON](auditoria_2026-11-16.json).
3. La última suite integral documentada, §50, dio **979 aprobadas, 2 xfail estrictos, cero fallos, omisiones ordinarias, XPASS y errores**. Es evidencia histórica, no una ejecución nueva de esta consolidación. Las 62 rutas mecánicas coincidieron con la referencia posterior a F07.
4. F03 está **mitigado por restricción de alcance**, no corregido matemáticamente en los solvers históricos. F11 cubre flexión longitudinal respaldada, no una aprobación estructural general.
5. F10 tiene evaluación común de aplicabilidad por pieza. Para alas principales F36 de ancho 127 mm, Oficina Técnica aprobó 355 MPa para 1/2 y 5/8 pulgadas y 345 MPa para 3/4. Se aplica una sola vez el FS requerido. El suministro real sigue requiriendo trazabilidad de pieza/partida.
6. Los últimos trabajos fueron estudios de sensibilidad de **Porta escalable.sbeam**, solo sobre temporales externos. No se modificó el original, producción, catálogo, tests ni plan durante esos ensayos.
7. La variante de alturas libres **388,1 / 569,7 / 579,5 mm** en x=3200/5000/7000 alcanzaba FS mínimo de alas **2,900019543607** con las cargas guardadas, sin añadir el peso de las almas mayores.
8. El peso diferencial estimado es **97,9989388125 kg**, centro x=**4605,854686182 mm**. Al incluirlo, las alas incumplen: FS mínimo **2,886999518178** con q/apoyos fijos, o **2,896674751576** al volver a resolver el equivalente. La segunda hipótesis reduce la resultante de q en ese mismo peso.
9. Siguen separados: máximos independientes de apoyos no acreditados en este estudio, gálibo no documentado, alma F24 y chapón SAE1010 indicativos, y falta de geometría resistente antes de 500 y después de 12000 mm.
10. Antes de continuar, leer AGENTS.md y verificar Git, archivos temporales y el alcance de la nueva solicitud. No asumir que una variante de sensibilidad es una modificación aprobada del diseño.

## 2. Estado del árbol y reglas de conservación

Comprobado al crear este documento:

- Rama: `main`.
- HEAD: `f04813e71cc7817851c91b321874cd39fe46b1de`.
- Estado previo: **24 archivos versionados modificados y 51 sin seguimiento**. Incluye producción, pruebas, auditorías, plan, `AGENTS.md`, un ejecutable y un backup ajenos. Todos son anteriores a esta consolidación.
- Se tomó una huella SHA-256 de **151 archivos existentes**, incluyendo el estudio original ignorado por Git. Este documento es el único archivo que se agrega en esta tarea.
- No se hizo commit, push, merge ni rebase durante los trabajos aquí reportados. No eliminar temporales, backups o archivos ajenos; en particular, no reintentar la limpieza temporal previamente rechazada.
- No tocar `build/`, `dist/`, binarios, salidas de empaquetado ni cachés del proyecto. Los ensayos usan temporales externos.

Instrucciones relevantes: `AGENTS.md`, `C:/Users/OFT13/.codex/RTK.md`, `.agents/skills/rtk-codex/SKILL.md` y `.agents/skills/caveman-codex/SKILL.md`. RTK se usa para comandos/inspecciones; Caveman es opcional para informes de programación. No instalar herramientas por rutina.

El plan contiene el historial detallado de cambios y validaciones. No atribuir todos los cambios acumulados a la tarea actual. Los documentos y módulos nuevos sin seguimiento no aparecen en el diff ordinario: complementar con lectura y hashes.

## 3. Inventario de los 16 hallazgos, actualizado por las decisiones posteriores

La tabla de §47 es histórica. Para F10 deben aplicarse las actualizaciones de §§48–50, que ya implementaron el tratamiento antes pendiente.

| ID | Estado y alcance | Evidencia principal | Pendiente o límite que debe conservarse |
|---|---|---|---|
| F01 | Cerrado acotado: signo del par y cuadratura de compatibilidad con EI constante | §§15–16; tests de momentos y cuadratura | Par externo CCW positivo; salto interno −C; sin salto artificial de V; no extender a otros modelos |
| F02 | Cerrado documental: README describe la búsqueda real vigente | §42; `test_real_load_search_documentation.py` | Un candidato diagnóstico no es admisible ni óptimo global |
| F03 | Mitigado: apoyos activos corregidos, API/modelo optativo compatible y retirada de deformaciones históricas no respaldadas | §§17,20–23,32–33; dos xfail conservados | Solvers históricos siguen con sus limitaciones; suspensión, asientos, contacto y precurvatura no redefinidos |
| F04 | Cerrado descriptivo | §§36–37; `test_axis_lift_help_diagnostic.py` | Levante manual elimina apoyo activo; no es simulación automática de suspensión/contacto |
| F05 | Cerrado semántico en DOCX | §19 y regresiones de exportación | No confundir capacidad, prescripción, reacción, peso ni transferencia |
| F06 | Cerrado en recorridos comprobados | §19; `test_export_state_consistency.py` | Una instantánea validada alimenta cifras, figuras y verificaciones; no equivale a revisión visual en Word |
| F07 | Cerrado para contrato de diseño acordado | §§30–31; evaluador común y tests de búsquedas/UI/DOCX | Reacciones ascendentes; máximos independientes; falta de capacidad no acredita cumplimiento. No contacto no lineal |
| F08 | Abierto en política física; presentación corregida | §§40–41; `test_equivalent_load_sign_diagnostic.py` | Decidir si q negativa puede ser acción ascendente de balance o debe limitarse a carga adicional descendente |
| F09 | Cerrado para gramática acordada | §18 y tests numéricos | Coma/punto decimal; sin miles ni notación científica manual; inválido no se convierte en otro valor |
| F10 | Implementación de cobertura por pieza y criterio de alas F36; abierto para documentación restante y suministro | §§34–35,48–50; tests de materiales/aplicabilidad/F36 | No acreditar producto/espesor/fluencia ni partida sin respaldo; no ampliar rangos o copiar propiedades entre productos |
| F11 | Cerrado para flexión longitudinal respaldada y vigencia de resultados | §§25–29; precisión, longitudinal y F11-R1 | No cortante longitudinal ni aprobación estructural general; cobertura y resistencia separadas |
| F12 | Abierto; mapa documental completado | §45; `docs/rutas_ejecucion.md` | Confirmar consumidores externos antes de aislar/retirar implementaciones coexistentes |
| F13 | Cerrado para inicio negativo de distribuidas | §§38–39; `test_distributed_origin_diagnostic.py` | Extremo derecho físico de rutas históricas sigue pendiente; no imponer un máximo universal |
| F14 | Presentación corregida; abierto para capacidad física del enganche | §§43–44; `test_rp2_transfer_diagnostic.py` | Rp2 es carga transferida; no hay máximo independiente ni cálculo acoplado de segunda unidad |
| F15 | Cerrado en búsqueda local afectada | §24; tests de optimizador/UI | Conservar mejor evaluado, mejor factible y candidato diagnóstico separados; no óptimo global |
| F16 | Contrato manual documentado; abierto como decisión de producto | §46; `test_weight_accounting_diagnostic.py` | No hay inventario automático de masas ni detección física de duplicados; aclarar qué incluye la tara |

No sumar una mitigación como corrección matemática. Tampoco contar las cuestiones abiertas a partir del número de xfail.

## 4. Secuencia de trabajo y contratos que no deben perderse

### 4.1 Auditoría, motor y deformación

- La auditoría original reconstruyó arquitectura, opciones UI, ecuaciones, ejemplos y datos navegables. Su registro se conserva histórico; las correcciones posteriores están en el plan.
- F01 corrigió el salto de momento puntual en `engine/diagrams.py`: fuerzas internas positivas hacia arriba, momento sagante positivo, `dM/dx=V` entre discontinuidades y `ΔM=−C` para par externo antihorario positivo.
- La reacción redundante histórica de tres apoyos pasó a integrar por intervalos con Gauss de dos puntos interiores, evitando atravesar saltos como si fueran continuos. Esto no vuelve exacta esa cuadratura para un EI(x) general.
- Rp2 dejó de ser inferido como apoyo de flecha. Un apoyo eliminado por levante no impone desplazamiento cero; un apoyo activo con reacción cero no se elimina por ese motivo.
- `engine/variable_ei.py` resuelve compatibilidad con el mismo EI(x) en reacciones y deformación. Contrato: Euler–Bernoulli lineal, tres apoyos verticales rígidos bilaterales, sin asientos ni deformaciones iniciales impuestas; EI positivo, finito, con dominio/discontinuidades explícitos y convergencia controlada.
- Esa API se activó únicamente como opción explícita no predeterminada **«Tres apoyos rígidos — EI variable»** para cálculo directo de posiciones fijas en «Cálculo y verificación». No se activó en modos equivalentes ni búsquedas de vehículos. Su selección se conserva al guardar/cargar; estudios anteriores recuperan el modo histórico.
- `sections/longitudinal_profile.py` contiene la geometría extraída de widgets. La instantánea no consulta Qt; la UI delega en ella. El adaptador estricto de EI no admite extrapolación silenciosa.
- F03 histórico: tres reacciones calculadas con EI uniforme y flecha posterior con I(x) variable pueden incumplir compatibilidad; tres reacciones prescritas no garantizan compatibilidad ni siquiera con EI uniforme. §33 retira únicamente las deformaciones no respaldadas, conserva equilibrio/V/M y muestra el mismo motivo en UI/DOCX.

### 4.2 Entradas, estado, resistencia y exportación

- F09 distingue vacío, cero e inválido. Se conservan los rangos/signos de cada campo y los valores internos/serializados legítimos; la prohibición de notación científica es de entrada manual.
- F05/F06 generan memoria desde entradas validadas y una solución vigente común. No usar capturas visuales antiguas o cifras extraídas de etiquetas como resultado numérico.
- F15 conserva el mejor candidato efectivamente evaluado cuando no aparece uno factible. No cambia el objetivo físico ni convierte una búsqueda local en global.
- F11 eliminó lectura de solicitaciones desde celdas redondeadas. Se mantiene el umbral legítimo histórico de demanda de 10⁻⁹ kgf·cm.
- La verificación longitudinal divide por eventos mecánicos/geométricos/materiales, considera límites laterales, candidatos estacionarios y cotas de Bernstein con refinamiento. No acredita cobertura por una malla densa ni por una sola minimización local.
- Contraejemplos de F11 conservados: sección constante, FS=2,5 en x=4000 frente a estaciones de 3,333; altura lineal, FS≈2,769242678 en x≈2872,906267 frente a estaciones de 3,0, con requerido 2,9.
- F11-R1 invalida inmediatamente resultado/contexto al editar y publica al resolver, sin depender del redibujado. Prueba de referencia: 1000→10000 kgf cambia FS≈22,271439→2,227144; entrada manual «1e3» inválida no conserva aprobación anterior.
- F07 clasifica por separado datos, sentido, máximo y falta de información. No recorta ni redistribuye reacciones. Rp2 no es apoyo. R=0 significa apoyo sin carga; no demuestra contacto/estabilidad. El solver EI variable sigue bilateral matemático.
- F04 comparte explicación de levante UI/DOCX. En equivalente se conservan q/x_t obtenidos en la etapa previa al levante y se recalculan reacciones; en cargas reales la búsqueda puede elegir otra posición.
- F13 rechaza centro−longitud/2<0 antes de resolver/exportar, identifica fila y conserva sus datos. El origen es x=0, no el primer apoyo. Inicio exactamente cero es válido respecto de esa regla.
- F08 mantiene q firmada y explica resultante/sentido. q=0: «No se requiere carga distribuida adicional» y sin sus flechas. Cargas reales no genera q automática; distribuidas manuales permanecen.
- F14 separa Rp2 del apartado de reacciones, informa fuerza descendente, posición y capacidad del enganche no evaluada. No se agregó un máximo ni una segunda unidad acoplada.

### 4.3 F16 y ejemplo Lambert anterior a Porta

No se genera peso propio automáticamente a partir de la sección. Cambiar altura no modifica las cargas ingresadas. No se descuenta automáticamente el peso de ejes de una capacidad ya neta.

Ejemplo de §46, distinto del estudio Porta:

- Máximo bruto del trídem 25500 y peso 3300 → máximo neto adoptado 22200; no descontar otra vez.
- Tara total declarada 8500, si incluye ese trídem → 5200 kg de tara a representar en la viga. Son datos del ejemplo, no constantes generales.
- Con apoyos fijos 0/12000, P1=6000 kgf en 3000 y P2=4000 en 7000: RA/RB=6166,666666667/3833,333333333 kgf.
- Agregar 5200 kgf uniformes en [2000,10000], centro 6000: RA/RB=8766,666666667/6433,333333333; incremento 2600 por apoyo; total 15200 kgf. Máximo 22200 independiente.
- La búsqueda normal selecciona otra geometría: x_t=7700 antes y 8500 después; no mezclar esa comparación con la de geometría fija.
- No se reprodujo duplicación automática de una única entrada. Dos filas iguales pueden representar cargas distintas. La omisión de un peso esperado como automático es distinta de dos entradas de la misma carga física.

## 5. F10: materiales, certificados y decisión vigente

Contrato confirmado: `sigma_adm` histórico contiene **fluencia sin reducir**. Se conserva `FS=fy/|sigma|`; el requerido se compara una sola vez. No agregar otra reducción.

`materials/applicability.py` resuelve por pieza antes de agrupar: producto/forma/condición, espesor efectivo, propiedad garantizada y fuente. `covers_thickness` solo no acredita todo ello. Se distinguen:

- Diseño para producto especificado y fuente aplicable.
- Suministro real, que además requiere enlace pieza/partida/certificado.
- Dato típico o sin respaldo: uso indicativo.

Con falta de respaldo se conservan geometría, esfuerzos, tensiones y FS indicativo; no se publica una aprobación dependiente de ese dato. Un incumplimiento respaldado sigue visible con cobertura parcial. Sin incumplimiento respaldado y con controles faltantes: verificación incompleta. Demanda nula no acredita un material.

Las particiones longitudinales incluyen cruces de aplicabilidad. STR700MC distingue umbral condicional de 8 mm y fin de fila de 10 mm; identidad D/E pendiente no acredita automáticamente el tramo anterior. No equiparar 12,5 y12,7 mediante tolerancia.

§35 conserva IDs, intervalos y valores resistentes históricos y documenta fuentes/pendientes. No trasladar datos de Strenx700 E/F a S690QL genérico; Hardox publica fluencias típicas; el rango comercial general de Ternium no acredita cada grado/producto. MLC requiere especificación por grado o certificado; F24/F36 deben distinguir chapa de planchuela/perfil; SAE1010 y Domex sin grado no reciben una garantía inventada.

### 5.1 Evidencia F36 de §49 y decisión de §50

| Certificado | Producto indicado | Nominal comercial | Mínimo de fluencia | Colada |
|---|---|---|---:|---|
| 3514164 | Código 164696, planchuela 127 mm | 12,7 mm | 355 MPa | 37226 |
| 3514165 | Código 200241, planchuela 127 mm | 15,9 mm | 355 MPa | 37325 |
| 3508685 | Código leído visualmente **27276R**; usuario había indicado272768 | 19,0 mm | 345 MPa | 37229 |

Conservar la discrepancia de código; no corregirla por suposición. Edición/condición no explicitadas y trazabilidad de cada pieza siguen pendientes según §49. Grado/ancho/espesor no identifican una colada.

La fila global F36 permanece en 3619,993 kgf/cm². Oficina Técnica aprobó después una regla de diseño **solo para cada ala principal F36 de ancho 127 mm**, mediante selección existente:

| Selección | Geometría exacta | fy sin reducir | FS a 120 MPa |
|---|---:|---:|---:|
| 1/2 in | 12,7 mm | 355 MPa | 2,958333333333 |
| 5/8 in | 15,875 mm | 355 MPa | 2,958333333333 |
| 3/4 in | 19,05 mm | 345 MPa | 2,875 |

No redondear geometría a 15,9/19,0 para seleccionar. No admitir vecinos mediante tolerancia. Alas superior/inferior se evalúan independientemente. Piso F36, otros anchos/espesores/componentes no heredan esta autorización. No se migran estudios ni se atribuyen certificados.

Conversión del proyecto: `MPA_TO_KGCM2=10.197162129779`; control independiente:1 kgf/cm²=0,0980665 MPa. 345 MPa→3518,020934773755 kgf/cm². La diferencia de conversión por coma flotante no cambia clasificación ni admisión dimensional.

## 6. Mapa mínimo para continuar sin consultar la implementación equivocada

Todas las rutas de esta tabla son relativas a `src/semi_beam/`.

| Responsabilidad | Implementación a consultar |
|---|---|
| Ventana/unidades históricas, cargar/guardar, equivalente, levante y snapshot DOCX | `ui/main_window.py`: `FBDApp`, `UnitTab` |
| Cálculo directo y opción explícita EI variable | `ui/reactions_tab.py` |
| Lectura geométrica/material, proveedores numéricos y presentación local | `ui/section_check_panel.py` |
| Perfil sin Qt, interpolación, doble alma/chapón y adaptador EI | `sections/longitudinal_profile.py` |
| Aplicabilidad y fy efectivo por pieza | `materials/applicability.py` |
| Resistencia por componente y uso de solicitaciones numéricas | `sections/component_check.py` |
| Partición, búsqueda/cotas y cobertura longitudinal | `sections/longitudinal_check.py` |
| q y posición del grupo equivalentes | `engine/equilibrium.py` |
| Reacciones históricas y API compatible | `engine/reactions.py`, `engine/variable_ei.py` |
| Evaluación común de admisibilidad | `engine/reaction_admissibility.py` |
| V/M numéricos y signos | `engine/diagrams.py` |
| Alcance de flecha histórica | `services/deflection_scope.py` |
| Memoria | `services/memoria_calculo_docx.py`, con preparación en ventana |

Para copias de ventanas/paneles, `legacy/fbd`, `legacy_unused`, `case_state`, `check_sections` y PDF, usar **§45 y docs/rutas_ejecucion.md**. Ausencia de referencias internas no prueba ausencia de consumidores externos. No eliminar ni marcar APIs por el nombre del archivo.

## 7. Estudio real Porta escalable: entrada y geometría preservadas

Original: `Porta escalable.sbeam`, en la raíz del proyecto, ignorado por Git. SHA-256 comprobado:

```text
e86ab61c88da996b4b6ea49747d30d0cba0657139edb154c4b0021d9b2fc6dd6
```

Se abrió una copia por **Cargar estudio → Resolver equilibrio**, pestaña Semirremolque, modo equivalente, Escalado, direccional levantado. Las pruebas de sensibilidad no alteran el original. `Forestal.sbeam` no se tomó como sustituto del caso.

Entradas guardadas relevantes: Lc=12400 mm; perno x=800 mm; campos delanteros/grupo/direccional15000/15800/9200 kgf; offset de entrada3050 mm, offset geométrico efectivo3675 mm. Esos valores del equivalente son **prescripciones**, no máximos independientes del caso.

Solución de partida:

- q=3,225806451612903 kgf/mm sobre[0,12400]; resultante40000 kgf.
- x_t=10792,4; x_d=7117,4 mm.
- Levante: carga descendente1300 kgf en x_d; direccional fuera del conjunto de apoyos activos.
- Apoyos activos: Rp1 en 800 y Rt en 10792,4 mm.
- RA=18861,684880509187; RB=22438,315119490813 kgf; total 41300 kgf.
- Tabla manual original vacía. La sección no agrega peso propio automáticamente.

Ambas alas: F36,127×19,05 mm, fy 345 MPa, FS requerido 2,9; dos largueros. Alma F24. Piso/bastidor inactivos; chapón SAE1010 activo, ancho 1050, espesor 6,35 y fin en 2000 mm.

| x [mm] | h libre original [mm] | Espesor de cada alma [mm] | Doble alma vigente hacia la derecha |
|---:|---:|---:|---|
| 500 | 160 | 7,9375 | Sí |
| 1500 | 160 | 7,9375 | Sí |
| 3200 | 270 | 7,9375 | Sí |
| 5000 | 500 | 6,35 | No |
| 7000 | 400 | 4,7625 | No |
| 9000 | 400 | 4,7625 | No |
| 12000 | 400 | 4,7625 | No |

Altura y espesor se interpolan linealmente; las opciones discretas se mantienen desde la estación izquierda. En5000 cambia de doble a simple alma. En2000 termina el chapón: evaluar ambos límites. La geometría resistente definida cubre500–12000, sin extrapolar hacia 0–500 ni12000–12400. El perfil histórico puede extenderse para otros consumidores; eso no acredita resistencia fuera de estaciones.

`ISection` representa un larguero; `CompositeSection` puede incluir ya los dos. Usar `calculation_n_beams` para evitar duplicar. Los ensayos usan momento e inercia sobre la misma base de **dos largueros**.

## 8. Ensayos de Porta anteriores al peso diferencial

Se realizaron, en este orden: revisión del estudio real; dimensionamiento W disponible/necesario en 3200,5000 y7000; delimitación de incumplimientos; sensibilidad de alturas por estación; búsqueda de incremento común; incorporación del peso diferencial.

Control de módulos: con M en kgf·cm y W en cm³,

```text
sigma_límite = 345 / 2,9 MPa
W_necesario = abs(M) × 0,0980665 / (345 / 2,9)
W_disponible = I / distancia a la fibra, con unidades coherentes
```

La igualdad satisface el criterio. No confundir máximo|M| con mínimoFS cuando cambia sección.

Resultados conservados del chat:

- Original: FS mínimo respaldado de ambas alas≈2,01627231793 en 7000 mm; el FS del alma≈1,50421944 es indicativo. En5000 la izquierda cumple y la derecha incumple con el mismo momento por el cambio de doble a simple alma.
- Variante de exigencias locales: h libres360,3/541,9/551,7 mm en 3200/5000/7000. Aun así, mínimo longitudinal≈2,732501114618 en 2370,453674859 mm. Ajustar estaciones aisladas no resuelve necesariamente los interiores interpolados.
- Incremento común sobre esa variante: **Δh=27,8 mm**, resolución del editor0,1 mm. Alturas finales388,1/569,7/579,5; exteriores426,2/607,8/617,6 mm.
- Ambas alas: FS mínimo2,9000195436071223 en 2178,83401979856. Cota numérica inferior del FS global2,900019534396433.
- Escalón anteriorΔh=27,7: FS2,89946282889 cerca2179,4828; no cumple. La exclusión de incrementos inferiores se respaldó con un testigo fijo en el tramo simétrico sin chapón y crecimiento de W con h, no solo con búsqueda binaria.
- La variante se guardó/reabrió. q, posiciones, reacciones y firma completa de fuerzas/diagramas conservaron los valores originales porque no se había añadido peso propio.

Estos resultados no aprueban gálibo, máximos de apoyos ni material del alma/chapón. Los máximos 15000/22200 de otro caso son solo una comparación condicional. Las reacciones originales excederían esos valores, pero no corresponde incorporarlos automáticamente como máximos de Porta.

Los límites detallados de los intervalos de incumplimiento del original y la tabla completa W/I/fibras fueron objeto de turnos anteriores. No se recuperaron como archivo numérico indexado al crear este resumen; **no inventar sus cifras**. Para volver a necesitarlos, recalcular desde el original con el proveedor vigente y los límites laterales. Los resultados críticos y variantes anteriores sí están recuperados aquí y/o en las evidencias temporales indicadas abajo.

## 9. Último ensayo: peso adicional de las almas y efecto en flexión

### 9.1 Volumen y masa

Se compararon original y variante final, manteniendo espesores y otros componentes. La diferencia es solo altura libre del alma en las tres estaciones. Se comprobó que la diferencia de área geométrica coincide con la suma de chapas añadidas.

```text
ΔA(x) = n_chapas(x) × t_web(x) × [h_final(x) − h_original(x)]
ΔV = integral ΔA(x) dx
x_CG = integral x ΔA(x) dx / ΔV
```

Hay cuatro chapas totales antes de 5000 y dos después, contando los dos largueros una sola vez. El producto de altura y espesor lineales es cuadrático; se integró por polinomios, sin reemplazarlo por una única fuerza central.

Densidad nominal adoptada7850 kg/m³: [SSAB, 20 questions about steel, pregunta3](https://www.ssab.com/en/support/product-material-data/steel/20-questions), consultada en la etapa del ensayo. Es una hipótesis estimativa general, no certificado de la partida F24. A gravedad estándar, masa en kg y peso en kgf coinciden numéricamente; no multiplicar por9,81 para introducir kgf.

| Tramo [mm] | Chapas | ΔV [m³] | x_CG [mm] | Δmasa [kg] |
|---|---:|---:|---:|---:|
| 1500–3200 | 4 | 0,003187223750 | 2633,333333333 | 25,0197064375 |
| 3200–5000 | 4 | 0,004875847500 | 3990,396561828 | 38,2754028750 |
| 5000–7000 | 2 | 0,002711132500 | 6101,377991178 | 21,2823901250 |
| 7000–9000 | 2 | 0,001709737500 | 7666,666666667 | 13,4214393750 |
| Total | — | **0,012483941250** | **4605,854686182** | **97,9989388125** |

Fuera de 1500–9000 la diferencia de área es cero dentro del perfil definido. No se extrapoló geometría para obtener este volumen. El cálculo no agrega cambios de soldadura, rigidizadores ni otros elementos no modificados/modelados.

### 9.2 Dos hipótesis, no intercambiables

- **H1:** conservar q y todas las acciones/posiciones originales, incluido levante en 7117,4; apoyos fijos800/10792,4. Agregar únicamente el peso diferencial y recuperar reacciones por equilibrio.
- **H2:** ingresar el mismo peso diferencial por distribuidas manuales del modo equivalente, resolver nuevamente q/x_t y luego el levante conforme a la ruta vigente. El grupo y la posición del peso de levante pueden cambiar.
- Ambas hipótesis son condicionales a que la tara previa corresponda al perfil original. Si ya incluye el perfil final, agregar el diferencial sería duplicarlo.

Tabla de integración exacta del peso; referencia obtenida de la aplicación. H1 se contrastó con el motor a geometría fija; H2 con el flujo normal UI y refinamientos uniformes.

| Caso | Total descendente [kgf] | q [kgf/mm] | x_t [mm] | RA [kgf] | RB [kgf] | FS mínimo de ambas alas | x crítico [mm] |
|---|---:|---:|---:|---:|---:|---:|---:|
| Referencia final sin peso diferencial | 41300 | 3,225806451613 | 10792,4 | 18861,684880509 | 22438,315119491 | 2,900019543607 | 2178,834019799 |
| H1 | 41397,998938813 | 3,225806451613 | 10792,4 | 18922,358480012 | 22475,640458801 | **2,886999518178** | 2179,426867186 |
| H2 | 41300 | 3,217903311386 | 10786,151018037 | 18864,101387041 | 22435,898612959 | **2,896674751576** | 2179,189332424 |

H1 incrementa RA/RB en 60,673599503/37,325339310 kgf. H2 reduce la resultante de q de 40000 a 39902,0010611875: **−97,9989388125 kgf**, por lo que el total sigue en 41300. En H2 x_d pasa a 7111,151018037 mm. No describir H2 como la misma carga de H1 sobre una nueva geometría.

En el punto crítico: M_H1=1843997,318663086 kgf·cm y V_H1=11887,952823204 kgf; M_H2=1837556,720962136 kgf·cm y V_H2=11847,687204160 kgf. Se contrastó FS con áreas rectangulares/ejes paralelos y fy 345 MPa, además del verificador reutilizado.

Máximo|M| global: H1≈4020577,852943 kgf·cm en 5844,025587 mm; H2≈4004690,736147 en 5840,286422. No coinciden con el mínimoFS.

### 9.3 Distribución, convergencia y lectura real del editor

Se usaron20/40/80/160 uniformes, subdividiendo cada uno de los cuatro tramos físicos; el peso de cada celda proviene de su integral. Se verificó la distribución exacta de grado2 mediante integración independiente, que produce momentos de hasta grado4 por tramo. Se reutilizaron geometría, verificador, raíces y cotas Bernstein para todo500–12000, incluidos ambos lados de 2000/5000 y eventos de carga/apoyo.

| Uniformes con valores completos | FS_H1 | FS_H2 | Máximo error|M| H1/H2 frente a distribución exacta [kgf·cm] |
|---:|---:|---:|---|
| 20 | 2,887016776509 | 2,896692553365 | 27,800884781 / 28,269852302 |
| 40 | 2,887003832737 | 2,896679201979 | 6,950209827 / 7,067462806 |
| 80 | 2,887000596808 | 2,896675864158 | 1,737551035 / 1,766865667 |
| 160 | 2,886999787831 | 2,896675029712 | 0,434387582 / 0,441716413 |

La comparación de M es sobre 0–12400, no sobre la extensión gráfica hasta 13020. Una primera métrica externa incluyó indebidamente esa extensión; se corrigió el dominio del contraste, sin modificar producción. `moment_error_checked.json` y el `exact_evidence.json` final contienen los valores corregidos.

La integración exacta dio intervalos numéricos del FS mínimo:

- H1: [2,886999498890;2,886999518178].
- H2: [2,896674734482;2,896674751576].

Son controles numéricos con las cotas y tolerancias del evaluador, no certificación formal con redondeo dirigido. La incertidumbre numérica examinada no alcanza2,9: **ambas hipótesis incumplen el control de las alas** bajo la densidad nominal adoptada.

El editor real de cargas redondea cada magnitud a 0,01 kgf. También se recorrió ese editor: con 160 filas quedaron98,02 kgf y FS_H1=2,886999088978, FS_H2=2,896675110241. No cambia el dictamen. La serie con valores completos usa el lector normal de tabla/carga del estudio, conserva97,9989388125 kgf y fue guardada/reabierta por la UI; no debe confundirse con el redondeo de la edición manual.

Se comprobó equilibrio independiente: residuos menores que10⁻⁸ kgf y10⁻⁶ kgf·mm. No se amplió ninguna tolerancia productiva. Se verificó recuperación idéntica del resultado al guardar/reabrir el temporal.

### 9.4 Conclusiones separadas

- Las alas incumplen con el peso agregado. Su diseño tiene fy respaldada por la decisión de §50; el suministro real no queda trazado por ello.
- Alma F24 y chapón SAE1010 siguen indicativos. En la copia equivalente refinada, el crítico indicativo del alma fue FS≈2,144501512 cerca6024,845 mm; no confundirlo con incumplimiento material acreditado.
- La UI publica «No cumple longitudinalmente» por las alas y conserva los diagnósticos de cobertura parcial.
- Falta geometría resistente en 0–500 y12000–12400. No extrapolar.
- Reacciones positivas son compatibles con el sentido acordado, pero el máximo independiente no está definido/acreditado en este caso equivalente. La UI mantiene ese diagnóstico.
- Si se aplicaran condicionalmente máximos 15000/22200 del otro caso, H1 los excedería en 3922,358480/275,640459 kgf y H2 en 3864,101387/235,898613 kgf. No incorporarlos automáticamente al estudio.
- Gálibo/altura exterior máxima no documentados. La masa añadida es estimada; requiere confirmar qué geometría representa la tara ingresada.
- No hay autorización nueva para aumentar alturas otra vez, modificar cargas originales, adoptar máximos de otro estudio o aprobar la unidad completa.

## 10. Evidencia temporal recuperable

Base de rutas: `%LOCALAPPDATA%/Temp/`. Comprobadas existentes al consolidar este archivo; pueden desaparecer por limpieza externa. No tratarlas como archivos versionados ni sobrescribir originales.

| Directorio | Evidencia útil |
|---|---|
| `semi_beam_porta_section_review_0mkdyekr` | Copia del estudio usada en revisión de sección |
| `semi_beam_porta_intervals_z4ggqdwb` y `semi_beam_porta_intervals_1_4jqtpr` | Copias del original en el análisis de intervalos; no contienen un JSON tabular de fronteras recuperado |
| `semi_beam_porta_height_sensitivity_zqzhu7jw` | `Porta escalable - sensibilidad alturas.sbeam`, alturas 360,3/541,9/551,7 |
| `semi_beam_porta_common_delta_a7y4n5kd` | `Porta escalable - incremento comun 27.8 mm.sbeam`; `evidence.json` con candidatos, escalón previo, cotas y reapertura |
| `semi_beam_porta_weight_h8tg5h8h` | Serie con editor redondeado; `evidence.json`, `Porta escalable - peso adicional equivalente.sbeam` |
| `semi_beam_porta_weight_exact_smln5tl7` | `exact_evidence.json`, `moment_error_checked.json`, original copiado, variante base y `Porta escalable - peso diferencial sin redondeo.sbeam` |
| `semi_beam_f36_integrated_d66fn05j` | Según §50: arnés, hashes, JUnit, comparación62 rutas y resultados de suite979/2; existencia no revalidada en esta consolidación |
| `semi_beam_integrated_s47_etdg3lhr` | Según §47: evidencia integral anterior930/2; existencia no revalidada ahora |

No confundir carpetas de intentos parciales (`common_delta_gc7gczot`, `common_delta_oep3m498`, `weight_exact_u_qb4gk9`, entre otras) con los resultados finales anteriores. En el intento exacto inicial se pidió topología constante sobre un tramo que cruzaba fin de chapón; se corrigió el contraste externo por tramos, no el motor.

Los scripts de sensibilidad se ejecutaron como entrada estándar (`rtk proxy python -B -`); no se guardó necesariamente cada runner. Los JSON y estudios sí quedaron donde se indica. Para una reproducción futura, reconstruir el arnés desde los contratos aquí descritos y el código vigente; no suponer disponibles variables internas de esta conversación.

## 11. Validaciones históricas y procedimiento de ejecución

| Etapa | Evidencia integral documentada | Interpretación |
|---|---|---|
| §47 | 930 aprobadas,2 xfail,0 fallos/XPASS;62/62 rutas idénticas | Antes de aplicar cobertura general de F10 |
| §48 | 950 aprobadas,2 xfail;62/62 idénticas | Aplicabilidad por pieza y retiro de aprobaciones sin respaldo |
| §50 | 979 aprobadas,2 xfail,0 fallos/omisiones/XPASS/errores;62/62 idénticas | Incluye regla de alas F36; última suite integral del plan |
| Ensayos posteriores de Porta | Scripts analíticos/UI, cotas, refinamientos, conservación/reapertura | No se volvió a ejecutar la suite completa ni se atribuyen conteos históricos a esos ensayos |
| Consolidación de este Markdown | Lectura del plan/evidencias, Git, hashes y revisión del documento nuevo | Sin tests mecánicos nuevos ni cambios funcionales |

Los dos xfail estrictos históricos siguen en `tests/test_reliability_stage1_mechanics.py`:

- `test_three_support_variable_ei_reactions_match_independent_reference`.
- `test_three_support_variable_ei_elastic_compatibility`.

Caso: L1200, apoyos0/600/1200, q 0,1 kgf/mm, E21000 kgf/mm², I(x)=10⁶(1+3x/1200) mm⁴. Histórico R=[22,5;75;22,5]; referencia independiente≈[22,1913361154;75,6173277690;22,1913361155]. Flecha histórica en 600≈−0,000440385731mm frente a cero. La restricción de UI/DOCX no elimina esa evidencia matemática.

Huella comparable posterior a F07: referencia `semi_beam_f03_scope_mechanical_0mgh2uot.json`; SHA-256 canónico `97232e9007e88328741829637350c175530fc8cda448902af95ff468a767e157`. Test de captura: `tests/test_reliability_stage1_ui.py::test_all_unit_routes_select_solver_and_balance`. Cinco candidatos habían cambiado justificadamente con F07; no usar una huella anterior como si fuera el contrato actual ni regenerar referencias a ciegas.

Preparación habitual:

```powershell
$env:Path = "$PWD\.venv\Scripts;$env:Path"
$env:QT_QPA_PLATFORM = 'offscreen'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONIOENCODING = 'utf-8'
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
rtk git status --short
rtk git diff --stat
rtk git diff --check
```

Para ejecutar Python usar `-B`; antes de importar Qt/matplotlib establecer TMP, TEMP, MPLCONFIGDIR y `tempfile.tempdir` en un directorio externo nuevo. Para pytest, el arnés de §47/§50 usa `--noconftest -p no:cacheprovider --basetemp <externo>/pytest`; evita que `tests/conftest.py` cree `.pytest_tmp` y reemplace temporales dentro del proyecto. No improvisar otra configuración ni instalar paquetes. Si cambia el entorno, inspeccionarlo de nuevo.

Qt offscreen no equivale a inspección visual. Los DOCX anteriores se verificaron por contenido y datos de figuras; **no hubo revisión visual de paginación en Word**. En el último ensayo de peso no se generó un DOCX nuevo.

La falta de fuentes Qt produjo un aviso de `QFontDatabase` durante los ensayos, sin impedir cálculo/validaciones. No se instalaron fuentes. No usar ese aviso como fallo mecánico ni afirmar por ello revisión visual.

## 12. Cómo continuar sin perder decisiones

El último resultado físico del chat es el incumplimiento de ambas alas al contabilizar el peso diferencial. El siguiente paso requiere una solicitud concreta de Oficina Técnica. Antes de cualquier redimensionamiento adicional:

1. Confirmar si la tara vigente representa el perfil original o el final, y cuál hipótesis de carga debe regir el diseño: mantener acciones físicas o volver a balancear q equivalente.
2. Identificar máximos independientes aplicables a los apoyos de Porta, sin heredar los de otro caso.
3. Obtener gálibo/altura exterior máxima y respaldo de materiales pendientes cuando se pretenda una aprobación integral.

Esto no revoca la autorización de fy para las alas F36 ni exige repetirla. Tampoco autoriza modificar máximos, solvers, políticas de q negativa, contacto/suspensión, catálogo o persistencia. Preservar el original y trabajar sobre copias temporales mientras el alcance siga siendo sensibilidad.

Para retomar en otro chat puede indicarse: **«Leé docs/contexto_continuidad_2026-11-19.md y verificá el estado actual antes de continuar; distinguí sus resultados históricos de las nuevas ejecuciones»**.
