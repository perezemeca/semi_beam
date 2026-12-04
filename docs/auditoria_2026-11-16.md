# Auditoría de arquitectura y cálculos de Calculeitor / semi_beam

Fecha: **16 de noviembre de 2026**. Complemento: [datos navegables y ejemplos reproducibles](auditoria_2026-11-16.json). No se construyó una aplicación interactiva.

## 1. Alcance, versión y evidencia

Se reconstruyó la aplicación que inicia mediante python -m semi_beam o scripts/run_app.py: Acoplado, Semirremolque, Bitren y Cálculo y verificación. Se derivaron los casos de controles, habilitación y rutas ejecutables; se contrastaron con documentación y tests.

- Rama **main**, HEAD **f04813e71cc7817851c91b321874cd39fe46b1de**. Referencias locales origin/main y origin/HEAD en el mismo commit. No se hizo fetch; no se afirma correspondencia con el remoto actual.
- Commit del **2026-09-18**, mensaje: fix: alinear verificacion estructural y documentacion.
- Cambios previos: AGENTS.md, nivel Caveman lite → full; archivo no versionado Calculeitor - 1.exe. Preservados. No se ejecutó ni se descompiló el EXE; su correspondencia con HEAD es desconocida.
- Se registraron SHA-256 de los **99 archivos versionados** antes de escribir entregables. El JSON conserva hashes de fuentes y referencias a líneas.
- Instrucciones leídas: AGENTS.md, RTK global y skills locales RTK-Codex y Caveman-Codex. Se aplicó RTK. El detalle solicitado prevalece sobre el reporte compacto. Existía alerta histórica CodeBurn WARNING; se acotó el contexto y se explicitó antes de crear documentos. No se modificaron hooks/configuración.
- Solo se agregan este informe y su JSON en docs/. Las validaciones generaron temporales fuera del repositorio, posteriormente eliminados.

**Niveles de evidencia:** **C**, confirmado por código; **E**, comprobado por ejecución; **I**, inferencia identificada; **P**, pendiente. En las secciones de implementación, una afirmación con referencia es C salvo indicación diferente. Los ejemplos y pruebas son E. Los hallazgos separan hechos de impacto potencial. No se certifica conformidad normativa ni confiabilidad estructural general.

Se inspeccionaron las rutas activas de UI, dominio, motores, secciones, materiales, gráficos, estado, persistencia y documentos; README y docs/modelo_estructural.md y docs/validacion.md; todos los módulos de tests. Se inventarió código histórico, pero no se ejecutaron sus interfaces independientes ni el empaquetado. No se recorrieron todas las combinaciones numéricas continuas ni todo el producto de materiales/espesores: se documentan mediante opciones y algoritmos compartidos. Las copias desconectadas no se confunden con casos de la UI vigente (§9).

## 2. Arquitectura real

### 2.1 Tecnologías y entradas

Requisitos declarados: PySide6≥6.6, Matplotlib≥3.8, NumPy≥1.26, ReportLab≥4.0, python-docx≥1.1; pytest≥8 y PyInstaller≥6 para desarrollo (requirements.txt:1-6; requirements-dev.txt:1-7). Sin versiones fijadas ni lockfile versionado.

Entorno ejecutado: Python **3.11.9**, PySide6 **6.11.0**, Matplotlib **3.10.8**, NumPy **2.4.4**, pytest **9.0.3**, python-docx **1.2.0**, ReportLab **4.4.10**.

semi_beam/__init__.py:6-11 añade src/semi_beam a la búsqueda del paquete. semi_beam/__main__.py:3 y src/semi_beam/__main__.py:3 importan main de la ventana vigente. scripts/run_app.py:6-26 antepone src, configura logging y llama al mismo main. calculeitor.spec toma ese script para empaquetado. No se ejecutó PyInstaller.

### 2.2 Responsabilidades y acoplamiento

Rutas de la siguiente tabla relativas a **src/semi_beam/**:

| Módulo / símbolo | Responsabilidad |
|---|---|
| ui/main_window.py:346, UnitTab | Configuración de unidades, entradas, tabla común, estado y proveedores de solicitaciones. |
| ui/main_window.py:1321, FBDApp | Pestañas, canvas, selección de solver, búsqueda de tándem real y exportación. |
| ui/main_window.py:298, SessionCache | Viga, listas resueltas, notas, par de apoyos de flecha y encabezado en sesión. |
| ui/reactions_tab.py:190, SemiTrailerReactionsTab | Apoyos fijos, cargas, límites y búsqueda por QThread. |
| domain/{beam,loads,supports,unknowns,cases,results}.py | Dataclasses: BeamCase, EquilibriumResult y FBDData; sin validación integral de estudio. |
| domain/labels.py:6-74 | Convenciones por etiqueta. |
| engine/equilibrium.py:76 | q faltante y posición de tándem con reacciones impuestas. |
| engine/reactions.py:185,220 | Reacciones de dos apoyos y redundante de tres. |
| engine/optimizer_loads.py:197 | Búsqueda local por coordenadas. |
| engine/constraints.py:6,21 | Intervalos de distribuidas y no solapamiento. |
| engine/normalize.py:15; diagrams.py:14,183 | Signos, evaluadores V/M y muestreo. |
| engine/deflection.py:69,101 | Integración, precurvatura y criterio de flecha. |
| sections/i_section.py:15,96,119 | ISection, SectionRect, CompositeSection y propiedades. |
| sections/flex_check.py:57 | Verificación base y redondeos; decisión final por componente en panel. |
| ui/section_check_panel.py:986,1279,2053,2324 | Geometría compuesta, materiales, flexión, corte e I(x). Contiene reglas de negocio. |
| materials/material_db.py:56; data/materials_kgcm2.txt | Resistencias, metadatos de materiales y conversión MPa antigua. |
| view/renderer_fbd.py; renderer_vm.py:168,202,239 | Esquema, V/M y flecha. Hover y label_placement son presentación. |
| services/study_storage.py:8-30 | JSON .sbeam versión1. |
| services/memoria_calculo_docx.py:1069 | Documento nuevo con resumen, fórmulas, figuras y verificación. |
| services/memoria_calculo_pdf.py:58 | API PDF histórica sin botón conectado en UI vigente. |
| ui/number_parsing.py:6; numeric_delegate.py | Normalización y editores numéricos. |
| services/branding.py; logging_setup.py; docx_spanish.py | Recursos, logs y localización de DOCX. |

**Separación efectiva:** motores independientes de Qt, pero la elección de casos, búsqueda real, construcción de compuesta y verificación por componente dependen de widgets. No existe un servicio único que reciba un estudio completo y devuelva resultado inmutable. Celdas y controles son fuente de estado. CaseState existe sin importación en ruta vigente.

Acoplamientos relevantes: capacidades y reacciones comparten campos según modo; sección recibe M formateado como texto; flecha depende de I(x), reacciones de tres apoyos no; exportar duplica parte de la resolución; diagnóstico de equilibrio y extremos se duplican entre ambas UIs. Cambios de material actualizan resistencia sin redibujar canvas; geometría de sección permite refrescar flecha parcialmente; cargas invalidan solución/canvas (main_window.py:1430-1454,1635-1675,2273-2324). Tests de invalidación cubren parte de esa separación.

~~~mermaid
flowchart LR
    Entry["__main__ / run_app"] --> App["FBDApp"]
    App --> Unit["UnitTab: tres unidades"]
    App --> React["ReactionsTab"]
    Unit --> Domain["BeamCase y cargas"]
    Domain --> Eq["equilibrium"]
    Unit --> Search["Búsqueda real en UI"]
    Search --> R["reactions 2/3"]
    React --> R
    React --> Opt["optimizer_loads"]
    Opt --> R
    Eq --> VM["normalize + diagrams"]
    R --> VM
    VM --> View["FBD / V / M"]
    VM --> Panel["SectionCheckPanel"]
    Mat["MaterialDB"] --> Panel
    Panel --> Geo["Secciones"]
    Geo --> Def["deflection"]
    VM --> Def
    App --> Store["study_storage"]
    App --> Doc["DOCX"]
    Panel --> Doc
~~~

En JSON, edges.graph=dependencies son importaciones estáticas; edges.graph=execution son conexiones del procedimiento. Una dependencia no prueba orden temporal ni accesibilidad desde UI.

## 3. Inventario completo de casos vigentes

### 3.1 Unidades y configuraciones

Matriz extraída de controles reales Qt offscreen **E**, contrastada con main_window.py:616-729,920-1020. Valores en kg rotulados por UI, usados como kgf. Son **defaults al seleccionar configuración**, editables; en reales son capacidades.

| Unidad / subtipo | Configuración visible | Rp1 | Rd | Rt | Offset UI / motor (mm) | Levante (kgf) |
|---|---|---:|---:|---:|---|---|
| Acoplado | 2 ejes — 9200 / 9200 | 9200 | — | 9200 | — / — | Levantar primer eje: 1200 |
| Acoplado | 3 ejes — 9200 / 15800 | 9200 | — | 15800 | — / — | Levantar primer eje: 1200 |
| Acoplado | 4 ejes conv — 15800 / 15800 | 15800 | — | 15800 | — / — | No disponible |
| Acoplado | 4 ejes neum — 16700 / 16700 | 16700 | — | 16700 | — / — | No disponible |
| Semirremolque / Escalado | 2 ejes — Rt 15800 | 15000 | — | 15800 | — / — | Levantar primer eje: 1200 |
| Semirremolque / Escalado | 3 ejes conv — Rt 22200 | 15000 | — | 22200 | — / — | Levantar primer eje: 1200 |
| Semirremolque / Escalado | 3 ejes neum — Rt 23475 | 15000 | — | 23475 | — / — | Levantar primer eje: 1200 |
| Semirremolque / Escalado | 1 + 2 ejes — Rd 9200 (offset 3075) + Rt 15800 | 15000 | 9200 | 15800 | 3075 / 3700 | Levantar direccional: 1300 |
| Semirremolque / Escalado | 1 + 1 + 1 ejes — Rd 9200 (offset 2450) + Rt 18800 | 15000 | 9200 | 18800 | 2450 / 3675 | Levantar direccional: 1300 |
| Semirremolque / Escalado | 1 + 3 ejes — Rd 9200 (offset 3700) + Rt 22200 | 15000 | 9200 | 22200 | 3700 / 4950 | Levantar direccional: 1300 |
| Semirremolque / Estándar | 1 eje — Rt 9400 | 9000 | — | 9400 | — / — | No disponible |
| Semirremolque / Estándar | 2 ejes — Rt 15800 | 9000 | — | 15800 | — / — | Levantar primer eje: 1200 |
| Semirremolque / Estándar | 3 ejes conv — Rt 22200 | 9000 | — | 22200 | — / — | Levantar primer eje: 1200 |
| Semirremolque / Estándar | 3 ejes neum — Rt 23475 | 9000 | — | 23475 | — / — | Levantar primer eje: 1200 |
| Semirremolque / Estándar | 1 + 2 ejes — Rd 9200 (offset 3075) + Rt 15800 | 9000 | 9200 | 15800 | 3075 / 3700 | Levantar direccional: 1300 |
| Semirremolque / Estándar | 1 + 1 + 1 ejes — Rd 9200 (offset 2450) + Rt 18800 | 9000 | 9200 | 18800 | 2450 / 3675 | Levantar direccional: 1300 |
| Bitren | 3 ejes — Rt 22200 | 14500 | — | 22200 | — / — | Levantar primer eje: 1200 |

En Bitren, Rp2 es un campo adicional inicialmente vacío; no se deduce de los valores de la tabla. Los IDs exactos y las 62 combinaciones están en configurations y cases del JSON.

Las 17 configuraciones admiten ambos modos: Carga distribuida equivalente (inicial) y Cargas reales. Se cruzan con levante apagado/encendido solo donde está habilitado: **62 combinaciones**, enumeradas individualmente en JSON. Acoplado4 ejes y Semirremolque Estándar1 eje no admiten levante. Direccional solo en Semirremolque1+2,1+1+1,1+3; este último solo Escalado. Bitren tiene una sola configuración sin direccional.

El arranque no es un estudio completo: se limpian campos, aplican defaults y luego el constructor pone x_front_or_kp y R_front_or_kp en0 (main_window.py:574-577). Diferenciar estado inicial de defaults al volver a seleccionar configuración. Lc queda sin completar; cargas sin filas; ocho estaciones de sección con x/altura vacías.

Para1+1+1, código asigna literalmente Rd9200 y Rt18800. La explicación README 3×10500−1300−2200=28000 es justificación documental de defaults; no una resta ejecutada ni tres apoyos de ejes individuales. El modelo conserva un apoyo Rd y un grupo Rt.

### 3.2 Cálculo y verificación

No tiene selector equivalente/reales ni unidad. Ofrece **seis combinaciones**: dos o tres apoyos × cálculo directo al editar / Buscar (cumplir límites) / Buscar mejor margen. Directo llama solve_reactions_2support o solve_reactions_3support; búsqueda llama search_configuration.

Defaults: L13600, xA=xk1500, xB=xt10500 mm. Límites RA9000,RB15800,Rk15000,Rd9200,Rt22200. Offset3075..4000, default3075, **medido desde centro de tándem**; no sumar corrección de segundo eje. Geometría0..1e7 con un decimal, L mínimo1; offset cero decimales.

Al activar tres apoyos: xt_min=min(max(xk+offset+500,0),max(0,L−500)); xt_max=max(xt_min,L−500). Con defaults: [5075,13100]; prevalece sobre el5200 inicial del constructor. Se exige xk<xd<xt, xd=xt−offset, coordenadas no negativas y xt dentro del rango editable. En2 apoyos xA<xB. Se admiten apoyos>L (reactions_tab.py:228-248,601-648,824-851). No hay q automática ni levante en esta pestaña.

### 3.3 Tipos de carga y combinaciones

| Visible / origen | Datos | Objeto y transformación |
|---|---|---|
| Puntual | Magnitud y posición | PointForce(Pn,x,P), descendente si P>0. |
| Distribuida | Magnitud **total**, centro, longitud | DistUniform(qn,centro−longitud/2,longitud,total/longitud). |
| Momento | Magnitud y posición | PointMoment(Mn,x,M), kgf·mm, CCW+ declarado. |
| q automática | Solo equivalente | Faltante uniforme en[0,Lc]; no una fila de usuario. |
| Levante | Checkbox por configuración | Puntual automática1200 o1300. |
| Rp2 | Campos Bitren | Descendente conocida en Lc+relativo. |

Mezcla y cantidad de filas sin límite explícito; tabla vacía válida. Magnitudes con signo y cero admitidas. No hay plantillas de mercancía, distribuciones triangulares, cargas móviles ni combinaciones normativas.

Delegados: magnitud±1e18, posición±1e12, longitud0..1e12; parser exige magnitud/posición, posición/centro≥0, longitud distribuida>0. Longitud solo editable para distribuida. Posiciones>L permitidas. Distribuidas manuales no pueden superponerse; tocar extremos sí. Puntuales/momentos pueden coincidir con ellas. La q automática no entra en ese test y puede cubrirlas.

Centro≥0 no asegura inicio≥0: centro0,longitud100 se admite como[-50,50], comprobado E. Fuentes: main_window.py:1023-1074; reactions_tab.py:746-810; constraints.py:6-38.

### 3.4 Sección: opciones ortogonales compartidas

| Opción | Valores/defaults | Restricción o participación |
|---|---|---|
| Dos doble T | Alas127 mm; centros transversales±452,5 mm | Siempre presentes; cantidad fija2. |
| Espesor alas | 5/16,3/8,7/16,1/2,5/8,3/4 in; ambas1/2 | Global; conversión25,4. |
| h_viga | Altura **libre de alma**; >0, editor hasta5000 mm | Por fila, inicialmente vacía; no H total. |
| Espesor alma | 3/16,1/4,5/16,3/8,7/16,1/2,5/8 in;1/4 | Por fila. |
| Doble alma | Apagada; distancia d a cara interna | Por fila, d≥0, d+tw≤63,5. Sustituye una por dos almas. |
| Bastidor | Apagado; dos C; h170 editable130..170; t4,7625, alas45 | Siempre estructural cuando activo; SAE1010; X±1250. |
| Refuerzo bastidor | Apagado;3/16,1/4,5/16,3/8 in;1/4 | Requiere bastidor; X±1210; altura neta hC−2tC. Se conserva selección si se desactiva bastidor, sin aporte. |
| Piso | Apagado; ancho2430, rango0,01..100000; t3 default;2,3,4,3,175,4,7625 mm | Global, estructural, sobre ala superior. |
| Chapón | Apagado; ancho1050 fijo; largo2000 default hasta100000; t6,35,7,9375,9,525 | SAE1010; bajo ala inferior; solo0≤x≤largo; activo exige largo positivo. |
| Material | Alas/piso F36; alma F24 | Global por componente; bastidor/refuerzo/chapón SAE1010 fijo. |
| FS mínimo |2,9;1..100,2 decimales | Criterio de flexión; corte en memoria compara con1. |
| M por fila | No editable, diagrama/10 | kgf·cm, texto con2 decimales. |
| Flecha | Siempre habilitada, E21000, camber30 | Sin selector visible de esos parámetros; requiere I válido. |

Ocho estaciones. Sus posiciones admiten signo y estar fuera del dominio. Las opciones son combinables con las dependencias indicadas; no otro perfil seleccionable. El control oculto “Bastidor lateral estructural” se fuerza true. Los X anteriores son **transversales**, distintos de x longitudinal. Fuentes: section_check_panel.py:47-75,140-171,200-470,794-847,1173-1326.

Materiales válidos actuales (kgf/cm²): F24=2396,333; F36=3619,993; SAE1010=1835,489; STR700MC/STR700PLATE=7138,013; STR900MC=9177,446; HDOX400=10197,162; HDOX450=12746,453; HDOX500=14276,027; MLC380=3874,922; MLC420=4282,808; MLC500=5098,581. Los cuatro combos ofrecen esos12 IDs. DOMEX_PLACEHOLDER se omite por resistencia ausente. No se filtra por espesor ni se usan rm o sigma_g1_40/50/60. La base distingue nominal/típico/garantizado, pero cálculo usa el valor directamente. No se verificaron esos datos contra fuentes externas (material_db.py:56-173; section_check_panel.py:639-681).

~~~mermaid
flowchart TD
    Start["Pestaña"] --> U["Acoplado / Semi / Bitren"]
    Start --> R["Cálculo y verificación"]
    U --> Config["17 configuraciones"]
    Config --> Mode{"Modo"}
    Mode --> E["Equivalente: q y xt"]
    Mode --> Real["Reales: buscar xt"]
    E --> Lift{"Levante"}
    Lift -->|no| Given["Reacciones impuestas"]
    Lift -->|sí| Two["Recalcular2 apoyos"]
    Real --> Dir{"Direccional sin levante"}
    Dir -->|sí| Three["3 apoyos"]
    Dir -->|no| Two
    R --> Fixed["2 o3 apoyos fijos"]
    Fixed --> Direct["Cálculo directo"]
    Fixed --> Opt["Buscar límites / margen"]
    Given --> Common["V/M, sección, flecha, documentos"]
    Two --> Common
    Three --> Common
    Direct --> Common
    Opt --> Common
~~~

## 4. Ecuaciones de cargas y equilibrio

### 4.1 Unidades, referencias y signos

Las fuerzas numéricas son **kgf**, aunque la UI diga kg/Kg; no se encontró multiplicación por g en rutas activas. No introducir N esperando conversión. Coincide con docs/modelo_estructural.md:23-39. Longitud interna mm; x=0 inicio carrozable; Rp2 en Lc+relativo. El dominio dibujado no redefine origen.

Up+: Rp1,RA,RB,Rk,Rt,Rd. Down+: P,Pn,q,Rp2 y etiquetas desconocidas. Momentos conservan valor CCW+ declarado. normalize_inputs mantiene posiciones/tramos conocidos fuera de[0,L], omite distribuidas no positivas y no convierte P exterior a momento de borde (labels.py:6-19,54-74; normalize.py:15-85).

\[
M_{\mathrm{kgf\,cm}}=M_{\mathrm{kgf\,mm}}/10,\quad I_{\mathrm{cm^4}}=I_{\mathrm{mm^4}}/10^4,\quad
W_{\mathrm{cm^3}}=W_{\mathrm{mm^3}}/10^3,\quad t_{\mathrm{mm}}=25.4t_{\mathrm{in}}.
\]

Materiales antiguos con MPa: multiplicar por10,197162129779 (material_db.py:8,129-142); el archivo actual ya tiene kg/cm².

### 4.2 Equivalente: reacciones impuestas → q y xt

Las incógnitas son q y xt, **no las magnitudes de reacción**. Cada grupo añade una fuerza conocida; esto no es un análisis hiperestático por rigidez.

Para acciones conocidas, \(F_i\) fuerza interna up+, \(x_i\) posición, \(w_j\) intensidad interna, \(a_j,b_j\) extremos y \(C_k\) momento puntual:

\[
F=\sum_iF_i+\sum_jw_j(b_j-a_j),\qquad
S=\sum_iF_ix_i+\sum_jw_j(b_j-a_j)(a_j+b_j)/2+\sum_kC_k.
\]

No se recortan distribuidas conocidas. Añadir perno y Rp2 a F,S produce \(F_K,S_K\). Sean \(F_t,F_d\) reacciones conocidas de tándem/direccional; \(o\) offset interno; \(x_d=x_t-o\); sin direccional \(F_d=o=0\).

Tramo q solicitado se recorta a[0,L]; en UI es[0,Lc]. Sea \(\ell_q=b_q-a_q\), centro \(x_q=(a_q+b_q)/2\):

\[
q=\frac{F_K+F_t+F_d}{\ell_q},\quad
x_t=-\frac{S_K-F_do-q\ell_qx_q}{F_t+F_d},\quad x_d=x_t-o.
\]
\[
r_F=F_K+F_t+F_d-q\ell_q,\qquad
r_M=S_K+F_tx_t+F_d(x_t-o)-q\ell_qx_q.
\]

Error si tramo vacío o \(|F_t+F_d|<10^{-9}\). Límites opcionales TandemSupport solo generan notas, tolerancia1e−6; UI no los llena. No rechaza q negativa ni xt exterior/negativo en esta rutina. Devuelve listas completas: manuales+reacciones+q. Fuente: equilibrium.py:26-73,76-197.

Acoplado usa etiqueta interna Rp1 para delantero. Bitren Rp2 entra descendente en FK,SK. Largo posterior para viga dibujada/flecha: \(L_b=x_t+2070\); q sigue en[0,Lc]. No se calcula la segunda unidad ni Rp2 desde ella (main_window.py:2466-2506).

~~~mermaid
flowchart LR
    Inputs["Reacciones impuestas y cargas"] --> Sum["Sumar F_K y S_K"]
    Sum --> Q["q faltante por equilibrio vertical"]
    Q --> X["xt por equilibrio de momentos"]
    X --> Lift{"Levante activo"}
    Lift -->|no| Done["Conservar reacciones impuestas"]
    Lift -->|sí| Recalc["Añadir carga y recalcular dos reacciones"]
    Recalc --> Out["q y xt permanecen"]
    Done --> VM["V/M"]
    Out --> VM
~~~

### 4.3 Apoyos fijos: dos y tres

Para dos apoyos, F,S incluyen cargas externas, no reacciones:

\[
R_B=(Fx_A-S)/(x_B-x_A),\qquad R_A=-F-R_B.
\]

Exige L>0, posiciones≥0, xA<xB y denominador≥1e−9 en módulo. No xB≤L. Reacciones negativas generan nota, no anulación ni pérdida de contacto. Residuos \(R_A+R_B+F\) y \(R_Ax_A+R_Bx_B+S\) (reactions.py:44-109,185-217).

Tres apoyos exige xk<xd<xt. Libera d; resuelve base entre k,t. Sea M0(x) momento de esa base con cargas, m(x) momento por fuerza **+1 hacia arriba en d** y sus reacciones:

\[
\delta=\int M_0m\,dx,\qquad f=\int m^2\,dx,\qquad R_d=-\delta/f.
\]

Recalcula k,t incluyendo Rd como fuerza conocida. Trapecios sobre120 muestras por segmento entre puntos de carga, momentos, límites de distribuidas, apoyos,0,L, incluidos exteriores. Error si |f|<1e−12. **EI constante se cancela**: la función no recibe material ni sección. No modela rigidez de suspensión/neumáticos ni reparto por cantidad de ejes (reactions.py:139-182,220-292).

~~~mermaid
flowchart LR
    L["Cargas y posiciones"] --> Sum["F y S"]
    Sum --> RB["RB=(F*xA-S)/(xB-xA)"]
    RB --> RA["RA=-F-RB"]
~~~

~~~mermaid
flowchart LR
    In["k,d,t"] --> Base["Liberar d; resolver k,t"]
    Base --> M0["M0(x)"]
    Unit["Fuerza +1 en d"] --> m["m(x)"]
    M0 --> Int["Trapz M0*m y m*m"]
    m --> Int
    Int --> Rd["Rd=-delta/f"]
    Rd --> KT["Recalcular k,t"]
~~~

El signo de momentos puntuales en diagramas (§6,F01) también afecta M0 del método de flexibilidad; ΣF/ΣM cerradas no bastan para validar esa rama.

### 4.4 Levante cambia el procedimiento

- Direccional:1300 en xd.
- Semirremolque2 ejes:1200 en xt−625.
- Semirremolque/Bitren3 ejes:1200 en xt−1250.
- Acoplado2/3 ejes:1200 en tren delantero.

Fuentes: main_window.py:621-709. No se deduce peso mediante densidad o sección.

En equivalente: primero resuelve q,xt con todos los grupos; mantiene ambos, añade levante y recalcula **dos reacciones**, delantero y tándem. Rd desaparece de fuerzas aunque x_d_mm permanece como geometría; Rp2 queda carga conocida. “No modifica apoyos” en ayuda no describe esa eliminación (main_window.py:1765-1814).

En reales: levante entra en cada candidato; direccional levantado usa2 apoyos, sin levante usa3. Xt elegido puede cambiar; no hay etapa previa que lo fije (main_window.py:1923-1977).

## 5. Revisión especial de Cargas reales

### 5.1 Independientes y deducidos

Independientes: Lc, perno/delantero, configuración, tabla, capacidades Rp/Rt/Rd, offset y levante; Bitren añade Rp2 y posición relativa. **No hay entrada xt en UnitTab**.

Deducidos: rango/candidatos xt, xd, reacciones por candidato, uso de capacidad, candidato elegido, largo Bitren, VM y verificaciones. Las capacidades no son fuerzas impuestas, pero determinan selección de xt y por ello reacciones finales. No se llama solve_equilibrium en ruta real; la función legacy_unused conserva otra lógica sin invocación productiva (main_window.py:1979-2070,2486-2499).

### 5.2 Barrido y exceso de capacidad

Paso50 mm:
\[
x_{\min}=\max(L_c/2,x_k+50,x_k+o+50\ \text{si direccional}),\qquad
x_{\max}=\max(x_{\min},L_c+3000).
\]

Incluye extremo superior fuera de grilla; candidatos redondeados8 decimales; sin refinamiento. No restringe por Rp2 ni límite estructural de chasis. Omite excepciones de candidatos; si ninguno evaluable, error. Aun levantando direccional, el rango reserva espacio para xd.

Para reacciones y capacidades \(C_i>0\):
\[
u_i=100|R_i|/C_i,\qquad u_{\max}=\max_i u_i.
\]

Excluye Rp2 del objetivo; ignora límites≤0/no disponibles. Validación general aún requiere campos. Admisible si no excede100+1e−9%. Prefiere candidatos admisibles; sin ellos usa todos. Minimiza u_max, empate por distancia al centro del rango, luego primer recorrido creciente. No exige R≥0.

**Exceso:** no reduce cargas ni bloquea resultado o verificación; muestra mejor no admisible y porcentaje rojo. La pantalla marca >100 sin tolerancia1e−9; límite≤0 queda no definido (main_window.py:1878-2123). Ejemplos con mismas cargas y capacidades diferentes confirman selección diferente (§10).

### 5.3 Tara, carga útil, peso propio y reparto

No hay campos semánticos separados para carga útil, tara, peso de chasis o conjunto de ejes. Solo tipo/magnitud/posición/longitud. La geometría de sección no genera peso gravitacional: activar piso/chapón/bastidor modifica I/resistencia/flecha, no acciones. Defaults son constantes de configuración, no rutina de tara. Solo el levante añade automáticamente1200/1300; Rp2 es otra acción conocida.

No se identifican objetos físicos. Si una fila incluye tara total y otra repite parte de ella, se suman ambas; igual si una fila incluye Rp2 o levante y también se activan sus controles. No solapar distribuidas no evita duplicación física con puntuales. Es un riesgo de representación, no afirmación de duplicación en un estudio concreto. Evidencia: constructores en main_window.py:1023-1074,1923-1977; section_check_panel.py:1279-1326.

**No hay q equivalente automática**. El escalar q_user_kg_per_mm=0 es compatibilidad del resultado, sin añadir DistUniform(q). La distribuida manual sí es total/longitud sobre su tramo. Una tara manual uniforme no se infiere automáticamente.

Equilibrio/VM son del **sistema longitudinal total**; no se divide carga por2 en tabla. Sección simple usa I_total=2I_viga; compuesta contiene ambas vigas y multiplicador1. Para dos vigas idénticas esto equivale M_total/2 sobre cada I_viga, sin segunda división. No modela reparto transversal desigual.

| Aspecto | Equivalente | Reales | Cálculo y verificación |
|---|---|---|---|
| Rp/Rt/Rd | Reacciones impuestas | Capacidades para elegir xt | Límites de comprobación/búsqueda |
| xt | De ΣM | Grilla50 mm | Entrada; búsqueda opcional si3 apoyos |
| q automática | Sí, puede ser negativa | No | No |
| Levante | Posterior, mantiene q/xt | Dentro de búsqueda, puede mover xt | Ausente |
| Direccional | Fuerza impuesta | Flexibilidad sin levante | Flexibilidad en3 apoyos |
| Rp2 | Descendente conocida | Descendente conocida; límite mostrado igual al mismo campo | Representable como fila puntual |
| Tara automática | No separada | No | No |

~~~mermaid
flowchart TD
    UI["Cargas, geometría, capacidades"] --> Range["Rango xt, paso50"]
    Range --> Candidate["xt candidato, xd=xt-offset"]
    Candidate --> Loads["Tabla + Rp2 + levante"]
    Loads --> Branch{"Direccional sin levante"}
    Branch -->|sí| R3["3 apoyos EI constante"]
    Branch -->|no| R2["2 apoyos"]
    R3 --> Usage["Máximo abs(R)/capacidad"]
    R2 --> Usage
    Usage --> More{"Más candidatos"}
    More -->|sí| Candidate
    More -->|no| Choose["Preferir admisibles y menor uso"]
    Choose --> Result["Reacciones y xt; sin q automática"]
~~~

## 6. Diagramas, sección y flecha

### 6.1 Superposición, discontinuidades y extremos

Con H(z)=1 si z≥0 y0 si no, \((z)_+=\max(z,0)\):

\[
V(x)=\sum_iF_iH(x-x_i)+\sum_jw_j\operatorname{clip}(x-a_j,0,b_j-a_j).
\]
\[
M(x)=\sum_iF_i(x-x_i)H(x-x_i)
+\sum_j\frac{w_j}{2}[(x-a_j)_+^2-(x-b_j)_+^2]
+\sum_kC_kH(x-x_k).
\]

Son las ecuaciones **implementadas**, incluido +C. No se sustituyen por ecuaciones corregidas (diagrams.py:39-103). Para fuerzas equilibradas, M al extremo derecho de todas las acciones es −ΣFx+ΣC; como solver impone ΣFx+ΣC=0, resulta **2ΣC**. Reproducido en F01. Si suma de C es0 no se detecta mediante cierre final, aunque puede existir discrepancia local.

V salta por F, M por C; evaluación exacta a derecha. sample usa breakpoints y80 puntos por tramo en plots. Izquierda de salto se aproxima en b−epsilon, epsilon=1e−6 max(1,dominio); aplica salto en b. _jump_at usa np.isclose con atol1e−9 y rtol por defecto: no es tolerancia absoluta pura; no se barrió ese límite.

No hay raíces exactas de V para extremos: notas/memoria muestrean220 por tramo y deduplican a10 mm (main_window.py:1682-1719). Renderer usa80, filtra amplitud menor que max(1% máximo,1), separación menor que max(3% rango,120 mm) (renderer_vm.py:27-162). Etiquetas/notas/valores exactos pueden diferir. Sin extremos locales detectados, resumen DOCX toma máximo0 (main_window.py:3109-3114).

Eje M rotula kg·mm, anotaciones y hover kg·cm. Dominio visual incluye exteriores y margen max(5% intervalo,200 mm); flecha usa[0,Lb]. Hover trabaja sobre curvas muestreadas, no modifica motor.

### 6.2 Geometría, centroide e inercia

Doble T: b127, espesores tb/tt, alma tw×hw; H=tb+hw+tt. Y=0 cara inferior de viga; centroides tb/2, tb+hw/2 y tb+hw+tt/2.

\[
A_i=b_ih_i,\quad
\bar y=\frac{\sum A_i y_i}{\sum A_i},\quad
I_x=\sum_i\left(\frac{b_ih_i^3}{12}+A_i(y_i-\bar y)^2\right).
\]

En compuesta se filtran dimensiones no positivas; sin rectángulos válidos vuelve a base. Define ymin/ymax globales, H=ymax−ymin, ybar_mm=bar_y−ymin, ybar_global_mm=bar_y. Chapón puede hacer ymin<0. \(c_b=\bar y-y_{\min}\), \(c_t=y_{\max}-\bar y\); \(W_b=I/c_b,W_t=I/c_t,Wcrit=I/\max(c_b,c_t)\) (i_section.py:32-92,165-205).

Simple duplica I; compuesta ya incluye dos vigas, multiplicador1. No suma AX² transversal a Ix de flexión vertical. Bastidor C: alma total h y alas laterales sin solaparse con su rectángulo; refuerzo neto hC−2tC evita doble contar intersecciones. Piso sobre Hbase; chapón y−t..0 (section_check_panel.py:1185-1326).

Hipótesis: elasticidad lineal, flexión de eje fuerte, piezas solidarias, secciones planas y E compatibles. No calcula uniones, pandeo, torsión, fatiga o distribución transversal desigual. No transforma áreas por material (memoria_calculo_docx.py:385-445).

### 6.3 Flexión, gobernante, admisibles y errores

Agrupa por componente/material: alas, alma, bastidor con refuerzo, piso y chapón. Para cada grupo:

\[
c_i=\max(|y_{\inf,i}-\bar y|,|y_{\sup,i}-\bar y|),\quad
\sigma_i=|M|c_i/I_{total},\quad FS_i=\sigma_{\lim,i}/\max(\sigma_i,10^{-12}).
\]
\[
Wnec_i=|M|/\max(\sigma_{\lim,i},10^{-12}),\quad
Wdisp_i=I_{total}/\max(c_i,10^{-12}),\quad g=\arg\min_iFS_i.
\]

Aquí M en kgf·cm, c en cm, I en cm⁴. Informa Wnec/Wdisp/tensión/FS del **mismo gobernante**. σmax de tabla es su tensión, no necesariamente la mayor de todos los componentes. Compara FSg sin redondear con n_min. Wcrit de claves históricas no obliga a que la celda final sea I/cmax global (section_check_panel.py:872-984,1037-1148,1693-1781).

M **sí** se formatea a2 decimales al llenar celda y se vuelve a parsear (1596-1607,1699-1702). El FS crudo se refiere a esa demanda redondeada. compute_flex_row redondea hacia arriba propiedades/resultados; la decisión por componente evita usar su FS redondeado cuando hay gobernante. No distingue tracción/compresión: usa |M|.

Ramas:
- |M|≤1e−9 kgf·cm: sin demanda, σ0,Wnec0,FS infinito, sin gobernante. Prioriza sobre falta de material/chapón. Geometría doble alma inválida sigue fallando al construir.
- Sin altura válida o M: celdas vacías, no se verifica.
- Material faltante activo con demanda: ERR MAT, sin FS disponible.
- Chapón activo sin largo positivo/finito: ERR CHAPÓN.
- Doble alma inválida: ERR DOBLE ALMA.
- Otra excepción: ERR en fila, continúa con demás.

Los valores sigma_adm se usan directamente; rangos por espesor registrados no condicionan cálculo. Fuentes: flex_check.py:10-15,57-163; section_check_panel.py:986-1148,1693-1781.

### 6.4 Corte para memoria

Payload de exportación calcula corte en estaciones; no es columna de tabla principal. Q es primer momento del área por encima de EN, recortando rectángulos, tEN ancho que cruza EN:

\[
\tau=|V|Q/\max(It_{EN},10^{-12}),\quad
\tau_{adm}=\sigma_{\lim,alma}/\sqrt3,\quad
FS_V=\tau_{adm}/\max(\tau,10^{-12}).
\]

Simple: I de dos vigas, Q/t de una, equivalente a V/2 por viga; si EN está en ala usa b, si no tw. Compuesta: Q/t/I globales, suma anchos que cruzan EN, pero resistencia de alma principal aun con materiales diferentes. No recorre toda altura para encontrar máximo real de sección heterogénea.

DOCX compara FS_V≥1, no n_min; no interacción flexión-corte ni veredicto global combinado (section_check_panel.py:1861-2034,2053-2151; memoria_calculo_docx.py:796-812).

### 6.5 I(x), taper y flecha

build_inertia_profile_mm4 toma filas con x,h>0, construye y omite inválidas; última fila válida gana si x duplicado. Ordena estaciones e interpola **geometría**:

\[
s=(x-x_i)/(x_{i+1}-x_i),\quad h(x)=h_i+s(h_{i+1}-h_i),\quad
t_w(x)=t_{w,i}+s(t_{w,i+1}-t_{w,i}).
\]

Fuera de tabla usa extremo cercano. Doble alma escalonada en[xi,xi+1); d interpola solo entre ambas activas; chapón tiene intervalo independiente inclusivo[0,largo]. Reconstruye rectángulos y calcula I; **no interpola I**. Una fila inválida omitida puede dejar perfil utilizable pese a errores en tabla (section_check_panel.py:2324-2389).

UI:600 puntos uniformes[0,Lb], M evaluado allí, E21000 kgf/mm²; no inserta necesariamente apoyos/estaciones/bordes de chapón. API acepta I escalar o array positivo, x estrictamente creciente, E>0.

\[
\kappa_i=M_i/(EI_i),\quad
\theta_i^0=\sum_{j<i}(\kappa_j+\kappa_{j+1})\Delta x_j/2,\quad
v_i^0=\sum_{j<i}(\theta_j^0+\theta_{j+1}^0)\Delta x_j/2.
\]
\[
s=\frac{v^0(x_b)-v^0(x_a)}{x_b-x_a},\quad
v_{carga}=v^0-v^0(x_a)-s(x-x_a),\quad\theta=\theta^0-s.
\]

v0 en apoyos mediante np.interp, que devuelve extremos fuera de malla. Solo impone dos ceros. En unidades par=min/max de perno,xt,xd y **Rp2**, aunque este es carga descendente; en Reacciones A/B o k/t. Tres apoyos con I variable no actualiza redundante para esa rigidez (F03).

Con c0=30, L=último x−primer x:
\[
v_{pre}=c_0\sin(\pi(x-x_0)/L),\quad v_{total}=v_{pre}+v_{carga},
\]
\[
v_{\min}=\min_{\mathrm{malla}}v_{total},\quad u=c_0-v_{\min},\quad
OK=(v_{\min}\ge-c_0)\land(u\le2c_0+10^{-9}).
\]

Admisible60 mm, límite−30; no regla L/n ni flecha incremental sin camber. Seno sobre toda viga aun con apoyos interiores; giro devuelto no suma derivada de precurvatura (deflection.py:25-139; main_window.py:2125-2158,2508-2520; reactions_tab.py:436-446).

~~~mermaid
flowchart LR
    Rows["Estaciones y opciones"] --> G["Interpolar geometría"]
    G --> Rect["Reconstruir rectángulos"]
    Rect --> I["I(x)"]
    M["M(x)"] --> K["M/(E I)"]
    I --> K
    K --> Int["Dos integraciones"]
    Int --> Base["Restar recta de2 apoyos"]
    Base --> Pre["Sumar seno +30"]
    Pre --> Check["Mínimo de malla y límite -30"]
~~~

## 7. Búsqueda independiente de Reacciones

Magnitudes/longitudes constantes. Se mueven todas las posiciones puntuales/momentos en[0,L], inicios distribuidos en[0,max(0,L−longitud)]; si3 apoyos también xt/offset en rangos. No checkbox para fijar carga individual. Movimiento distribuido usa inicio y al retornar a UI reconvierte a centro.

\[
m_i=(C_i-R_i)/C_i,\quad m=\min m_i,\quad factible\iff \forall i:m_i\ge0.
\]

C≤0 da infinito. Aquí **no usa abs(R)**; una reacción negativa puede mejorar margen. Se confirmó ejemplo factible con Rt negativa.

Búsqueda local por coordenadas: pasos50 y10 mm, hasta3 pasadas cada uno; por variable explora intervalo completo, conserva mejor y pasa a siguiente. Termina sin mejora. Cumplir límites prioriza factibilidad y luego margen; Mejor margen compara margen directamente. No óptimo global ni certificado de inexistencia. Errores candidatos se omiten; cancelación se consulta entre variables, no cada candidato. F15 documenta riesgo adicional del retorno no factible.

UI usa QThread, progreso y aplicación de resultado a controles; es distinto del barrido real síncrono en FBDApp (optimizer_loads.py:54-75,98-180,197-297; reactions_tab.py:162-187,1111-1209).

~~~mermaid
flowchart TD
    UI["Reacciones: botón Buscar"] --> Thread["OptimizerConfig y QThread"]
    Thread --> Step["Paso 50; después 10 mm"]
    Step --> Var["Elegir variable de posición"]
    Var --> Sweep["Barrer rango; resolver reacciones"]
    Sweep --> Score["Factibilidad y margen mínimo"]
    Score --> Keep["Conservar mejor candidato local"]
    Keep --> More{"Otra variable o pasada"}
    More -->|sí| Var
    More -->|no| Next{"Queda paso fino"}
    Next -->|sí| Step
    Next -->|no| Apply["Aplicar solución a controles"]
    Apply --> Calc["Recalcular y presentar"]
~~~

## 8. Datos, presentación y archivos

~~~mermaid
flowchart LR
    In["Controles y filas"] --> Valid["Validación"]
    Valid --> Convert["Cargas tipadas y unidades"]
    Convert --> Solve["Solver del modo"]
    Solve --> Cache["Listas resueltas y cache"]
    Cache --> VM["V/M"]
    VM --> Plot["Canvas y notas"]
    VM --> Section["M/10 y V por estación"]
    Section --> Check["Flexión, corte, flecha"]
    Plot --> Snap["Capturas"]
    Check --> Payload["verification"]
    Snap --> Doc["DOCX"]
    Payload --> Doc
    In --> Save["JSON sbeam"]
    Save --> Restore["Restaurar controles, invalidar cache"]
    Restore --> Valid
~~~

UnitTab valida requeridos y hasta12 errores visibles; Resolver aborta ante errores. Pero parse_inputs convierte errores de filas en notas; vista de entradas grafica subconjunto válido **sin equilibrio**. Esa vista también puede alimentar proveedores de sección. La existencia de curva/tensiones no prueba resolución: la nota distingue Vista entradas (sin motor) (main_window.py:764-801,1076-1085,2403-2446).

SessionCache no es un snapshot completo de entrada ni hash de estudio. Widget conserva vista inputs/solved y diagrama; cambios invalidan vía timers. Vista solved sin cache se resuelve en replot. Al cargar, tab activo se actualiza; otros se reconstruyen al activarlos (2384-2401).

**.sbeam:** JSON UTF-8 versión1, timestamp, tab activo, cuatro estados; textos de motor/cargas, configuración, modo, levante y sección. No arrays resueltos. Guarda además tablas legacy separadas; al importar prioriza loads, si existe. Sin load_mode usa equivalente; sin levante false. Distribuida legacy x0,L,q migra a centro,total,L con formateo: no promete precisión arbitraria idéntica. Importación descarta cache/diagrama. study_storage valida dict y versión no futura, no esquema profundo ni escritura atómica (study_storage.py:8-30; main_window.py:1157-1315,1548-1606).

Encabezado de UnitTab vive en SessionCache y no figura en export_state; ReactionsTab sí guarda memoria_header. No se exportaron datos del usuario en auditoría (main_window.py:3317-3323; reactions_tab.py:485-577).

**JPG/hover:** snapshots del canvas y tabla; hover se oculta para exportación. Zoom y posición de etiquetas no cambian acciones. No se evaluó impresora ni escala física del esquema.

**DOCX:** revalida y recalcula mismo modo, crea diag nuevo para cifras/proveedores, pero captura self.ax_* existentes; flecha toma apoyos de cache. Por ello puede mezclar cifras nuevas e imágenes previas si no se resolvió antes (I,F06). Reacciones tiene constructor separado de MemoriaCaso/Resultados.

Servicio usa Document() nuevo; template_path es compatibilidad, no carga plantilla externa. Incluye resumen, acciones, figuras, teoría, tarjetas, corte/flecha y tablas. Imágenes stab_long/lat son esquemas; no hay solver adicional de estabilidad conectado. Flexión por tarjeta usa gobernante crudo; errores/sin demanda explícitos (memoria_calculo_docx.py:317-365,385-445,750-812,1069-1127).

Discrepancias: resumen imprime q=0 como resuelta en reales; pesos de ejes provienen de controles de capacidad; máximo depende de muestreo; capturas no necesariamente del recálculo. No existe importador DOCX a estudio.

## 9. APIs internas, duplicación y legado

- sections/check.py:28-90: check_sections, n_beams2, sigma3600, Wn=|M|/sigma, n=Wd/Wn, ceiling2. Test propio; no invocado por panel vigente.
- flex_check.py:57-163: API con sigma única o superior/inferior, número de vigas y precisión; no todas accesibles en UI. Panel decide por componentes.
- UnknownUniformLoad admite tramo distinto y TandemSupport límites; UI equivalente fija[0,Lc], sin límites.
- deflection API admite E/I/camber arbitrarios; UI fija E/camber.
- memoria_calculo_pdf.py:58-266: ReportLab, interfaz histórica; sin botón conectado y sin paridad afirmada con DOCX actual.
- Métodos legacy_unused y export_plots_jpg_1200_legacy no invocados por ruta activa.
- ui/main_window copy.py: ventana histórica, tablas separadas, sin selector reales vigente; no importada por entradas oficiales (:567-636).
- ui/section_check_panel-2.py: desconectado, F36=3600/F24=2400, opciones acotadas, FS≥2,9, demanda0 produce FS0 frente a infinito actual (:310,376-432).
- legacy/fbd_desktop.py y scripts/legacy_fbd_desktop.py: aplicación FBD independiente en cm/kg·cm. Convierte P exterior en momento de borde C=(x−xborde)F, recorta otras acciones y distribuidas a[0,L] (:200-295). No se lanzó; no es caso seleccionable del programa vigente.
- scripts/solve_equilibrium_demo.py reproducido numéricamente; smoke ejecutado. Scripts de release/branding/empaquetado no ejecutados.
- ui/case_state.py sin referencias activas; io/__init__.py sin implementación de persistencia.

JSON inventaría **78 archivos Python versionados** e imports internos resolubles. Import desde copia/test no convierte una función en accesible por UI.

## 10. Ejemplos numéricos reproducibles

**33 ejemplos E**, entradas/salidas completas en JSON, más 62 recorridos configuracionales. Se llamaron widgets, validadores y funciones de UI/motor offscreen; no se simuló mouse/diálogos completos por caso.

### 10.1 Equilibrio

| ID/procedencia | Entradas | Intermedios/resultados |
|---|---|---|
| ex_point, adaptación test2 apoyos | L1000,A0,B1000,P100@400 | F=−100, S=−40000; RA=60, RB=40; M(500)=20000; V/M finales=0; residuos=0. |
| ex_uniform, test2 apoyos | L1000,A0,B1000,q0,1 en[0,1000] | F=−100, S=−50000; RA=RB=50; M(500)=12500; cierre=0. |
| ex_moment, adaptación test | A0,B1000,C20000@500 | F=0, S=20000; RA=20, RB=−20; residuos=0; M(500)=30000, M(1000)=40000. F01. |
| ex_three, test_reactions_3support.py:5 | L1200,k0,d600,t1200,q0,1 | Rk22,500781223,Rd74,998437554,Rt22,500781223; M(600)=−4499,531266; residuos0. |
| ex_beyond | L1000,A0,B1200,P100@600 | RA=RB50; B>L aceptado; residuos0. |
| ex_equivalent, demo | L12000,P2000@2000,Rp3500@1500,Rt5000,Rd800,o3075 | FK1500,SK1250000; q0,608333333; xt7760,344828,xd4685,344828; rF9,09e−13,rM0. |
| ex_negative_equivalent | L1000,Rp100@0,Rt100,P300@500 | q−0,1,xt1000,residuos0; q ascendente admitida. |

Momentos anteriores kgf·mm. Tres apoyos difiere de22,5/75/22,5 por trapecios. En equivalente comprobar 1250000−800×3075−q×12000×6000+5800×xt=0. No es aprobación física de cualquier configuración.

### 10.2 Levante y búsquedas

- ex_lift_acoplado: L10000, delantero1000,Rp=Rt9200, sin manuales. Base q1,84,xt9000. Levante1200@1000: Rp10400,Rt9200, misma q/xt.
- ex_lift_directional: L12000,P5000@2500,perno1500/Rp15000,Rt18800,Rd9200,o3675. Base q3,166666667,xt8993,214286,xd5318,214286. Levante1300@xd: Rp20149,659215,Rt24150,340785; Rd ausente. Fuerzas44300=5000+1300+38000; rM2,98e−8.
- ex_bitren_lift: L10000,Rp14500@1500,Rt22200,Rp2=13200@11000,P3000@4000. Base q2,05,xt10718,468468. Levante1200@9468,468468: Rp14662,716834,Rt23237,283166,Rp2 conservado. Ascendentes37900=3000+1200+13200+20500.
- ex_real_search (test_study_storage.py:991): L12000,xk0,P6000@3000+4000@7000; F−10000,S−46000000; capacidades7000/6000. En xt8000: Rp4250,Rt5750. Barrido181 candidatos,147 admisibles; elige xt9950,Rp5376,884422,Rt4623,115578,uso77,051926%. Continuo de igual uso≈9966,67, no refinado.
- ex_real_over: mismas cargas, capacidades1000/1000;0 de181 admisibles, xt9200, reacciones5000/5000,uso500%.
- ex_real_directional_0 y ex_real_directional_1: L12000,xk1000,o3700,distribuida manual total12000 en todo L,capacidades15000/9200/15800. Sin levante: xt9100,xd5400,Rk3086,376789,Rd3297,391354,Rt5616,231857,uso35,841210%. Con levante: xt11000,xd7300,Rp6481,Rt6819,uso43,206667%. Xt cambia.
- ex_optimizer_0 y ex_optimizer_1: L1000,apoyos0/1000,P100 inicialmente100,límites60/60; ambos botones mueven P a500,R50/50,margen1/6.
- ex_optimizer_three: L5000,k0,t5000,o3075,xt permitido4900..5000,P100 inicialmente2500,límites100 cada uno. Mejor margen mueve P a800, Rk51,823462,Rd52,319574,Rt−4,143036,margen0,476804 y factible=True, con nota de reacción negativa.

### 10.3 Secciones y errores

Base: alas127×12,7,alma450×6,35 mm; M total1000000 kgf·cm; F36 alas/F24 alma; accesorios defaults, estación1000,V10000.

| Ejemplo | I total mm⁴ | Eje neutro global mm | Gobernante | FS flexión | τ kgf/cm² |
|---|---:|---:|---|---:|---:|
| ex_section_base |441835181,5213|237,7000|Alma F24|4,705708|190,286794|
| ex_section_frame |499567118,6791|263,5252|Bastidor SAE1010|4,327792|193,726042|
| ex_section_floor |702667416,1601|327,3235|Alma F24|5,351874|186,462645|
| ex_section_plate |691760222,0576|152,4273|Alma F24|5,342681|185,840008|
| ex_section_all |1342890911,6315|264,6954|Chapón SAE1010|9,093905|177,231494|

Base: I_viga220917590,7607,c_alma22,5 cm,σ509,239665,Wnec417,304273,Wdisp1963,711918,cociente4,705708. Q de una viga533,87879 cm³,tEN0,635,τadm1383,523503,FS_corte7,270728. Más área puede reducir FS por cambio de gobernante.

ex_double_web: d20,tw6,35,h450,sin accesorios;8 rectángulos,I538275806,5213. Posición transversal d no suma a Ix; duplicación de almas sí. ex_invalid_double: d60+tw6,35>63,5 produce DoubleWebGeometryError.

ex_taper: estaciones(0,450),(10000,300),tw6,35; I en0/5000/10000=441835181,5213 /298334341,3963 /186373157,5213. Interpolación de I extremos daría314104169,5213 en medio. Tests cubren además chapón/taper, saltos doble alma, d y estaciones duplicadas.

ex_zero_flex: M0 →sin demanda,σ0,Wnec0,FS infinito. ex_invalid_plate: chapón activo,largo0,M1000000 →error contexto,FS null. ex_missing_material retiró F24 **solo de diccionario en memoria** →error material,alma faltante,FS null; archivo material intacto.

### 10.4 Flecha y presentación

ex_deflection adapta test_deflection.py:18:201 puntos[0,1000],M=x(1000−x),E21000,I1e8,apoyos0/1000. v_carga central−0,012400298,total29,987599702; mínimo total0,utilizado30,admisible60,OK. Usa201 puntos del test, no600 UI.

ex_three_variable_I: q0,1,L1200,apoyos0/600/1200; reacciones ya calculadas con EI constante; flecha600 puntos,I1e6→4e6. En apoyo central v_carga−0,000441693 mm. Demuestra ausencia de condición del tercer apoyo para I variable, no tamaño universal del error.

ex_docx_semantics ejecutó _add_case_summary en Document en memoria: q0 y extra peso6000 imprimen “Carga distribuida resuelta q /0 kg/mm” y “Peso1º eje completo /6000 kg”. Asignación desde capacidad UnitTab confirmada por lectura; no se simuló diálogo completo.

ex_parser:1e3→13;1.000,50→1.0005;1e−10 escrito con guion ASCII→110. ex_negative_start: distribuida100,centro0,longitud100 →x0−50,errores[].

### 10.5 Repetir sin crear script en proyecto

~~~powershell
$env:Path = "$PWD\.venv\Scripts;$env:Path"
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTHONIOENCODING = "utf-8"
$env:QT_QPA_PLATFORM = "offscreen"
rtk proxy python -B -c "import json; exec(json.load(open('docs/auditoria_2026-11-16.json', encoding='utf-8'))['reproduction']['python_source'])"
~~~

Guion embebido usa temporales externos, no guarda estudios ni cambia fuentes; imprime AUDIT_JSON con datos. Comparar floats con tolerancia. Infinito de ejemplo se representa por cadena infinity; null es indisponible, no0. No ejecutar automáticamente ese texto desde una futura visualización.

## 11. Validación y cobertura

| Validación | Resultado | Límite |
|---|---|---|
| Git inicial | main/commit indicado; cambios previos descritos | Sin fetch. |
| pytest offscreen | **174 passed in 69.64s**, exit0 | Adaptación de temporales indicada debajo. |
| Smoke del proyecto | **OK**, FBD,V,M,DOCX | Temporal externo eliminado. |
| Inventario Qt |17 configuraciones,62 combinaciones | Controles/habilitación reales. |
| Recorrido de 62 | Sin errores de validación; solver completado | No todas las magnitudes/secciones. |
| Ejemplos |33 con salidas | Funciones y UI offscreen; no interacción manual completa. |
| JSON y conservación | Véase §14 | Referencias, hashes y estado final. |

Recorrido de 62: L12000,xk1500,P1000@3000,distribuida total2000 centro6000 longitud2000,M25000@7000; Bitren Rp2=5000@13000; defaults configuración. Máximo residual vertical≈3,64e−12, momento≈2,98e−8. **No** prueba cierre M con momento puntual (F01), capacidad ni adecuación física.

tests/conftest.py:13-18,32-56 fuerza .pytest_tmp y reemplaza tmp_path/TemporaryDirectory. Para respetar restricciones: pytest.main con --noconftest -p no:cacheprovider -q --basetemp temporal_externo/pytest, bajo rtk proxy python -B -, bytecode desactivado, offscreen y MPLCONFIGDIR externo. No se omitieron tests por nombre; se omitió solo conftest de temporales. No se afirma ejecución literal sin adaptar comando.

Smoke mediante runpy.run_path('scripts/smoke_check.py',run_name='__main__'), tempfile.tempdir/MPLCONFIGDIR en TemporaryDirectory externo. No build/dist. Las dificultades de codificación/quoting se corrigieron en invocaciones, no código; inventario definitivo Estándar se obtuvo con stdin UTF-8.

| Familia | Tests existentes | Vacío/límite |
|---|---|---|
|2 apoyos,puntual,uniforme,momento,exterior|test_reactions_2support.py|Momento prueba reacciones, no cierre M.|
|3 apoyos|test_reactions_3support.py|Dos casos uniformes/simétricos; no EI variable.|
|Reales,búsqueda,capacidades,Bitren|test_study_storage.py:896-1208|Ruta sin q,rango,elección,exceso,Rp2; no contacto unilateral.|
|Equivalente,levante,1+1+1|test_study_storage.py:544-674,1236-1266|No matriz permanente17 configuraciones;62 de auditoría son evidencia documental.|
|Solapamientos/números|test_constraints_overlap.py;test_numeric_input_normalization.py|Comportamiento de normalización no valida intención del usuario.|
|Geometría/taper/componentes|test_composite_section_geometry.py;test_section_check_panel.py;test_study_storage.py|No uniones ni validación general corte heterogéneo.|
|FS crudo,errores,sin demanda|test_flex_check_no_demand.py;test_section_check_panel.py;test_memoria_docx.py|No elimina redondeo previo M.|
|Flecha|test_deflection.py;test_main_canvas_partial_invalidation.py|Arrays/condiciones/actualización; sin benchmark exhaustivo apoyos exteriores.|
|Optimizador Reacciones|Sin tests específicos de search_configuration encontrados|Tres ejemplos auditoría; cancelación/globalidad/F15 pendientes.|
|Persistencia|test_study_storage.py|Roundtrip y legacy; no schema profundo ni versión de motor guardada.|
|DOCX/PDF|test_memoria_docx.py;test_memoria_pdf.py|Contenido/creación; no reproducción integral F06.|
|UI/gráficos|test_main_*,test_resize_performance,test_section_preview_*,test_ui_performance_regressions,test_label_placement,test_diagram_hover|Estado/rendimiento/presentación; no validación física independiente.|

Los nombres de la tabla sin extensión completa corresponden a archivos tests/*.py. El JSON vincula símbolos exactos y líneas. No se midió porcentaje de cobertura ni se instaló coverage. docs/validacion.md reporta174 pruebas y dos benchmarks históricos; no se presentan esos benchmarks como nuevamente ejecutados. El valor taper de docs/modelo_estructural.md:185-188 sí se reprodujo.

## 12. Hallazgos

Severidad indica impacto potencial de interpretación/uso, no probabilidad. Ningún hallazgo corregido. IDs iguales al JSON.

### F01. Momento puntual: equilibrio cerrado y diagrama sin cierre

**Severidad: Alta. Certeza: E: comprobado por ejecución, con contexto confirmado por código.**

Con suma de momentos puntuales C no nula, equilibrio usa +C en ΣM0 y diagrama suma +C H. Con ΣF=0, el extremo derecho de M vale 2ΣC. Ejemplo C=20000: R=(20,-20), residuales0, M(1000)=40000.

**Impacto y condiciones:** Puede afectar tensiones, extremos, flecha y redundante de 3 apoyos; tests verifican reacciones pero no cierre del diagrama.

**Evidencia:** src/semi_beam/engine/reactions.py:185–217 (solve_reactions_2support); src/semi_beam/engine/reactions.py:220–292 (solve_reactions_3support); src/semi_beam/engine/equilibrium.py:76–197 (solve_equilibrium); src/semi_beam/engine/diagrams.py:13–180 (VMDiagram). Ejemplos: ex_moment.

### F02. README describe una ruta real histórica

**Severidad: Media. Certeza: C: confirmado por código.**

README.md:75 niega búsqueda automática; FBDApp._solve_real_loads_equilibrium invoca el barrido activo y no legacy_unused.

**Impacto y condiciones:** Capacidades sí cambian posición elegida y por ello reacciones finales.

**Evidencia:** src/semi_beam/ui/main_window.py:2025–2070 (FBDApp._solve_real_loads_equilibrium); src/semi_beam/ui/main_window.py:1979–2023 (FBDApp._search_real_load_tandem_position); src/semi_beam/ui/main_window.py:1816–1876 (FBDApp._solve_real_loads_equilibrium_legacy_unused). Ejemplos: ex_real_search, ex_real_over.

### F03. Flecha y apoyos no usan siempre el mismo modelo

**Severidad: Alta. Certeza: E: comprobado por ejecución, con contexto confirmado por código.**

UnitTab construye apoyos de flecha con min/max, incluyendo Rp2 (carga descendente) y xd aunque el levante eliminó Rd. En tres apoyos la reacción supone EI constante, flecha usa I(x) variable y solo dos ceros.

**Impacto y condiciones:** Bitren puede imponer v=0 en enganche en lugar de tándem. En tres apoyos con taper v(xd) puede no anularse. No se validó todo el dominio de geometrías.

**Evidencia:** src/semi_beam/ui/main_window.py:2436–2622 (FBDApp._solve_for_tab); src/semi_beam/ui/main_window.py:2125–2158 (FBDApp._compute_deflection_result); src/semi_beam/engine/deflection.py:101–139 (compute_total_deflection); src/semi_beam/engine/reactions.py:220–292 (solve_reactions_3support). Ejemplos: ex_three_variable_I.

### F04. Levante: ayuda y comportamiento divergen

**Severidad: Media. Certeza: E: comprobado por ejecución, con contexto confirmado por código.**

Ayuda dice que no cambia apoyos ni xt. Equivalente mantiene xt pero elimina Rd al resolver 2 apoyos. Reales incluye levante durante búsqueda, por lo que xt puede cambiar.

**Impacto y condiciones:** Una interpretación como solo carga añadida sin cambio de apoyos es incorrecta.

**Evidencia:** src/semi_beam/ui/main_window.py:346–1315 (UnitTab); src/semi_beam/ui/main_window.py:1765–1814 (FBDApp._solve_final_equilibrium_with_axis_lift); src/semi_beam/ui/main_window.py:1923–1977 (FBDApp._evaluate_real_load_candidate); src/semi_beam/ui/main_window.py:1979–2023 (FBDApp._search_real_load_tandem_position). Ejemplos: ex_lift_directional, ex_real_directional_0, ex_real_directional_1.

### F05. DOCX muestra q=0 como resuelta y capacidades como pesos

**Severidad: Media. Certeza: E: comprobado por ejecución, con contexto confirmado por código.**

El resumen siempre imprime Carga distribuida resuelta q. Peso 1º/2º eje completo proviene en UnitTab de Rd/Rt de entrada, que en reales son límites.

**Impacto y condiciones:** Memoria puede inducir a confundir capacidad, reacción, peso y ausencia de q automática.

**Evidencia:** src/semi_beam/ui/main_window.py:3030–3379 (FBDApp._export_memoria_docx); src/semi_beam/services/memoria_calculo_docx.py:1069–1127 (export_memoria_docx). Ejemplos: ex_docx_semantics.

### F06. Posible desajuste entre cifras nuevas y capturas de DOCX

**Severidad: Alta. Certeza: I: inferencia; falta reproducir el escenario integral.**

Exportar recalcula res/diag, pero captura self.ax_* existentes y toma apoyos de tab.deflection_supports() del cache.

**Impacto y condiciones:** Exportar sin resolver previamente o con vista de entradas puede mezclar cifras recalculadas e imágenes anteriores. Inspección de ruta; pendiente reproducción integral del diálogo.

**Evidencia:** src/semi_beam/ui/main_window.py:3030–3379 (FBDApp._export_memoria_docx); src/semi_beam/ui/main_window.py:2216–2271 (FBDApp._plot_triplet); src/semi_beam/ui/main_window.py:298–305 (SessionCache).

### F07. Factibilidad no exige reacciones no negativas

**Severidad: Alta. Certeza: E: comprobado por ejecución, con contexto confirmado por código.**

Reales usa abs(R)/C; Reacciones usa (C-R)/C, nunca exige R>=0. Ejemplo de búsqueda tres apoyos: Rt=-4.143036 y feasible=true.

**Impacto y condiciones:** Para apoyos unilaterales la etiqueta factible no garantiza contacto; el motor conserva nota de reacción negativa.

**Evidencia:** src/semi_beam/engine/optimizer_loads.py:197–297 (search_configuration); src/semi_beam/ui/main_window.py:1923–1977 (FBDApp._evaluate_real_load_candidate); src/semi_beam/engine/reactions.py:185–217 (solve_reactions_2support); src/semi_beam/engine/reactions.py:220–292 (solve_reactions_3support). Ejemplos: ex_optimizer_three.

### F08. q equivalente negativa admitida

**Severidad: Media. Certeza: E: comprobado por ejecución, con contexto confirmado por código.**

Si cargas conocidas superan reacciones impuestas, q faltante es ascendente. No existe rechazo por q<0.

**Impacto y condiciones:** Puede interpretarse equivocadamente como carga útil descendente disponible.

**Evidencia:** src/semi_beam/engine/equilibrium.py:76–197 (solve_equilibrium). Ejemplos: ex_negative_equivalent.

### F09. Normalización numérica puede cambiar el significado

**Severidad: Media. Certeza: E: comprobado por ejecución, con contexto confirmado por código.**

Conserva primer separador, elimina letras y signos extra: '1e3' ->13, '1.000,50' ->1.0005, '1e-10' ->110.

**Impacto y condiciones:** Pegado de notación científica o separadores de miles no produce el valor esperado.

**Evidencia:** src/semi_beam/ui/number_parsing.py:6–27 (normalize_decimal_text); src/semi_beam/ui/main_window.py:1023–1074 (UnitTab._build_loads_from_table). Ejemplos: ex_parser.

### F10. Rango de espesor/material no condiciona selección

**Severidad: Media. Certeza: C: confirmado por código.**

Material.covers_thickness existe, pero el panel consulta sigma por id y ofrece todos los materiales cargados. Columnas sigma_g1_40/50/60 no se usan.

**Impacto y condiciones:** Propiedad admisible se aplica fuera del rango tabulado si el usuario combina espesor y material; tampoco se transforma sección por E.

**Evidencia:** src/semi_beam/materials/material_db.py:56–173 (MaterialDB.from_txt); src/semi_beam/ui/section_check_panel.py:897–963 (SectionCheckPanel._component_flex_checks); src/semi_beam/ui/section_check_panel.py:1279–1323 (SectionCheckPanel._make_section).

### F11. Verificación discreta y demanda previamente redondeada

**Severidad: Media. Certeza: C: confirmado por código.**

8 filas; momento se escribe con 2 decimales kg cm y se vuelve a parsear. FS se compara crudo respecto de esa demanda. Extremos son muestreados, no raíces exactas de V.

**Impacto y condiciones:** No hay búsqueda global del mínimo FS ni garantía de máximo entre estaciones; demanda muy pequeña puede desaparecer.

**Evidencia:** src/semi_beam/ui/section_check_panel.py:200–2525 (SectionCheckPanel); src/semi_beam/engine/diagrams.py:13–180 (VMDiagram); src/semi_beam/ui/section_check_panel.py:986–1148 (SectionCheckPanel._compute_section_row_result).

### F12. Implementaciones históricas coexistentes

**Severidad: Baja. Certeza: C: confirmado por código.**

main_window copy.py, section_check_panel-2.py, case_state.py y dos legacy/fbd no son importados por la entrada vigente. PDF y check_sections conservan API separada.

**Impacto y condiciones:** Riesgo de reconstruir arquitectura o fórmulas desde una ruta inactiva. Legacy usa cm y transforma fuerzas exteriores, a diferencia de motor vigente.

**Evidencia:** src/semi_beam/sections/check.py:28–90 (check_sections); src/semi_beam/ui/main_window.py:1816–1876 (FBDApp._solve_real_loads_equilibrium_legacy_unused); src/semi_beam/services/memoria_calculo_pdf.py:58–263 (export_memoria_pdf).

### F13. Centro distribuido válido puede producir carga en x<0

**Severidad: Media. Certeza: E: comprobado por ejecución, con contexto confirmado por código.**

Parser valida centro>=0, pero no x0=centro-longitud/2. Centro0, longitud100 se acepta como [-50,50].

**Impacto y condiciones:** Contradicción con regla general README x<0; cargas exteriores se incluyen en equilibrio/VM pero flecha comienza en cero.

**Evidencia:** src/semi_beam/ui/main_window.py:1023–1074 (UnitTab._build_loads_from_table); src/semi_beam/engine/normalize.py:15–86 (normalize_inputs); src/semi_beam/ui/main_window.py:2125–2158 (FBDApp._compute_deflection_result). Ejemplos: ex_negative_start.

### F14. Rp2 no tiene una capacidad independiente

**Severidad: Media. Certeza: C: confirmado por código.**

Rp2 es carga descendente conocida; la búsqueda la excluye del objetivo. La etiqueta de uso compara esa carga con el mismo campo Rp2, dando100% si es positivo.

**Impacto y condiciones:** No es una verificación independiente de capacidad del segundo perno ni un cálculo acoplado de ambas unidades del bitren.

**Evidencia:** src/semi_beam/ui/main_window.py:1923–1977 (FBDApp._evaluate_real_load_candidate); src/semi_beam/ui/main_window.py:1979–2023 (FBDApp._search_real_load_tandem_position); src/semi_beam/ui/main_window.py:2025–2070 (FBDApp._solve_real_loads_equilibrium).

### F15. Sin solución factible, búsqueda local puede devolver candidato anterior

**Severidad: Media. Certeza: I: inferencia; falta reproducir el escenario integral.**

optimizer_loads.py:269 asigna feasible_best=local_best aun no factible cuando era None; línea283 prioriza ese objeto sobre best. Si sigue sin factible, mejoras posteriores pueden no ser devueltas.

**Impacto y condiciones:** Riesgo de devolver configuración no óptima incluso dentro del recorrido realizado; sin reproducción numérica específica.

**Evidencia:** src/semi_beam/engine/optimizer_loads.py:197–297 (search_configuration).

### F16. No hay balance automático de tara/carga útil/peso propio

**Severidad: Informativa. Certeza: C: confirmado por código.**

Las unidades reciben cargas genéricas; geometría de secciones no genera cargas. Defaults de ejes son constantes, no una operación runtime sobre masas.

**Impacto y condiciones:** Usuario debe definir qué incluye cada fila; sin identificador físico no se detecta duplicación con tara total, Rp2 o levante.

**Evidencia:** src/semi_beam/ui/main_window.py:346–1315 (UnitTab); src/semi_beam/ui/main_window.py:1023–1074 (UnitTab._build_loads_from_table); src/semi_beam/ui/section_check_panel.py:1279–1323 (SectionCheckPanel._make_section); src/semi_beam/ui/main_window.py:1923–1977 (FBDApp._evaluate_real_load_candidate).

Límites adicionales confirmados: sin densidad/peso automático, dinámica, torsión, fatiga, pandeo, conexiones, reparto transversal desigual ni solver de estabilidad conectado. Tolerancias numéricas no son aceptación normativa. No se hizo contraste normativo externo.

## 13. Esquema JSON y visualización posterior

Archivo auditoria_2026-11-16.json, UTF-8, schema_version=1.0.0. Esquema documental propio, distinto del .sbeam.

| Campo | Contenido |
|---|---|
|metadata|Fecha,commit,rama,cambios previos,versiones,alcance,niveles de evidencia,validaciones y tracked_file_sha256 (huellas iniciales).|
|code_refs|id,path relativo,symbol,line/end_line inclusivas1-based,sha256 de archivo completo.|
|nodes|id,name,type,responsibility,code_refs,evidence; module_ref para función/test.|
|edges|id,source,target,graph,type,condition,data; graph separa dependencies de execution; flow_ref cuando aplica.|
|configurations|17 filas UI,defaults,direccional,offsets,levante. Rp2 null significa sin completar.|
|case_options|Familias ortogonales cargas/sección/presentación, opciones, restricciones y parameters con espesores/materiales.|
|cases|68:62 unidades×modo×levante y6 acciones Reacciones; UI,flow_ref,downstream_flow_refs,option_refs,node_refs,test_refs.|
|cases.execution|Resultado del recorrido específico: errores,q,xt,residuales,etiquetas. id repite caso intencionalmente; no entidad adicional.|
|flows|id,name,steps ordenados,branches; cada paso ID único,nodo,condición,input/output_refs,equation_refs,next_step_refs.|
|variables|id,name,internal,unit,origin,validations,node_refs,code_refs,evidence; defaults en validaciones.|
|equations|id,latex,symbols (definiciones adicionales),variable_refs,condition,node_refs,code_refs,evidence; ecuaciones implementadas, incluso inconsistentes.|
|findings|id,severity,title,evidence_detail,impact,certainty,node_refs,case_refs,example_refs,code_refs,status.|
|examples|id,inputs,outputs,origin,executed,node_refs,flow_ref,case_refs,code_refs,reproduction_key,evidence,case_link_scope.|
|reproduction|Lenguaje,invocación y python_source del guion ejecutado; necesita repositorio/dependencias.|

IDs semánticos o por ruta/símbolo, no índices de array. Líneas pueden desplazarse entre revisiones: comparar hash/commit. Condiciones son texto documental, no lenguaje ejecutable.

Referencias formales:
- code_refs→code_refs.id.
- module_ref,node_ref,node_refs,source,target,test_refs→nodes.id.
- configuration_ref→configurations.id; option_refs→case_options.id.
- flow_ref/downstream_flow_refs→flows.id.
- variable_refs/input_refs/output_refs→variables.id; equation_refs→equations.id.
- case_refs→cases.id; example_refs→examples.id.
- next_step_refs/skip_step_refs→flows.steps.id.
- edges.data en dependencies son nombres importados; en execution IDs de variables.
- reproduction_key coincide con ID de ejemplo, no declara entidad nueva.

Orden de pasos es lógico; condiciones/saltos deciden ramas exclusivas. flow_real contiene bucle de candidatos; no una máquina de estados ejecutable ni grafo dinámico exhaustivo. examples.case_link_scope aclara si el vínculo representa una rama compatible o un procedimiento transversal; no convierte un ejemplo de función en un recorrido completo de todas las configuraciones. Tests vinculados cubren familia, no todo el dominio de un caso. No colorear como físicamente validado solo por tener test.

**Permite explorar:** arquitectura/importaciones; selección de caso; entradas→salidas; fórmulas/unidades/código; comparación entre modos; advertencias y cobertura. Opciones transversales evitan duplicar todas las combinaciones de material/espesor.

**Permite reproducir ejemplos con el repositorio**, no calcular estudios arbitrarios sin él. Para un motor autónomo faltan evaluador tipado/condicional, unidades inequívocas, estado fuera de widgets, algoritmos de integración/búsqueda/muestreo, serialización numérica y pruebas de equivalencia. Otra tarea deberá decidir compatibilidad con F01 y demás inconsistencias o corrección; aquí no se tomó esa decisión ni se cambió comportamiento.

## 14. Conservación y cierre documental

Se parseó el JSON desde disco y se comprobaron **1.156 IDs únicos**, **4.692 referencias resueltas**, las **433 referencias de código** (ruta, rango de líneas y SHA-256) y la correspondencia de casos, ejemplos y fórmulas con este informe. No hay referencias rotas ni IDs duplicados. Los 41 pasos pertenecen a los nueve flujos. El resultado de cada recorrido conserva su ID de caso, sin contarlo como entidad nueva.

Se compararon los SHA-256 de los **99 archivos versionados** contra el registro inicial: sin cambios durante la auditoría. Esto preserva también la modificación previa de AGENTS.md. Estado final: ese cambio previo, el EXE previamente no versionado y únicamente estos dos documentos nuevos. Se revisaron git status, diff --stat, diff --name-only y diff --check; no se modificaron código, tests, dependencias, configuración ni datos del usuario.

No se construyó una aplicación, no se generó empaquetado y no se ejecutaron commit, push, merge ni rebase. Los diagramas están incluidos como fuente Mermaid; no se instaló ni ejecutó un renderizador Mermaid. Los tests y ejemplos no equivalen a una certificación del modelo estructural. Quedan pendientes la reproducción integral de F06 y F15, la validación física independiente de las ramas señaladas y cualquier contraste normativo externo.
