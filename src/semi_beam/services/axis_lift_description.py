"""Descriptions of the existing manual lift branches; no mechanical calculation."""
from typing import Optional


def describe_axis_lift(kind: Optional[str], *, enabled: bool, real_loads: bool) -> str:
    """Use explicit input context, never a widget or a cached solution."""
    if kind is None:
        return "Levante no aplicable a esta configuración."
    if kind == "directional":
        state = (
            "Direccional levantado: no participa como apoyo activo. Su posición geométrica x_d "
            "sigue definiendo dónde se aplica la carga puntual descendente de levante."
            if enabled else
            "Direccional apoyado: participa como apoyo activo en x_d, cuya posición geométrica "
            "se define respecto del tándem."
        )
    elif kind == "first_axle":
        state = (
            "Levante del primer eje: se añade una carga puntual descendente y se conservan "
            "los apoyos delantero y tándem del modelo; los ejes agrupados no se representan como apoyos individuales."
            if enabled else
            "Levante del primer eje desactivado: no se añade su carga automática. "
            "Se mantienen los apoyos delantero y tándem del modelo."
        )
    else:
        raise ValueError(f"Tipo de levante desconocido: {kind}")

    if real_loads:
        position = (
            "En cargas reales, levantar o bajar conserva exactamente la posición de trabajo x_t "
            "y recalcula las reacciones con los apoyos activos y la carga de levante. "
            "La búsqueda selecciona x_t sólo al iniciar o al pulsar Resolver equilibrio."
        )
    else:
        position = (
            "En modo equivalente se conservan q y x_t al levantar o bajar, y el tramo del caso base. "
            "El slider y el ajuste de 1 mm conservan q y el tramo, y recalculan reacciones a la posición elegida. "
            "Editar datos que definen q renueva el caso base. Con tres apoyos y reacciones prescritas, "
            "fuera de la posición base el reparto no está determinado por este modelo. "
            "Se muestran cargas y apoyos; para obtener reacciones se debe elegir explícitamente "
            "el reparto de tres apoyos con EI constante. Esta elección se confirma nuevamente al reabrir el estudio. "
            "Resolver equilibrio solicita una nueva posición sugerida."
        )
    return f"{state} {position} El levante es una selección manual; no simula automáticamente contacto ni suspensión."
