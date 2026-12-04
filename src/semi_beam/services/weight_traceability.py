"""Trace applied actions and user declarations without inventing a mass balance."""

TRACE_FIELDS = {
    "tare_source": "Tara: valor, unidad y procedencia",
    "reference_geometry": "Geometría/revisión a la que corresponde la tara",
    "included_weights": "Filas de carga que representan tara y pesos ya incluidos",
    "net_limits": "Máximos netos: descuentos ya realizados y su procedencia",
}


def describe_weight_traceability(declarations, points, dists, *, automatic_q, fmt):
    """Receive applied loads only, excluding reactions; q stays signed in kgf/mm."""
    lines = ["Trazabilidad de pesos — inventario manual; no se genera peso propio desde la sección."]
    lines.extend(f"{label}: {declarations.get(key, '').strip() or 'sin especificar'}."
                 for key, label in TRACE_FIELDS.items())
    total = 0.0
    for p in points:
        origin = ("transferencia conocida" if p.label == "Rp2" else
                  "acción automática de levante" if p.label.startswith("P_levante") else "entrada manual")
        total += p.value_user
        lines.append(f"{p.label}: {origin}; fuerza descendente firmada={fmt(p.value_user, 6)} kgf; x={fmt(p.x_mm, 6)} mm.")
    for d in dists:
        resultant = d.q_user * d.Lq_mm
        total += resultant
        origin = "balance equivalente automático" if d is automatic_q else "entrada manual"
        lines.append(f"{d.label}: {origin}; resultante descendente firmada={fmt(resultant, 6)} kgf; "
                     f"tramo=[{fmt(d.x0_mm, 6)}, {fmt(d.x0_mm+d.Lq_mm, 6)}] mm.")
    lines.append(f"Total de fuerzas aplicadas descendentes firmado (sin reacciones ni pares): {fmt(total, 6)} kgf.")
    lines.append("Los descuentos de pesos para obtener máximos netos no se aplican como fuerzas ni se repiten automáticamente. "
                 "No se identifica duplicación por igualdad de filas; confirmar inclusiones de tara, levante y transferencias. "
                 "Las declaraciones no acreditan un balance físico completo.")
    return tuple(lines)
