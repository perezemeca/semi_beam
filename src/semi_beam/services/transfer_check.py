"""Independent, declared vertical limit of the rear coupling (not a support)."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class TransferCheck:
    demand_kgf: float
    maximum_kgf: float | None
    unit: str
    source: str
    condition: str
    status: str
    ok: bool | None

    def describe(self, fmt):
        maximum = "sin especificar" if self.maximum_kgf is None else f"{fmt(self.maximum_kgf, 6)} kgf"
        return (f"Enganche posterior Rp2: {self.status}. Transferencia descendente={fmt(self.demand_kgf, 6)} kgf; "
                f"máximo vertical independiente={maximum}. Unidad/enganche: {self.unit or 'sin identificar'}. "
                f"Fuente declarada: {self.source or 'sin especificar'}. "
                f"Condición de aplicación declarada: {self.condition or 'sin especificar'}. "
                "Control limitado al máximo declarado; no certifica el enganche, su montaje ni la segunda unidad.")


def evaluate_transfer(demand_kgf, maximum_kgf=None, *, unit="", source="", condition=""):
    """Zero is a real declared maximum; None is missing. Never modify demand."""
    unit, source, condition = (str(s).strip() for s in (unit, source, condition))
    valid = math.isfinite(demand_kgf) and demand_kgf >= 0
    valid = valid and (maximum_kgf is None or (math.isfinite(maximum_kgf) and maximum_kgf >= 0))
    if not valid:
        status, ok = "Datos inválidos; control no evaluado", None
    elif maximum_kgf is not None and demand_kgf > maximum_kgf:
        status, ok = "No cumple el máximo declarado", False
    elif maximum_kgf is None or not all((unit, source, condition)):
        status, ok = "Verificación incompleta: falta máximo o identificación/fuente/condición", None
    else:
        status, ok = "Cumple el máximo declarado", True
    if valid and demand_kgf == 0:
        status = "Transferencia nula (sin demanda). " + status
    return TransferCheck(demand_kgf, maximum_kgf, unit, source, condition, status, ok)
