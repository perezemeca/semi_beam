"""Missing product evidence, not additional strength values or certifications.

Primary sources and the review limits are recorded in reliability plan §51.
Selecting an ID does not identify a supplied product or a heat certificate.
"""

def required_evidence(identity: str) -> str:
    if identity in ("F24", "F36"):
        return (f"{identity}: identificar chapa o planchuela/perfil, fabricante, condición de suministro y "
                "especificación aplicable IRAM/IAS U 500-42 o U 500-503 con edición, "
                "tabla de fluencia mínima por espesor y vínculo al producto especificado; "
                "para recepción, certificado y enlace de pieza a partida")
    if identity == "SAE1010":
        return ("SAE1010: especificación del fabricante para chapa laminada en caliente, condición y espesor, "
                "con mínimo de fluencia garantizado; la designación química SAE J403 no acredita 180 MPa; "
                "para recepción, certificado y trazabilidad del chapón")
    if identity.startswith("MLC"):
        return (f"{identity}: especificación técnica de producto vigente de Ternium para el grado exacto, "
                "forma, condición, rango resistente y fluencia mínima; el rango comercial 2–12,50 mm no basta")
    if identity == "STR700MC":
        return ("STR700MC: confirmar producto D/E y ficha SSAB aplicable; para t>8 mm respaldar "
                "expresamente 700 MPa, pues la nota 1 admite 20 MPa menos")
    if identity == "STR700PLATE":
        return ("STR700PLATE: identificar Strenx 700 E/F o S690QL/QL1 con norma/edición y suministro; "
                "no son designaciones intercambiables")
    if identity.startswith("HDOX"):
        return (f"{identity}: identificar sheet/plate/CR y condición; obtener garantía adicional de fluencia "
                "por espesor, ya que SSAB publica una fluencia típica no garantizada")
    if identity == "DOMEX_PLACEHOLDER":
        return "Domex: falta grado, producto, condición, ficha aplicable y fluencia mínima por espesor"
    return "Identificar producto, forma, condición y fuente que respalde la fluencia mínima por espesor"
