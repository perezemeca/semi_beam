"""Catalogue provenance update only: immutable IDs, strengths and legacy ranges.

Offline expectations transcribed from the inspected catalogue, not web queries.
Metadata does not implement F10 applicability or a further strength reduction.
"""
import hashlib
from decimal import Decimal

import pytest

from semi_beam.materials.material_db import MaterialDB, default_materials_path


EXPECTED = [
    ("STR700MC", 3., 10., 7138.013, "PENDIENTE_IDENTIDAD"),
    ("STR700PLATE", 4., 19., 7138.013, "PENDIENTE_IDENTIDAD"),
    ("STR900MC", 3., 10., 9177.446, "VERIFICADO_FICHA"),
    ("HDOX400", 3., 19., 10197.162, "PENDIENTE_PRODUCTO_Y_DATO"),
    ("HDOX450", 3.2, 19., 12746.453, "PENDIENTE_PRODUCTO"),
    ("HDOX500", 4., 19., 14276.027, "PENDIENTE_PRODUCTO"),
    ("MLC380", 3., 12.5, 3874.922, "PENDIENTE_ESPECIFICACION_GRADO"),
    ("MLC420", 3., 12.5, 4282.808, "PENDIENTE_ESPECIFICACION_GRADO"),
    ("MLC500", 3., 12.5, 5098.581, "PENDIENTE_ESPECIFICACION_GRADO"),
    ("F24", 3., 100., 2396.333, "PENDIENTE_NORMA_PRODUCTO"),
    ("F36", 3., 100., 3619.993, "PENDIENTE_NORMA_PRODUCTO"),
    ("SAE1010", 3., 19., 1835.489, "PENDIENTE_CONDICION_Y_MTC"),
]


def catalogue_rows():
    lines = default_materials_path().read_text(encoding="utf-8").splitlines()
    data = [line.split(";") for line in lines if line and not line.startswith("#")]
    return data[0], data[1:]


def test_only_notes_change_in_existing_catalogue_records():
    header, rows = catalogue_rows()
    assert len(header) == 14 and header[-1] == "notes"
    assert len(rows) == 13
    # Captured before this update: all fields except notes, in original order.
    # Protects textual values, blanks, IDs, ranges, bases, Rm and unused gammas.
    protected = "\n".join(";".join(row[:13]) for row in rows).encode()
    assert hashlib.sha256(protected).hexdigest() == (
        "b4575797fc6b5c7b7a8eebade3c0b10678fe472f4abbd4c3cc786b9fd428e454")


@pytest.mark.parametrize("identity,lower,upper,strength,status", EXPECTED)
def test_traceability_reaches_existing_reader_without_truncation(
        identity, lower, upper, strength, status):
    _, rows = catalogue_rows()
    row = next(row for row in rows if row[0] == identity)
    assert len(row) == 14  # Reader splits ';' literally, including within quotes.
    material = MaterialDB.from_txt(default_materials_path()).get(identity)
    assert material.notes == row[-1]
    assert material.notes.startswith("2026-11-17 " + status)
    assert (material.thk_min_mm, material.thk_max_mm) == (lower, upper)
    assert material.sigma_adm_kgcm2 == strength
    assert material.covers_thickness(lower) and material.covers_thickness(upper)
    # Existing absolute tolerance 1e-9 mm; probes beyond it, not manufacturing tolerance.
    assert not material.covers_thickness(lower-2e-9)
    assert not material.covers_thickness(upper+2e-9)


@pytest.mark.parametrize("identity", ["MLC380", "MLC420", "MLC500"])
def test_half_inch_is_not_rounded_into_twelve_point_five_mm(identity):
    assert Decimal("0.5")*Decimal("25.4") == Decimal("12.7")
    material = MaterialDB.from_txt(default_materials_path()).get(identity)
    assert material.covers_thickness(12.5)
    assert not material.covers_thickness(12.500000002)
    assert not material.covers_thickness(float(Decimal("12.7")))
    assert "NO acredita" in material.notes or "insuficiente" in material.notes


def test_placeholder_stays_unusable_and_comment_contract_does_not_reduce_strength():
    text = default_materials_path().read_text(encoding="utf-8")
    assert "fluencia SIN reducir" in text
    db = MaterialDB.from_txt(default_materials_path())
    assert len(db.materials) == 12 and db.get("DOMEX_PLACEHOLDER") is None
    assert db.get("STR900MC").sigma_adm_kgcm2 == 9177.446
    # Independent conversion; catalogue is rounded to 0.001 kgf/cm2.
    assert abs(9177.446 - 900*100/9.80665) <= .0005


def test_product_ambiguities_and_strength_discrepancy_remain_explicit():
    db = MaterialDB.from_txt(default_materials_path())
    assert "t>8 mm" in db.get("STR700MC").notes
    assert "S690QL generico" in db.get("STR700PLATE").notes
    for identity in ("HDOX400", "HDOX450", "HDOX500"):
        material = db.get(identity)
        assert material.sigma_basis == "TYPICAL_NOT_GUARANTEED"
        assert "NO garantizada" in material.notes
        assert "https://www.ssab.com/" in material.notes
    assert "1100 MPa" in db.get("HDOX400").notes
    assert db.get("HDOX400").sigma_adm_kgcm2 == 10197.162
