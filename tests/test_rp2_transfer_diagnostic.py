"""F14 presentation regressions: transferred load, not a self-certified capacity.

Independent statics in kgf/mm: RA+RB=10000+Rp2 and
RB*(xt-1500)=6000*(7000-1500)+4000*(9000-1500)+Rp2*(13000-1500).
The former diagnostic grouping is now rejected; statics references are retained.
"""
import json

import pytest

from test_reliability_stage1_ui import ui, export_capture, prepare_semi


def reaction_rows(note, heading):
    """Only the consecutive indented rows belonging to the named UI section."""
    rows = []
    for line in note.split(heading + "\n", 1)[1].splitlines():
        if not line.startswith("  "):
            break
        rows.append(line)
    return rows


def test_bitren_rp2_variation_fixed_candidate_search_ui_and_docx(ui, monkeypatch, tmp_path):
    _, window = ui
    tab = window.tab_bitren
    window.tabs.setCurrentWidget(tab)
    assert tab.title == "Bitren - primera especie"
    assert tab.cmb_config.currentText() == "3 ejes — Rt 22200"
    tab.cmb_load_mode.setCurrentText("Cargas reales")
    tab.chk_axis_lift.setChecked(False)
    tab.Lc.setValue(12000)
    tab.x_front_or_kp.setValue(1500)
    tab.R_front_or_kp.setValue(10000)
    tab.Rt.setValue(20000)  # Editable maximum, not the configuration's default.
    tab.x_rp2_rel.setValue(1000)
    for row, (load, x) in enumerate(((6000, 7000), (4000, 9000))):
        tab._add_load_row(load_type="Puntual")
        tab.tbl.item(row, tab.COL_MAG).setText(str(load))
        tab.tbl.item(row, tab.COL_POS).setText(str(x))
    panel = tab.section_panel
    for row, x in enumerate((0, 16000)):
        panel.tbl.item(row, panel.COL_X).setText(str(x))
        panel.tbl.item(row, panel.COL_HWEB).setText("450")

    evaluated = []
    original = window._evaluate_real_load_candidate

    def record(**kwargs):
        candidate = original(**kwargs)
        evaluated.append(candidate)
        return candidate

    monkeypatch.setattr(window, "_evaluate_real_load_candidate", record)
    fixed_results = []
    observed = []
    for rp2 in (0., 2000., 4000.):
        tab.Rp2.setValue(rp2)
        assert tab._validate_required_inputs() == []  # Zero is accepted, not missing.
        evaluated.clear()
        tab.btn_solve.click()
        assert [c.x_t_mm for c in evaluated] == list(range(6000, 15001, 50))
        fixed = next(c for c in evaluated if c.x_t_mm == 12000.)
        expected_rb = (63_000_000. + rp2 * 11500.) / 10500.
        expected_ra = 10000. + rp2 - expected_rb
        actual = fixed.reaction_result.reacciones
        # 1e-8 kgf / 1e-5 kgf mm: floating arithmetic, not physical allowances.
        assert actual == pytest.approx({"R_A": expected_ra, "R_B": expected_rb}, rel=0, abs=1e-8)
        assert abs(fixed.reaction_result.Fy_total_residual) < 1e-8
        assert abs(fixed.reaction_result.M0_residual) < 1e-5
        fixed_results.append((rp2, actual["R_A"], actual["R_B"]))
        assert fixed.x_d_mm is None and fixed.lift_load is None

        # Independent enumeration on the actual search grid; no production selector.
        references = []
        for x in range(6000, 15001, 50):
            rb = (63_000_000. + rp2 * 11500.) / (x - 1500.)
            ra = 10000. + rp2 - rb
            if 0 <= ra <= 10000. and 0 <= rb <= 20000.:
                references.append((x, ra, rb, max(ra / 10000., rb / 20000.) * 100.))
        chosen = min(references, key=lambda r: (r[3], abs(r[0] - 10500.)))
        cache = tab.get_cache()
        assert cache is not None
        forces = {p.label: p for p in cache.points}
        assert forces["Rt"].x_mm == chosen[0]
        assert (forces["Rp1"].value_user, forces["Rt"].value_user) == pytest.approx(chosen[1:3], rel=0, abs=1e-8)
        assert forces["Rp2"].value_user == rp2 and forces["Rp2"].x_mm == 13000.
        assert sum(p.label == "Rp2" for p in cache.points) == 1
        assert cache.active_supports == (("Rp1", 1500.), ("Rt", chosen[0]))
        assert cache.admissibility.admissible
        assert {r.label for r in cache.admissibility.supports} == {"Rp1", "Rt"}
        assert {r.label for r in window._reaction_limit_usages(tab, cache.points)} == {"Rp1", "Rt"}
        assert "Rp2" not in tab.lbl_reaction_limits.text()
        for assessment in cache.admissibility.supports:
            capacity = 10000. if assessment.label == "Rp1" else 20000.
            assert assessment.limit_kg == capacity
            assert assessment.percent == pytest.approx(forces[assessment.label].value_user / capacity * 100.)
        assert tab.note_label.text() == cache.note_text
        # §43 recorded Rp2 under reactions. The corrected contract separates it.
        note = tab.note_label.text()
        heading = "Reacciones resultantes de cargas reales:"
        rows = reaction_rows(note, heading)
        assert {line.strip().split(":", 1)[0] for line in rows} == {"Rp1", "Rt"}
        assert not any("Rp2:" in line and "-> R=" in line for line in note.splitlines())
        line = (f"Rp2: carga transferida conocida y descendente sobre la primera unidad; "
                f"x=13000 mm; P={rp2:g} kg. Control independiente del enganche posterior detallado al final.")
        assert note.splitlines().count(line) == 1
        assert note.index(line) < note.index(heading)
        assert "no es apoyo ni capacidad independiente" in tab.Rp2.toolTip()
        observed.append({"Rp2": rp2, "fixed_RA": actual["R_A"], "fixed_RB": actual["R_B"],
                         "selected_xt": chosen[0], "selected_RA": chosen[1], "selected_RB": chosen[2],
                         "admissible_count": len(references), "max_use_percent": chosen[3], "ui_line": line})

    for previous, current in zip(fixed_results, fixed_results[1:]):
        dp, da, db = [b - a for a, b in zip(previous, current)]
        assert da + db == pytest.approx(dp, rel=0, abs=1e-8)
        assert db * (12000. - 1500.) == pytest.approx(dp * (13000. - 1500.), rel=0, abs=1e-5)

    captured = export_capture(window, tab, monkeypatch, tmp_path)
    assert captured["resultados"].x_t_mm == observed[-1]["selected_xt"]
    assert abs(captured["resultados"].residual_Fy) < 1e-8
    assert abs(captured["resultados"].residual_M0) < 1e-5
    caso = captured["caso"]
    assert caso.admissibility == cache.admissibility
    assert {name for name, _ in caso.apoyos} == {"Rp1", "Rt"}
    assert {name for name, _ in caso.capacidades} == {"Rp1", "Rt"}
    assert not caso.reacciones_impuestas
    transfer = "Carga transferida descendente: x=13.000 mm; P=4000 kg. No es apoyo ni cálculo acoplado de ambas unidades."
    assert ("Rp2", transfer) in captured["doc_rows"]  # Read from the actual DOCX.
    text = "\n".join(captured["doc_paragraphs"] + [" | ".join(r) for r in captured["doc_rows"]])
    assert "Capacidad admisible Rp2" not in text
    assert "Rp2: R=" not in text
    assert "no constituye aprobación del conjunto" in text
    assert captured["media_count"] > 0
    print("F14 " + json.dumps(observed, ensure_ascii=False))
    print("F14 DOCX: " + transfer)


@pytest.mark.parametrize("unit,real,directional,lift", [
    ("semi", True, False, False),
    ("acoplado", True, False, False),
    ("semi", True, True, False),
    ("semi", True, True, True),
    ("semi", False, True, True),
    ("bitren", False, False, True),
])
def test_shared_reaction_summary_lists_only_active_supports(ui, unit, real, directional, lift):
    _, window = ui
    if unit == "semi":
        tab = prepare_semi(window, real=real, directional=directional)
    else:
        tab = window.tab_bitren if unit == "bitren" else window.tab_acoplado
        window.tabs.setCurrentWidget(tab)
        tab.Lc.setValue(12000)
        tab.x_front_or_kp.setValue(1500)
        tab.R_front_or_kp.setValue(14500)
        tab.Rt.setValue(22200)
        tab.cmb_load_mode.setCurrentText("Cargas reales" if real else "Carga distribuida equivalente")
        tab._add_load_row(load_type="Puntual")
        tab.tbl.item(0, tab.COL_MAG).setText("5000")
        tab.tbl.item(0, tab.COL_POS).setText("3000")
        if unit == "bitren":
            tab.Rp2.setValue(13200)
            tab.x_rp2_rel.setValue(1000)
    tab.chk_axis_lift.setChecked(lift)
    tab.btn_solve.click()
    cache = tab.get_cache()
    assert cache is not None
    heading = ("Reacciones resultantes de cargas reales:" if real
               else "Reacciones recalculadas a posición fija en los apoyos activos:")
    note = tab.note_label.text()
    rows = reaction_rows(note, heading)
    active = {label for label, _ in cache.active_supports}
    assert {line.strip().split(":", 1)[0] for line in rows} == active
    assert active == ({"Rp1", "Rt", "Rd"} if directional and not lift else {"Rp1", "Rt"})
    assert {row.label for row in cache.admissibility.supports} == active
    if unit == "bitren":
        assert "Rp2: carga transferida conocida y descendente sobre la primera unidad; x=13000 mm; P=13200 kg." in note
        assert not any("Rp2:" in line and "-> R=" in line for line in note.splitlines())
        assert next(p.value_user for p in cache.points if p.label == "Rp2") == 13200
    else:
        assert "carga transferida" not in note
        assert "capacidad del enganche posterior" not in note.lower()
        assert not any(p.label == "Rp2" for p in cache.points)
