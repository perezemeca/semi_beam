from __future__ import annotations

from semi_beam.ui.number_presentation import ceil_text, integer_axes, reaction_notes_ui

from dataclasses import dataclass, replace
import numpy as np
from typing import Any, Dict, List, Optional, Sequence, Tuple

from PySide6.QtCore import QSignalBlocker, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QBrush
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QProgressBar,
    QScrollArea,
    QSlider,
    QTableWidget,
    QTableWidgetItem,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from semi_beam.domain.beam import Beam
from semi_beam.domain.labels import to_internal_Fy, to_internal_w_up
from semi_beam.domain.loads import DistUniform, PointForce, PointMoment
from semi_beam.engine.constraints import input_dist_interval
from semi_beam.engine.diagrams import build_V_M
from semi_beam.engine.optimizer_loads import OptimizerConfig, OptimizerSolution, search_configuration
from semi_beam.engine.reactions import ReactionLoad, ReactionsResult, solve_reactions_2support, solve_reactions_3support
from semi_beam.engine.reaction_admissibility import ReactionAdmissibility, evaluate_reactions, evaluate_variable_reactions, summary_lines as support_summary_lines
from semi_beam.engine.variable_ei import EITolerances, VariableEIResult, solve_three_support_variable_ei
from semi_beam.sections.longitudinal_profile import LongitudinalSectionProfile
from semi_beam.services.study_storage import HISTORICAL_REACTION_MODEL, VARIABLE_EI_REACTION_MODEL
from semi_beam.ui.section_check_panel import SectionCheckPanel
from semi_beam.ui.numeric_delegate import (
    NullableFloatDelegate,
    FlexibleDoubleSpinBox,
    apply_table_readability_style,
    combo_cell_style,
    TABLE_ERROR_BG,
    TABLE_INPUT_BG,
    TABLE_READONLY_BG,
    TABLE_TEXT_COLOR,
)
from semi_beam.ui.number_parsing import try_parse_user_float, numeric_text, NUMBER_INPUT_HELP
from semi_beam.ui.numeric_delegate import table_color, status_text_color, COLLAPSIBLE_STYLE, read_numeric_cell


class CollapsibleBox(QWidget):
    def __init__(self, title: str, parent=None):
        super().__init__(parent)

        self._btn = QToolButton()
        self._btn.setText(title)
        self._btn.setCheckable(True)
        self._btn.setChecked(False)
        self._btn.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self._btn.setArrowType(Qt.RightArrow)
        self._btn.setStyleSheet(COLLAPSIBLE_STYLE)

        self._content = QWidget()
        self._content_layout = QVBoxLayout(self._content)
        self._content_layout.setContentsMargins(6, 6, 6, 6)
        self._content_layout.setSpacing(8)

        self._line = QFrame()
        self._line.setFrameShape(QFrame.HLine)
        self._line.setFrameShadow(QFrame.Sunken)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        lay.addWidget(self._btn)
        lay.addWidget(self._line)
        lay.addWidget(self._content)

        self._content.setVisible(False)
        self._line.setVisible(False)
        self._btn.toggled.connect(self._on_toggled)

    def content_layout(self) -> QVBoxLayout:
        return self._content_layout

    def set_collapsed(self, collapsed: bool):
        self._btn.setChecked(not collapsed)

    def _on_toggled(self, checked: bool):
        self._content.setVisible(checked)
        self._line.setVisible(checked)
        self._btn.setArrowType(Qt.DownArrow if checked else Qt.RightArrow)


def _set_item(tbl: QTableWidget, r: int, c: int, text: str):
    it = QTableWidgetItem(str(text))
    it.setTextAlignment(Qt.AlignCenter)
    tbl.setItem(r, c, it)


def _get_text(tbl: QTableWidget, r: int, c: int) -> str:
    it = tbl.item(r, c)
    return "" if it is None else (it.text() or "").strip()


def _try_float(text: str) -> Optional[float]:
    return try_parse_user_float(text)


def _fmt_plain(v, decimals=2):
    return ceil_text(v)


def _compute_x_view(beam_L: float, points: List[PointForce], dists: List[DistUniform], moms: List[PointMoment]) -> Tuple[float, float]:
    xs = [0.0, float(beam_L)]
    for p in points:
        xs.append(float(p.x_mm))
    for m in moms:
        xs.append(float(m.x_mm))
    for d in dists:
        x0 = float(d.x0_mm)
        xs.append(x0)
        xs.append(x0 + float(d.Lq_mm))

    x_min = min(xs)
    x_max = max(xs)
    span = max(1.0, x_max - x_min)
    margin = max(0.05 * span, 200.0)
    return x_min - margin, x_max + margin


VARIABLE_EI_MODEL_LABEL = "Tres apoyos rígidos — EI variable"


@dataclass(frozen=True)
class ReactionsPlotState:
    beam: Beam
    point_forces: List[PointForce]
    dist_loads: List[DistUniform]
    moments: List[PointMoment]
    note_text: str
    show_vm: bool
    active_supports: Tuple[Tuple[str, float], ...] = ()
    deflection_supports: Optional[Tuple[float, float]] = None
    variable_result: Optional[VariableEIResult] = None
    section_profile: Optional[LongitudinalSectionProfile] = None


class _SearchWorker(QThread):
    progress = Signal(int, str)
    finished_ok = Signal(object)
    failed = Signal(str)

    def __init__(self, config: OptimizerConfig, *, maximize_margin: bool):
        super().__init__()
        self._config = config
        self._maximize_margin = bool(maximize_margin)
        self._cancel_requested = False

    def cancel(self):
        self._cancel_requested = True

    def run(self):
        try:
            solution = search_configuration(
                self._config,
                maximize_margin=self._maximize_margin,
                progress_callback=lambda pct, msg: self.progress.emit(int(pct), str(msg)),
                is_cancelled=lambda: bool(self._cancel_requested),
            )
        except Exception as exc:
            self.failed.emit(str(exc))
            return
        self.finished_ok.emit(solution)


class SemiTrailerReactionsTab(QWidget):
    plot_data_changed = Signal()
    solution_invalidated = Signal()

    COL_TYPE = 0
    COL_MAG = 1
    COL_POS = 2
    COL_LEN = 3

    LOAD_TYPES = ["Puntual", "Distribuida", "Momento"]

    def __init__(self, parent=None):
        super().__init__(parent)
        self._plot_state: Optional[ReactionsPlotState] = None
        self._last_result: Optional[ReactionsResult] = None
        self._admissibility: Optional[ReactionAdmissibility] = None
        self._last_diag = None
        self._solving = False
        self.memoria_header: Dict[str, Any] = {}
        self._search_worker: Optional[_SearchWorker] = None
        self._search_inputs_changed = False
        self._all_boxes: List[CollapsibleBox] = []

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        self.content_scroll = QScrollArea()
        self.content_scroll.setWidgetResizable(True)
        self.content_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        outer.addWidget(self.content_scroll)

        content = QWidget()
        self.content_scroll.setWidget(content)
        root = QVBoxLayout(content)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(10)

        geo_box = QGroupBox("Geometría / apoyos")
        geo_form = QGridLayout(geo_box)
        geo_form.setColumnStretch(1, 1)
        geo_form.setColumnStretch(3, 1)

        self.mode = QComboBox()
        self.mode.addItems(["2 apoyos", "3 apoyos"])
        self.reaction_model = QComboBox()
        self.reaction_model.addItem("Modelo histórico", HISTORICAL_REACTION_MODEL)
        self.reaction_model.addItem(VARIABLE_EI_MODEL_LABEL, VARIABLE_EI_REACTION_MODEL)
        self.reaction_model.setToolTip("Modelo ideal bilateral, sin asientos. No valida suspensión ni contacto.")
        self.L = self._make_spin(minv=1.0, maxv=1e7, decimals=1, step=100.0, value=13600.0)
        self.x_a = self._make_spin(minv=0.0, maxv=1e7, decimals=1, step=50.0, value=1500.0)
        self.x_b = self._make_spin(minv=0.0, maxv=1e7, decimals=1, step=50.0, value=10500.0)
        self.x_k = self._make_spin(minv=0.0, maxv=1e7, decimals=1, step=50.0, value=1500.0)
        self.x_t = self._make_spin(minv=0.0, maxv=1e7, decimals=1, step=50.0, value=10500.0)
        self.x_t_min = self._make_spin(minv=0.0, maxv=1e7, decimals=1, step=50.0, value=5200.0)
        self.x_t_max = self._make_spin(minv=0.0, maxv=1e7, decimals=1, step=50.0, value=13100.0)
        self.offset = self._make_spin(minv=3075.0, maxv=4000.0, decimals=0, step=25.0, value=3075.0)
        self.offset_slider = QSlider(Qt.Horizontal)
        self.offset_slider.setRange(3075, 4000)
        self.offset_slider.setSingleStep(1)
        self.offset_slider.setPageStep(25)
        self.offset_slider.setValue(3075)
        self.lbl_x_d = QLabel("-")
        self.limit_ra = self._make_spin(minv=0.0, maxv=1e7, decimals=1, step=100.0, value=9000.0)
        self.limit_rb = self._make_spin(minv=0.0, maxv=1e7, decimals=1, step=100.0, value=15800.0)
        self.limit_rk = self._make_spin(minv=0.0, maxv=1e7, decimals=1, step=100.0, value=15000.0)
        self.limit_rd = self._make_spin(minv=0.0, maxv=1e7, decimals=1, step=100.0, value=9200.0)
        self.limit_rt = self._make_spin(minv=0.0, maxv=1e7, decimals=1, step=100.0, value=22200.0)

        self._lbl_x_a = QLabel("x_A [mm]:")
        self._lbl_x_b = QLabel("x_B [mm]:")
        self._lbl_x_k = QLabel("x_k [mm]:")
        self._lbl_x_t = QLabel("x_t [mm]:")
        self._lbl_offset = QLabel("offset [mm]:")
        self._lbl_x_d = QLabel("x_d = x_t - offset [mm]:")
        self._lbl_xt_min = QLabel("x_t_min [mm]:")
        self._lbl_xt_max = QLabel("x_t_max [mm]:")
        self._lbl_limit_ra = QLabel("R_A_max [kg]:")
        self._lbl_limit_rb = QLabel("R_B_max [kg]:")
        self._lbl_limit_rk = QLabel("R_k_max [kg]:")
        self._lbl_limit_rd = QLabel("R_d_max [kg]:")
        self._lbl_limit_rt = QLabel("R_t_max [kg]:")

        offset_host = QWidget()
        offset_lay = QVBoxLayout(offset_host)
        offset_lay.setContentsMargins(0, 0, 0, 0)
        offset_lay.setSpacing(4)
        offset_lay.addWidget(self.offset)
        offset_lay.addWidget(self.offset_slider)

        geo_form.addWidget(QLabel("Largo L [mm]:"), 0, 0)
        geo_form.addWidget(self.L, 0, 1)
        geo_form.addWidget(QLabel("Configuración:"), 0, 2)
        geo_form.addWidget(self.mode, 0, 3)
        geo_form.addWidget(QLabel("Modelo de cálculo:"), 8, 0)
        geo_form.addWidget(self.reaction_model, 8, 1, 1, 3)
        geo_form.addWidget(self._lbl_x_a, 1, 0)
        geo_form.addWidget(self.x_a, 1, 1)
        geo_form.addWidget(self._lbl_x_b, 1, 2)
        geo_form.addWidget(self.x_b, 1, 3)
        geo_form.addWidget(self._lbl_x_k, 2, 0)
        geo_form.addWidget(self.x_k, 2, 1)
        geo_form.addWidget(self._lbl_x_t, 2, 2)
        geo_form.addWidget(self.x_t, 2, 3)
        geo_form.addWidget(self._lbl_offset, 3, 0)
        geo_form.addWidget(offset_host, 3, 1)
        geo_form.addWidget(self._lbl_x_d, 3, 2)
        geo_form.addWidget(self.lbl_x_d, 3, 3)
        geo_form.addWidget(self._lbl_xt_min, 4, 0)
        geo_form.addWidget(self.x_t_min, 4, 1)
        geo_form.addWidget(self._lbl_xt_max, 4, 2)
        geo_form.addWidget(self.x_t_max, 4, 3)
        geo_form.addWidget(self._lbl_limit_ra, 5, 0)
        geo_form.addWidget(self.limit_ra, 5, 1)
        geo_form.addWidget(self._lbl_limit_rb, 5, 2)
        geo_form.addWidget(self.limit_rb, 5, 3)
        geo_form.addWidget(self._lbl_limit_rk, 6, 0)
        geo_form.addWidget(self.limit_rk, 6, 1)
        geo_form.addWidget(self._lbl_limit_rd, 6, 2)
        geo_form.addWidget(self.limit_rd, 6, 3)
        geo_form.addWidget(self._lbl_limit_rt, 7, 0)
        geo_form.addWidget(self.limit_rt, 7, 1)

        root.addWidget(geo_box)

        load_box = CollapsibleBox("Cargas")
        self._all_boxes.append(load_box)
        load_lay = load_box.content_layout()
        load_lay.addWidget(QLabel("Magnitud: kg para puntuales y distribuidas (P total), kg·mm para momentos."))
        self.tbl = QTableWidget(0, 4)
        self.tbl.setHorizontalHeaderLabels(["Tipo", "Magnitud", "Posición / centro [mm]", "Longitud [mm]"])
        self.tbl.horizontalHeader().setStretchLastSection(True)
        apply_table_readability_style(self.tbl)
        self.tbl.setEditTriggers(
            QAbstractItemView.DoubleClicked
            | QAbstractItemView.EditKeyPressed
            | QAbstractItemView.AnyKeyPressed
            | QAbstractItemView.SelectedClicked
        )
        self.tbl.setItemDelegateForColumn(self.COL_MAG, NullableFloatDelegate(self, decimals=2, minv=-1e18, maxv=1e18))
        self.tbl.setItemDelegateForColumn(self.COL_POS, NullableFloatDelegate(self, decimals=2, minv=-1e12, maxv=1e12))
        self.tbl.setItemDelegateForColumn(self.COL_LEN, NullableFloatDelegate(self, decimals=2, minv=0.0, maxv=1e12))
        load_lay.addWidget(self.tbl)

        load_btns = QHBoxLayout()
        self.btn_add = QPushButton("Agregar carga")
        self.btn_del = QPushButton("Eliminar seleccionadas")
        load_btns.addWidget(self.btn_add)
        load_btns.addWidget(self.btn_del)
        load_btns.addStretch(1)
        load_lay.addLayout(load_btns)
        root.addWidget(load_box)

        result_box = QGroupBox("Resultados")
        result_lay = QVBoxLayout(result_box)
        self.lbl_r1 = QLabel("R_A: -")
        self.lbl_r2 = QLabel("R_B: -")
        self.lbl_r3 = QLabel("R_t: -")
        for lbl in (self.lbl_r1, self.lbl_r2, self.lbl_r3):
            lbl.setStyleSheet("font-size: 16px; font-weight: 600;")
            result_lay.addWidget(lbl)
        self.lbl_residuals = QLabel("Residuales: -")
        self.lbl_geometry = QLabel("Geometría: -")
        self.chk_show_vm = QCheckBox("Mostrar V(x) y M(x) además del FBD")
        self.chk_show_vm.setChecked(True)
        result_lay.addWidget(self.lbl_residuals)
        result_lay.addWidget(self.lbl_geometry)
        result_lay.addWidget(self.chk_show_vm)
        root.addWidget(result_box)

        self.chk_show_deflection = QCheckBox("Mostrar deformada")
        self.chk_show_deflection.setChecked(True)
        self.lbl_defl_e = QLabel("21000 kg/mm²")
        self.lbl_defl_e.setTextInteractionFlags(Qt.TextSelectableByMouse | Qt.TextSelectableByKeyboard)
        self.lbl_deflection = QLabel("Convexidad L/2: +30 mm\nvmin total: -\nUtilizado: - / 60 mm\nEstado: -")
        self.lbl_deflection.setWordWrap(True)
        self.lbl_deflection.setTextInteractionFlags(Qt.TextSelectableByMouse | Qt.TextSelectableByKeyboard)

        search_box = QGroupBox("Búsqueda")
        search_lay = QVBoxLayout(search_box)
        search_row = QHBoxLayout()
        self.btn_search = QPushButton("Buscar (cumplir límites)")
        self.btn_search_best = QPushButton("Buscar mejor margen")
        self.btn_cancel_search = QPushButton("Cancelar búsqueda")
        self.btn_cancel_search.setEnabled(False)
        search_row.addWidget(self.btn_search)
        search_row.addWidget(self.btn_search_best)
        search_row.addWidget(self.btn_cancel_search)
        search_lay.addLayout(search_row)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.lbl_progress = QLabel("Búsqueda inactiva.")
        search_lay.addWidget(self.progress)
        search_lay.addWidget(self.lbl_progress)
        root.addWidget(search_box)

        section_box = CollapsibleBox("Verificación de sección a flexión")
        self._all_boxes.append(section_box)
        root.addWidget(section_box)
        section_lay = section_box.content_layout()
        self.section_panel = SectionCheckPanel()
        section_lay.addWidget(self.section_panel)

        # Preserve diagnostic/export consumers without displaying a Notes block.
        self.note_label = QLabel("(sin notas)", self)
        self.note_label.hide()
        self.note_label.setWordWrap(True)
        self.note_label.setTextInteractionFlags(Qt.TextSelectableByMouse | Qt.TextSelectableByKeyboard)
        root.addStretch(1)

        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self.recompute_now)

        self.mode.currentIndexChanged.connect(self._on_mode_changed)
        self.reaction_model.currentIndexChanged.connect(self._on_reaction_model_changed)
        self.section_panel.inertia_inputs_changed.connect(self._variable_inputs_changed)
        self.offset.valueChanged.connect(self._sync_offset_slider)
        self.offset_slider.valueChanged.connect(self._sync_offset_spin)
        self.chk_show_vm.toggled.connect(lambda *_: self.plot_data_changed.emit())
        for sp in (
            self.L, self.x_a, self.x_b, self.x_k, self.x_t, self.x_t_min, self.x_t_max,
            self.limit_ra, self.limit_rb, self.limit_rk, self.limit_rd, self.limit_rt,
        ):
            sp.editingFinished.connect(self._schedule_recompute)
            sp.valueChanged.connect(lambda *_: self._update_geometry_labels())
            sp.valueChanged.connect(self._schedule_recompute)

        self.btn_add.clicked.connect(self._add_load_row)
        self.btn_del.clicked.connect(self._remove_selected_rows)
        self.tbl.cellChanged.connect(lambda *_: self._schedule_recompute())
        for column in (self.COL_MAG, self.COL_POS, self.COL_LEN):
            self.tbl.itemDelegateForColumn(column).inputEdited.connect(self._schedule_recompute)
        self.btn_search.clicked.connect(lambda: self._start_search(maximize_margin=False))
        self.btn_search_best.clicked.connect(lambda: self._start_search(maximize_margin=True))
        self.btn_cancel_search.clicked.connect(self._cancel_search)

        for sp in (self.L, self.x_a, self.x_b, self.x_k, self.x_t, self.offset,
                   self.x_t_min, self.x_t_max, self.limit_ra, self.limit_rb,
                   self.limit_rk, self.limit_rd, self.limit_rt):
            sp.inputEdited.connect(self._schedule_recompute)

        self._add_load_row(load_type="Puntual")
        self._add_load_row(load_type="Distribuida")
        self._on_mode_changed()
        for box in self._all_boxes:
            box.set_collapsed(True)
        self._schedule_recompute()

    def _make_spin(self, *, minv: float, maxv: float, decimals: int, step: float, value: float) -> FlexibleDoubleSpinBox:
        sp = FlexibleDoubleSpinBox()
        sp.setRange(float(minv), float(maxv))
        sp.setDecimals(int(decimals))
        sp.setSingleStep(float(step))
        sp.setKeyboardTracking(False)
        sp.setAlignment(Qt.AlignCenter)
        sp.setSpecialValueText("")
        sp.setValue(float(value))
        return sp

    def current_plot_state(self) -> Optional[ReactionsPlotState]:
        return self._plot_state

    def variable_ei_active(self) -> bool:
        return self.mode.currentIndex() == 1 and self.reaction_model.currentData() == VARIABLE_EI_REACTION_MODEL

    def _variable_inputs_changed(self, *_):
        if self.variable_ei_active():
            self._schedule_recompute()

    def _update_search_availability(self):
        active = self.variable_ei_active()
        busy = self._search_worker is not None and self._search_worker.isRunning()
        for button in (self.btn_search, self.btn_search_best):
            button.setEnabled(not active and not busy)
            button.setToolTip("EI variable solo admite cálculo directo con posiciones fijas." if active else "")
        self.reaction_model.setEnabled(self.mode.currentIndex() == 1 and not busy)
        self.reaction_model.setToolTip(
            "Disponible solo con tres apoyos. En dos apoyos se usa el modelo histórico."
            if self.mode.currentIndex() == 0 else
            "Modelo ideal bilateral, sin asientos. No valida suspensión ni contacto.")
        for widget in (self.x_t_min, self.x_t_max):
            widget.setEnabled(not active)
        if active:
            self.lbl_progress.setText("Búsquedas deshabilitadas: este modelo usa posiciones fijas.")
        elif not busy and self.lbl_progress.text().startswith("Búsquedas deshabilitadas:"):
            self.lbl_progress.setText("")

    def _on_reaction_model_changed(self, *_):
        if self.variable_ei_active():
            self._cancel_search()
        self._update_search_availability()
        self._schedule_recompute()

    def _invalidate_solution(self, message="Entradas modificadas: resultados no vigentes.", *, pending=False):
        self._plot_state = None
        self._last_result = None
        self._admissibility = None
        self.set_diag(None)
        if pending:
            self.section_panel.set_longitudinal_pending()
        for label in (self.lbl_r1, self.lbl_r2, self.lbl_r3):
            label.setText("Reacción: —")
        self.lbl_residuals.setText("Residuales: —")
        self.clear_deflection_summary("Deformación elástica: no disponible.")
        self.note_label.setText(message)
        self.solution_invalidated.emit()

    def deflection_enabled(self) -> bool:
        self.chk_show_deflection.setChecked(True)
        return True

    def deflection_params(self) -> Optional[float]:
        return 2.1e4

    def deflection_supports(self) -> Optional[Tuple[float, float]]:
        # Keep the boundary references paired with the solved diagram while a
        # deferred recompute is pending; live widgets may already differ.
        state = self.current_plot_state()
        return None if state is None else state.deflection_supports

    def set_deflection_summary(self, text: str, *, ok: Optional[bool] = None):
        color = "#1F1F1F"
        if ok is True:
            color = "#0A7F2E"
        elif ok is False:
            color = "#B00020"
        self.lbl_deflection.setStyleSheet(f"color: {status_text_color(color)};")
        self.lbl_deflection.setText(text)

    def clear_deflection_summary(self, text: str = "Convexidad L/2: +30 mm\nvmin total: -\nUtilizado: - / 60 mm\nEstado: -"):
        self.set_deflection_summary(text, ok=None)

    def set_note(self, text: str):
        self.note_label.setText(text)

    def set_diag(self, diag):
        self._last_diag = diag
        perno_mm = float(self.x_a.value()) if self.mode.currentIndex() == 0 else float(self.x_k.value())
        self.section_panel.set_beam_context(
            largo_viga_mm=float(self.L.value()),
            posicion_perno_mm=perno_mm,
        )
        if diag is None:
            self.section_panel.set_moment_provider(None)
            self.section_panel.set_shear_provider(None)
            self.section_panel.set_deflection_context(None)
            self.section_panel.clear_results_only(clear_moments_if_no_provider=True)
            self.clear_deflection_summary()
            if self.variable_ei_active():
                self.clear_deflection_summary("Deformación elástica: no disponible.")
        else:
            self.section_panel.set_moment_provider(lambda x_mm: float(diag.eval_M(float(x_mm))) / 10.0)
            self.section_panel.set_shear_provider(lambda x_mm: float(diag.eval_V(float(x_mm))))
            self.section_panel.set_longitudinal_context(diag, domain_mm=(0.0, float(self.L.value())))
            self.section_panel.clear_results_only()
            self.section_panel.refresh_results_from_context()

    def get_diag(self):
        return self._last_diag

    def export_state(self) -> Dict[str, Any]:
        loads: List[Dict[str, Any]] = []
        for row in range(self.tbl.rowCount()):
            loads.append(
                {
                    "type": self._type_combo(row).currentText(),
                    "magnitude": _get_text(self.tbl, row, self.COL_MAG),
                    "position": _get_text(self.tbl, row, self.COL_POS),
                    "length": _get_text(self.tbl, row, self.COL_LEN),
                }
            )
        return {
            "mode_index": int(self.mode.currentIndex()),
            "reaction_model": self.reaction_model.currentData(),
            "L": float(self.L.value()),
            "x_a": float(self.x_a.value()),
            "x_b": float(self.x_b.value()),
            "x_k": float(self.x_k.value()),
            "x_t": float(self.x_t.value()),
            "x_t_min": float(self.x_t_min.value()),
            "x_t_max": float(self.x_t_max.value()),
            "offset": float(self.offset.value()),
            "limit_ra": float(self.limit_ra.value()),
            "limit_rb": float(self.limit_rb.value()),
            "limit_rk": float(self.limit_rk.value()),
            "limit_rd": float(self.limit_rd.value()),
            "limit_rt": float(self.limit_rt.value()),
            "show_vm": bool(self.chk_show_vm.isChecked()),
            "show_deflection": True,
            "loads": loads,
            "section_panel": self.section_panel.export_state(),
        }

    def import_state(self, state: Optional[Dict[str, Any]]) -> None:
        if not isinstance(state, dict):
            self.reaction_model.setCurrentIndex(0)
            return
        model = state.get("reaction_model", HISTORICAL_REACTION_MODEL)
        index = self.reaction_model.findData(model)
        if index < 0:
            raise ValueError(f"Modelo de reacciones no soportado: {model}.")

        def _set_spin(sp: QDoubleSpinBox, key: str) -> None:
            value = state.get(key)
            if value is None:
                return
            parsed = try_parse_user_float(numeric_text(value), allow_negative=float(sp.minimum()) < 0.0)
            if parsed is not None and sp.minimum() <= parsed <= sp.maximum():
                sp.setValue(float(parsed))
            else:
                sp.lineEdit().setText(numeric_text(value))

        self.blockSignals(True)
        self.tbl.blockSignals(True)
        try:
            with QSignalBlocker(self.reaction_model):
                self.reaction_model.setCurrentIndex(index)
            mode_index = state.get("mode_index")
            if mode_index is not None:
                try:
                    self.mode.setCurrentIndex(int(mode_index))
                except Exception:
                    pass

            for key, sp in (
                ("L", self.L),
                ("x_a", self.x_a),
                ("x_b", self.x_b),
                ("x_k", self.x_k),
                ("x_t", self.x_t),
                ("x_t_min", self.x_t_min),
                ("x_t_max", self.x_t_max),
                ("offset", self.offset),
                ("limit_ra", self.limit_ra),
                ("limit_rb", self.limit_rb),
                ("limit_rk", self.limit_rk),
                ("limit_rd", self.limit_rd),
                ("limit_rt", self.limit_rt),
            ):
                _set_spin(sp, key)

            self.chk_show_vm.setChecked(bool(state.get("show_vm", True)))
            self.chk_show_deflection.setChecked(True)

            self.tbl.setRowCount(0)
            loads = state.get("loads")
            if isinstance(loads, list):
                for load in loads:
                    if not isinstance(load, dict):
                        continue
                    self._add_load_row(load_type=str(load.get("type", "Puntual")))
                    row = self.tbl.rowCount() - 1
                    _set_item(self.tbl, row, self.COL_MAG, numeric_text(load.get("magnitude", "")))
                    _set_item(self.tbl, row, self.COL_POS, numeric_text(load.get("position", "")))
                    _set_item(self.tbl, row, self.COL_LEN, numeric_text(load.get("length", "")))
                    self._refresh_row_mode(row)
        finally:
            self.tbl.blockSignals(False)
            self.blockSignals(False)

        self.section_panel.import_state(state.get("section_panel"))
        self._update_search_availability()
        self._update_geometry_labels()
        self.recompute_now()

    def _sync_offset_slider(self, value: float):
        iv = int(round(float(value)))
        if self.offset_slider.value() != iv:
            self.offset_slider.blockSignals(True)
            self.offset_slider.setValue(iv)
            self.offset_slider.blockSignals(False)
        self._update_geometry_labels()
        self._schedule_recompute()

    def _sync_offset_spin(self, value: int):
        fv = float(value)
        if abs(self.offset.value() - fv) > 1e-9:
            self.offset.blockSignals(True)
            self.offset.setValue(fv)
            self.offset.blockSignals(False)
        self._update_geometry_labels()
        self._schedule_recompute()

    def _set_mode_widgets_visible(self, widgets: Sequence[QWidget], visible: bool):
        for w in widgets:
            w.setVisible(bool(visible))

    def _on_mode_changed(self):
        is_three = self.mode.currentIndex() == 1
        self._set_mode_widgets_visible(
            [self._lbl_x_a, self.x_a, self._lbl_x_b, self.x_b, self._lbl_limit_ra, self.limit_ra, self._lbl_limit_rb, self.limit_rb],
            not is_three,
        )
        self._set_mode_widgets_visible(
            [
                self._lbl_x_k, self.x_k, self._lbl_x_t, self.x_t, self._lbl_offset,
                self.offset, self.offset_slider, self._lbl_x_d, self.lbl_x_d,
                self._lbl_xt_min, self.x_t_min, self._lbl_xt_max, self.x_t_max,
                self._lbl_limit_rk, self.limit_rk, self._lbl_limit_rd, self.limit_rd,
                self._lbl_limit_rt, self.limit_rt,
            ],
            is_three,
        )
        if is_three:
            self._apply_default_xt_range()
        if self.variable_ei_active():
            self._cancel_search()
        self._update_search_availability()
        self._update_geometry_labels()
        self._schedule_recompute()

    def _apply_default_xt_range(self):
        L = float(self.L.value())
        xk = float(self.x_k.value())
        off = float(self.offset.value())
        xt_min = min(max(xk + off + 500.0, 0.0), max(0.0, L - 500.0))
        xt_max = max(xt_min, L - 500.0)
        self.x_t_min.blockSignals(True)
        self.x_t_max.blockSignals(True)
        self.x_t_min.setValue(xt_min)
        self.x_t_max.setValue(xt_max)
        self.x_t_min.blockSignals(False)
        self.x_t_max.blockSignals(False)

    def _update_geometry_labels(self):
        if self.mode.currentIndex() == 1:
            xd = float(self.x_t.value()) - float(self.offset.value())
            self.lbl_x_d.setText(_fmt_plain(xd, 1))
            self.lbl_geometry.setText(
                f"Geometría: x_k={_fmt_plain(self.x_k.value(), 1)} mm, "
                f"x_d={_fmt_plain(xd, 1)} mm, x_t={_fmt_plain(self.x_t.value(), 1)} mm"
            )
        else:
            self.lbl_x_d.setText("-")
            self.lbl_geometry.setText(
                f"Geometría: x_A={_fmt_plain(self.x_a.value(), 1)} mm, x_B={_fmt_plain(self.x_b.value(), 1)} mm"
            )

    def _schedule_recompute(self):
        if self._solving:
            return
        # A queued redraw must not publish a diagram from before this edit.
        if self._search_worker is not None:
            self._search_inputs_changed = True
        self._invalidate_solution(pending=True)
        self._timer.start(180)

    def _type_combo(self, row: int) -> QComboBox:
        cmb = self.tbl.cellWidget(row, self.COL_TYPE)
        if not isinstance(cmb, QComboBox):
            raise RuntimeError("Fila de cargas sin combo de tipo.")
        return cmb

    def _row_of_combo(self, combo: QComboBox) -> int:
        for row in range(self.tbl.rowCount()):
            if self.tbl.cellWidget(row, self.COL_TYPE) is combo:
                return row
        return -1

    def _set_item_editable(self, row: int, col: int, editable: bool):
        blocker = QSignalBlocker(self.tbl)
        try:
            it = self.tbl.item(row, col)
            if it is None:
                _set_item(self.tbl, row, col, "")
                it = self.tbl.item(row, col)
            if it is None:
                return
            flags = it.flags()
            if editable:
                it.setFlags(flags | Qt.ItemIsEditable)
            else:
                it.setFlags(flags & ~Qt.ItemIsEditable)
            self._apply_row_visual_state(row, has_error=False)
        finally:
            blocker.unblock()

    def _apply_row_visual_state(self, row: int, *, has_error: bool):
        fg = QBrush(QColor(table_color(TABLE_TEXT_COLOR)))
        editable_bg = QBrush(QColor(table_color(TABLE_ERROR_BG if has_error else TABLE_INPUT_BG)))
        readonly_bg = QBrush(QColor(table_color(TABLE_ERROR_BG if has_error else TABLE_READONLY_BG)))
        blocker = QSignalBlocker(self.tbl)
        try:
            for col in range(1, self.tbl.columnCount()):
                it = self.tbl.item(row, col)
                if it is None:
                    _set_item(self.tbl, row, col, "")
                    it = self.tbl.item(row, col)
                if it is None:
                    continue
                editable = bool(it.flags() & Qt.ItemIsEditable)
                it.setBackground(editable_bg if editable else readonly_bg)
                it.setForeground(fg)
        finally:
            blocker.unblock()
        combo = self.tbl.cellWidget(row, self.COL_TYPE)
        if combo is not None:
            combo.setStyleSheet(combo_cell_style(TABLE_ERROR_BG if has_error else TABLE_INPUT_BG))

    def _refresh_row_mode(self, row: int):
        load_type = self._type_combo(row).currentText()
        self._set_item_editable(row, self.COL_MAG, True)
        self._set_item_editable(row, self.COL_POS, True)
        editable_len = load_type == "Distribuida"
        self._set_item_editable(row, self.COL_LEN, editable_len)
        if not editable_len:
            self.tbl.blockSignals(True)
            _set_item(self.tbl, row, self.COL_LEN, "")
            self.tbl.blockSignals(False)

    def _on_type_changed(self, combo: QComboBox):
        row = self._row_of_combo(combo)
        if row < 0:
            return
        self._refresh_row_mode(row)
        self._schedule_recompute()

    def _add_load_row(self, *, load_type: str = "Puntual"):
        row = self.tbl.rowCount()
        self.tbl.insertRow(row)
        cmb = QComboBox()
        cmb.addItems(self.LOAD_TYPES)
        cmb.setCurrentText(load_type if load_type in self.LOAD_TYPES else "Puntual")
        cmb.setStyleSheet(combo_cell_style(TABLE_INPUT_BG))
        cmb.currentTextChanged.connect(lambda *_args, c=cmb: self._on_type_changed(c))
        self.tbl.setCellWidget(row, self.COL_TYPE, cmb)
        _set_item(self.tbl, row, self.COL_MAG, "")
        _set_item(self.tbl, row, self.COL_POS, "")
        _set_item(self.tbl, row, self.COL_LEN, "")
        self._refresh_row_mode(row)
        self.tbl.setCurrentCell(row, self.COL_MAG)

    def _remove_selected_rows(self):
        rows = sorted({idx.row() for idx in self.tbl.selectedIndexes()}, reverse=True)
        for row in rows:
            self.tbl.removeRow(row)
        self._schedule_recompute()

    def _row_error(self, row: int, has_error: bool):
        self._apply_row_visual_state(row, has_error=has_error)

    def _build_loads(self) -> Tuple[List[ReactionLoad], List[str], List[int]]:
        loads: List[ReactionLoad] = []
        errors: List[str] = []
        dist_rows: List[int] = []
        p_count = 0
        d_count = 0
        m_count = 0

        for row in range(self.tbl.rowCount()):
            self._row_error(row, False)
            load_type = self._type_combo(row).currentText()
            mag = read_numeric_cell(self.tbl, row, self.COL_MAG)
            pos = read_numeric_cell(self.tbl, row, self.COL_POS)
            length = read_numeric_cell(self.tbl, row, self.COL_LEN)
            row_has_error = False

            if mag is None or pos is None:
                errors.append(f"Fila {row + 1}: complete o corrija magnitud y posición. {NUMBER_INPUT_HELP}")
                row_has_error = True
            elif float(pos) < 0.0:
                errors.append(f"Fila {row + 1}: la posición no puede ser negativa.")
                row_has_error = True
            elif load_type == "Puntual":
                p_count += 1
                loads.append(PointForce(label=f"P{p_count}", x_mm=float(pos), value_user=float(mag)))
            elif load_type == "Momento":
                m_count += 1
                loads.append(PointMoment(label=f"M{m_count}", x_mm=float(pos), M_user_kgmm=float(mag)))
            else:
                if length is None or length <= 0.0:
                    errors.append(f"Fila {row + 1}: la distribuida requiere longitud > 0.")
                    row_has_error = True
                else:
                    try:
                        x1, _ = input_dist_interval(float(pos), float(length))
                    except Exception as exc:
                        errors.append(f"Fila {row + 1}: {exc}")
                        row_has_error = True
                    else:
                        d_count += 1
                        dist_rows.append(row)
                        # Preserve independent contributions, even on identical spans.
                        loads.append(
                            DistUniform(
                                label=f"q{d_count}",
                                x0_mm=x1,
                                Lq_mm=float(length),
                                q_user=float(mag) / float(length),
                            )
                        )

            if row_has_error:
                self._row_error(row, True)

        return loads, errors, dist_rows

    def _current_limits(self) -> Dict[str, float]:
        if self.mode.currentIndex() == 0:
            return {
                "R_A": float(self.limit_ra.value()),
                "R_B": float(self.limit_rb.value()),
            }
        return {
            "R_k": float(self.limit_rk.value()),
            "R_d": float(self.limit_rd.value()),
            "R_t": float(self.limit_rt.value()),
        }

    def _validate_geometry(self) -> List[str]:
        errors: List[str] = self.section_panel.numeric_input_errors()
        names = ["L"] + (["x_a", "x_b", "limit_ra", "limit_rb"] if self.mode.currentIndex() == 0
                         else ["x_k", "x_t", "offset", "x_t_min", "x_t_max", "limit_rk", "limit_rd", "limit_rt"])
        if self.variable_ei_active():
            names = [name for name in names if name not in ("x_t_min", "x_t_max")]
        for name in names:
            spin = getattr(self, name)
            if spin.input_value() is None:
                errors.append(f"Complete o corrija {name}. Rango entre {ceil_text(spin.minimum())} y {ceil_text(spin.maximum())}. {NUMBER_INPUT_HELP}")
            else:
                spin.interpretText()
        if errors:
            return errors
        L = float(self.L.value())
        if L <= 0.0:
            errors.append("L debe ser mayor a 0.")
        if self.mode.currentIndex() == 0:
            xa = float(self.x_a.value())
            xb = float(self.x_b.value())
            if xa < 0.0 or xb < 0.0:
                errors.append("En 2 apoyos se requiere x_A >= 0 y x_B >= 0.")
            elif not (xa < xb):
                errors.append("En 2 apoyos se requiere x_A < x_B.")
        else:
            xk = float(self.x_k.value())
            xt = float(self.x_t.value())
            off = float(self.offset.value())
            xd = xt - off
            xt_min = float(self.x_t_min.value())
            xt_max = float(self.x_t_max.value())
            if xk < 0.0 or xd < 0.0 or xt < 0.0:
                errors.append("En 3 apoyos se requiere x_k >= 0, x_d >= 0 y x_t >= 0.")
            elif not (xk < xd < xt):
                errors.append("En 3 apoyos se requiere x_k < x_d < x_t.")
            if not self.variable_ei_active() and xt_min > xt_max:
                errors.append("Debe cumplirse x_t_min <= x_t_max.")
            if not self.variable_ei_active() and not (xt_min <= xt <= xt_max):
                errors.append("x_t actual debe quedar dentro de [x_t_min, x_t_max].")
        return errors

    def _find_local_extrema_kgcm(self, diag, xlim: Tuple[float, float]):
        import numpy as np

        x, _, M = diag.sample(n_per_segment=220)
        x = np.asarray(x, dtype=float)
        M = np.asarray(M, dtype=float) / 10.0

        mask = (x >= xlim[0]) & (x <= xlim[1])
        x = x[mask]
        M = M[mask]
        if len(x) < 6:
            return [], []

        d = np.diff(M)
        eps = 1e-8 * max(1.0, float(np.max(np.abs(M))))

        s = np.sign(d)
        for i in range(len(s)):
            if abs(s[i]) < 1e-12:
                s[i] = s[i - 1] if i > 0 else 0.0

        maxs, mins = [], []
        for i in range(1, len(s)):
            if s[i - 1] > 0 and s[i] < 0 and abs(M[i]) > eps:
                maxs.append((x[i], M[i]))
            if s[i - 1] < 0 and s[i] > 0 and abs(M[i]) > eps:
                mins.append((x[i], M[i]))

        def dedup(lst, dx=10.0):
            out = []
            for xi, mi in lst:
                if not out or abs(xi - out[-1][0]) > dx:
                    out.append((xi, mi))
            return out

        return dedup(maxs), dedup(mins)

    def _equilibrium_diagnostics(
        self,
        *,
        point_forces: List[PointForce],
        dist_loads: List[DistUniform],
        moments: List[PointMoment],
        residual_fy: float,
        residual_m0: float,
    ) -> Dict[str, Any]:
        fy_terms: List[Tuple[str, float]] = []
        m0_terms: List[Tuple[str, float]] = []

        for pf in point_forces:
            fy_i = float(to_internal_Fy(pf.label, pf.value_user))
            fy_terms.append((pf.label, abs(fy_i)))
            m0_terms.append((f"{pf.label}·x", abs(fy_i * float(pf.x_mm))))

        for dl in dist_loads:
            w_up = float(to_internal_w_up(dl.label, dl.q_user))
            fres = w_up * float(dl.Lq_mm)
            x_cent = float(dl.x0_mm) + 0.5 * float(dl.Lq_mm)
            fy_terms.append((f"{dl.label} (res)", abs(fres)))
            m0_terms.append((f"{dl.label} (res)·x", abs(fres * x_cent)))

        for pm in moments:
            m0_terms.append((pm.label, abs(float(pm.M_user_kgmm))))

        ref_fy = max(sum(v for _, v in fy_terms), 1.0)
        ref_m0 = max(sum(v for _, v in m0_terms), 1.0)
        err_fy_pct = (abs(float(residual_fy)) / ref_fy) * 100.0
        err_m0_pct = (abs(float(residual_m0)) / ref_m0) * 100.0
        status = "OK" if max(err_fy_pct, err_m0_pct) <= 2.0 else "WARNING"
        top_terms = sorted(m0_terms, key=lambda kv: kv[1], reverse=True)[:3]

        return {
            "status": status,
            "ref_fy": ref_fy,
            "ref_m0": ref_m0,
            "err_fy_pct": err_fy_pct,
            "err_m0_pct": err_m0_pct,
            "top_terms": top_terms,
        }

    def _build_note_text(self, state: ReactionsPlotState, result: ReactionsResult) -> str:
        xlim = _compute_x_view(state.beam.L_mm, state.point_forces, state.dist_loads, state.moments)
        diag = state.variable_result.diagram if state.variable_result is not None else build_V_M(
            beam_L_mm=state.beam.L_mm,
            point_forces=state.point_forces,
            dist_loads=state.dist_loads,
            moments=state.moments,
            x_start=xlim[0],
            x_end=xlim[1],
        )
        maxs, mins = self._find_local_extrema_kgcm(diag, xlim)
        eq_diag = self._equilibrium_diagnostics(
            point_forces=state.point_forces,
            dist_loads=state.dist_loads,
            moments=state.moments,
            residual_fy=float(result.Fy_total_residual),
            residual_m0=float(result.M0_residual),
        )

        note_lines = [
            "[Calculo y verificación] Vista: solución (reacciones).",
            f"Largo viga total = {_fmt_plain(state.beam.L_mm, 0)} mm",
        ]
        if self.mode.currentIndex() == 0:
            note_lines.append(f"x_A = {_fmt_plain(self.x_a.value(), 0)} mm")
            note_lines.append(f"x_B = {_fmt_plain(self.x_b.value(), 0)} mm")
        else:
            xd = float(self.x_t.value()) - float(self.offset.value())
            note_lines.append(f"x_k = {_fmt_plain(self.x_k.value(), 0)} mm")
            note_lines.append(f"x_d = {_fmt_plain(xd, 0)} mm")
            note_lines.append(f"x_t = {_fmt_plain(self.x_t.value(), 0)} mm")

        if maxs:
            note_lines.append("Máximos locales M(x) [kg·cm]:")
            for xi, mi in maxs:
                note_lines.append(f"  x={_fmt_plain(xi, 0)} mm -> M={_fmt_plain(mi, 2)} kg·cm")
        if mins:
            note_lines.append("Mínimos locales M(x) [kg·cm]:")
            for xi, mi in mins:
                note_lines.append(f"  x={_fmt_plain(xi, 0)} mm -> M={_fmt_plain(mi, 2)} kg·cm")

        note_lines.append(f"Residual ΣFy = {_fmt_plain(result.Fy_total_residual, 6)}")
        note_lines.append(f"Residual ΣM0 = {_fmt_plain(result.M0_residual, 6)}")
        note_lines.append(
            f"Chequeo equilibrio (tol 2%): {eq_diag['status']} | "
            f"err ΣFy={_fmt_plain(eq_diag['err_fy_pct'], 3)}% (ref={_fmt_plain(eq_diag['ref_fy'], 2)}), "
            f"err ΣM0={_fmt_plain(eq_diag['err_m0_pct'], 3)}% (ref={_fmt_plain(eq_diag['ref_m0'], 2)})."
        )
        if eq_diag["status"] == "WARNING":
            note_lines.append("Sugerencia: revisar signos de cargas y valores de reacciones.")
            top_terms = eq_diag.get("top_terms", [])
            if top_terms:
                note_lines.append("Aportes dominantes (magnitud):")
                for lbl, val in top_terms:
                    note_lines.append(f"  {lbl}: {_fmt_plain(val, 2)}")

        if result.notes:
            note_lines.append("Notas:")
            for n in reaction_notes_ui(result.notes, result.reacciones):
                note_lines.append(f"- {n}")

        return "\n".join(note_lines)

    def recompute_now(self):
        self._timer.stop()
        self._solving = True
        try:
            self._recompute_now()
        finally:
            self._solving = False

    def _recompute_now(self):
        self._admissibility = None
        if any(table.state() == QAbstractItemView.State.EditingState
               for table in (self.tbl, self.section_panel.tbl)):
            self._timer.start(180)
            return
        geometry_errors = self._validate_geometry()
        loads, load_errors, _ = self._build_loads()
        errors = geometry_errors + load_errors
        if errors:
            self._plot_state = None
            self._last_result = None
            self.set_diag(None)
            self.lbl_r1.setText("R_A: -")
            self.lbl_r2.setText("R_B: -")
            self.lbl_r3.setText("R_t: -")
            self.lbl_residuals.setText("Residuales: -")
            self.note_label.setText("\n".join(f"- {msg}" for msg in errors))
            self.plot_data_changed.emit()
            return

        try:
            if self.variable_ei_active():
                snapshot = self.section_panel.section_profile_snapshot()
                L = float(self.L.value())
                if snapshot.stations and (snapshot.stations[0].x_mm > 0 or snapshot.stations[-1].x_mm < L):
                    raise ValueError(f"Perfil: cobertura [{ceil_text(snapshot.stations[0].x_mm)}, {ceil_text(snapshot.stations[-1].x_mm)}] mm; se requiere [0, {ceil_text(L)}] mm, incluidos voladizos. Complete estaciones; no se extrapola.")
                rigidity = snapshot.prepare_ei(E_kgf_mm2=self.deflection_params(), domain_mm=(0, L))
                variable = solve_three_support_variable_ei(
                    L, float(self.x_k.value()), float(self.x_t.value()) - float(self.offset.value()),
                    float(self.x_t.value()), loads, rigidity=rigidity, tolerances=EITolerances(),
                    x_mm=np.linspace(0, L, 600))
                if not variable.converged:
                    raise ValueError(variable.message + " No se generan resultados ni se sustituye el modelo.")
                result = variable.reactions
                state = replace(self._build_plot_state_3support(loads, result),
                                variable_result=variable, section_profile=snapshot)
            elif self.mode.currentIndex() == 0:
                result = solve_reactions_2support(
                    float(self.L.value()),
                    (float(self.x_a.value()), float(self.x_b.value())),
                    loads,
                )
                state = self._build_plot_state_2support(loads, result)
            else:
                result = solve_reactions_3support(
                    float(self.L.value()),
                    float(self.x_k.value()),
                    float(self.x_t.value()) - float(self.offset.value()),
                    float(self.x_t.value()),
                    loads,
                )
                state = self._build_plot_state_3support(loads, result)
        except Exception as exc:
            if self.variable_ei_active():
                cause = exc.__cause__ or exc
                self._invalidate_solution(f"Error de modelo/perfil: {exc}. {cause if cause is not exc else ''}")
                self.plot_data_changed.emit()
                return
            self._plot_state = None
            self._last_result = None
            self.set_diag(None)
            self.note_label.setText(f"Error: {exc}")
            self.plot_data_changed.emit()
            return

        self._plot_state = state
        self._last_result = result
        self._admissibility = (evaluate_variable_reactions(state.variable_result, self._current_limits())
                               if state.variable_result is not None else evaluate_reactions(result.reacciones, self._current_limits()))
        # Publish verification with this solution, independently of drawing.
        self.set_diag(state.variable_result.diagram if state.variable_result is not None else build_V_M(
            beam_L_mm=state.beam.L_mm, point_forces=state.point_forces,
            dist_loads=state.dist_loads, moments=state.moments))
        self._update_result_labels(result)
        self.note_label.setText(self._build_note_text(state, result))
        self.note_label.setText(self.note_label.text() + "\n" + "\n".join(support_summary_lines(self._admissibility, fmt=ceil_text)))
        if state.variable_result is not None:
            self.note_label.setText(self.note_label.text() + "\n" + VARIABLE_EI_MODEL_LABEL
                + "\nEuler-Bernoulli lineal; apoyos bilaterales rígidos; sin asientos ni deformaciones iniciales impuestas."
                + f"\nConvergencia: sí; residuo de compatibilidad = {ceil_text(state.variable_result.compatibility_residual_mm)} mm."
                + "\nNo se comprueba suspensión ni contacto. Una reacción negativa requiere un vínculo capaz de resistir ese sentido.")
            if any(value < 0 for value in result.reacciones.values()):
                self.note_label.setText(self.note_label.text() + "\nEste resultado contiene reacciones negativas (modelo bilateral).")
        self.lbl_residuals.setText(
            f"Residuales: ΣFy={_fmt_plain(result.Fy_total_residual, 6)} | ΣM0={_fmt_plain(result.M0_residual, 6)}"
        )
        self.plot_data_changed.emit()

    def _build_plot_state_2support(self, loads: Sequence[ReactionLoad], result: ReactionsResult) -> ReactionsPlotState:
        L = float(self.L.value())
        points = [load for load in loads if isinstance(load, PointForce)]
        dists = [load for load in loads if isinstance(load, DistUniform)]
        moms = [load for load in loads if isinstance(load, PointMoment)]
        points = list(points) + [
            PointForce(label="RA", x_mm=float(self.x_a.value()), value_user=float(result.reacciones["R_A"])),
            PointForce(label="RB", x_mm=float(self.x_b.value()), value_user=float(result.reacciones["R_B"])),
        ]
        return ReactionsPlotState(
            beam=Beam(L_mm=L),
            point_forces=points,
            dist_loads=list(dists),
            moments=list(moms),
            note_text=self.note_label.text(),
            show_vm=bool(self.chk_show_vm.isChecked()),
            active_supports=(("RA", float(self.x_a.value())), ("RB", float(self.x_b.value()))),
            deflection_supports=(float(self.x_a.value()), float(self.x_b.value())),
        )

    def _build_plot_state_3support(self, loads: Sequence[ReactionLoad], result: ReactionsResult) -> ReactionsPlotState:
        L = float(self.L.value())
        xk = float(self.x_k.value())
        xt = float(self.x_t.value())
        xd = xt - float(self.offset.value())
        points = [load for load in loads if isinstance(load, PointForce)]
        dists = [load for load in loads if isinstance(load, DistUniform)]
        moms = [load for load in loads if isinstance(load, PointMoment)]
        points = list(points) + [
            PointForce(label="Rk", x_mm=xk, value_user=float(result.reacciones["R_k"])),
            PointForce(label="Rd", x_mm=xd, value_user=float(result.reacciones["R_d"])),
            PointForce(label="Rt", x_mm=xt, value_user=float(result.reacciones["R_t"])),
        ]
        return ReactionsPlotState(
            beam=Beam(L_mm=L),
            point_forces=points,
            dist_loads=list(dists),
            moments=list(moms),
            note_text=self.note_label.text(),
            show_vm=bool(self.chk_show_vm.isChecked()),
            active_supports=(("Rk", xk), ("Rd", xd), ("Rt", xt)),
            # The third constraint belongs to the model, but is not forced here.
            deflection_supports=(xk, xt),
        )

    def _set_result_style(self, lbl: QLabel, name: str, value: float, limit: float):
        row = next(row for row in self._admissibility.supports if row.label == name)
        color = "#0A7F2E" if row.admissible else "#B00020" if row.direction == "downward" or row.exceeded else "#805500"
        lbl.setText(row.description(fmt=ceil_text))
        lbl.setStyleSheet(f"font-size: 16px; font-weight: 600; color: {status_text_color(color)};")

    def _update_result_labels(self, result: ReactionsResult):
        limits = self._current_limits()
        if self.mode.currentIndex() == 0:
            self._set_result_style(self.lbl_r1, "R_A", float(result.reacciones["R_A"]), float(limits["R_A"]))
            self._set_result_style(self.lbl_r2, "R_B", float(result.reacciones["R_B"]), float(limits["R_B"]))
            self.lbl_r3.setVisible(False)
        else:
            self._set_result_style(self.lbl_r1, "R_k", float(result.reacciones["R_k"]), float(limits["R_k"]))
            self._set_result_style(self.lbl_r2, "R_d", float(result.reacciones["R_d"]), float(limits["R_d"]))
            self._set_result_style(self.lbl_r3, "R_t", float(result.reacciones["R_t"]), float(limits["R_t"]))
            self.lbl_r3.setVisible(True)

    def _build_optimizer_config(self) -> OptimizerConfig:
        loads, errors, _ = self._build_loads()
        geometry_errors = self._validate_geometry()
        if errors or geometry_errors:
            raise ValueError("\n".join(geometry_errors + errors))
        limits = self._current_limits()
        return OptimizerConfig(
            L_mm=float(self.L.value()),
            support_mode="2" if self.mode.currentIndex() == 0 else "3",
            x_a_mm=float(self.x_a.value()) if self.mode.currentIndex() == 0 else None,
            x_b_mm=float(self.x_b.value()) if self.mode.currentIndex() == 0 else None,
            x_k_mm=float(self.x_k.value()) if self.mode.currentIndex() == 1 else None,
            x_t_mm=float(self.x_t.value()) if self.mode.currentIndex() == 1 else None,
            offset_mm=float(self.offset.value()) if self.mode.currentIndex() == 1 else None,
            x_t_min_mm=float(self.x_t_min.value()) if self.mode.currentIndex() == 1 else None,
            x_t_max_mm=float(self.x_t_max.value()) if self.mode.currentIndex() == 1 else None,
            support_limits=limits,
            loads=loads,
        )

    def _start_search(self, *, maximize_margin: bool):
        if self.variable_ei_active():
            QMessageBox.warning(self, "Búsqueda", "EI variable solo admite cálculo directo con posiciones fijas.")
            return
        if self._search_worker is not None and self._search_worker.isRunning():
            QMessageBox.warning(self, "Búsqueda", "Ya hay una búsqueda en curso.")
            return
        try:
            config = self._build_optimizer_config()
        except Exception as exc:
            QMessageBox.warning(self, "Búsqueda", str(exc))
            return

        self.progress.setValue(0)
        self.lbl_progress.setText("Iniciando búsqueda...")
        self.btn_cancel_search.setEnabled(True)
        self.btn_search.setEnabled(False)
        self.btn_search_best.setEnabled(False)

        worker = _SearchWorker(config, maximize_margin=maximize_margin)
        worker.progress.connect(self._on_search_progress)
        worker.finished_ok.connect(self._on_search_finished)
        worker.failed.connect(self._on_search_failed)
        worker.finished.connect(self._on_search_cleanup)
        self._search_worker = worker
        self._search_inputs_changed = False
        self.reaction_model.setEnabled(False)
        worker.start()

    def _cancel_search(self):
        if self._search_worker is not None:
            self._search_worker.cancel()

    def _on_search_progress(self, pct: int, text: str):
        self.progress.setValue(int(pct))
        self.lbl_progress.setText(text)

    def _on_search_finished(self, solution_obj):
        if self.variable_ei_active():
            return
        if self._search_inputs_changed:
            self.lbl_progress.setText("Resultado de búsqueda descartado: entradas modificadas durante la búsqueda.")
            return
        if not isinstance(solution_obj, OptimizerSolution):
            self._on_search_failed("La búsqueda devolvió un resultado inválido.")
            return
        solution = solution_obj
        self._apply_optimizer_solution(solution)
        self.progress.setValue(100)
        self.lbl_progress.setText("Búsqueda finalizada.")

    def _on_search_failed(self, message: str):
        self.lbl_progress.setText(f"Búsqueda detenida: {message}")

    def _on_search_cleanup(self):
        self.btn_cancel_search.setEnabled(False)
        self.btn_search.setEnabled(True)
        self.btn_search_best.setEnabled(True)
        self._search_worker = None
        self._update_search_availability()

    def _apply_optimizer_solution(self, solution: OptimizerSolution):
        self.tbl.blockSignals(True)
        point_loads = [ld for ld in solution.loads if isinstance(ld, PointForce)]
        dist_loads = [ld for ld in solution.loads if isinstance(ld, DistUniform)]
        moment_loads = [ld for ld in solution.loads if isinstance(ld, PointMoment)]
        point_idx = 0
        dist_idx = 0
        moment_idx = 0
        for row in range(self.tbl.rowCount()):
            load_type = self._type_combo(row).currentText()
            if load_type == "Puntual":
                if point_idx >= len(point_loads):
                    continue
                load = point_loads[point_idx]
                point_idx += 1
                _set_item(self.tbl, row, self.COL_MAG, numeric_text(load.value_user))
                _set_item(self.tbl, row, self.COL_POS, numeric_text(load.x_mm))
            elif load_type == "Distribuida":
                if dist_idx >= len(dist_loads):
                    continue
                load = dist_loads[dist_idx]
                dist_idx += 1
                center = float(load.x0_mm) + 0.5 * float(load.Lq_mm)
                total_p = float(load.q_user) * float(load.Lq_mm)
                _set_item(self.tbl, row, self.COL_MAG, numeric_text(total_p))
                _set_item(self.tbl, row, self.COL_POS, numeric_text(center))
                _set_item(self.tbl, row, self.COL_LEN, numeric_text(load.Lq_mm))
            else:
                if moment_idx >= len(moment_loads):
                    continue
                load = moment_loads[moment_idx]
                moment_idx += 1
                _set_item(self.tbl, row, self.COL_MAG, numeric_text(load.M_user_kgmm))
                _set_item(self.tbl, row, self.COL_POS, numeric_text(load.x_mm))
        self.tbl.blockSignals(False)

        if self.mode.currentIndex() == 1 and solution.x_t_mm is not None and solution.offset_mm is not None:
            self.x_t.setValue(float(solution.x_t_mm))
            self.offset.setValue(float(solution.offset_mm))

        self.recompute_now()
        if solution.notes:
            # Keep the diagnosis of the actually published solution, plus the
            # search counts/status. Do not replace it with an earlier candidate.
            self.note_label.setText(self.note_label.text() + "\n" + "\n".join(solution.notes[-2:]))
