# path: src/semi_beam/ui/main_window.py
from __future__ import annotations

from semi_beam.ui.number_presentation import ceil_text, reaction_notes_ui

import sys
import os
import tempfile
from datetime import datetime
from dataclasses import dataclass, field, replace
from math import isfinite
from pathlib import Path
from typing import List, Optional, Tuple, Dict, Any, Sequence

import matplotlib
matplotlib.use("QtAgg")
import matplotlib.pyplot as plt
from copy import deepcopy
from html import escape
from matplotlib.backends.backend_agg import FigureCanvasAgg
import numpy as np

from PySide6.QtCore import Qt, QTimer, QSignalBlocker
from PySide6.QtGui import QWheelEvent, QIcon, QColor, QBrush, QImage, QPainter
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QFormLayout,
    QLabel, QDoubleSpinBox, QPushButton, QTableWidget, QTableWidgetItem,
    QSizePolicy, QSplitter, QScrollArea, QTabWidget, QStackedWidget, QMessageBox, QFileDialog,
    QToolButton, QFrame, QComboBox, QDialog, QCheckBox, QGroupBox, QAbstractItemView, QLineEdit
)
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg

# Delegados numéricos (solo números / admite vacío)
from semi_beam.ui.numeric_delegate import (
    NullableFloatDelegate,
    FlexibleDoubleSpinBox,
    apply_table_readability_style,
    combo_cell_style,
    TABLE_INPUT_BG,
    TABLE_READONLY_BG,
    TABLE_TEXT_COLOR,
)

# ---- Dominio / motor / view ----
from semi_beam.domain.beam import Beam
from semi_beam.services.axis_lift_description import describe_axis_lift
from semi_beam.services.equivalent_load_description import describe_equivalent_load
from semi_beam.services.position_presentation import format_position_mm
from semi_beam.services.transfer_check import evaluate_transfer
from semi_beam.services.weight_traceability import TRACE_FIELDS, describe_weight_traceability
from semi_beam.domain.loads import PointForce, DistUniform, PointMoment
from semi_beam.domain.labels import p_index, next_free_p_index, to_internal_Fy, to_internal_w_up
from semi_beam.engine.normalize import normalize_inputs
from semi_beam.engine.constraints import input_dist_interval
from semi_beam.view.style import RenderStyle
from semi_beam.view.renderer_fbd import render_fbd

from semi_beam.domain.supports import FixedSupport, TandemSupport, DirectionalSupport
from semi_beam.domain.unknowns import UnknownUniformLoad
from semi_beam.domain.cases import BeamCase
from semi_beam.domain.results import EquilibriumResult
from semi_beam.engine.equilibrium import solve_equilibrium
from semi_beam.engine.reactions import ReactionsResult, solve_reactions_2support, solve_reactions_3support
from semi_beam.engine.reaction_admissibility import (
    ReactionAdmissibility, ReactionAssessment as ReactionLimitUsage,
    evaluate_reactions, evaluate_support_points, summary_lines as support_summary_lines,
)
from semi_beam.engine.deflection import compute_total_deflection
from semi_beam.services.deflection_scope import DeflectionUnavailable, historical_deflection_restriction
from semi_beam.engine.variable_ei import VariableEIResult
from semi_beam.engine.diagrams import build_V_M
from semi_beam.view.diagram_hover import DiagramHoverInspector, HoverCurve
from semi_beam.view.renderer_vm import render_shear, render_moment, render_deflection
from semi_beam.services.memoria_calculo_docx import (
    export_memoria_docx,
    MemoriaHeader,
    MemoriaCaso,
    MemoriaResultados,
    MemoriaSeccion,
)
from semi_beam.services.branding import ensure_calculeitor_icon
from semi_beam.services.study_storage import load_study_file, save_study_file, required_study_version, VARIABLE_EI_REACTION_MODEL
from semi_beam.sections.web_configuration import study_web_warnings, web_migration_notice

# ---- Verificador (TU UI anterior) ----
from semi_beam.ui.section_check_panel import SectionCheckPanel
from semi_beam.ui.tandem_position import TandemPositionControl, UndeterminedTandemReactions
from semi_beam.ui.memoria_header_dialog import MemoriaHeaderDialog
from semi_beam.ui.reactions_tab import SemiTrailerReactionsTab, VARIABLE_EI_MODEL_LABEL
from semi_beam.ui.numeric_delegate import ensure_no_rejected_edits
from semi_beam.ui.number_parsing import try_parse_user_float, numeric_text, NUMBER_INPUT_HELP
from semi_beam.ui.numeric_delegate import table_color, status_text_color, COLLAPSIBLE_STYLE, read_numeric_cell, finish_table_edit


# ============================================================
# Canvas
# ============================================================
class ResizeThrottledFigureCanvas(FigureCanvasQTAgg):
    """Throttle Agg resize draws while painting the last valid buffer."""

    RESIZE_DRAW_INTERVAL_MS = 200

    def __init__(self, figure):
        self._handling_resize_event = False
        self._resize_draw_pending = False
        self._resize_snapshot: Optional[QImage] = None
        super().__init__(figure)
        self._resize_draw_timer = QTimer(self)
        self._resize_draw_timer.setSingleShot(True)
        self._resize_draw_timer.timeout.connect(self._flush_resize_draw)

    def resizeEvent(self, event):
        if self._resize_snapshot is None:
            try:
                buffer = memoryview(self.buffer_rgba())
                snapshot = QImage(
                    buffer,
                    buffer.shape[1],
                    buffer.shape[0],
                    QImage.Format_RGBA8888,
                ).copy()
                snapshot.setDevicePixelRatio(self.device_pixel_ratio)
                self._resize_snapshot = snapshot
            except AttributeError:
                pass
        self._handling_resize_event = True
        try:
            super().resizeEvent(event)
        finally:
            self._handling_resize_event = False

    def paintEvent(self, event):
        if self._resize_snapshot is not None:
            painter = QPainter(self)
            try:
                painter.drawImage(self.rect(), self._resize_snapshot)
            finally:
                painter.end()
            return
        super().paintEvent(event)

    def draw(self):
        super().draw()
        self._resize_snapshot = None

    def draw_idle(self):
        timer = getattr(self, "_resize_draw_timer", None)
        if self._handling_resize_event and timer is not None:
            if timer.isActive():
                self._resize_draw_pending = True
                return
            self._resize_draw_pending = False
            super().draw_idle()
            timer.start(self.RESIZE_DRAW_INTERVAL_MS)
            return
        if timer is not None and timer.isActive():
            timer.stop()
        self._resize_draw_pending = False
        super().draw_idle()

    def _flush_resize_draw(self):
        if not self._resize_draw_pending:
            return
        self._resize_draw_pending = False
        super().draw_idle()
        self._resize_draw_timer.start(self.RESIZE_DRAW_INTERVAL_MS)


# ============================================================
# CollapsibleBox
# ============================================================
class CollapsibleBox(QWidget):
    def __init__(self, title: str, parent=None):
        super().__init__(parent)

        self._btn = QToolButton()
        self._btn.setText(title)
        self._btn.setCheckable(True)
        self._btn.setChecked(False)
        self._btn.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self._btn.setArrowType(Qt.RightArrow)  # arranque contraído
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

        # ✅ iniciar contraído (contenido oculto)
        self._content.setVisible(False)
        self._line.setVisible(False)

        self._btn.toggled.connect(self._on_toggled)

    def content_layout(self) -> QVBoxLayout:
        return self._content_layout

    def set_collapsed(self, collapsed: bool):
        self._btn.setChecked(not collapsed)  # toggled hará el resto

    def _on_toggled(self, checked: bool):
        self._content.setVisible(checked)
        self._line.setVisible(checked)
        self._btn.setArrowType(Qt.DownArrow if checked else Qt.RightArrow)


# ============================================================
# Utilidades
# ============================================================
def _set_item(tbl: QTableWidget, r: int, c: int, text: str):
    it = QTableWidgetItem(str(text))
    it.setTextAlignment(Qt.AlignCenter)
    tbl.setItem(r, c, it)


def _get_text(tbl: QTableWidget, r: int, c: int) -> str:
    it = tbl.item(r, c)
    return "" if it is None else (it.text() or "").strip()


def _try_float(s: str) -> Optional[float]:
    return try_parse_user_float(s)


def _spin_text(sp: QDoubleSpinBox) -> str:
    try:
        le = sp.lineEdit()
        if le is not None:
            value = sp.input_value()
            return numeric_text(value) if value is not None else (le.text() or "").strip()
    except Exception:
        pass
    return (sp.text() or "").strip()


def _spin_value_or_none(sp: QDoubleSpinBox) -> Optional[float]:
    return sp.input_value()


def _is_reaction_label(label: str) -> bool:
    l = (label or "").strip().upper()
    return l in {"RP1", "RP2", "RT", "RD"}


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


def _fmt_export(v, decimals: int = 2) -> str:
    """Formatea números para UI/texto. Tolerante a None (devuelve '-')."""
    if v is None:
        return "-"
    try:
        s = f"{float(v):.{decimals}f}"
    except Exception:
        return str(v)
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return s


def _fmt_plain(v, decimals=2):
    return ceil_text(v)


def format_position_ui(value):
    return ceil_text(value, grouped=True)


def _point_value(points: List[PointForce], label: str, default: float = 0.0) -> float:
    for pf in points:
        if pf.label == label:
            return float(pf.value_user)
    return float(default)




APP_VERSION = "3.0.0"
APP_TITLE_BASE = "Calculeitor - Acoplado / Semirremolque / Bitren"

DIRECTIONAL_OFFSET_MIN_MM = 2400.0
DIRECTIONAL_OFFSET_MAX_MM = 4000.0
MEMORIA_EXPORT_IMAGE_DPI = 220


# ============================================================
# Cache de sesión
# ============================================================
@dataclass
class SessionCache:
    beam_plot: Beam
    points: List[PointForce]
    dists: List[DistUniform]
    moms: List[PointMoment]
    note_text: str
    deflection_supports: Optional[Tuple[float, float]] = None
    memoria_header: dict = field(default_factory=dict)
    # Physical constraints of this solution, separate from applied point loads.
    active_supports: Tuple[Tuple[str, float], ...] = ()
    admissibility: Optional[ReactionAdmissibility] = None
    reactions_prescribed: bool = False
    # Presentation context only: the automatic load appended by solve_equilibrium.
    equivalent_q: Optional[DistUniform] = None
    # Text captured with this solution, shared by screen and DOCX (not persisted).
    position_summary: Tuple[str, ...] = ()


@dataclass(frozen=True)
class RealLoadCandidate:
    x_t_mm: float
    x_d_mm: Optional[float]
    reaction_result: ReactionsResult
    support_points: List[PointForce]
    lift_load: Optional[PointForce]
    max_usage_pct: float
    feasible: bool
    admissibility: ReactionAdmissibility


@dataclass(frozen=True)
class RealLoadSearchResult:
    candidate: RealLoadCandidate
    x_min_mm: float
    x_max_mm: float
    step_mm: float
    feasible_count: int
    candidate_count: int
    limiting_label: Optional[str]
    incompatible_count: int = 0
    overloaded_count: int = 0
    unaccredited_count: int = 0


# ============================================================
# Un TAB completo (estado independiente)
# ============================================================
class UnitTab(QWidget):
    COL_TYPE = 0
    COL_MAG = 1
    COL_POS = 2
    COL_LEN = 3

    LOAD_TYPES = ["Puntual", "Distribuida", "Momento"]
    LOAD_MODE_EQUIVALENT = "Carga distribuida equivalente"
    LOAD_MODE_REAL = "Cargas reales"

    def __init__(self, title: str, *, is_bitren: bool = False, is_acoplado: bool = False):
        super().__init__()
        self.title = title
        self.is_bitren = is_bitren
        self.is_acoplado = is_acoplado

        self._cached: Optional[SessionCache] = None
        self._last_diag = None
        self._view_mode = "inputs"
        self.working_xt = None
        self._equivalent_base = None
        self._equivalent_signature = None
        self._working_solution = None
        self._position_search = None
        self._position_origin = "working"
        self._preview_pending = False
        self._motor_editors = set()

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

        # ==========================
        # Collapsible: Motor
        # ==========================
        motor_box = CollapsibleBox("Cálculo de equilibrio y posición de tándem")
        self._all_boxes.append(motor_box)
        root.addWidget(motor_box)
        motor_v = motor_box.content_layout()

        formw = QWidget()
        form = QFormLayout(formw)
        form.setRowWrapPolicy(QFormLayout.WrapAllRows)
        form.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)

        # --- Selectores de configuración ---
        self.cmb_semi_tipo = QComboBox()
        self.cmb_semi_tipo.addItems(["Escalado", "Estándar"])
        self.cmb_semi_tipo.setVisible(not self.is_acoplado and not self.is_bitren)  # solo semirremolque

        self.cmb_config = QComboBox()
        self.cmb_load_mode = QComboBox()
        self.cmb_load_mode.addItems([self.LOAD_MODE_EQUIVALENT, self.LOAD_MODE_REAL])
        self.chk_axis_lift = QCheckBox("Levante de eje")

        # --- Entradas motor comunes ---
        self.Lc = FlexibleDoubleSpinBox()
        self._setup_motor_spin(self.Lc, minv=1.0, maxv=1e12, decimals=2, step=50.0)

        self.x_front_or_kp = FlexibleDoubleSpinBox()
        self._setup_motor_spin(self.x_front_or_kp, minv=0.0, maxv=1e12, decimals=2, step=50.0)

        self.R_front_or_kp = FlexibleDoubleSpinBox()
        self._setup_motor_spin(self.R_front_or_kp, minv=0.0, maxv=1e12, decimals=2, step=50.0)
        self.R_front_or_kp.setToolTip("En Cargas reales se usa como limite admisible; en carga equivalente se usa como reaccion de entrada.")

        self.Rt = FlexibleDoubleSpinBox()
        self._setup_motor_spin(self.Rt, minv=0.0, maxv=1e12, decimals=2, step=50.0)
        self.Rt.setToolTip("En Cargas reales se usa como limite admisible; en carga equivalente se usa como reaccion de entrada.")

        # Direccional (solo semirremolque)
        self.Rd = FlexibleDoubleSpinBox()
        self._setup_motor_spin(self.Rd, minv=-1e12, maxv=1e12, decimals=2, step=50.0)
        self.Rd.setToolTip("En Cargas reales se usa como limite admisible de direccional; en carga equivalente se usa como reaccion de entrada.")

        self.dir_offset = FlexibleDoubleSpinBox()
        self._setup_motor_spin(
            self.dir_offset,
            minv=DIRECTIONAL_OFFSET_MIN_MM,
            maxv=DIRECTIONAL_OFFSET_MAX_MM,
            decimals=1,
            step=25.0,
        )
        self.dir_offset.setToolTip(
            "Distancia desde el segundo eje al direccional (2400 a 4000 mm). "
            "El resumen indica también la distancia del direccional al centro del grupo."
        )

        # Bitren Rp2
        self.x_rp2_rel = FlexibleDoubleSpinBox()
        self._setup_motor_spin(self.x_rp2_rel, minv=0.0, maxv=1e12, decimals=2, step=50.0)

        self.Rp2 = FlexibleDoubleSpinBox()
        self._setup_motor_spin(self.Rp2, minv=0.0, maxv=1e12, decimals=2, step=50.0)
        self.Rp2.setToolTip("En Bitren se conserva como carga conocida descendente; no es apoyo ni capacidad independiente.")

        # Labels según tab
        if self.is_acoplado:
            lbl_x = "Posición de tren delantero [mm]:"
            lbl_r = "Reacción en tren delantero [Kg] (UP+):"
        else:
            lbl_x = "Posición de perno rey [mm]:"
            lbl_r = "Reacción en perno rey [Kg] (UP+):"

        # Layout
        form.addRow("Largo carrozable [mm]:", self.Lc)

        if (not self.is_acoplado) and (not self.is_bitren):
            form.addRow("Tipo de semirremolque:", self.cmb_semi_tipo)

        form.addRow("Configuración de ejes:", self.cmb_config)
        form.addRow("Modo de carga:", self.cmb_load_mode)
        form.addRow("Simulación de levante:", self.chk_axis_lift)

        form.addRow(lbl_x, self.x_front_or_kp)
        form.addRow(lbl_r, self.R_front_or_kp)
        form.addRow("Reacción en tándem [Kg] (UP+):", self.Rt)

        if (not self.is_acoplado) and (not self.is_bitren):
            form.addRow("Reacción en direccional [Kg] (UP+):", self.Rd)
            form.addRow("Offset direccional desde 2º eje [mm]:", self.dir_offset)

        self._reaction_input_labels = {
            self.R_front_or_kp: (form.labelForField(self.R_front_or_kp),
                                "tren delantero" if self.is_acoplado else "perno rey"),
            self.Rt: (form.labelForField(self.Rt), "tándem"),
        }
        if not self.is_acoplado and not self.is_bitren:
            self._reaction_input_labels[self.Rd] = (form.labelForField(self.Rd), "direccional")
        self.cmb_load_mode.currentIndexChanged.connect(self._update_reaction_input_labels)
        self._update_reaction_input_labels()

        if self.is_bitren:
            form.addRow("x_Rp2 relativo a L [mm]:", self.x_rp2_rel)
            form.addRow("Rp2 [Kg] (DOWN+):", self.Rp2)

        # Existing manual declarations survive round-trip/export but are not inputs.
        self.design_context_fields = {}
        for key in TRACE_FIELDS:
            editor = QLineEdit(self)
            editor.hide()
            self.design_context_fields[key] = editor
        # Preserve saved coupling data without creating controls in the form.
        self._hitch_context = dict.fromkeys(
            ("hitch_maximum", "hitch_unit", "hitch_source", "hitch_condition"), ""
        ) if self.is_bitren else {}

        btns = QHBoxLayout()
        self.btn_solve = QPushButton("Resolver equilibrio")
        btns.addWidget(self.btn_solve)
        btns.addStretch(1)
        form.addRow(btns)
        self.tandem_position = TandemPositionControl(self)
        form.addRow(self.tandem_position)
        self.btn_solve.setToolTip("Solicitar una nueva posición sugerida con el método de equilibrio actual.")

        motor_v.addWidget(formw)

        # Inicializar opciones de config
        self._populate_configs()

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
        self.btn_add_load = QPushButton("Agregar carga")
        self.btn_del_load = QPushButton("Eliminar seleccionadas")
        load_btns.addWidget(self.btn_add_load)
        load_btns.addWidget(self.btn_del_load)
        load_btns.addStretch(1)
        load_lay.addLayout(load_btns)
        root.addWidget(load_box)

        # ==========================
        # Collapsible: Verificador
        # ==========================
        s_box = CollapsibleBox("Verificación de sección a flexión")
        self._all_boxes.append(s_box)
        root.addWidget(s_box)
        s_v = s_box.content_layout()

        self.section_panel = SectionCheckPanel()
        s_v.addWidget(self.section_panel)

        self.chk_show_deflection = QCheckBox("Mostrar deformada")
        self.chk_show_deflection.setChecked(True)
        self.lbl_defl_e = QLabel("21000 kg/mm²")
        self.lbl_defl_e.setTextInteractionFlags(Qt.TextSelectableByMouse | Qt.TextSelectableByKeyboard)
        self.lbl_deflection = QLabel("Convexidad L/2: +30 mm\nvmin total: -\nUtilizado: - / 60 mm\nEstado: -")
        self.lbl_deflection.setWordWrap(True)
        self.lbl_deflection.setTextInteractionFlags(Qt.TextSelectableByMouse | Qt.TextSelectableByKeyboard)

        # Keep diagnostic consumers intact without a Notes block in the form.
        self._diagnostic_container = QWidget(self)
        self._diagnostic_container.hide()
        self.note_label = QLabel("(sin notas)", self._diagnostic_container)
        self.note_label.setWordWrap(True)
        self.note_label.setTextInteractionFlags(Qt.TextSelectableByMouse | Qt.TextSelectableByKeyboard)
        self.lbl_reaction_limits = QLabel("", self._diagnostic_container)
        self.lbl_reaction_limits.setWordWrap(True)
        self.lbl_reaction_limits.setTextFormat(Qt.RichText)
        self.lbl_reaction_limits.setTextInteractionFlags(Qt.TextSelectableByMouse | Qt.TextSelectableByKeyboard)
        self.lbl_reaction_limits.setVisible(False)

        root.addStretch(1)

        # Señales tabla de cargas
        self.btn_add_load.clicked.connect(self._add_load_row)
        self.btn_del_load.clicked.connect(self._remove_selected_rows)
        self.tbl.cellChanged.connect(lambda *_: None)

        # Señales config (autocompletar reacciones)
        self.cmb_config.currentIndexChanged.connect(lambda _i: self._apply_config_defaults())
        self.cmb_config.activated.connect(lambda _i: self._apply_config_defaults())
        self.cmb_semi_tipo.currentIndexChanged.connect(lambda _i: self._populate_configs())
        self.cmb_load_mode.currentIndexChanged.connect(lambda _i: self._update_axis_lift_help())
        self.chk_axis_lift.toggled.connect(lambda _checked: self._update_axis_lift_help())

        # aplicar defaults iniciales
        self._clear_motor_inputs()
        self.x_front_or_kp.setValue(0.0)
        self.R_front_or_kp.setValue(0.0)

        # ✅ Asegurar que TODOS los CollapsibleBox del tab arranquen contraídos
        for b in self._all_boxes:
            b.set_collapsed(True)

    # -------------------
    # Helpers de inputs
    # -------------------
    def _update_reaction_input_labels(self, *_):
        kind = "Máximo admisible" if self.uses_real_loads_mode() else "Reacción prescrita"
        for label, name in self._reaction_input_labels.values():
            label.setText(f"{kind} en {name} [kgf]:")

    def _setup_motor_spin(self, sp: QDoubleSpinBox, *, minv: float, maxv: float, decimals: int, step: float):
        sp.setRange(float(minv), float(maxv))
        sp.setDecimals(int(decimals))
        sp.setSingleStep(float(step))
        sp.setKeyboardTracking(False)
        sp.setSpecialValueText("")
        sp.setValue(float(minv))
        sp.editingFinished.connect(lambda s=sp: self._normalize_spin_editor_text(s))

    def _normalize_spin_editor_text(self, sp: QDoubleSpinBox):
        sp.lineEdit().setModified(False)
        value = _spin_value_or_none(sp)
        if value is None:
            return
        sp.setValue(value)

    def _set_spin_blank(self, sp: QDoubleSpinBox):
        sp.setValue(float(sp.minimum()))
        try:
            le = sp.lineEdit()
            if le is not None:
                le.clear()
        except Exception:
            pass

    def _clear_motor_inputs(self):
        for sp in (self.Lc, self.x_front_or_kp, self.R_front_or_kp, self.Rt, self.Rd, self.dir_offset, self.x_rp2_rel, self.Rp2):
            self._set_spin_blank(sp)
        self._apply_config_defaults()

    def _config_uses_directional(self) -> bool:
        cfg = (self.cmb_config.currentText() or "").strip()
        compact = cfg.replace(" ", "")
        return (not self.is_acoplado) and (not self.is_bitren) and any(marker in compact for marker in ("1+2", "1+3", "1+1+1"))

    def _axis_lift_mode(self) -> Optional[Tuple[str, str, float]]:
        cfg = (self.cmb_config.currentText() or "").strip()
        compact = cfg.replace(" ", "")
        if self._config_uses_directional():
            return ("directional", "Levantar direccional", 1300.0)
        if cfg.startswith("2 ejes") or cfg.startswith("3 ejes"):
            return ("first_axle", "Levantar primer eje", 1200.0)
        return None

    def _apply_axis_lift_ui(self):
        mode = self._axis_lift_mode()
        if mode is None:
            self.chk_axis_lift.blockSignals(True)
            self.chk_axis_lift.setChecked(False)
            self.chk_axis_lift.blockSignals(False)
            self.chk_axis_lift.setText("Levante de eje no aplicable")
            self.chk_axis_lift.setEnabled(False)
            self._update_axis_lift_help()
            return
        _kind, label, kg = mode
        self.chk_axis_lift.setText(f"{label} ({_fmt_plain(kg, 0)} kg automaticos)")
        self.chk_axis_lift.setEnabled(True)
        self._update_axis_lift_help()

    def axis_lift_context_description(self) -> str:
        mode = self._axis_lift_mode()
        return describe_axis_lift(
            mode[0] if mode is not None else None,
            enabled=self.axis_lift_enabled(), real_loads=self.uses_real_loads_mode(),
        )

    def _update_axis_lift_help(self):
        self.chk_axis_lift.setToolTip(self.axis_lift_context_description())

    def axis_lift_enabled(self) -> bool:
        return bool(self.chk_axis_lift.isEnabled() and self.chk_axis_lift.isChecked())

    def _first_axle_offset_from_tandem_center(self) -> float:
        cfg = (self.cmb_config.currentText() or "").strip()
        if cfg.startswith("2 ejes"):
            return 625.0
        if cfg.startswith("3 ejes"):
            return 1250.0
        return 0.0

    def _directional_second_axis_offset_from_tandem_center(self) -> float:
        cfg = (self.cmb_config.currentText() or "").strip().replace(" ", "")
        if "1+2" in cfg:
            return 625.0
        if "1+3" in cfg:
            return 1250.0
        if "1+1+1" in cfg:
            return 1225.0
        return 0.0

    def directional_offset_from_second_axis(self) -> Optional[float]:
        value = _spin_value_or_none(self.dir_offset)
        if value is None:
            return None
        return float(value)

    def directional_offset_for_solver(self) -> Optional[float]:
        value = self.directional_offset_from_second_axis()
        if value is None:
            return None
        return float(value) + self._directional_second_axis_offset_from_tandem_center()

    def axis_lift_load(self, *, x_t_mm: float, x_d_mm: Optional[float]) -> Optional[PointForce]:
        if not self.axis_lift_enabled():
            return None
        mode = self._axis_lift_mode()
        if mode is None:
            return None
        kind, _label, kg = mode
        if kind == "directional":
            if x_d_mm is None:
                return None
            x_mm = float(x_d_mm)
            label = "P_levante_direccional"
        elif self.is_acoplado:
            x_front = _spin_value_or_none(self.x_front_or_kp)
            if x_front is None:
                return None
            x_mm = float(x_front)
            label = "P_levante_primer_eje"
        else:
            x_mm = float(x_t_mm) - self._first_axle_offset_from_tandem_center()
            label = "P_levante_primer_eje"
        return PointForce(label=label, x_mm=x_mm, value_user=kg)

    def axis_lift_description(self, *, x_t_mm: float, x_d_mm: Optional[float]) -> str:
        load = self.axis_lift_load(x_t_mm=x_t_mm, x_d_mm=x_d_mm)
        mode = self._axis_lift_mode()
        context = self.axis_lift_context_description()
        if load is None or mode is None:
            return context
        _kind, label, _kg = mode
        return (
            f"{label}: carga puntual descendente automatica de {_fmt_plain(load.value_user, 0)} kg "
            f"en x={_fmt_plain(load.x_mm, 0)} mm. {context}"
        )

    def _apply_motor_enablement(self):
        uses_dir = self._config_uses_directional()
        if self.is_acoplado:
            uses_dir = False

        self.Rd.setEnabled(uses_dir)
        self.dir_offset.setEnabled(uses_dir)
        if not uses_dir:
            self._set_spin_blank(self.Rd)
            self._set_spin_blank(self.dir_offset)

        if self.is_bitren:
            self.x_rp2_rel.setEnabled(True)
            self.Rp2.setEnabled(True)
        else:
            self.x_rp2_rel.setEnabled(False)
            self.Rp2.setEnabled(False)
        self._apply_axis_lift_ui()

    def reaction_limit_values(self) -> Dict[str, Optional[float]]:
        limits: Dict[str, Optional[float]] = {
            "Rp1": _spin_value_or_none(self.R_front_or_kp),
            "Rt": _spin_value_or_none(self.Rt),
        }
        if self._config_uses_directional():
            limits["Rd"] = _spin_value_or_none(self.Rd)
        if self.is_bitren:
            limits["Rp2"] = _spin_value_or_none(self.Rp2)
        return limits

    def set_reaction_limit_summary(self, usages: Sequence[ReactionLimitUsage]) -> None:
        if not usages:
            self.lbl_reaction_limits.clear()
            self.lbl_reaction_limits.setVisible(False)
            return
        assessment = ReactionAdmissibility(tuple(usages))
        lines = support_summary_lines(assessment, fmt=ceil_text)
        colored = [escape(lines[0])]
        for row in assessment.supports:
            color = "#0A7F2E" if row.admissible else "#B00020" if row.direction == "downward" or row.exceeded else "#805500"
            colored.append(f'<span style="color:{status_text_color(color)};">{escape(row.description(fmt=ceil_text))}</span>')
        colored.extend(escape(line) for line in lines[1 + len(assessment.supports):])
        self.lbl_reaction_limits.setText("<br>".join(colored))
        self.lbl_reaction_limits.setVisible(True)

    def _validate_required_inputs(self) -> List[str]:
        errors: List[str] = []

        required_motor: List[Tuple[str, QDoubleSpinBox]] = [
            ("Largo carrozable [mm]", self.Lc),
            ("Posición de perno/tren delantero [mm]", self.x_front_or_kp),
            ("Reacción en perno/tren delantero [Kg]", self.R_front_or_kp),
            ("Reacción en tándem Rt [Kg]", self.Rt),
        ]
        if self._config_uses_directional():
            required_motor.extend([
                ("Reacción en direccional Rd [Kg]", self.Rd),
                ("Offset direccional desde 2º eje [mm]", self.dir_offset),
            ])
        if self.is_bitren:
            required_motor.extend([
                ("x_Rp2 relativo a L [mm]", self.x_rp2_rel),
                ("Rp2 [Kg]", self.Rp2),
            ])

        for label, sp in required_motor:
            v = _spin_value_or_none(sp)
            if v is None:
                errors.append(f"Complete o corrija el campo: {label}. "
                              f"Rango entre {ceil_text(sp.minimum())} y {ceil_text(sp.maximum())}. {NUMBER_INPUT_HELP}")

        lc = _spin_value_or_none(self.Lc)
        if lc is not None and lc <= 0:
            errors.append("El largo carrozable debe ser mayor a 0.")

        if self._config_uses_directional():
            dir_offset = self.directional_offset_from_second_axis()
            if dir_offset is not None and not (DIRECTIONAL_OFFSET_MIN_MM <= dir_offset <= DIRECTIONAL_OFFSET_MAX_MM):
                errors.append("El offset direccional desde 2º eje debe estar entre 2400 y 4000 mm.")

        _points, _dists, _moms, load_errors = self._build_loads_from_table()
        errors.extend(load_errors)
        errors.extend(self.section_panel.numeric_input_errors())

        if self.is_bitren:
            raw = self.design_context()["hitch_maximum"]
            if raw and try_parse_user_float(raw, allow_negative=False) is None:
                errors.append("Corrija Máximo vertical del enganche posterior [kgf]. " + NUMBER_INPUT_HELP)

        return errors

    def design_context(self):
        return {**{key: editor.text().strip() for key, editor in self.design_context_fields.items()},
                **{key: value.strip() for key, value in self._hitch_context.items()}}

    def transfer_check(self, points, *, context=None):
        if not self.is_bitren:
            return None
        values = self.design_context() if context is None else context
        return evaluate_transfer(
            _point_value(points, "Rp2"),
            try_parse_user_float(values["hitch_maximum"], allow_negative=False),
            unit=values["hitch_unit"], source=values["hitch_source"], condition=values["hitch_condition"])

    def weight_traceability(self, cache, *, context=None, fmt=_fmt_plain):
        supports = {label for label, _ in cache.active_supports}
        return describe_weight_traceability(self.design_context() if context is None else context,
            [p for p in cache.points if p.label not in supports], cache.dists,
            automatic_q=cache.equivalent_q, fmt=fmt)

    def _set_item_editable(self, row: int, col: int, editable: bool):
        it = self.tbl.item(row, col)
        if it is None:
            was_blocked = self.tbl.blockSignals(True)
            try:
                _set_item(self.tbl, row, col, "")
            finally:
                self.tbl.blockSignals(was_blocked)
            it = self.tbl.item(row, col)
        if it is None:
            return
        flags = it.flags()
        if editable:
            flags |= Qt.ItemIsEditable
        else:
            flags &= ~Qt.ItemIsEditable
        it.setFlags(flags)
        bg = TABLE_INPUT_BG if editable else TABLE_READONLY_BG
        it.setBackground(QBrush(QColor(table_color(bg))))
        it.setForeground(QBrush(QColor(table_color(TABLE_TEXT_COLOR))))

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

    def _load_row_dicts(self) -> List[Dict[str, str]]:
        rows: List[Dict[str, str]] = []
        for row in range(self.tbl.rowCount()):
            rows.append(
                {
                    "type": self._type_combo(row).currentText(),
                    "magnitude": _get_text(self.tbl, row, self.COL_MAG),
                    "position": _get_text(self.tbl, row, self.COL_POS),
                    "length": _get_text(self.tbl, row, self.COL_LEN),
                }
            )
        return rows

    def _set_load_rows(self, rows: Any) -> None:
        self.tbl.blockSignals(True)
        try:
            self.tbl.setRowCount(0)
            if not isinstance(rows, list):
                return
            for load in rows:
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

    # -------------------
    # Configs por tab
    # -------------------
    def _populate_configs(self):
        self.cmb_config.blockSignals(True)
        self.cmb_config.clear()

        if self.is_acoplado:
            self.cmb_config.addItems([
                "2 ejes — 9200 / 9200",
                "3 ejes — 9200 / 15800",
                "4 ejes conv — 15800 / 15800",
                "4 ejes neum — 16700 / 16700",
            ])
            self.cmb_config.setCurrentIndex(0)

        elif self.is_bitren:
            self.cmb_config.addItems([
                "3 ejes — Rt 22200",
            ])
            self.cmb_config.setCurrentIndex(0)

        else:
            # Semirremolque: Escalado o Estándar
            tipo = self.cmb_semi_tipo.currentText().strip()
            if tipo == "Escalado":
                self.cmb_config.addItems([
                    "2 ejes — Rt 15800",
                    "3 ejes conv — Rt 22200",
                    "3 ejes neum — Rt 23475",
                    "1 + 2 ejes — Rd 9200 (offset 3075) + Rt 15800",
                    "1 + 1 + 1 ejes — Rd 9200 (offset 2450) + Rt 18800",
                    "1 + 3 ejes — Rd 9200 (offset 3700) + Rt 22200",
                ])
                self.cmb_config.setCurrentIndex(0)
            else:
                self.cmb_config.addItems([
                    "1 eje — Rt 9400",
                    "2 ejes — Rt 15800",
                    "3 ejes conv — Rt 22200",
                    "3 ejes neum — Rt 23475",
                    "1 + 2 ejes — Rd 9200 (offset 3075) + Rt 15800",
                    "1 + 1 + 1 ejes — Rd 9200 (offset 2450) + Rt 18800",
                ])
                self.cmb_config.setCurrentIndex(0)

        # Keep historical configuration identifiers in .sbeam, while removing
        # preset offsets from display: the editable field owns the current value.
        for index in range(self.cmb_config.count()):
            identifier = self.cmb_config.itemText(index)
            display = identifier
            for offset in ("3075", "2450", "3700"):
                display = display.replace(f" (offset {offset})", "")
            self.cmb_config.setItemData(index, identifier)
            self.cmb_config.setItemText(index, display)
        self.cmb_config.blockSignals(False)
        self._apply_config_defaults()

    def _apply_config_defaults(self):
        cfg = self.cmb_config.currentText()

        if self.is_acoplado:
            if cfg.startswith("2 ejes"):
                self.R_front_or_kp.setValue(9200.0)
                self.Rt.setValue(9200.0)
            elif cfg.startswith("3 ejes"):
                self.R_front_or_kp.setValue(9200.0)
                self.Rt.setValue(15800.0)
            elif cfg.startswith("4 ejes conv"):
                self.R_front_or_kp.setValue(15800.0)
                self.Rt.setValue(15800.0)
            elif cfg.startswith("4 ejes neum"):
                self.R_front_or_kp.setValue(16700.0)
                self.Rt.setValue(16700.0)
            self.Rd.setValue(0.0)

        elif self.is_bitren:
            self.R_front_or_kp.setValue(14500.0)
            self.Rt.setValue(22200.0)
            self.Rd.setValue(0.0)

        else:
            tipo = self.cmb_semi_tipo.currentText().strip()
            compact_cfg = cfg.replace(" ", "")
            self.R_front_or_kp.setValue(15000.0 if tipo == "Escalado" else 9000.0)

            if "1+2" in compact_cfg or "1+1+1" in compact_cfg:
                if "1+1+1" in compact_cfg:
                    self.Rd.setValue(9200.0)
                    self.dir_offset.setValue(2450.0)
                    self.Rt.setValue(18800.0)
                else:
                    self.Rd.setValue(9200.0)
                    self.dir_offset.setValue(3075.0)
                    self.Rt.setValue(15800.0)
            elif "1+3" in compact_cfg:
                self.Rd.setValue(9200.0)
                self.dir_offset.setValue(3700.0)
                self.Rt.setValue(22200.0)
            else:
                self.Rd.setValue(0.0)
                if "Rt 23475" in cfg:
                    self.Rt.setValue(23475.0)
                elif "Rt 22200" in cfg:
                    self.Rt.setValue(22200.0)
                elif "Rt 15800" in cfg:
                    self.Rt.setValue(15800.0)
                elif "Rt 9400" in cfg:
                    self.Rt.setValue(9400.0)
                elif "Rt 9200" in cfg:
                    self.Rt.setValue(9200.0)

        self._apply_motor_enablement()

    # ---- parsing entradas
    def _build_loads_from_table(self) -> Tuple[List[PointForce], List[DistUniform], List[PointMoment], List[str]]:
        points: List[PointForce] = []
        dists: List[DistUniform] = []
        moms: List[PointMoment] = []
        errors: List[str] = []
        p_count = 0
        d_count = 0
        m_count = 0

        for row in range(self.tbl.rowCount()):
            load_type = self._type_combo(row).currentText()
            mag = read_numeric_cell(self.tbl, row, self.COL_MAG)
            pos = read_numeric_cell(self.tbl, row, self.COL_POS)
            length = read_numeric_cell(self.tbl, row, self.COL_LEN)

            if mag is None or pos is None:
                errors.append(f"Cargas fila {row + 1}: complete o corrija magnitud y posición. {NUMBER_INPUT_HELP}")
                continue
            if float(pos) < 0.0:
                errors.append(f"Cargas fila {row + 1}: la posición no puede ser negativa.")
                continue

            if load_type == "Puntual":
                p_count += 1
                points.append(PointForce(label=f"P{p_count}", x_mm=float(pos), value_user=float(mag)))
            elif load_type == "Momento":
                m_count += 1
                moms.append(PointMoment(label=f"M{m_count}", x_mm=float(pos), M_user_kgmm=float(mag)))
            elif load_type == "Distribuida":
                if length is None or length <= 0.0:
                    errors.append(f"Cargas fila {row + 1}: la distribuida requiere longitud > 0.")
                    continue
                try:
                    x1, _ = input_dist_interval(float(pos), float(length))
                except Exception as exc:
                    errors.append(f"Cargas fila {row + 1}: {exc}")
                    continue
                d_count += 1
                # Each row is an independent force; overlapping spans add.
                dists.append(DistUniform(label=f"q{d_count}", x0_mm=x1, Lq_mm=float(length), q_user=float(mag) / float(length)))

        return points, dists, moms, errors

    def parse_inputs(self) -> Tuple[Beam, List[PointForce], List[DistUniform], List[PointMoment], List[str]]:
        notes: List[str] = []
        Lc = _spin_value_or_none(self.Lc)
        if Lc is None:
            raise ValueError("VALIDACION: complete 'Largo carrozable [mm]'.")
        beam = Beam(L_mm=Lc)
        points, dists, moms, load_errors = self._build_loads_from_table()
        if load_errors:
            raise ValueError("VALIDACION: " + "\n".join(load_errors))
        return beam, points, dists, moms, notes

    def set_cache(self, cache: Optional[SessionCache]):
        if cache is None:
            self.set_reaction_limit_summary([])
            self.set_note("Sin solución vigente: entradas modificadas o incompletas.")
        self._cached = cache

    def get_cache(self) -> Optional[SessionCache]:
        return self._cached

    def set_note(self, text: str):
        self.note_label.setText(text)

    def set_diag(self, diag):
        self._last_diag = diag
        self.section_panel.set_beam_context(
            largo_viga_mm=_spin_value_or_none(self.Lc),
            posicion_perno_mm=_spin_value_or_none(self.x_front_or_kp),
        )
        if diag is None:
            self.section_panel.set_moment_provider(None)
            self.section_panel.set_shear_provider(None)
            self.section_panel.set_deflection_context(None)
            self.section_panel.clear_results_only(clear_moments_if_no_provider=True)
            self.clear_deflection_summary()
        else:
            self.section_panel.set_moment_provider(lambda x_mm: float(diag.eval_M(float(x_mm))) / 10.0)
            self.section_panel.set_shear_provider(lambda x_mm: float(diag.eval_V(float(x_mm))))
            cache = self.get_cache()
            if cache is not None and self.view_mode() == "solved":
                # Bitren's solved beam ends at x_t + 2070, not at input Lc.
                self.section_panel.set_longitudinal_context(diag, domain_mm=(0.0, float(cache.beam_plot.L_mm)))
            self.section_panel.clear_results_only()
            self.section_panel.refresh_results_from_context()

    def get_diag(self):
        return self._last_diag

    def set_view_mode(self, mode: str):
        self._view_mode = "solved" if str(mode).strip().lower() == "solved" else "inputs"

    def view_mode(self) -> str:
        return self._view_mode

    def load_mode(self) -> str:
        text = self.cmb_load_mode.currentText()
        if text == self.LOAD_MODE_REAL:
            return self.LOAD_MODE_REAL
        return self.LOAD_MODE_EQUIVALENT

    def uses_real_loads_mode(self) -> bool:
        return self.load_mode() == self.LOAD_MODE_REAL

    def deflection_enabled(self) -> bool:
        self.chk_show_deflection.setChecked(True)
        return True

    def deflection_params(self) -> Optional[float]:
        return 2.1e4

    def deflection_supports(self) -> Optional[Tuple[float, float]]:
        cache = self.get_cache()
        if cache is None:
            return None
        return cache.deflection_supports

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

    def export_state(self) -> Dict[str, Any]:
        load_rows = self._load_row_dicts()

        legacy_points: List[List[str]] = []
        legacy_dists: List[List[str]] = []
        legacy_moms: List[List[str]] = []
        p_count = 0
        q_count = 0
        m_count = 0
        for load in load_rows:
            load_type = load.get("type", "Puntual")
            mag = load.get("magnitude", "")
            pos = load.get("position", "")
            length = load.get("length", "")
            if load_type == "Puntual":
                p_count += 1
                legacy_points.append([f"P{p_count}", pos, mag])
            elif load_type == "Distribuida":
                q_count += 1
                total = _try_float(mag)
                Lq = _try_float(length)
                center = _try_float(pos)
                q_text = ""
                x0_text = pos
                if total is not None and Lq is not None and Lq > 0.0:
                    q_text = numeric_text(float(total) / float(Lq)).removesuffix(".0")
                if center is not None and Lq is not None:
                    x0_text = numeric_text(float(center) - (float(Lq) / 2.0)).removesuffix(".0")
                legacy_dists.append([f"q{q_count}", x0_text, length, q_text])
            elif load_type == "Momento":
                m_count += 1
                legacy_moms.append([f"M{m_count}", pos, mag])

        return {
            "working_xt_mm": self.working_xt,
            "design_context": self.design_context(),
            "semi_tipo": self.cmb_semi_tipo.currentText() if hasattr(self, "cmb_semi_tipo") else None,
            "config_text": self.cmb_config.currentData() or self.cmb_config.currentText(),
            "load_mode": self.load_mode(),
            "motor_inputs": {
                "Lc": _spin_text(self.Lc),
                "x_front_or_kp": _spin_text(self.x_front_or_kp),
                "R_front_or_kp": _spin_text(self.R_front_or_kp),
                "Rt": _spin_text(self.Rt),
                "Rd": _spin_text(self.Rd),
                "dir_offset": _spin_text(self.dir_offset),
                "x_rp2_rel": _spin_text(self.x_rp2_rel),
                "Rp2": _spin_text(self.Rp2),
            },
            "show_deflection": True,
            "axis_lift_enabled": self.axis_lift_enabled(),
            "view_mode": self.view_mode(),
            "loads": load_rows,
            "tbl_points": legacy_points,
            "tbl_dists": legacy_dists,
            "tbl_moms": legacy_moms,
            "section_panel": self.section_panel.export_state(),
        }

    def import_state(self, state: Optional[Dict[str, Any]]) -> None:
        self._motor_editors.clear()
        self.working_xt = None
        self._equivalent_base = None
        self._equivalent_signature = None
        self._working_solution = None
        self._preview_pending = False
        self._position_search = None
        self._position_origin = "working"
        self.tandem_position.refresh(None, 0.0, 1.0)
        if not isinstance(state, dict):
            self._hitch_context = dict.fromkeys(self._hitch_context, "")
            for editor in self.design_context_fields.values():
                editor.clear()
            self.set_cache(None)
            self.set_diag(None)
            self.tandem_position.status.setText("Sin posición de trabajo guardada para esta unidad.")
            return

        def _set_combo_text(cmb: QComboBox, text: Any) -> None:
            if text is None:
                return
            idx = cmb.findText(str(text))
            if idx < 0 and cmb is self.cmb_config:
                idx = cmb.findData(str(text))
            if idx >= 0:
                cmb.setCurrentIndex(idx)

        def _set_spin_from_text(sp: QDoubleSpinBox, text: Any) -> None:
            raw = numeric_text(text)
            if not raw.strip():
                sp.setValue(float(sp.minimum()))
                line_edit = sp.lineEdit()
                if line_edit is not None:
                    line_edit.clear()
                return
            value = try_parse_user_float(raw, allow_negative=float(sp.minimum()) < 0.0)
            if value is None or not sp.minimum() <= value <= sp.maximum():
                line_edit = sp.lineEdit()
                if line_edit is not None:
                    line_edit.setText(raw)
                return
            try:
                sp.setValue(float(value))
            except Exception:
                pass

        def _legacy_load_rows(state_in: Dict[str, Any]) -> List[Dict[str, str]]:
            rows: List[Dict[str, str]] = []
            for values in state_in.get("tbl_points") or []:
                if not isinstance(values, list):
                    continue
                rows.append({
                    "type": "Puntual",
                    "magnitude": numeric_text(values[2]) if len(values) > 2 else "",
                    "position": numeric_text(values[1]) if len(values) > 1 else "",
                    "length": "",
                })
            for values in state_in.get("tbl_dists") or []:
                if not isinstance(values, list):
                    continue
                x0 = _try_float(numeric_text(values[1])) if len(values) > 1 else None
                Lq = _try_float(numeric_text(values[2])) if len(values) > 2 else None
                q = _try_float(numeric_text(values[3])) if len(values) > 3 else None
                position = numeric_text(values[1]) if len(values) > 1 else ""
                magnitude = numeric_text(values[3]) if len(values) > 3 else ""
                length = numeric_text(values[2]) if len(values) > 2 else ""
                if x0 is not None and Lq is not None:
                    position = numeric_text(float(x0) + (float(Lq) / 2.0)).removesuffix(".0")
                if q is not None and Lq is not None:
                    magnitude = numeric_text(float(q) * float(Lq)).removesuffix(".0")
                rows.append({
                    "type": "Distribuida",
                    "magnitude": magnitude,
                    "position": position,
                    "length": length,
                })
            for values in state_in.get("tbl_moms") or []:
                if not isinstance(values, list):
                    continue
                rows.append({
                    "type": "Momento",
                    "magnitude": str(values[2]) if len(values) > 2 else "",
                    "position": str(values[1]) if len(values) > 1 else "",
                    "length": "",
                })
            return rows

        semi_tipo = state.get("semi_tipo")
        if hasattr(self, "cmb_semi_tipo") and semi_tipo is not None:
            _set_combo_text(self.cmb_semi_tipo, semi_tipo)
            self._populate_configs()

        _set_combo_text(self.cmb_config, state.get("config_text"))
        _set_combo_text(self.cmb_load_mode, state.get("load_mode", self.LOAD_MODE_EQUIVALENT))

        motor_inputs = state.get("motor_inputs")
        if isinstance(motor_inputs, dict):
            for key, spin in (
                ("Lc", self.Lc),
                ("x_front_or_kp", self.x_front_or_kp),
                ("R_front_or_kp", self.R_front_or_kp),
                ("Rt", self.Rt),
                ("Rd", self.Rd),
                ("dir_offset", self.dir_offset),
                ("x_rp2_rel", self.x_rp2_rel),
                ("Rp2", self.Rp2),
            ):
                _set_spin_from_text(spin, motor_inputs.get(key))

        self.chk_show_deflection.setChecked(True)
        context = state.get("design_context") or {}
        self._hitch_context = {key: str(context.get(key, "")) for key in self._hitch_context}
        for key, editor in self.design_context_fields.items():
            editor.setText(str(context.get(key, "")))
        self.chk_axis_lift.setChecked(bool(state.get("axis_lift_enabled", False)) and self.chk_axis_lift.isEnabled())
        loads = state.get("loads")
        self._set_load_rows(loads if isinstance(loads, list) else _legacy_load_rows(state))
        self.section_panel.import_state(state.get("section_panel"))
        self.set_view_mode(str(state.get("view_mode", "inputs")))
        xt = state.get("working_xt_mm")
        if xt is not None:
            if isinstance(xt, bool) or not isinstance(xt, (int, float)) or not isfinite(xt):
                raise ValueError("Posición de trabajo del tándem inválida en el estudio.")
            self.working_xt = float(xt)
        self.set_cache(None)
        self.set_diag(None)
        self.set_note("(sin notas)")


# ============================================================
# MAIN WINDOW
# ============================================================
class FBDApp(QMainWindow):
    RESIZE_REPLOT_DELAY_MS = 250

    def __init__(self):
        super().__init__()
        self._current_study_path: Optional[str] = None
        self._diagram_hover: Optional[DiagramHoverInspector] = None
        self._update_window_title()
        self.resize(1500, 850)
        try:
            self.setWindowIcon(QIcon(ensure_calculeitor_icon()))
        except Exception:
            pass
        root = QWidget()
        self.setCentralWidget(root)
        main = QHBoxLayout(root)
        main.setContentsMargins(8, 8, 8, 8)

        splitter = QSplitter(Qt.Horizontal)
        splitter.setChildrenCollapsible(False)
        splitter.setHandleWidth(8)
        main.addWidget(splitter)

        # LEFT
        left_host = QWidget()
        left_lay = QVBoxLayout(left_host)
        left_lay.setContentsMargins(0, 0, 0, 0)

        self.tabs = QTabWidget()
        self.tab_acoplado = UnitTab("Acoplado", is_acoplado=True, is_bitren=False)
        self.tab_semi = UnitTab("Semirremolque", is_acoplado=False, is_bitren=False)
        self.tab_bitren = UnitTab("Bitren - primera especie", is_acoplado=False, is_bitren=True)
        self.tab_reactions = SemiTrailerReactionsTab()

        self.tabs.addTab(self.tab_acoplado, "Acoplado")
        self.tabs.addTab(self.tab_semi, "Semirremolque")
        self.tabs.addTab(self.tab_bitren, "Bitren")
        self.tabs.addTab(self.tab_reactions, "Cálculo y verificación")
        self.tab_laboratory = QWidget()
        self.laboratory = None  # Construct the independent laboratory on first use.
        self.tabs.addTab(self.tab_laboratory, "Laboratorio de cargas")

        left_lay.addWidget(self.tabs)
        left_host.setMinimumWidth(380)
        splitter.addWidget(left_host)

        # RIGHT plots
        right_container = QWidget()
        right = QVBoxLayout(right_container)
        right.setContentsMargins(0, 0, 0, 0)

        # Measure rendered labels on every draw, including deferred resize draws.
        # Fixed fractional margins clip the full integer moment tick labels.
        self.fig = plt.Figure(layout="tight")
        gs = self.fig.add_gridspec(4, 1, height_ratios=[1.35, 1.0, 1.0, 1.0])
        self.ax_fbd = self.fig.add_subplot(gs[0, 0])
        self.ax_V = self.fig.add_subplot(gs[1, 0], sharex=self.ax_fbd)
        self.ax_M = self.fig.add_subplot(gs[2, 0], sharex=self.ax_fbd)
        self.ax_defl = self.fig.add_subplot(gs[3, 0], sharex=self.ax_fbd)
        self.canvas = ResizeThrottledFigureCanvas(self.fig)
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.canvas.setMinimumHeight(980)

        self.plot_scroll = QScrollArea()
        self.plot_scroll.setWidgetResizable(True)
        self.plot_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.plot_scroll.setWidget(self.canvas)

        btn_row = QHBoxLayout()
        self.btn_save_study = QPushButton("Guardar estudio")
        self.btn_load_study = QPushButton("Cargar estudio")
        self.btn_export_plots = QPushButton("Exportar gráficos (FBD, V(x), M(x), deformada)")
        self.btn_export_memoria_docx = QPushButton("Exportar memoria de cálculo")
        # A mouse click must reach the export handler before the active table
        # editor loses focus; the handler commits it atomically and validates it.
        self.btn_export_memoria_docx.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.btn_about = QPushButton("Acerca de Calculeitor")
        self.btn_about.clicked.connect(self._show_about)
        btn_row.addWidget(self.btn_save_study)
        btn_row.addWidget(self.btn_load_study)
        btn_row.addWidget(self.btn_export_plots)
        btn_row.addWidget(self.btn_export_memoria_docx)
        btn_row.addStretch(1)
        btn_row.addWidget(self.btn_about)

        right.addLayout(btn_row)
        right.addWidget(self.plot_scroll)
        self._results_stack = QStackedWidget()
        self._results_stack.addWidget(right_container)
        splitter.addWidget(self._results_stack)

        splitter.setSizes([380, 1120])
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)

        # timers / signals
        self._redraw_timer = QTimer(self)
        self._redraw_timer.setSingleShot(True)
        self._scheduled_replot_kind = "full"
        self._scheduled_replot_tab: Optional[UnitTab] = None
        self._redraw_timer.timeout.connect(self._flush_scheduled_replot)

        self.canvas.installEventFilter(self)
        for tab in [self.tab_acoplado, self.tab_semi, self.tab_bitren]:
            tab.btn_solve.clicked.connect(lambda _=False, t=tab: self._solve_for_tab(t))
            tab._position_timer = QTimer(tab)
            tab._position_timer.setSingleShot(True)
            tab._position_timer.timeout.connect(lambda t=tab: self._flush_position(t))
            tab.tandem_position.positionChanged.connect(lambda x, t=tab: self._position_changed(t, x))
            tab.tandem_position.released.connect(lambda t=tab: self._flush_position(t, final=True))
            tab.tandem_position.modelChanged.connect(
                lambda t=tab: self._position_changed(t, t.working_xt) if t.working_xt is not None else None)

            def wire(sp, t=tab):
                sp.valueChanged.connect(lambda *_: self._schedule_replot_tab(t, reset_solution=True))
                sp.inputEdited.connect(lambda: self._motor_editor_changed(t, sp))
                sp.editingFinished.connect(lambda: self._motor_editor_finished(t, sp))

            wire(tab.Lc)
            wire(tab.x_front_or_kp)
            wire(tab.R_front_or_kp)
            wire(tab.Rt)

            if (not tab.is_acoplado) and (not tab.is_bitren):
                wire(tab.Rd)
                wire(tab.dir_offset)
            if tab.is_bitren:
                wire(tab.x_rp2_rel)
                wire(tab.Rp2)

            tab.cmb_config.currentIndexChanged.connect(lambda *_, t=tab: self._schedule_replot_tab(t, reset_solution=True))
            if hasattr(tab, "cmb_semi_tipo"):
                tab.cmb_semi_tipo.currentIndexChanged.connect(lambda *_, t=tab: self._schedule_replot_tab(t, reset_solution=True))
            tab.cmb_load_mode.currentIndexChanged.connect(lambda *_, t=tab: self._schedule_replot_tab(t, reset_solution=True))

            tab.tbl.cellChanged.connect(lambda *_, t=tab: self._schedule_replot_tab(t, reset_solution=True))
            tab.tbl.model().rowsRemoved.connect(lambda *_, t=tab: self._schedule_replot_tab(t, reset_solution=True))
            for column in (tab.COL_MAG, tab.COL_POS, tab.COL_LEN):
                tab.tbl.itemDelegateForColumn(column).inputEdited.connect(
                    lambda t=tab: self._load_editor_changed(t))
            for editor in tab.design_context_fields.values():
                editor.textChanged.connect(lambda *_, t=tab: self._schedule_replot_tab(t, reset_solution=True))
            tab.chk_axis_lift.toggled.connect(lambda *_, t=tab: self._schedule_axis_lift_replot(t))
            tab.section_panel.inertia_inputs_changed.connect(lambda t=tab: self._schedule_deflection_replot_tab(t))

        self.tab_reactions.plot_data_changed.connect(self._schedule_active_replot)
        self.tab_reactions.solution_invalidated.connect(self._clear_invalid_reactions_plot)
        self.tab_reactions.section_panel.inertia_inputs_changed.connect(self._schedule_reactions_deflection_replot)

        self.tabs.currentChanged.connect(lambda _i: self._on_tab_changed())
        self.btn_save_study.clicked.connect(self._save_study)
        self.btn_load_study.clicked.connect(self._load_study)
        self.btn_export_plots.clicked.connect(self._export_plots_jpg_1200)
        self.btn_export_memoria_docx.clicked.connect(self._export_memoria_docx)

        self.active_tab().set_note("Complete las entradas para visualizar y resolver.")
        self._clear_plot_canvas("Sin resultados. Complete datos para resolver automáticamente.")
        self._update_export_buttons()

        self._resize_timer = QTimer(self)
        self._resize_timer.setSingleShot(True)
        self._resize_timer.timeout.connect(self._replot_active_tab)
        self.canvas.mpl_connect(
            "resize_event",
            lambda _event: self._resize_timer.start(self.RESIZE_REPLOT_DELAY_MS),
        )

    def _show_about(self) -> None:
        QMessageBox.about(
            self,
            "Acerca de Calculeitor",
            (
                f"Calculeitor\nVersión {APP_VERSION}\n\n"
                "Aplicación de escritorio para cálculo de vigas de acoplados, "
                "semirremolques y bitrenes.\n\n"
                "Incluye equilibrio, reacciones, diagramas V/M, deformada, "
                "verificación de sección, estudios .sbeam y memoria de cálculo DOCX."
            ),
        )

    def _update_window_title(self) -> None:
        if self._current_study_path:
            study_name = Path(self._current_study_path).stem
            self.setWindowTitle(f"{APP_TITLE_BASE} — {study_name}")
        else:
            self.setWindowTitle(APP_TITLE_BASE)

    def _disconnect_diagram_hover(self) -> None:
        if self._diagram_hover is not None:
            self._diagram_hover.disconnect()
        self._diagram_hover = None

    def _hide_diagram_hover(self) -> None:
        if self._diagram_hover is not None:
            self._diagram_hover.hide()

    def _setup_diagram_hover(self, line_v=None, line_m=None, line_def=None) -> None:
        self._disconnect_diagram_hover()
        curves = []
        if line_v is not None:
            curves.append(
                HoverCurve(
                    ax=self.ax_V,
                    line=line_v,
                    label="V",
                    x_unit="mm",
                    y_unit="kg",
                    y_display_scale=1.0,
                    x_decimals=0,
                    y_decimals=0,
                )
            )
        if line_m is not None:
            curves.append(
                HoverCurve(
                    ax=self.ax_M,
                    line=line_m,
                    label="M",
                    x_unit="mm",
                    y_unit="kg·cm",
                    y_display_scale=0.1,
                    x_decimals=0,
                    y_decimals=0,
                )
            )
        if line_def is not None:
            curves.append(
                HoverCurve(
                    ax=self.ax_defl,
                    line=line_def,
                    label="δ",
                    x_unit="mm",
                    y_unit="mm",
                    y_display_scale=1.0,
                    x_decimals=0,
                    y_decimals=1,
                )
            )
        if curves:
            self._diagram_hover = DiagramHoverInspector(self.canvas, curves)

    def active_tab(self):
        return self.tabs.currentWidget()

    def _on_tab_changed(self):
        self._update_export_buttons()
        tab = self.active_tab()
        if tab is self.tab_laboratory:
            if self.laboratory is None:
                from semi_beam.ui.laboratory_tab import LaboratoryTab
                self.laboratory = LaboratoryTab(self.tab_laboratory)
                layout = QVBoxLayout(self.tab_laboratory)
                layout.setContentsMargins(0, 0, 0, 0)
                layout.addWidget(self.laboratory)
                self._results_stack.addWidget(self.laboratory.results_widget)
            self._results_stack.setCurrentWidget(self.laboratory.results_widget)
            return
        self._results_stack.setCurrentIndex(0)
        if isinstance(tab, UnitTab) and tab._preview_pending:
            self._flush_position(tab, final=True)
            return
        self._replot_active_tab()

    def _update_export_buttons(self):
        self.btn_export_memoria_docx.setEnabled(True)

    def _export_study_state(self) -> Dict[str, Any]:
        tab = self.active_tab()
        if tab is not self.tab_laboratory:
            self._finish_export_edits(tab)
        for unit in (self.tab_acoplado, self.tab_semi, self.tab_bitren, self.tab_reactions):
            ensure_no_rejected_edits(unit)
        return {
            "version": 2 if self.tab_reactions.reaction_model.currentData() == VARIABLE_EI_REACTION_MODEL else 1,
            "saved_at": datetime.now().isoformat(timespec="seconds"),
            "active_tab_index": int(self.tabs.currentIndex()),
            "tabs": {
                "acoplado": self.tab_acoplado.export_state(),
                "semirremolque": self.tab_semi.export_state(),
                "bitren": self.tab_bitren.export_state(),
                "reacciones": self.tab_reactions.export_state(),
            },
        }

    def _apply_study_state(self, state: Dict[str, Any]) -> None:
        required_study_version(state)  # Reject unknown models before changing any tab.
        tabs = state.get("tabs")
        if not isinstance(tabs, dict):
            raise ValueError("El archivo no contiene pestaÃ±as de estudio vÃ¡lidas.")

        self.tab_acoplado.import_state(tabs.get("acoplado"))
        self.tab_semi.import_state(tabs.get("semirremolque"))
        self.tab_bitren.import_state(tabs.get("bitren"))
        self.tab_reactions.import_state(tabs.get("reacciones"))

        active_tab_index = state.get("active_tab_index", 0)
        try:
            active_tab_index = int(active_tab_index)
        except Exception:
            active_tab_index = 0
        active_tab_index = max(0, min(active_tab_index, self.tabs.count() - 1))
        self.tabs.setCurrentIndex(active_tab_index)
        self._replot_active_tab()

    def _save_study(self):
        if self.active_tab() is self.tab_laboratory:
            self.laboratory._action(self.laboratory.save_dialog)
            return
        default_name = f"estudio_{datetime.now().strftime('%Y%m%d_%H%M%S')}.sbeam"
        path, _ = QFileDialog.getSaveFileName(self, "Guardar estudio", default_name, "Estudio Semi Beam (*.sbeam)")
        if not path:
            return
        if not path.lower().endswith(".sbeam"):
            path += ".sbeam"
        try:
            save_study_file(path, self._export_study_state())
            self._current_study_path = path
            self._update_window_title()
            QMessageBox.information(self, "Guardar estudio", f"Estudio guardado en:\n{path}")
        except Exception as e:
            QMessageBox.critical(self, "Guardar estudio", f"No se pudo guardar el estudio: {e}")

    def _load_study(self):
        if self.active_tab() is self.tab_laboratory:
            self.laboratory._action(self.laboratory.load_dialog)
            return
        path, _ = QFileDialog.getOpenFileName(self, "Cargar estudio", "", "Estudio Semi Beam (*.sbeam)")
        if not path:
            return
        try:
            state = load_study_file(path)
            notice = web_migration_notice(study_web_warnings(state))
            self._apply_study_state(state)
            self._current_study_path = path
            self._update_window_title()
            QMessageBox.information(self, "Cargar estudio", f"Estudio cargado desde:\n{path}" + (f"\n\n{notice}" if notice else ""))
        except Exception as e:
            QMessageBox.critical(self, "Cargar estudio", f"No se pudo cargar el estudio: {e}")

    def _schedule_active_replot(self):
        if self.active_tab() is self.tab_reactions:
            self._scheduled_replot_kind = "full"
            self._scheduled_replot_tab = None
            self._redraw_timer.start(60)

    def eventFilter(self, obj, event):
        if obj is self.canvas and isinstance(event, QWheelEvent):
            bar = self.plot_scroll.verticalScrollBar()
            bar.setValue(bar.value() - event.angleDelta().y())
            return True
        return super().eventFilter(obj, event)

    def _clear_plot_canvas(self, subtitle: str = ""):
        self._disconnect_diagram_hover()
        for ax in (self.ax_fbd, self.ax_V, self.ax_M, self.ax_defl):
            ax.clear()
            ax.set_axis_off()
        if subtitle:
            self.ax_fbd.text(0.5, 0.5, subtitle, ha="center", va="center", transform=self.ax_fbd.transAxes)
        self.canvas.draw_idle()

    def _schedule_replot_tab(self, tab: UnitTab, *, reset_solution: bool):
        if reset_solution:
            tab._working_solution = None
            tab._position_search = None
            tab._preview_pending = False
            tab.tandem_position.status.setText("Resultados pendientes: entradas modificadas.")
            tab.set_view_mode("inputs")
            tab.set_cache(None)
            tab.set_diag(None)
            tab.set_note("Entradas modificadas: diagnósticos pendientes de una solución vigente.")
            self._invalidate_deflection(tab)
            if tab is self.active_tab() and tab._validate_required_inputs():
                self._clear_plot_canvas("Entradas modificadas. Resultados anteriores no vigentes.")
        if tab is self.active_tab():
            self._scheduled_replot_kind = "full"
            self._scheduled_replot_tab = None
            self._redraw_timer.start(90)

    def _load_editor_changed(self, tab):
        self._schedule_replot_tab(tab, reset_solution=True)
        if tab is self.active_tab():
            self._clear_plot_canvas("Edición de carga pendiente de confirmar. Resultados anteriores no vigentes.")

    def _motor_editor_changed(self, tab, spin):
        tab._motor_editors.add(spin)
        self._schedule_replot_tab(tab, reset_solution=True)

    def _motor_editor_finished(self, tab, spin):
        if spin in tab._motor_editors:
            tab._motor_editors.discard(spin)
            self._schedule_replot_tab(tab, reset_solution=True)

    def _schedule_deflection_replot_tab(self, tab: UnitTab):
        self._invalidate_deflection(tab)
        if tab is not self.active_tab():
            return
        # The final resize replot already consumes the latest section geometry.
        if self._resize_timer.isActive():
            return
        if self._redraw_timer.isActive() and self._scheduled_replot_kind == "full":
            return
        self._scheduled_replot_kind = "deflection"
        self._scheduled_replot_tab = tab
        self._redraw_timer.start(90)

    def _invalidate_deflection(self, tab):
        """Withdraw the field and its hover/context before any deferred redraw."""
        tab.section_panel.set_deflection_context(None)
        message = "Deformación pendiente: entradas modificadas."
        tab.clear_deflection_summary(message)
        if tab is self.active_tab():
            if self._diagram_hover is not None:
                self._diagram_hover.replace_curve(self.ax_defl, None)
            self.ax_defl.clear()
            self.ax_defl.set_axis_off()
            self.ax_defl.text(.5, .5, message, ha="center", va="center", transform=self.ax_defl.transAxes)
            # Paint withdrawal without waiting for the calculation/redraw timer.
            self.canvas.draw_idle()

    def _schedule_reactions_deflection_replot(self):
        self._invalidate_deflection(self.tab_reactions)
        self._schedule_active_replot()

    def _flush_scheduled_replot(self):
        if self._active_table_edit_pending():
            self._redraw_timer.start(90)
            return
        kind = self._scheduled_replot_kind
        tab = self._scheduled_replot_tab
        self._scheduled_replot_kind = "full"
        self._scheduled_replot_tab = None
        if kind == "deflection" and tab is not None and self._refresh_deflection_only(tab):
            return
        self._replot_active_tab()

    def _active_table_edit_pending(self):
        tab = self.active_tab()
        if tab is self.tab_laboratory:
            return False
        return (any(table.state() == QAbstractItemView.EditingState
                    for table in (tab.tbl, tab.section_panel.tbl))
                or bool(getattr(tab, "_motor_editors", ())))

    def _schedule_axis_lift_replot(self, tab: UnitTab):
        self._schedule_replot_tab(tab, reset_solution=True)

    def _position_changed(self, tab, position):
        tab.working_xt = float(position)
        tab._position_origin = "slider"
        tab._position_search = None
        tab._working_solution = None
        tab.set_cache(None)
        if not tab._preview_pending:
            tab.set_diag(None)
            tab.section_panel._timer.stop()
            tab.section_panel.set_longitudinal_pending()
            tab.set_note("Posición modificada: actualización pendiente.")
            tab.set_reaction_limit_summary([])
            self._invalidate_deflection(tab)
        tab._preview_pending = True
        tab.tandem_position.status.setText("Posición modificada: reacciones y gráficos pendientes de actualización.")
        self._redraw_timer.stop()
        self._resize_timer.stop()
        # Throttle, not debounce: consume the latest position even during a long drag.
        if not tab._position_timer.isActive():
            tab._position_timer.start(100)

    def _flush_position(self, tab, *, final=False):
        tab._position_timer.stop()
        if tab is not self.active_tab():
            return
        if self._active_table_edit_pending():
            tab._position_timer.start(40)
            return
        dragging = tab.tandem_position.slider.isSliderDown() and not final
        self._solve_for_tab(tab, suggest=False, preview=dragging, interactive=False)

    def _position_limits(self, tab, case, Lc):
        if tab.uses_real_loads_mode():
            lo, hi, _ = self._real_load_search_range(tab=tab, case=case, Lc=Lc)
        else:
            # Equivalent equilibrium historically permits an anterior directional
            # and a group beyond Lc (notably bitren). Do not clamp it to the body.
            lo, hi = float(case.kingpin.x_mm) + 0.01, float(Lc) + 3000.0
        return lo, max(lo + 0.01, hi)

    def _resolve_working_position(self, tab, case, Lc, *, suggest):
        """One mechanical path for auto updates, dragging and document snapshots."""
        tab._position_search = None
        if suggest or tab.working_xt is None:
            tab._position_origin = "capacities" if tab.uses_real_loads_mode() else "prescribed"
        elif tab._position_origin != "slider":
            tab._position_origin = "working"
        lo, hi = self._position_limits(tab, case, Lc)
        tab.tandem_position.model.setVisible(not tab.uses_real_loads_mode() and case.directional is not None)
        if tab.uses_real_loads_mode():
            if suggest or tab.working_xt is None:
                result = self._solve_real_loads_equilibrium(tab=tab, case=case, Lc=Lc)
                tab.working_xt = result[0].x_t_mm
                tab.tandem_position.refresh(tab.working_xt, lo, hi)
                return result
            base = None
        else:
            signature = repr(case)
            if tab._equivalent_base is None or signature != tab._equivalent_signature or suggest:
                # Refresh q from its defining inputs, never from the lift checkbox
                # or the slider. The suggested x_t is used only on explicit request.
                tab._equivalent_base = solve_equilibrium(case)
                tab._equivalent_signature = signature
            base = tab._equivalent_base
            if suggest or tab.working_xt is None:
                tab.working_xt = float(base.x_t_mm)
        xt = float(tab.working_xt)
        tab.tandem_position.refresh(xt, lo, hi)
        if not lo <= xt <= hi:
            raise ValueError(f"Posición de trabajo x_t={ceil_text(xt)} mm fuera del intervalo [{ceil_text(lo)}, {ceil_text(hi)}] mm. "
                             "Corrija la geometría, mueva el tándem o solicite una nueva posición.")
        beam_length = float(xt + 2070.0 if tab.is_bitren else Lc)
        if base is not None:
            xd = None if case.directional is None else xt - case.directional.offset_mm
            lift = tab.axis_lift_load(x_t_mm=xt, x_d_mm=xd)
            explicit_model = tab.tandem_position.model.currentData() == "constant_ei"
            if case.directional is not None and lift is None and not explicit_model:
                if xt != float(base.x_t_mm):
                    raise UndeterminedTandemReactions(
                        "Reparto no determinado: tres reacciones prescritas sólo equilibran la posición base. "
                        "Elija «Tres apoyos: EI constante» para calcular el reparto a posición fija. "
                        "Cargas y geometría vigentes; reacciones y V/M no disponibles.")
                return base, None, None
            if xt == float(base.x_t_mm) and not explicit_model:
                return self._solve_final_equilibrium_with_axis_lift(
                    tab=tab, case=case, base_result=base, beam_L_mm=beam_length)
            fixed_case = replace(case, dist_loads=list(base.solved_dist_loads))
        else:
            fixed_case = case
        candidate = self._evaluate_real_load_candidate(
            tab=tab, case=fixed_case, beam_L_mm=beam_length, x_t=xt)
        rr = candidate.reaction_result
        result = EquilibriumResult(
            x_t_mm=xt, x_d_mm=candidate.x_d_mm,
            q_user_kg_per_mm=0.0 if base is None else base.q_user_kg_per_mm,
            residual_Fy=rr.Fy_total_residual, residual_M0=rr.M0_residual,
            notes=["Equilibrio a posición de trabajo fija; no se ejecutó búsqueda de x_t.", *rr.notes],
            solved_point_forces=list(candidate.support_points),
            solved_dist_loads=list(fixed_case.dist_loads), solved_moments=list(case.moments))
        return result, candidate.lift_load, rr

    def _show_position_reactions(self, tab, cache, res, *, preview):
        values = {p.label: p.value_user for p in cache.points}
        names = {"Rp1": "Delantero" if tab.is_acoplado else "Perno", "Rt": "Grupo", "Rd": "Direccional"}
        assessments = {row.label: row for row in cache.admissibility.supports}
        lines = list(self._position_summary(tab, res, for_ui=True))
        lines.append("Reacciones prescritas:" if cache.reactions_prescribed else "Reacciones calculadas:")
        for label, _ in cache.active_supports:
            row = assessments[label]
            line = f"{names.get(label, label)}: {ceil_text(values[label])} kgf"
            if row.direction == "downward":
                line += " — reacción descendente incompatible"
            if row.exceeded:
                line += f" — supera el máximo de {ceil_text(row.limit_kg)} kgf"
            elif row.capacity == "undefined":
                line += " — capacidad sin acreditar: máximo no definido"
            lines.append(line)
        lines.append(cache.admissibility.status)
        if preview:
            lines.append("Reacciones y FBD/V/M vigentes. Deformada y verificación pendientes hasta soltar.")
        tab.tandem_position.status.setText("\n".join(lines))

    def _position_summary(self, tab, res, *, for_ui=False):
        """Describe only the search/geometry belonging to the current solution."""
        position_text = format_position_ui if for_ui else format_position_mm
        titles = {
            "prescribed": "Posición por reacciones prescritas",
            "capacities": "Posición seleccionada por capacidades",
            "slider": "Posición de trabajo elegida con el slider o ajuste en mm",
            "working": "Posición de trabajo: evaluación a geometría fija",
        }
        lines = [titles[tab._position_origin]]
        coordinates = f"x_t = {position_text(res.x_t_mm)} mm"
        if res.x_d_mm is not None:
            coordinates += f"; x_d = {position_text(res.x_d_mm)} mm"
        lines.append(coordinates)
        if (not tab.uses_real_loads_mode() and res.x_d_mm is not None
                and any(p.label == "Rd" for p in res.solved_point_forces)
                and tab.tandem_position.model.currentData() == "constant_ei"):
            lines.append("Modelo de reparto elegido: tres apoyos con EI constante; q del caso base conservada.")
        if res.x_d_mm is not None:
            lines.extend((
                f"Offset ingresado: {position_text(tab.directional_offset_from_second_axis())} mm desde el segundo eje al direccional.",
                f"Distancia efectiva: {position_text(res.x_t_mm - res.x_d_mm)} mm entre el direccional y el centro del tándem.",
            ))
        search = tab._position_search
        if search is not None:
            kind = "Posición seleccionada" if search.feasible_count else "Candidato diagnóstico"
            lines.append(f"{search.feasible_count} de {search.candidate_count} posiciones admisibles. "
                         f"{kind} en {position_text(res.x_t_mm)} mm.")
            if search.limiting_label is not None:
                name = {"Rp1": "tren delantero" if tab.is_acoplado else "perno rey",
                        "Rd": "direccional", "Rt": "tándem"}[search.limiting_label]
                usage = (ceil_text(search.candidate.max_usage_pct) if for_ui
                         else f"{search.candidate.max_usage_pct:.2f}").replace(".", ",")
                lines.append(f"Gobierna el {name}: utilización {usage} %.")
            lines.append(f"Evaluadas: {search.overloaded_count} sobrecargadas; "
                         f"{search.incompatible_count} incompatibles; "
                         f"{search.unaccredited_count} sin acreditar (motivos pueden coincidir).")
        elif tab._position_origin in ("working", "slider"):
            lines.append("Evaluación de la posición vigente; sin nueva búsqueda de posiciones.")
        return tuple(lines)

    def _current_style(self) -> RenderStyle:
        return RenderStyle()

    # -------------------------
    # Extremos locales (M en kg·cm)
    # -------------------------
    def _find_local_extrema_kgcm(self, diag, xlim: Tuple[float, float]):
        import numpy as np

        x, _, M = diag.sample(n_per_segment=220)  # M kg·mm
        x = np.asarray(x, dtype=float)
        M = np.asarray(M, dtype=float) / 10.0     # -> kg·cm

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
            if s[i - 1] > 0 and s[i] < 0:
                if abs(M[i]) > eps:
                    maxs.append((x[i], M[i]))
            if s[i - 1] < 0 and s[i] > 0:
                if abs(M[i]) > eps:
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

    def _solve_final_equilibrium_with_axis_lift(
        self,
        *,
        tab: UnitTab,
        case: BeamCase,
        base_result: EquilibriumResult,
        beam_L_mm: float,
    ) -> Tuple[EquilibriumResult, Optional[PointForce], Optional[ReactionsResult]]:
        lift_load = tab.axis_lift_load(x_t_mm=float(base_result.x_t_mm), x_d_mm=base_result.x_d_mm)
        if lift_load is None:
            return base_result, None, None

        external_points = list(case.point_forces) + [lift_load]
        known_support_points: List[PointForce] = []
        if tab.is_bitren and case.hitch is not None:
            known_support_points.append(
                PointForce(
                    label=case.hitch.label,
                    x_mm=float(case.hitch.x_mm),
                    value_user=float(case.hitch.reaction_user),
                )
            )
        final_loads = [*external_points, *known_support_points, *base_result.solved_dist_loads, *base_result.solved_moments]

        x_k = float(case.kingpin.x_mm)
        x_t = float(base_result.x_t_mm)
        reaction_result = solve_reactions_2support(float(beam_L_mm), (x_k, x_t), final_loads)
        support_points = [
            PointForce(label=case.kingpin.label, x_mm=x_k, value_user=float(reaction_result.reacciones["R_A"])),
            PointForce(label=case.tandem.label, x_mm=x_t, value_user=float(reaction_result.reacciones["R_B"])),
        ]

        notes = list(base_result.notes)
        notes.append(
            "Levante de eje incluido en equilibrio final: se recalcularon reacciones entre apoyo delantero "
            "y tandem con x_t conservado."
        )
        notes.extend(reaction_result.notes)
        final_result = EquilibriumResult(
            x_t_mm=float(base_result.x_t_mm),
            q_user_kg_per_mm=float(base_result.q_user_kg_per_mm),
            x_d_mm=None if base_result.x_d_mm is None else float(base_result.x_d_mm),
            residual_Fy=float(reaction_result.Fy_total_residual),
            residual_M0=float(reaction_result.M0_residual),
            notes=notes,
            solved_point_forces=[*external_points, *known_support_points, *support_points],
            solved_dist_loads=list(base_result.solved_dist_loads),
            solved_moments=list(base_result.solved_moments),
        )
        return final_result, lift_load, reaction_result

    def _solve_real_loads_equilibrium_legacy_unused(
        self,
        *,
        tab: UnitTab,
        case: BeamCase,
        geometry_result: EquilibriumResult,
        beam_L_mm: float,
    ) -> Tuple[EquilibriumResult, Optional[PointForce], Optional[ReactionsResult]]:
        lift_load = tab.axis_lift_load(x_t_mm=float(geometry_result.x_t_mm), x_d_mm=geometry_result.x_d_mm)
        external_points = list(case.point_forces)
        if lift_load is not None:
            external_points.append(lift_load)

        known_support_points: List[PointForce] = []
        if tab.is_bitren and case.hitch is not None:
            known_support_points.append(
                PointForce(
                    label=case.hitch.label,
                    x_mm=float(case.hitch.x_mm),
                    value_user=float(case.hitch.reaction_user),
                )
            )

        real_loads = [*external_points, *known_support_points, *case.dist_loads, *case.moments]
        x_k = float(case.kingpin.x_mm)
        x_t = float(geometry_result.x_t_mm)
        x_d = None if geometry_result.x_d_mm is None else float(geometry_result.x_d_mm)

        support_points: List[PointForce]
        if case.directional is not None and x_d is not None and lift_load is None:
            reaction_result = solve_reactions_3support(float(beam_L_mm), x_k, x_d, x_t, real_loads)
            support_points = [
                PointForce(label=case.kingpin.label, x_mm=x_k, value_user=float(reaction_result.reacciones["R_k"])),
                PointForce(label=case.directional.label, x_mm=x_d, value_user=float(reaction_result.reacciones["R_d"])),
                PointForce(label=case.tandem.label, x_mm=x_t, value_user=float(reaction_result.reacciones["R_t"])),
            ]
        else:
            reaction_result = solve_reactions_2support(float(beam_L_mm), (x_k, x_t), real_loads)
            support_points = [
                PointForce(label=case.kingpin.label, x_mm=x_k, value_user=float(reaction_result.reacciones["R_A"])),
                PointForce(label=case.tandem.label, x_mm=x_t, value_user=float(reaction_result.reacciones["R_B"])),
            ]

        notes = [
            "Modo Cargas reales: no se generó carga distribuida equivalente automática.",
            "LEGACY UNUSED: flujo anterior reemplazado por busqueda de x_t con cargas reales.",
        ]
        notes.extend(reaction_result.notes)

        final_result = EquilibriumResult(
            x_t_mm=x_t,
            q_user_kg_per_mm=0.0,
            x_d_mm=x_d,
            residual_Fy=float(reaction_result.Fy_total_residual),
            residual_M0=float(reaction_result.M0_residual),
            notes=notes,
            solved_point_forces=[*external_points, *known_support_points, *support_points],
            solved_dist_loads=list(case.dist_loads),
            solved_moments=list(case.moments),
        )
        return final_result, lift_load, reaction_result

    def _real_load_search_range(self, *, tab: UnitTab, case: BeamCase, Lc: float) -> Tuple[float, float, float]:
        step = 50.0
        lo = float(Lc) / 2.0
        hi = float(Lc) + 3000.0
        x_k = float(case.kingpin.x_mm)
        lo = max(lo, x_k + step)
        if case.directional is not None:
            lo = max(lo, x_k + float(case.directional.offset_mm) + step)
        hi = max(lo, hi)
        return lo, hi, step

    def _iter_real_load_xt_candidates(self, lo: float, hi: float, step: float) -> List[float]:
        values: List[float] = []
        cur = float(lo)
        while cur <= float(hi) + 1e-9:
            values.append(round(cur, 8))
            cur += float(step)
        if not values or abs(values[-1] - float(hi)) > 1e-6:
            values.append(float(hi))
        return values

    def _real_load_candidate_usage(
        self,
        *,
        tab: UnitTab,
        support_points: Sequence[PointForce],
    ) -> Tuple[float, bool, Optional[str]]:
        limits = tab.reaction_limit_values()
        max_usage = 0.0
        # This helper also receives chosen.support_points, which includes loads.
        reactions = {pf.label: pf.value_user for pf in support_points if pf.label in limits and pf.label != "Rp2"}
        assessment = evaluate_reactions(reactions, limits)
        limiting_label: Optional[str] = None
        for pf in support_points:
            if pf.label == "Rp2":
                continue
            limit = limits.get(pf.label)
            if limit is None or float(limit) <= 0.0:
                continue
            usage = abs(float(pf.value_user)) / float(limit) * 100.0
            if usage > max_usage:
                max_usage = usage
                limiting_label = pf.label
        return max_usage, assessment.admissible, limiting_label

    def _evaluate_real_load_candidate(
        self,
        *,
        tab: UnitTab,
        case: BeamCase,
        beam_L_mm: float,
        x_t: float,
    ) -> RealLoadCandidate:
        x_k = float(case.kingpin.x_mm)
        x_d = None
        if case.directional is not None:
            x_d = float(x_t) - float(case.directional.offset_mm)
            if tab.uses_real_loads_mode() and not (x_k < x_d < float(x_t)):
                raise ValueError("Geometria invalida para apoyo direccional.")

        lift_load = tab.axis_lift_load(x_t_mm=float(x_t), x_d_mm=x_d)
        external_points = list(case.point_forces)
        if lift_load is not None:
            external_points.append(lift_load)

        known_support_points: List[PointForce] = []
        if tab.is_bitren and case.hitch is not None:
            known_support_points.append(
                PointForce(
                    label=case.hitch.label,
                    x_mm=float(case.hitch.x_mm),
                    value_user=float(case.hitch.reaction_user),
                )
            )

        real_loads = [*external_points, *known_support_points, *case.dist_loads, *case.moments]
        if case.directional is not None and x_d is not None and lift_load is None:
            reaction_result = solve_reactions_3support(float(beam_L_mm), x_k, x_d, float(x_t), real_loads)
            support_points = [
                PointForce(label=case.kingpin.label, x_mm=x_k, value_user=float(reaction_result.reacciones["R_k"])),
                PointForce(label=case.directional.label, x_mm=x_d, value_user=float(reaction_result.reacciones["R_d"])),
                PointForce(label=case.tandem.label, x_mm=float(x_t), value_user=float(reaction_result.reacciones["R_t"])),
            ]
        else:
            reaction_result = solve_reactions_2support(float(beam_L_mm), (x_k, float(x_t)), real_loads)
            support_points = [
                PointForce(label=case.kingpin.label, x_mm=x_k, value_user=float(reaction_result.reacciones["R_A"])),
                PointForce(label=case.tandem.label, x_mm=float(x_t), value_user=float(reaction_result.reacciones["R_B"])),
            ]

        max_usage, feasible, _limiting = self._real_load_candidate_usage(tab=tab, support_points=support_points)
        assessment = evaluate_support_points(
            [(pf.label, pf.x_mm) for pf in support_points], support_points, tab.reaction_limit_values())
        return RealLoadCandidate(
            x_t_mm=float(x_t),
            x_d_mm=x_d,
            reaction_result=reaction_result,
            support_points=[*external_points, *known_support_points, *support_points],
            lift_load=lift_load,
            max_usage_pct=max_usage,
            feasible=feasible,
            admissibility=assessment,
        )

    def _search_real_load_tandem_position(
        self,
        *,
        tab: UnitTab,
        case: BeamCase,
        Lc: float,
    ) -> RealLoadSearchResult:
        lo, hi, step = self._real_load_search_range(tab=tab, case=case, Lc=float(Lc))
        center = 0.5 * (float(lo) + float(hi))
        beam_L_for_search = max(float(Lc), float(hi), 1.0)
        for pf in case.point_forces:
            beam_L_for_search = max(beam_L_for_search, float(pf.x_mm))
        if case.hitch is not None:
            beam_L_for_search = max(beam_L_for_search, float(case.hitch.x_mm), float(hi) + 2070.0)

        candidates: List[RealLoadCandidate] = []
        for x_t in self._iter_real_load_xt_candidates(lo, hi, step):
            try:
                candidates.append(
                    self._evaluate_real_load_candidate(
                        tab=tab,
                        case=case,
                        beam_L_mm=beam_L_for_search,
                        x_t=float(x_t),
                    )
                )
            except Exception:
                continue

        if not candidates:
            raise ValueError("No se pudo evaluar ninguna posicion de tandem dentro del rango de busqueda.")

        feasible = [cand for cand in candidates if cand.feasible]
        pool = feasible if feasible else candidates
        chosen = min(pool, key=lambda cand: (cand.max_usage_pct, abs(cand.x_t_mm - center)))
        _usage, _feasible, limiting_label = self._real_load_candidate_usage(tab=tab, support_points=chosen.support_points)
        return RealLoadSearchResult(
            candidate=chosen,
            x_min_mm=float(lo),
            x_max_mm=float(hi),
            step_mm=float(step),
            feasible_count=len(feasible),
            candidate_count=len(candidates),
            limiting_label=limiting_label,
            incompatible_count=sum(c.admissibility.incompatible for c in candidates),
            overloaded_count=sum(c.admissibility.overloaded for c in candidates),
            unaccredited_count=sum(c.admissibility.unaccredited for c in candidates),
        )

    def _solve_real_loads_equilibrium(
        self,
        *,
        tab: UnitTab,
        case: BeamCase,
        Lc: float,
    ) -> Tuple[EquilibriumResult, Optional[PointForce], Optional[ReactionsResult]]:
        search = self._search_real_load_tandem_position(tab=tab, case=case, Lc=float(Lc))
        tab._position_search = search
        chosen = search.candidate
        reaction_result = chosen.reaction_result

        notes = [
            "Modo Cargas reales: no se genero carga distribuida equivalente automatica.",
            "Rp/Rt/Rd se interpretan como limites admisibles; no se usaron como reacciones impuestas.",
            (
                "Busqueda x_t: rango "
                f"[{_fmt_plain(search.x_min_mm, 0)}, {_fmt_plain(search.x_max_mm, 0)}] mm, "
                f"paso {_fmt_plain(search.step_mm, 0)} mm. "
                "Criterio: menor porcentaje maximo de uso de limites; empate por posicion mas centrada."
            ),
            (
                "Busqueda x_t: "
                f"{search.feasible_count}/{search.candidate_count} posiciones admisibles. "
                "Conteo referido exclusivamente a los controles de apoyos; enganche posterior por separado."
            ),
            (f"Diagnóstico de posiciones: {search.incompatible_count} incompatibles; "
             f"{search.overloaded_count} sobrecargadas; {search.unaccredited_count} no acreditadas "
             "(motivos pueden coincidir)."),
        ]
        if search.feasible_count <= 0:
            notes.append(
                "ATENCION: no se encontro posicion admisible; se conserva un candidato diagnóstico "
                "no admisible o no acreditado segun el criterio de menor uso maximo."
            )
        if search.limiting_label is not None:
            notes.append(f"Limite gobernante en la posicion elegida: {search.limiting_label}.")
        notes.extend(reaction_result.notes)

        final_result = EquilibriumResult(
            x_t_mm=chosen.x_t_mm,
            q_user_kg_per_mm=0.0,
            x_d_mm=chosen.x_d_mm,
            residual_Fy=float(reaction_result.Fy_total_residual),
            residual_M0=float(reaction_result.M0_residual),
            notes=notes,
            solved_point_forces=list(chosen.support_points),
            solved_dist_loads=list(case.dist_loads),
            solved_moments=list(case.moments),
        )
        return final_result, chosen.lift_load, reaction_result

    def _reaction_limit_usages(
        self,
        tab: UnitTab,
        points: Sequence[PointForce],
        active_supports=None,
    ) -> List[ReactionLimitUsage]:
        limits = tab.reaction_limit_values()
        if active_supports is None:
            cache = tab.get_cache()
            active_supports = cache.active_supports if cache is not None else [
                (pf.label, pf.x_mm) for pf in points if pf.label in limits and pf.label != "Rp2"]
        return list(evaluate_support_points(active_supports, points, limits).supports)

    def _reaction_limit_note_lines(self, usages: Sequence[ReactionLimitUsage]) -> List[str]:
        if not usages:
            return []
        return support_summary_lines(ReactionAdmissibility(tuple(usages)), fmt=ceil_text)

    def _compute_deflection_result(
        self,
        *,
        diag,
        beam_L_mm: float,
        supports: Optional[Tuple[float, float]],
        params: Optional[float],
        section_panel=None,
        active_supports=(),
        reactions_prescribed=False,
    ):
        profile = section_panel.section_profile_snapshot() if section_panel is not None and len(active_supports) > 2 else None
        restriction = historical_deflection_restriction(
            active_supports=active_supports, prescribed=reactions_prescribed,
            profile=profile, E_kgf_mm2=params, domain_mm=(0.0, float(beam_L_mm)))
        if restriction is not None:
            return restriction, ""
        if supports is None or params is None:
            return None
        xa, xb = float(supports[0]), float(supports[1])
        if not xa < xb:
            return None
        x = np.linspace(0.0, float(beam_L_mm), 600, dtype=float)
        if hasattr(diag, "_eval_M_array"):
            M = diag._eval_M_array(x)
        else:
            M = np.asarray([float(diag.eval_M(float(xi))) for xi in x], dtype=float)
        e_val = float(params)
        i_input = None
        i_source = ""
        if section_panel is not None:
            try:
                i_profile = (profile.inertia_mm4(x) if profile is not None
                             else section_panel.build_inertia_profile_mm4(x))
            except Exception:
                i_profile = None
            if i_profile is not None:
                i_input = i_profile
                i_source = "tabla de secciones"
                if len(active_supports) == 3:
                    i_source += "; reacciones históricas con EI uniforme acreditado"
        if i_input is None:
            return None
        result = compute_total_deflection(x, M, E=e_val, I=i_input, supports=(xa, xb), camber_mid_mm=30.0)
        return result, i_source

    def _deflection_summary_text(self, result, i_source: str) -> str:
        if isinstance(result, VariableEIResult):
            return (f"{VARIABLE_EI_MODEL_LABEL}\nDeformación elástica: sin precurvatura.\n"
                    f"Máximo |v| muestreado: {ceil_text(np.max(np.abs(result.elastic.v_mm)))} mm\n"
                    f"Convergencia: sí; residuo de compatibilidad: {ceil_text(result.compatibility_residual_mm)} mm\n"
                    "Límite de flecha: no evaluado. No comprueba contacto.")
        state = "OK" if result.ok else "EXCEDE"
        return (
            "Convexidad L/2: +30 mm\n"
            f"I usado: {i_source}\n"
            f"vmin total: {_fmt_plain(result.vmin_mm, 2)} mm @ x={_fmt_plain(result.x_vmin_mm, 0)} mm\n"
            f"Utilizado: {_fmt_plain(result.utilized_mm, 2)} / {_fmt_plain(result.allowable_mm, 2)} mm\n"
            f"Estado: {state}"
        )

    def _render_deflection_axis(
        self,
        *,
        payload,
        xlim: Tuple[float, float],
        enabled: bool,
        summary_target=None,
        unavailable_text: str = "Deformada desactivada.",
    ):
        if not enabled:
            self.ax_defl.clear()
            self.ax_defl.set_axis_off()
            self.ax_defl.text(0.5, 0.5, unavailable_text, ha="center", va="center", transform=self.ax_defl.transAxes)
            if summary_target is not None:
                summary_target.clear_deflection_summary("Convexidad L/2: +30 mm\nvmin total: -\nUtilizado: - / 60 mm\nEstado: desactivada")
                if hasattr(summary_target, "section_panel"):
                    summary_target.section_panel.set_deflection_context(None)
            return None

        if payload is None:
            self.ax_defl.clear()
            self.ax_defl.set_axis_off()
            self.ax_defl.text(0.5, 0.5, "Deformada no disponible. Complete la tabla de secciones.", ha="center", va="center", transform=self.ax_defl.transAxes)
            if summary_target is not None:
                summary_target.clear_deflection_summary("Convexidad L/2: +30 mm\nvmin total: -\nUtilizado: - / 60 mm\nEstado: complete la tabla de secciones")
                if hasattr(summary_target, "section_panel"):
                    summary_target.section_panel.set_deflection_context(None)
            return None

        result, i_source = payload
        if isinstance(result, DeflectionUnavailable):
            self.ax_defl.clear()
            self.ax_defl.set_axis_off()
            self.ax_defl.text(.5, .5, result.message, ha="center", va="center",
                              wrap=True, transform=self.ax_defl.transAxes)
            if summary_target is not None:
                summary_target.clear_deflection_summary(result.message)
                summary_target.section_panel.set_deflection_context(result)
            return None
        line_def = render_deflection(self.ax_defl, result, y_zoom=1.0, xlim=xlim)
        if summary_target is not None:
            summary_target.set_deflection_summary(self._deflection_summary_text(result, i_source),
                                                 ok=None if isinstance(result, VariableEIResult) else bool(result.ok))
            if hasattr(summary_target, "section_panel"):
                summary_target.section_panel.set_deflection_context(result, i_source=i_source)
        return line_def

    def _save_axis_snapshot(self, ax, out_path: str, *, dpi: int = MEMORIA_EXPORT_IMAGE_DPI):
        fig = ax.figure
        if fig is self.fig:
            self._hide_diagram_hover()
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        bbox = ax.get_tightbbox(renderer).transformed(fig.dpi_scale_trans.inverted())
        fig.savefig(out_path, dpi=int(dpi), bbox_inches=bbox)

    # Plotting
    def _plot_triplet(self, cache: SessionCache, *, set_diag_on_tab: Optional[UnitTab] = None, preview=False):
        beam_plot, points, dists, moms = cache.beam_plot, cache.points, cache.dists, cache.moms
        xlim = _compute_x_view(beam_plot.L_mm, points, dists, moms)

        data = normalize_inputs(beam_plot, points, dists, moms)
        render_fbd(self.ax_fbd, data, self._current_style(), y_zoom=1.0, xlim=xlim,
                   equivalent_load_label=cache.equivalent_q.label if cache.equivalent_q is not None else None)
        self.ax_fbd.set_xlabel("x [mm]")
        self.ax_fbd.tick_params(labelbottom=True)

        diag = build_V_M(
            beam_L_mm=beam_plot.L_mm,
            point_forces=points,
            dist_loads=dists,
            moments=moms,
            x_start=xlim[0],
            x_end=xlim[1],
        )
        line_v = render_shear(self.ax_V, diag, y_zoom=1.0, xlim=xlim)
        self.ax_V.set_xlabel("x [mm]")
        self.ax_V.tick_params(labelbottom=True)

        line_m = render_moment(self.ax_M, diag, y_zoom=1.0, xlim=xlim)
        self.ax_M.set_xlabel("x [mm]")
        self.ax_M.tick_params(labelbottom=True)

        defl_payload = None
        line_def = None
        if preview:
            self.ax_defl.clear()
            self.ax_defl.set_axis_off()
            self.ax_defl.text(0.5, 0.5, "Deformada y verificación pendientes hasta soltar.",
                             ha="center", va="center", transform=self.ax_defl.transAxes)
        elif set_diag_on_tab is not None and set_diag_on_tab.deflection_enabled():
            defl_payload = self._compute_deflection_result(
                diag=diag,
                beam_L_mm=beam_plot.L_mm,
                supports=cache.deflection_supports,
                active_supports=cache.active_supports,
                reactions_prescribed=cache.reactions_prescribed,
                params=set_diag_on_tab.deflection_params(),
                section_panel=set_diag_on_tab.section_panel,
            )
            line_def = self._render_deflection_axis(
                payload=defl_payload,
                xlim=xlim,
                enabled=set_diag_on_tab.deflection_enabled(),
                summary_target=set_diag_on_tab,
                unavailable_text="Deformada desactivada.",
            )
        else:
            line_def = self._render_deflection_axis(
                payload=None,
                xlim=xlim,
                enabled=False,
                summary_target=None,
            )

        self._setup_diagram_hover(line_v=line_v, line_m=line_m, line_def=line_def)
        self.canvas.draw_idle()

        if set_diag_on_tab is not None and not preview:
            set_diag_on_tab.set_diag(diag)

    def _draw_undetermined_position(self, tab, case, Lc):
        """Draw only known loads and support geometry; never fabricate reactions."""
        self._clear_plot_canvas()
        xt = float(tab.working_xt)
        xd = xt - case.directional.offset_mm
        beam = Beam(L_mm=xt + 2070.0 if tab.is_bitren else Lc)
        points = list(case.point_forces)
        if case.hitch is not None:
            points.append(PointForce(case.hitch.label, case.hitch.x_mm, case.hitch.reaction_user))
        base = tab._equivalent_base
        xlim = _compute_x_view(beam.L_mm, points, base.solved_dist_loads, case.moments)
        xlim = (min(xlim[0], xd), max(xlim[1], xt))
        render_fbd(self.ax_fbd, normalize_inputs(beam, points, base.solved_dist_loads, case.moments),
                   self._current_style(), y_zoom=1.0, xlim=xlim,
                   equivalent_load_label=base.solved_dist_loads[-1].label)
        for label, x in (("Perno", case.kingpin.x_mm), ("Direccional", xd), ("Tándem", xt)):
            self.ax_fbd.plot([x], [0], marker="^", color="black", markersize=8)
            self.ax_fbd.annotate(f"{label}: {format_position_ui(x)} mm", (x, 0),
                                 xytext=(0, -30), textcoords="offset points", ha="center")
        for ax in (self.ax_V, self.ax_M, self.ax_defl):
            ax.text(0.5, 0.5, "No disponible: elija el modelo de reparto a posición fija.",
                    ha="center", va="center", transform=ax.transAxes)
        self.canvas.draw_idle()

    def _refresh_deflection_only(self, tab: UnitTab) -> bool:
        """Refresh deflection when the active solved state and V/M artists are reusable."""
        if tab is not self.active_tab():
            return False
        cache = tab.get_cache()
        diag = tab.get_diag()
        hover = self._diagram_hover
        if cache is None or diag is None or hover is None:
            return False

        lines_by_axis = {curve.ax: curve.line for curve in hover.curves}
        line_v = lines_by_axis.get(self.ax_V)
        line_m = lines_by_axis.get(self.ax_M)
        if line_v not in self.ax_V.lines or line_m not in self.ax_M.lines:
            return False

        xlim = _compute_x_view(cache.beam_plot.L_mm, cache.points, cache.dists, cache.moms)
        enabled = tab.deflection_enabled()
        try:
            payload = self._compute_deflection_result(
                diag=diag,
                beam_L_mm=cache.beam_plot.L_mm,
                supports=cache.deflection_supports,
                active_supports=cache.active_supports,
                reactions_prescribed=cache.reactions_prescribed,
                params=tab.deflection_params(),
                section_panel=tab.section_panel,
            ) if enabled else None
        except Exception:
            return False

        line_def = self._render_deflection_axis(
            payload=payload,
            xlim=xlim,
            enabled=enabled,
            summary_target=tab,
            unavailable_text="Deformada desactivada.",
        )
        deflection_curve = None
        if line_def is not None:
            deflection_curve = HoverCurve(
                ax=self.ax_defl,
                line=line_def,
                label="δ",
                x_unit="mm",
                y_unit="mm",
                y_display_scale=1.0,
                x_decimals=0,
                y_decimals=1,
            )
        hover.replace_curve(self.ax_defl, deflection_curve)
        self.canvas.draw_idle()
        return True

    def _clear_invalid_reactions_plot(self):
        if self.tabs.currentWidget() is self.tab_reactions:
            self._clear_plot_canvas("Cálculo modificado o inválido: resultados anteriores no vigentes.")

    def _plot_reactions_tab(self, tab: SemiTrailerReactionsTab):
        state = tab.current_plot_state()
        if state is None:
            # Invalidation already withdrew the diagram. Preserve its pending
            # state when an older redraw request arrives before the new solve.
            if tab.get_diag() is not None:
                tab.set_diag(None)
            self._clear_plot_canvas("Cálculo y verificación: complete datos válidos para calcular.")
            return

        xlim = _compute_x_view(state.beam.L_mm, state.point_forces, state.dist_loads, state.moments)
        data = normalize_inputs(state.beam, state.point_forces, state.dist_loads, state.moments)
        render_fbd(self.ax_fbd, data, self._current_style(), y_zoom=1.0, xlim=xlim)
        self.ax_fbd.set_xlabel("x [mm]")
        self.ax_fbd.tick_params(labelbottom=True)

        diag = state.variable_result.diagram if state.variable_result is not None else build_V_M(
            beam_L_mm=state.beam.L_mm,
            point_forces=state.point_forces,
            dist_loads=state.dist_loads,
            moments=state.moments,
            x_start=xlim[0],
            x_end=xlim[1],
        )
        tab.set_diag(diag)

        line_v = None
        line_m = None
        if state.show_vm:
            line_v = render_shear(self.ax_V, diag, y_zoom=1.0, xlim=xlim)
            self.ax_V.set_xlabel("x [mm]")
            self.ax_V.tick_params(labelbottom=True)
            line_m = render_moment(self.ax_M, diag, y_zoom=1.0, xlim=xlim)
            self.ax_M.set_xlabel("x [mm]")
            self.ax_M.tick_params(labelbottom=True)
        else:
            for ax, title in ((self.ax_V, "V(x) desactivado"), (self.ax_M, "M(x) desactivado")):
                ax.clear()
                ax.set_axis_off()
                ax.text(0.5, 0.5, title, ha="center", va="center", transform=ax.transAxes)

        defl_payload = None
        if state.variable_result is not None:
            defl_payload = (state.variable_result, "Perfil explícito EI(x), conjunto completo")
        elif tab.deflection_enabled():
            defl_payload = self._compute_deflection_result(
                diag=diag,
                beam_L_mm=state.beam.L_mm,
                supports=tab.deflection_supports(),
                active_supports=state.active_supports,
                params=tab.deflection_params(),
                section_panel=tab.section_panel,
            )
        line_def = self._render_deflection_axis(
            payload=defl_payload,
            xlim=xlim,
            enabled=tab.deflection_enabled(),
            summary_target=tab,
            unavailable_text="Deformada desactivada.",
        )

        self._setup_diagram_hover(line_v=line_v, line_m=line_m, line_def=line_def)
        self.canvas.draw_idle()

    def _replot_active_tab(self):
        if self.active_tab() is self.tab_laboratory:
            return
        # Resize/redraw callbacks must not republish the pre-edit section while
        # its visible token has not yet been confirmed (or cancelled).
        if self._active_table_edit_pending():
            self._redraw_timer.start(90)
            return
        # An immediate full replot supersedes every queued full or partial request.
        self._redraw_timer.stop()
        self._scheduled_replot_kind = "full"
        self._scheduled_replot_tab = None
        self._resize_timer.stop()
        tab = self.active_tab()
        if tab is self.tab_reactions:
            self._plot_reactions_tab(self.tab_reactions)
            return
        cache = tab.get_cache()
        if tab._preview_pending:
            return
        if cache is None:
            if not tab._validate_required_inputs():
                self._solve_for_tab(tab, suggest=False, interactive=False)
            else:
                self._plot_inputs_for_tab(tab)
            return
        self._plot_triplet(cache, set_diag_on_tab=tab)

    def _plot_inputs_for_tab(self, tab: UnitTab):
        try:
            beam, points, dists, moms, notes = tab.parse_inputs()
            note = f"[{tab.title}] Vista: entradas (sin motor). Largo carrozable = {ceil_text(beam.L_mm)} mm"
            if notes:
                note += "\nNotas:\n- " + "\n- ".join(notes)

            cache = SessionCache(beam_plot=beam, points=points, dists=dists, moms=moms, note_text=note, deflection_supports=None)
            tab.set_view_mode("inputs")
            tab.set_cache(cache)
            tab.set_note(note)
            tab.set_reaction_limit_summary([])
            self._plot_triplet(cache, set_diag_on_tab=tab)

        except Exception as e:
            msg = str(e)
            if msg.startswith("VALIDACION:"):
                tab.set_view_mode("inputs")
                tab.set_cache(None)
                tab.set_note(msg.replace("VALIDACION:", "").strip())
                tab.set_reaction_limit_summary([])
                tab.set_diag(None)
                if tab is self.active_tab():
                    self._clear_plot_canvas(msg.replace("VALIDACION:", "").strip())
                return
            QMessageBox.critical(self, "Error", f"Error al graficar entradas: {e}")
            tab.set_view_mode("inputs")
            tab.set_cache(None)
            tab.set_note(f"Error: {e}")
            tab.set_reaction_limit_summary([])
            tab.set_diag(None)

    # Solve equilibrium
    def _solve_for_tab(self, tab: UnitTab, *, suggest=True, preview=False, interactive=True):
        try:
            if interactive:
                self._finish_export_edits(tab)
            self._redraw_timer.stop()
            tab._position_timer.stop()
            errors = tab._validate_required_inputs()
            if errors:
                head = "No se puede resolver: hay datos requeridos incompletos.\n"
                body = "\n".join([f"- {e}" for e in errors[:12]])
                if len(errors) > 12:
                    body += f"\n- ... y {len(errors) - 12} más."
                tab.set_cache(None)
                tab.set_diag(None)
                tab.set_note(head + body)
                tab._working_solution = None
                tab.tandem_position.status.setText(head + body)
                if tab is self.active_tab():
                    self._clear_plot_canvas("Entrada inválida. Corrija los campos indicados.")
                if interactive:
                    QMessageBox.warning(self, "Validación de entradas", head + body)
                tab.set_reaction_limit_summary([])
                return

            beam_motor, pforces, dloads, moms, pnotes = tab.parse_inputs()
            Lc = float(_spin_value_or_none(tab.Lc))

            kingpin = FixedSupport(
                label="Rp1",
                x_mm=float(_spin_value_or_none(tab.x_front_or_kp)),
                reaction_user=float(_spin_value_or_none(tab.R_front_or_kp))
            )
            tandem = TandemSupport(label="Rt", reaction_user=float(_spin_value_or_none(tab.Rt)))

            directional = None
            if tab._config_uses_directional():
                directional = DirectionalSupport(
                    label="Rd",
                    reaction_user=float(_spin_value_or_none(tab.Rd)),
                    offset_mm=float(tab.directional_offset_for_solver())
                )

            hitch = None
            x_rp2_abs = None
            if tab.is_bitren:
                x_rp2_abs = Lc + float(_spin_value_or_none(tab.x_rp2_rel))
                hitch = FixedSupport(label="Rp2", x_mm=x_rp2_abs, reaction_user=float(_spin_value_or_none(tab.Rp2)))

            unknown_q = UnknownUniformLoad(label="q", span_start_mm=0.0, span_len_mm=Lc)

            case = BeamCase(
                beam=beam_motor,
                point_forces=pforces,
                dist_loads=dloads,
                moments=moms,
                kingpin=kingpin,
                tandem=tandem,
                directional=directional,
                hitch=hitch,
                unknown_uniform=unknown_q,
            )

            res, lift_load, reaction_result = self._resolve_working_position(
                tab, case, Lc, suggest=suggest)
            tab._working_solution = (res, lift_load, reaction_result)

            if tab.is_bitren:
                L_viga_total = float(res.x_t_mm) + 2070.0
            else:
                L_viga_total = float(Lc)

            beam_plot = Beam(L_mm=L_viga_total)

            # Mirror the resolved branch, not the signs/magnitudes of reactions.
            # Rp2 is a load; x_d may remain in res as geometry after axis lift.
            active_supports = [(kingpin.label, float(kingpin.x_mm))]
            if directional is not None and res.x_d_mm is not None and lift_load is None:
                active_supports.append((directional.label, float(res.x_d_mm)))
            active_supports.append((tandem.label, float(res.x_t_mm)))
            # Equivalent inputs remain prescribed reactions, not independent
            # capacities. Never certify a force against that same prescription.
            admissibility = evaluate_support_points(
                active_supports, res.solved_point_forces,
                tab.reaction_limit_values() if tab.uses_real_loads_mode() else {})

            cache = SessionCache(
                beam_plot=beam_plot,
                points=res.solved_point_forces,
                dists=res.solved_dist_loads,
                moms=res.solved_moments,
                note_text="",
                # Two integration references, not compatibility of all constraints.
                deflection_supports=(float(kingpin.x_mm), float(res.x_t_mm)),
                active_supports=tuple(active_supports),
                reactions_prescribed=not tab.uses_real_loads_mode() and reaction_result is None,
                admissibility=admissibility,
                equivalent_q=None if tab.uses_real_loads_mode() else res.solved_dist_loads[-1],
                position_summary=self._position_summary(tab, res),
            )

            self._show_position_reactions(tab, cache, res, preview=preview)
            if preview:
                tab.set_view_mode("solved")
                tab.set_cache(cache)
                tab.set_note(tab.tandem_position.status.text())
                self._plot_triplet(cache, preview=True)
                return
            tab._preview_pending = False

            xlim = _compute_x_view(beam_plot.L_mm, cache.points, cache.dists, cache.moms)
            diag = build_V_M(
                beam_L_mm=beam_plot.L_mm,
                point_forces=cache.points,
                dist_loads=cache.dists,
                moments=cache.moms,
                x_start=xlim[0],
                x_end=xlim[1],
            )
            maxs, mins = self._find_local_extrema_kgcm(diag, xlim)
            eq_diag = self._equilibrium_diagnostics(
                point_forces=cache.points,
                dist_loads=cache.dists,
                moments=cache.moms,
                residual_fy=float(res.residual_Fy),
                residual_m0=float(res.residual_M0),
            )

            note_lines = [
                f"[{tab.title}] Vista: solución (motor).",
                f"Modo de carga = {tab.load_mode()}",
                f"Largo carrozable = {_fmt_plain(Lc, 0)} mm",
                f"Largo viga total = {_fmt_plain(L_viga_total, 0)} mm",
                f"x_t = {format_position_ui(res.x_t_mm)} mm",
            ]
            if tab.uses_real_loads_mode():
                note_lines.append("q equivalente automática = no aplicada")
                note_lines.extend(reaction_notes_ui(
                    res.notes, reaction_result.reacciones if reaction_result is not None else {}))
            else:
                q_load = cache.equivalent_q
                note_lines.append("Carga distribuida equivalente (q calculada): " + describe_equivalent_load(
                    q_load.q_user, (q_load.x0_mm, q_load.x0_mm + q_load.Lq_mm), _fmt_plain))
            if tab.is_bitren and x_rp2_abs is not None:
                note_lines.append(f"Bitren: x_Rp2_abs = {_fmt_plain(x_rp2_abs, 0)} mm")
            if res.x_d_mm is not None:
                note_lines.append(f"x_d = {format_position_ui(res.x_d_mm)} mm")
                ui_dir_offset = tab.directional_offset_from_second_axis()
                if ui_dir_offset is not None:
                    note_lines.append(f"Offset direccional desde 2º eje = {format_position_ui(ui_dir_offset)} mm")
            lift_desc = tab.axis_lift_description(x_t_mm=float(res.x_t_mm), x_d_mm=res.x_d_mm)
            if lift_desc is not None:
                note_lines.append(lift_desc)
            reaction_limit_usages = list(admissibility.supports)
            note_lines.extend(self._reaction_limit_note_lines(reaction_limit_usages))
            if reaction_result is not None:
                if case.hitch is not None:
                    for pf in cache.points:
                        if pf.label == case.hitch.label:
                            note_lines.append(
                                f"{pf.label}: carga transferida conocida y descendente sobre la primera unidad; "
                                f"x={_fmt_plain(pf.x_mm, 0)} mm; P={_fmt_plain(pf.value_user, 2)} kg. "
                                "Control independiente del enganche posterior detallado al final."
                            )
                if tab.uses_real_loads_mode():
                    note_lines.append("Reacciones resultantes de cargas reales:")
                else:
                    note_lines.append("Reacciones recalculadas a posición fija en los apoyos activos:")
                active_labels = {label for label, _ in cache.active_supports}
                for pf in cache.points:
                    if pf.label in active_labels:
                        note_lines.append(
                            f"  {pf.label}: x={format_position_ui(pf.x_mm)} mm -> R={_fmt_plain(pf.value_user, 2)} kg"
                        )

            if maxs:
                note_lines.append("Máximos locales M(x) [kg·cm]:")
                for xi, mi in maxs:
                    note_lines.append(f"  x={_fmt_plain(xi, 0)} mm -> M={_fmt_plain(mi, 2)} kg·cm")
            if mins:
                note_lines.append("Mínimos locales M(x) [kg·cm]:")
                for xi, mi in mins:
                    note_lines.append(f"  x={_fmt_plain(xi, 0)} mm -> M={_fmt_plain(mi, 2)} kg·cm")

            note_lines.append(f"Residual ΣFy = {_fmt_plain(res.residual_Fy, 6)}")
            note_lines.append(f"Residual ΣM0 = {_fmt_plain(res.residual_M0, 6)}")
            note_lines.append(
                f"Chequeo equilibrio (tol 2%): {eq_diag['status']} | "
                f"err ΣFy={_fmt_plain(eq_diag['err_fy_pct'], 3)}% (ref={_fmt_plain(eq_diag['ref_fy'], 2)}), "
                f"err ΣM0={_fmt_plain(eq_diag['err_m0_pct'], 3)}% (ref={_fmt_plain(eq_diag['ref_m0'], 2)})."
            )
            if eq_diag["status"] == "WARNING":
                note_lines.append("Sugerencia: revisar signos de cargas P/q y valores de reacciones.")
                top_terms = eq_diag.get("top_terms", [])
                if top_terms:
                    note_lines.append("Aportes dominantes (magnitud):")
                    for lbl, val in top_terms:
                        note_lines.append(f"  {lbl}: {_fmt_plain(val, 2)}")

            if pnotes:
                note_lines.append("Notas:")
                for n in pnotes:
                    note_lines.append(f"- {n}")

            transfer = tab.transfer_check(cache.points)
            if transfer is not None:
                note_lines.append(transfer.describe(_fmt_plain))
            note_lines.extend(tab.weight_traceability(cache))
            note = "\n".join(note_lines)
            cache.note_text = note

            tab.set_view_mode("solved")
            tab.set_cache(cache)
            tab.set_note(note)
            tab.set_reaction_limit_summary(reaction_limit_usages)

            self._plot_triplet(cache, set_diag_on_tab=tab)

        except Exception as e:
            # Expected geometry/model failures are visible at the tested position,
            # including during a drag; never open a modal dialog per movement.
            tab._working_solution = None
            tab._preview_pending = preview
            tab.set_view_mode("inputs")
            tab.set_cache(None)
            tab.set_note(f"Error: {e}")
            tab.set_reaction_limit_summary([])
            tab.set_diag(None)
            tab.tandem_position.status.setText(str(e).removeprefix("VALIDACION: "))
            if tab is self.active_tab():
                if isinstance(e, UndeterminedTandemReactions):
                    self._draw_undetermined_position(tab, case, Lc)
                else:
                    self._clear_plot_canvas("Sin solución vigente: " + str(e))
            if interactive and not isinstance(e, ValueError):
                QMessageBox.critical(self, "Error", f"Error al resolver equilibrio: {e}")

    def _export_plots_jpg_1200_legacy(self):
        folder = QFileDialog.getExistingDirectory(self, "Seleccionar carpeta destino")
        if not folder:
            return
        try:
            self._hide_diagram_hover()
            self.canvas.draw()
            fig = self.fig
            renderer = fig.canvas.get_renderer()

            path_fbd = f"{folder}/FBD.jpg"
            fig.savefig(
                path_fbd,
                dpi=1200,
                bbox_inches=self.ax_fbd.get_tightbbox(renderer).transformed(fig.dpi_scale_trans.inverted())
            )

            path_v = f"{folder}/V.jpg"
            fig.savefig(
                path_v,
                dpi=1200,
                bbox_inches=self.ax_V.get_tightbbox(renderer).transformed(fig.dpi_scale_trans.inverted())
            )

            path_m = f"{folder}/M.jpg"
            fig.savefig(
                path_m,
                dpi=1200,
                bbox_inches=self.ax_M.get_tightbbox(renderer).transformed(fig.dpi_scale_trans.inverted())
            )

            QMessageBox.information(self, "Exportación", f"Exportado:\n- {path_fbd}\n- {path_v}\n- {path_m}")
        except Exception as e:
            QMessageBox.critical(self, "Exportación", f"Error al exportar: {e}")

    def _export_plots_jpg_1200(self):
        folder = QFileDialog.getExistingDirectory(self, "Seleccionar carpeta destino")
        if not folder:
            return
        try:
            # A section edit may still be waiting for the deferred redraw.
            tab = self.active_tab()
            self._finish_export_edits(tab)
            self._replot_active_tab()
            path_fbd = f"{folder}/FBD.jpg"
            path_v = f"{folder}/V.jpg"
            path_m = f"{folder}/M.jpg"
            path_defl = f"{folder}/Deformada.jpg"

            self._save_axis_snapshot(self.ax_fbd, path_fbd, dpi=1200)
            self._save_axis_snapshot(self.ax_V, path_v, dpi=1200)
            self._save_axis_snapshot(self.ax_M, path_m, dpi=1200)
            context = tab.section_panel._deflection_context or {}
            if "vmin_mm" in context:
                self._save_axis_snapshot(self.ax_defl, path_defl, dpi=1200)
                deflection_message = f"- {path_defl}"
            else:
                deflection_message = ("No se genera ni actualiza Deformada.jpg: "
                                      + context.get("reason", "sin deformación vigente."))

            QMessageBox.information(
                self,
                "ExportaciÃ³n",
                f"Exportado:\n- {path_fbd}\n- {path_v}\n- {path_m}\n{deflection_message}",
            )
        except Exception as e:
            QMessageBox.critical(self, "ExportaciÃ³n", f"Error al exportar: {e}")

    def _snapshot_section_for_export(self, source):
        """Private section inputs, without live providers, results or edit timers."""
        state = deepcopy(source.export_state())
        # The persistence default for zero length is not an export calculation rule.
        state["chapon_length_mm"] = float(source.n_chapon_length.value())
        panel = SectionCheckPanel()
        panel.mat_db = deepcopy(source.mat_db)
        panel.n_beams = source.n_beams
        panel.import_state(state)
        for row in range(source.tbl.rowCount()):
            for col in (source.COL_X, source.COL_HWEB):
                panel.tbl.item(row, col).setText(_get_text(source.tbl, row, col))
        for timer in panel.findChildren(QTimer):
            timer.stop()
        return panel

    def _save_memoria_diagrams(self, tmpdir, cache, diag, deflection):
        """Render only this export's solution; never read the visible axes."""
        xlim = _compute_x_view(cache.beam_plot.L_mm, cache.points, cache.dists, cache.moms)
        data = normalize_inputs(cache.beam_plot, cache.points, cache.dists, cache.moms)
        renderers = [
            ("FBD.jpg", lambda ax: render_fbd(ax, data, self._current_style(), y_zoom=1.0, xlim=xlim,
                                            equivalent_load_label=cache.equivalent_q.label if cache.equivalent_q is not None else None)),
            ("V.jpg", lambda ax: render_shear(ax, diag, y_zoom=1.0, xlim=xlim)),
            ("M.jpg", lambda ax: render_moment(ax, diag, y_zoom=1.0, xlim=xlim)),
        ]
        if deflection is not None and not isinstance(deflection[0], DeflectionUnavailable):
            renderers.append(("Deflection.jpg", lambda ax: render_deflection(ax, deflection[0], y_zoom=1.0, xlim=xlim)))
        paths = {}
        for name, render in renderers:
            fig = plt.Figure(figsize=(10, 3.2))
            FigureCanvasAgg(fig)
            ax = fig.add_subplot(111)
            try:
                render(ax)
                ax.set_xlabel("x [mm]")
                paths[name] = os.path.join(tmpdir, name)
                self._save_axis_snapshot(ax, paths[name])
            finally:
                fig.clear()
        return paths

    @staticmethod
    def _finish_export_edits(tab):
        # A button normally commits the table editor on focus loss. Also handle
        # programmatic/shortcut export while that editor still owns the focus.
        for table in (tab.tbl, tab.section_panel.tbl):
            finish_table_edit(table)
        for spin in tuple(getattr(tab, "_motor_editors", ())):
            tab._normalize_spin_editor_text(spin)
            tab._motor_editors.discard(spin)
        for spin in tab.findChildren(FlexibleDoubleSpinBox):
            if spin.isEnabled() and spin.input_value() is not None:
                spin.interpretText()
        if hasattr(tab, "tandem_position"):
            tab.tandem_position.commit_edit(strict=True)

    def _save_text_schematic(self, path: str, title: str, lines: List[str]):
        fig = plt.Figure(figsize=(8, 3.2))
        ax = fig.add_subplot(111)
        ax.axis("off")
        ax.text(0.5, 0.86, title, ha="center", va="center", fontsize=12, fontweight="bold", transform=ax.transAxes)
        y = 0.66
        for ln in lines:
            ax.text(0.08, y, f"• {ln}", ha="left", va="center", fontsize=10, transform=ax.transAxes)
            y -= 0.16
        fig.tight_layout()
        fig.savefig(path, dpi=300)

    def _export_reactions_memoria_docx(self):
        def _extremos_V(diag_obj, xlim_):
            x, V, _ = diag_obj.sample(n_per_segment=220)
            x = np.asarray(x, dtype=float)
            V = np.asarray(V, dtype=float)
            mask = (x >= xlim_[0]) & (x <= xlim_[1])
            x = x[mask]
            V = V[mask]
            if x.size < 5:
                return [], []
            d = np.diff(V)
            maxs = []
            mins = []
            for i in range(1, len(d)):
                if d[i - 1] > 0 and d[i] <= 0:
                    maxs.append((float(x[i]), float(V[i])))
                if d[i - 1] < 0 and d[i] >= 0:
                    mins.append((float(x[i]), float(V[i])))
            return maxs, mins

        tab = self.tab_reactions
        panel = None
        try:
            self._finish_export_edits(tab)
            tab.recompute_now()
            loads, load_errors, _ = tab._build_loads()
            errors = tab._validate_geometry() + load_errors
            if errors:
                head = "No se puede exportar DOCX: hay datos requeridos incompletos.\n"
                body = "\n".join([f"- {e}" for e in errors[:12]])
                if len(errors) > 12:
                    body += f"\n- ... y {len(errors) - 12} más."
                QMessageBox.warning(self, "Validación de entradas", head + body)
                return

            state = tab.current_plot_state()
            reaction_result = tab._last_result
            if state is None or reaction_result is None:
                raise ValueError("No hay una solución estructural disponible para exportar. " + tab.note_label.text())

            panel = self._snapshot_section_for_export(tab.section_panel)
            mode_index, mode_text = tab.mode.currentIndex(), tab.mode.currentText()
            if state.variable_result is not None:
                mode_text = VARIABLE_EI_MODEL_LABEL
            limits = dict(tab._current_limits())
            admissibility = tab._admissibility
            deflection_params = tab.deflection_params()
            header_defaults = deepcopy(tab.memoria_header or {})
            xlim = _compute_x_view(state.beam.L_mm, state.point_forces, state.dist_loads, state.moments)
            diag = state.variable_result.diagram if state.variable_result is not None else build_V_M(
                beam_L_mm=state.beam.L_mm,
                point_forces=state.point_forces,
                dist_loads=state.dist_loads,
                moments=state.moments,
                x_start=xlim[0],
                x_end=xlim[1],
            )

            maxM, minM = self._find_local_extrema_kgcm(diag, xlim)
            maxV, minV = _extremos_V(diag, xlim)
            all_abs = [(x, abs(v)) for x, v in maxM] + [(x, abs(v)) for x, v in minM]
            if all_abs:
                mmax_x_mm, mmax_kgcm = max(all_abs, key=lambda kv: kv[1])
            else:
                mmax_x_mm, mmax_kgcm = 0.0, 0.0

            unidad_titulo = "Cálculo y verificación"
            default_name = f"Memoria - {unidad_titulo} - {datetime.now().strftime('%Y%m%d')}.docx"
            path, _ = QFileDialog.getSaveFileName(self, "Exportar memoria de cálculo", default_name, "Word (*.docx)")
            if not path:
                return
            if not path.lower().endswith(".docx"):
                path += ".docx"

            tmpdir = tempfile.mkdtemp(prefix="semi_beam_docx_")
            try:
                defl_payload = None
                if state.variable_result is not None:
                    defl_payload = (state.variable_result, "Perfil explícito EI(x), conjunto completo")
                elif deflection_params is not None:
                    defl_payload = self._compute_deflection_result(
                        diag=diag,
                        beam_L_mm=state.beam.L_mm,
                        supports=state.deflection_supports,
                        active_supports=state.active_supports,
                        params=deflection_params,
                        section_panel=panel,
                    )

                export_cache = SessionCache(
                    beam_plot=state.beam, points=state.point_forces, dists=state.dist_loads,
                    moms=state.moments, note_text="", active_supports=state.active_supports,
                    deflection_supports=state.deflection_supports,
                )
                figures = self._save_memoria_diagrams(tmpdir, export_cache, diag, defl_payload)
                path_fbd, path_v, path_m = (figures[name] for name in ("FBD.jpg", "V.jpg", "M.jpg"))
                path_deflection = figures.get("Deflection.jpg", "")

                panel.set_moment_provider(lambda x_mm: float(diag.eval_M(float(x_mm))) / 10.0)
                panel.set_shear_provider(lambda x_mm: float(diag.eval_V(float(x_mm))))
                panel.set_longitudinal_context(diag, domain_mm=(0.0, float(state.beam.L_mm)))
                if defl_payload is not None:
                    defl_result, i_source = defl_payload
                    panel.set_deflection_context(defl_result, i_source=i_source)
                else:
                    panel.set_deflection_context(None)
                panel.clear_results_only()
                panel.refresh_results_from_context()
                panel._timer.stop()
                verification = panel.build_verification_export_payload(tmpdir, dpi=300)

                path_sec = os.path.join(tmpdir, "Secciones.jpg")
                try:
                    panel.export_table_jpg(path_sec, dpi=MEMORIA_EXPORT_IMAGE_DPI)
                except Exception:
                    path_sec = ""

                sec_data = panel.extract_memoria_data()
                sec_rows = list(sec_data.get("rows", []))
                sec_imgs: Dict[str, str] = {}
                for i, sec_name in enumerate(["A-A'", "B-B'", "C-C'", "D-D'", "E-E'"]):
                    pth = os.path.join(tmpdir, f"sec_{i + 1}.jpg")
                    row = sec_rows[i] if i < len(sec_rows) else {}
                    self._save_text_schematic(
                        pth,
                        f"Sección {sec_name}",
                        [
                            f"x = {row.get('x_mm', '-') or '-'} mm",
                            f"h_web = {row.get('h_web_mm', '-') or '-'} mm",
                            f"t_web = {row.get('t_web_in', '-') or '-'} in",
                        ],
                    )
                    sec_imgs[f"sec_{chr(ord('a') + i)}"] = pth

                if mode_index == 0:
                    x_a, x_b = state.deflection_supports
                    apoyos = [
                        ("RA", f"x={_fmt_export(x_a, 0)} mm; R={_fmt_export(float(reaction_result.reacciones.get('R_A', 0.0)), 2)} kg (calculada)"),
                        ("RB", f"x={_fmt_export(x_b, 0)} mm; R={_fmt_export(float(reaction_result.reacciones.get('R_B', 0.0)), 2)} kg (calculada)"),
                    ]
                    dist_perno_mm = x_a
                    dist_eje1_mm = x_a
                    dist_eje2_mm = x_b
                    x_t_result = x_b
                    x_d_result = None
                    p_stab_long_lines = [
                        f"x_A = {_fmt_export(x_a, 0)} mm",
                        f"x_B = {_fmt_export(x_b, 0)} mm",
                        f"ΣFy residual = {_fmt_export(float(reaction_result.Fy_total_residual), 6)}",
                    ]
                else:
                    x_k, x_d, x_t = (position for _label, position in state.active_supports)
                    apoyos = [
                        ("Rk", f"x={_fmt_export(x_k, 0)} mm; R={_fmt_export(float(reaction_result.reacciones.get('R_k', 0.0)), 2)} kg (calculada)"),
                        ("Rd", f"x={_fmt_export(x_d, 0)} mm; R={_fmt_export(float(reaction_result.reacciones.get('R_d', 0.0)), 2)} kg (calculada)"),
                        ("Rt", f"x={_fmt_export(x_t, 0)} mm; R={_fmt_export(float(reaction_result.reacciones.get('R_t', 0.0)), 2)} kg (calculada)"),
                    ]
                    dist_perno_mm = x_k
                    dist_eje1_mm = x_d
                    dist_eje2_mm = x_t
                    x_t_result = x_t
                    x_d_result = x_d
                    p_stab_long_lines = [
                        f"x_k = {_fmt_export(x_k, 0)} mm",
                        f"x_d = {_fmt_export(x_d, 0)} mm",
                        f"x_t = {_fmt_export(x_t, 0)} mm",
                    ]

                p_stab_long = os.path.join(tmpdir, "stab_long.jpg")
                self._save_text_schematic(p_stab_long, "Estabilidad longitudinal (esquema)", p_stab_long_lines)
                p_stab_lat = os.path.join(tmpdir, "stab_lat.jpg")
                self._save_text_schematic(
                    p_stab_lat,
                    "Estabilidad lateral (esquema)",
                    [
                        f"Modo estructural: {mode_text}",
                        f"Cantidad de cargas ingresadas: {len(loads)}",
                        f"ΣM0 residual = {_fmt_export(float(reaction_result.M0_residual), 6)}",
                    ],
                )

                cargas = []
                for load in loads:
                    if isinstance(load, PointForce):
                        cargas.append((load.label, f"P: x={_fmt_export(load.x_mm, 0)} mm; P={_fmt_export(load.value_user, 2)} kg"))
                    elif isinstance(load, DistUniform):
                        cargas.append((load.label, f"q: x0={_fmt_export(load.x0_mm, 6)} mm; L={_fmt_export(load.Lq_mm, 6)} mm; q={_fmt_export(load.q_user, 6)} kg/mm"))
                    elif isinstance(load, PointMoment):
                        cargas.append((load.label, f"M: x={_fmt_export(load.x_mm, 0)} mm; M={_fmt_export(load.M_user_kgmm, 2)} kg·mm"))

                resultados = MemoriaResultados(
                    q_user_kgmm=None,
                    x_t_mm=float(x_t_result),
                    x_d_mm=float(x_d_result) if x_d_result is not None else None,
                    residual_Fy=float(reaction_result.Fy_total_residual),
                    residual_M0=float(reaction_result.M0_residual),
                    extremos_V=[("MAX", float(x), float(v)) for x, v in maxV] + [("MIN", float(x), float(v)) for x, v in minV],
                    extremos_M=[("MAX", float(x), float(v)) for x, v in maxM] + [("MIN", float(x), float(v)) for x, v in minM],
                )
                if defl_payload is not None and state.variable_result is None and not isinstance(defl_payload[0], DeflectionUnavailable):
                    defl_result, i_source = defl_payload
                    resultados = MemoriaResultados(
                        q_user_kgmm=None,
                        x_t_mm=float(x_t_result),
                        x_d_mm=float(x_d_result) if x_d_result is not None else None,
                        residual_Fy=float(reaction_result.Fy_total_residual),
                        residual_M0=float(reaction_result.M0_residual),
                        extremos_V=[("MAX", float(x), float(v)) for x, v in maxV] + [("MIN", float(x), float(v)) for x, v in minV],
                        extremos_M=[("MAX", float(x), float(v)) for x, v in maxM] + [("MIN", float(x), float(v)) for x, v in minM],
                        vmin_mm=float(defl_result.vmin_mm),
                        x_vmin_mm=float(defl_result.x_vmin_mm),
                        utilized_mm=float(defl_result.utilized_mm),
                        allowable_mm=float(defl_result.allowable_mm),
                        deflection_ok=bool(defl_result.ok),
                        i_source=str(i_source),
                    )

                caso = MemoriaCaso(
                    unidad=unidad_titulo,
                    L_carrozable_mm=float(state.beam.L_mm),
                    L_viga_total_mm=float(state.beam.L_mm),
                    descripcion_config=mode_text,
                    modo_carga="Cargas aplicadas; reacciones calculadas",
                    admissibility=admissibility,
                    capacidades=[(name, f"{_fmt_export(value, 2)} kg") for name, value in limits.items()],
                    apoyos=apoyos,
                    cargas=cargas,
                )

                seccion = MemoriaSeccion(
                    materiales=[
                        ("Planchuela sup", f"{sec_data.get('material_top', '')} / σadm={sec_data.get('sigma_top_kgcm2', '-')}"),
                        ("Planchuela inf", f"{sec_data.get('material_bot', '')} / σadm={sec_data.get('sigma_bot_kgcm2', '-')}"),
                        ("Alma", f"{sec_data.get('material_web', '')} / σadm={sec_data.get('sigma_web_kgcm2', '-')}"),
                    ],
                    fs_min=float(sec_data.get("fs_min") or 0.0),
                    n_vigas=int(sec_data.get("n_beams") or 2),
                    parametros=[],
                    tabla=[],
                )

                dlg = MemoriaHeaderDialog(self, defaults=header_defaults)
                if dlg.exec() != QDialog.DialogCode.Accepted:
                    return
                hdr = dlg.values_dict()
                tab.memoria_header = hdr

                header = MemoriaHeader(
                    titulo=f"Memoria de Cálculo — {unidad_titulo}",
                    cliente_proyecto=" - ".join([x for x in [hdr.get("cliente", ""), hdr.get("proyecto", "")] if x]).strip(),
                    autor=hdr.get("autor", ""),
                    fecha=datetime.now(),
                    revision=hdr.get("revision", "A"),
                )

                imgs = {
                    "fbd": path_fbd,
                    "v": path_v,
                    "m": path_m,
                    "deflection": path_deflection,
                    "secciones": path_sec if path_sec else "",
                    **sec_imgs,
                    "stab_long": p_stab_long,
                    "stab_lat": p_stab_lat,
                }
                extras = {
                    "dist_perno_mm": dist_perno_mm,
                    "dist_eje1_mm": dist_eje1_mm,
                    "dist_eje2_mm": dist_eje2_mm,
                    "mmax_kgcm": float(mmax_kgcm),
                    "mmax_x_mm": float(mmax_x_mm),
                }

                export_memoria_docx(
                    path,
                    header=header,
                    caso=caso,
                    resultados=resultados,
                    seccion=seccion,
                    imagenes=imgs,
                    extras=extras,
                    verification=verification,
                )
                QMessageBox.information(self, "Memoria de cálculo", f"DOCX generado:\n{path}")
            finally:
                try:
                    import shutil
                    shutil.rmtree(tmpdir, ignore_errors=True)
                except Exception:
                    pass
        except Exception as e:
            QMessageBox.critical(self, "Memoria de cálculo", f"Error al generar DOCX: {e}")
        finally:
            if panel is not None:
                for timer in panel.findChildren(QTimer):
                    timer.stop()
                panel.close()
                panel.deleteLater()

    def _export_memoria_docx(self):
        tab = self.active_tab()
        if tab is self.tab_reactions:
            self._export_reactions_memoria_docx()
            return
        panel = None
        try:
            self._finish_export_edits(tab)
            errors = tab._validate_required_inputs()
            if errors:
                head = "No se puede exportar DOCX: hay datos requeridos incompletos.\n"
                body = "\n".join([f"- {e}" for e in errors[:12]])
                if len(errors) > 12:
                    body += f"\n- ... y {len(errors) - 12} más."
                QMessageBox.warning(self, "Validación de entradas", head + body)
                return

            if tab._working_solution is None or tab._preview_pending or tab.get_cache() is None:
                self._solve_for_tab(tab, suggest=False, interactive=False)
            if tab._working_solution is None:
                QMessageBox.warning(self, "Sin solución vigente", tab.tandem_position.status.text())
                return
            panel = self._snapshot_section_for_export(tab.section_panel)
            design_context = tab.design_context()
            config_txt = tab.cmb_config.currentText()
            config_txt += "\n" + tab.axis_lift_context_description()
            load_mode = tab.load_mode()
            real_loads = tab.uses_real_loads_mode()
            unidad_titulo = tab.title
            deflection_params = tab.deflection_params()
            header_cache = tab.get_cache()
            header_defaults = deepcopy(header_cache.memoria_header if header_cache else {})
            Lc = float(_spin_value_or_none(tab.Lc))
            beam_motor, pforces, dloads, moms, _ = tab.parse_inputs()

            kingpin = FixedSupport(
                label="Rp1",
                x_mm=float(_spin_value_or_none(tab.x_front_or_kp)),
                reaction_user=float(_spin_value_or_none(tab.R_front_or_kp)),
            )
            tandem = TandemSupport(label="Rt", reaction_user=float(_spin_value_or_none(tab.Rt)))

            directional = None
            if tab._config_uses_directional():
                directional = DirectionalSupport(
                    label="Rd",
                    reaction_user=float(_spin_value_or_none(tab.Rd)),
                    offset_mm=float(tab.directional_offset_for_solver()),
                )

            hitch = None
            if tab.is_bitren:
                hitch = FixedSupport(
                    label="Rp2",
                    x_mm=Lc + float(_spin_value_or_none(tab.x_rp2_rel)),
                    reaction_user=float(_spin_value_or_none(tab.Rp2)),
                )

            case = BeamCase(
                beam=beam_motor,
                point_forces=pforces,
                dist_loads=dloads,
                moments=moms,
                kingpin=kingpin,
                tandem=tandem,
                directional=directional,
                hitch=hitch,
                unknown_uniform=UnknownUniformLoad(label="q", span_start_mm=0.0, span_len_mm=Lc),
            )
            res, lift_load, reaction_result = deepcopy(tab._working_solution)

            L_viga_total = float(res.x_t_mm) + 2070.0 if tab.is_bitren else float(Lc)
            beam_plot = Beam(L_mm=L_viga_total)
            active_supports = [(case.kingpin.label, float(case.kingpin.x_mm))]
            if case.directional is not None and res.x_d_mm is not None and lift_load is None:
                active_supports.append((case.directional.label, float(res.x_d_mm)))
            active_supports.append((case.tandem.label, float(res.x_t_mm)))
            export_cache = SessionCache(
                beam_plot=beam_plot, points=res.solved_point_forces, dists=res.solved_dist_loads,
                moms=res.solved_moments, note_text="", active_supports=tuple(active_supports),
                deflection_supports=(float(case.kingpin.x_mm), float(res.x_t_mm)),
                reactions_prescribed=not real_loads and reaction_result is None,
                equivalent_q=None if real_loads else res.solved_dist_loads[-1],
                position_summary=header_cache.position_summary,
            )
            xlim = _compute_x_view(beam_plot.L_mm, res.solved_point_forces, res.solved_dist_loads, res.solved_moments)
            diag = build_V_M(
                beam_L_mm=beam_plot.L_mm,
                point_forces=res.solved_point_forces,
                dist_loads=res.solved_dist_loads,
                moments=res.solved_moments,
                x_start=xlim[0],
                x_end=xlim[1],
            )
            maxM, minM = self._find_local_extrema_kgcm(diag, xlim)
            all_abs = [(x, abs(v)) for x, v in maxM] + [(x, abs(v)) for x, v in minM]
            if all_abs:
                mmax_x_mm, mmax_kgcm = max(all_abs, key=lambda kv: kv[1])
            else:
                mmax_x_mm, mmax_kgcm = 0.0, 0.0

            default_name = f"Memoria - {unidad_titulo} - {datetime.now().strftime('%Y%m%d')}.docx"
            path, _ = QFileDialog.getSaveFileName(self, "Exportar memoria de cálculo", default_name, "Word (*.docx)")
            if not path:
                return
            if not path.lower().endswith(".docx"):
                path += ".docx"

            tmpdir = tempfile.mkdtemp(prefix="semi_beam_docx_")
            try:
                defl_payload = None
                if deflection_params is not None:
                    defl_payload = self._compute_deflection_result(
                        diag=diag,
                        beam_L_mm=beam_plot.L_mm,
                        supports=export_cache.deflection_supports,
                        active_supports=export_cache.active_supports,
                        reactions_prescribed=export_cache.reactions_prescribed,
                        params=deflection_params,
                        section_panel=panel,
                    )
                figures = self._save_memoria_diagrams(tmpdir, export_cache, diag, defl_payload)
                path_fbd, path_v, path_m = (figures[name] for name in ("FBD.jpg", "V.jpg", "M.jpg"))
                path_deflection = figures.get("Deflection.jpg", "")

                panel.set_moment_provider(lambda x_mm: float(diag.eval_M(float(x_mm))) / 10.0)
                panel.set_shear_provider(lambda x_mm: float(diag.eval_V(float(x_mm))))
                panel.set_longitudinal_context(diag, domain_mm=(0.0, float(beam_plot.L_mm)))
                if defl_payload is not None:
                    defl_result, i_source = defl_payload
                    panel.set_deflection_context(defl_result, i_source=i_source)
                else:
                    panel.set_deflection_context(None)
                panel.clear_results_only()
                panel.refresh_results_from_context()
                panel._timer.stop()
                verification = panel.build_verification_export_payload(tmpdir, dpi=300)

                path_sec = os.path.join(tmpdir, "Secciones.jpg")
                try:
                    panel.export_table_jpg(path_sec, dpi=MEMORIA_EXPORT_IMAGE_DPI)
                except Exception:
                    path_sec = ""

                sec_data = panel.extract_memoria_data()
                sec_rows = sec_data.get("rows", [])
                sec_imgs: Dict[str, str] = {}
                for i, sec_name in enumerate(["A-A'", "B-B'", "C-C'", "D-D'", "E-E'"]):
                    pth = os.path.join(tmpdir, f"sec_{i+1}.jpg")
                    row = sec_rows[i] if i < len(sec_rows) else {}
                    self._save_text_schematic(
                        pth,
                        f"Sección {sec_name}",
                        [
                            f"x = {row.get('x_mm', '-') or '-'} mm",
                            f"h_web = {row.get('h_web_mm', '-') or '-'} mm",
                            f"t_web = {row.get('t_web_in', '-') or '-'} in",
                        ],
                    )
                    sec_imgs[f"sec_{chr(ord('a') + i)}"] = pth

                p_stab_long = os.path.join(tmpdir, "stab_long.jpg")
                self._save_text_schematic(
                    p_stab_long,
                    "Estabilidad longitudinal (esquema)",
                    [
                        f"x_t = {format_position_mm(res.x_t_mm)} mm",
                        f"x_d = {format_position_mm(res.x_d_mm) if res.x_d_mm is not None else '-'} mm",
                        f"modo = {load_mode}",
                        (
                            "q equivalente = no aplicada"
                            if real_loads
                            else f"q = {_fmt_export(float(res.q_user_kg_per_mm), 6)} kg/mm"
                        ),
                    ],
                )
                p_stab_lat = os.path.join(tmpdir, "stab_lat.jpg")
                self._save_text_schematic(
                    p_stab_lat,
                    "Estabilidad lateral (esquema)",
                    [
                        "Modelo simplificado por simetría",
                        "Consultar la verificación de sección",
                        "Este esquema no evalúa estabilidad lateral",
                    ],
                )

                reaction_kind = "reacción prescrita" if export_cache.reactions_prescribed else "reacción calculada"
                apoyos = [
                    (label, f"x={format_position_mm(position)} mm; R={_fmt_export(_point_value(res.solved_point_forces, label), 2)} kg ({reaction_kind})")
                    for label, position in export_cache.active_supports
                ]
                reaction_inputs = [
                    (support.label, f"{_fmt_export(support.reaction_user, 2)} kg")
                    for support in (case.kingpin, case.directional, case.tandem) if support is not None
                ]

                cargas = []
                if case.hitch is not None:
                    cargas.append(("Rp2", f"Carga transferida descendente: x={format_position_mm(case.hitch.x_mm)} mm; P={_fmt_export(case.hitch.reaction_user, 2)} kg. No es apoyo ni cálculo acoplado de ambas unidades."))
                for pf in case.point_forces:
                    cargas.append((pf.label, f"P: x={format_position_mm(pf.x_mm)} mm; P={_fmt_export(pf.value_user, 2)} kg"))
                if lift_load is not None:
                    cargas.append((
                        lift_load.label,
                        (
                            f"Levante automatico: x={format_position_mm(lift_load.x_mm)} mm; "
                            f"P={_fmt_export(lift_load.value_user, 2)} kg descendente. "
                        ),
                    ))
                for dl in case.dist_loads:
                    cargas.append((dl.label, f"q: x0={format_position_mm(dl.x0_mm)} mm; L={format_position_mm(dl.Lq_mm)} mm; q={_fmt_export(dl.q_user, 6)} kg/mm"))
                for pm in case.moments:
                    cargas.append((pm.label, f"M: x={format_position_mm(pm.x_mm)} mm; M={_fmt_export(pm.M_user_kgmm, 2)} kg·mm"))

                q_load = export_cache.equivalent_q
                q_span = None if q_load is None else (q_load.x0_mm, q_load.x0_mm + q_load.Lq_mm)
                resultados = MemoriaResultados(
                    q_user_kgmm=None if real_loads else float(res.q_user_kg_per_mm),
                    q_span_mm=q_span,
                    x_t_mm=float(res.x_t_mm),
                    x_d_mm=float(res.x_d_mm) if res.x_d_mm is not None else None,
                    residual_Fy=float(res.residual_Fy),
                    residual_M0=float(res.residual_M0),
                    extremos_V=[],
                    extremos_M=[("MAX", float(x), float(v)) for x, v in maxM] + [("MIN", float(x), float(v)) for x, v in minM],
                )
                if defl_payload is not None and not isinstance(defl_payload[0], DeflectionUnavailable):
                    defl_result, i_source = defl_payload
                    resultados = MemoriaResultados(
                        q_user_kgmm=None if real_loads else float(res.q_user_kg_per_mm),
                        q_span_mm=q_span,
                        x_t_mm=float(res.x_t_mm),
                        x_d_mm=float(res.x_d_mm) if res.x_d_mm is not None else None,
                        residual_Fy=float(res.residual_Fy),
                        residual_M0=float(res.residual_M0),
                        extremos_V=[],
                        extremos_M=[("MAX", float(x), float(v)) for x, v in maxM] + [("MIN", float(x), float(v)) for x, v in minM],
                        vmin_mm=float(defl_result.vmin_mm),
                        x_vmin_mm=float(defl_result.x_vmin_mm),
                        utilized_mm=float(defl_result.utilized_mm),
                        allowable_mm=float(defl_result.allowable_mm),
                        deflection_ok=bool(defl_result.ok),
                        i_source=str(i_source),
                    )
                caso = MemoriaCaso(
                    unidad=unidad_titulo,
                    L_carrozable_mm=float(Lc),
                    L_viga_total_mm=float(L_viga_total),
                    descripcion_config=config_txt,
                    modo_carga=load_mode,
                    position_summary=export_cache.position_summary,
                    admissibility=evaluate_support_points(
                        export_cache.active_supports, res.solved_point_forces,
                        {support.label: support.reaction_user for support in
                         (case.kingpin, case.directional, case.tandem) if support is not None} if real_loads else {}),
                    capacidades=reaction_inputs if real_loads else [],
                    reacciones_impuestas=[] if real_loads else reaction_inputs,
                    transfer_check=tab.transfer_check(res.solved_point_forces, context=design_context),
                    weight_traceability=tab.weight_traceability(export_cache, context=design_context, fmt=_fmt_export),
                    apoyos=apoyos,
                    cargas=cargas,
                )

                seccion = MemoriaSeccion(
                    materiales=[
                        ("Planchuela sup", f"{sec_data.get('material_top', '')} / σadm={sec_data.get('sigma_top_kgcm2', '-')}"),
                        ("Planchuela inf", f"{sec_data.get('material_bot', '')} / σadm={sec_data.get('sigma_bot_kgcm2', '-')}"),
                        ("Alma", f"{sec_data.get('material_web', '')} / σadm={sec_data.get('sigma_web_kgcm2', '-')}"),
                    ],
                    fs_min=float(sec_data.get("fs_min") or 0.0),
                    n_vigas=int(sec_data.get("n_beams") or 2),
                    parametros=[],
                    tabla=[],
                )

                dlg = MemoriaHeaderDialog(self, defaults=header_defaults)
                if dlg.exec() != QDialog.DialogCode.Accepted:
                    return
                hdr = dlg.values_dict()
                if header_cache is not None:
                    header_cache.memoria_header = hdr

                header = MemoriaHeader(
                    titulo=f"Memoria de Cálculo — {unidad_titulo}",
                    cliente_proyecto=" - ".join([x for x in [hdr.get("cliente", ""), hdr.get("proyecto", "")] if x]).strip(),
                    autor=hdr.get("autor", ""),
                    fecha=datetime.now(),
                    revision=hdr.get("revision", "A"),
                )

                imgs = {
                    "fbd": path_fbd,
                    "v": path_v,
                    "m": path_m,
                    "deflection": path_deflection,
                    "secciones": path_sec if path_sec else "",
                    **sec_imgs,
                    "stab_long": p_stab_long,
                    "stab_lat": p_stab_lat,
                }

                extras = {
                    "dist_perno_mm": float(case.kingpin.x_mm),
                    "dist_eje1_mm": float(res.x_d_mm) if res.x_d_mm is not None else float(res.x_t_mm),
                    "dist_eje2_mm": float(res.x_t_mm),
                    "mmax_kgcm": float(mmax_kgcm),
                    "mmax_x_mm": float(mmax_x_mm),
                }

                export_memoria_docx(
                    path,
                    header=header,
                    caso=caso,
                    resultados=resultados,
                    seccion=seccion,
                    imagenes=imgs,
                    extras=extras,
                    verification=verification,
                )
                QMessageBox.information(self, "Memoria de cálculo", f"DOCX generado:\n{path}")
            finally:
                try:
                    import shutil
                    shutil.rmtree(tmpdir, ignore_errors=True)
                except Exception:
                    pass
        except Exception as e:
            QMessageBox.critical(self, "Memoria de cálculo", f"Error al generar DOCX: {e}")
        finally:
            if panel is not None:
                for timer in panel.findChildren(QTimer):
                    timer.stop()
                panel.close()
                panel.deleteLater()

def main():
    app = QApplication(sys.argv)
    app.setApplicationName("Calculeitor")
    app.setApplicationVersion(APP_VERSION)
    try:
        app.setWindowIcon(QIcon(ensure_calculeitor_icon()))
    except Exception:
        pass
    w = FBDApp()
    w.show()
    sys.exit(app.exec())
