"""Slider coordinates are presentation only; the working geometry stays a float."""
from semi_beam.ui.number_presentation import ceil_text
from math import isfinite, ceil, floor

from PySide6.QtCore import Qt, Signal, QSignalBlocker
from PySide6.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QLabel, QSlider, QComboBox
from semi_beam.ui.numeric_delegate import FlexibleDoubleSpinBox


class UndeterminedTandemReactions(ValueError):
    """Geometry is available, but three prescriptions do not define a new split."""


class PositionSpinBox(FlexibleDoubleSpinBox):
    stepped = Signal(int)

    def textFromValue(self, value):
        return ceil_text(value)

    def stepBy(self, steps):
        if self.input_value() is not None:
            self.stepped.emit(steps)


class PositionStatusLabel(QLabel):
    """Keep wrapped diagnostics fully visible inside the nested form/scroll area."""

    def _fit_height(self):
        if self.wordWrap():
            height = self.heightForWidth(max(1, self.width()))
            if height >= 0 and height != self.minimumHeight():
                self.setMinimumHeight(height)

    def setText(self, text):
        super().setText(text)
        self._fit_height()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit_height()


class TandemPositionControl(QWidget):
    positionChanged = Signal(float)
    released = Signal()
    modelChanged = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.value_label = QLabel("Posición del tándem [mm]: —")
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setAccessibleName("Posición del tándem [mm]")
        self.slider.setEnabled(False)
        self.spin = PositionSpinBox(self)
        self.spin.setAccessibleName("Posición del tándem en milímetros")
        self.spin.setDecimals(15)
        self.spin.setSingleStep(1.0)
        self.spin.setKeyboardTracking(False)
        self.spin.setSuffix(" mm")
        self.spin.setEnabled(False)
        self._editing = False
        self.model = QComboBox(self)
        self.model.setAccessibleName("Modelo de reparto a posición fija")
        self.model.addItem("Reacciones prescritas: sin reparto manual", "prescribed")
        self.model.addItem("Tres apoyos: EI constante (modelo existente)", "constant_ei")
        self.model.hide()
        self.status = PositionStatusLabel("Complete los datos para obtener la posición inicial.")
        self.status.setWordWrap(True)
        self.status.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.value_label)
        controls = QHBoxLayout()
        controls.addWidget(self.slider, 1)
        controls.addWidget(self.spin)
        layout.addLayout(controls)
        layout.addWidget(self.model)
        layout.addWidget(self.status)
        self.position_mm = None
        self.bounds = (0.0, 1.0)
        self.slider.valueChanged.connect(self._changed)
        self.slider.sliderReleased.connect(self.released)
        self.spin.valueChanged.connect(self._spin_changed)
        self.spin.stepped.connect(self._step)
        self.spin.inputEdited.connect(self._start_edit)
        self.spin.editingFinished.connect(self.commit_edit)
        self.model.currentIndexChanged.connect(lambda _: self.modelChanged.emit())

    def _start_edit(self):
        self._editing = True

    def _spin_changed(self, value):
        if value != self.position_mm:
            self.set_position_mm(value)

    def _step(self, steps):
        if self._editing:
            self.commit_edit()
            if self._editing:
                return
        if ceil(self.bounds[0]) > floor(self.bounds[1]):
            return
        self._editing = False
        self.set_position_mm(min(floor(self.bounds[1]), max(ceil(self.bounds[0]), ceil(self.position_mm) + steps)))

    def commit_edit(self, *, strict=False):
        if not self._editing:
            return
        value = self.spin.input_value()
        if value is None:
            message = "Posición del tándem incompleta o fuera del recorrido."
            self.status.setText(message)
            if strict:
                raise ValueError(message)
            return
        self._editing = False
        self.set_position_mm(value)

    def tick_for_mm(self, position):
        lo, hi = self.bounds
        return round((float(position) - lo) / (hi - lo) * self.slider.maximum())

    def refresh(self, position, lo, hi):
        self.position_mm = position
        self.bounds = (float(lo), float(hi))
        blocker = QSignalBlocker(self.slider)
        self.slider.setRange(0, max(1, min(1_000_000_000, round((hi - lo) * 100))))
        self.slider.setSingleStep(max(1, self.tick_for_mm(lo + 1)))
        self.slider.setPageStep(max(1, self.tick_for_mm(lo + 50)))
        self.slider.setEnabled(position is not None and hi > lo)
        if position is not None:
            self.slider.setValue(self.tick_for_mm(position))
        del blocker
        blocker = QSignalBlocker(self.spin)
        self.spin.setEnabled(position is not None and hi > lo)
        if not self._editing:
            self.spin.setRange(lo, hi)
            if position is not None:
                self.spin.setValue(position)
        del blocker
        if position is None:
            blocker = QSignalBlocker(self.model)
            self.model.setCurrentIndex(0)
            self.model.hide()
            self._editing = False
            del blocker
        self._label()

    def _label(self):
        value = "—" if self.position_mm is None else ceil_text(self.position_mm, grouped=True)
        self.value_label.setText(f"Posición del tándem [mm]: {value}")

    def _changed(self, tick):
        lo, hi = self.bounds
        if ceil(lo) > floor(hi):
            return
        self.set_position_mm(min(floor(hi), max(ceil(lo), ceil(lo + (hi - lo) * tick / self.slider.maximum()))))

    def set_position_mm(self, position):
        """Apply a user position, retaining the last exact float through release."""
        position = float(position)
        if not isfinite(position) or not self.bounds[0] <= position <= self.bounds[1]:
            raise ValueError("Posición fuera del recorrido del tándem.")
        changed = position != self.position_mm
        self.refresh(position, *self.bounds)
        if changed:
            self.positionChanged.emit(position)
