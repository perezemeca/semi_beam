from __future__ import annotations

from math import ceil, floor, isfinite
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
from PySide6.QtCore import Qt, Signal, QSignalBlocker

from PySide6.QtGui import QValidator, QColor, QPalette
from PySide6.QtWidgets import (QLineEdit, QStyledItemDelegate, QDoubleSpinBox, QWidget,
                              QApplication, QAbstractItemView, QAbstractItemDelegate)

from semi_beam.ui.number_parsing import (
    normalize_decimal_text,
    try_parse_user_float,
    try_parse_user_number, number_input_help, numeric_text,
)
from semi_beam.ui.number_presentation import ceil_text, fixed_text


TABLE_TEXT_COLOR = "#111111"
TABLE_INPUT_BG = "#FFFFFF"
TABLE_READONLY_BG = "#EEF2F6"
TABLE_OK_BG = "#DFF3E4"
TABLE_ERROR_BG = "#FFDCDC"
TABLE_SELECTION_BG = "#2F6DB2"
TABLE_SELECTION_TEXT = "#FFFFFF"
TABLE_GRID_COLOR = "#C7CED6"
TABLE_HEADER_BG = "#E8EDF3"


COLLAPSIBLE_STYLE = """
    QToolButton { border: none; background: palette(window); color: palette(window-text);
                  padding: 4px 6px; text-align: left; font-weight: 600; }
    QToolButton:checked { background: palette(window); color: palette(window-text); }
    QToolButton:hover { background: palette(alternate-base); color: palette(text); }
    QToolButton:pressed { background: palette(highlight); color: palette(highlighted-text); }
    QToolButton:focus { outline: none; }
"""


def table_color(color):
    """Paired semantic cell colours; preserve the existing light scheme."""
    palette = QApplication.palette()
    if palette.color(QPalette.Window).lightness() >= 128:
        return color
    return {TABLE_TEXT_COLOR: palette.color(QPalette.Text).name(),
            TABLE_INPUT_BG: palette.color(QPalette.Base).name(),
            TABLE_READONLY_BG: "#303843", TABLE_OK_BG: "#244633",
            TABLE_ERROR_BG: "#572a32"}.get(color, color)


def status_text_color(color):
    if QApplication.palette().color(QPalette.Window).lightness() < 128:
        return {"#1F1F1F": "#eeeeee", "#0A7F2E": "#79dfa2",
                "#B00020": "#ff9aa9", "#805500": "#f2cb7e"}.get(color, color)
    return color


def finish_table_edit(table):
    """Commit the visible token before a direct solve/save/export action."""
    if table.state() != QAbstractItemView.EditingState:
        return
    editor = QApplication.focusWidget()
    if editor is None or not table.isAncestorOf(editor):
        raise ValueError("Finalice la edición de la celda seleccionada.")
    table.commitData(editor)
    table.closeEditor(editor, QAbstractItemDelegate.NoHint)


def ensure_no_rejected_edits(widget):
    """A save must not turn a rejected manual token into imported numeric data."""
    from PySide6.QtWidgets import QTableWidget
    for table in widget.findChildren(QTableWidget):
        for row in range(table.rowCount()):
            for col in range(table.columnCount()):
                item = table.item(row, col)
                if item is not None and item.data(Qt.UserRole + 71):
                    delegate = table.itemDelegateForIndex(table.model().index(row, col))
                    raise ValueError(number_input_help(getattr(delegate, 'input_decimals', 0)))
    for spin in widget.findChildren(FlexibleDoubleSpinBox):
        if spin.isEnabled() and spin._user_edited and spin.input_value() is None:
            raise ValueError(number_input_help(spin.input_decimals))


def read_numeric_cell(table, row, column):
    """Validate the complete cell, including its delegate's range."""
    item = table.item(row, column)
    if item is None:
        return None
    delegate = table.itemDelegateForColumn(column)
    minv = getattr(delegate, "minv", float("-inf"))
    maxv = getattr(delegate, "maxv", float("inf"))
    value = try_parse_user_float(item.text(), allow_negative=minv < 0.0)
    if item.data(Qt.UserRole + 71):
        return None
    if value is None or not minv <= value <= maxv:
        return None
    return value


def _integer_range_help(minv, maxv):
    if minv is None:
        return ""
    lo = ceil(minv) if isfinite(minv) else minv
    hi = floor(maxv) if isfinite(maxv) else maxv
    if lo > hi:
        return " El rango actual no admite valores enteros."
    return f" Enteros permitidos: {lo} a {hi}."


def _range_help(minv, maxv, decimal_places):
    if not decimal_places:
        return _integer_range_help(minv, maxv)
    return "" if minv is None else f" Rango: {fixed_text(minv)} a {fixed_text(maxv)}."


def _mark_editor(editor, valid, *, optional=False, minv=None, maxv=None, decimal_places=0):
    invalid = not valid and not (optional and not editor.text().strip())
    editor.setProperty("numericInputInvalid", invalid)
    range_help = _range_help(minv, maxv, decimal_places)
    editor.setToolTip(number_input_help(decimal_places) + range_help)
    bg = table_color(TABLE_ERROR_BG) if invalid else "palette(base)"
    editor.setStyleSheet("QLineEdit { background: " + bg + "; color: palette(text); "
                        "selection-background-color: palette(highlight); selection-color: palette(highlighted-text); }")


def _retain_invalid_cell(editor, model, index, minv, maxv, decimal_places=0):
    """Keep the rejected token visible; never replace it with zero or blank."""
    raw = editor.text()
    value = try_parse_user_number(raw, decimal_places=decimal_places, allow_negative=minv < 0.0)
    invalid = bool(raw.strip()) and (value is None or not minv <= value <= maxv)
    help_text = number_input_help(decimal_places) + _range_help(minv, maxv, decimal_places)
    model.setData(index, help_text if invalid else "", Qt.ToolTipRole)
    model.setData(index, QColor(table_color(TABLE_ERROR_BG if invalid else TABLE_INPUT_BG)), Qt.BackgroundRole)
    model.setData(index, QColor(table_color(TABLE_TEXT_COLOR)), Qt.ForegroundRole)
    if invalid:
        model.setData(index, raw)
    model.setData(index, invalid, Qt.UserRole + 71)
    return invalid


def combo_cell_style(background: str = TABLE_INPUT_BG) -> str:
    background = "palette(base)" if background == TABLE_INPUT_BG else table_color(background)
    return (
        "QComboBox {"
        f"background-color: {background};"
        "color: palette(text);"
        "selection-background-color: palette(highlight);"
        "selection-color: palette(highlighted-text);"
        "padding: 0 6px;"
        "}"
        "QComboBox QAbstractItemView {"
        "background-color: palette(base);"
        "color: palette(text);"
        "selection-background-color: palette(highlight);"
        "selection-color: palette(highlighted-text);"
        "}"
    )


def apply_table_readability_style(tbl) -> None:
    tbl.setItemDelegate(IntegerDisplayDelegate(tbl))
    tbl.setStyleSheet(
        f"""
        QTableWidget {{
            background-color: palette(base);
            color: palette(text);
            gridline-color: palette(mid);
            selection-background-color: palette(highlight);
            selection-color: palette(highlighted-text);
            alternate-background-color: palette(alternate-base);
        }}
        QHeaderView::section {{
            background-color: palette(button);
            color: palette(text);
            padding: 4px 6px;
            border: 1px solid palette(mid);
            font-weight: 600;
        }}
        QTableWidget::item:selected {{
            background-color: palette(highlight);
            color: palette(highlighted-text);
        }}
        QLineEdit, QAbstractSpinBox {{
            background-color: palette(base);
            color: palette(text);
            selection-background-color: palette(highlight);
            selection-color: palette(highlighted-text);
            border: 1px solid #7F8C9A;
            padding: 0 4px;
        }}
        QComboBox {{
            background-color: palette(base);
            color: palette(text);
            selection-background-color: palette(highlight);
            selection-color: palette(highlighted-text);
            padding: 0 6px;
        }}
        QComboBox QAbstractItemView {{
            background-color: palette(base);
            color: palette(text);
            selection-background-color: palette(highlight);
            selection-color: palette(highlighted-text);
        }}
        """
    )


class IntegerDisplayDelegate(QStyledItemDelegate):
    def displayText(self, value, locale):
        text = str(value)
        number, separator, status = text.partition(" — ")
        return ceil_text(number) + separator + status if try_parse_user_float(number) is not None else text


class DecimalDisplayDelegate(QStyledItemDelegate):
    def displayText(self, value, locale):
        text = str(value)
        number, separator, status = text.partition(" — ")
        return fixed_text(number) + separator + status if try_parse_user_float(number) is not None else text


class NumericInputDelegate(IntegerDisplayDelegate):
    inputEdited = Signal()

    def displayText(self, value, locale):
        if self.input_decimals:
            return DecimalDisplayDelegate.displayText(self, value, locale)
        return super().displayText(value, locale)

    def initStyleOption(self, option, index):
        super().initStyleOption(option, index)
        if index.data(Qt.UserRole + 71):
            option.text = str(index.data())

    def setEditorData(self, editor, index):
        # dataChanged also fires for colours/tooltips while the cell is edited.
        # Only the initial population owns the editor text/cursor/selection.
        if editor.property("numericEditorInitialized"):
            return
        editor.setProperty("numericEditorInitialized", True)
        value = index.data()
        text = "" if value is None else str(value)
        editor.setText(text if index.data(Qt.UserRole + 71) else self.displayText(text, editor.locale()))
        editor.setProperty("numericOriginalText", editor.text())
        editor.setModified(False)

    def setModelData(self, editor, model, index):
        if (editor.property("numericEditorInitialized") and not editor.isModified()
                and editor.text() == editor.property("numericOriginalText")):
            return
        # One atomic publication: metadata must not refresh the editor between
        # reading the token and writing the value, or trigger partial consumers.
        with QSignalBlocker(model):
            self._write_model_data(editor, model, index)
        model.dataChanged.emit(index, index, [])


class NullableFloatDelegate(NumericInputDelegate):
    """Explicit input policy over unchanged, possibly fractional model data."""
    def __init__(self, parent=None, *, decimals: int = 2, minv: float = -1e18, maxv: float = 1e18, input_decimals=0):
        self.input_decimals = input_decimals
        super().__init__(parent)
        self.decimals = int(decimals)
        self.minv = float(minv)
        self.maxv = float(maxv)

    def createEditor(self, parent, option, index):
        ed = QLineEdit(parent)
        ed.setAlignment(Qt.AlignCenter)
        ed.setStyleSheet(
            f"""
            QLineEdit {{
                background-color: palette(base);
                color: palette(text);
                selection-background-color: palette(highlight);
                selection-color: palette(highlighted-text);
            }}
            """
        )
        ed.setToolTip(number_input_help(self.input_decimals))
        ed.textChanged.connect(lambda text: _mark_editor(ed, self._valid_text(text), optional=True, minv=self.minv, maxv=self.maxv, decimal_places=self.input_decimals))
        ed.textEdited.connect(lambda _text: self.inputEdited.emit())
        return ed

    def _valid_text(self, text):
        value = try_parse_user_number(text, decimal_places=self.input_decimals, allow_negative=self.minv < 0.0)
        return value is not None and self.minv <= value <= self.maxv

    def _write_model_data(self, editor, model, index):
        if _retain_invalid_cell(editor, model, index, self.minv, self.maxv, self.input_decimals):
            return
        t = normalize_decimal_text(editor.text() or "", allow_negative=self.minv < 0.0)
        if not t.strip():
            model.setData(index, "")
            return
        v = try_parse_user_float(t, allow_negative=self.minv < 0.0)
        if v is None or v < self.minv or v > self.maxv:
            model.setData(index, "")
            return

        model.setData(index, numeric_text(v).removesuffix(".0") if self.input_decimals else str(int(v)))


class SpinBoxDelegate(NumericInputDelegate):
    """
    Editor numérico de tabla con texto normalizado.
    Permite estados parciales y confirma el valor con rango min/max al cerrar.
    """
    def __init__(
        self,
        parent=None,
        *,
        minv: float = 0.0,
        maxv: float = 1e12,
        decimals: int = 1,
        step: float = 10.0,
        blank_is_min: bool = True,
        input_decimals=0,
    ):
        self.input_decimals = input_decimals
        super().__init__(parent)
        self.minv = float(minv)
        self.maxv = float(maxv)
        self.decimals = int(decimals)
        self.step = float(step)
        self.blank_is_min = bool(blank_is_min)

    def createEditor(self, parent, option, index):
        ed = QLineEdit(parent)
        ed.setAlignment(Qt.AlignCenter)
        ed.setStyleSheet(
            f"""
            QLineEdit {{
                background-color: palette(base);
                color: palette(text);
                selection-background-color: palette(highlight);
                selection-color: palette(highlighted-text);
            }}
            """
        )
        ed.setToolTip(number_input_help(self.input_decimals))
        ed.textChanged.connect(lambda text: _mark_editor(ed, self._valid_text(text), optional=True, minv=self.minv, maxv=self.maxv, decimal_places=self.input_decimals))
        ed.textEdited.connect(lambda _text: self.inputEdited.emit())
        return ed

    def _valid_text(self, text):
        value = try_parse_user_number(text, decimal_places=self.input_decimals, allow_negative=self.minv < 0.0)
        return value is not None and self.minv <= value <= self.maxv

    def _write_model_data(self, editor, model, index):
        if _retain_invalid_cell(editor, model, index, self.minv, self.maxv, self.input_decimals):
            return
        t = normalize_decimal_text(editor.text() or "", allow_negative=self.minv < 0.0)
        if not t.strip():
            model.setData(index, "")
            return
        v = try_parse_user_float(t, allow_negative=self.minv < 0.0)
        if v is None or v < self.minv or v > self.maxv:
            model.setData(index, "")
            return
        if self.blank_is_min and abs(v - self.minv) < 1e-12:
            model.setData(index, "")
            return
        model.setData(index, numeric_text(v).removesuffix(".0") if self.input_decimals else str(int(v)))


class FlexibleDoubleSpinBox(QDoubleSpinBox):
    """Semantic display/input precision over exact programmatic doubles.

    An untouched rounded display must never be interpreted as a user edit.
    Invalid tokens remain visible and block consumers through input_value().
    """
    inputEdited = Signal()

    def __init__(self, parent=None, *, input_decimals=0):
        self.input_decimals = input_decimals
        self._user_edited = False
        super().__init__(parent)
        # Precision belongs to the value; textFromValue owns presentation.
        super().setDecimals(323)
        super().setSingleStep(10 ** -self.input_decimals)
        self.setKeyboardTracking(False)
        self.setToolTip(number_input_help(self.input_decimals))
        self.lineEdit().textChanged.connect(self._mark_input)
        self.lineEdit().textEdited.connect(self._edited)

    def setDecimals(self, _decimals):
        """Legacy callers may specify display decimals; never quantize data."""
        super().setDecimals(323)

    def setSingleStep(self, _step):
        super().setSingleStep(10 ** -self.input_decimals)

    def setValue(self, value):
        self._user_edited = False
        super().setValue(value)
        self._mark_input(self.lineEdit().text())

    def _edited(self, _text):
        self._user_edited = True
        self._mark_input(_text)
        self.inputEdited.emit()

    def _untouched(self):
        return (not self._user_edited and
                self.lineEdit().text() == self.prefix() + self.textFromValue(self.value()) + self.suffix())

    def _allows_negative(self) -> bool:
        return float(self.minimum()) < 0.0

    def _numeric_part(self, text):
        # Only remove decorations owned by this widget, not arbitrary units.
        if self.prefix() and text.startswith(self.prefix()):
            text = text[len(self.prefix()):]
        if self.suffix() and text.endswith(self.suffix()):
            text = text[:-len(self.suffix())]
        return text

    def input_value(self):
        if self._untouched():
            return self.value()
        text = self._numeric_part(self.lineEdit().text())
        value = try_parse_user_number(text, decimal_places=self.input_decimals, allow_negative=self._allows_negative())
        if value is None or not self.minimum() <= value <= self.maximum():
            return None
        return value

    def _mark_input(self, _text):
        _mark_editor(self.lineEdit(), self.input_value() is not None, minv=self.minimum(), maxv=self.maximum(), decimal_places=self.input_decimals)

    def interpretText(self):
        if self.input_value() is not None:
            super().interpretText()
            self._user_edited = False

    def focusOutEvent(self, event):
        if self.input_value() is None:
            # Qt's default correction restores the previous value on focus loss.
            # Keep the invalid token instead so every consumer can reject it.
            QWidget.focusOutEvent(self, event)
            self.editingFinished.emit()
        else:
            super().focusOutEvent(event)

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key_Return, Qt.Key_Enter) and self.input_value() is None:
            self.editingFinished.emit()
            event.accept()
            return
        super().keyPressEvent(event)

    def stepBy(self, steps):
        if self.input_value() is not None:
            if self.input_decimals:
                # Only an explicit step adopts the displayed value. Decimal
                # arithmetic prevents a 0.01 step from accumulating float noise.
                quantum = Decimal('0.01')
                value = Decimal(fixed_text(self.input_value())) + steps * quantum
                lo = Decimal(str(self.minimum())).quantize(quantum, rounding=ROUND_CEILING)
                hi = Decimal(str(self.maximum())).quantize(quantum, rounding=ROUND_FLOOR)
                if lo <= hi:
                    self.setValue(float(min(hi, max(lo, value))))
                return
            value = ceil(self.input_value()) + steps
            lo, hi = ceil(self.minimum()), floor(self.maximum())
            if lo <= hi:
                self.setValue(min(hi, max(lo, value)))

    def validate(self, text: str, pos: int):
        normalized = self._numeric_part(text or "")
        if normalized in {"", "-", ".", "-."}:
            return (QValidator.Intermediate, text, pos)
        value = try_parse_user_number(normalized, decimal_places=self.input_decimals, allow_negative=self._allows_negative())
        if value is None:
            return (QValidator.Intermediate, text, pos)
        if float(self.minimum()) <= value <= float(self.maximum()):
            return (QValidator.Acceptable, text, pos)
        return (QValidator.Intermediate, text, pos)

    def valueFromText(self, text: str) -> float:
        if self._untouched():
            return super().value()
        value = try_parse_user_number(self._numeric_part(text or ""), decimal_places=self.input_decimals, allow_negative=self._allows_negative())
        if value is None:
            return super().value()
        return float(value)

    def textFromValue(self, value: float) -> str:
        return fixed_text(value) if self.input_decimals else ceil_text(value)
