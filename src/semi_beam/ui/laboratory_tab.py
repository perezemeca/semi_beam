"""Native controls and results for the independent Lambert load laboratory."""
from semi_beam.ui.number_presentation import ceil_text
from copy import deepcopy
from html import escape
import json
from math import isfinite, ceil, floor
from pathlib import Path
from threading import Event

from PySide6.QtCore import Qt, Signal, QObject, QRunnable, QThreadPool, QTimer
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QScrollArea,
    QLabel, QLineEdit, QSlider, QPushButton, QComboBox, QCheckBox, QListWidget, QListWidgetItem,
    QGroupBox, QFileDialog, QColorDialog, QTableWidget, QTableWidgetItem, QHeaderView)
from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg

from semi_beam.laboratory.study import Study, read_study, serialize_study
from semi_beam.sections.web_configuration import web_migration_notice
from semi_beam.laboratory.tandem import resolve_case, travel
from semi_beam.laboratory.compare import selected_rows, warning, configuration, envelope_at
from semi_beam.view.laboratory import draw_figure, describe
from .number_parsing import try_parse_user_float, try_parse_user_integer, numeric_text, NUMBER_INPUT_HELP
from .laboratory_verification import LaboratoryVerification
from .numeric_delegate import FlexibleDoubleSpinBox


class NumericField(QWidget):
    """Exact text value plus integer UI slider; synchronization never clamps state."""
    changed = Signal(float)
    textEditing = Signal()

    def __init__(self, title, value, lo, hi, unit, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 2, 0, 3)
        row = QHBoxLayout()
        row.addWidget(QLabel(title))
        self.edit = QLineEdit()
        self.edit.setMaximumWidth(132)
        self.edit.setAlignment(Qt.AlignRight)
        self.edit.setAccessibleName(title+' ['+unit+']')
        self.edit.setToolTip(NUMBER_INPUT_HELP)
        row.addWidget(self.edit)
        row.addWidget(QLabel(unit))
        layout.addLayout(row)
        slider_row = QHBoxLayout()
        minus, plus = QPushButton('−'), QPushButton('+')
        minus.setFixedWidth(24)
        plus.setFixedWidth(24)
        minus.setAccessibleName(title+': disminuir 1 '+unit)
        plus.setAccessibleName(title+': aumentar 1 '+unit)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setAccessibleName(title+', slider')
        self.slider.setSingleStep(1)
        self.slider.setPageStep(1)
        self.slider.setTracking(True)
        slider_row.addWidget(minus)
        slider_row.addWidget(self.slider)
        slider_row.addWidget(plus)
        layout.addLayout(slider_row)
        self.set_range(lo, hi)
        self.set_value(value)
        self.edit.textChanged.connect(self._text)
        self.edit.editingFinished.connect(self.commit_edit)
        self.slider.valueChanged.connect(self._slide)
        minus.clicked.connect(lambda: self._step(-1))
        plus.clicked.connect(lambda: self._step(1))

    def set_range(self, lo, hi):
        self.lo, self.hi = lo, max(lo, hi)
        self.slider.blockSignals(True)
        self.slider.setRange(ceil(min(lo, 2147483647)), floor(min(max(lo, hi), 2147483647)))
        self.slider.blockSignals(False)
        self.slider.setToolTip(f'Rango del control: {ceil_text(lo)}–{ceil_text(hi)}; paso 1. Los datos importados conservan su valor.')

    def set_value(self, value):
        self._value = value
        self.edit.setProperty('numericInputInvalid', False)
        self.edit.setModified(False)
        self.edit.blockSignals(True)
        self.edit.setText(ceil_text(value) if isfinite(value) else '')
        self.edit.blockSignals(False)
        self._sync(value)

    def _sync(self, value):
        self.slider.blockSignals(True)
        if isfinite(value):
            self.slider.setValue(round(max(self.slider.minimum(), min(self.slider.maximum(), value))))
        self.slider.blockSignals(False)
        self.edit.setStyleSheet('' if isfinite(value) else 'QLineEdit { background: #ffe0dc; color: #203e49; }')

    def _text(self, text):
        self.textEditing.emit()
        value = try_parse_user_integer(text)
        valid = value is not None and self.lo <= value <= self.hi
        self.edit.setProperty('numericInputInvalid', not valid)
        self._sync(value if valid else float('nan'))

    def commit_edit(self):
        if not self.edit.isModified():
            return
        value = try_parse_user_integer(self.edit.text())
        if value is not None and self.lo <= value <= self.hi:
            self.set_value(value)
            self.changed.emit(value)

    def _slide(self, value):
        self.set_value(value)
        self.changed.emit(float(value))

    def _step(self, delta):
        if self.edit.property('numericInputInvalid'):
            return
        value = ceil(self._value) if isfinite(self._value) else 0
        self._slide(max(ceil(self.lo), min(floor(self.hi), value+delta)))


class _Signals(QObject):
    finished = Signal(int, object, object)


def _key(state):
    s = dict(state)
    if s.get('autoTandem'):
        s.pop('b', None)
        s.pop('d', None)
    return json.dumps(s, sort_keys=True, allow_nan=True)


class _Calculate(QRunnable):
    def __init__(self, revision, cases, cache, stopped):
        super().__init__()
        self.revision, self.cases, self.cache, self.stopped = revision, cases, cache, stopped
        self.cancelled = Event()
        self.signals = _Signals()

    def run(self):
        rows, new_cache = [], {}
        def cancelled():
            return self.stopped.is_set() or self.cancelled.is_set()
        try:
            for c in self.cases:
                if cancelled():
                    raise InterruptedError()
                key = _key(c['state'])
                if key in self.cache:
                    result, error, b, d = self.cache[key]
                    c['state'].update(b=b, d=d)
                else:
                    try:
                        result, error = resolve_case(c['state'], cancelled), None
                    except (ValueError, ArithmeticError) as exc:
                        result, error = None, str(exc)
                    b, d = c['state']['b'], c['state']['d']
                new_cache[key] = (result, error, b, d)
                rows.append(dict(c, result=result, error=error))
        except InterruptedError:
            self.signals.finished.emit(self.revision, [], {})
            return
        except Exception as exc:
            rows = [dict(c, result=None, error=f'No se pudo calcular: {exc}') for c in self.cases]
        self.signals.finished.emit(self.revision, rows, new_cache)


class LaboratoryTab(QWidget):
    """Left tab controls; results_widget occupies the existing right plot area."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.study = Study()
        self.fields = {}
        self._length_edit_baseline = None
        self.rows = []
        self._revision = 0
        self._cache = {}
        self._worker = None
        self._stopped = Event()
        self._pool = QThreadPool.globalInstance()
        self.destroyed.connect(lambda _object=None, stopped=self._stopped: stopped.set())
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._calculate)
        self._build_results()
        self._rebuild()
        self._calculate()

    def _button(self, text, fn, layout, row=None, col=None):
        button = QPushButton(text)
        button.clicked.connect(lambda: self._action(fn))
        if row is None:
            layout.addWidget(button)
        else:
            layout.addWidget(button, row, col)
        return button

    def _action(self, fn):
        try:
            fn()
        except (ValueError, OSError) as exc:
            self.file_status.setText(str(exc))

    def _label(self, text, layout):
        label = QLabel(text)
        label.setTextFormat(Qt.PlainText)
        label.setWordWrap(True)
        label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(label)
        return label

    def _build_results(self):
        self.results_widget = QWidget()
        root = QVBoxLayout(self.results_widget)
        study_row = QHBoxLayout()
        study_row.addWidget(QLabel('Estudio'))
        self.study_name = QLineEdit(self.study.data['name'])
        self.study_name.setMaxLength(100)
        self.study_name.textEdited.connect(lambda t: self.study.data.update(name=t))
        study_row.addWidget(self.study_name)
        self._button('Guardar estudio', self.save_dialog, study_row)
        self._button('Cargar estudio', self.load_dialog, study_row)
        self.undo_load_button = self._button('Deshacer carga', lambda: self._model_action(self.study.undo_load), study_row)
        root.addLayout(study_row)
        export_row = QHBoxLayout()
        self.comparing = QCheckBox('Comparar casos seleccionados')
        self.comparing.toggled.connect(lambda v: self._view_change('comparing', v))
        self.envelope = QCheckBox('Envolventes superior e inferior')
        self.envelope.setChecked(True)
        self.envelope.toggled.connect(lambda v: self._view_change('showEnvelope', v))
        export_row.addWidget(self.comparing)
        export_row.addWidget(self.envelope)
        root.addLayout(export_row)
        self.file_status = self._label('', root)
        self.status = self._label('', root)
        self.status.setStyleSheet('padding: 8px; background: #edf4f4; color: #203e49;')
        self.summary = self._label('', root)
        self.verification = LaboratoryVerification(self)
        self.verification.definitionChanged.connect(self._beam_changed)
        root.addWidget(self.verification.summary)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        content = QWidget()
        content_layout = QVBoxLayout(content)
        # Import at construction time: main_window also owns LaboratoryTab.
        from .main_window import CollapsibleBox
        self.beam_box = CollapsibleBox('Verificación de viga · definición y resultados')
        self.beam_box._btn.setFocusPolicy(Qt.StrongFocus)
        self.beam_box.content_layout().addWidget(self.verification)
        content_layout.addWidget(self.beam_box)
        self.figure = Figure(figsize=(10, 9))
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.canvas.setMinimumHeight(850)
        content_layout.addWidget(self.canvas)
        self.details = CollapsibleBox('Detalle de resultados')
        self.details._btn.setFocusPolicy(Qt.StrongFocus)
        content_layout.addWidget(self.details)
        detail_layout = self.details.content_layout()
        self.probe = self._label('Recorré los diagramas para consultar una sección.', detail_layout)
        self.probe.setTextFormat(Qt.RichText)
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(['Caso / configuración', 'V máx. [kgf]', 'V mín. [kgf]', 'M máx. [kgf·m]', 'M mín. [kgf·m]', 'Estado'])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setMinimumHeight(180)
        detail_layout.addWidget(self.table)
        self._label('Comparación de esfuerzos completos del vehículo y verificación de sección son funciones diferenciadas. '
                    'El verificador utiliza dos largueros, materiales y refuerzos definidos. '
                    'No se verifican estabilidad, fatiga, soldaduras ni deformaciones.', content_layout)
        scroll.setWidget(content)
        root.addWidget(scroll)
        self.canvas.mpl_connect('motion_notify_event', self._cursor)
        self.axes, self._cursor_lines = [], []

    def _rebuild(self):
        self.verification.restore(self.study.data.get('beam'))
        self._length_edit_baseline = None
        if self.layout() is None:
            layout = QVBoxLayout(self)
            layout.setContentsMargins(0, 0, 0, 0)
            self.scroll = QScrollArea()
            self.scroll.setWidgetResizable(True)
            layout.addWidget(self.scroll)
        previous_scroll = self.scroll.verticalScrollBar().value()
        old = self.scroll.takeWidget()
        if old:
            old.deleteLater()
        host = QWidget()
        layout = QVBoxLayout(host)
        self.fields = {}
        self.case_list = QListWidget()
        self.case_list.setMaximumHeight(150)
        for c in self.study.data['cases']:
            item = QListWidgetItem(c['name'])
            item.setData(Qt.UserRole, c['id'])
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked if c['visible'] else Qt.Unchecked)
            item.setForeground(QColor(c['color']))
            self.case_list.addItem(item)
            if c is self.study.active:
                self.case_list.setCurrentItem(item)
        layout.addWidget(QLabel('Casos · checks para comparar'))
        layout.addWidget(self.case_list)
        self.case_list.currentItemChanged.connect(self._select)
        self.case_list.itemChanged.connect(self._visible)
        buttons = QGridLayout()
        self._button('Nuevo vacío', lambda: self._model_action(self.study.add), buttons, 0, 0)
        self._button('Duplicar', lambda: self._model_action(lambda: self.study.add(True)), buttons, 0, 1)
        self.delete_button = self._button('Eliminar', lambda: self._model_action(self.study.delete), buttons, 1, 0)
        self.delete_button.setEnabled(len(self.study.data['cases']) > 1)
        self.undo_delete_button = self._button('Deshacer eliminación', lambda: self._model_action(self.study.undo_delete), buttons, 1, 1)
        self.undo_delete_button.setEnabled(self.study.deleted is not None)
        self._button('Restablecer ejemplo', lambda: self._model_action(self.study.reset), buttons, 2, 0)
        self._button('Color del caso', self._color, buttons, 2, 1)
        layout.addLayout(buttons)
        self.case_name = QLineEdit(self.study.active['name'])
        self.case_name.setMaxLength(200)
        self.case_name.setAccessibleName('Nombre del caso activo')
        self.case_name.textEdited.connect(self._rename)
        layout.addWidget(self.case_name)
        s = self.study.active['state']
        self.vehicle = QComboBox()
        for title, value in [('Estándar · perno 9.000 kgf', 'semi'), ('Escalada · perno 15.000 kgf', 'scaled'), ('Bitren primera especie · perno 15.000 kgf', 'bitren1')]:
            self.vehicle.addItem(title, value)
        self.vehicle.setCurrentIndex(self.vehicle.findData(s['vehicle']))
        self.vehicle.currentIndexChanged.connect(lambda: self._option('vehicle', self.vehicle.currentData(), True))
        layout.addWidget(self.vehicle)
        self.mode = QComboBox()
        self.mode.addItem('3 ejes · Rt límite 22.200 kgf', '3')
        self.mode.addItem('1+2 ejes · Rd=9.200 kgf, Rt límite 15.800 kgf', '12')
        self.mode.setCurrentIndex(self.mode.findData(s['mode']))
        self.mode.currentIndexChanged.connect(lambda: self._option('mode', self.mode.currentData(), True))
        layout.addWidget(self.mode)
        self.auto = QCheckBox('Posicionar tándem automáticamente')
        self.auto.setChecked(s['autoTandem'])
        self.auto.toggled.connect(lambda v: self._option('autoTandem', v, True))
        layout.addWidget(self.auto)
        self.priority = QComboBox()
        self.priority.addItem('Priorizar menor momento', 'moment')
        self.priority.addItem('Priorizar capacidad del tándem', 'capacity')
        self.priority.setCurrentIndex(self.priority.findData(s['priority']))
        self.priority.setEnabled(s['autoTandem'])
        self.priority.currentIndexChanged.connect(lambda: self._option('priority', self.priority.currentData()))
        layout.addWidget(self.priority)
        for key, title in [('L', 'Largo común'), ('a', 'Perno'), ('b', 'Tándem')]:
            self._field(key, title, layout)
        self.fields['b'].setEnabled(not s['autoTandem'])
        if s['mode'] == '12':
            self._field('offset', 'Distancia direccional–tándem', layout)
        if s['vehicle'] == 'bitren1':
            self._field('autoMin', 'Recorrido mínimo', layout)
            self._field('autoMax', 'Recorrido máximo', layout)
        self.travel_note = self._label('', layout)
        self._update_travel()
        for kind, title, fields in [('points', 'Puntuales', [('f', 'Fuerza'), ('x', 'Posición')]),
                                    ('udls', 'Distribuidas uniformes', [('total', 'Carga total'), ('a', 'Inicio'), ('b', 'Final')])]:
            row = QHBoxLayout()
            row.addWidget(QLabel(title))
            self._button('+ Agregar', lambda k=kind: self._add_load(k), row)
            layout.addLayout(row)
            for i, load in enumerate(s[kind]):
                group = QGroupBox(('P' if kind=='points' else 'Q')+str(i+1))
                gl = QVBoxLayout(group)
                for field, label in fields:
                    self._field(f'{kind}.{i}.{field}', label, gl)
                self._button('Quitar', lambda k=kind, n=i: self._remove_load(k, n), gl)
                layout.addWidget(group)
        self._label('Las distribuidas conservan la carga total al cambiar el tramo. En bitren se admiten cargas exteriores. L es común a todos los casos.', layout)
        layout.addStretch()
        self.scroll.setWidget(host)
        self.scroll.verticalScrollBar().setValue(previous_scroll)
        for widget, value in ((self.study_name, self.study.data['name']),):
            widget.setText(value)
        for widget, key in ((self.comparing, 'comparing'), (self.envelope, 'showEnvelope')):
            widget.blockSignals(True)
            widget.setChecked(self.study.data['view'][key])
            widget.blockSignals(False)
        self.undo_load_button.setEnabled(self.study.previous is not None)

    def _get(self, path):
        value = self.study.active['state']
        for key in path.split('.'):
            value = value[int(key)] if isinstance(value, list) else value[key]
        return value

    def _range(self, path):
        s = self.study.active['state']
        L = s['L'] if isfinite(s['L']) and s['L'] > 0 else 20000
        positions = [L, s['b'], *(p['x'] for p in s['points']), *(u['b'] for u in s['udls'])]
        exterior_max = max([L+6000] + [v for v in positions if isfinite(v)])
        if path == 'L':
            return 1000, 20000, 'mm'
        if path.endswith('.f'):
            return 0, 40000, 'kgf'
        if path.endswith('.total'):
            return 0, 60000, 'kgf'
        if path == 'offset':
            return 1, max(L, s['offset']) if isfinite(s['offset']) else L, 'mm'
        if path in ('autoMin', 'autoMax'):
            return 0, max(L+6000, s['autoMax']) if isfinite(s['autoMax']) else L+6000, 'mm'
        return 0, exterior_max if s['vehicle']=='bitren1' and path != 'a' else L, 'mm'

    def _field(self, path, title, layout):
        field = NumericField(title, self._get(path), *self._range(path))
        field.textEditing.connect(self._changed)
        if path == 'L':
            field.textEditing.connect(self._begin_length_edit)
            field.edit.editingFinished.connect(self._finish_length_edit)
            field.slider.sliderPressed.connect(self._finish_length_edit)
        field.changed.connect(lambda value, p=path: self._input(p, value))
        layout.addWidget(field)
        self.fields[path] = field

    def _begin_length_edit(self):
        if self._length_edit_baseline is None:
            self._length_edit_baseline = deepcopy(self.study.data['cases'])

    def _finish_length_edit(self):
        self._length_edit_baseline = None

    def _input(self, path, value):
        if path == 'b' and self.study.active['state']['autoTandem']:
            return
        if path == 'L':
            # Each intermediate token previews the same original geometry. A
            # prefix such as "1" must not permanently clip a final "14000".
            if self._length_edit_baseline is not None:
                self.study.data['cases'] = deepcopy(self._length_edit_baseline)
            if isfinite(value) and value > 0:
                self.study.length(value)
            else:
                self.study.data['commonLength'] = value
                for c in self.study.data['cases']:
                    c['state']['L'] = value
        else:
            parts = path.split('.')
            parent = self.study.active['state']
            for p in parts[:-1]:
                parent = parent[int(p)] if isinstance(parent, list) else parent[p]
            parent[parts[-1]] = value
        for key, field in self.fields.items():
            field.set_range(*self._range(key)[:2])
            if key != path:
                field.set_value(self._get(key))
        self._update_travel()
        self._changed()

    def _update_travel(self):
        s = self.study.active['state']
        lo, hi = travel(s)
        text = f'Recorrido automático: {ceil_text(lo)}–{ceil_text(hi)} mm.'
        if s['mode'] == '12':
            text += f" Direccional: x={ceil_text(s['b']-s['offset'])} mm; Rd=9.200 kgf impuesta."
        self.travel_note.setText(text)

    def _option(self, key, value, rebuild=False):
        self.study.active['state'][key] = value
        if rebuild:
            self._rebuild()
        self._changed()

    def _view_change(self, key, value):
        self.study.data['view'][key] = value
        self._changed()

    def _select(self, item, previous=None):
        if item:
            self.study.data['view']['activeId'] = item.data(Qt.UserRole)
            self._rebuild()
            self._changed()

    def _visible(self, item):
        for c in self.study.data['cases']:
            if c['id'] == item.data(Qt.UserRole):
                c['visible'] = item.checkState() == Qt.Checked
        self._changed()

    def _rename(self, text):
        self.study.active['name'] = text
        self.case_list.blockSignals(True)
        self.case_list.currentItem().setText(text)
        self.case_list.blockSignals(False)
        self._changed()

    def _color(self):
        color = QColorDialog.getColor(QColor(self.study.active['color']), self, 'Color del caso')
        if color.isValid():
            self.study.active['color'] = color.name()
            self._rebuild()
            self._changed()

    def _model_action(self, action):
        action()
        self._rebuild()
        self._changed()

    def _add_load(self, kind):
        s = self.study.active['state']
        if not isfinite(s['L']) or s['L'] <= 0:
            raise ValueError('Corregí el largo común antes de agregar cargas.')
        if len(s[kind]) >= 200:
            raise ValueError('Máximo 200 cargas por tipo y caso.')
        s[kind].append(dict(x=round(s['L']/2), f=1000) if kind=='points' else dict(a=0, b=s['L'], total=1000))
        self._rebuild()
        self._changed()

    def _remove_load(self, kind, index):
        self.study.active['state'][kind].pop(index)
        self._rebuild()
        self._changed()

    def _changed(self):
        self.verification.invalidate()
        self._revision += 1
        if self._worker is not None:
            self._worker.cancelled.set()
        self.status.setText('Entradas modificadas · resultados anteriores no vigentes; recalculando…')
        self.summary.clear()
        self.probe.clear()
        # Throttle, not debounce: consume changes during continuous slider motion.
        if not self._timer.isActive():
            self._timer.start(65)

    def _calculate(self):
        if any(field.edit.property('numericInputInvalid') or field.edit.isModified()
               for field in self.fields.values()):
            self.status.setText('Confirme un entero dentro del rango en cada campo. Resultados pendientes.')
            self.rows = []
            self.summary.clear()
            self.table.setRowCount(0)
            self.figure.clear()
            self.axes = []
            self.canvas.draw_idle()
            return
        cases = deepcopy(self.study.data['cases'])
        needs_worker = any(c['state']['autoTandem'] and _key(c['state']) not in self._cache for c in cases)
        if needs_worker or self._worker is not None:
            # Current inputs are rendered at the last b while the exact search runs.
            # These results are explicitly provisional and never cached/exported.
            rows = []
            for c in deepcopy(cases):
                c['state']['autoTandem'] = False
                try:
                    rows.append(dict(c, result=resolve_case(c['state']), error=None))
                except (ValueError, ArithmeticError) as exc:
                    rows.append(dict(c, result=None, error=str(exc)))
            self._render(rows, provisional=True)
            if self._worker is None:
                self._worker = _Calculate(self._revision, cases, dict(self._cache), self._stopped)
                self._worker.signals.finished.connect(self._completed)
                self._pool.start(self._worker)
        else:
            job = _Calculate(self._revision, cases, self._cache, self._stopped)
            job.signals.finished.connect(self._completed)
            job.run()

    def _completed(self, revision, rows, cache):
        self._worker = None
        if self._stopped.is_set():
            return
        if revision != self._revision:
            # A result for an old input snapshot must not replace current state.
            if not self._timer.isActive():
                self._timer.start(1)
            return
        self._cache = cache
        by_id = {c['id']: c for c in self.study.data['cases']}
        for row in rows:
            if row['result']:
                state = by_id[row['id']]['state']
                state['b'], state['d'] = row['state']['b'], row['state']['d']
        self.fields['b'].set_value(self.study.active['state']['b'])
        self._update_travel()
        self._render(rows)

    def _render(self, rows, provisional=False):
        self.rows = rows
        compare = self.study.data['view']['comparing']
        valid = selected_rows(rows) if compare else [r for r in rows if r['id']==self.study.active['id'] and r['result']]
        errors = [r['name']+': '+r['error'] for r in rows if r['error'] and (r['visible'] if compare else r['id']==self.study.active['id'])]
        messages = (['Búsqueda automática en curso · posición b provisional; resultados de las entradas actuales.'] if provisional else [])
        if errors:
            messages.append('Excluidos por datos inválidos: '+'; '.join(errors))
        messages.extend(c['name']+': '+warning(c, fmt=ceil_text) for c in valid)
        if not valid:
            messages.append('Seleccioná al menos un caso válido.' if compare else 'Corregí los datos para calcular.')
        self.status.setText('\n'.join(messages))
        if not compare and valid:
            self.summary.setText('\n'.join(describe(valid[0])[1:-1]))
        else:
            self.summary.setText('Extremos gobernantes resaltados entre seleccionados, incluidos empates.' if compare else '')
        L = self.study.data['commonLength']
        L = L if isfinite(L) and L > 0 else 10000
        self.axes = draw_figure(self.figure, valid, L, comparing=compare, envelope=self.study.data['view']['showEnvelope'])
        if not valid:
            for ax in self.axes:
                ax.text(.5, .5, 'Sin resultados válidos', transform=ax.transAxes, ha='center')
        self._cursor_lines = [ax.axvline(0, color='#af6951', ls='--', lw=.8, visible=False) for ax in self.axes]
        self.canvas.draw_idle()
        self.table.setVisible(compare)
        self.table.setRowCount(len(rows) if compare else 0)
        keys = ('maxV', 'minV', 'maxM', 'minM')
        global_values = [(min if i % 2 else max)((getattr(c['result'], k).y for c in valid), default=float('nan')) for i, k in enumerate(keys)]
        if compare:
            for i, row in enumerate(rows):
                r = row['result']
                title = row['name']+'\n'+configuration(row['state'])+(' · no comparado' if not row['visible'] else '')
                self.table.setItem(i, 0, QTableWidgetItem(title))
                self.table.item(i, 0).setForeground(QColor(row['color']))
                for j, k in enumerate(keys):
                    p = getattr(r, k) if r else None
                    item = QTableWidgetItem(f'{ceil_text(p.y)}\nx={ceil_text(p.x)} mm' if p else '—')
                    if r and row['visible'] and abs(p.y-global_values[j]) < 1e-6:
                        item.setBackground(QColor('#edf2d4'))
                        item.setForeground(QColor('#203e49'))
                    self.table.setItem(i, j+1, item)
                self.table.setItem(i, 5, QTableWidgetItem(warning(row, fmt=ceil_text)))
            self.table.resizeRowsToContents()
        self.probe.setText('Recorré los diagramas: x, V⁻, V⁺ y M; ajuste cercano a apoyos y cargas.')
        if not provisional:
            self.verification.set_active(next((r for r in rows if r['id'] == self.study.active['id']), None))
            chosen = [r for r in rows if r['visible']] if compare else [r for r in rows if r['id'] == self.study.active['id']]
            self.verification.request(chosen)

    def _cursor(self, event):
        if event.inaxes not in self.axes or event.xdata is None or self._timer.isActive():
            return
        compare = self.study.data['view']['comparing']
        rows = selected_rows(self.rows) if compare else [r for r in self.rows if r['id']==self.study.active['id'] and r['result']]
        if not rows:
            return
        end = max(r['result'].end for r in rows)
        x = max(0, min(end, event.xdata))
        events = {v for c in rows for v in c['result'].breaks}
        near = min(events, key=lambda v: abs(v-x))
        if abs(near-x) < end*.003:
            x = near
        for line in self._cursor_lines:
            line.set_xdata([x, x])
            line.set_visible(True)
        text = [f'<b>x = {ceil_text(x)} mm</b>', '<table><tr><th>Caso</th><th>V⁻ [kgf]</th><th>V⁺ [kgf]</th><th>M [kgf·m]</th></tr>']
        for c in rows:
            r = c['result']
            if x <= r.end:
                text.append(f"<tr><td>{escape(c['name'])}</td><td>{ceil_text(r.V(x,-1))}</td><td>{ceil_text(r.V(x))}</td><td>{ceil_text(r.M(x)/1000)}</td></tr>")
        text.append('</table>')
        if compare:
            for kind, side, label in (('M',1,'M'), ('V',-1,'V⁻'), ('V',1,'V⁺')):
                env = envelope_at(rows, kind, x, side)
                if env:
                    text.append(label+' superior: '+' / '.join(escape(c['name']) for c in env['upper'])+' · inferior: '+' / '.join(escape(c['name']) for c in env['lower'])+'<br>')
        self.probe.setText(''.join(text))
        self.canvas.draw_idle()

    def _beam_changed(self, definition):
        self.study.data.update(version=4, beam=deepcopy(definition))

    def save_dialog(self):
        for spin in self.verification.editor.findChildren(FlexibleDoubleSpinBox):
            if spin.isEnabled() and spin.input_value() is not None:
                spin.interpretText()
        for field in self.fields.values():
            field.commit_edit()
        if any(field.edit.property('numericInputInvalid') for field in self.fields.values()):
            raise ValueError('Corrija los campos marcados: ingrese enteros dentro del rango antes de guardar.')
        errors = self.verification.editor.numeric_input_errors()
        if errors or self.verification.editor._is_user_editing_input_cell():
            raise ValueError('Finalizá/corregí la edición de sección antes de guardar. '+'; '.join(errors))
        self.verification._edited()
        content = serialize_study(self.study.data)
        path, _ = QFileDialog.getSaveFileName(self, 'Guardar estudio completo', 'estudio.dcl.json', 'Estudio DCL (*.dcl.json)')
        if path:
            if not path.lower().endswith('.dcl.json'):
                path += '.dcl.json'
            Path(path).write_text(content, encoding='utf-8')
            self.file_status.setText(f"Estudio guardado: {len(self.study.data['cases'])} casos, incluidos los ocultos. {path}")

    def load_dialog(self):
        path, _ = QFileDialog.getOpenFileName(self, 'Cargar estudio o datos legacy', '', 'JSON (*.json)')
        if path:
            warnings = []
            self.study.load(read_study(path, warnings))
            self._rebuild()
            self._changed()
            self.file_status.setText('Estudio cargado. Resultados recalculados; disponible Deshacer carga. '
                                     + web_migration_notice(warnings))

    def shutdown(self):
        self.verification.shutdown()
        self._stopped.set()
        self._timer.stop()
