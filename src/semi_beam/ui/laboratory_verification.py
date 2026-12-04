"""Independent editor instance and bounded asynchronous laboratory verification."""
from semi_beam.ui.number_presentation import ceil_text, fixed_text
from copy import deepcopy
import json
from threading import Event

from PySide6.QtCore import QObject, QRunnable, QThreadPool, QTimer, Signal, Qt
from PySide6.QtWidgets import QWidget, QVBoxLayout, QLabel, QTableWidget, QTableWidgetItem, QHeaderView

from .section_check_panel import SectionCheckPanel
from semi_beam.laboratory.verification import BeamDefinition, verify_case, summarize


class _Editor(SectionCheckPanel):
    definitionEdited = Signal()

    def _schedule_recompute(self, *args):
        super()._schedule_recompute(*args)
        self.definitionEdited.emit()

    def _recompute_all(self):
        super()._recompute_all()
        self.definitionEdited.emit()

    def _update_longitudinal_result(self):
        # This instance's longitudinal work belongs to the case worker. The
        # original tab continues using SectionCheckPanel unchanged.
        self._longitudinal_result = None


class _Signals(QObject):
    finished = Signal(int, object, object)


class _Verify(QRunnable):
    def __init__(self, revision, rows, definition, cache, stopped):
        super().__init__()
        self.revision, self.rows, self.definition = revision, rows, definition
        self.cache, self.stopped = cache, stopped
        self.cancelled = Event()
        self.signals = _Signals()

    def run(self):
        results, cache = [], {}
        for row in self.rows:
            if self.cancelled.is_set() or self.stopped.is_set():
                break
            key = (repr(self.definition), json.dumps(row['state'], sort_keys=True, allow_nan=True), row.get('error'))
            try:
                result = self.cache.get(key) or verify_case(row, self.definition)
            except Exception as exc:
                result = dict(status='No calculable', complete=False, ok=None, governing=(),
                              diagnostics=(str(exc),), flexure=None, shear=())
            result = dict(result, id=row['id'], name=row['name'])
            cache[key] = result
            results.append(result)
        if not self.stopped.is_set():
            self.signals.finished.emit(self.revision, results, cache)


class LaboratoryVerification(QWidget):
    definitionChanged = Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._muting = True
        self.editor = _Editor(self)
        self.editor.btn_export.hide()
        self._empty = deepcopy(self.editor.export_state())
        self._saved = None
        self._signature = None
        self._rows = None
        self.results = []
        self._revision, self._worker, self._cache = 0, None, {}
        self._stopped = Event()
        self.destroyed.connect(lambda _=None, event=self._stopped: event.set())
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._start)
        layout = QVBoxLayout(self)
        note = QLabel('Definición compartida · dos largueros. Esfuerzos completos del vehículo. '
                      'Definí estaciones que cubran todo el dominio; no se extrapolan secciones. '
                      'La tabla del editor muestra el caso activo, dentro de su dominio.')
        note.setWordWrap(True)
        layout.addWidget(note)
        layout.addWidget(self.editor)
        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(['Caso / estado', 'Comprobación / componente', 'x [mm] / lado',
            'M [kgf·cm]', 'V [kgf]', 'FS / exigido', 'Cobertura / diagnóstico'])
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.setMinimumHeight(220)
        layout.addWidget(self.table)
        self.summary = QLabel('Verificación de viga · Sección no definida')
        self.summary.setTextFormat(Qt.PlainText)
        self.summary.setWordWrap(True)
        self.summary.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.editor.definitionEdited.connect(self._edited)
        self._muting = False
        self._signature = repr((self.definition(), False, self.editor.numeric_input_errors()))
        self._active_row = None

    def definition(self):
        state = self.editor.export_state()
        # Preserve zero instead of the legacy .sbeam fallback to 2000 mm.
        state['chapon_length_mm'] = self.editor.n_chapon_length.value()
        return dict(n_beams=self.editor.n_beams, section=state)

    def restore(self, beam):
        if beam == self._saved:
            return
        self._muting = True
        try:
            self.editor.import_state(deepcopy(beam['section'] if beam else self._empty))
            self._saved = deepcopy(beam)
            self._signature = None
        finally:
            self._muting = False
        self.invalidate()

    def _edited(self):
        if self._muting:
            return
        state = self.definition()
        editing = self.editor._is_user_editing_input_cell()
        errors = self.editor.numeric_input_errors()
        signature = repr((state, editing, errors))
        if signature == self._signature:
            return
        self._signature = signature
        if not editing and not errors and (self._saved is not None or state['section'] != self._empty):
            self._saved = deepcopy(state)
            self.definitionChanged.emit(state)
        rows = self._rows
        self.invalidate()
        if rows is not None:
            self.set_active(self._active_row)
            self.request(rows)

    def invalidate(self):
        self._revision += 1
        self._rows = None
        self.results = []
        self.table.setRowCount(0)
        self.summary.setText('Verificación de viga · Pendiente de recalcular; resultados anteriores no vigentes.')
        self._timer.stop()
        if self._worker:
            self._worker.cancelled.set()
        self._muting = True
        try:
            self.editor.set_moment_provider(None)
            self.editor.set_shear_provider(None)
            self.editor.clear_results_only(clear_moments_if_no_provider=True)
        finally:
            self._muting = False

    def set_active(self, row):
        self._active_row = row
        result = row.get('result') if row else None
        self._muting = True
        try:
            self.editor.set_moment_provider(lambda x: result.M(x)/10 if result and 0 <= x <= result.end else None)
            self.editor.set_shear_provider(lambda x: result.V(x) if result and 0 <= x <= result.end else None)
        finally:
            self._muting = False

    def request(self, rows):
        self._rows = deepcopy(rows)  # Workers never share mutable study state.
        self._timer.start(120)

    def _start(self):
        if self._stopped.is_set() or self._rows is None:
            return
        if self._worker or self.editor._is_user_editing_input_cell():
            self._timer.start(120)
            return
        profile = self.editor.section_profile_snapshot()
        ids, admissibles = self.editor._flex_materials()
        definition = BeamDefinition(profile, dict(ids), dict(admissibles),
                                    dict(self.editor._material_records()), float(self.editor.n_min.value()))
        self._worker = _Verify(self._revision, self._rows, definition, self._cache, self._stopped)
        self._worker.signals.finished.connect(self._finished)
        QThreadPool.globalInstance().start(self._worker)

    def _finished(self, revision, results, cache):
        self._worker = None
        if self._stopped.is_set():
            return
        if revision != self._revision:
            if self._rows is not None:
                self._timer.start(1)
            return
        self.results, self._cache = results, cache
        aggregate = summarize(results)
        state = aggregate['status']
        if results and all(r['status'] == 'Sección no definida' for r in results):
            state = 'Sección no definida'
        names = list(dict.fromkeys(p['case_name'] for p in aggregate['governing']))
        self.summary.setText('Verificación de viga · '+state+' · '+str(len(results))+' caso(s). '
            + ('Gobiernan: '+', '.join(names)+'. ' if names else '')
            + ('Cobertura incompleta. ' if not aggregate['complete'] else '')
            + 'Alcance: flexión longitudinal y cortante en puntos evaluados; no estabilidad. '
              'La capacidad de apoyos se informa por separado. Detalle resistente en la definición de viga.')
        lines = []
        for result in results:
            for point in result['governing'] or (None,):
                values = [result['name']+' · '+result['status'], '', '', '', '', '', '\n'.join(result['diagnostics'])]
                if point:
                    values[1:6] = [point['check']+' · '+point['component']+' · '+point['material'],
                        f"{ceil_text(point['x_mm'])} · {point['side']}", f"{ceil_text(point['moment_kgf_cm'])}",
                        f"{ceil_text(point['shear_kgf'])}", f"{fixed_text(point['fs'])} / {fixed_text(point['required'])}"]
                if not values[6]:
                    values[6] = 'Flexión longitudinal completa; cortante puntual' if result['complete'] else 'Cobertura incompleta'
                lines.append(values)
        self.table.setRowCount(len(lines))
        for i, values in enumerate(lines):
            for j, value in enumerate(values):
                self.table.setItem(i, j, QTableWidgetItem(value))
        self.table.resizeRowsToContents()

    def shutdown(self):
        self._stopped.set()
        self._timer.stop()
        self.editor._timer.stop()
