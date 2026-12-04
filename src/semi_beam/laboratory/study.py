"""Web-compatible studies and independent case management (no .sbeam changes)."""
from copy import deepcopy
import json
from math import isfinite
from pathlib import Path
import re

from .tandem import settings
from .beam_state import normalize_beam

UNITS = {'length': 'mm', 'force': 'kgf', 'moment': 'kgf·m'}
MAX_BYTES = 5 * 1024 * 1024
PALETTE = ['#227790', '#bd674c', '#7763a0', '#3f8862', '#b18a21', '#bc5388', '#4169aa', '#61852a']


def _num(v, label):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not isfinite(v) or abs(v) > 1e9:
        raise ValueError(f'{label}: falta un número finito válido (máximo absoluto 1.000.000.000).')
    return v


def _str(v, label, maximum=200):
    if not isinstance(v, str) or len(v.encode('utf-16-le', errors='surrogatepass')) // 2 > maximum:
        raise ValueError(f'{label}: texto inválido.')
    return v


def _bool(v, label):
    if not isinstance(v, bool):
        raise ValueError(f'{label}: valor booleano inválido.')
    return v


def _choice(v, choices, label):
    if v not in choices:
        raise ValueError(f'{label}: opción no reconocida.')
    return v


def _array(v, label, maximum):
    if not isinstance(v, list) or len(v) > maximum:
        raise ValueError(f'{label}: lista inválida (máximo {maximum}).')
    return v


def normalize_study(raw, warnings=None):
    if not isinstance(raw, dict):
        raise ValueError('El archivo no contiene un estudio.')
    legacy = raw.get('version') == 1 and 'format' not in raw
    if isinstance(raw.get('version'), bool) or (not legacy and (raw.get('format') != 'lambert-dcl-study' or raw.get('version') not in (2, 3, 4))):
        raise ValueError('Formato o versión de estudio no compatible.')
    if not isinstance(raw.get('units'), dict) or any(raw['units'].get(k) != v for k, v in UNITS.items()):
        raise ValueError('Unidades incompatibles: se requieren mm, kgf y kgf·m.')
    L = _num(raw.get('commonLength'), 'Largo común')
    if L <= 0:
        raise ValueError('El largo común debe ser positivo.')
    cases, ids = [], set()
    for i, c in enumerate(_array(raw.get('cases'), 'Casos', 100)):
        if not isinstance(c, dict) or not isinstance(c.get('state'), dict):
            raise ValueError(f'Caso {i+1}: estructura inválida.')
        cid = c.get('id')
        if isinstance(cid, bool) or not isinstance(cid, (int, float)) or not isfinite(cid) or int(cid) != cid or not 1 <= cid < 9007199254740991-1000 or cid in ids:
            raise ValueError('Identificadores de casos inválidos o duplicados.')
        ids.add(cid)
        t = c['state']
        s = {k: _num(t.get(k), f'Caso {i+1} · {k}') for k in ('L', 'a', 'b', 'd')}
        if s['L'] != L:
            raise ValueError('Todos los casos deben compartir el mismo largo común.')
        s['vehicle'] = _choice(t.get('vehicle', 'semi'), ('semi', 'scaled', 'bitren1'), 'Unidad')
        s['mode'] = _choice(t.get('mode', '3'), ('3', '12'), 'Ejes')
        s['autoTandem'] = _bool(t.get('autoTandem', False), 'Automático')
        s['priority'] = _choice(t.get('priority', 'moment'), ('moment', 'capacity'), 'Prioridad')
        for k, default in (('offset', s['b']-s['d']), ('autoMin', L/2), ('autoMax', max(L-2000, s['b']))):
            s[k] = _num(t.get(k, default), k)
        for key, fields in (('points', ('x', 'f')), ('udls', ('a', 'b', 'total'))):
            s[key] = []
            for load in _array(t.get(key), key, 200):
                if not isinstance(load, dict):
                    raise ValueError('Carga inválida.')
                s[key].append({k: _num(load.get(k), k) for k in fields})
        color = c.get('color', '#227790')
        if not isinstance(color, str) or not re.fullmatch(r'#[0-9a-fA-F]{6}', color):
            raise ValueError('Color de caso inválido.')
        cases.append(dict(id=int(cid), name=_str(c.get('name'), 'Nombre de caso'), color=color,
                          visible=_bool(c.get('visible', True), 'Caso seleccionado'), state=s))
    if not cases:
        raise ValueError('El estudio debe contener al menos un caso.')
    view = {} if legacy else raw.get('view')
    if not isinstance(view, dict):
        raise ValueError('Vista del estudio inválida.')
    active = view.get('activeId', cases[0]['id'])
    if isinstance(active, bool) or not isinstance(active, (int, float)) or active not in ids:
        raise ValueError('El caso activo no existe en el estudio.')
    result = dict(format='lambert-dcl-study', version=max(2, raw['version']), name=_str(raw.get('name', 'Estudio de cargas'), 'Nombre del estudio', 100),
                units=dict(UNITS), commonLength=L, cases=cases,
                view=dict(activeId=active, comparing=_bool(view.get('comparing', False), 'Vista comparada'),
                          showEnvelope=_bool(view.get('showEnvelope', True), 'Envolvente')))
    if 'beam' in raw:
        if raw.get('version') not in (3, 4):
            raise ValueError('La definición resistente requiere DCL versión 3 o 4.')
        result['beam'] = normalize_beam(raw['beam'], warnings)
        result['version'] = 4
    return result


def parse_study(content, warnings=None):
    if not isinstance(content, str) or len(content.encode('utf-8')) > MAX_BYTES:
        raise ValueError('Archivo demasiado grande: máximo 5 MiB.')
    try:
        raw = json.loads(content.lstrip('\ufeff'), parse_constant=lambda v: (_ for _ in ()).throw(ValueError(v)))
    except (ValueError, RecursionError) as exc:
        raise ValueError('El archivo no es un JSON válido y finito.') from exc
    return normalize_study(raw, warnings)


def serialize_study(study):
    raw = dict(format='lambert-dcl-study', version=2, units=UNITS)
    raw.update(study)
    content = json.dumps(normalize_study(raw), ensure_ascii=False, indent=2, allow_nan=False)
    if len(content.encode('utf-8')) > MAX_BYTES:
        raise ValueError('Archivo demasiado grande: máximo 5 MiB.')
    return content


def read_study(path, warnings=None):
    # Bounded read, even if the file grows between stat and read.
    with Path(path).open('rb') as handle:
        data = handle.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise ValueError('Archivo demasiado grande: máximo 5 MiB.')
    try:
        return parse_study(data.decode('utf-8-sig'), warnings)
    except UnicodeError as exc:
        raise ValueError('El archivo debe estar codificado en UTF-8.') from exc


def initial():
    s = dict(L=12400, a=800, b=10300, d=7800, vehicle='semi', autoTandem=False,
             priority='moment', offset=2500, mode='3', points=[dict(x=3583, f=15500), dict(x=9440, f=15500)],
             udls=[dict(a=0, b=12400, total=4500)])
    settings(s)
    return s


def change_length(cases, L):
    for c in cases:
        s = c['state']
        old = s['L']
        s['L'] = L
        s['a'] = min(s['a'], L)
        exterior = s['vehicle'] == 'bitren1'
        if not exterior:
            s['b'] = min(s['b'], L)
        s['d'] = min(s['d'], L)
        if not exterior:
            for p in s['points']:
                p['x'] = min(p['x'], L)
        for u in s['udls']:
            if not exterior:
                u['a'] = min(u['a'], L)
            u['b'] = L if u['b'] == old and u['a'] < L else u['b'] if exterior else min(u['b'], L)


def initial_study():
    cases = [dict(id=i+1, name=name, color=PALETTE[i], visible=True, state=initial()) for i, name in enumerate(
        ('Caso 1 · Dos cargas', 'Caso 2 · Carga uniforme', 'Caso 3 · Dos cargas · 1+2'))]
    cases[1]['state'].update(points=[], udls=[dict(a=0, b=12400, total=35500)])
    cases[2]['state']['mode'] = '12'
    return normalize_study(dict(format='lambert-dcl-study', version=2, units=UNITS, commonLength=12400,
                                cases=cases, view=dict(activeId=1)))


class Study:
    def __init__(self):
        self.data = initial_study()
        self.deleted = self.previous = None
        self.next_id = 4

    @property
    def active(self):
        return next(c for c in self.data['cases'] if c['id'] == self.data['view']['activeId'])

    def add(self, copy=False):
        if len(self.data['cases']) >= 100:
            raise ValueError('Máximo 100 casos.')
        cid = self.next_id
        self.next_id += 1
        state = deepcopy(self.active['state'])
        if not copy:
            state.update(points=[], udls=[], autoTandem=False)
        name = (self.active['name'][:192] + ' · copia') if copy else f'Caso {cid}'
        case = dict(id=cid, name=name, color=PALETTE[(cid-1) % len(PALETTE)], visible=True, state=state)
        self.data['cases'].append(case)
        self.data['view']['activeId'] = cid

    def delete(self):
        cases = self.data['cases']
        if len(cases) == 1:
            return
        index = cases.index(self.active)
        self.deleted = (index, cases.pop(index))
        self.data['view']['activeId'] = cases[min(index, len(cases)-1)]['id']

    def undo_delete(self):
        if self.deleted:
            if len(self.data['cases']) >= 100:
                raise ValueError('Máximo 100 casos; eliminá uno antes de restaurar.')
            index, case = self.deleted
            change_length([case], self.data['commonLength'])
            self.data['cases'].insert(index, case)
            self.data['view']['activeId'] = case['id']
            self.deleted = None

    def reset(self):
        self.active['state'] = initial()
        change_length([self.active], self.data['commonLength'])

    def length(self, L):
        self.data['commonLength'] = L
        change_length(self.data['cases'], L)

    def load(self, raw):
        loaded = normalize_study(raw)  # validation before any mutation
        self.previous = deepcopy(self.data)
        self._apply(loaded)

    def _apply(self, data):
        self.data = deepcopy(data)
        self.next_id = max(c['id'] for c in data['cases']) + 1
        self.deleted = None

    def undo_load(self):
        if self.previous:
            old, self.previous = self.previous, None
            self._apply(old)
