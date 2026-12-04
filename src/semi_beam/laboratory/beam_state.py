"""DCL beam definition, deliberately stricter than legacy .sbeam imports."""
from copy import deepcopy
from math import isfinite
from semi_beam.materials.material_db import MaterialDB, default_materials_path
from semi_beam.sections.web_configuration import normalize_section_webs


def normalize_beam(raw, warnings=None):
    if not isinstance(raw, dict) or raw.get('n_beams') != 2 or isinstance(raw.get('n_beams'), bool):
        raise ValueError('Verificación de viga: reparto no compatible (dos largueros).')
    state = raw.get('section')
    if not isinstance(state, dict):
        raise ValueError('Verificación de viga: definición ausente.')
    def reject(key):
        raise ValueError(f'Verificación de viga: {key} inválido o no compatible.')
    def number(value, key, lo, hi):
        if isinstance(value, bool) or not isinstance(value, (float, int)) or not isfinite(value) or not lo <= value <= hi:
            reject(key)
    def choice(value, key, choices):
        if isinstance(value, bool) or value not in choices:
            reject(key)
    materials = MaterialDB.from_txt(default_materials_path()).ids()
    for part in ('top', 'bot', 'web', 'piso'):
        choice(state.get('material_'+part), 'material_'+part, materials)
    for key in ('t_top_in', 't_bot_in'):
        choice(state.get(key), key, ('5/16', '3/8', '7/16', '1/2', '5/8', '3/4'))
    for key, choices in (
        ('espesor_piso', (2., 3., 4., 3.175, 4.7625)),
        ('espesor_chapon', (6.35, 7.9375, 9.525)),
        ('frame_reinforcement_thickness_in', ('3/16', '1/4', '5/16', '3/8'))):
        choice(state.get(key), key, choices)
    for key in ('include_bastidor_lateral', 'bastidor_lateral_structural', 'include_piso',
                'include_chapon', 'frame_reinforcement_enabled'):
        if type(state.get(key)) is not bool:
            reject(key)
    if state['bastidor_lateral_structural'] is not True:
        reject('bastidor_lateral_structural')
    for key, lo, hi in (('fs_min', 1, 100), ('bastidor_lateral_height_mm', 130, 170),
                        ('piso_width_mm', .01, 100000), ('chapon_length_mm', 0, 100000),
                        ('ancho_chapon', 1050, 1050), ('chapon_x_start_mm', 0, 0)):
        number(state.get(key), key, lo, hi)
    end = state.get('chapon_x_end_mm')
    if end is None and state['chapon_length_mm'] != 0:
        reject('chapon_x_end_mm')
    if end is not None:
        number(end, 'chapon_x_end_mm', 0, 100000)
        if end != state['chapon_length_mm']:
            reject('chapon_x_end_mm')
    rows = state.get('rows')
    if not isinstance(rows, list) or len(rows) != 8:
        reject('estaciones (ocho filas)')
    for row in rows:
        if not isinstance(row, dict):
            reject('estación')
        for key in ('x_mm', 'h_web_mm'):
            if not isinstance(row.get(key), str) or len(row[key]) > 100:
                reject(key)
        choice(row.get('t_web_in'), 't_web_in', ('3/16', '1/4', '5/16', '3/8', '7/16', '1/2', '5/8'))
    result = deepcopy(raw)
    result['section'] = normalize_section_webs(state, warnings)
    return result
