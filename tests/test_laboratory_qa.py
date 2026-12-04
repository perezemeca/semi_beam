"""QA closure: independent envelope oracles, rendered paths, selection and dark UI."""
import re
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from matplotlib.figure import Figure
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication

from semi_beam.laboratory.compare import evaluate_cases, envelope_at, comparison_grid
from semi_beam.laboratory.study import initial_study
from semi_beam.ui.laboratory_tab import LaboratoryTab, NumericField
from semi_beam.view.laboratory import draw_figure


def domain_study():
    study = initial_study()
    study['commonLength'] = 10000
    study['cases'] = study['cases'][:2]
    study['view'].update(comparing=True, showEnvelope=True)
    for c in study['cases']:
        c['state'].update(L=10000, a=0, b=10000, d=7500, mode='3', points=[], udls=[])
    study['cases'][0]['name'] = 'Vacío corto'
    study['cases'][1]['name'] = 'Carga exterior'
    study['cases'][1]['state'].update(vehicle='bitren1', b=12000, points=[dict(x=14000, f=1200)])
    return study


def rear_value(kind, x, side=1):
    # Independent equilibrium: Rp=-200, Rt=1400; no production solver calls.
    if kind == 'M':
        return -.2*x if x <= 12000 else 1.2*x-16800
    if x == 0 and side < 0:
        return 0
    if x < 12000 or (x == 12000 and side < 0):
        return -200
    return 1200 if x < 14000 or side < 0 else 0


@pytest.mark.parametrize('kind', ['V', 'M'])
def test_envelope_pointwise_domain_and_both_sides_independent(kind):
    rows = evaluate_cases(domain_study()['cases'])
    for x in (0, 2499, 5000, 9999, 10000, 10001, 11000, 11999, 12000, 12001, 13999, 14000):
        for side in (-1, 1):
            values = [rear_value(kind, x, side)] + ([0] if x <= 10000 else [])
            env = envelope_at(rows, kind, x, side)
            assert (env['max'], env['min']) == pytest.approx((max(values), min(values)), abs=1e-8)
            assert len(env['values']) == (2 if x <= 10000 else 1)
    assert envelope_at(rows, kind, 14001) is None


def line_value(line, x):
    xs, ys = line.get_data()
    # Right limit for duplicate x (vertical jumps) at the renderer level.
    i = int(np.searchsorted(xs, x, side='right'))-1
    if xs[i] == x or i+1 == len(xs):
        return ys[i]
    return ys[i]+(ys[i+1]-ys[i])*(x-xs[i])/(xs[i+1]-xs[i])


def envelope_line(ax, upper=True):
    label = 'Envolvente superior' if upper else 'Envolvente inferior'
    return next(line for line in ax.lines if line.get_label() == label)


def test_rendered_envelope_has_no_domain_ramp():
    rows = evaluate_cases(domain_study()['cases'])
    fig = Figure()
    axes = draw_figure(fig, rows, 10000, comparing=True)
    for ax, kind in zip(axes, ('V', 'M')):
        for upper in (False, True):
            line = envelope_line(ax, upper)
            for x in (9999, 10001, 10050, 11000, 11999, 12001, 13999):
                vals = [rear_value(kind, x)] + ([0] if x <= 10000 else [])
                assert line_value(line, x) == pytest.approx((max if upper else min)(vals), abs=1e-7)
    # V must retain all four exact sides of the two load/support jumps.
    grid = comparison_grid(rows, 'V', 14000)
    for x in (12000, 14000):
        assert (x,-1) in grid and (x,1) in grid
    xs, ys = envelope_line(axes[0]).get_data()
    assert [y for x,y in zip(xs,ys) if x==12000] == [-200,1200]
    assert [y for x,y in zip(xs,ys) if x==14000] == [1200,0]


def test_rendered_crossings_and_ties_have_no_artificial_segments():
    study = domain_study()
    for c, x, force in zip(study['cases'], (2500, 7500), (1000,1300)):
        c['state'].update(vehicle='semi', b=10000, points=[dict(x=x,f=force)])
    rows = evaluate_cases(study['cases'])
    fig = Figure()
    ax = draw_figure(fig, rows, 10000, comparing=True)[1]
    crossing = 2500/.575  # Not on the regular 16-point grid within the interval.
    assert any(abs(x-crossing)<1e-7 for x,side in comparison_grid(rows,'M',10000))
    for x in (1000, 2500, 3000, 4340, crossing, 4350, 5000, 7000, 7500, 9000):
        left = .75*x if x <= 2500 else 2500-.25*x
        right = .325*x if x <= 7500 else 9750-.975*x
        assert line_value(envelope_line(ax), x) == pytest.approx(max(left,right))
        assert line_value(envelope_line(ax,False), x) == pytest.approx(min(left,right))
    assert len(envelope_at(rows,'M',crossing)['upper']) == 2
    assert line_value(envelope_line(ax),crossing) == pytest.approx(.325*crossing)


def rendered_svg(study):
    # Exercise the shared renderer/backend; laboratory export actions retired.
    from io import StringIO
    from matplotlib import rc_context
    rows = evaluate_cases([c for c in study['cases'] if c['visible']])
    fig = Figure()
    axes = draw_figure(fig, rows, study['commonLength'], comparing=True, header=True)
    stream = StringIO()
    with rc_context({'svg.fonttype': 'none'}):
        fig.savefig(stream, format='svg', facecolor='white')
    return stream.getvalue(), axes


def test_svg_path_and_screen_share_independent_envelope():
    svg, axes = rendered_svg(domain_study())
    root = ET.fromstring(svg)
    ns = {'s': 'http://www.w3.org/2000/svg'}
    for i, kind in enumerate(('V','M')):
        ax = axes[i]
        group = root.find(f'.//s:g[@id="axes_{i+1}"]', ns)
        paths = [p for p in group.findall('.//s:path',ns)
                 if '#263d47' in p.get('style','') and p.get('clip-path')]
        assert len(paths) == 2
        for path, upper in zip(paths, (True, False)):
            clip_id = path.get('clip-path')[5:-1]
            rect = root.find(f'.//s:clipPath[@id="{clip_id}"]/s:rect',ns)
            rx,ry,rw,rh = (float(rect.get(k)) for k in ('x','y','width','height'))
            coords = np.array([float(v) for v in re.findall(r'[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?',path.get('d'))]).reshape(-1,2)
            xlim,ylim = ax.get_xlim(),ax.get_ylim()
            xs = xlim[0]+(coords[:,0]-rx)/rw*(xlim[1]-xlim[0])
            ys = ylim[1]-(coords[:,1]-ry)/rh*(ylim[1]-ylim[0])
            # SVG has rounded device coordinates; test interpolation away from jumps.
            for x in (9999,10001,10050,11000,11999,12001,13999):
                j = np.searchsorted(xs,x,side='right')-1
                actual = ys[j]+(ys[j+1]-ys[j])*(x-xs[j])/(xs[j+1]-xs[j])
                vals = [rear_value(kind,x)]+([0] if x<=10000 else [])
                assert actual == pytest.approx((max if upper else min)(vals),abs=.002)
                assert actual == pytest.approx(line_value(envelope_line(ax,upper),x),abs=.002)


@pytest.fixture
def dark_app():
    app = QApplication.instance() or QApplication([])
    original = app.palette()
    palette = QPalette(original)
    palette.setColor(QPalette.Text,QColor('white'))
    palette.setColor(QPalette.Base,QColor('#2c2c2c'))
    app.setPalette(palette)
    yield app
    app.setPalette(original)


def contrast(a,b):
    def luminance(color):
        values = [v/12.92 if v<=.04045 else ((v+.055)/1.055)**2.4 for v in (color.redF(),color.greenF(),color.blueF())]
        return sum(v*w for v,w in zip(values,(.2126,.7152,.0722)))
    light,dark = sorted((luminance(a),luminance(b)),reverse=True)
    return (light+.05)/(dark+.05)


def test_highlighted_extremes_remain_readable_in_dark_theme(dark_app):
    lab = LaboratoryTab()
    try:
        lab.study.data['view']['comparing'] = True
        lab._render(lab.rows)
        items = [lab.table.item(r,c) for r in range(lab.table.rowCount()) for c in range(1,5)]
        highlighted = [item for item in items if item.background().style()!=Qt.NoBrush]
        assert highlighted
        for item in highlighted:
            fg = item.foreground().color() if item.foreground().style()!=Qt.NoBrush else lab.table.palette().color(QPalette.Text)
            assert contrast(fg,item.background().color()) >= 4.5
    finally:
        lab.shutdown();lab.results_widget.close();lab.close();lab.deleteLater()
        dark_app.processEvents()


def test_invalid_numeric_text_remains_readable_in_dark_theme(dark_app):
    field = NumericField('Perno',800,0,12400,'mm')
    try:
        field.edit.setText('bad')
        field.edit.ensurePolished()
        dark_app.processEvents()
        palette = field.edit.palette()
        assert contrast(palette.color(QPalette.Text),palette.color(QPalette.Base)) >= 4.5
    finally:
        field.close();field.deleteLater();dark_app.processEvents()


def test_selection_changes_rendered_envelope_and_svg(dark_app):
    lab = LaboratoryTab()
    try:
        lab.study.load(domain_study());lab._rebuild();lab._changed()
        lab._timer.stop();lab._calculate()
        assert line_value(envelope_line(lab.axes[1]),5000)==0
        lab.case_list.item(0).setCheckState(Qt.Unchecked)
        lab._timer.stop();lab._calculate()
        assert line_value(envelope_line(lab.axes[1]),5000)==-1000
        assert not any(line.get_label()=='Vacío corto' for line in lab.axes[1].lines)
        svg, _ = rendered_svg(lab.study.data)
        assert 'Vacío corto' not in svg
        lab.case_list.item(1).setCheckState(Qt.Unchecked)
        lab._timer.stop();lab._calculate()
        assert 'Seleccioná' in lab.status.text()
        assert not any(line.get_label()=='Envolvente superior' for line in lab.axes[1].lines)
    finally:
        lab.shutdown();lab.results_widget.close();lab.close();lab.deleteLater()
        dark_app.processEvents()


def test_typing_common_length_does_not_permanently_clip_geometry(dark_app):
    from PySide6.QtTest import QTest
    lab = LaboratoryTab()
    try:
        lab.show()
        dark_app.processEvents()
        edit = lab.fields['L'].edit
        edit.setFocus()
        edit.selectAll()
        QTest.keyClicks(edit,'14000')
        QTest.keyClick(edit,Qt.Key_Tab)
        dark_app.processEvents()
        assert lab.study.data['commonLength'] == 14000
        for case in lab.study.data['cases']:
            state = case['state']
            assert state['a'] == 800
            assert state['b'] == 10300
            assert [p['x'] for p in state['points']] in ([3583,9440],[])
            assert state['udls'][0]['b'] == 14000
        # Confirmed shortening still clips, and a later increase does not undo it.
        edit.setFocus();edit.selectAll()
        QTest.keyClicks(edit,'6000');QTest.keyClick(edit,Qt.Key_Tab)
        edit.setFocus();edit.selectAll()
        QTest.keyClicks(edit,'14000');QTest.keyClick(edit,Qt.Key_Tab)
        assert lab.study.active['state']['b'] == 6000
        assert lab.study.active['state']['points'][1]['x'] == 6000
        assert lab.study.active['state']['udls'][0]['b'] == 14000
    finally:
        lab.shutdown();lab.results_widget.close();lab.close();lab.deleteLater()
        dark_app.processEvents()
