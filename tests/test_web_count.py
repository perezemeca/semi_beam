"""Independent geometry, UI and storage contracts for one/two/three webs."""
import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from copy import deepcopy
import json
import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QSignalSpy, QTest
from PySide6.QtWidgets import QApplication, QSpinBox
from semi_beam.sections.longitudinal_profile import (
    SectionGeometry, SectionStation, LongitudinalSectionProfile, build_web_rects, WebGeometryError)
from semi_beam.sections.i_section import ISection, CompositeSection, SectionRect
from semi_beam.sections.web_configuration import normalize_section_webs, row_web_count
from semi_beam.services.study_storage import save_study_file, load_study_file
from semi_beam.laboratory.study import initial_study, serialize_study, parse_study, Study
from semi_beam.ui.section_check_panel import SectionCheckPanel


@pytest.fixture
def panel():
    app = QApplication.instance() or QApplication([])
    p = SectionCheckPanel()
    p.import_state({'t_top_in': '1/2', 't_bot_in': '1/2', 'rows': [
        {'x_mm': str(x), 'h_web_mm': '450', 't_web_in': '1/4', 'web_count': n}
        for x, n in ((0, 1), (1000, 2), (2000, 3))]})
    yield p
    p._timer.stop();p.close();p.deleteLater();app.processEvents()


@pytest.mark.parametrize('count,bounds', [(1,[(-4,4)]),(2,[(-53,-45),(45,53)]),
                                       (3,[(-53,-45),(45,53),(-4,4)])])
def test_exact_approved_local_geometry(count, bounds):
    # Translate the local origin as the production twin beams do.
    rects = build_web_rects(b_f_mm=127, t_web_mm=8, h_web_mm=450, y0_mm=12,
                           web_count=count, x_center_mm=452.5)
    assert [(r.x0_mm-452.5,r.x0_mm+r.b_mm-452.5) for r in rects] == bounds
    assert all(r.h_mm == 450 and r.y0_mm == 12 for r in rects)
    assert sum((r.x0_mm+r.b_mm/2-452.5)*r.area_mm2 for r in rects) == 0


@pytest.mark.parametrize('t',[4.7625,6.35,8,15.875])
@pytest.mark.parametrize('count',[2,3])
def test_inner_gap_is_independent_of_thickness(t,count):
    r=build_web_rects(b_f_mm=127,t_web_mm=t,h_web_mm=450,y0_mm=0,web_count=count)
    assert r[1].x0_mm-(r[0].x0_mm+r[0].b_mm)==90
    if count==3:assert r[1].x0_mm-(r[2].x0_mm+r[2].b_mm)==45-t/2


@pytest.mark.parametrize('count',[1,2,3])
def test_analytic_area_inertia_and_modulus_without_transverse_steiner(count):
    geometry=SectionGeometry(.5,.5)
    section=geometry.make_section(450,8/25.4,web_count=count)
    rects=geometry.double_i_rects(geometry.make_base_section(450,8/25.4),web_count=count)
    # Two beams, each with two 127x12.7 flanges and count 8x450 webs.
    area=2*(2*127*12.7+count*8*450)
    inertia=2*(2*(127*12.7**3/12+127*12.7*(225+6.35)**2)+count*8*450**3/12)
    assert sum(r.area_mm2 for r in rects)==pytest.approx(area)
    props=section.props_mm();factor=geometry.calculation_n_beams(section)
    assert props['ybar_mm']==pytest.approx(237.7)
    assert props['Ix_mm4']*factor==pytest.approx(inertia,rel=1e-13)
    assert props['W_top_mm3']*factor==pytest.approx(inertia/237.7)
    if count==1:assert isinstance(section,ISection)
    else:
        assert isinstance(section,CompositeSection)
        assert len([r for r in section.rects if 'ala_' in r.label])==4


def test_triple_adds_only_two_central_webs_and_discrete_station_change():
    g=SectionGeometry(.5,.5)
    two=g.make_section(450,8/25.4,web_count=2)
    three=g.make_section(450,8/25.4,web_count=3)
    assert set(two.rects).issubset(three.rects)
    assert three.props_mm()['Ix_mm4']-two.props_mm()['Ix_mm4']==pytest.approx(2*8*450**3/12)
    p=LongitudinalSectionProfile(g,(SectionStation(0,450,8/25.4,2),SectionStation(1000,450,8/25.4,3)))
    assert p.section_at(999.999).rects==two.rects
    assert p.section_at(1000).rects==three.rects


@pytest.mark.parametrize('kwargs',[{'b_f_mm':100,'t_web_mm':8,'web_count':2},
                                  {'b_f_mm':300,'t_web_mm':90,'web_count':3},
                                  {'b_f_mm':127,'t_web_mm':float('nan'),'web_count':1}])
def test_invalid_web_geometry_is_rejected(kwargs):
    with pytest.raises(WebGeometryError):build_web_rects(h_web_mm=450,y0_mm=0,**kwargs)


@pytest.mark.parametrize('value',[0,4,-1,True,False,2.,'2',None,float('nan')])
def test_invalid_new_counts_fail_before_widget_or_file_mutation(panel,tmp_path,value):
    before=panel.export_state();bad=deepcopy(before);bad['rows'][1]['web_count']=value
    with pytest.raises(ValueError):panel.import_state(bad)
    assert panel.export_state()==before
    path=tmp_path/'current.sbeam';path.write_text('keep')
    with pytest.raises(ValueError):save_study_file(path,{'tabs':{'semirremolque':{'section_panel':bad}}})
    assert path.read_text()=='keep'
    invalid=tmp_path/'invalid.sbeam'
    invalid.write_text(json.dumps({'version':5,'tabs':{'semirremolque':{'section_panel':bad}}}))
    with pytest.raises(ValueError):load_study_file(invalid)
    assert panel.export_state()==before


@pytest.mark.parametrize('old,expected',[(True,2),(False,1),('true',2),('false',1),('0',1),('1',2)])
def test_legacy_boolean_is_explicit_and_gap_change_warns(old,expected):
    original={'rows':[{'double_web_enabled':old,'double_web_inner_face_offset_mm':20}]}
    warnings=[];new=normalize_section_webs(original,warnings)
    assert new['rows']==[{'web_count':expected}]
    assert bool(warnings)==(expected==2)
    assert original['rows'][0]['double_web_inner_face_offset_mm']==20
    warnings=[];normalize_section_webs({'rows':[{'double_web_enabled':True,'double_web_inner_face_offset_mm':45}]},warnings)
    assert not warnings
    assert row_web_count({})==1
    assert row_web_count({'web_count':3,'double_web_enabled':'invalid'})==3


def test_ui_rows_and_signal_refresh(panel):
    headers=[panel.tbl.horizontalHeaderItem(i).text() for i in range(panel.tbl.columnCount())]
    assert headers[3]=='Alma' and len(headers)==12
    assert 'Doble alma' not in headers and 'd alma [mm]' not in headers
    assert [w.value() for w in panel._web_count_widgets]==[1,2,3,1,1,1,1,1]
    for spin in panel._web_count_widgets:
        assert isinstance(spin,QSpinBox) and (spin.minimum(),spin.maximum(),spin.singleStep())==(1,3,1)
    panel.set_moment_provider(lambda x:200000.)
    panel.tbl.setCurrentCell(1,panel.COL_X);panel._recompute_all()
    original=panel._collect_section_export_cards();spy=QSignalSpy(panel.inertia_inputs_changed)
    QTest.keyClick(panel._web_count_widgets[1],Qt.Key_Up)
    QTest.qWait(220)
    cards=panel._collect_section_export_cards()
    assert spy.count()==1
    assert cards[0]['governing_component']['fs']==original[0]['governing_component']['fs']
    assert cards[1]['web_count']==3 and cards[1]['governing_component']['fs']>original[1]['governing_component']['fs']
    assert len([r for r in panel._make_section(450,.25,web_count=3).rects if '_alma' in r.label])==6
    panel.clear_results_only();assert panel._row_web_count(1)==3


def test_sbeam_dcl_roundtrip_and_undo_with_legacy_warning(panel,tmp_path):
    section=panel.export_state();state={'tabs':{'semirremolque':{'section_panel':section}}}
    path=tmp_path/'study.sbeam';save_study_file(path,state)
    loaded=load_study_file(path);assert loaded['version']==5
    assert loaded['tabs']['semirremolque']['section_panel']==section
    data=initial_study();data.update(version=4,beam={'n_beams':2,'section':section})
    study=Study();study.load(parse_study(serialize_study(data)))
    assert study.data==data
    legacy=deepcopy(data);legacy['version']=3
    for row in legacy['beam']['section']['rows']:
        row['double_web_enabled']=row.pop('web_count')>1
        row['double_web_inner_face_offset_mm']=20.
    warnings=[];loaded=parse_study(json.dumps(legacy),warnings)
    assert warnings and loaded['version']==4
    assert [r['web_count'] for r in loaded['beam']['section']['rows']][:3]==[1,2,2]
    study.load(loaded);study.undo_load();assert study.data==data
    bad=deepcopy(data);bad['beam']['section']['rows'][0]['web_count']=4
    with pytest.raises(ValueError):study.load(bad)
    assert study.data==data


def test_docx_preview_and_component_breakdown_share_the_three_web_geometry(panel,tmp_path):
    from matplotlib.figure import Figure
    from matplotlib.patches import Rectangle
    from semi_beam.services.memoria_calculo_docx import export_memoria_docx
    from docx import Document
    panel.set_moment_provider(lambda x:-200000.)
    panel._recompute_all()
    cards=panel._collect_section_export_cards()
    assert [c['web_count'] for c in cards]==[1,2,3]
    for c in cards[1:]:
        sec=c['section'];fig=Figure();ax=fig.add_subplot(111)
        panel._draw_section_preview_on(ax,sec)
        drawn=[p for p in ax.patches if isinstance(p,Rectangle)]
        assert [(p.get_x(),p.get_y(),p.get_width(),p.get_height()) for p in drawn]==[
            (r.x0_mm,r.y0_mm,r.b_mm,r.h_mm) for r in sec.rects]
        web=next(v for v in c['component_checks'] if v['component']=='Viga principal - alma')
        assert len(web['pieces'])==2*c['web_count']
        assert len([p for v in c['component_checks'] for p in v['pieces'] if 'ala_' in p['piece']])==4
        assert c['governing_component']['fs']==min(v['fs'] for v in c['component_checks'])
    path=tmp_path/'three_webs.docx'
    export_memoria_docx(path,verification={'fs_required':panel.n_min.value(),'n_beams':2,'cards':cards})
    doc=Document(path)
    rows=[[c.text for c in row.cells] for t in doc.tables for row in t.rows]
    assert [r[1] for r in rows if r[0]=='Alma']==['1','2','3']
    assert [r[1] for r in rows if r[0]=='Separación entre caras interiores de almas laterales']==['90 mm','90 mm']
    text='\n'.join(c for row in rows for c in row)+'\n'+'\n'.join(p.text for p in doc.paragraphs)
    for obsolete in ('Doble alma','d alma [mm]','Distancia centro a cara interna'):
        assert obsolete not in text
    for card in cards:
        assert card['table_values']['Wdisp_cm3'] in text
        assert card['table_values']['Wnec_cm3'] in text
