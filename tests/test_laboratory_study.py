from copy import deepcopy
import json
import pytest
from semi_beam.laboratory.study import Study, initial_study, normalize_study, parse_study, serialize_study, MAX_BYTES


def test_roundtrip_legacy_and_drafts():
    s = initial_study()
    s['cases'][0]['visible'] = False
    s['cases'][0]['state']['a'] = -5
    s['view'].update(activeId=2, comparing=True, showEnvelope=False)
    assert parse_study(serialize_study(s)) == s
    legacy = deepcopy(s)
    legacy.pop('format')
    legacy['version'] = 1
    legacy.pop('view')
    legacy['cases'][0]['state'].pop('offset')
    result = normalize_study(legacy)
    assert result['cases'][0]['state']['offset'] == 2500
    assert result['view'] == dict(activeId=1, comparing=False, showEnvelope=True)


@pytest.mark.parametrize('path,value', [
    (('version',),999), (('units','force'),'N'), (('cases',),[]), (('view','activeId'),999),
    (('cases',1,'id'),1), (('cases',0,'id'),True), (('cases',0,'id'),9007199254740991),
    (('cases',0,'color'),'red'), (('cases',0,'state','L'),999), (('cases',0,'state','vehicle'),'truck'),
    (('cases',0,'state','a'),float('nan')), (('cases',0,'state','b'),1e9+1),
    (('cases',0,'state','autoTandem'),1), (('cases',0,'state','points'),[dict(x=0,f=0)]*201),
    (('name',),'a'*101), (('cases',0,'name'),'a'*201), (('view','activeId'),True),
])
def test_reject_atomically(path,value):
    controller = Study()
    old = deepcopy(controller.data)
    raw = deepcopy(old)
    parent = raw
    for key in path[:-1]:
        parent = parent[key]
    parent[path[-1]] = value
    with pytest.raises(ValueError):
        controller.load(raw)
    assert controller.data == old


def test_parser_limits_and_no_nonfinite():
    for content in ('bad', '{}', ' '* (MAX_BYTES+1), '{"version":NaN}'):
        with pytest.raises(ValueError):
            parse_study(content)
    study = initial_study()
    study['cases'][0]['state']['points'][0]['f'] = float('inf')
    with pytest.raises(ValueError):
        serialize_study(study)


def test_isolation_delete_reset_and_load_undo():
    c = Study()
    old = deepcopy(c.data)
    c.add(copy=True)
    c.active['state']['points'][0]['f'] = 123
    assert c.data['cases'][0] == old['cases'][0]
    c.delete()
    c.length(11000)
    c.undo_delete()
    assert c.active['state']['L'] == 11000
    assert c.active['state']['points'][0]['f'] == 123
    c.reset()
    assert c.active['state']['L'] == 11000
    assert c.active['state']['points'][0]['f'] == 15500
    before_load = deepcopy(c.data)
    c.load(initial_study())
    c.undo_load()
    assert c.data == before_load
    c.add()
    assert c.active['state']['points'] == c.active['state']['udls'] == []
    while len(c.data['cases']) > 1:
        c.delete()
    c.delete()
    assert len(c.data['cases']) == 1
