from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import subprocess

import pytest

from semi_beam.laboratory.engine import solve
from semi_beam.laboratory.tandem import optimize_tandem, resolve_case
from semi_beam.laboratory.study import initial, change_length
from semi_beam.laboratory.compare import evaluate_cases, envelope_at, comparison_grid, selected_rows


def base(**kw):
    s = initial()
    s.update(L=10000, a=0, b=10000, d=7500, points=[], udls=[dict(a=0, b=10000, total=10000)])
    s.update(kw)
    return s


@pytest.mark.parametrize('loads,moment,x', [
    ({}, 12500, 5000),
    (dict(udls=[], points=[dict(x=5000, f=1000)]), 2500, 5000),
    (dict(udls=[dict(a=0, b=10000, total=4500)]), 5625, 5000),
    (dict(udls=[dict(a=2500, b=7500, total=4500)]), 8437.5, 5000),
])
def test_analytic(loads, moment, x):
    r = solve(base(**loads))
    assert r.Rp == pytest.approx(r.W/2)
    assert r.Rt == pytest.approx(r.W/2)
    assert r.maxM.y == pytest.approx(moment)
    assert r.maxM.x == pytest.approx(x)
    assert r.M(r.end) == pytest.approx(0, abs=1e-6)


def test_rear_load_and_linked_directional():
    r = solve(base(vehicle='bitren1', b=12000, udls=[], points=[dict(x=14000, f=1200)]))
    assert (r.Rp, r.Rt, r.end) == (-200, 1400, 14000)
    assert r.M(12000)/1000 == -2400
    assert r.V(14000) == r.M(14000) == 0
    s = base(mode='12', b=9000)
    r = resolve_case(s)
    assert s['d'] == 6500
    assert r.Rd == 9200
    assert r.resF == pytest.approx(0)
    assert r.resM == pytest.approx(0, abs=1e-8)


def test_overlap_jumps_and_derivative():
    s = base(points=[dict(x=2000, f=500)] * 2, udls=[dict(a=1000, b=3000, total=4000), dict(a=2000, b=5000, total=1200)])
    r = solve(s)
    assert r.V(2000)-r.V(2000, -1) == pytest.approx(-1000)
    for x in (1500, 2500, 4500, 8500):
        assert (r.M(x+.01)-r.M(x-.01))/.02 == pytest.approx(r.V(x), abs=1e-6)


@pytest.mark.parametrize('kw', [dict(b=0), dict(a=-1), dict(a=11000), dict(b=10001), dict(L=0),
    dict(points=[dict(x=-1, f=1)]), dict(points=[dict(x=1, f=-1)]), dict(points=[dict(x=1, f=float('nan'))]),
    dict(udls=[dict(a=100, b=100, total=1)]), dict(mode='12', offset=0), dict(mode='12', offset=11000)])
def test_invalid(kw):
    with pytest.raises(ValueError):
        resolve_case(base(**kw))


def test_optimization_constraints_and_fallback():
    s = base(b=8000, autoTandem=True, priority='capacity', udls=[dict(a=0, b=10000, total=30000)])
    before = deepcopy(s)
    o = optimize_tandem(s)
    assert s == before
    assert o.feasible
    assert o.result.Rt == pytest.approx(22200)
    assert o.b == pytest.approx(150000000/22200)
    s['udls'][0]['total'] = 40000
    o = optimize_tandem(s)
    assert not o.feasible
    assert o.result.Rp/9000 == pytest.approx(o.result.Rt/22200)
    assert o.violation == pytest.approx(40000/31200-1)
    z = optimize_tandem(base(b=8000, udls=[]))
    assert z.b == 5000  # exact tie: smaller b
    # Narrow feasible interval is represented by analytical constraints.
    tight = optimize_tandem(base(b=8000, udls=[dict(a=0, b=10000, total=31199.999)]))
    assert tight.feasible
    for kw in (dict(L=3000, udls=[]), dict(mode='12', offset=10000), dict(vehicle='bitren1', autoMin=14000, autoMax=10000)):
        with pytest.raises(ValueError):
            optimize_tandem(base(**kw))


def test_envelopes_cross_tie_and_domains():
    cases = [dict(id=i, name=str(i), visible=True, state=base(udls=[], points=[dict(x=x, f=1000)])) for i, x in ((1, 2500), (2, 7500))]
    rows = evaluate_cases(cases)
    assert len(envelope_at(rows, 'M', 5000)['upper']) == 2
    assert envelope_at(rows, 'M', 2500)['upper'][0]['id'] == 1
    assert envelope_at(rows, 'M', 7500)['upper'][0]['id'] == 2
    assert (5000, 1) in comparison_grid(rows, 'M', 10000)
    grid = comparison_grid(rows, 'V', 10000)
    assert (2500, -1) in grid and (2500, 1) in grid
    cases.append(dict(id=3, name='rear', visible=True, state=base(vehicle='bitren1', b=12000, points=[dict(x=14000, f=1000)])))
    rows = evaluate_cases(cases)
    assert [v['id'] for v in envelope_at(rows, 'M', 13000)['values']] == [3]
    rows[0]['visible'] = False
    assert len(selected_rows(rows)) == 2
    assert envelope_at(rows, 'M', 15000) is None
    assert comparison_grid([], 'M', 10000) == []


def test_length_preserves_totals_and_exterior():
    cases = [dict(state=base()), dict(state=base(vehicle='bitren1', b=12000, points=[dict(x=14000, f=1000)]))]
    change_length(cases, 8000)
    assert cases[0]['state']['b'] == 8000
    assert cases[1]['state']['b'] == 12000
    assert cases[1]['state']['points'][0]['x'] == 14000
    assert all(c['state']['udls'][0] == dict(a=0, b=8000, total=10000) for c in cases)


@pytest.mark.parametrize('mode,limit,rd', [('3',22200,0), ('12',15800,9200)])
def test_exact_and_exceeded_capacities(mode, limit, rd):
    for delta in (-1, 0, 1):
        r = solve(base(mode=mode, d=7000, points=[dict(x=10000,f=limit+rd*.7+delta)], udls=[]))
        assert r.Rt == pytest.approx(limit+delta)
        assert r.Rd == rd
        assert r.limit == limit
        assert (r.Rt > r.limit+.001) == (delta > 0)


def test_moment_objective_against_independent_dense_scan():
    from semi_beam.laboratory.tandem import metrics
    s = base(vehicle='scaled', mode='12', b=8000, udls=[dict(a=0,b=10000,total=35000)])
    best = optimize_tandem(s)
    oracle = float('inf')
    for b in range(5000, 8001, 2):
        r = solve(dict(s,b=b,d=b-s['offset']))
        m = metrics(r,s)
        if m['feasible']:
            oracle = min(oracle,m['moment'])
    assert best.feasible
    assert best.moment <= oracle+1e-5


def test_domain_disappearance_has_right_limit_without_fictitious_ramp():
    from math import nextafter, inf
    cases = [dict(id=1,name='empty',state=base(udls=[])),
             dict(id=2,name='rear',state=base(vehicle='bitren1',b=12000,udls=[],points=[dict(x=14000,f=1200)]))]
    rows = evaluate_cases(cases)
    right = nextafter(10000,inf)
    assert envelope_at(rows,'M',10000)['max'] == 0
    assert envelope_at(rows,'M',right)['max'] == pytest.approx(-2000)
    assert (right,1) in comparison_grid(rows,'M',14000)


def test_node_parity_manual_and_auto(tmp_path):
    ref = Path(os.environ.get('LAMBERT_DCL_REFERENCE', str(Path.home()/'Downloads/Referencia_web_Lambert_DCL_v8/Referencia_web_Lambert_DCL_v8')))
    if not shutil.which('node') or not (ref/'dist/engine.mjs').exists():
        pytest.skip('Node/reference only required for development parity validation')
    states = [initial(), base(), base(mode='12'), base(udls=[])]
    for i in range(30):
        states.append(base(mode='12' if i % 2 else '3', points=[dict(x=(i*137)%10000, f=100+i*130)],
                           udls=[dict(a=400, b=9000, total=i*86)]))
    states += [base(vehicle='bitren1', b=12000, udls=[], points=[dict(x=14000, f=1200)])]
    for mode in ('3', '12'):
        for priority in ('moment', 'capacity'):
            states.append(base(mode=mode, vehicle='scaled', autoTandem=True, priority=priority, udls=[dict(a=0,b=10000,total=35000)]))
    states += [base(autoTandem=True, udls=[dict(a=0,b=10000,total=40000)]),
               base(autoTandem=True, vehicle='bitren1', autoMin=11000, autoMax=14500, points=[dict(x=14000,f=10000)], udls=[dict(a=0,b=10000,total=20000)])]
    runner = tmp_path/'oracle.mjs'
    runner.write_text('import {resolveCase} from '+json.dumps((ref/'dist/tandem.mjs').as_uri())+';\n'+
        "let input=''; for await (const chunk of process.stdin) input+=chunk;\n"+
        "console.log(JSON.stringify(JSON.parse(input).map(s=>{let r=resolveCase(s);return {b:s.b,d:s.d, W:r.W,Rp:r.Rp,Rt:r.Rt,Rd:r.Rd,maxM:r.maxM,minM:r.minM,maxV:r.maxV,minV:r.minV,resF:r.resF,resM:r.resM,curves:Array.from({length:81},(_,i)=>{let x=r.end*i/80;return [r.V(x,-1),r.V(x),r.M(x)/1000]})};})));", encoding='utf-8')
    out = subprocess.run(['node', str(runner)], input=json.dumps(states), capture_output=True, text=True, check=True)
    oracle = json.loads(out.stdout)
    for state, expected in zip(states, oracle):
        r = resolve_case(state)
        for key in ('b', 'd'):
            assert state[key] == pytest.approx(expected[key], abs=1e-5, rel=1e-10)
        for key in ('W', 'Rp', 'Rt', 'Rd', 'resF', 'resM'):
            assert getattr(r, key) == pytest.approx(expected[key], abs=1e-6, rel=1e-10)
        for key in ('maxM', 'minM', 'maxV', 'minV'):
            for field in ('x', 'y'):
                assert getattr(getattr(r, key), field) == pytest.approx(expected[key][field], abs=1e-5, rel=1e-10)
        for i, vals in enumerate(expected['curves']):
            x = r.end*i/80
            assert [r.V(x, -1), r.V(x), r.M(x)/1000] == pytest.approx(vals, abs=1e-6, rel=1e-10)
