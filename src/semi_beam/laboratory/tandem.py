"""Lambert v8 candidate search; no claim of a proven global moment optimum."""
from dataclasses import dataclass
from math import isfinite
from .engine import Result, solve

FEASIBILITY_TOL = 1e-10
MOMENT_TOL = 1e-7


def pin_limit(s):
    return 15000 if s.get('vehicle') in ('scaled', 'bitren1') else 9000


def settings(s):
    for key, value in (('offset', s['b'] - s['d']), ('autoMin', s['L'] / 2),
                       ('autoMax', max(s['L'] - 2000, s['b'])), ('priority', 'moment')):
        s.setdefault(key, value)


def travel(s):
    return (s['autoMin'], s['autoMax']) if s.get('vehicle') == 'bitren1' else (s['L'] / 2, s['L'] - 2000)


@dataclass
class Optimum:
    b: float
    d: float
    result: Result
    violation: float
    feasible: bool
    moment: float
    use: float
    min: float = 0
    max: float = 0
    step: float = 0
    priority: str = 'moment'


def metrics(r, s):
    p, t = pin_limit(s), r.limit
    v = max(0, -r.Rp / p, -r.Rt / t, r.Rp / p - 1, r.Rt / t - 1)
    return dict(violation=v, feasible=v <= FEASIBILITY_TOL, moment=max(abs(r.maxM.y), abs(r.minM.y)), use=r.Rt / t)


def optimize_tandem(input_state, cancelled=None):
    s = dict(input_state)
    settings(s)
    lo, hi = travel(s)
    if not isfinite(lo) or not isfinite(hi) or lo < 0 or lo > hi:
        raise ValueError('Revisá el recorrido automático: mínimo y máximo válidos, con mínimo ≤ máximo.')
    if s['mode'] == '12' and (not isfinite(s['offset']) or s['offset'] <= 0):
        raise ValueError('La distancia del direccional al tándem debe ser positiva.')
    lo = max(lo, s['a'] + 1, s['a'] + s['offset'] + 1 if s['mode'] == '12' else 0)
    if lo > hi:
        raise ValueError('No hay posiciones geométricamente válidas en el recorrido.')

    def at(b):
        state = dict(s, b=b, d=b-s['offset'] if s['mode'] == '12' else s['d'])
        r = solve(state)
        return Optimum(b, state['d'], r, **metrics(r, s))

    first = at(lo)
    p, t, Rd, W = pin_limit(s), first.result.limit, first.result.Rd, first.result.W
    K = (first.result.Rt + Rd) * (lo - s['a'])
    xs = dict.fromkeys([lo, hi])  # ordered like the JS Set
    lines = [(0, 0), (1/p, -W/p), (-1/t, Rd/t), (-1/p, W/p-1), (1/t, -Rd/t-1)]
    for i, (m, c) in enumerate(lines):
        for n, d in lines[i+1:]:
            if abs(m-n) < 1e-15:
                continue
            z = (d-c)/(m-n)
            if abs(z) < 1e-15:
                continue
            b = s['a'] + K/z
            if isfinite(b) and lo <= b <= hi:
                xs[b] = None
    step = max(1, (hi-lo)/12000)
    b = lo
    while b < hi:
        xs[b] = None
        b += step
    best = None

    def better(v, old):
        if old is None:
            return True
        if v.feasible != old.feasible:
            return v.feasible
        if not v.feasible and abs(v.violation-old.violation) > FEASIBILITY_TOL:
            return v.violation < old.violation
        if s['priority'] == 'capacity' and v.feasible and abs(v.use-old.use) > FEASIBILITY_TOL:
            return v.use > old.use
        if abs(v.moment-old.moment) > MOMENT_TOL:
            return v.moment < old.moment
        if abs(v.use-old.use) > FEASIBILITY_TOL:
            return v.use > old.use
        return v.b < old.b

    def visit(b):
        nonlocal best
        if cancelled and cancelled():
            raise InterruptedError('Cálculo sustituido por entradas nuevas.')
        v = at(b)
        if better(v, best):
            best = v

    for b in xs:
        visit(b)
    for h in (step/10, step/100):
        center = best.b
        for n in range(-10, 11):
            b = center + n*h
            if lo <= b <= hi:
                visit(b)
    best.min, best.max, best.step, best.priority = lo, hi, step, s['priority']
    return best


def resolve_case(s, cancelled=None):
    settings(s)
    if s.get('autoTandem'):
        opt = optimize_tandem(s, cancelled)
        s['b'], s['d'] = opt.b, opt.d
        r = opt.result
        # Avoid an object cycle between result and optimization metadata.
        r.auto = {k: v for k, v in vars(opt).items() if k != 'result'}
    else:
        if s['mode'] == '12':
            if not isfinite(s['offset']) or s['offset'] <= 0:
                raise ValueError('La distancia del direccional al tándem debe ser positiva.')
            s['d'] = s['b'] - s['offset']
        r = solve(s)
    r.pinLimit = pin_limit(s)
    return r
