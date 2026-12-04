"""Piecewise curve comparisons with two-sided jumps and finite case domains."""
from math import sqrt, nextafter, inf
from .tandem import resolve_case


def evaluate_cases(cases, cancelled=None):
    rows = []
    for c in cases:
        try:
            rows.append(dict(c, result=resolve_case(c['state'], cancelled), error=None))
        except (ValueError, ArithmeticError) as exc:
            rows.append(dict(c, result=None, error=str(exc)))
    return rows


def selected_rows(rows):
    return [c for c in rows if c.get('visible', True) and c['result'] is not None]


def envelope_at(rows, kind, x, side=1):
    vals = [dict(id=c['id'], name=c['name'], value=c['result'].M(x)/1000 if kind == 'M' else c['result'].V(x, side))
            for c in rows if 0 <= x <= c['result'].end]
    if not vals:
        return None
    hi, lo = max(v['value'] for v in vals), min(v['value'] for v in vals)
    return dict(max=hi, min=lo, upper=[v for v in vals if abs(v['value']-hi) < 1e-7],
                lower=[v for v in vals if abs(v['value']-lo) < 1e-7], values=vals)


def comparison_grid(rows, kind, L):
    if not rows:
        return []
    breaks = sorted({0, L, *(x for c in rows for x in c['result'].breaks)})
    xs = set(breaks)
    # At the end of a shorter case the envelope may jump when that case
    # disappears. Sample its right limit, not a fictitious ramp to the next grid.
    end = max(c['result'].end for c in rows)
    xs.update(nextafter(c['result'].end, inf) for c in rows if c['result'].end < end)
    for c in rows:
        xs.update((c['result'].maxM.x, c['result'].minM.x))
    for l, r in zip(breaks, breaks[1:]):
        xs.update(l+(r-l)*n/16 for n in range(1, 16))
        for i, first in enumerate(rows):
            for second in rows[i+1:]:
                # No pair intersection is meaningful beyond either domain.
                if l >= min(first['result'].end, second['result'].end):
                    continue
                def f(t):
                    x = l+t*(r-l)
                    p, q = first['result'], second['result']
                    return (p.M(x)-q.M(x))/1000 if kind == 'M' else p.V(x, -1 if t == 1 else 1)-q.V(x, -1 if t == 1 else 1)
                c, end, mid = f(0), f(1), f(.5)
                a = 2*(end+c-2*mid)
                b = end-c-a
                roots = []
                if abs(a) < 1e-8:
                    if abs(b) > 1e-10:
                        roots = [-c/b]
                elif b*b-4*a*c >= 0:
                    disc = sqrt(b*b-4*a*c)
                    roots = [(-b-disc)/(2*a), (-b+disc)/(2*a)]
                xs.update(l+t*(r-l) for t in roots if 0 < t < 1)
    return [(x, side) for x in sorted(xs) for side in ((-1, 1) if kind == 'V' and x in breaks else (1,))]


def warning(row, *, fmt=None):
    if row['error']:
        return 'Datos inválidos: ' + row['error']
    r = row['result']
    out = []
    if r.Rp < -.001 or r.Rt < -.001:
        out.append('Reacción negativa')
    if r.auto and not r.auto['feasible']:
        out.append('Automático: NO CUMPLE')
    if r.Rp > r.pinLimit+.001:
        excess = fmt(r.Rp-r.pinLimit) if fmt else f'{r.Rp-r.pinLimit:.1f}'
        out.append(f'Perno excedido en {excess} kgf')
    if r.Rt > r.limit+.001:
        excess = fmt(r.Rt-r.limit) if fmt else f'{r.Rt-r.limit:.1f}'
        out.append(f'Tándem excedido en {excess} kgf')
    if abs(r.Rp) < .001 or abs(r.Rt) < .001:
        out.append('Apoyo sin carga')
    return ' · '.join(out) or 'Sin alertas de reacción'


def configuration(s):
    return {'semi': 'Estándar', 'scaled': 'Escalada', 'bitren1': 'Bitren primera especie'}[s['vehicle']] + (' · Auto' if s.get('autoTandem') else '') + (' · 1+2 ejes' if s['mode'] == '12' else ' · 3 ejes')
