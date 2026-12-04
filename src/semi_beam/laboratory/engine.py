"""Port of Lambert v8 engine.mjs. Positions mm, forces kgf, internal M kgf·mm."""
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Extreme:
    x: float
    y: float


@dataclass
class Result:
    end: float
    W: float
    Rp: float
    Rt: float
    Rd: float
    limit: float
    forces: list
    udls: list
    breaks: list
    maxM: Extreme | None = None
    minM: Extreme | None = None
    maxV: Extreme | None = None
    minV: Extreme | None = None
    resF: float = 0
    resM: float = 0
    pinLimit: float = 9000
    auto: object = None

    def V(self, x, side=1):
        return sum(f for p, f in self.forces if (p < x if side < 0 else p <= x)) - sum(
            q * max(0, min(x, b) - a) for a, b, q in self.udls)

    def M(self, x):
        return sum(f * max(0, x - p) for p, f in self.forces) - sum(
            q / 2 * (max(0, x - a) ** 2 - max(0, x - b) ** 2) for a, b, q in self.udls)


def beam_end(s):
    return max([s['L'], s['b']] + [p['x'] for p in s['points']] + [u['b'] for u in s['udls']])


def solve(s):
    L, a, b, d = (s[k] for k in ('L', 'a', 'b', 'd'))
    points, loads = s['points'], s['udls']
    numbers = [L, a, b, d] + [p[k] for p in points for k in ('x', 'f')] + [
        u[k] for u in loads for k in ('a', 'b', 'total')]
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and isfinite(v) for v in numbers):
        raise ValueError('Completá los valores numéricos.')
    exterior = s.get('vehicle', 'semi') == 'bitren1'
    if L <= 0 or a < 0 or (not exterior and b > L) or b - a < 1 or a > L:
        raise ValueError('El tándem debe estar al menos 1 mm detrás del perno; revisá el largo y los apoyos.')
    if s['mode'] == '12' and (d <= a or d >= b):
        raise ValueError('Ubicá el direccional entre el perno y el tándem.')
    if any(p['x'] < 0 or (not exterior and p['x'] > L) or p['f'] < 0 for p in points) or any(
        u['a'] < 0 or (not exterior and u['b'] > L) or u['b'] <= u['a'] or u['total'] < 0 for u in loads
    ):
        raise ValueError('Revisá las cargas: posiciones no negativas e inicio menor que final. Solo bitren permite cargas exteriores.')
    udls = [(u['a'], u['b'], u['total'] / (u['b'] - u['a'])) for u in loads]
    W = sum(p['f'] for p in points) + sum(q * (v - u) for u, v, q in udls)
    S = sum(p['f'] * p['x'] for p in points) + sum(q * (v - u) * (u + v) / 2 for u, v, q in udls)
    Rd = 9200 if s['mode'] == '12' else 0
    Rt = (S - W * a - Rd * (d - a)) / (b - a)
    Rp = W - Rd - Rt
    forces = [(a, Rp), (b, Rt)] + ([(d, Rd)] if Rd else []) + [(p['x'], -p['f']) for p in points]
    breaks = sorted({0, L, *(x for x, _ in forces), *(x for u, v, _ in udls for x in (u, v))})
    r = Result(beam_end(s), W, Rp, Rt, Rd, 15800 if s['mode'] == '12' else 22200, forces, udls, breaks)
    candidates = list(breaks)
    for l, h in zip(breaks, breaks[1:]):
        mid = (l + h) / 2
        q = sum(q for u, v, q in udls if u < mid < v)
        if q > 0:
            z = l + r.V(l) / q
            if l < z < h:
                candidates.append(z)
    mc = [Extreme(x, r.M(x) / 1000) for x in candidates]
    vc = [Extreme(x, r.V(x, side)) for x in breaks for side in (-1, 1)]
    # JS reduce chooses the LAST candidate on ties; preserve positions too.
    r.maxM, r.minM = max(reversed(mc), key=lambda p: p.y), min(reversed(mc), key=lambda p: p.y)
    r.maxV, r.minV = max(reversed(vc), key=lambda p: p.y), min(reversed(vc), key=lambda p: p.y)
    r.resF, r.resM = Rp + Rt + Rd - W, (Rp * a + Rt * b + Rd * d - S) / 1000
    if not all(isfinite(v) for v in (W, S, Rp, Rt, r.maxM.y, r.minM.y, r.maxV.y, r.minV.y, r.resF, r.resM)):
        raise ValueError('El cálculo excede el rango numérico finito.')
    return r
