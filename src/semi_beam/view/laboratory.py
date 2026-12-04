"""Matplotlib diagrams shared by the native laboratory and its SVG export."""
from textwrap import wrap
from semi_beam.ui.number_presentation import ceil_text, integer_axes
from semi_beam.laboratory.compare import comparison_grid, envelope_at, configuration, warning


def describe(row):
    s, r = row['state'], row['result']
    directional = f"direccional d={ceil_text(s['d'])} mm" if s['mode']=='12' else 'direccional no activo'
    lines = [f"{row['name']} · {configuration(s)}",
             f"L={ceil_text(s['L'])} mm · perno a={ceil_text(s['a'])} mm · tándem b={ceil_text(s['b'])} mm · {directional}",
             f"Rp={ceil_text(r.Rp)} / límite {ceil_text(r.pinLimit)} kgf · Rt={ceil_text(r.Rt)} / límite {ceil_text(r.limit)} kgf · Rd={ceil_text(r.Rd)} kgf · W={ceil_text(r.W)} kgf",
             f"Uso perno {ceil_text(100*r.Rp/r.pinLimit)}% · uso tándem {ceil_text(100*r.Rt/r.limit)}% · ΣF={ceil_text(r.resF)} kgf · ΣM={ceil_text(r.resM)} kgf·m"]
    for kind, unit in (('V', 'kgf'), ('M', 'kgf·m')):
        lo, hi = getattr(r, 'min'+kind), getattr(r, 'max'+kind)
        lines.append(f'{kind} mín {ceil_text(lo.y)} en x={ceil_text(lo.x)} mm · máx {ceil_text(hi.y)} en x={ceil_text(hi.x)} mm · |{kind}| máx {ceil_text(max(abs(lo.y),abs(hi.y)))} {unit}')
    if r.auto:
        o = r.auto
        lines.append(f"Automático: {'menor momento' if o['priority']=='moment' else 'capacidad del tándem'} · recorrido [{ceil_text(o['min'])}, {ceil_text(o['max'])}] mm · paso {ceil_text(o['step'])} mm + refinamiento local · {'CUMPLE' if o['feasible'] else 'NO CUMPLE'}")
    lines.append(warning(row, fmt=ceil_text))
    return lines


def draw_dcl(ax, row):
    s, r = row['state'], row['result']
    ax.axhline(0, color='#203e49', lw=2)
    for i, u in enumerate(s['udls']):
        level = 1.15 + i*.52
        ax.plot([u['a'], u['b']], [level, level], color='#b25c43', lw=1)
        ax.fill_between([u['a'], u['b']], 0, level, color='#d27152', alpha=.06)
        n = max(2, min(30, round((u['b']-u['a'])/r.end*28)))
        for k in range(n+1):
            x = u['a'] + (u['b']-u['a'])*k/n
            ax.annotate('', (x, 0), (x, level), arrowprops=dict(arrowstyle='->', color='#b25c43', lw=.7))
        ax.text((u['a']+u['b'])/2, level+.12, f"Q{i+1}={ceil_text(u['total'])} kgf", ha='center', fontsize=8, color='#b25c43')
    top = 1.9 + len(s['udls'])*.52
    for i, p in enumerate(s['points']):
        level = top + (i % 3)*.5
        align = 'right' if p['x'] > r.end*.9 else 'left' if p['x'] < r.end*.1 else 'center'
        ax.annotate('', (p['x'], 0), (p['x'], level),
                    arrowprops=dict(arrowstyle='->', color='#b34f3b', lw=1))
        ax.text(p['x'], level+.12, f"P{i+1}={ceil_text(p['f'])} kgf\nx={ceil_text(p['x'])}",
                ha=align, fontsize=8, color='#b34f3b')
    supports = [(s['a'], r.Rp, 'Rp'), (s['b'], r.Rt, 'Rt')]
    if s['mode'] == '12':
        supports.insert(1, (s['d'], r.Rd, 'Rd'))
    for i, (x, force, name) in enumerate(supports):
        start, end = (-1.4, -.05) if force >= 0 else (-.05, -1.4)
        ax.annotate('', (x, end), (x, start), arrowprops=dict(arrowstyle='->', color='#227790', lw=1.5))
        align = 'right' if x > r.end*.9 else 'left' if x < r.end*.1 else 'center'
        ax.text(x, -1.65-(i % 2)*.5, f'{name}={ceil_text(force)} kgf\nx={ceil_text(x)}', ha=align, va='top', fontsize=8, color='#227790')
    ax.set_ylim(-3.2, top+2.4)
    ax.set_yticks([])
    ax.set_title('Diagrama de cuerpo libre · cargas completas del vehículo', fontsize=11, loc='left')


def draw_figure(fig, rows, L, *, comparing=False, envelope=True, header=False):
    fig.clear()
    count = 2 if comparing else 3
    axes = list(fig.subplots(count, 1, sharex=True))
    end = max([L] + [c['result'].end for c in rows])
    first = 0 if comparing else 1
    if not comparing and rows:
        draw_dcl(axes[0], rows[0])
    for ax, kind in zip(axes[first:], ('V', 'M')):
        grid = comparison_grid(rows, kind, end)
        for i, c in enumerate(rows):
            r = c['result']
            samples = [(x, r.M(x)/1000 if kind == 'M' else r.V(x, side)) for x, side in grid if x <= r.end]
            ax.plot([p[0] for p in samples], [p[1] for p in samples], color=c['color'],
                    linestyle=('-', '--', '-.', ':')[(i//8) % 4], lw=1.25, label=c['name'])
            if not comparing:
                ax.fill_between([p[0] for p in samples], 0, [p[1] for p in samples], color=c['color'], alpha=.08)
                for j, extreme in enumerate((getattr(r, 'max'+kind), getattr(r, 'min'+kind))):
                    ax.plot(extreme.x, extreme.y, 'o', color=c['color'], ms=4)
                    right_edge = extreme.x > end*.85
                    ax.annotate(f'{ceil_text(extreme.y)}\nx={ceil_text(extreme.x)} mm', (extreme.x, extreme.y),
                                xytext=(-5 if right_edge else 5, 6 if j == 0 else -6),
                                ha='right' if right_edge else 'left', va='bottom' if j == 0 else 'top',
                                textcoords='offset points', fontsize=8)
        if comparing and envelope and rows:
            values = [envelope_at(rows, kind, x, side) for x, side in grid]
            # All cases end at or before end; absent domains never become zero.
            for key in ('max', 'min'):
                ax.plot([p[0] for p in grid], [v[key] if v else float('nan') for v in values],
                        color='#263d47', ls='--', lw=.9, label='Envolvente '+('superior' if key=='max' else 'inferior'))
        ax.axhline(0, color='#83959c', lw=.7)
        ax.set_ylabel('kgf·m' if kind == 'M' else 'kgf')
        ax.set_title(('Momento M(x)' if kind == 'M' else 'Cortante V(x)') + (' · comparación' if comparing else ''), fontsize=11, loc='left')
        ax.margins(y=.32)
        if comparing and rows:
            ax.legend(fontsize=8, loc='best', ncol=min(3, len(rows)))
    for ax in axes:
        integer_axes(ax)
        ax.grid(True, alpha=.18)
        ax.set_xlim(-end*.025, end*1.025)
        ax.tick_params(labelsize=8)
        if end > L:
            ax.axvline(L, color='#647d87', ls=':', lw=.9)
            ax.text(L, .98, 'Fin L', transform=ax.get_xaxis_transform(), ha='right', va='top', fontsize=8)
    axes[-1].set_xlabel('Posición desde el frente [mm]')
    fig.subplots_adjust(left=.09, right=.97, bottom=.07, top=.95, hspace=.55)
    if header:
        lines = [line for row in rows for text in describe(row) for line in (wrap(text, 138) or [''])]
        lines.insert(0, 'Comparación de casos' if comparing else rows[0]['name'])
        header_inches = .18*len(lines)+.35
        plot_inches = 7.5 if not comparing else 6
        fig.set_size_inches(12, header_inches+plot_inches)
        total = header_inches+plot_inches
        fig.subplots_adjust(top=(plot_inches-.2)/total, bottom=.55/total)
        for i, line in enumerate(lines):
            fig.text(.035, 1-(.25+i*.18)/total, line, va='top', fontsize=9)
        fig.text(.035, .12/total, 'Esfuerzos · mm / kgf / kgf·m · verificación de viga por separado; sin estabilidad', fontsize=8)
    return axes
