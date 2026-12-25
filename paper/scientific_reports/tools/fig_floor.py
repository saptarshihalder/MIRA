"""Figure 1: one vote per sensor has a floor (Theorem 1)."""
import json
from collections import defaultdict
import numpy as np
from style import *
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

nets = [json.loads(l) for l in open(RES / 'theory' / 'floor_nets.jsonl')]
fe = RES / 'theory' / 'floor_exact.jsonl'
exact = sorted((json.loads(l) for l in open(fe)), key=lambda d: d['d']) if fe.exists() else []
F1 = next((e['floor_exact'] for e in exact if e['d'] == 1), .6537)

fig = plt.figure(figsize=(W * MM, 104 * MM))
axs = [fig.add_axes(r) for r in ([.01, .64, .48, .35], [.51, .64, .48, .35], [.09, .15, .385, .43], [.6, .15, .385, .43])]


def box(ax, x, y, w, h, t, fc='white', ec='#9a9a9a', fs=6.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=.3', fc=fc, ec=ec, lw=.8)); ax.text(x + w / 2, y + h / 2, t, ha='center', va='center', fontsize=fs, color=INK, linespacing=1.25)


def arr(ax, a, b):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=6, lw=.8, color=INK2, shrinkA=0, shrinkB=0))


for ax, c, fc, vote, mid, out in ((axs[0], VOTE, '#efeafc', 'vote on $y$', 'votes are\nmultiplied', 'prediction\nof $y$'),
                                  (axs[1], JOINT, '#e6f0fc', 'vote on $(y,u)$', 'votes are\nmultiplied', 'law of $(y,u)$,\nthen $u$ is\naveraged out')):
    ax.set_xlim(0, 12); ax.set_ylim(0, 9); ax.axis('off')
    for y, t in ((6.6, 'gauge 1\n$x_1=y+u$'), (1.4, 'gauge 2\n$x_2=y-u$')):
        box(ax, .1, y, 2.9, 1.8, t); box(ax, 4.3, y, 3.1, 1.8, vote, fc, c); arr(ax, (3.0, y + .9), (4.3, y + .9))
    box(ax, 8.8, 3.75, 3.1, 2.1 if ax is axs[0] else 2.6, out)
    top = 5.85 if ax is axs[0] else 6.35
    arr(ax, (7.4, 7.2), (9.3, top)); arr(ax, (7.4, 2.6), (9.3, 3.75))
    ax.text(5.85, 4.9, mid, ha='center', va='center', fontsize=6.2, color=INK2)
axs[0].text(1.55, 4.9, 'disturbance $u$\ncancels only when\nboth work', ha='center', va='center', fontsize=6.2, color=INK2)
axs[1].text(1.55, 4.9, 'same gauges', ha='center', va='center', fontsize=6.2, color=INK2)

# (c) network size
ax = axs[2]; grid(ax); LO = 1e-5
g = defaultdict(list)
for d in nets:
    if d['d'] == 1:
        g[d['kind'], d['params']].append(max(d['total'], LO))
for k, c, n in (('sensor', VOTE, 'votes on $y$'), ('lifted', JOINT, 'votes on $(y,u)$')):
    P = sorted(p for kk, p in g if kk == k)
    ax.plot(P, [np.median(g[k, p]) for p in P], color=c, lw=1.6, zorder=2, label=n)
    for p in P:
        ax.scatter([p] * len(g[k, p]), g[k, p], s=15, color=c, edgecolor='white', lw=.6, zorder=3)
ax.axhline(F1, color=INK2, lw=1, ls=(0, (5, 3)), zorder=1)
ax.text(.985, F1 * 1.5, f'smallest possible: {F1:.3f}', transform=ax.get_yaxis_transform(), ha='right', va='bottom', fontsize=6.2, color=INK2)
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_ylim(LO * .6, 12); ax.set_yticks([1e-4, 1e-2, 1]); ax.minorticks_off()
ax.set_xticks([100, 1000, 10000]); ax.set_xticklabels(['100', '1,000', '10,000']); ax.set_xlabel('weights in the network'); ax.set_ylabel('excess loss, 4 patterns (nats)')
ax.legend(loc='lower left', handlelength=1.6, borderaxespad=.2)

# (d) strength of the disturbance
ax = axs[3]; grid(ax)
if exact:
    x = [e['d'] for e in exact]
    ax.plot(x, [e['floor_exact'] for e in exact], color=INK2, lw=1, ls=(0, (5, 3)), label='smallest possible for votes on $y$', zorder=2)
    ax.plot(x, [e['floor_simple'] for e in exact], color='#a8a8a8', lw=1.2, label='bound of Theorem 1', zorder=2)
for k, c, n in (('sensor', VOTE, 'votes on $y$, trained'), ('lifted', JOINT, 'votes on $(y,u)$, trained')):
    q = defaultdict(list)
    for d in nets:
        if d['kind'] == k and d['width'] == 64:
            q[d['d']].append(d['total'])
    ax.scatter(sorted(q), [np.median(q[t]) for t in sorted(q)], s=20, color=c, edgecolor='white', lw=.6, zorder=3, label=n)
ax.set_xlabel('strength $d$ of the shared disturbance'); ax.set_ylabel('excess loss, 4 patterns (nats)'); ax.set_xlim(-.05, 2.1); ax.set_ylim(-.04, 2.05); ax.set_yticks([0, .5, 1, 1.5])
ax.legend(loc='upper left', handlelength=1.8, borderaxespad=.1, fontsize=6, frameon=True, facecolor='white', edgecolor='none', framealpha=1, borderpad=.2)
for a, l, y in zip(axs, 'abcd', (.06, .06, -.235, -.235)):
    panel(a, l, y)
save(fig, 'fig_floor')
S = [d for d in nets if d['kind'] == 'sensor' and d['d'] == 1]; L = [d for d in nets if d['kind'] == 'lifted' and d['d'] == 1]
print('exact at 1:', F1, 'sensor', min(d['total'] for d in S), max(d['total'] for d in S), 'lifted min', min(d['total'] for d in L), 'params sensor', min(d['params'] for d in S), max(d['params'] for d in S), 'lifted', min(d['params'] for d in L), max(d['params'] for d in L), 'runs', len(nets), 'exact', len(exact))
