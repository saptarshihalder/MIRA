"""Figure 2: Theorems 2 and 3 on a law whose 256 conditionals are known."""
import json
from collections import defaultdict
import numpy as np
from style import *

D = [json.loads(l) for l in open(RES / 'theory' / 'patterns.jsonl')]
g = defaultdict(dict)
for d in D:
    g[d['model'], d['train'], d['seed']][d['step']] = d
LO = 1e-4
clip = lambda v: np.maximum(np.asarray(v, float), LO)
xpos = lambda s: 8. if s == 0 else float(s)

fig = plt.figure(figsize=(W * MM, 64 * MM))
axs = [fig.add_axes(r) for r in ([.085, .285, .235, .64], [.405, .285, .235, .64], [.755, .285, .235, .64])]

# (a) one training run of the joint density: all 256 patterns, J and the sum B of Theorem 3
ax = axs[0]; grid(ax)
r = g['joint', 'one+', 0]; S = sorted(r); x = [xpos(s) for s in S]
rng = np.random.default_rng(0)
for s in S:
    e = clip(r[s]['excess']); ax.scatter(xpos(s) * np.exp(rng.uniform(-.16, .16, len(e))), e, s=1.6, color=JOINT, alpha=.45, lw=0, zorder=2)
ax.plot(x, [r[s]['theorem3']['bound'] for s in S], color=INK2, lw=1.2, ls=(0, (5, 3)), zorder=3)
ax.plot(x, [r[s]['J'] for s in S], color=INK, lw=1.4, zorder=3)
h = [plt.Line2D([], [], color=INK2, lw=1.2, ls=(0, (5, 3))), plt.Line2D([], [], color=INK, lw=1.4), plt.Line2D([], [], color=JOINT, marker='o', ms=2.2, lw=0)]
ax.legend(h, ['$B$, ten numbers', '$J$', 'one pattern'], loc='lower left', fontsize=5.8, handlelength=1.8, borderaxespad=.3, labelspacing=.25)
ax.set_ylabel('excess error (nats)')

# (b) seen against unseen patterns during training
ax = axs[1]; grid(ax)
for m, t, c in (('plain', 'one', FREE), ('joint', 'one+', JOINT)):
    for seen, ls in ((True, (0, (1.2, 1.6))), (False, '-')):
        Y = []
        for (mm, tt, s), r in g.items():
            if (mm, tt) == (m, t) and max(r) == 6000:
                Y.append([clip([np.mean([e for e, k in zip(r[q]['excess'], r[q]['alive']) if (k >= 7) == seen])])[0] for q in sorted(r)])
        ax.plot(x, np.exp(np.mean(np.log(Y), 0)), color=c, ls=ls, lw=1.6, zorder=3)
h = [plt.Line2D([], [], color=c, lw=1.6) for c in (FREE, JOINT)] + [plt.Line2D([], [], color=INK2, lw=1.3, ls=l) for l in ('-', (0, (1.2, 1.6)))]
ax.legend(h, ['mask-aware network', 'joint density', '247 unseen patterns', '9 training patterns'], loc='upper right', fontsize=5.8, handlelength=1.8, borderaxespad=0, labelspacing=.25, bbox_to_anchor=(1.03, 1.0), frameon=True, facecolor='white', edgecolor='none', framealpha=1, borderpad=.2)

# (c) end of training, by number of lost sensors; the reader that saw complete rows only answers with imagined readings (imagined.py)
ax = axs[2]; grid(ax); I = [json.loads(l) for l in open(RES / 'theory' / 'imagined.jsonl')]
RUN = {k: [r[6000] for (mm, tt, s), r in g.items() if (mm, tt) == k and max(r) == 6000] for k in (('plain', 'one'), ('joint', 'one+'))}
for D_, c, st in ((RUN['plain', 'one'], FREE, dict(ls='-', lw=1.6, marker='o', ms=4, mec='white', mew=.7)), (I, FREE, dict(ls=(0, (4, 2)), lw=1.1, marker='o', ms=3.8, mfc='white', mew=1.)), (RUN['joint', 'one+'], JOINT, dict(ls='-', lw=1.6, marker='o', ms=4, mec='white', mew=.7))):
    Y = []
    for d in D_:
        e, k = np.array(d['excess']), np.array(d['alive']); Y.append([e[k == 8 - i].mean() for i in range(9)])
    Y = np.array(Y); ax.plot(range(9), clip(Y.mean(0)), color=c, zorder=3, **st)
    for y in Y:
        ax.plot(range(9), clip(y), color=c, lw=.6, alpha=.5, zorder=2)
ax.axvspan(-.4, 1.5, ymax=.735, color=LIGHT, zorder=0, lw=0); ax.set_yscale('log'); ax.minorticks_off(); ax.set_ylim(LO * .7, 200); ax.set_yticks([1e-4, 1e-2, 1, 100]); ax.set_xlim(-.4, 8.4); ax.set_xticks(range(0, 9, 2)); ax.set_xlabel('failed sensors (of 8)'); ax.set_ylabel('mean excess error (nats)')
h = [plt.Line2D([], [], color=FREE, lw=1.6, marker='o', ms=4, mec='white', mew=.7), plt.Line2D([], [], color=FREE, lw=1.1, ls=(0, (4, 2)), marker='o', ms=3.8, mfc='white', mew=1.), plt.Line2D([], [], color=JOINT, lw=1.6, marker='o', ms=4, mec='white', mew=.7)]
ax.legend(h, ['mask-aware network', 'predictor network, never saw a failure,\nwith imputed readings', 'joint density'], loc='upper right', fontsize=5.8, handlelength=2.2, borderaxespad=0, labelspacing=.3, bbox_to_anchor=(1.03, 1.0), frameon=True, facecolor='white', edgecolor='none', framealpha=1, borderpad=.2)

for ax in axs[:2]:
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_ylim(LO * .7, 200); ax.set_xticks([8, 60, 600, 6000]); ax.set_xticklabels(['0', '60', '600', '6,000']); ax.set_xlabel('training step'); ax.minorticks_off()
    ax.set_yticks([1e-4, 1e-2, 1, 100])
for ax, l in zip(axs, 'abc'):
    panel(ax, l, -.3)
save(fig, 'fig_patterns')
fin = {(m, t): [v[6000] for (mm, tt, s), v in sorted(g.items()) if (mm, tt) == (m, t) and 6000 in v] for m, t in {(k[0], k[1]) for k in g}}
for k, v in fin.items():
    print(k, len(v), 'max', [round(max(d['excess']), 4) for d in v], 'lost4', [round(np.mean([e for e, a in zip(d['excess'], d['alive']) if a == 4]), 4) for d in v], 'seen', [round(np.mean([e for e, a in zip(d['excess'], d['alive']) if a >= 7]), 4) for d in v])
ratio = [d['theorem3']['J'] / d['theorem3']['bound'] for d in D if d['theorem3']]
print('all J <= B', all(r <= 1 for r in ratio), 'B / J from', 1 / max(ratio), 'to', 1 / min(ratio), 'all patterns <= J + 0.01', all(max(d['excess']) <= d['J'] + .01 for d in D if d['J']))
