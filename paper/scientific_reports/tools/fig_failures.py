"""Supplementary Figure S2: failures that training never showed, where the protection comes from, and the cost of failures forecast from the written density.

    python tools/fig_failures.py [folder with extra.json and complete_one.json]
"""
import json, sys
from pathlib import Path
import numpy as np
from style import *

R = Path(sys.argv[1]) if len(sys.argv) > 1 else RES; X = json.load(open(R / 'extra.json')); C = X['curve']; T = X['atlas']; Q = json.load(open(R / 'complete_one.json'))
fig = plt.figure(figsize=(W * MM, 116 * MM))
axs = [fig.add_axes(r) for r in ([.085, .632, .38, .345], [.595, .632, .38, .345], [.085, .125, .38, .345], [.595, .125, .38, .345])]
DASH = (0, (4, 2)); dot = dict(marker='o', ms=4.6, mec='white', mew=.7); ring = dict(marker='o', ms=4.4, mfc='white', mew=1.1)
box = dict(fontsize=6.2, handlelength=2.2, borderaxespad=0, labelspacing=.35, frameon=True, facecolor='white', edgecolor='none', framealpha=1, borderpad=.25)


def lost_axis(ax):
    grid(ax); ax.axvspan(-.4, 1.5, color=LIGHT, zorder=0, lw=0); ax.set_xlim(-.4, 10.4); ax.set_xticks(range(0, 11, 2)); ax.set_xlabel('lost sensors (of 11)')
    ax.text(-.25, .97, 'seen in\ntraining', transform=ax.get_xaxis_transform(), fontsize=6, color=INK2, ha='left', va='top')


# (a) test windows: trained with at most one lost sensor (solid) or with up to eight (dashed), tested with 0 to 10
ax = axs[0]; lost_axis(ax); k = np.arange(11)
for m, c in (('plain', FREE), ('joint', JOINT)):
    ax.plot(k, C[f'{m}_any|bin'], color=c, lw=1.1, ls=DASH, zorder=2)
    ax.plot(k, C[f'{m}_one|bin'], color=c, lw=1.6, zorder=3, **dot)
v = np.concatenate([C[f'{m}_{t}|bin'] for m in ('plain', 'joint') for t in ('one', 'any')]); ax.set_ylim(v.min() - .06 * np.ptp(v), v.max() + .1 * np.ptp(v)); ax.set_ylabel('log loss (nats)')
h = [plt.Line2D([], [], color=c, lw=1.6, **dot) for c in (JOINT, FREE)] + [plt.Line2D([], [], color=INK2, lw=1.1, ls=DASH)]
ax.legend(h, ['UPT-G', 'matched transformer', 'trained with up to eight lost'], loc='upper left', bbox_to_anchor=(.2, .985), **box)

# (b) development windows: CRPS relative to the matched transformer, all networks trained with at most one lost sensor
ax = axs[1]; lost_axis(ax); k = np.array(Q['lost']); g = lambda m, x: np.array([Q[f'{m}/plain|{i}']['crps'][x] for i in k])
ax.axhline(1, color=FREE, lw=1.6, zorder=2)
for m, c, st in (('nolik', JOINT, dict(ls=DASH, lw=1.1, **ring)), ('upt', JOINT, dict(lw=1.6, **dot)), ('completed', FREE, dict(ls=DASH, lw=1.1, **ring))):
    ax.fill_between(k, g(m, 'lo'), g(m, 'hi'), color=c, alpha=.13, lw=0, zorder=1); ax.plot(k, g(m, 'ratio'), color=c, zorder=3, **st)
ax.set_ylim(.72, 1.2); ax.set_yticks([.8, .9, 1, 1.1, 1.2]); ax.set_ylabel('CRPS relative to matched transformer')
ax.text(1.9, 1.122, 'UPT-G without likelihood\nof the readings', fontsize=6.2, va='bottom'); ax.text(10.35, .988, 'matched\ntransformer', fontsize=6.2, ha='right', va='top')
h = [plt.Line2D([], [], color=JOINT, lw=1.6, **dot), plt.Line2D([], [], color=FREE, lw=1.1, ls=DASH, **ring)]
ax.legend(h, ['UPT-G', 'matched transformer\ncompleted by UPT-G'], loc='lower left', bbox_to_anchor=(.03, .03), **box)

# (c) forecast against realized cost: all patterns of all windows in twelve equal groups
ax = axs[2]; b = np.array(T['bins']); m = 1.08 * b.max(); lo = min(-.02, 1.15 * b.min())
ax.grid(True, color=GRID, lw=.5, zorder=0); ax.set_axisbelow(True)
ax.plot([lo, m], [lo, m], color=INK2, lw=.9, ls=(0, (5, 3)), zorder=2); ax.plot(b[:, 0], b[:, 1], 'o', ms=5, color=JOINT, mec='white', mew=.7, zorder=3)
ax.text(.6 * m, .66 * m, 'equal', fontsize=6.2, color=INK2, ha='right', va='bottom'); ax.set_xlim(lo, m); ax.set_ylim(lo, m); ax.set_xlabel('forecast cost of a failure (nats)'); ax.set_ylabel('realized cost (nats)')

# (d) ranking of the patterns that lose the same number of sensors: forecast without a query, and a trial on 24 queries
ax = axs[3]; grid(ax); ks = [k for k in T['half_by_lost'] if k != 'all']; x = np.array([int(k) for k in ks])
for q, c, o, st in (('trial_by_lost', INK2, .07, dict(marker='s', ms=4.2, mec='white', mew=.7)), ('half_by_lost', JOINT, -.07, dot)):
    v = np.array([T[q][k] for k in ks]); ax.vlines(x + o, v[:, 1], v[:, 2], color=c, lw=1.1, zorder=3); ax.plot(x + o, v[:, 0], color=c, lw=1.6, zorder=3, **st)
ax.set_xlim(.4, 8.6); ax.set_ylim(0, .75); ax.set_xticks(range(1, 9)); ax.set_xlabel('lost sensors (of 11)'); ax.set_ylabel('rank correlation with realized cost')
h = [plt.Line2D([], [], color=INK2, lw=1.6, marker='s', ms=4.2, mec='white', mew=.7), plt.Line2D([], [], color=JOINT, lw=1.6, **dot)]
ax.legend(h, ['trial on 24 other queries', 'forecast from the density'], loc='upper left', bbox_to_anchor=(.02, .985), **box)
for ax, l in zip(axs, 'abcd'):
    panel(ax, l, -.235)
save(fig, 'fig_failures')
