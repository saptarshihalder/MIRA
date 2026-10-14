"""Figure 5: failures that training never showed, and the cost of failures forecast from the written density."""
import json, sys
from pathlib import Path
import numpy as np
from style import *
from matplotlib.colors import LinearSegmentedColormap

R = Path(sys.argv[1]) if len(sys.argv) > 1 else RES; X = json.load(open(R / 'extra.json')); C = X['curve']; T = X['atlas']
fig = plt.figure(figsize=(W * MM, 62 * MM))
axs = [fig.add_axes(r) for r in ([.075, .275, .25, .66], [.415, .275, .235, .66], [.725, .275, .211, .456])]

# (a) trained with at most one lost sensor, tested with 0..10
ax = axs[0]; grid(ax); k = np.arange(11)
ax.axvspan(-.4, 1.5, color=LIGHT, zorder=0, lw=0)
for m, c in (('plain', FREE), ('joint', JOINT)):
    ax.plot(k, C[f'{m}_any|bin'], color=c, lw=1.1, ls=(0, (4, 2)), zorder=2)
    ax.plot(k, C[f'{m}_one|bin'], color=c, lw=1.6, marker='o', ms=4, mec='white', mew=.7, zorder=3)
top = max(C['plain_one|bin']) ; lo = min(C['joint_any|bin']); ax.set_ylim(lo - .06 * (top - lo), top + .12 * (top - lo))
ax.text(-.3, ax.get_ylim()[1], 'seen in\ntraining', fontsize=5.8, color=INK2, ha='left', va='top')
ax.set_xlim(-.4, 10.4); ax.set_xticks(range(0, 11, 2)); ax.set_xlabel('lost sensors (of 11)'); ax.set_ylabel('log loss (nats)')
h = [plt.Line2D([], [], color=c, lw=1.6, marker='o', ms=4, mec='white', mew=.7) for c in (JOINT, FREE)] + [plt.Line2D([], [], color=INK2, lw=1.1, ls=(0, (4, 2)))]
ax.legend(h, ['UPT', 'matched transformer', 'trained with up to eight lost'], loc='lower right', bbox_to_anchor=(1.03, .02), fontsize=5.8, handlelength=1.8, borderaxespad=0, labelspacing=.3, frameon=True, facecolor='white', edgecolor='none', framealpha=1, borderpad=.2)

# (b) forecast against realized cost, all patterns of all windows in twelve equal groups
ax = axs[1]; b = np.array(T['bins']); m = 1.08 * b.max(); lo = min(0, 1.15 * b.min())
ax.grid(True, color=GRID, lw=.5, zorder=0); ax.set_axisbelow(True)
ax.plot([lo, m], [lo, m], color=INK2, lw=.9, ls=(0, (5, 3)), zorder=2); ax.plot(b[:, 0], b[:, 1], 'o', ms=5, color=JOINT, mec='white', mew=.7, zorder=3)
ax.set_xlim(lo, m); ax.set_ylim(lo, m); ax.set_xlabel('forecast cost of a failure (nats)'); ax.set_ylabel('realized cost (nats)')

# (c) one window: the cost of losing any two sensors
z = np.load(next((R / 'atlas').glob('atlas__real_dwd_p_f*.npz'))); w = 0; f, r = z['pred'][w] - z['pred'][w][-1], z['real'][w] - z['real'][w][-1]
idx = lambda *s: 2 ** 11 - 1 - sum(1 << i for i in set(s)); o = np.argsort([-f[idx(i)] for i in range(11)]); M = np.zeros((11, 11))
for a, i in enumerate(o):
    for c, j in enumerate(o):
        M[a, c] = f[idx(i, j)] if c > a else (r[idx(i, j)] if c < a else np.nan)
ax = axs[2]; cm = LinearSegmentedColormap.from_list('b', ['#eef5fd', '#a9ccf3', '#257de0', '#0f3f78']); cm.set_bad('white')
im = ax.imshow(np.ma.masked_invalid(M), cmap=cm, vmin=0, vmax=np.nanmax(M), interpolation='nearest', aspect='auto'); ax.set_xticks([]); ax.set_yticks([])
for s in ax.spines.values():
    s.set_visible(True); s.set_color('#9a9a9a'); s.set_linewidth(.6)
ax.set_xlabel('sensor'); ax.set_ylabel('sensor')
ax.text(1, 1.03, 'above diagonal: forecast', transform=ax.transAxes, fontsize=5.8, color=INK2, ha='right', va='bottom')
cb = fig.colorbar(im, cax=fig.add_axes([.725, .87, .211, .028]), orientation='horizontal'); cb.outline.set_visible(False); cb.ax.tick_params(length=0, labelsize=5.8, pad=1.5); cb.ax.xaxis.set_ticks_position('top')
fig.text(.8305, .985, 'cost of losing two sensors (nats)', fontsize=6.3, ha='center', va='top')
for ax, l, y in zip(axs, 'abc', (-.3, -.3, -.434)):
    panel(ax, l, y)
save(fig, 'fig_failures')
