"""Figure 5: conditions closer to operation, on development windows. (a) UPT relative to the matched transformer when sensors fail in groups; (b) both when all
queries come after the calibration, before and after further training; (c) share of the targets inside the central 90% interval.

    python tools/fig_operation.py [folder with outages.json and later.json] [name of the figure]
"""
import json, sys
from pathlib import Path
import numpy as np
from style import *

F = Path(sys.argv[1]) if len(sys.argv) > 1 else RES; NAME = sys.argv[2] if len(sys.argv) > 2 else 'fig_operation'; LOST = (0, 3, 6, 9)
O = {k: v['rows'] for k, v in json.loads((F / 'outages.json').read_text()).items()}; Z = json.loads((F / 'later.json').read_text())
fig = plt.figure(figsize=(W * MM, 66 * MM)); axs = [fig.add_axes(r) for r in ([.108, .3, .262, .66], [.478, .3, .198, .66], [.806, .3, .18, .66])]
DASH, DOTS = (0, (2.3, 1.3)), (0, (1, 1.4)); full = dict(marker='o', ms=4.6, mec='white', mew=.7); ring = dict(marker='o', ms=4.4, mfc='white', mew=1.1); square = ring | dict(marker='s', ms=3.9); LL = dict(fontsize=6.2, handlelength=2.2, borderaxespad=0, labelspacing=.35)

ax = axs[0]; grid(ax); ax.axhline(1, color=FREE, lw=1.6, zorder=2); low = 1.
for kind, ls, st, o in (('random', DOTS, ring, -.28), ('best', DASH, square, 0), ('block', '-', full, .28)):
    v = [O[kind]['upt_s1'][str(k)] for k in LOST]; x = np.array(LOST) + o; low = min(low, min(q['lo'] for q in v))
    ax.vlines(x, [q['lo'] for q in v], [q['hi'] for q in v], color=JOINT, lw=.8, zorder=2); ax.plot(x, [q['ratio'] for q in v], color=JOINT, lw=1.3, ls=ls, zorder=3, **st)
bot = low - .012; top = 1 + .5 * (1 - bot); ax.set_ylim(bot, top); ax.set_yticks([t for t in (.85, .9, .95, 1) if t >= bot]); ax.set_xticks(LOST); ax.set_xlim(-.7, 9.7); ax.set_xlabel('lost sensors (of 11)'); ax.set_ylabel('CRPS relative to the\nmatched transformer')
h = [plt.Line2D([], [], color=FREE, lw=1.6)] + [plt.Line2D([], [], color=JOINT, lw=1.3, ls=ls, **st) for ls, st in ((DOTS, ring), (DASH, square), ('-', full))]
ax.legend(h, ['matched transformer', 'UPT, random failures', 'UPT, most informative first', 'UPT, similar sensors'], loc='upper left', bbox_to_anchor=(.02, 1.), **(LL | dict(handlelength=3.)))

ax = axs[1]; grid(ax); T = ('random', 'later', 'trained'); X = np.arange(3); far = 0
for s, col, o in (('free', FREE, -.13), ('upt', JOINT, .13)):
    for k, st in ((0, full), (9, ring)):
        v = [Z[f'{t} / matched random, units of the target'][f"{s}_{'l1' if t == 'trained' else 's1'}"][str(k)] for t in T]; x = X + o * (1 if k == 0 else 2.1); far = max(far, max(q['hi'] for q in v))
        ax.vlines(x, [q['lo'] for q in v], [q['hi'] for q in v], color=col, lw=.8, zorder=2); ax.plot(x, [q['ratio'] for q in v], color=col, ls='none', zorder=3, **st)
ax.set_yscale('log'); ax.set_ylim(.85, far * 1.9); t = [v for v in (1, 1.5, 2, 3, 4, 5) if v < far * 1.1]; ax.set_yticks(t); ax.set_yticklabels([f'{v:g}' for v in t]); ax.minorticks_off(); ax.set_xticks(X); ax.set_xticklabels(['random\ndivision', 'later\nqueries', 'trained\nfurther']); ax.set_xlim(-.5, 2.5); ax.tick_params(axis='x', length=0)
ax.set_ylabel('CRPS (matched transformer,\nrandom division = 1)'); h = [plt.Line2D([], [], ls='none', color=c, **st) for c, st in ((FREE, full), (JOINT, full), (INK2, full), (INK2, ring))]
ax.legend(h, ['matched', 'UPT', 'all work', 'nine lost'], loc='upper left', bbox_to_anchor=(.02, 1.), ncol=2, columnspacing=.8, handletextpad=.1, **(LL | dict(handlelength=1.4)))

ax = axs[2]; NET = [('usgs_ny', 'New York'), ('usgs_wa', 'Washington'), ('dwd_p', 'Air pressure'), ('aurn_pm25', 'PM$_{2.5}$')]; ax.plot([90, 90], [-.55, 3.6], color='#9a9a9a', lw=1, zorder=1); left = 100
for i, (n, _) in enumerate(NET):
    for s, col, o in (('free', FREE, -.17), ('upt', JOINT, .17)):
        c = {t: 100 * np.mean(Z['networks'][n][t][f"{s}_{'l1' if t == 'trained' else 's1'}"]['cov']) for t in T}; left = min(left, *c.values())
        ax.plot([c['later'], c['trained']], [i + o] * 2, color=col, lw=1.1, zorder=2); ax.plot(c['later'], i + o, color=col, zorder=3, **ring); ax.plot(c['trained'], i + o, color=col, zorder=4, **full); ax.plot([c['random']] * 2, [i + o - .13, i + o + .13], color=col, lw=1.4, zorder=5, solid_capstyle='butt')
ax.set_ylim(3.6, -1.9); ax.set_xlim(left - 4, 101); ax.set_yticks(range(4)); ax.set_yticklabels([t for _, t in NET], color=INK); ax.tick_params(axis='y', length=0); ax.spines['left'].set_visible(False); ax.vlines([60, 70, 80, 100], -.55, 3.6, color=GRID, lw=.5, zorder=0); ax.set_xticks([60, 70, 80, 90, 100]); ax.set_xlabel('targets inside the\n90% interval (%)')
h = [plt.Line2D([], [], ls='none', color=INK2, **ring), plt.Line2D([], [], ls='none', color=INK2, **full), plt.Line2D([], [], ls='none', color=INK2, marker='|', ms=6, mew=1.4)]
ax.legend(h, ['later queries', 'after further training', 'random division'], loc='upper left', bbox_to_anchor=(-.1, 1.), handletextpad=.3, **(LL | dict(handlelength=1.2)))
for ax, l in zip(axs, 'abc'):
    panel(ax, l, -.345)
save(fig, NAME)
