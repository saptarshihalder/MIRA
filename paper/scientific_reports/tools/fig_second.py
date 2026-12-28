"""Figure 4: the second test. (a) CRPS relative to two matched transformers against the number of lost sensors; (b), (c) the same on every network.

    python tools/fig_second.py [folder with the files of score_second.py] [name of the figure]
"""
import sys
from pathlib import Path
import numpy as np
from style import *

EP = Path(__file__).resolve().parents[3] / 'experiments' / 'evidence_pool'; sys.path.insert(0, str(EP))
from analyze_second import LOST, MET, ratio, read                          # noqa: E402

F = Path(sys.argv[1]) if len(sys.argv) > 1 else EP / 'results' / 'second'; NAME = sys.argv[2] if len(sys.argv) > 2 else 'fig_second'
NET = [('usgs_ny', 'River flow, New York'), ('usgs_wa', 'River flow, Washington'), ('usgs_q', 'River flow, Pennsylvania'), ('dwd_p', 'Air pressure'), ('dwd_t2m', 'Air temperature'), ('aurn_pm25', 'PM$_{2.5}$'), ('aurn_no2', 'NO$_2$')]
have = {n: next((x for x in (f'{n}_f', n) if (F / f'{x}.npz').exists()), None) for n, _ in NET}; NET = [(have[n], t) for n, t in NET if have[n]]
S, G, N, _ = read(F, [n for n, _ in NET]); c = lambda s, k: S[s][:, LOST.index(k), 0]; R = lambda a, b, k, w=slice(None): ratio(c(a, k)[w], c(b, k)[w], G[w])
fig = plt.figure(figsize=(W * MM, 66 * MM)); axs = [fig.add_axes(r) for r in ([.1, .26, .275, .6], [.588, .26, .18, .6], [.806, .26, .18, .6])]
SHOW_TABPFN = False                       # the comparison with TabPFN-3.5 without the time is in the Supplementary Information
DASH = (0, (4, 2)); dot = dict(marker='o', ms=4.6, mec='white', mew=.7); ring = dict(marker='o', ms=4.4, mfc='white', mew=1.1)

ax = axs[0]; grid(ax); x = np.array(LOST); ax.axhline(1, color=FREE, lw=1.6, zorder=2)
L = [('upt', 'pair', JOINT, dict(lw=1.6, **dot), 'UPT'), ('upt_never', 'pair_s1', JOINT, dict(lw=1.1, ls=DASH, **ring), 'UPT, never saw a failure'), ('free_never', 'pair_s1', FREE, dict(lw=1.1, ls=DASH, **ring), 'matched, never saw a failure')] + ([('tabpfn', 'pair', TAB, dict(lw=1.6, **dot), 'TabPFN-3.5')] if 'tabpfn' in S and SHOW_TABPFN else [])
top = 1.
for a, b, col, st, _ in L:
    ks = [k for k in LOST if np.isfinite(c(a, k)).any()]; v = [R(a, b, k) for k in ks]; top = max(top, max(q['hi'] for q in v)); ax.fill_between(ks, [q['lo'] for q in v], [q['hi'] for q in v], color=col, alpha=.13, lw=0, zorder=1); ax.plot(ks, [q['ratio'] for q in v], color=col, zorder=3, **st)
high = .9 * (top * 1.02 / .9) ** (1 / (.93 - .083 * (len(L) + 1)))                # room for the legend above the highest point
ax.set_yscale('log'); ax.set_ylim(.9, high); t = [v for v in (.9, 1, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.8, 2) if v <= top * 1.04]; ax.set_yticks(t); ax.set_yticklabels([f'{v:g}' for v in t]); ax.minorticks_off(); ax.set_xticks(LOST); ax.set_xlim(-.4, 9.4)
ax.set_xlabel('lost sensors (of 11)'); ax.set_ylabel('CRPS relative to two\nmatched transformers')
h = [plt.Line2D([], [], color=col, **st) for _, _, col, st, _ in L] + [plt.Line2D([], [], color=FREE, lw=1.6)]
ax.legend(h, [q[-1] for q in L] + ['two matched transformers'], loc='upper left', bbox_to_anchor=(.02, .985), fontsize=6.2, handlelength=2.2, borderaxespad=0, labelspacing=.35, frameon=True, facecolor='white', edgecolor='none', framealpha=1, borderpad=.25)

y = np.r_[np.arange(len(NET)), len(NET) + .75]


def row(ax, v, yy, big, fill):
    ax.plot([v['lo'], v['hi']], [yy, yy], color=JOINT, lw=1.6 if big else 1.1, zorder=3, solid_capstyle='butt'); ax.plot(v['ratio'], yy, 'D' if big else 'o', ms=5 if big else 4.2, color=JOINT if fill else 'white', mec='white' if fill else JOINT, mew=.7 if fill else 1.1, zorder=4)


lim = []
for ax, (a, b), t in zip(axs[1:], (('upt', 'pair'), ('upt_never', 'pair_s1')), ('UPT', 'UPT, never\nsaw a failure')):
    for k, fill, o in ((0, True, -.17), (9, False, .17)):
        for i, (n, _) in enumerate(NET):
            v = R(a, b, k, N == n); lim += [v['lo'], v['hi']]; row(ax, v, y[i] + o, False, fill)
        row(ax, R(a, b, k), y[-1] + 1.5 * o, True, fill)
    ax.axvline(1, color=FREE, lw=1.4, zorder=2); ax.set_title(t, pad=4); ax.set_xlabel('CRPS relative to two\nmatched transformers')
for ax in axs[1:]:
    ax.set_xscale('log'); ax.set_xlim(min(lim) * .985, max(lim) * 1.015); t = [v for v in (.7, .8, .9, 1, 1.1, 1.2, 1.3) if min(lim) * .985 <= v <= max(lim) * 1.015]; ax.set_xticks(t); ax.set_xticklabels([f'{v:g}' for v in t]); ax.minorticks_off()
    ax.set_ylim(len(NET) + 1.4, -.6); ax.set_yticks(y); ax.set_yticklabels([]); ax.tick_params(axis='y', length=0); ax.grid(True, axis='x', color=GRID, lw=.5, zorder=0); ax.set_axisbelow(True); ax.spines['left'].set_visible(False); ax.axhline(len(NET) - .15, color='#c9c9c9', lw=.6)
axs[1].set_yticklabels([t for _, t in NET] + ['Mean'], fontsize=6.5, color=INK)
h = [plt.Line2D([], [], color=JOINT, marker='o', ms=4.2, mfc=JOINT if f else 'white', mec='white' if f else JOINT, mew=.7 if f else 1.1, lw=1.1) for f in (True, False)]
fig.legend(h, ['all sensors work', 'nine lost'], loc='upper left', bbox_to_anchor=(.433, .985), ncol=1, fontsize=6.3, handlelength=1.6, labelspacing=.3, borderaxespad=0)
for ax, l, d in zip(axs, 'abc', (-.33, -.33, -.33)):
    panel(ax, l, d)
save(fig, NAME)
