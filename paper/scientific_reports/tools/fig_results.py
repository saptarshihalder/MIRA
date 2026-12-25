"""Supplementary Figure S1: seven sensor networks of the first test, 2026 test windows. CRPS relative to TabPFN-3.5 (0 and 6 sensors lost) and what UPT-G adds to it."""
import json, sys
import numpy as np
from style import *

A = json.load(open(sys.argv[1] if len(sys.argv) > 1 else RES / 'analysis.json')); name = 'fig_results'
NET = [('usgs_ny_f', 'River flow, New York'), ('usgs_wa_f', 'River flow, Washington'), ('usgs_q_f', 'River flow, Pennsylvania'), ('dwd_p_f', 'Air pressure'), ('dwd_t2m_f', 'Air temperature'), ('aurn_pm25_f', 'PM$_{2.5}$'), ('aurn_no2_f', 'NO$_2$')]
pn, sec = A['per_network'], A['secondary']; y = np.r_[np.arange(7), 7.75]
fig = plt.figure(figsize=(W * MM, 66 * MM))
axs = [fig.add_axes(r) for r in ([.215, .26, .235, .565], [.475, .26, .235, .565], [.765, .26, .215, .565])]


def row(ax, v, yy, c, big, k=('ratio', 'lo', 'hi'), fill=True):
    ax.plot([v[k[1]], v[k[2]]], [yy, yy], color=c, lw=1.6 if big else 1.1, zorder=3, solid_capstyle='butt')
    ax.plot(v[k[0]], yy, 'D' if big else 'o', ms=5 if big else 4.2, color=c if fill else 'white', mec='white' if fill else c, mew=.7 if fill else 1.1, zorder=4)


for ax, e, t in zip(axs[:2], (0, 6), ('all sensors work', 'six sensors lost')):
    for m, c, o in (('upt', JOINT, -.17), ('plain', FREE, .17)):
        for i, (n, _) in enumerate(NET):
            row(ax, pn[f'crps {m}|{n}|{e}'], y[i] + o, c, False)
        row(ax, sec[f'crps {m}|tabpfn35|{e}'], y[7] + 1.5 * o, c, True)
    ax.axvline(1, color=TAB, lw=1.4, zorder=2); ax.set_xscale('log'); ax.set_xlim(.57, 1.16); ax.set_xticks([.6, .7, .8, .9, 1, 1.1]); ax.set_xticklabels(['0.6', '', '0.8', '', '1', '']); ax.minorticks_off()
    ax.set_title(t, pad=4); ax.set_xlabel('CRPS relative to TabPFN-3.5')
ax = axs[2]
for e, fill, o in ((0, True, -.17), (6, False, .17)):
    for i, (n, _) in enumerate(NET):
        row(ax, pn[f'bin upt+tabpfn35|{n}|{e}'], y[i] + o, JOINT, False, ('gain', 'lo', 'hi'), fill)
    row(ax, sec[f'bin upt+tabpfn35|tabpfn35|{e}'], y[7] + 1.5 * o, JOINT, True, ('gain', 'lo', 'hi'), fill)
ax.axvline(0, color=TAB, lw=1.4, zorder=2); ax.set_title('UPT-G added to TabPFN-3.5', pad=4); ax.set_xlabel('gain in log loss (nats)')
for ax in axs:
    ax.set_ylim(8.4, -.6); ax.set_yticks(y); ax.set_yticklabels([]); ax.tick_params(axis='y', length=0); ax.grid(True, axis='x', color=GRID, lw=.5, zorder=0); ax.set_axisbelow(True); ax.spines['left'].set_visible(False); ax.axhline(6.85, color='#c9c9c9', lw=.6)
axs[0].set_yticklabels([t for _, t in NET] + ['Mean'], fontsize=6.5, color=INK)
h = [plt.Line2D([], [], color=c, marker='o', ms=4.2, mec='white', lw=1.1) for c in (JOINT, FREE)] + [plt.Line2D([], [], color=TAB, lw=1.4)]
fig.legend(h, ['UPT-G', 'matched transformer', 'TabPFN-3.5'], loc='upper left', bbox_to_anchor=(.2, .985), ncol=3, fontsize=6.3, handlelength=1.6, columnspacing=1.2, borderaxespad=0)
h = [plt.Line2D([], [], color=JOINT, marker='o', ms=4.2, mfc=JOINT if f else 'white', mec='white' if f else JOINT, mew=.7 if f else 1.1, lw=1.1) for f in (True, False)]
fig.legend(h, ['all work', 'six lost'], loc='upper right', bbox_to_anchor=(.985, .985), ncol=2, fontsize=6.3, handlelength=1.6, columnspacing=1.2, borderaxespad=0)
for ax, l in zip(axs, 'abc'):
    panel(ax, l, -.27)
save(fig, name)
