"""Figure 5: the third test. (a) CRPS relative to two matched transformers that are told which readings are false, against the number of silent faults of the five kinds that the trained
rival has learned; (b) the same for six kinds that no network has seen; (c) UPT, not told, relative to the trained rival on every network, for the five kinds and (d) for the six new ones;
(e) announced failures on every network.

    python tools/fig_third.py [folder of score_third.py] [folder of unseen.py] [name of the figure]
"""
import json, sys
from pathlib import Path
import numpy as np
from style import *

EP = Path(__file__).resolve().parents[3] / 'experiments' / 'evidence_pool'; sys.path.insert(0, str(EP))
from analyze_second import ratio                                          # noqa: E402
from analyze_third import read                                            # noqa: E402

F, U = (Path(sys.argv[i]) if len(sys.argv) > i else EP / 'results' / n for i, n in ((1, 'third'), (2, 'third_unseen'))); NAME = sys.argv[3] if len(sys.argv) > 3 else 'fig_third'
NET = {'ca_flow': 'River flow, Canada', 'gb_level': 'River level, England', 'de_level': 'Waterway level, Germany', 'us_tide': 'Sea level, USA', 'gb_wind': 'Wind power, Great Britain', 'at_humid': 'Humidity, Austria', 'us_speed': 'Traffic speed, New York', 'in_pm25': 'PM$_{2.5}$, India',
       'us_ozone': 'Ozone, North America', 'se_wind': 'Wind speed, Sweden', 'us_dew': 'Dew point, US Midwest', 'us_wave': 'Wave height, USA'}


class Scores:
    def __init__(self, folder):
        self.A, self.G, self.N = read(folder, sorted({f.name.rsplit('_', 1)[0] for f in folder.glob('*_[0-9].npz')}, key=lambda n: list(NET).index(n) if n in NET else 99)); self.J = json.loads((folder / 'systems.json').read_text())

    def mean(self, kind, s, k):
        a = self.A[f'{kind}|{k}'][:, self.J[kind].index(s), 0].astype(float); return np.array([np.nanmean(r) if np.isfinite(r).any() else np.nan for r in a])

    def ratio(self, kind, a, b, k, net=None):
        w = slice(None) if net is None else self.N == net; return ratio(self.mean(kind, a, k)[w], self.mean(kind, b, k)[w], self.G[w])


A, B = Scores(F), Scores(U); names = list(dict.fromkeys(A.N)); H = 124
fig = plt.figure(figsize=(W * MM, H * MM)); box = lambda x, y, w, h: fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H]); a, b = box(14, 15, 52, 32), box(80, 15, 52, 32); c, d, e = (box(x, 71, 29, 36) for x in (37, 70.5, 104))
DASH, DOT = (0, (4, 2)), (0, (1.2, 1.6)); dot = dict(marker='o', ms=4.4, mec='white', mew=.7); ring = dict(marker='o', ms=4.2, mfc='white', mew=1.1)
L = [('upt', JOINT, dict(lw=1.7, **dot), 'UPT, not told'), ('pair_trained', FREE, dict(lw=1.1, ls=DASH, **ring), 'matched, trained on the five kinds in (a)'), ('pair_detector', FREE, dict(lw=1.1, ls=DOT, marker='s', ms=3.8, mfc='white', mew=1.1), 'matched, with a detector'), ('pair_trust', FREE, dict(lw=1.1, marker='^', ms=4.4, mec='white', mew=.6), 'matched, take all readings as true')]
for ax, S, K, t in ((a, A, (0, 1, 2, 3), 'Five kinds of faults that the trained rival knows'), (b, B, (1, 3, 5), 'Six kinds of faults that no network has seen')):
    top = 1.
    for s, col, st, _ in L:
        v = [S.ratio('silent', s, 'pair_told', k) for k in K]; top = max(top, *(q['hi'] for q in v)); ax.fill_between(K, [q['lo'] for q in v], [q['hi'] for q in v], color=col, alpha=.13, lw=0, zorder=1); ax.plot(K, [q['ratio'] for q in v], color=col, zorder=4 if s == 'upt' else 3, **st)
    ax.axhline(1, color=FREE, lw=1.6, zorder=2); ax.set_xticks(K); ax.set_xlim(K[0] - .06 * (K[-1] - K[0]), K[-1] + .06 * (K[-1] - K[0])); ax.set_title(t, fontsize=6.8, pad=4); ax.set_xlabel('faulty sensors (of 11), not announced')
    top = min(top, 4.5) * 1.02; ax.set_yscale('log'); ax.set_ylim(.965, top); ax.minorticks_off(); t = [v for v in ((1, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6) if top < 1.8 else (1, 1.2, 1.5, 2, 2.5, 3, 4)) if v <= top]; ax.set_yticks(t); ax.set_yticklabels([f'{v:g}' for v in t]); grid(ax)
a.set_ylabel('CRPS relative to two matched\ntransformers that are told')
h = [plt.Line2D([], [], color=col, **st) for _, col, st, _ in L] + [plt.Line2D([], [], color=FREE, lw=1.6)]
fig.legend(h, [x[3] for x in L] + ['matched, told'], loc='upper left', bbox_to_anchor=(.005, .998), ncol=3, fontsize=6.2, handlelength=2.3, columnspacing=1.4, labelspacing=.3, borderaxespad=0)

y = np.r_[np.arange(len(names)), len(names) + .75]
P = ((c, A, 'silent', 'pair_trained', (1, 3), 'Silent, five kinds:\nUPT / trained on faults', ('one fault', 'three faults')), (d, B, 'silent', 'pair_trained', (1, 5), 'Silent, six new kinds:\nUPT / trained on faults', ('one fault', 'five faults')), (e, A, 'announced', 'pair', (0, 9), 'Announced failures:\nUPT / matched', ('none lost', 'nine lost')))
for ax, S, kind, base, ks, t, lab in P:
    v = {(k, n): S.ratio(kind, 'upt', base, k, n) for k in ks for n in names + [None] if n is None or (S.N == n).any()}; lim = [q['ratio'] for q in v.values()] + [v[k, None][x] for k in ks for x in ('lo', 'hi')]; x0, x1 = max(min(lim) * .93, .2), max(max(lim) * 1.06, 1.08)
    for k, fill, o in ((ks[0], True, -.17), (ks[1], False, .17)):
        for i, n in enumerate(names + [None]):
            if (k, n) not in v:
                continue
            q = v[k, n]; big = n is None; z = y[i] + o * (1.5 if big else 1); ax.plot([max(q['lo'], x0), min(q['hi'], x1)], [z] * 2, color=JOINT, lw=1.6 if big else 1, zorder=3, solid_capstyle='butt')
            for out, x, m in ((q['lo'] < x0, x0, '<'), (q['hi'] > x1, x1, '>')):           # an arrow where an interval goes beyond the axis
                if out:
                    ax.plot(x, z, m, ms=2.6, color=JOINT, mew=0, zorder=5, clip_on=False)
            ax.plot(q['ratio'], z, 'D' if big else 'o', ms=4.8 if big else 3.8, color=JOINT if fill else 'white', mec='white' if fill else JOINT, mew=.7 if fill else 1.1, zorder=4)
    ax.axvline(1, color=FREE, lw=1.4, zorder=2); ax.set_title(t, pad=4, fontsize=6.6); ax.set_xscale('log'); ax.set_xlim(x0, x1)
    u = [r for r in ((.9, 1), (.8, .9, 1), (.6, .8, 1), (.5, .7, 1), (.4, .6, 1), (.3, .5, 1), (.2, .5, 1)) if r[0] >= x0]; u = list(u[0] if u[0][0] < .99 and len(u) == 1 else u[-1]) if u else [1]; u += [1.1] if len(u) == 2 and x1 > 1.09 else [1.2] if x1 > 1.25 else []; ax.set_xticks(u); ax.set_xticklabels([f'{r:g}' for r in u]); ax.minorticks_off(); ax.set_xlabel('ratio of the CRPS')
    ax.set_ylim(len(names) + 1.6, -.6); ax.set_yticks(y); ax.set_yticklabels([]); ax.tick_params(axis='y', length=0); ax.grid(True, axis='x', color=GRID, lw=.5, zorder=0); ax.set_axisbelow(True); ax.spines['left'].set_visible(False); ax.axhline(len(names) - .15, color='#bbbbbb', lw=.6)
    ax.legend([plt.Line2D([], [], color=JOINT, marker='o', ms=4, mfc=JOINT if f else 'white', mec='white' if f else JOINT, mew=.7 if f else 1.1, lw=1) for f in (True, False)], lab, loc='upper center', bbox_to_anchor=(.5, -.235), ncol=2, fontsize=5.8, handlelength=1.4, columnspacing=.8, handletextpad=.35, borderaxespad=0)
c.set_yticklabels([NET.get(n, n) for n in names] + ['Mean'], fontsize=6.2, color=INK)
for x, z, l in ((40, 59, 'a'), (106, 59, 'b'), (51.5, 123.6, 'c'), (85, 123.6, 'd'), (118.5, 123.6, 'e')):
    fig.text(x / W, 1 - (z - .4) / H, f'({l})', ha='center', va='bottom', fontsize=8, fontweight='bold', color=INK)
save(fig, NAME)
