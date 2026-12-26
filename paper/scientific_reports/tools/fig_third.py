"""Figure 5: the third test. (a) CRPS relative to two matched transformers that are told which readings are false, against the number of silent faults; (b) UPT, not told, relative to
transformers trained on such faults, on every network; (c) announced failures on every network.

    python tools/fig_third.py [folder with the files of score_third.py] [name of the figure]
"""
import json, sys
from pathlib import Path
import numpy as np
from style import *

EP = Path(__file__).resolve().parents[3] / 'experiments' / 'evidence_pool'; sys.path.insert(0, str(EP))
from analyze_second import ratio                                          # noqa: E402
from analyze_third import networks, read                                  # noqa: E402

F = Path(sys.argv[1]) if len(sys.argv) > 1 else EP / 'results' / 'third'; NAME = sys.argv[2] if len(sys.argv) > 2 else 'fig_third'
NET = {'ca_flow': 'River flow, Canada', 'gb_level': 'River level, England', 'de_level': 'Waterway level, Germany', 'us_tide': 'Sea level, USA', 'gb_wind': 'Wind power, Great Britain', 'at_humid': 'Humidity, Austria', 'us_speed': 'Traffic speed, New York', 'in_pm25': 'PM$_{2.5}$, India',
       'us_ozone': 'Ozone, North America', 'se_wind': 'Wind speed, Sweden', 'us_dew': 'Dew point, US Midwest', 'us_wave': 'Wave height, USA'}
A, G, N = read(F, sorted({f.name.rsplit('_', 1)[0] for f in F.glob('*_[0-9].npz')}, key=lambda n: list(NET).index(n) if n in NET else 99)); J = json.loads((F / 'systems.json').read_text()); names = list(dict.fromkeys(N))


def mean(kind, s, k):
    a = A[f'{kind}|{k}'][:, J[kind].index(s), 0].astype(float); return np.array([np.nanmean(r) if np.isfinite(r).any() else np.nan for r in a])


R = lambda kind, a, b, k, w=slice(None): ratio(mean(kind, a, k)[w], mean(kind, b, k)[w], G[w])
fig = plt.figure(figsize=(W * MM, 84 * MM)); up, lo, b, c = [fig.add_axes(r) for r in ([.098, .735, .27, .135], [.098, .19, .27, .525], [.632, .19, .155, .68], [.83, .19, .155, .68])]
DASH, DOT = (0, (4, 2)), (0, (1.2, 1.6)); dot = dict(marker='o', ms=4.4, mec='white', mew=.7); ring = dict(marker='o', ms=4.2, mfc='white', mew=1.1); K = (0, 1, 2, 3)
L = [('upt', JOINT, dict(lw=1.7, **dot), 'UPT, not told'), ('pair_trained', FREE, dict(lw=1.1, ls=DASH, **ring), 'trained on such faults'), ('pair_detector', FREE, dict(lw=1.1, ls=DOT, marker='s', ms=3.8, mfc='white', mew=1.1), 'with a detector'), ('pair_trust', FREE, dict(lw=1.1, marker='^', ms=4.4, mec='white', mew=.6), 'take all readings as true')]
hi = {}
for s, col, st, _ in L:
    v = [R('silent', s, 'pair_told', k) for k in K]; hi[s] = max(q['hi'] for q in v)
    for ax in (up, lo):
        ax.fill_between(K, [q['lo'] for q in v], [q['hi'] for q in v], color=col, alpha=.13, lw=0, zorder=1); ax.plot(K, [q['ratio'] for q in v], color=col, zorder=4 if s == 'upt' else 3, clip_on=True, **st)
top = max(hi[s] for s in ('upt', 'pair_trained', 'pair_detector')); cut = max(1.12, top * 1.01)
lo.set_ylim(.95, cut); up.set_ylim(max(cut, 1.2) if hi['pair_trust'] > 1.3 else cut, hi['pair_trust'] * 1.04); lo.axhline(1, color=FREE, lw=1.6, zorder=2)
for ax in (up, lo):
    ax.set_yscale('log'); ax.minorticks_off(); y0, y1 = ax.get_ylim(); step = .05 if ax is lo else (.5 if y1 - y0 > .8 else .2); t = [v for v in np.arange(.8, 4, step).round(2) if y0 <= v <= y1]; ax.set_yticks(t); ax.set_yticklabels([f'{v:g}' for v in t]); ax.set_xlim(-.18, 3.18); ax.set_xticks(K); grid(ax)
up.spines['bottom'].set_visible(False); up.tick_params(axis='x', length=0, labelbottom=False)
for ax, y in ((up, 0), (lo, 1)):
    ax.plot([-.018, .018], [y - .02 * (1 if ax is lo else 3.9), y + .02 * (1 if ax is lo else 3.9)], transform=ax.transAxes, color='#9a9a9a', lw=.8, clip_on=False)
lo.set_xlabel('faulty sensors (of 11), not announced'); fig.text(.022, .53, 'CRPS relative to two matched\ntransformers that are told', rotation=90, ha='center', va='center', fontsize=7, color=INK)
h = [plt.Line2D([], [], color=JOINT, **L[0][2])] + [plt.Line2D([], [], color=FREE, **st) for _, _, st, _ in L[1:]] + [plt.Line2D([], [], color=FREE, lw=1.6)]
fig.legend(h, [L[0][3], 'matched, ' + L[1][3], 'matched, ' + L[2][3], 'matched, ' + L[3][3], 'matched, told'], loc='upper left', bbox_to_anchor=(.005, .998), ncol=2, fontsize=6, handlelength=2.3, columnspacing=1, labelspacing=.25, borderaxespad=0)

y = np.r_[np.arange(len(names)), len(names) + .75]; lim = []
for ax, kind, base, ks, t in ((b, 'silent', 'pair_trained', (1, 3), 'Silent faults:\nUPT / trained on faults'), (c, 'announced', 'pair', (0, 9), 'Announced failures:\nUPT / matched')):
    for k, fill, o in ((ks[0], True, -.17), (ks[1], False, .17)):
        for i, n in enumerate(names + [None]):
            w = slice(None) if n is None else N == n; v = R(kind, 'upt', base, k, w); lim += [v['ratio']] + ([v['lo'], v['hi']] if n is None else []); big = n is None
            ax.plot([v['lo'], v['hi']], [y[i] + o * (1.5 if big else 1)] * 2, color=JOINT, lw=1.6 if big else 1, zorder=3, solid_capstyle='butt'); ax.plot(v['ratio'], y[i] + o * (1.5 if big else 1), 'D' if big else 'o', ms=4.8 if big else 4, color=JOINT if fill else 'white', mec='white' if fill else JOINT, mew=.7 if fill else 1.1, zorder=4)
    ax.axvline(1, color=FREE, lw=1.4, zorder=2); ax.set_title(t, pad=4, fontsize=6.6)
x0, x1 = min(lim) * .93, max(max(lim) * 1.07, 1.09)
for ax in (b, c):
    ax.set_xscale('log'); ax.set_xlim(x0, x1); t = [v for v in (.5, .6, .7, .8, .9, 1, 1.1, 1.2, 1.3, 1.5) if x0 <= v <= x1]; t = [v for v in t if v in (.6, .8, 1, 1.2, 1.5)] if len(t) > 5 else t; ax.set_xticks(t); ax.set_xticklabels([f'{v:g}' for v in t]); ax.minorticks_off(); ax.set_xlabel('ratio of the CRPS')
    ax.set_ylim(len(names) + 1.35, -.6); ax.set_yticks(y); ax.set_yticklabels([]); ax.tick_params(axis='y', length=0); ax.grid(True, axis='x', color=GRID, lw=.5, zorder=0); ax.set_axisbelow(True); ax.spines['left'].set_visible(False); ax.axhline(len(names) - .15, color='#bbbbbb', lw=.6)
b.set_yticklabels([NET.get(n, n) for n in names] + ['Mean'], fontsize=6.3, color=INK)
h = [plt.Line2D([], [], color=JOINT, marker='o', ms=4, mfc=JOINT if f else 'white', mec='white' if f else JOINT, mew=.7 if f else 1.1, lw=1) for f in (True, False)]
for ax, t in ((b, ('one fault', 'three faults')), (c, ('all sensors work', 'nine lost'))):
    ax.legend(h, t, loc='upper center', bbox_to_anchor=(.5, -.175), ncol=1, fontsize=6, handlelength=1.6, labelspacing=.25, borderaxespad=0)
for ax, l, d in ((lo, 'a', -.235), (b, 'b', -.335), (c, 'c', -.335)):
    ax.text(.5 if ax is lo else -.1, d if ax is lo else -.2, f'({l})', transform=ax.transAxes, ha='center', va='top', fontsize=8, fontweight='bold', color=INK)
save(fig, NAME)
