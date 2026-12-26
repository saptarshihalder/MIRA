"""Figure 7: a laboratory whose sensors failed for real. (a) The inputs of one target while the batteries run down; (b) the target and three predictions; (c) error by the number of
false inputs, all targets. The target shown is the one with the median ratio of the errors of UPT and of the matched transformers that take all readings as true.

    python tools/fig_lab.py [folder with the files of lab.py] [name of the figure] [sensor]
"""
import sys, warnings
from pathlib import Path
import matplotlib.dates as md
import numpy as np
from style import *

EP = Path(__file__).resolve().parents[3] / 'experiments' / 'evidence_pool'; sys.path.insert(0, str(EP)); warnings.filterwarnings('ignore')
import lab                                                               # noqa: E402
from score_third import SILENT                                           # noqa: E402

F = Path(sys.argv[1]) if len(sys.argv) > 1 else EP / 'results' / 'lab'; NAME = sys.argv[2] if len(sys.argv) > 2 else 'fig_lab'
D = {w['sensor']: w for w in lab.windows(ROOT / 'data_snapshots' / 'lab' / 'readings.npz')}; Z = {s: np.load(F / f'{s}.npz') for s in D}; bad = {s: (w['volt'] < lab.VOLT) & (np.abs(w['far']) > 5) for s, w in D.items()}
C = {s: z['scores'][:, 0].astype(float) for s, z in Z.items()}; mean = lambda s, a, use: C[s][SILENT.index(a)][use].mean() if use.any() else np.nan
r = {s: mean(s, 'upt', w['known']) / mean(s, 'pair_trust', w['known']) for s, w in D.items() if w['known'].any()}; order = sorted(r, key=r.get); S = int(sys.argv[3]) if len(sys.argv) > 3 else order[len(order) // 2]; w, z = D[S], Z[S]
print('target', S, 'ratio', round(r[S], 3), 'of', len(r), 'targets; inputs', w['inputs'], 'false readings', int(bad[S].sum()), 'reports', int(w['known'].sum()))

fig = plt.figure(figsize=(W * MM, 80 * MM)); a, b, c = [fig.add_axes(q) for q in ([.085, .622, .53, .355], [.085, .185, .53, .365], [.715, .185, .275, .79])]
full = np.arange(w['time'][0], w['time'][-1] + 1, np.timedelta64(1800, 's')); at = np.searchsorted(full, w['time']); assert (full[at] == w['time']).all(); t = full.astype('datetime64[s]').astype('O')


def line(v):
    """Values on the full grid of half hours: no line is drawn across a gap in the record."""
    o = np.full((len(full), *np.shape(v)[1:]), np.nan); o[at] = v; return o


X = line(w['X'][lab.NS:]); ever = bad[S].any(0); LOW = '#b9b9b9'
for j in np.argsort(ever):
    a.plot(t, X[:, j], color=INK if ever[j] else LOW, lw=.9 if ever[j] else .7, zorder=3 if ever[j] else 2)
a.set_ylim(0, 132); a.set_yticks([0, 40, 80, 120]); grid(a); a.set_ylabel('inputs (°C)'); a.tick_params(labelbottom=False)
a.legend([plt.Line2D([], [], color=INK, lw=1), plt.Line2D([], [], color=LOW, lw=1)], ['inputs whose battery runs down', 'other inputs'], loc='upper left', fontsize=6.2, handlelength=1.8, labelspacing=.3, borderaxespad=.2)
Y = line(np.where(w['known'], w['Y'][lab.NS:], np.nan)); P = {k: z['shown'][i] for i, k in enumerate(lab.SHOW)}; g = lambda v: line(np.where(w['known'], v, np.nan))
b.fill_between(t, g(P['upt'][1]), g(P['upt'][2]), color=JOINT, alpha=.22, lw=0, zorder=2)
b.plot(t, g(P['pair_trust'][0]), color=FREE, lw=1, zorder=3); b.plot(t, g(P['upt'][0]), color=JOINT, lw=1.3, zorder=4); b.plot(t, Y, color=INK, lw=.8, zorder=5, ls=(0, (1, 1)))
v = np.concatenate([g(P[k][0]) for k in ('upt', 'pair_trust')] + [Y]); v = v[np.isfinite(v)]; b.set_ylim(np.floor(v.min() - 1), np.ceil(v.max() + .32 * (v.max() - v.min()))); grid(b); b.set_ylabel('target (°C)')
b.legend([plt.Line2D([], [], color=INK, lw=1, ls=(0, (1, 1))), plt.Line2D([], [], color=JOINT, lw=1.4), plt.Line2D([], [], color=FREE, lw=1.1)], ['measured', 'UPT, not told', 'matched, take all as true'], loc='upper left', ncol=3, fontsize=6.2, handlelength=1.6, columnspacing=1.1, borderaxespad=.2)
for ax in (a, b):
    ax.set_xlim(np.datetime64('2004-03-10').astype('O'), np.datetime64('2004-03-22').astype('O')); ax.xaxis.set_major_locator(md.DayLocator(interval=2)); ax.xaxis.set_major_formatter(md.DateFormatter('%-d'))
b.set_xlabel('day of March 2004')

n = {s: np.where(w['known'], bad[s].sum(1), -1) for s, w in D.items()}; use = lambda s, k: (n[s] == k) if k < 3 else (n[s] >= 3); K = (0, 1, 2, 3); DASH, DOT = (0, (4, 2)), (0, (1.2, 1.6))
L = [('pair_trust', dict(lw=1.1, marker='^', ms=4.4, mec='white', mew=.6), 'matched, take all as true'), ('pair_trained', dict(lw=1.1, ls=DASH, marker='o', ms=4.2, mfc='white', mew=1.1), 'matched, trained on faults'), ('pair_told', dict(lw=1.6), 'matched, told by the voltage'), ('pair_detector', dict(lw=1.1, ls=DOT, marker='s', ms=3.8, mfc='white', mew=1.1), 'matched, with a detector'), ('upt', dict(lw=1.7, marker='o', ms=4.4, mec='white', mew=.7), 'UPT, not told')]
for s, st, _ in L:
    c.plot(K, [np.nanmean([mean(q, s, use(q, k)) for q in D]) for k in K], color=JOINT if s == 'upt' else FREE, zorder=4 if s == 'upt' else 3, **st)
c.set_yscale('log'); c.minorticks_off(); c.set_ylim(.055, 9); c.set_yticks([.1, .3, 1, 3]); c.set_yticklabels(['0.1', '0.3', '1', '3']); c.set_xticks(K); c.set_xticklabels(['0', '1', '2', '3+']); c.set_xlim(-.2, 3.2); grid(c); c.set_xlabel('false inputs in a report'); c.set_ylabel('CRPS (standard deviations)')
c.legend([plt.Line2D([], [], color=JOINT if s == 'upt' else FREE, **st) for s, st, _ in L], [q for *_, q in L], loc='upper left', fontsize=6.2, handlelength=2.2, labelspacing=.3, borderaxespad=.1)
for x, y, l in ((.35, .583, 'a'), (.35, .055, 'b'), (.8525, .055, 'c')):
    fig.text(x, y, f'({l})', ha='center', va='center' if l == 'a' else 'top', fontsize=8, fontweight='bold', color=INK)
save(fig, NAME)
