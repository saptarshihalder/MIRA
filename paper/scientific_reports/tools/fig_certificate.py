"""Figure 6: certified intervals. (a) One report while one of its sensors reports a false value of any size; (b) share of the reports whose target is covered in the worst case;
(c) the price in length.

    python tools/fig_certificate.py [folder with example.npz and the files of certify.py] [analysis.json] [name of the figure]
"""
import json, sys
from pathlib import Path
import numpy as np
from style import *

EP = Path(__file__).resolve().parents[3] / 'experiments' / 'evidence_pool'
F = Path(sys.argv[1]) if len(sys.argv) > 1 else EP / 'results' / 'third_certificate'; A = json.loads(Path(sys.argv[2] if len(sys.argv) > 2 else F / 'analysis.json').read_text())['certificate']; NAME = sys.argv[3] if len(sys.argv) > 3 else 'fig_certificate'
E = np.load(F / 'example.npz'); R, N = A['0.05'], A['nominal']; print('example:', E['network'], E['key'], 'ratio', round(float(E['ratio']), 2), '| true reading', round(float(E['reading']), 2))
fig = plt.figure(figsize=(W * MM, 62 * MM)); a, b, c = [fig.add_axes(r) for r in ([.075, .262, .27, .68], [.615, .262, .165, .68], [.86, .262, .13, .68])]
z = lambda v: (np.asarray(v) - E['mean']) / E['sd']; x = E['grid']; cert, true, pair = (z(E[k])[:, 1:] for k in ('certified', 'trusting', 'matched')); y = float(z(E['y']))
a.fill_between(x, *cert, color=JOINT, alpha=.22, lw=0, zorder=2); [a.plot(x, v, color=JOINT, lw=1.3, zorder=4) for v in cert]; [a.plot(x, v, color=FREE, lw=1.1, zorder=3) for v in pair]; a.axhline(y, color=INK, lw=.9, ls=(0, (1, 1)), zorder=5)
lo, hi = min(cert.min(), pair.min(), y), max(cert.max(), pair.max(), y); d = hi - lo; a.set_ylim(lo - .06 * d, hi + .36 * d); a.set_xlim(x[0], x[-1]); a.set_xticks([-8, -4, 0, 4, 8]); grid(a); a.set_xlabel('false reading of one sensor\n(standard deviations)'); a.set_ylabel('target (standard deviations)', labelpad=2); a.locator_params(axis='y', nbins=6)
a.legend([plt.Line2D([], [], color=INK, lw=1, ls=(0, (1, 1))), plt.Rectangle((0, 0), 1, 1, fc=JOINT + '38', ec=JOINT, lw=1), plt.Line2D([], [], color=FREE, lw=1.2)], ['true value of the target', 'certified interval', 'matched, 90% interval'], loc='upper left', fontsize=6.2, handlelength=1.7, labelspacing=.3, borderaxespad=.15)
rows = [('Certified:', None, None, None), ('all 2,048 announced patterns', R['announced']['all_sets'], JOINT, True), ('any one false reading', R['silent1']['sure'], JOINT, True), ('any two false readings', R['silent2']['sure'], JOINT, True), ('Ordinary, same density:', None, None, None), ('all 2,048 announced patterns', R['announced']['ordinary_all_sets'], JOINT, False), ('any one false reading', R['attack'], JOINT, False),
        ('90% interval, one false reading:', None, None, None), ('UPT\'s density', N['writer']['attack'], JOINT, False), ('matched', N['pair']['attack'], FREE, True), ('matched, trained on faults', N['trained']['attack'], FREE, False)]
b.axvspan(90, 100, color='#1919190d', lw=0, zorder=0); b.axvline(90, color=INK, lw=.9, ls=(0, (4, 2)), zorder=2); Y, k = [], 0.
for t, v, col, full in rows:
    k += .35 if v is None and Y else 0; Y.append(k); k += 1
    if v is None:
        continue
    m, l, h = 100 * v['mean'], 100 * v['lo'], 100 * min(v['hi'], 1); b.plot([l, h], [Y[-1]] * 2, color=col, lw=1.3, zorder=3, solid_capstyle='butt'); b.plot(m, Y[-1], 'o', ms=4.6, color=col if full else 'white', mec='white' if full else col, mew=.7 if full else 1.2, zorder=4)
b.set_yticks(Y); b.set_yticklabels([t if v is None else '  ' + t for t, v, *_ in rows], fontsize=6.4, color=INK); [t.set_color(INK2) for t, r in zip(b.get_yticklabels(), rows) if r[1] is None]; b.set_ylim(k - .4, -.6); lo = min(100 * v['lo'] for _, v, *_ in rows if v); b.set_xlim(min(lo - 4, 45), 100.5); b.tick_params(axis='y', length=0); b.spines['left'].set_visible(False); b.set_xticks([t for t in (40, 60, 80, 100) if t > lo - 4]); b.grid(True, axis='x', color=GRID, lw=.5, zorder=0); b.set_axisbelow(True); b.set_xlabel('targets covered\nin the worst case (%)')
b.text(89, -.62, 'guarantee', ha='center', va='bottom', fontsize=6.2, color=INK2)
bars = [('0', R['announced']['length']['0']['ratio']), ('3', R['announced']['length']['3']['ratio']), ('6', R['announced']['length']['6']['ratio']), ('9', R['announced']['length']['9']['ratio']), ('1', R['silent1']['healthy']['length']), ('2', R['silent2']['healthy']['length'])]; X = np.array([0, 1, 2, 3, 4.7, 5.7])
for i, (t, v) in zip(X, bars):
    c.bar(i, v['ratio'] - 1, bottom=1, width=.62, color=JOINT if i > 3.5 else '#8fbcf0', zorder=3); c.plot([i, i], [v['lo'], v['hi']], color=INK, lw=.8, zorder=4)
c.axhline(1, color=INK, lw=.8, zorder=5); c.set_xticks(X); c.set_xticklabels([t for t, _ in bars]); top = max(v['hi'] for _, v in bars); c.set_ylim(.95, top + .12); c.set_yticks(np.arange(1, top + .12, .5)); grid(c); c.set_ylabel('relative length', labelpad=2); c.tick_params(axis='x', length=0)
for x0, t in ((1.5, 'lost,\nannounced'), (5.2, 'silent')):
    c.text(x0, -.085, t, transform=c.get_xaxis_transform(), ha='center', va='top', fontsize=6.4, color=INK)
for ax, l, x0 in ((a, 'a', .5), (b, 'b', .02), (c, 'c', .5)):
    ax.text(x0, -.27, f'({l})', transform=ax.transAxes, ha='center', va='top', fontsize=8, fontweight='bold', color=INK)
save(fig, NAME)
