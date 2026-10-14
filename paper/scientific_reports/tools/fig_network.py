"""Figure 3: the network writes a density once (a) and every query is answered by conditioning it (b). All numbers in the
drawing are real: one window, its worlds and its predictions (experiments/evidence_pool/example.py)."""
import numpy as np
from style import *
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Ellipse, Rectangle
from matplotlib.colors import LinearSegmentedColormap

z = np.load(RES / 'example.npz'); Q = int(z['q']) if 'q' in z.files else 0
SEQ = LinearSegmentedColormap.from_list('b', ['#eef5fd', '#a9ccf3', '#257de0', '#0f3f78'])
fig = plt.figure(figsize=(W * MM, 107 * MM))
H = 107
rect = lambda x, y, w, h: [x / W, y / H, w / W, h / H]
bg = fig.add_axes([0, 0, 1, 1]); bg.set_xlim(0, W); bg.set_ylim(0, H); bg.axis('off')


def box(x, y, w, h, t, fc='white', ec='#9a9a9a', fs=6.6, lw=.8):
    bg.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=1.2', fc=fc, ec=ec, lw=lw)); bg.text(x + w / 2, y + h / 2, t, ha='center', va='center', fontsize=fs, linespacing=1.3)


def arr(a, b):
    bg.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=7, lw=.9, color=INK2, shrinkA=0, shrinkB=0))


# ---------------------------------------------------------------- (a) write once
sx, sy, sm = z['sx'], z['sy'], z['sm']
o = np.argsort(sy)[::-1]; T = np.where(sm > 0, sx, np.nan)[o]
ax = fig.add_axes(rect(4, 62, 19, 38)); cm = SEQ.copy(); cm.set_bad('white')
ax.imshow(np.ma.masked_invalid(T), aspect='auto', cmap=cm, vmin=-2.2, vmax=2.2, interpolation='nearest'); ax.set_xticks([]); ax.set_yticks([])
for s in ax.spines.values():
    s.set_visible(True); s.set_color('#9a9a9a'); s.set_linewidth(.6)
ax2 = fig.add_axes(rect(24, 62, 2.2, 38)); ax2.imshow(sy[o][:, None], aspect='auto', cmap=SEQ, vmin=-2.2, vmax=2.2, interpolation='nearest'); ax2.set_xticks([]); ax2.set_yticks([])
for s in ax2.spines.values():
    s.set_visible(True); s.set_color('#9a9a9a'); s.set_linewidth(.6)
bg.text(13.5, 101.2, '11 sensors', ha='center', va='bottom', fontsize=6.4); bg.text(25.1, 101.2, '$y$', ha='center', va='bottom', fontsize=6.8)
bg.text(2.6, 81, '48 calibration rows', ha='center', va='center', fontsize=6.4, rotation=90)
arr((27.4, 81), (32, 81))
box(32.6, 63, 24, 36, '')
bg.text(44.6, 96.2, 'transformer', ha='center', va='center', fontsize=6.8)
for i, t in enumerate(('attention along rows', 'attention along columns', 'perceptron')):
    yy = 86.2 - 7.6 * i; bg.add_patch(FancyBboxPatch((33.5, yy), 22.2, 5.8, boxstyle='round,pad=0,rounding_size=.8', fc='#e6f0fc', ec=JOINT, lw=.7)); bg.text(44.6, yy + 2.9, t, ha='center', va='center', fontsize=5.3)
bg.text(44.6, 67.3, 'four blocks,\nrun once per window', ha='center', va='center', fontsize=5.8, color=INK2, linespacing=1.3)
arr((57.2, 81), (61.6, 81))
c = [np.corrcoef(sx[sm[:, k] > 0, k], sy[sm[:, k] > 0])[0, 1] for k in range(11)]; j = int(np.argsort(np.abs(c))[6]) if 'j' not in z.files else int(z['j'])
kind, wt, mu, muy, cov, vx, vy = (z[k] for k in ('kind', 'weight', 'mu', 'muy', 'cov', 'vx', 'vy'))
first = slice(0, len(kind) // (max(1, (kind == 0).sum() // 2)))                          # worlds of the first network of an ensemble
xs, ys = sx[sm[:, j] > 0, j], sy[sm[:, j] > 0]
lim = (min(xs.min(), ys.min()) - .7, max(xs.max(), ys.max()) + .7)
for k, (name, (x0, y0)) in enumerate(zip(('2 global worlds', '48 local worlds', '48 repeat worlds', '48 value worlds'), ((62.5, 82.8), (99, 82.8), (62.5, 61.8), (99, 61.8)))):
    a = fig.add_axes(rect(x0, y0, 33, 15.6)); a.set_xlim(*lim); a.set_ylim(*lim); a.set_xticks([]); a.set_yticks([])
    for s in a.spines.values():
        s.set_visible(True); s.set_color('#9a9a9a'); s.set_linewidth(.6)
    i = np.arange(len(kind))[first][kind[first] == k]; m = wt[i].max()
    for q in i:
        C = np.array([[vx[q, j], cov[q, j]], [cov[q, j], vy[q]]]); ev, U = np.linalg.eigh(C); r = 1.5
        a.add_patch(Ellipse((mu[q, j], muy[q]), max(2 * r * ev[1] ** .5, .05), max(2 * r * ev[0] ** .5, .05), angle=np.degrees(np.arctan2(U[1, 1], U[0, 1])), fc=JOINT, ec=JOINT, alpha=(.16, .035, .10, .22)[k], lw=0, zorder=2))
        a.add_patch(Ellipse((mu[q, j], muy[q]), max(2 * r * ev[1] ** .5, .05), max(2 * r * ev[0] ** .5, .05), angle=np.degrees(np.arctan2(U[1, 1], U[0, 1])), fc='none', ec=JOINT, alpha=(.9, .45, .6, .6)[k], lw=.5, zorder=3))
    a.plot(xs, ys, 'o', ms=1.6, color=INK, mew=0, zorder=4)
    bg.text(x0 + 16.5, y0 + 16.2, name, ha='center', va='bottom', fontsize=6.4)
bg.text(97.2, 60.4, 'one sensor (horizontal) and the target (vertical)', ha='center', va='top', fontsize=5.8, color=INK2)
bg.text(67, 54.6, '(a)', ha='center', va='center', fontsize=8, fontweight='bold')

# ---------------------------------------------------------------- (b) answer every query by conditioning
e, D, M = z['edges'], z['prob'][:, Q], z['masks'][:, Q]; y = float(z['qy'][Q]); ctr = (e[1:] + e[:-1]) / 2; keep = np.abs(ctr - y) < 2.55; top = 1.1 * D[:, keep].max()
rows = [37.5, 28, 18.5, 9]
bg.text(20, 48.6, 'sensors at one instant', ha='center', va='center', fontsize=6.4)
bg.text(113, 48.6, 'prediction of the target', ha='center', va='center', fontsize=6.4)
for r, (y0, m, d) in enumerate(zip(rows, M, D)):
    for k in range(11):
        on = m[k] > 0; xx = 5 + k * 2.75
        bg.add_patch(Rectangle((xx, y0 + 1.2), 2.2, 4.2, fc=JOINT if on else 'white', ec=JOINT if on else '#b0b0b0', lw=.6, alpha=.85 if on else 1))
        if not on:
            bg.plot([xx + .5, xx + 1.7], [y0 + 2.4, y0 + 4.2], color='#8a8a8a', lw=.7); bg.plot([xx + .5, xx + 1.7], [y0 + 4.2, y0 + 2.4], color='#8a8a8a', lw=.7)
    arr((36.8, y0 + 3.3), (41.3, y0 + 3.3)); arr((84.4, y0 + 3.3), (88.9, y0 + 3.3))
    a = fig.add_axes(rect(92, y0 - .4, 40, 8.6)); a.bar(ctr[keep], d[keep], width=.1, color=JOINT, lw=0, alpha=.85)
    a.axvline(y, color=INK, lw=.8, ls=(0, (3, 2))); a.set_ylim(0, top); a.set_xlim(y - 2.5, y + 2.5); a.set_yticks([]); a.set_xticks([]); a.spines['left'].set_visible(False)
bg.text(133, 6.3, 'dashed: true value', ha='right', va='center', fontsize=5.8, color=INK2)
bg.add_patch(FancyBboxPatch((42, 8), 41.8, 36.6, boxstyle='round,pad=0,rounding_size=1.2', fc='#fafafa', ec='#9a9a9a', lw=.8))
bg.text(62.9, 40.6, 'conditioning, no network', ha='center', va='center', fontsize=6.8)
for i, t in enumerate(('each working sensor casts one\nvote in every world', "Bayes' rule turns the evidence\nof the readings into weights", 'the prediction is the weighted\nsum of the worlds')):
    bg.add_patch(FancyBboxPatch((44, 28.4 - 9.4 * i), 37.8, 8, boxstyle='round,pad=0,rounding_size=.8', fc='white', ec=JOINT, lw=.7)); bg.text(62.9, 32.4 - 9.4 * i, t, ha='center', va='center', fontsize=5.9, linespacing=1.25)
bg.text(67, 2.6, '(b)', ha='center', va='center', fontsize=8, fontweight='bold')
save(fig, 'fig_network'); print('sensor', j, 'corr', round(c[j], 2), 'y', y, 'failed', (M == 0).sum(1))
