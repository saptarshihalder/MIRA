"""Figure 3: the writer turns a calibration table into one density (a), and every query is answered in two ways that are averaged (b).
All numbers in the drawing are real: one window, its worlds, the imagined rows of one query and its predictions (example_second.py)."""
import sys
import numpy as np
from style import *
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Ellipse, Rectangle
from matplotlib.colors import LinearSegmentedColormap

z = np.load(sys.argv[1] if len(sys.argv) > 1 else RES / 'example_second.npz'); C = 2                      # condition: six lost sensors
SEQ = LinearSegmentedColormap.from_list('b', ['#eef5fd', '#a9ccf3', '#257de0', '#0f3f78']); IMA = LinearSegmentedColormap.from_list('o', ['#fef1ea', '#f9b38f', '#f47230', '#97370a'])
H = 110; fig = plt.figure(figsize=(W * MM, H * MM)); rect = lambda x, y, w, h: [x / W, y / H, w / W, h / H]; EDGE = '#9a9a9a'
bg = fig.add_axes([0, 0, 1, 1]); bg.set_xlim(0, W); bg.set_ylim(0, H); bg.axis('off')


def box(x, y, w, h, t='', fc='white', ec=EDGE, fs=6., lw=.8, r=1.2):
    bg.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={r}', fc=fc, ec=ec, lw=lw)); bg.text(x + w / 2, y + h / 2, t, ha='center', va='center', fontsize=fs, linespacing=1.3)


def arr(a, b):
    bg.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=7, lw=.9, color=INK2, shrinkA=0, shrinkB=0))


def frame(a):
    a.set_xticks([]); a.set_yticks([])
    for s in a.spines.values():
        s.set_visible(True); s.set_color(EDGE); s.set_linewidth(.6)


# ---------------------------------------------------------------- (a) write once
sx, sy, sm = z['sx'], z['sy'], z['sm']; o = np.argsort(sy)[::-1]; cm = SEQ.copy(); cm.set_bad('white'); Y0 = 65
ax = fig.add_axes(rect(5, Y0, 19, 38)); ax.imshow(np.ma.masked_invalid(np.where(sm > 0, sx, np.nan)[o]), aspect='auto', cmap=cm, vmin=-2.2, vmax=2.2, interpolation='nearest'); frame(ax)
ax = fig.add_axes(rect(25, Y0, 2.2, 38)); ax.imshow(sy[o][:, None], aspect='auto', cmap=SEQ, vmin=-2.2, vmax=2.2, interpolation='nearest'); frame(ax)
bg.text(14.5, Y0 + 39.2, '11 sensors', ha='center', va='bottom', fontsize=6.4); bg.text(26.1, Y0 + 39.2, '$y$', ha='center', va='bottom', fontsize=6.8); bg.text(2.6, Y0 + 19, '48 calibration rows', ha='center', va='center', fontsize=6.4, rotation=90)
arr((28.4, Y0 + 19), (33, Y0 + 19)); box(33.6, Y0 + 5, 17, 28); bg.text(42.1, Y0 + 25.6, 'density\nnetwork', ha='center', va='center', fontsize=7.2, fontweight='bold', linespacing=1.1); bg.text(42.1, Y0 + 16, 'transformer,\nruns once\nper window', ha='center', va='center', fontsize=6, color=INK2, linespacing=1.35); arr((51.2, Y0 + 19), (55.8, Y0 + 19))
c = [np.corrcoef(sx[sm[:, k] > 0, k], sy[sm[:, k] > 0])[0, 1] for k in range(11)]; j = int(np.argsort(np.abs(c))[6]); kind, wt, mu, muy, cov, vx, vy = (z[k] for k in ('kind', 'weight', 'mu', 'muy', 'cov', 'vx', 'vy')); xs, ys = sx[sm[:, j] > 0, j], sy[sm[:, j] > 0]
lim = (min(xs.min(), ys.min()) - .7, max(xs.max(), ys.max()) + .7)
for k, name, x0, y0, fa, ea in ((0, '2 global components', 57, Y0 + 21.4, .16, .9), (1, '48 local components', 96.5, Y0 + 21.4, .035, .45), (3, '48 value components', 57, Y0, .22, .6)):
    a = fig.add_axes(rect(x0, y0, 35, 15.6)); a.set_xlim(*lim); a.set_ylim(*lim); frame(a)
    for q in np.flatnonzero(kind == k):
        ev, U = np.linalg.eigh(np.array([[vx[q, j], cov[q, j]], [cov[q, j], vy[q]]])); e = dict(xy=(mu[q, j], muy[q]), width=max(3 * ev[1] ** .5, .05), height=max(3 * ev[0] ** .5, .05), angle=np.degrees(np.arctan2(U[1, 1], U[0, 1])))
        a.add_patch(Ellipse(**e, fc=JOINT, ec='none', alpha=fa, lw=0, zorder=2)); a.add_patch(Ellipse(**e, fc='none', ec=JOINT, alpha=ea, lw=.5, zorder=3))
    a.plot(xs, ys, 'o', ms=1.6, color=INK, mew=0, zorder=4); bg.text(x0 + 17.5, y0 + 16.2, name, ha='center', va='bottom', fontsize=6.4)
A = z['A']; i = int(np.argmax((z['state'] / z['state'].max()) * (1 - np.max(A.mean(0), -1))))                       # a mosaic state with a large weight in which the sensors disagree
a = fig.add_axes(rect(96.5, Y0, 35, 15.6)); a.imshow(np.sqrt(A[:, i][:, o]), aspect='auto', cmap=SEQ, vmin=0, vmax=.75, interpolation='nearest'); frame(a); bg.text(114, Y0 + 16.2, '48 mosaic components (one is shown)', ha='center', va='bottom', fontsize=6.4)
bg.text(74.5, Y0 - 1.2, 'components: one sensor and the target', ha='center', va='top', fontsize=5.6, color=INK2); bg.text(114, Y0 - 1.2, 'columns: calibration rows, lines: sensors', ha='center', va='top', fontsize=5.6, color=INK2); bg.text(67, 58.4, '(a)', ha='center', va='center', fontsize=8, fontweight='bold')

# ---------------------------------------------------------------- (b) answer in two ways
M, B1, B2, e = z['masks'][C], z['writer'][C], z['reader'][C], z['edges']; ctr = (e[1:] + e[:-1]) / 2; qy = z['qy']; mid = (B1 + B2) / 2
if 'q' in z.files:
    Q = int(z['q'])
else:                                                                         # a query whose lost readings are uncertain: the imagined rows differ
    Q = int(np.argsort(z['rows'][C].std(1).mean(-1))[len(qy) // 2])
y = float(qy[Q]); x0 = 5; w = 2.4; ym = 31
bg.text(x0 + 11 * 2.75 / 2, ym + 9.4, 'one instant,\nsix sensors lost', ha='center', va='center', fontsize=6.4, linespacing=1.3); v = np.clip((z['qx'][Q] + 2.2) / 4.4, 0, 1)
for k in range(11):
    on = M[Q][k] > 0; xx = x0 + k * 2.75; bg.add_patch(Rectangle((xx, ym - 2.4), w, 4.8, fc=SEQ(v[k]) if on else 'white', ec=JOINT if on else '#b0b0b0', lw=.6))
    if not on:
        bg.plot([xx + .6, xx + w - .6], [ym - 1, ym + 1], color='#8a8a8a', lw=.7); bg.plot([xx + .6, xx + w - .6], [ym + 1, ym - 1], color='#8a8a8a', lw=.7)
arr((36, ym + 1.5), (41, 44.5)); arr((36, ym - 1.5), (41, 19))
box(41.6, 38.6, 35, 12, 'joint density,\nconditioned by Bayes\' rule', ec=JOINT, fs=6.2); arr((77.2, 44.6), (82, 44.6))
R = z['rows'][C][Q]; a = fig.add_axes(rect(41.6, 9.5, 17, 19)); on = np.broadcast_to(M[Q] > 0, R.shape); f = lambda t: np.clip((t + 2.2) / 4.4, 0, 1); a.imshow(np.where(on[..., None], SEQ(f(R)), IMA(f(R))), aspect='auto', interpolation='nearest'); frame(a)
bg.text(50.1, 29.2, '16 imputed rows', ha='center', va='bottom', fontsize=6.4); bg.text(50.1, 8.6, 'measured (blue), imputed (orange)', ha='center', va='top', fontsize=5.6, color=INK2); arr((59.2, 19), (62.6, 19)); box(63.2, 10.5, 13.4, 17); bg.text(69.9, 22.6, 'predictor', ha='center', va='center', fontsize=6.6, fontweight='bold'); bg.text(69.9, 16.2, 'transformer', ha='center', va='center', fontsize=5.6, color=INK2); arr((77.2, 19), (82, 19))
s = np.abs(ctr - y) < 2.05; top = 1.12 * max(B1[Q][s].max(), B2[Q][s].max())
for (xx, yy, ww, hh), d, col, t in (((83, 39.2, 20, 10.6), B1[Q], '#7fb2ee', 'answer of the density'), ((83, 13.6, 20, 10.6), B2[Q], FREE, 'mean of 16 answers'), ((111, 25, 21, 14), mid[Q], JOINT, 'UPT')):
    a = fig.add_axes(rect(xx, yy, ww, hh)); a.bar(ctr[s], d[s], width=.1, color=col, lw=0); a.axvline(y, color=INK, lw=.8, ls=(0, (3, 2))); a.set_ylim(0, top); a.set_xlim(y - 2, y + 2); a.set_xticks([]); a.set_yticks([]); a.spines['left'].set_visible(False); bg.text(xx + ww / 2, yy + hh + .8, t, ha='center', va='bottom', fontsize=6.4 if t != 'UPT' else 7.2, fontweight='bold' if t == 'UPT' else 'normal')
arr((104, 43.5), (109.6, 34.5)); arr((104, 20), (109.6, 28.5)); bg.text(121.5, 23.6, 'average with\nequal weights', ha='center', va='top', fontsize=6, color=INK2, linespacing=1.3); bg.text(132, 9, 'dashed: true value', ha='right', va='center', fontsize=5.6, color=INK2)
bg.text(67, 2.6, '(b)', ha='center', va='center', fontsize=8, fontweight='bold')
save(fig, 'fig_design'); print('sensor', j, 'state', i, 'query', Q, 'target', round(y, 2), 'lost', int((M[Q] == 0).sum()))
