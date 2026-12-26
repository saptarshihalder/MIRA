"""Second computation of the primary comparisons and of the certified shares of the third test without the functions of analyze_third.py, and further checks: the window with an
impossible value of the German water levels left out (announced in PROTOCOL.md before the scoring), one network left out at a time, all windows with equal weight, a signed-rank
test, and permutation tests that flip the sign of whole groups and of whole networks. Written before the results were known.

    python check_third.py --scores results/third --certificate results/third_certificate --out results/third/check.json
"""
import argparse, itertools, json, math
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy import stats

ap = argparse.ArgumentParser(); ap.add_argument('--scores', default='results/third'); ap.add_argument('--certificate', default='results/third_certificate'); ap.add_argument('--out', required=True); a = ap.parse_args(); F = Path(a.scores); R = {}
A = json.loads((F / 'analysis.json').read_text()); J = json.loads((F / 'systems.json').read_text()); rows, BAD = [], ('de_level', '2026-12-15|9598e4cb')
for p in sorted(F.glob('*_[0-9].npz')):                                       # one record per window: network, period, key, mean CRPS of every system over its 48 reports
    z = np.load(p); n = p.stem.rsplit('_', 1)[0]; keys = [str(k) for k in z['keys']]
    for i, k in enumerate(keys):
        rows.append((n, k.split('|')[0], k, {(kind, s, c): float(np.asarray(z[f'{kind}|{c}'][i, j, 0], dtype=np.float64).mean()) for kind, numbers in (('announced', (0, 3, 6, 9)), ('silent', (0, 1, 2, 3))) for c in numbers for j, s in enumerate(J[kind])}))
assert len(rows) == A['windows'] and len({r[:3] for r in rows}) == len(rows); NET = sorted({r[0] for r in rows}); bad = [r for r in rows if r[0] == BAD[0] and r[2].startswith(BAD[1])]; print(len(rows), 'windows of', len(NET), 'networks;', len(bad), 'window with an impossible value')
PRIMARY = {f'A{k}': ('announced', 'upt', 'pair', k) for k in (0, 3, 6, 9)} | {f'B{k}': ('silent', 'upt', 'pair_trained', k) for k in (1, 2, 3)} | {f'C{k}': ('silent', 'upt', 'pair_told', k) for k in (0, 1, 2, 3)}


def logs(c, keep=lambda r: True, single=False):
    """Logarithm of the ratio of the summed scores in every group (or in every window), and the names of the groups"""
    kind, x, y, k = c; num, den = defaultdict(float), defaultdict(float)
    for i, r in enumerate(rows):
        if keep(r):
            g = (i,) if single else r[:2]; num[g] += r[3][kind, x, k]; den[g] += r[3][kind, y, k]
    g = sorted(num); return np.array([math.log(num[k] / den[k]) for k in g]), g


def interval(x, level):
    q = stats.t.ppf(.5 + level / 2, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x)); return [math.exp(v) for v in (x.mean(), x.mean() - q, x.mean() + q)]


rng = np.random.default_rng(0); near = lambda u, v, t=2e-5: abs(u - v) <= t; L = 1 - .05 / 11
for name, c in PRIMARY.items():
    x, g = logs(c); r = interval(x, L); P, U = A['primary'][name], A['networks'][name]; p = stats.ttest_1samp(x, 0).pvalue; assert near(r[0], P['ratio']) and near(r[1], P['lo']) and near(r[2], P['hi']) and abs(p / P['p'] - 1) < 1e-2 and len(x) == P['groups'], (name, r, P)
    net = np.array([np.mean([v for v, h in zip(x, g) if h[0] == n]) for n in NET]); u = interval(net, .95); assert near(u[0], U['ratio']) and near(u[1], U['lo']) and near(u[2], U['hi']), (name, u, U)
    y, _ = logs(c, lambda r: r not in bad); w = interval(y, L); out = [math.exp(np.mean([v for v, h in zip(x, g) if h[0] != n])) for n in NET]; s, _ = logs(c, single=True); flips = rng.choice([-1., 1.], (20000, len(x))); perm = (1 + (np.abs(flips @ x / len(x)) >= abs(x.mean()) - 1e-15).sum()) / 20001
    every = np.array(list(itertools.product((-1., 1.), repeat=len(net)))) if len(net) <= 14 else rng.choice([-1., 1.], (20000, len(net))); pn = float((np.abs(every @ net / len(net)) >= abs(net.mean()) - 1e-12).mean())
    R[name] = dict(ratio=r[0], lo=r[1], hi=r[2], without_window=w, leave_one_out=[min(out), max(out)], windows_equal=math.exp(s.mean()), windows_better=float((s < 0).mean()), wilcoxon=float(stats.wilcoxon(x).pvalue), permutation=float(perm), networks=u, networks_permutation=pn, networks_wilcoxon=float(stats.wilcoxon(net).pvalue))
    print(f"{name}: {r[0]:.4f} [{r[1]:.4f}, {r[2]:.4f}] | without the window {w[0]:.4f} [{w[1]:.4f}, {w[2]:.4f}] | one network left out {min(out):.4f} to {max(out):.4f} | windows equal {math.exp(s.mean()):.4f}, better in {100 * (s < 0).mean():.0f}% | signed rank P {R[name]['wilcoxon']:.1e}, permutation P {perm:.5f} | networks {u[0]:.4f} [{u[1]:.4f}, {u[2]:.4f}], permutation P {pn:.4f}")
print('all eleven primary results reproduced, with the groups and with the networks as units')
C = Path(a.certificate)
if (C / 'analysis.json').exists():
    B = json.loads((C / 'analysis.json').read_text())['certificate']; T = defaultdict(lambda: defaultdict(list)); O = {}
    for p in sorted(C.glob('*_[0-9].npz')):
        z = np.load(p); n = p.stem.rsplit('_', 1)[0]
        for i, k in enumerate(z['keys']):
            g = (n, str(k).split('|')[0])
            for lv in (.05, .1):
                sets = np.unpackbits(z[f'all|{lv}'][i], axis=-1); assert sets.shape[-1] == 2048; T[f'all|{lv}'][g].append(float((sets.sum(-1) == 2048).mean())); [T[f'silent{q}|{lv}'][g].append(float(z[f'sure|{q}|{lv}'][i].astype(float).mean())) for q in (1, 2)]
    for k, v in T.items():
        x = np.array([np.mean(t) for t in v.values()]); q = stats.t.ppf(.975, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x)); m, lv = k.split('|'); b = B[lv]['announced']['all_sets'] if m == 'all' else B[lv][m]['sure']; O[k] = [x.mean(), x.mean() - q, x.mean() + q]; assert near(x.mean(), b['mean'], 1e-6) and near(x.mean() - q, b['lo'], 1e-6), (k, x.mean(), b)
        print(f"{k}: {100 * x.mean():.2f}% [{100 * (x.mean() - q):.2f}, {100 * (x.mean() + q):.2f}] of the reports are covered, guarantee {100 - 200 * float(lv):.0f}%, lowest group {100 * x.min():.0f}%")
    R['certificate'] = {k: list(map(float, v)) for k, v in O.items()}; print('all six certified shares reproduced')
R['windows'] = len(rows); Path(a.out).write_text(json.dumps(R, indent=1))
