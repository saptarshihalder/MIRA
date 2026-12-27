"""Second computation of the results of item 12 (snow stations) from the single scores and the published data, without the functions of snow.py, and checks added after the scoring:
one winter, one state or one quantity left out, whole groups exchanged at random, every run or every state with the same weight, only targets whose final value is approved.

    python check_snow.py --scores results/snow --data ../../data_snapshots/snow --out results/snow/check.json
"""
import argparse, json, math
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy import stats

ap = argparse.ArgumentParser(); ap.add_argument('--scores', default='results/snow'); ap.add_argument('--data', default='../../data_snapshots/snow'); ap.add_argument('--out', required=True); a = ap.parse_args(); F = Path(a.scores); A = json.loads((F / 'analysis.json').read_text())
NAMES = ('upt', 'told', 'trust', 'trained', 'detector', 'classical'); D = {}; runs = []
for q in ('depth', 'water', 'air'):
    d = np.load(Path(a.data) / f'{q}.npz'); D[q] = dict(value=d['value'].astype(float), raw=d['raw'].astype(float), review=d['review'], row={str(x): i for i, x in enumerate(d['days'])}, col={str(s): i for i, s in enumerate(d['ids'])})
for p in sorted(F.glob('*_20*_*.npz')):
    z = np.load(p); q, t, y = str(z['quantity']), str(z['target']), int(z['winter']); d = D[q]; r = [d['row'][str(x)] for x in z['days']]; c = [d['col'][str(s)] for s in z['inputs']]; n = d['row']; w = range(n[f'{y}-12-01'], n[f'{y + 1}-04-30'] + 1)
    sd = np.array([np.nanstd(d['value'][w, j]) for j in c]); diff = np.abs(d['raw'][np.ix_(r, c)] - d['value'][np.ix_(r, c)]) > .5 * sd; assert (diff & z['there'] == z['false']).all(), p                                             # false readings found again in the data
    runs.append(dict(quantity=q, winter=y, state=t.split(':')[1], known=z['known'], number=z['false'].sum(1), crps=z['scores'][:, 0].astype(float), review=d['review'][r, d['col'][t]], final=z['final'], y=z['Y'][48:], **({k: z[k] for k in z.files if k.startswith('certified|')} | dict(days=z['certified_days'], random=z['sample_random']) if 'certified_days' in z.files else {})))
print(len(runs), 'runs; every false reading found again in the data'); snow = [r for r in runs if r['quantity'] != 'air']
WHICH = dict(a=('trust', 1), b=('detector', 0), c=('told', 0), d=('trained', 1)); group = lambda r: (r['quantity'], r['winter'], r['state'])


def logs(s, least, R=snow, keep=lambda r: True, unit=group):
    G = defaultdict(list)
    for r in R:
        use = r['known'] & (r['number'] >= least) & keep(r)
        if use.any():
            G[unit(r)].append(math.log(r['crps'][0][use].mean() / r['crps'][NAMES.index(s)][use].mean()))
    return np.array([np.mean(v) for v in G.values()]), list(G)


def interval(x, level):
    h = stats.t.ppf(.5 + level / 2, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x)); return [math.exp(v) for v in (x.mean(), x.mean() - h, x.mean() + h)]


R, rng = {}, np.random.default_rng(0); show = lambda v: f'{v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]'
for k, (s, least) in WHICH.items():
    x, G = logs(s, least); v = interval(x, .99); u = A['ratio']['snow|' + ('false' if least else 'all')]['upt'][s]; assert max(abs(v[0] - u['ratio']), abs(v[1] - u['strict_lo']), abs(v[2] - u['strict_hi'])) < 1e-3, (v, u)
    out = {n: [math.exp(np.mean([e for e, g in zip(x, G) if g[i] != o])) for o in sorted({g[i] for g in G})] for i, n in enumerate(('quantity', 'winter', 'state'))}; flips = rng.choice([-1., 1.], (20000, len(x))); perm = float((1 + (np.abs(flips @ x / len(x)) >= abs(x.mean()) - 1e-15).sum()) / 20001)
    ok = interval(logs(s, least, keep=lambda r: r['review'] == 'A')[0], .95); one = interval(logs(s, least, unit=lambda r: id(r))[0], .95); st = interval(logs(s, least, unit=lambda r: r['state'])[0], .95)
    m = np.array([[c[j][use].mean() for j in (0, NAMES.index(s))] for r in snow for c, use in [(r['crps'], r['known'] & (r['number'] >= least))] if use.any()]).mean(0)
    R[k] = dict(against=s, ratio=v, p=float(stats.ttest_1samp(x, 0).pvalue), better=int((x < 0).sum()), groups=len(x), permutation=perm, median=math.exp(np.median(x)), left_out={n: [min(o), max(o)] for n, o in out.items()}, approved=ok, runs_equal=one, states=st, mean_crps=float(m[0] / m[1]))
    print(k, 'UPT /', s, show(v), f"P {R[k]['p']:.1e} better {R[k]['better']} of {len(x)} | permutation {perm:.5f} | median {R[k]['median']:.3f} |", ' '.join(f'without one {n} {min(o):.3f}-{max(o):.3f}' for n, o in out.items()), '| approved only', show(ok), '| runs equal', show(one), '| states as units', show(st), f"| ratio of the means {R[k]['mean_crps']:.3f}")
R['certified'] = {}
for al in ('0.05', '0.1'):
    for kk in (0, 1, 2):
        for name, S in (('snow', snow), ('air', [r for r in runs if r['quantity'] == 'air'])):
            G = defaultdict(list); within = []; miss = []; days = 0; few = []
            for r in S:
                if 'days' in r:
                    L, U = r[f'certified|{kk}|{al}']; t, use = r['y'][r['days']], r['random']; hit = ((t >= L) & (t <= U))[use]; G[group(r)].append(hit.mean()); n = r['number'][r['days']][use]; days += len(hit); within += [(~hit & (n <= kk)).mean()]; few += [(n > kk).mean()]
            x = np.array([np.mean(v) for v in G.values()]); h = stats.t.ppf(.975, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x)); v = [x.mean(), x.mean() - h, x.mean() + h]; b = A['certified'][f'{name}|random|any|{al}'][str(kk)]; assert abs(v[1] - b['lo']) < 1e-3 and abs(np.mean([np.mean(c) for g in G.values() for c in [g]]) - v[0]) < 1e-9
            R['certified'][f'{name}|{kk}|{al}'] = dict(groups=v, runs=b['cover'], days=days, missed_within=float(np.mean(within)), more_false=float(np.mean(few)), length=b['length'], empty=b['empty']); print('certified', name, 'k', kk, 'alpha', al, f"mean of the groups {100 * v[0]:.1f}% [{100 * v[1]:.1f}, {100 * v[2]:.1f}], mean of the runs {100 * b['cover']:.1f}%, {days} days, more than k false on {100 * np.mean(few):.1f}%, at most k false and missed {100 * np.mean(within):.2f}%, length {b['length']:.2f}")
R['approved_share'] = {f'{q} {y}': float(np.mean(np.concatenate([(r['review'] == 'A')[r['known']] for r in runs if r['quantity'] == q and r['winter'] == y]))) for q in D for y in (2023, 2024, 2025)}; print(R['approved_share'])
Path(a.out).write_text(json.dumps(R, indent=1))
