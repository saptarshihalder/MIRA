"""Second computation of the statistics of the fourth test from the stored scores (written before the scoring): pandas instead of the loops of score_fourth.py.

    python check_fourth.py --out results/fourth        prints the same table as score_fourth.py stats and the largest difference to stats.json
"""
import argparse, glob, json, math, os
import numpy as np, pandas as pd
from scipy import stats

ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); a = ap.parse_args(); ref = json.load(open(f'{a.out}/stats.json')); worst = 0.
for design in ('mix', 'later', 'roll'):
    rows = []
    for f in sorted(glob.glob(f'{a.out}/upt_{design}_*.npz')):
        net = os.path.basename(f)[len(f'upt_{design}_'):-4]; u, p = np.load(f), np.load(f'{a.out}/tabpfn_{design}_{net}.npz')
        for c, k in enumerate((0, 3, 6, 9)): rows += [dict(net=net, period=g, lost=k, upt=x, tab=y) for g, x, y in zip(u['keys'], u['crps'][:, c], p['crps'][:, c])]
    if not rows: continue
    d = pd.DataFrame(rows).groupby(['lost', 'net', 'period'])[['upt', 'tab']].mean(); d['log'] = np.log(d['upt'] / d['tab'])
    for k, g in d.groupby(level='lost'):
        x = g['log'].to_numpy(); h = stats.t.ppf(1 - .05 / 24, len(x) - 1) * np.std(x, ddof=1) / math.sqrt(len(x)); r = [math.exp(x.mean()), math.exp(x.mean() - h), math.exp(x.mean() + h)]
        s = ref[design]['lost'][str(k)]; worst = max(worst, *(abs(v - s[n]) for v, n in zip(r, ('ratio', 'low', 'high'))))
        print(f'{design} {k} lost: %.3f [%.3f, %.3f], %d groups, %d better' % (*r, len(x), (x < 0).sum()))
print('largest difference to stats.json: %.2e' % worst)
