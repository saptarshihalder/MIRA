"""The same reader with two writers, on development windows: does a better density of the readings help the reader? (Theorem 4)

    python score_second.py --panels dev_panels --prefix dev_ --nets usgs_ny,usgs_wa,dwd_p,aurn_pm25 --every 8 --out results/variants --networks \\
        '{"s1": [["runs/n_any"], ["runs/a_plain"]], "old": [["runs/a_full"], ["runs/a_plain"]], "none": [["runs/n_none"], ["runs/n_reader"]]}'
    python variants.py --folder results/variants --out results/variants.json

s1: writer with mosaic states; old: writer of the first design (Gaussian worlds only); both with the reader a_plain. none: writer and reader that were
trained without removed sensors. All networks have 3,000 training steps and never had a target sensor of these windows in training (--dev). CRPS
relative to the free answers of a_plain: geometric mean over the groups of network and period, with a 95% t interval.
"""
import argparse, json, math
from pathlib import Path
import numpy as np
from scipy import stats

ap = argparse.ArgumentParser(); ap.add_argument('--folder', default='results/variants'); ap.add_argument('--nets', default='usgs_ny,usgs_wa,dwd_p,aurn_pm25'); ap.add_argument('--out', required=True); a = ap.parse_args(); L, W = [], 0
for n in a.nets.split(','):
    d = np.load(Path(a.folder) / f'{n}.npz'); names, lost = [str(s) for s in d['systems']], [int(k) for k in d['lost']]; c = d['scores'][..., [str(m) for m in d['metrics']].index('crps')]; g = np.array([str(k).split('|')[0] for k in d['keys']]); W += len(g)      # (windows, lost, systems)
    for x in sorted(set(g)):
        m = c[g == x].mean(0); L.append(np.log(m / m[:, [names.index('free_s1')]]))
L = np.array(L); G = len(L); q = stats.t.ppf(.975, G - 1); res = dict(windows=W, groups=G, rows={})
for i, s in enumerate(names):
    for j, k in enumerate(lost):
        v = L[:, j, i]; h = q * v.std(ddof=1) / math.sqrt(G); res['rows'].setdefault(s, {})[str(k)] = dict(ratio=math.exp(v.mean()), lo=math.exp(v.mean() - h), hi=math.exp(v.mean() + h))
    print(s.ljust(14), ' | '.join(f"{k}: {v['ratio']:.3f} [{v['lo']:.3f}, {v['hi']:.3f}]" for k, v in res['rows'][s].items()))
Path(a.out).write_text(json.dumps(res, indent=1)); print(W, 'windows', G, 'groups')
