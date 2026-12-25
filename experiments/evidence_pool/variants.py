"""The same reader with several densities, on development windows: does a better density of the readings help the reader? (Theorem 4)

    python score_second.py --panels dev_panels --prefix dev_ --nets usgs_ny,usgs_wa,dwd_p,aurn_pm25 --every 8 --out results/variants --networks \\
        '{"s1": [["runs/n_any"], ["runs/a_plain"]], "old": [["runs/a_full"], ["runs/a_plain"]], "none": [["runs/n_none"], ["runs/n_reader"]]}'
    python score_second.py (the same windows) --out results/variants/gaussian --networks '{"normal": [["closed"], ["runs/a_plain"]]}'
    python score_second.py (the same windows) --samples 64 --top 640 --chunk 4 --pairs 32 --out results/variants/rows64 --networks '{"s1": [["runs/n_any"], ["runs/a_plain"]]}'
    python score_second.py (the same windows) --out results/variants/larger --networks '{"b1": [["runs/n_any"], ["runs/b_plain"]]}'
    python variants.py --folder results/variants --out results/variants.json

s1: writer with mosaic states; old: writer of the first design (Gaussian worlds only); both with the reader a_plain. none: writer and reader that were
trained without removed sensors. normal: the closed-form Gaussian model of the window in place of a writer. s1x64: as s1, with 64 instead of 16 imagined
rows; the last lines compare the two. b1: as s1, with the matched transformer b_plain, which has eight instead of four blocks, as the reader; free_b1 are its
free answers, and the lines after the table divide UPT by them. All networks have 3,000 training steps and never had a target sensor of these windows in training (--dev). CRPS
relative to the free answers of a_plain: geometric mean over the groups of network and period, with a 95% t interval.
"""
import argparse, json, math
from pathlib import Path
import numpy as np
from scipy import stats

ap = argparse.ArgumentParser(); ap.add_argument('--folder', default='results/variants'); ap.add_argument('--nets', default='usgs_ny,usgs_wa,dwd_p,aurn_pm25'); ap.add_argument('--out', required=True); a = ap.parse_args(); L, W = [], 0
for n in a.nets.split(','):
    names, C, keys = [], [], None
    for sub, end in (('', ''), ('gaussian', ''), ('larger', ''), ('rows64', 'x64')):
        p = Path(a.folder) / sub / f'{n}.npz'
        if p.exists():
            d = np.load(p); keys = d['keys'] if keys is None else keys; lost = [int(k) for k in d['lost']]; assert (d['keys'] == keys).all()
            names += [str(s) + end for s in d['systems']]; C.append(d['scores'][..., [str(m) for m in d['metrics']].index('crps')])
    c = np.concatenate(C, 2); g = np.array([str(k).split('|')[0] for k in keys]); W += len(g)                                    # (windows, lost, systems)
    for s in names:                                                                                                             # the same reader, windows and lost sensors everywhere
        assert not s.startswith('free_') or s in ('free_none', 'free_b1') or np.array_equal(c[..., names.index(s)], c[..., names.index('free_s1')]), s
    if 'writer_b1' in names:                                                                                                    # the same writer: the same windows, queries and lost sensors
        assert np.allclose(c[..., names.index('writer_b1')], c[..., names.index('writer_s1')], rtol=1e-4, atol=1e-7)
    for x in sorted(set(g)):
        m = c[g == x].mean(0); L.append(np.log(m / m[:, [names.index('free_s1')]]))
L = np.array(L); G = len(L); q = stats.t.ppf(.975, G - 1); res = dict(windows=W, groups=G, rows={})
for i, s in enumerate(names):
    for j, k in enumerate(lost):
        v = L[:, j, i]; h = q * v.std(ddof=1) / math.sqrt(G); res['rows'].setdefault(s, {})[str(k)] = dict(ratio=math.exp(v.mean()), lo=math.exp(v.mean() - h), hi=math.exp(v.mean() + h))
    print(s.ljust(14), ' | '.join(f"{k}: {v['ratio']:.3f} [{v['lo']:.3f}, {v['hi']:.3f}]" for k, v in res['rows'][s].items()))
for s in ('upt_s1', 'upt_b1') * ('free_b1' in names):                                                                          # divided by one matched transformer with about as many weights as UPT
    for j, k in enumerate(lost):
        v = L[:, j, names.index(s)] - L[:, j, names.index('free_b1')]; h = q * v.std(ddof=1) / math.sqrt(G); res.setdefault('larger', {}).setdefault(s, {})[str(k)] = dict(ratio=math.exp(v.mean()), lo=math.exp(v.mean() - h), hi=math.exp(v.mean() + h), better=int((v < 0).sum()))
    print(f'{s} / free_b1'.ljust(24), ' | '.join(f"{k}: {v['ratio']:.3f} [{v['lo']:.3f}, {v['hi']:.3f}]" for k, v in res['larger'][s].items()))
for s in ('upt', 'imagined'):
    if f'{s}_s1x64' in names:
        for j, k in enumerate(lost):
            v = L[:, j, names.index(f'{s}_s1x64')] - L[:, j, names.index(f'{s}_s1')]; h = q * v.std(ddof=1) / math.sqrt(G); res.setdefault('rows64', {}).setdefault(s, {})[str(k)] = dict(ratio=math.exp(v.mean()), lo=math.exp(v.mean() - h), hi=math.exp(v.mean() + h))
        print(f'{s}: 64 / 16 rows'.ljust(24), ' | '.join(f"{k}: {v['ratio']:.4f} [{v['lo']:.4f}, {v['hi']:.4f}]" for k, v in res['rows64'][s].items()))
Path(a.out).write_text(json.dumps(res, indent=1)); print(W, 'windows', G, 'groups')
