"""How well does a density fill in lost readings? The second term of the bound of Theorem 4, on development windows.

The bound contains the excess loss of Q(lost readings | surviving readings). It cannot be measured, because the true law is unknown, but the difference
between two densities can: the unknown entropy cancels. Printed and stored: the mean of -log Q(u | x_S) per lost reading, for the densities of variants.py.

    python fill_in.py --panels dev_panels --nets usgs_ny --every 8 --out results/variants/fill_in/usgs_ny.npz
    python fill_in.py --summary results/variants/fill_in --out results/variants/fill_in.json
"""
import argparse, json, math
from pathlib import Path
import numpy as np
from scipy import stats

LOST, RUNS = (3, 6, 9), {'s1': 'runs/n_any', 'old': 'runs/a_full', 'normal': 'closed'}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--panels', default='dev_panels'); ap.add_argument('--nets', default='usgs_ny', help='one network'); ap.add_argument('--every', type=int, default=8); ap.add_argument('--threads', type=int, default=1); ap.add_argument('--summary', default=''); ap.add_argument('--out', required=True); a = ap.parse_args()
    if a.summary:
        L = []
        for p in sorted(Path(a.summary).glob('*.npz')):
            d = np.load(p); g = np.array([str(k).split('|')[0] for k in d['keys']]); L += [d['loss'][g == x].mean(0) for x in sorted(set(g))]
        L = np.array(L); G = len(L); q = stats.t.ppf(.975, G - 1); res = dict(groups=G, rows={})
        for i, n in enumerate(RUNS):
            v = L[:, i] - L[:, 0]; h = q * v.std(0, ddof=1) / math.sqrt(G); res['rows'][n] = {str(k): dict(loss=float(L[:, i, j].mean()), more=float(v[:, j].mean()), half=float(h[j]), median=float(np.median(v[:, j])), worse=int((v[:, j] > 0).sum())) for j, k in enumerate(LOST)}
            print(n.ljust(7), ' | '.join(f"{k}: {t['loss']:.3f}, more than s1 {t['more']:.3f} +- {t['half']:.3f}, median {t['median']:.3f}, worse in {t['worse']} of {G}" for k, t in res['rows'][n].items()))
        Path(a.out).write_text(json.dumps(res, indent=1)); return
    import torch
    import data
    from evaluate import load, nested_masks, pool_worlds
    from joint import predictive
    from train import take
    torch.set_num_threads(a.threads); M = [load(r)[0].eval() for r in RUNS.values()]; d = torch.load(Path(a.panels) / f'dev_{a.nets}.pt', weights_only=False, map_location='cpu'); s = np.arange(d['pool']['n'])[::a.every]
    p = data.panel_pool(d, torch.as_tensor(s)); K = nested_masks(p['qnat']); R = []                                                   # the same failures as in score_second.py
    with torch.no_grad():
        for i in range(0, len(s), 8):
            b = take(p, slice(i, i + 8)); r = []
            for m in M:
                w = pool_worlds([m.write(b)]); full = predictive(w, b['qx'], b['qnat'])[3]                                              # log Q of all present readings
                r.append(torch.stack([(predictive(w, b['qx'], K[k][i:i + 8])[3] - full).sum(1) / (b['qnat'] - K[k][i:i + 8]).sum((1, 2)).clamp_min(1) for k in LOST], 1))
            R.append(torch.stack(r, 1).numpy())
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); np.savez_compressed(a.out, loss=np.concatenate(R), densities=np.array(list(RUNS)), lost=np.array(LOST), keys=np.array([d['pool']['keys'][j] for j in s])); print(a.nets, len(s), 'windows', flush=True)


if __name__ == '__main__':
    main()
