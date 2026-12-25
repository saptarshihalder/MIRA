"""Failures in groups, on development windows. Both tests remove sensors at random, and anew for every query. Real failures often hit similar
sensors together and last for a while. Here all queries of a window lose the same sensors, in one of two orders:

    best     the sensors with the highest absolute correlation with the target over the calibration rows are lost first
    block    a sensor drawn at random is lost together with the sensors whose readings are correlated most with its own

    python outages.py --panels dev_panels --out <folder>             # the same windows with these failures: <folder>/best and <folder>/block
    python score_second.py --panels <folder>/best --prefix dev_ --nets usgs_ny,usgs_wa,dwd_p,aurn_pm25 --every 8 --out results/outages/best --networks \\
        '{"s1": [["runs/n_any"], ["runs/a_plain"]], "none": [["runs/n_none"], ["runs/n_reader"]]}'               (and the same for block)
    python outages.py --summary results/outages --random results/variants --out results/outages.json

Networks as in variants.py: s1 was trained with up to eight randomly lost sensors, none without removed sensors; 3,000 steps, no target sensor of these
windows in training. CRPS relative to the free answers of a_plain under the same failures: geometric mean over the groups of network and period.
"""
import argparse, json, math
from pathlib import Path
import numpy as np
from scipy import stats

LOST, KINDS = (0, 3, 6, 9), ('best', 'block'); NETS = 'usgs_ny,usgs_wa,dwd_p,aurn_pm25'


def correlation(a, b, m):
    """Absolute correlation over the rows with m = 1; a, b, m (windows, rows, sensors)."""
    n = m.sum(1).clip(1); u, v = (np.where(m > 0, x, 0) for x in (a, b)); u, v = (np.where(m > 0, x - (x.sum(1) / n)[:, None], 0) for x in (u, v))
    return np.abs((u * v).sum(1)) / np.sqrt((u * u).sum(1) * (v * v).sum(1)).clip(1e-12)


def masks(pool, kind, seed=77):
    x, m, y, nat = (pool[k].double().numpy() for k in ('sx', 'sm', 'sy', 'qnat')); N, _, P = m.shape; g = np.random.default_rng(seed)
    if kind == 'best':
        s = correlation(x, np.broadcast_to(y[..., None], x.shape), m)
    else:
        c = g.integers(P, size=N); w = np.arange(N); s = correlation(x, np.broadcast_to(x[w, :, c][..., None], x.shape), m * m[w, :, c][..., None]); s[w, c] = 2
    r = (-(s + 1e-9 * g.random(s.shape))).argsort(-1).argsort(-1)[:, None] + 100 * (1 - nat); rank = r.argsort(-1).argsort(-1); left = (nat.sum(-1) - 1).clip(0)      # one reading always stays
    return {k: nat * (rank >= np.minimum(k, left)[..., None]) for k in LOST}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--panels', default='dev_panels'); ap.add_argument('--nets', default=NETS); ap.add_argument('--summary', default=''); ap.add_argument('--random', default='results/variants'); ap.add_argument('--out', required=True); a = ap.parse_args()
    if not a.summary:
        import torch
        for n in a.nets.split(','):
            d = torch.load(Path(a.panels) / f'dev_{n}.pt', weights_only=False, map_location='cpu')
            for kind in KINDS:
                M = masks(d['pool'], kind); f = Path(a.out) / kind; f.mkdir(parents=True, exist_ok=True); torch.save(dict(pool=d['pool'], conds=M), f / f'dev_{n}.pt'); print(n, kind, {k: round(float(v.sum(-1).mean()), 2) for k, v in M.items()})
        return
    res, same = {}, {}
    for kind in ('random', *KINDS):
        L = []
        for n in a.nets.split(','):
            d = np.load((Path(a.random) if kind == 'random' else Path(a.summary) / kind) / f'{n}.npz'); names = [str(s) for s in d['systems']]; use = [names.index(f'{s}_{k}') for k in ('s1', 'none') for s in ('writer', 'upt', 'imagined', 'free', 'untied')]
            assert tuple(int(k) for k in d['lost']) == LOST; c = d['scores'][..., [str(m) for m in d['metrics']].index('crps')][:, :, use]; g = np.array([str(k).split('|')[0] for k in d['keys']]); L += [c[g == x].mean(0) for x in sorted(set(g))]
            v = (list(d['keys']), c[:, 0, use.index(names.index('free_s1'))]); w = same.setdefault(n, v); assert v[0] == w[0] and np.array_equal(v[1], w[1]), 'the same windows, and the same answers when nothing is lost'
        names = [names[i] for i in use]; L = np.log(np.array(L)); G = len(L); q = stats.t.ppf(.975, G - 1); b = names.index('free_s1'); res[kind] = dict(groups=G, rows={})
        for name, v in [(s, L[:, :, i] - L[:, :, b]) for i, s in enumerate(names)] + [('free_s1 / no failure', L[:, :, b] - L[:, :1, b])]:
            h = q * v.std(0, ddof=1) / math.sqrt(G); m = v.mean(0); res[kind]['rows'][name] = {str(k): dict(ratio=math.exp(m[j]), lo=math.exp(m[j] - h[j]), hi=math.exp(m[j] + h[j])) for j, k in enumerate(LOST)}
            print(kind.ljust(7), name.ljust(22), ' | '.join(f"{k}: {t['ratio']:.3f} [{t['lo']:.3f}, {t['hi']:.3f}]" for k, t in res[kind]['rows'][name].items()))
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
