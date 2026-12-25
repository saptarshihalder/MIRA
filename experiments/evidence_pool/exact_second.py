"""The CRPS of the second test with all components of the mixtures. score_second.py keeps the 256 heaviest components of an answer. The answer of one
writer has 735. The mean of the reader's 16 answers has 227 and a free answer has 107, so they are not affected. Averages of three networks
(--networks all) have up to 2,199. Here the first window of every group and
its first queries are scored both ways, with the same imagined rows. Added after the scoring, as a check of the reported numbers.

    python exact_second.py --nets usgs_ny_f --out results/second/exact_usgs_ny_f.json
    python exact_second.py --summary <folder of these files> --out results/second/exact.json
"""
import argparse, json
from pathlib import Path
import numpy as np
import torch
import data
from complete import completed
from evaluate import load, pool_worlds, predict
from imagine import prune
from joint import absolute, escape, predictive
from score_second import LOST, NETWORKS
from train import take

ap = argparse.ArgumentParser(); ap.add_argument('--panels', default='second_panels'); ap.add_argument('--prefix', default='second_'); ap.add_argument('--nets', default=','.join(data.NETS)); ap.add_argument('--queries', type=int, default=4); ap.add_argument('--networks', default='s1,never'); ap.add_argument('--threads', type=int, default=1); ap.add_argument('--summary', default=''); ap.add_argument('--out', required=True); a = ap.parse_args(); torch.set_num_threads(a.threads)


def crps(P, y):
    """P: (weights, means, variances), each (N, C); y (N,)."""
    p, m, v = P; o = []
    for i in range(len(y)):
        d = absolute(m[i, :, None] - m[i, None], (v[i, :, None] + v[i, None]).sqrt()); o.append((p[i] * absolute(y[i] - m[i], v[i].sqrt())).sum() - .5 * p[i] @ d @ p[i])
    return torch.stack(o)


join = lambda *E: tuple(torch.cat([e[j] * (1 / len(E) if j == 0 else 1) for e in E], -1) for j in range(3))
if a.summary:
    R = [json.loads(p.read_text()) for p in sorted(Path(a.summary).glob('exact_*.json'))]; res = dict(windows=sum(r['windows'] for r in R), queries=sum(r['windows'] * r['queries'] for r in R), rows={})
    for s in R[0]['sums']:
        for k in map(str, LOST):
            v = np.concatenate([np.array(r['sums'][s][k]) for r in R]); q = np.log(v[:, 0] / v[:, 1]); res['rows'].setdefault(s, {})[k] = dict(ratio=float(np.exp(q.mean())), se=float(q.std(ddof=1) / len(q) ** .5), pooled=float(v[:, 0].sum() / v[:, 1].sum()))
        print(s.ljust(16), ' | '.join(f"{k}: {v['ratio']:.5f} +- {v['se']:.5f}, pooled {v['pooled']:.5f}" for k, v in res['rows'][s].items()))
    Path(a.out).write_text(json.dumps(res, indent=1)); print(res['windows'], 'windows', res['queries'], 'queries per number of lost sensors'); raise SystemExit
with torch.no_grad():
    M = {n: [[load(r)[0].eval() for r in x] for x in NETWORKS[n]] for n in a.networks.split(',')}; S, W, most = {}, 0, 0
    for net in a.nets.split(','):
        d = torch.load(Path(a.panels) / f'{a.prefix}{net}.pt', weights_only=False, map_location='cpu'); group = [k.split('|')[0] for k in d['pool']['keys']]; s = np.array(sorted({g: group.index(g) for g in group}.values())); p = data.panel_pool(d, torch.as_tensor(s)); W += len(s)
        for i in range(len(s)):
            b = take(p, slice(i, i + 1)); y, x = b['qy'][:, :a.queries], b['qx'][:, :a.queries]; b = b | dict(qx=x, qy=y)
            for n, (w, r) in M.items():
                Q = pool_worlds([m.write(b) for m in w]); g = torch.Generator().manual_seed(1000 + i)
                for k in LOST:
                    qm = torch.as_tensor(d['conds'][k][s[i:i + 1]], dtype=torch.float32)[:, :a.queries]; E = [escape(*predictive(Q, x, qm)[:3]), completed(r, Q, b, x, qm, 1 if k == 0 and bool(qm.all()) else 16, g, True), predict(r, b, x, qm)]
                    flat = [tuple(t.reshape(-1, t.shape[-1]).double() for t in e) for e in E]; full = [(l.exp() / l.exp().sum(-1, keepdim=True), m, v) for l, m, v in flat]; cut = [prune(*e, 256) for e in flat]; most = max([most] + [e[0].shape[-1] for e in full]); u = y.reshape(-1).double()
                    for t, c in (('writer', (0,)), ('imagined', (1,)), ('upt', (0, 1)), ('free', (2,))):
                        S.setdefault(f'{t}_{n}', {str(j): [] for j in LOST})[str(k)].append([float(crps(join(*[e[j] for j in c]), u).mean()) for e in (full, cut)])
        print(net, len(s), 'windows, largest number of components', most, flush=True)
    Path(a.out).write_text(json.dumps(dict(windows=W, queries=a.queries, sums=S)))
