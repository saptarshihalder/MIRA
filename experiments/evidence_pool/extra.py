"""Summaries of the further analyses: unseen failures (results/curve), the failure atlas (results/atlas) and the noise floors
(results/floor). Same groups and intervals as analyze.py.

    python extra.py --results results --out results/extra.json
"""
import argparse, json
from pathlib import Path
import numpy as np
import torch
from scipy import stats
import data
from analyze import files, interval, paired, ratio

ap = argparse.ArgumentParser(); ap.add_argument('--results', default='results'); ap.add_argument('--out', required=True); a = ap.parse_args(); R = Path(a.results); res = {}
KEYS = {n: [f'{n}|{k.split("|")[0]}' for k in torch.load(files(n)[1], weights_only=False)['pool']['keys']] for n in data.NETS}
G = np.array(sum(KEYS.values(), [])); gm = lambda v: float(np.mean([v[G == g].mean() for g in sorted(set(G))]))

# ------------------------------------------------ unseen failures: k = 0..10 sensors lost, equal training budgets
names = {'joint_one': ['o_joint'], 'plain_one': ['o_plain'], 'joint_any': ['a_full'], 'plain_any': ['a_plain']}
C = {}
for nm, rs in names.items():
    if not all((R / 'curve' / f'{r}__{files(n)[0]}.npz').exists() for r in rs for n in data.NETS):
        print('missing', nm); continue
    Z = {r: [np.load(R / 'curve' / f'{r}__{files(n)[0]}.npz') for n in data.NETS] for r in rs}
    for x in ('crps', 'bin'):
        C[nm, x] = np.stack([np.mean([np.concatenate([z[f'e{k}_{x}'] / (z['yscale'] if x == 'crps' else 1.) for z in Z[r]]) for r in rs], 0) for k in range(11)])
res['curve'] = {f'{nm}|{x}': [gm(v) for v in M] for (nm, x), M in C.items()}
for x in ('crps', 'bin'):
    for u, v in (('joint_one', 'plain_one'), ('joint_any', 'plain_any'), ('joint_one', 'joint_any'), ('plain_one', 'plain_any')):
        if (u, x) in C and (v, x) in C:
            res['curve'][f'{u}/{v}|{x}'] = [(ratio if x == 'crps' else lambda n, b, g: paired(b, n, g))(C[u, x][k], C[v, x][k], G) for k in range(11)]
    if ('joint_one', x) in C and ('plain_one', x) in C:                                    # growth of the loss from 1 (seen) to k (unseen) lost sensors
        res['curve'][f'growth|{x}'] = [paired(C['plain_one', x][k] - C['plain_one', x][1], C['joint_one', x][k] - C['joint_one', x][1], G) for k in range(11)]

# ------------------------------------------------ the failure atlas: forecast against realized cost of all 2^P patterns
P = data.P; lost = P - ((np.arange(2 ** P)[:, None] >> np.arange(P)) & 1).sum(1); F, Y, W, H = [], [], [], []
for n in data.NETS:
    f = R / 'atlas' / f'atlas__{files(n)[0]}.npz'
    if f.exists():
        z = np.load(f); F.append(z['pred'] - z['pred'][:, -1:]); Y.append(z['real'] - z['real'][:, -1:]); H.append((z['halves'] - z['halves'][:, :, -1:]).astype(float)); W += [f'{n}|{g}' for g in z['groups']]
if F:
    F, Y, W, H = np.concatenate(F).astype(float), np.concatenate(Y).astype(float), np.array(W), np.concatenate(H); use = lost > 0; r = {}; assert np.isfinite(F).all() and np.isfinite(Y).all()
    r['windows'] = len(F); q = np.quantile(F[:, use], np.linspace(0, 1, 13)); b = np.clip(np.searchsorted(q, F[:, use], side='right') - 1, 0, 11)
    r['bins'] = [[float(F[:, use][b == i].mean()), float(Y[:, use][b == i].mean())] for i in range(12)]
    cor = lambda U, V, s: np.array([stats.spearmanr(U[i, s], V[i, s]).statistic if np.ptp(U[i, s]) > 0 and np.ptp(V[i, s]) > 0 else 0. for i in range(len(U))]); rho = lambda s: cor(F, Y, s)
    grp = lambda v: interval([v[W == g].mean() for g in sorted(set(W))], .95)
    r['rank_all'] = grp(rho(use)); r['rank_by_lost'] = {str(k): grp(rho(lost == k)) for k in (1, 2, 3, 4, 6, 8)}
    # how well a cost can be measured at all: realized cost on one half of the queries against the other half, and the forecast against the same halves
    r['trial_by_lost'] = {str(k): grp(cor(H[:, 0], H[:, 1], s)) for k, s in (('all', use), *((k, lost == k) for k in (1, 2, 3, 4, 6, 8)))}
    r['half_by_lost'] = {str(k): grp((cor(F, H[:, 0], s) + cor(F, H[:, 1], s)) / 2) for k, s in (('all', use), *((k, lost == k) for k in (1, 2, 3, 4, 6, 8)))}
    r['mean_by_lost'] = {str(k): [float(np.mean([F[W == g][:, lost == k].mean() for g in sorted(set(W))])), float(np.mean([Y[W == g][:, lost == k].mean() for g in sorted(set(W))]))] for k in range(1, 12)}
    # worst and mildest tenth of the 165 patterns with three lost sensors, chosen by the forecast alone
    s = np.flatnonzero(lost == 3); o = F[:, s].argsort(1); m = len(s) // 10; t = lambda j: np.take_along_axis(Y[:, s], j, 1).mean(1)
    r['worst_tenth_3'], r['mildest_tenth_3'], r['mean_3'] = grp(t(o[:, -m:])), grp(t(o[:, :m])), grp(Y[:, s].mean(1)); r['oracle_worst_3'] = grp(np.sort(Y[:, s], 1)[:, -m:].mean(1))
    s = np.flatnonzero(lost == 1); r['worst_single'] = grp(np.take_along_axis(Y[:, s], F[:, s].argmax(1)[:, None], 1)[:, 0]); r['mean_single'] = grp(Y[:, s].mean(1)); res['atlas'] = r

# ------------------------------------------------ noise floor of the written density
for f in ('3e-4', '3e-3'):
    if all((R / 'floor' / f'upt{f}__{files(n)[0]}.npz').exists() for n in data.NETS):
        A = [np.load(R / 'floor' / f'upt{f}__{files(n)[0]}.npz') for n in data.NETS]; B = [np.load(R / 'test' / f'upt__{files(n)[0]}.npz') for n in data.NETS]; cat = lambda Z, k: np.concatenate([z[k] for z in Z])
        res[f'floor{f}'] = {f'{x}|{e}': (ratio(cat(A, f'e{e}_{x}'), cat(B, f'e{e}_{x}'), G) if x == 'crps' else paired(cat(B, f'e{e}_{x}'), cat(A, f'e{e}_{x}'), G)) for x in ('crps', 'bin', 'nll') for e in (0, 6)}
Path(a.out).write_text(json.dumps(res, indent=1)); print('written', a.out, list(res))
