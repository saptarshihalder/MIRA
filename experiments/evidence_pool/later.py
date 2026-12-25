"""Queries after the calibration, on development windows. In training and in both tests, the 96 instants of a window are divided into calibration rows
and queries at random. In operation the calibration comes first. Here the same 96 instants are put in the order of time: the first 48 are the calibration
rows, the last 48 are the queries.

    python later.py --panels dev_panels --out <folder>                                       # <folder>/dev_<network>.pt
    python score_second.py --panels <folder> --prefix dev_ --nets usgs_ny,usgs_wa,dwd_p,aurn_pm25 --every 8 --out results/later --networks \\
        '{"s1": [["runs/n_any"], ["runs/a_plain"]], "none": [["runs/n_none"], ["runs/n_reader"]]}'
    python later.py --panels dev_panels --later <folder> --summary results/later --random results/variants --trained results/later_trained --out results/later.json

Networks, windows, instants and score as in variants.py, whose results are the reference with the random division. The first step draws the windows again
from the stored data and checks that the random division gives the stored windows. The summary compares every system with the free answers of a_plain
under the same division, and the CRPS of a_plain, in the units of the target, with its CRPS under the random division. 'shift' is the distance between the
mean targets of the queries and of the calibration rows, in calibration standard deviations (median over the windows).
results/later_trained: the same windows, scored with '{"l1": [["runs/l_joint"], ["runs/l_plain"]]}', the networks n_any and a_plain after further training on windows
whose calibration rows come before the queries (train.py --later). They are compared with the matched transformer l_plain, and with themselves before that training.
"""
import argparse, json, math
from pathlib import Path
import numpy as np
import torch
from scipy import stats
import data, devpanel, realdata_v9

NETS = 'usgs_ny,usgs_wa,dwd_p,aurn_pm25'; NS, NQ, LOST = data.NS, data.NQ, (0, 3, 6, 9); first = realdata_v9._episode


def ordered(rng, X, y, idx, support_missing):
    """realdata._episode with the same random numbers, but the 96 instants in the order of time."""
    pick = np.sort(rng.choice(idx, NS + NQ, replace=False)); x, yy = X[pick], y[pick]; nat = ~np.isnan(x); sm = nat[:NS] & (rng.random((NS, x.shape[1])) > support_missing)
    return x, yy, sm.astype(float), nat[NS:].astype(float)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--panels', default='dev_panels'); ap.add_argument('--nets', default=NETS); ap.add_argument('--later', default=''); ap.add_argument('--summary', default=''); ap.add_argument('--trained', default='', help='scores of the networks l_joint and l_plain'); ap.add_argument('--random', default='results/variants'); ap.add_argument('--out', required=True); a = ap.parse_args(); nets = a.nets.split(',')
    if not a.summary:
        out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
        for n in nets:
            old = torch.load(Path(a.panels) / f'dev_{n}.pt', weights_only=False, map_location='cpu'); sel = torch.as_tensor(np.asarray(old['sel'])); P = {}
            for k, f in (('random', first), ('later', ordered)):
                realdata_v9._episode = f; p = devpanel.build(n)[0]; P[k] = {x: v[sel] for x, v in p.items() if torch.is_tensor(v) and v.dim()} | dict(n=len(sel), keys=[p['keys'][i] for i in sel])
            assert P['random']['keys'] == old['pool']['keys'] == P['later']['keys'] and all(torch.equal(P['random'][k], old['pool'][k]) for k in ('sx', 'sy', 'sm', 'qx', 'qy', 'qnat')), 'the random division gives the stored windows'
            y = [torch.cat((P[k]['sy'], P[k]['qy']), 1).sort(1).values for k in P]; assert torch.equal(*y), 'the same 96 instants'
            torch.save(dict(pool=P['later'], conds={}), out / f'dev_{n}.pt'); print(n, len(sel), 'windows, the same instants in the order of time', flush=True)
        return
    folders = {'random': a.random, 'later': a.summary} | ({'trained': a.trained} if a.trained else {}); C, Q, U, net, W, shift = {}, {}, {}, [], 0, {}
    for n in nets:                                                                                   # C: CRPS, Q: coverage, U: CRPS in the units of the target; lists of (lost, systems), one per group
        ref = None
        for k, f in folders.items():
            d = np.load(Path(f) / f'{n}.npz'); S = [str(s) for s in d['systems']]; use = [S.index(f'{s}_{t}') for t in (('l1',) if k == 'trained' else ('s1', 'none')) for s in ('writer', 'upt', 'imagined', 'free', 'untied')]
            keys = [str(x) for x in d['keys']]; M = [str(m) for m in d['metrics']]; assert tuple(int(x) for x in d['lost']) == LOST; ref = ref or keys; assert keys == ref, 'the same windows'
            c, q = (d['scores'].astype(float)[..., M.index(m)][:, :, use] for m in ('crps', 'cov')); p = torch.load(Path(a.panels if k == 'random' else a.later) / f'dev_{n}.pt', weights_only=False, map_location='cpu')['pool']; i = [p['keys'].index(x) for x in keys]
            y = p['sy'].double().numpy()[i]; sd = np.maximum(y.std(1, ddof=1), 1e-4 * (1 + np.abs(y.mean(1)))); g = np.array([x.split('|')[0] for x in keys]); u = sorted(set(g)); names = [S[x] for x in use]
            shift.setdefault(k, {})[n] = float(np.median(np.abs(p['qy'].double().numpy()[i].mean(1) - y.mean(1)) / sd))
            for x in u:
                for V, v in ((C, c), (Q, q), (U, c * sd[:, None, None])):
                    V.setdefault(k, []).append(dict(zip(names, v[g == x].mean(0).T)))
        net += [n] * len(u); W += len(keys)
    G = len(net); t = stats.t.ppf(.975, G - 1); net = np.array(net); shift.pop('trained', None); res = dict(windows=W, groups=G, shift=shift)

    def ratios(title, rows):
        """Geometric mean over the groups of the ratio of two lists of group means, with a 95% interval; rows: (name, first, second)."""
        for name, x, y in rows:
            v = np.log(np.array(x)) - np.log(np.array(y)); m, h = v.mean(0), t * v.std(0, ddof=1) / math.sqrt(G); res.setdefault(title, {})[name] = {str(e): dict(ratio=math.exp(m[j]), lo=math.exp(m[j] - h[j]), hi=math.exp(m[j] + h[j])) for j, e in enumerate(LOST)}
            print(title[:16].ljust(17), name.ljust(14), ' | '.join(f"{e}: {r['ratio']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}]" for e, r in res[title][name].items()))
    col = lambda V, k, s: [g[s] for g in V[k]]
    for k in folders:
        b = 'free_l1' if k == 'trained' else 'free_s1'; ratios(k, [(s, col(C, k, s), col(C, k, b)) for s in C[k][0]])
        for s in C[k][0]:                                                                            # per network, and the coverage of the central 90% interval
            v, q = np.log(np.array(col(C, k, s))) - np.log(np.array(col(C, k, b))), np.array(col(Q, k, s))
            for n in nets:
                res.setdefault('networks', {}).setdefault(n, {}).setdefault(k, {})[s] = dict(ratio=np.exp(v[net == n].mean(0)).tolist(), cov=q[net == n].mean(0).tolist())
    ratios('later / random, units of the target', [(s, col(U, 'later', s), col(U, 'random', s)) for s in U['later'][0]])
    for k in folders:                                                                                # both systems under every condition, divided by the matched transformer with the random division
        ratios(f'{k} / matched random, units of the target', [(s, col(U, k, s), col(U, 'random', 'free_s1')) for s in U[k][0] if s[:4] in ('free', 'upt_') and not s.endswith('none')])
    if a.trained:
        ratios('trained / later', [(s, col(C, 'trained', s), col(C, 'later', s.replace('_l1', '_s1'))) for s in C['trained'][0]])
    Path(a.out).write_text(json.dumps(res, indent=1)); print(W, 'windows', G, 'groups')

if __name__ == '__main__':
    main()
