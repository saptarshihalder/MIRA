"""Queries after the calibration, on development windows. In training and in both tests, the 96 instants of a window are divided into calibration rows
and queries at random. In operation the calibration comes first. Here the same 96 instants are put in the order of time: the first 48 are the calibration
rows, the last 48 are the queries.

    python later.py --panels dev_panels --out <folder>                                       # <folder>/dev_<network>.pt
    python score_second.py --panels <folder> --prefix dev_ --nets usgs_ny,usgs_wa,dwd_p,aurn_pm25 --every 8 --out results/later --networks \\
        '{"s1": [["runs/n_any"], ["runs/a_plain"]], "none": [["runs/n_none"], ["runs/n_reader"]]}'
    python later.py --panels dev_panels --later <folder> --summary results/later --random results/variants --out results/later.json

Networks, windows, instants and score as in variants.py, whose results are the reference with the random division. The first step draws the windows again
from the stored data and checks that the random division gives the stored windows. The summary compares every system with the free answers of a_plain
under the same division, and the CRPS of a_plain, in the units of the target, with its CRPS under the random division. 'shift' is the distance between the
mean targets of the queries and of the calibration rows, in calibration standard deviations (median over the windows).
"""
import argparse, json, math
from pathlib import Path
import numpy as np
import torch
from scipy import stats
import data, devpanel, realdata_v9

NETS = 'usgs_ny,usgs_wa,dwd_p,aurn_pm25'; NS, NQ = data.NS, data.NQ; first = realdata_v9._episode


def ordered(rng, X, y, idx, support_missing):
    """realdata._episode with the same random numbers, but the 96 instants in the order of time."""
    pick = np.sort(rng.choice(idx, NS + NQ, replace=False)); x, yy = X[pick], y[pick]; nat = ~np.isnan(x); sm = nat[:NS] & (rng.random((NS, x.shape[1])) > support_missing)
    return x, yy, sm.astype(float), nat[NS:].astype(float)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--panels', default='dev_panels'); ap.add_argument('--nets', default=NETS); ap.add_argument('--later', default=''); ap.add_argument('--summary', default=''); ap.add_argument('--random', default='results/variants'); ap.add_argument('--out', required=True); a = ap.parse_args(); nets = a.nets.split(',')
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
    L, D, W, shift = [], [], 0, {}
    for n in nets:
        c, u = {}, {}
        for k, f, q in (('random', a.random, a.panels), ('later', a.summary, a.later)):
            d = np.load(Path(f) / f'{n}.npz'); names = [str(s) for s in d['systems']]; use = [names.index(f'{s}_{t}') for t in ('s1', 'none') for s in ('writer', 'upt', 'imagined', 'free', 'untied')]; keys = [str(x) for x in d['keys']]; lost = [int(x) for x in d['lost']]
            c[k] = d['scores'].astype(float)[..., [str(m) for m in d['metrics']].index('crps')][:, :, use]; p = torch.load(Path(q) / f'dev_{n}.pt', weights_only=False, map_location='cpu')['pool']; i = [p['keys'].index(x) for x in keys]
            y = p['sy'].double().numpy()[i]; sd = np.maximum(y.std(1, ddof=1), 1e-4 * (1 + np.abs(y.mean(1)))); u[k] = c[k] * sd[:, None, None]; shift.setdefault(k, {})[n] = float(np.median(np.abs(p['qy'].double().numpy()[i].mean(1) - y.mean(1)) / sd)); c['keys'] = c.get('keys', keys); assert c['keys'] == keys, 'the same windows'
        names = [names[i] for i in use]; g = np.array([x.split('|')[0] for x in keys]); W += len(g)
        for x in sorted(set(g)):
            L.append(np.log([c[k][g == x].mean(0) for k in ('random', 'later')])); D.append(np.log(u['later'][g == x].mean(0) / u['random'][g == x].mean(0)))
    L, D = np.array(L), np.array(D); G = len(L); q = stats.t.ppf(.975, G - 1); b = names.index('free_s1'); res = dict(windows=W, groups=G, shift=shift)                       # L (groups, division, lost, systems)
    rows = {k: [(s, L[:, j, :, i] - L[:, j, :, b]) for i, s in enumerate(names)] for j, k in enumerate(('random', 'later'))} | {'later / random, units of the target': [(s, D[:, :, i]) for i, s in enumerate(names)]}
    for k, r in rows.items():
        for s, v in r:
            m, h = v.mean(0), q * v.std(0, ddof=1) / math.sqrt(G); res.setdefault(k, {})[s] = {str(e): dict(ratio=math.exp(m[j]), lo=math.exp(m[j] - h[j]), hi=math.exp(m[j] + h[j])) for j, e in enumerate(lost)}
            print(k[:14].ljust(15), s.ljust(14), ' | '.join(f"{e}: {t['ratio']:.3f} [{t['lo']:.3f}, {t['hi']:.3f}]" for e, t in res[k][s].items()))
    Path(a.out).write_text(json.dumps(res, indent=1)); print(W, 'windows', G, 'groups')


if __name__ == '__main__':
    main()
