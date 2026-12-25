"""Theorem 4 for predictors that are not networks, on development windows (added after the design was fixed; no choice depends on it).

Three ordinary predictors are fitted to the 48 calibration rows of every window: Bayesian linear regression, a random forest and a Gaussian
process. The fourth predictor is TabICLv2, an openly available foundation model for tables that receives the calibration rows as its context
(--kinds tabicl; needs the package tabicl 2.2.1). Each of them needs all 11 readings. When sensors are lost, four ways to go on are compared on the same queries:
    imagined   16 complete rows per query from the density of the writer (equation 4 of the paper), answers averaged
    mean       every lost reading is replaced by the mean of its calibration readings
    ridge      every lost reading is replaced by its prediction from the surviving ones, a ridge regression on the calibration rows
    refit      a new predictor is fitted for every query, to the surviving sensors only (for TabICLv2: a new context)
Missing cells of the calibration table are filled once, for all ways alike, by one draw of the writer's density given the other readings and
the target of the row. The answer of a predictor is a Gaussian, for the forest with the out-of-bag error as its variance; TabICLv2 returns 999
quantiles. The kind upt holds, on the same queries, the writer alone, the reader with imagined readings, UPT, and the free answers of the reader.

    python readers.py --net usgs_ny --folder dev_panels --every 8 --kinds linear,forest,process --out results/readers/simple_usgs_ny_0.npz
    python readers.py --net usgs_ny --folder dev_panels --every 24 --queries 6 --kinds tabicl,upt --out results/readers/tabicl_usgs_ny_0.npz
    python readers.py --summary results/readers --out results/readers.json
"""
import argparse, json, math, time, warnings
from pathlib import Path
import numpy as np
import torch
import data
from complete import completed, fill
from evaluate import load, nested_masks, predict
from joint import crps, escape, mix_logpdf, predictive
from mosaic import snap, step
from train import take

LOST, WAYS, KINDS = (0, 3, 6, 9), ('imagined', 'mean', 'ridge', 'refit'), ('linear', 'forest', 'process')
UPT = ('writer', 'imagined', 'upt', 'free')                                  # the four columns of the kind upt

LOADED = {}


def fit(kind, X, y, seed=0):
    """Predictor: rows -> (mean, variance) of a Gaussian, or (quantiles, None)."""
    if kind == 'tabicl' and X.shape[1]:
        from tabicl import TabICLRegressor
        if not LOADED:                                                         # the weights are read from the disk once, not for every fit
            load = TabICLRegressor._load_model

            def once(self):
                if not LOADED:
                    load(self); LOADED.update({k: getattr(self, k) for k in ('model_path_', 'model_', 'model_config_')})
                for k, v in LOADED.items():
                    setattr(self, k, v)
            TabICLRegressor._load_model = once
        r = TabICLRegressor(device=DEVICE, n_jobs=1).fit(X, y); return lambda Z: (r.predict(Z, output_type='raw_quantiles'), None)
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
    from sklearn.linear_model import BayesianRidge
    if X.shape[1] == 0:
        m, v = y.mean(), y.var(ddof=1) * (1 + 1 / len(y)); return lambda Z: (np.full(len(Z), m), np.full(len(Z), v))
    if kind == 'forest':
        r = RandomForestRegressor(100, min_samples_leaf=2, max_features=1 / 3, oob_score=True, random_state=seed, n_jobs=1).fit(X, y); e = r.oob_prediction_ - y; v = max(np.nanmean(e ** 2), 1e-6); return lambda Z: (r.predict(Z), np.full(len(Z), v))
    if kind == 'linear':
        r = BayesianRidge().fit(X, y)
    else:
        r = GaussianProcessRegressor(ConstantKernel(1., (.05, 50.)) * RBF(3., (.3, 100.)) + WhiteKernel(.1, (1e-5, 2.)), normalize_y=False, n_restarts_optimizer=0).fit(X, y)

    def go(Z):
        m, s = r.predict(Z, return_std=True); return m, np.maximum(s ** 2, 1e-6)
    return go


def points(x, y):
    """CRPS of the empirical distribution of the points x (Q, N) at y (Q,)."""
    x = np.sort(np.asarray(x, float), 1); n = x.shape[1]; return np.abs(x - y[:, None]).mean(1) - ((2 * np.arange(1, n + 1) - n - 1) * x).sum(1) / n ** 2


def score(o, y, k=1):
    """Mean CRPS of answers for the queries y, each the average over k consecutive rows."""
    if o[1] is None:
        return points(np.asarray(o[0]).reshape(len(y), -1), y).mean()
    m, v = (torch.as_tensor(np.asarray(t)).reshape(len(y), k) for t in o); return crps(torch.full(m.shape, -math.log(k), dtype=torch.float64), m, v, torch.as_tensor(y)).mean().item()


def ridge(X, x, m, lam=1.):
    """Lost readings of the query rows x (Q, P) with masks m, predicted one row at a time from the surviving readings; X: complete calibration rows."""
    c = X.mean(0); Z = X - c; out = np.where(m > 0, x, 0.)
    for q in range(len(x)):
        a, l = m[q] > 0, m[q] == 0
        if l.any():
            out[q, l] = c[l] + ((x[q, a] - c[a]) @ np.linalg.solve(Z[:, a].T @ Z[:, a] + lam * np.eye(a.sum()), Z[:, a].T @ Z[:, l]) if a.any() else 0.)
    return out


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--net', default=''); ap.add_argument('--folder', default='dev_panels'); ap.add_argument('--writer', default='runs/n_any'); ap.add_argument('--every', type=int, default=8); ap.add_argument('--queries', type=int, default=3, help='every so many queries'); ap.add_argument('--part', default='0/1'); ap.add_argument('--samples', type=int, default=16); ap.add_argument('--limit', type=int, default=0); ap.add_argument('--kinds', default='linear,forest,process'); ap.add_argument('--reader', default='runs/a_plain', help='for the kind upt'); ap.add_argument('--device', default='cpu'); ap.add_argument('--summary', default=''); ap.add_argument('--out', required=True); a = ap.parse_args()
    if a.summary:
        return summary(a)
    global DEVICE
    DEVICE = a.device; kinds = a.kinds.split(','); warnings.filterwarnings('ignore'); torch.set_num_threads(1); W, N = (load(r)[0].eval() for r in (a.writer, a.reader)); d = torch.load(Path(a.folder) / f'dev_{a.net}.pt', weights_only=False, map_location='cpu'); s = np.arange(d['pool']['n'])[::a.every]; i, n = map(int, a.part.split('/')); s = s[i::n][:a.limit or None]; p = data.panel_pool(d, torch.as_tensor(s)); R, t0 = [], time.time(); masks = nested_masks(p['qnat'])
    for j in range(len(s)):
        b = take(p, slice(j, j + 1)); w = W.write(b); g = torch.Generator().manual_seed(1000 + int(s[j])); h = step(b['sx'], b['sm']); C = fill(w, b['sx'], b['sm'], 64, g, False)[0]                       # (48, 64, P): candidates for the calibration rows
        y = b['sy'][0]; e = mix_logpdf(*(t[0] for t in escape(*predictive(w, C.reshape(1, -1, data.P), torch.ones(1, C.shape[0] * 64, data.P))[:3])), y.repeat_interleave(64)).reshape(-1, 64); X = C[torch.arange(len(C)), torch.multinomial(torch.softmax(e.double(), 1), 1, generator=g)[:, 0]].double().numpy(); y = y.double().numpy()
        z = slice(None, None, a.queries); qx, qy = b['qx'][:, z], b['qy'][0, z].double().numpy(); O = np.zeros((len(LOST), len(kinds), len(WAYS))); P = {k: fit(k, X, y) for k in kinds if k != 'upt'}; c = X.mean(0)
        for l, k in enumerate(LOST):
            m = masks[k][j:j + 1, z]; Z = snap(fill(w, qx, m, a.samples, g).reshape(1, -1, data.P), b, h)[0].double().numpy(); x, mm = qx[0].double().numpy(), m[0].double().numpy(); fixed = (np.where(mm > 0, x, c), ridge(X, x, mm))
            for r, kind in enumerate(kinds):
                if kind == 'upt':
                    E = [escape(*predictive(w, qx, m)[:3]), completed([N], w, b, qx, m, a.samples, g, True), predict([N], b, qx, m)]; E.insert(2, tuple(torch.cat([t - math.log(2) if q == 0 else t for t in v], -1) for q, v in enumerate(zip(E[0], E[1])))); O[l, r] = [crps(*(t[0].double() for t in v), torch.as_tensor(qy)).mean().item() for v in E]; continue
                O[l, r, :3] = [score(P[kind](Z), qy, a.samples), *(score(P[kind](v), qy) for v in fixed)]
                if mm.all():
                    O[l, r, 3] = O[l, r, 1]; continue
                f = [fit(kind, X[:, mm[q] > 0], y)(x[q:q + 1, mm[q] > 0]) for q in range(len(x))]; O[l, r, 3] = np.mean([score(t, qy[q:q + 1]) for q, t in enumerate(f)])
        R.append(O)
        if a.limit:
            print(j, f'{time.time() - t0:.0f}s', np.round(np.mean(R, 0), 3).tolist(), flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); np.savez_compressed(a.out, crps=np.stack(R), keys=np.array([d['pool']['keys'][k] for k in s]), lost=np.array(LOST), kinds=np.array(kinds), ways=np.array(WAYS)); print(a.net, a.part, len(R), 'windows', f'{time.time() - t0:.0f}s')


def summary(a):
    """One file per set of kinds, <folder>/<set>_<network>_<part>.npz. Ratios are geometric means over the groups of network and period, with 95% t intervals."""
    from scipy import stats
    D, res = {}, dict(rows={}, sets={})
    for f in sorted(Path(a.summary).glob('*.npz')):
        D.setdefault(f.name.split('_')[0], []).append((f.name.split('_', 1)[1].rsplit('_', 1)[0], np.load(f)))

    def rows(L, kind, r, pairs):
        q = stats.t.ppf(.975, len(L) - 1)
        for name, x, y in pairs:
            o = {}
            for l, k in enumerate(LOST):
                v = L[:, l, r, x] - L[:, l, r, y]; h = q * v.std(ddof=1) / math.sqrt(len(L)); o[str(k)] = dict(ratio=math.exp(v.mean()), lo=math.exp(v.mean() - h), hi=math.exp(v.mean() + h))
            res['rows'][f'{kind} {name}'] = o; print(f'{kind} {name}'.ljust(26), ' | '.join(f"{k}: {v['ratio']:.3f} [{v['lo']:.3f}, {v['hi']:.3f}]" for k, v in o.items()))
    for name, v in D.items():
        L, n, kinds = [], 0, [str(k) for k in v[0][1]['kinds']]
        for net in sorted({x for x, _ in v}):
            c = np.concatenate([d['crps'] for x, d in v if x == net]); g = np.array([str(k).split('|')[0] for x, d in v if x == net for k in d['keys']]); n += len(g); L += [np.log(c[g == x].mean(0)) for x in sorted(set(g))]
        L = np.array(L); res['sets'][name] = dict(windows=n, groups=len(L), kinds=kinds, networks=sorted({x for x, _ in v}))
        for r, k in enumerate(kinds):
            rows(L, k, r, [('imagined/free', 1, 3), ('writer/free', 0, 3), ('upt/free', 2, 3)] if k == 'upt' else [('imagined/mean', 0, 1), ('imagined/ridge', 0, 2), ('imagined/refit', 0, 3)])
            if k not in ('upt',) and 'upt' in kinds:                            # the same queries, against UPT and the matched transformer
                U = np.stack((L[:, :, r], L[:, :, kinds.index('upt')]), 2); q = stats.t.ppf(.975, len(L) - 1)
                for way, x in (('imagined', 0), ('refit', 3)):
                    for other, y in (('upt', 2), ('free', 3)):
                        o = {}
                        for l, z in enumerate(LOST):
                            t = U[:, l, 0, x] - U[:, l, 1, y]; h = q * t.std(ddof=1) / math.sqrt(len(L)); o[str(z)] = dict(ratio=math.exp(t.mean()), lo=math.exp(t.mean() - h), hi=math.exp(t.mean() + h))
                        res['rows'][f'{k} {way}/{other}'] = o; print(f'{k} {way}/{other}'.ljust(26), ' | '.join(f"{z}: {t['ratio']:.3f} [{t['lo']:.3f}, {t['hi']:.3f}]" for z, t in o.items()))
        print(name, res['sets'][name])
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
