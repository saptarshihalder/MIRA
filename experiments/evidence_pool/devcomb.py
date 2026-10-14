"""Combination with TabPFN-3.5 on the development windows: weight of every window and condition from the stored 4-fold cross-fit of
the calibration rows (protocol v15), log loss of the density and at the reporting step, squared error.

    python devcomb.py --runs a[,b] [c] --every 2 --device cuda
Rules: 'best' = the weight with the highest cross-fit score on a grid; 'mean' = its posterior mean under a flat prior.
"""
import argparse, time
from pathlib import Path
import numpy as np
import torch
import data, devpanel, realdata
from evaluate import crossfit, load, score_many
from analyze import paired
from pool_eval15 import G1

NETS = ('usgs_ny', 'usgs_wa', 'dwd_p', 'aurn_pm25')


def tab_cf(n, sel):
    """Stored cross-fit log densities of TabPFN-3.5 (union of the two parts) for the kept windows."""
    fs = sorted((data.ROOT / 'artifacts' / 'v15_tabpfn35_cf4' / n).glob('pqk4_*.npz')); out = {}
    for f in fs:
        z = np.load(f)
        for e in (0, 3, 6):
            a = z[f'cf_e{e}_nll'].astype(float); out[e] = a if e not in out else np.where(np.isfinite(out[e]), out[e], a)
    return {e: v[sel] for e, v in out.items()}


def masks(n, sel, folder):
    """The cross-fit masks belong to the full v10 panel, so they are drawn there once and stored."""
    f = Path(folder) / f'devcf_{n}.npz'
    if not f.exists():
        with torch.device('cpu'):
            pool, _ = devpanel.build(n)
        np.savez_compressed(f, **{f'e{e}': realdata.crossfit_masks(pool, e, realdata.CF_SEED + e) for e in (0, 3, 6)})
    z = np.load(f); return {e: z[f'e{e}'][sel] for e in (0, 3, 6)}


def weights(cu, ct, rule):
    """cu, ct (n, rows) log scores of both models on the calibration rows -> weight of the first model per window."""
    ok = np.isfinite(cu) & np.isfinite(ct); g = G1[:, None, None]
    s = (np.logaddexp(np.log(g) + np.where(ok, cu, 0.), np.log1p(-g) + np.where(ok, ct, 0.)) * ok).sum(-1)      # (grid, n)
    if rule == 'best':
        return G1[s.argmax(0)]
    q = np.gradient(G1)[:, None] * np.exp(s - s.max(0)); return (G1[:, None] * q).sum(0) / q.sum(0)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--runs', nargs='+', required=True); ap.add_argument('--every', type=int, default=2); ap.add_argument('--device', default='cpu'); ap.add_argument('--folder', default='dev_panels'); a = ap.parse_args()
    if a.device != 'cpu':
        torch.set_default_device(a.device)
    for r in a.runs:
        t0 = time.time(); ms = [load(x)[0].to(a.device) for x in r.split(',')]; R = {}; G = []; N = []
        for n in NETS:
            d = torch.load(Path(a.folder) / f'dev_{n}.pt', weights_only=False, map_location='cpu'); s = np.arange(0, d['pool']['n'], a.every); s = s[np.isfinite(d['tabpfn']['e0_nll'][s])]
            m, ct = masks(n, d['sel'], a.folder), tab_cf(n, d['sel']); sub = dict(pool={k: (v[torch.as_tensor(s, device='cpu')] if torch.is_tensor(v) and v.dim() else v) for k, v in d['pool'].items()}); sub['pool']['n'] = len(s); sub['pool']['keys'] = [d['pool']['keys'][i] for i in s]
            y, sy = sub['pool']['qy'].double().numpy(), sub['pool']['sy'].double().numpy(); f32 = lambda v: torch.as_tensor(v, dtype=torch.float32, device=a.device)
            U = score_many(ms, data.panel_pool(sub), {e: f32(d['conds'][e][s]) for e in (0, 3, 6)}, chunk=128, per_query=True, half=torch.as_tensor(data.step(n, y) / 2, device=a.device))
            hy = data.step(n, sy)                    # the folds are contiguous, so the order of the rows is kept
            C = score_many(ms, crossfit(sub, 4), {e: f32(realdata.crossfit_query_masks_k(m[e][s], 4)) for e in (0, 3, 6)}, chunk=256, per_query=True, half=torch.as_tensor(hy.reshape(4 * len(s), -1) / 2, device=a.device))
            for e in (0, 3, 6):
                q = d['tabpfn_q'][f'e{e}_nll'][s].astype(float); w_ = data.step(n, y); cu, cb = -C[e]['nll'].reshape(len(s), -1), -C[e]['bin'].reshape(len(s), -1)
                c0 = -ct[e][s]; cbt = np.minimum(c0 + np.log(hy), 0.); mt = d['tabpfn_q'][f'e{e}_mean'][s].astype(float); ok = np.isfinite(ct[e][s]).all(1); R.setdefault((e, 'ok'), []).append(ok)
                for rule in ('best', 'mean'):
                    for nm, (lu, lt, wt) in dict(nll=(-U[e]['nll'], -q, weights(cu, c0, rule)), bin=(-U[e]['bin'], np.minimum(-q + np.log(w_), 0.), weights(cb, cbt, rule))).items():
                        wt = wt[:, None]; c = -np.logaddexp(np.log(wt) + lu, np.log1p(-wt) + lt); mm = wt * U[e]['mean'] + (1 - wt) * mt
                        for k, v in dict(new=c.mean(1), base=-lt.mean(1), alone=-lu.mean(1), w=wt[:, 0], se=((mm - y) ** 2).mean(1), se_t=((mt - y) ** 2).mean(1)).items():
                            R.setdefault((e, rule, nm, k), []).append(v)
            G += [f"{n}|{k.split('|')[0]}" for k in sub['pool']['keys']]; N += [n] * len(s)
        R = {k: np.concatenate(v) for k, v in R.items()}; G, N = np.array(G), np.array(N); print(f'== {r}: combination with TabPFN-3.5 ({len(G)} windows, {time.time() - t0:.0f}s)')
        for e in (0, 3, 6):
            ok = R[e, 'ok']; nan = lambda v: np.where(ok, v, np.nan)
            for rule in ('best', 'mean'):
                z = {k: paired(nan(R[e, rule, k, 'base']), nan(R[e, rule, k, 'new']), G) for k in ('nll', 'bin')}
                print(f"  lost {e} {rule}: " + ' | '.join(f"{k} {v['gain']:+.3f} [{v['lo']:+.3f}, {v['hi']:+.3f}]" for k, v in z.items()) + ' | by network (gain at the step, weight, rmse ratio) ' +
                      ' '.join(f"{n} {(R[e, rule, 'bin', 'base'] - R[e, rule, 'bin', 'new'])[ok & (N == n)].mean():+.3f} {R[e, rule, 'bin', 'w'][ok & (N == n)].mean():.2f} {np.sqrt(R[e, rule, 'bin', 'se'][ok & (N == n)].mean() / R[e, rule, 'bin', 'se_t'][ok & (N == n)].mean()):.3f}" for n in NETS), flush=True)


if __name__ == '__main__':
    main()
