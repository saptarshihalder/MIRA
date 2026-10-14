"""Development comparison with TabPFN-3.5 on the rebuilt windows before 10 September 2026 (devpanel.py).

    python devscore.py --runs runs/d3_joint [--every 4] [--device cuda]
Prints the gain in log loss over TabPFN-3.5 (positive: the network is better), the ratio of RMSE and CRPS, per network and
condition, and the mean over the window groups with a 95% interval. Runs separated by commas are pooled, by spaces compared;
'init:{...}' is a network with these settings before any training.
"""
import argparse, json, time
from pathlib import Path
import numpy as np
import torch
import data
from evaluate import load, score_many
from joint import JointNet
from analyze import paired

NETS = ('usgs_ny', 'usgs_wa', 'dwd_p', 'aurn_pm25')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--runs', nargs='+', required=True); ap.add_argument('--every', type=int, default=1)
    ap.add_argument('--device', default='cpu'); ap.add_argument('--threads', type=int, default=4); ap.add_argument('--folder', default='dev_panels'); ap.add_argument('--out', default=''); a = ap.parse_args()
    if a.device != 'cpu':
        torch.set_default_device(a.device)
    torch.set_num_threads(a.threads); P = {}
    for n in NETS:
        d = torch.load(Path(a.folder) / f'dev_{n}.pt', weights_only=False, map_location='cpu'); s = np.arange(0, d['pool']['n'], a.every)
        with torch.no_grad():
            t = torch.as_tensor(s, device='cpu'); p = data.panel_pool(d, t); y = d['pool']['qy'][t].double().numpy(); sy = d['pool']['sy'][t].double().numpy()
            w = data.step(n, y); T = {k: v[s] for k, v in d['tabpfn'].items()}; rep = (np.abs(y[:, :, None] - sy[:, None]) < 1e-6).any(-1)
            for e in (0, 3, 6):
                T[f'e{e}_bin'] = np.maximum(d['tabpfn_q'][f'e{e}_nll'][s].astype(float) - np.log(w), 0.).mean(1)      # density times step, at most 1
                T[f'e{e}_ae'] = np.abs(d['tabpfn_q'][f'e{e}_mean'][s].astype(float) - y).mean(1)
            P[n] = (p, {e: torch.as_tensor(m[s], dtype=torch.float32, device=a.device) for e, m in d['conds'].items()}, T,
                    np.array([f"{n}|{d['pool']['keys'][i].split('|')[0]}" for i in s]), torch.as_tensor(w / 2, device=a.device), y, rep, {e: d['tabpfn_q'][f'e{e}_nll'][s].astype(float) for e in (0, 3, 6)})
    for r in a.runs:
        t0 = time.time(); ms = [JointNet(**json.loads(r[5:]))] if r.startswith('init:') else [load(x)[0] for x in r.split(',')]; ms = [m.to(a.device).eval() for m in ms]; R = {}; B = {}; G = []; N = []; S = []
        for n, (p, conds, T, g, half, y, rep, tq) in P.items():
            for e, q in score_many(ms, p, conds, chunk=24 if a.device == 'cpu' else 128, half=half, per_query=True).items():
                q['ae'] = np.abs(q['mean'] - y)
                for k, v in q.items():
                    if k in ('mean', 'var'):
                        continue
                    R.setdefault((e, k), []).append(v.mean(1)); B.setdefault((e, k), []).append(T[f'e{e}_{k}'].astype(float))
                with np.errstate(invalid='ignore', divide='ignore'):          # log loss on values that are not in the calibration window
                    m = ~rep; R.setdefault((e, 'new'), []).append(np.where(m.any(1), (q['nll'] * m).sum(1) / m.sum(1), np.nan)); B.setdefault((e, 'new'), []).append(np.where(m.any(1), (tq[e] * m).sum(1) / m.sum(1), np.nan))
            G.append(g); N += [n] * len(g); S.append(p['yscale'].cpu().numpy())
        R, B = ({k: np.concatenate(v) for k, v in x.items()} for x in (R, B)); G = np.concatenate(G); N = np.array(N); S = np.concatenate(S); ok = np.isfinite(B[0, 'nll'])
        print(f'== {r}  ({len(G)} windows, {time.time() - t0:.0f}s)')
        res = {}
        nan = lambda v: np.where(ok, v, np.nan); sel = lambda n: ok & (N == n)
        for e in (0, 3, 6):
            z = {k: paired(nan(B[e, k]), nan(R[e, k]), G) for k in ('nll', 'bin', 'new')}; res[e] = z
            print(f"  lost {e}: " + ' | '.join(f"{k} {v['gain']:+.3f} [{v['lo']:+.3f}, {v['hi']:+.3f}]" for k, v in z.items()) + f" | cov {R[e, 'cov'][ok].mean():.3f} vs {B[e, 'cov'][ok].mean():.3f}")
            for n in NETS:
                ra = {k: R[e, k][sel(n)].mean() / B[e, k][sel(n)].mean() for k in ('se', 'ae', 'crps')}
                lr = np.log(R[e, 'crps'][sel(n)].clip(1e-9) / B[e, 'crps'][sel(n)].clip(1e-9)); st = (R[e, 'crps'] / S)[sel(n)].mean() / (B[e, 'crps'] / S)[sel(n)].mean()      # per window, and in calibration standard deviations
                res[e][n] = dict(rmse=float(np.sqrt(ra['se'])), mae=float(ra['ae']), crps=float(ra['crps']), crps_window=float(np.exp(lr.mean())), crps_std=float(st), **{k: float(np.nanmean((B[e, k] - R[e, k])[sel(n)])) for k in ('nll', 'bin', 'new')})
                if e in (0, 6):
                    print(f"      {n:10s} gain nll {res[e][n]['nll']:+.3f} bin {res[e][n]['bin']:+.3f} new {res[e][n]['new']:+.3f} | ratio rmse {res[e][n]['rmse']:.3f} mae {res[e][n]['mae']:.3f} crps {res[e][n]['crps']:.3f} per window {res[e][n]['crps_window']:.3f} standardized {res[e][n]['crps_std']:.3f}", flush=True)
        if a.out:
            with open(a.out, 'a') as f:
                f.write(json.dumps(dict(runs=r, every=a.every, res=res)) + '\n')


if __name__ == '__main__':
    main()
