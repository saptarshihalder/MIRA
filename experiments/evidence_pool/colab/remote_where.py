"""Where does a network lose against TabPFN-3.5 on the development windows? CRPS by size of the variation, distinct values and range."""
import sys, numpy as np, torch, data
from pathlib import Path
from evaluate import load, score_many
torch.set_default_device('cuda'); ms = [load(r)[0].to('cuda') for r in sys.argv[1].split(',')]
for n in ('usgs_ny', 'usgs_wa', 'dwd_p', 'aurn_pm25'):
    d = torch.load(f'dev_panels/dev_{n}.pt', weights_only=False, map_location='cpu')
    with torch.no_grad(): p = data.panel_pool(d); r = score_many(ms, p, {0: torch.as_tensor(d['conds'][0], dtype=torch.float32, device='cuda')}, chunk=128, per_query=True)[0]
    ok = np.isfinite(d['tabpfn']['e0_nll']); s = p['yscale'].cpu().numpy()[ok]; U, T = r['crps'].mean(1)[ok], d['tabpfn']['e0_crps'][ok]
    y, sy = d['pool']['qy'].double().numpy()[ok], d['pool']['sy'].double().numpy()[ok]; nu = np.array([len(np.unique(np.round(a, 6))) for a in sy])
    mu, mt = r['mean'][ok], d['tabpfn_q']['e0_mean'][ok].astype(float); out = (y > sy.max(1)[:, None] + 1e-9) | (y < sy.min(1)[:, None] - 1e-9); w = s[:, None]
    print(f'{n}: ratio {U.sum()/T.sum():.3f}; |error| in calibration sd: new network {np.abs(mu-y)[~out].__truediv__(np.broadcast_to(w, y.shape)[~out]).mean():.4f} vs {np.abs(mt-y)[~out].__truediv__(np.broadcast_to(w, y.shape)[~out]).mean():.4f} inside the calibration range, {(np.abs(mu-y)/w)[out].mean():.3f} vs {(np.abs(mt-y)/w)[out].mean():.3f} outside ({out.mean():.3f} of the queries)')
    q = np.quantile(s, [0, .5, .75, .9, .97, 1]); 
    for lo, hi in zip(q[:-1], q[1:]):
        k = (s >= lo) & (s < hi) if hi < q[-1] else (s >= lo)
        print(f'   calibration sd {lo:.3g}-{hi:.3g}: {k.sum()} windows, share of the TabPFN total {T[k].sum()/T.sum():.2f}, ratio {U[k].sum()/T[k].sum():.3f}, per window {np.exp(np.log(U[k].clip(1e-9)/T[k].clip(1e-9)).mean()):.3f}, distinct values {np.median(nu[k]):.0f}')
