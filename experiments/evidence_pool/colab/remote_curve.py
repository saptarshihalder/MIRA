"""Unseen failures on the development windows: loss with 0 to 10 lost sensors (nested random order) for every run, per network.

    python colab/remote_curve.py runs/a runs/b ... [--every 4]
"""
import argparse, json
import numpy as np, torch, data
from evaluate import load, nested_masks, score_many
ap = argparse.ArgumentParser(); ap.add_argument('runs', nargs='+'); ap.add_argument('--every', type=int, default=4); a = ap.parse_args(); torch.set_default_device('cuda')
P = {}
for n in ('usgs_ny', 'usgs_wa', 'dwd_p', 'aurn_pm25'):
    d = torch.load(f'dev_panels/dev_{n}.pt', weights_only=False, map_location='cpu'); s = np.arange(0, d['pool']['n'], a.every); s = s[np.isfinite(d['tabpfn']['e0_nll'][s])]
    with torch.no_grad(): p = data.panel_pool(d, torch.as_tensor(s, device='cpu'))
    y = d['pool']['qy'][torch.as_tensor(s, device='cpu')].double().numpy(); P[n] = (p, nested_masks(p['qnat']), torch.as_tensor(data.step(n, y) / 2, device='cuda'))
for r in a.runs:
    m = [load(x)[0].to('cuda') for x in r.split(',')]; B, C = [], []
    for n, (p, k, h) in P.items():
        z = score_many(m, p, k, chunk=128, half=h); sc = p['yscale'].cpu().numpy()[:, None]
        B.append([z[e]['bin'].mean() for e in z]); C.append([(z[e]['crps'] / sc).mean() for e in z])
    print(f'{r:22s} loss at the step', ' '.join(f'{v:.3f}' for v in np.mean(B, 0)), '| CRPS (calibration sd)', ' '.join(f'{v:.3f}' for v in np.mean(C, 0)), flush=True)
