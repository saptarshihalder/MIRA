"""Scores of single predictors on development windows: written densities alone (no reader) and free networks, on one processor thread.

    python density_only.py --tag tri --net usgs_ny --every 6 --folder <folder of the development panels> --out <folder> any=runs/n_any teach=runs/t_teach ...
Output <tag>.<network>.npz with (windows, 2) arrays "name|lost": CRPS and log loss at the reporting step. Read by explore.py.
"""
import argparse
from pathlib import Path
import numpy as np
import torch
import data
from evaluate import load, metrics, nested_masks, pool_worlds, predict
from joint import JointNet, escape, predictive
from train import take

ap = argparse.ArgumentParser(); ap.add_argument('--tag', required=True); ap.add_argument('--net', required=True); ap.add_argument('--every', type=int, default=6); ap.add_argument('--folder', default='dev_panels'); ap.add_argument('--out', default='results/explore'); ap.add_argument('runs', nargs='+'); a = ap.parse_args()
torch.set_num_threads(1); torch.set_grad_enabled(False); M = {r.split('=')[0]: [load(x)[0].eval() for x in r.split('=')[1].split('+')] for r in a.runs}; LOST = (0, 3, 6, 8, 10); n = a.net
d = torch.load(Path(a.folder) / f'dev_{n}.pt', weights_only=False, map_location='cpu'); s = np.arange(1, d['pool']['n'], a.every); t = torch.as_tensor(s); p = data.panel_pool(d, t); mask = nested_masks(p['qnat']); half = (torch.as_tensor(data.step(n, d['pool']['qy'][t].double().numpy()) / 2) / p['yscale'][:, None].double()).float(); out = {}
for i in range(0, len(s), 16):
    z = slice(i, i + 16); b = take(p, z)
    for m, net in M.items():
        w = pool_worlds([q.write(b) for q in net]) if isinstance(net[0], JointNet) else None
        for k in LOST:
            r = metrics(*(escape(*predictive(w, b['qx'], mask[k][z])[:3]) if w is not None else predict(net, b, b['qx'], mask[k][z])), b['qy'], top=40, half=half[z]); out.setdefault(f'{m}|{k}', []).append(torch.stack((r['crps'].mean(1), r['bin'].mean(1)), 1))
np.savez(Path(a.out) / f'{a.tag}.{n}.npz', g=np.array([f"{n}|{d['pool']['keys'][i].split('|')[0]}" for i in s]), **{k: torch.cat(v).numpy() for k, v in out.items()})
