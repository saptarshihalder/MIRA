"""One window as a worked example for the figures: the calibration rows, the worlds that the network writes (seen in the
plane of one sensor and the target) and the predictive densities of its queries when sensors fail one after another.

    python example.py --net dwd_t2m_f --runs runs/d3_joint --seed 3 --out results/example.npz
"""
import argparse
import numpy as np
import torch
import data
from joint import escape, predictive
from evaluate import load, pool_worlds, nested_masks
from train import take

ap = argparse.ArgumentParser(); ap.add_argument('--net', default='dwd_t2m_f'); ap.add_argument('--runs', default='runs/d3_joint'); ap.add_argument('--seed', type=int, default=3)
ap.add_argument('--window', type=int, default=0); ap.add_argument('--n', type=int, default=1); ap.add_argument('--split', default='val'); ap.add_argument('--out', default='results/example.npz'); a = ap.parse_args()
torch.set_num_threads(2)
models = [load(r)[0] for r in a.runs.split(',')]
p = data.pool([a.net], a.split, a.n, a.seed); b = take(p, slice(a.window, a.window + 1))
with torch.no_grad():
    w = pool_worlds([m.write(b) for m in models])
    P = b['sx'].shape[-1]; S = torch.einsum('bcpr,bcr->bcp', w.L, w.Ly)
    vx = (w.L ** 2).sum(-1) + w.psi; vy = (w.Ly ** 2).sum(-1) + w.psiy
    masks = nested_masks(b['qnat']); edges = torch.linspace(-5, 5, 101, dtype=torch.float64); dens = {}
    for k in (0, 3, 6, 9):
        lw, m, v = escape(*predictive(w, b['qx'], masks[k])[:3])
        z = (edges - m[0].double()[:, :, None]) / v[0].double().sqrt()[:, :, None]                # exact probability of every bin
        dens[k] = torch.diff((lw[0].double().exp()[:, :, None] * .5 * torch.erfc(-z / 2 ** .5)).sum(1), dim=-1)
n = b['sx'].shape[1]; g = 2
kind = np.concatenate([np.repeat([0, 2, 3, 1] if m.slide else [0, 1, 2, 3], [g, n, n, n]) for m in models])           # with paths, the local worlds are written last
np.savez_compressed(a.out, sx=b['sx'][0], sy=b['sy'][0], sm=b['sm'][0], qx=b['qx'][0], qy=b['qy'][0], kind=kind, weight=w.logw[0].exp(), mu=w.mu[0], muy=w.muy[0], cov=S[0], vx=vx[0], vy=vy[0],
                    masks=np.stack([masks[k][0] for k in (0, 3, 6, 9)]), edges=edges, prob=np.stack([dens[k] for k in (0, 3, 6, 9)]), yloc=b['yloc'], yscale=b['yscale'], net=a.net)
print('kinds', [round(float(w.logw[0].exp()[torch.as_tensor(kind == k)].sum()), 3) for k in range(4)], 'corr', np.round([np.corrcoef(b['sx'][0, b['sm'][0, :, j] > 0, j], b['sy'][0, b['sm'][0, :, j] > 0])[0, 1] for j in range(P)], 2))
