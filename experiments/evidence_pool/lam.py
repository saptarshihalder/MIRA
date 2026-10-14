"""The constant of Theorem 3 for the densities that the final networks write on the test windows (no target is used): for every
world the smallest eigenvalue of the precision matrix of the readings after rescaling to a unit diagonal. The sizes of a world
share it. Output per window: the minimum over all worlds and the mean weighted by the written weights.

    python lam.py --runs runs/f_joint_s1,runs/f_joint_s2,runs/f_joint_s3 --out results/lam.npz [--device cuda]
"""
import argparse
import numpy as np
import torch
import data
from analyze import files
from evaluate import load, pool_worlds
from train import take


def smallest(w):
    L, psi = w.L.double(), w.psi.double()
    G = torch.linalg.inv(L @ L.transpose(-1, -2) + torch.diag_embed(psi)); d = torch.diagonal(G, dim1=-2, dim2=-1).sqrt()
    return torch.linalg.eigvalsh(G / d[..., :, None] / d[..., None, :])[..., 0]


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--runs', required=True); ap.add_argument('--out', required=True); ap.add_argument('--device', default='cpu')
    ap.add_argument('--every', type=int, default=1); ap.add_argument('--panels', default=''); a = ap.parse_args(); models = [load(r)[0] for r in a.runs.split(',')]
    if a.device != 'cpu':
        torch.set_default_device(a.device); models = [m.to(a.device) for m in models]
    out = {}
    for n, f in ([(p, p) for p in a.panels.split(',')] if a.panels else [(n, files(n)[1]) for n in data.NETS]):
        panel = torch.load(f, weights_only=False, map_location='cpu'); p = data.panel_pool(panel, torch.arange(0, panel['pool']['n'], a.every, device='cpu')); lo, me = [], []
        for i in range(0, len(p['sx']), 16):
            w = pool_worlds([m.write(take(p, slice(i, i + 16))) for m in models]); l = smallest(w); lo.append(l.amin(1)); me.append((w.logw.exp().double() * l).sum(1))
        lo, me = (torch.cat(v).cpu().numpy() for v in (lo, me)); k = n.replace('/', '_'); out[k + '|min'], out[k + '|mean'] = lo, me
        print(n, len(lo), 'windows | smallest world: median', np.round(np.median(lo), 4), 'range', np.round([lo.min(), lo.max()], 4), '| weighted mean over worlds: median', np.round(np.median(me), 4), flush=True)
    np.savez_compressed(a.out, **out)
    lo, me = (np.concatenate([v for k, v in out.items() if k.endswith(s)]) for s in ('|min', '|mean')); print('all', np.round(np.quantile(lo, [.05, .5, .95]), 4), np.round(np.quantile(me, [.05, .5, .95]), 4))


if __name__ == '__main__':
    main()
