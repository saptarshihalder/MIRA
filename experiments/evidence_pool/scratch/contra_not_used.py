"""Contradictions (Supplementary Note 3): the answer of a network to a query with the working sensors S against its own answers
with one more sensor, T = S + {j}. Delta is the smallest total variation distance between q_S(y | x_S) and any average of
q_T(y | x_S, u) over the unknown reading u. If Delta > 0, no law of the lost reading reconciles the two answers, so at least one
of them is wrong whatever the truth is: R_S + R_T >= (E Delta)^2. No target value is used.

    python contra.py --panel <panel.pt> --runs a,b,c --out results/contra [--every 6] [--queries 12] [--device cuda]
"""
import argparse, math, time
from pathlib import Path
import numpy as np
import torch
from scipy.optimize import linprog
import data
from evaluate import load, predict
from train import take


def probs(lw, m, v, edges):
    """Probabilities of the cells between the edges (K,) for mixtures (N, C): (N, K + 1), the two tails included."""
    z = (edges[None, :, None] - m[:, None]) / v.sqrt()[:, None]
    c = (lw.exp()[:, None] * .5 * torch.erfc(-z / math.sqrt(2))).sum(-1); c = torch.cat((torch.zeros_like(c[:, :1]), c, torch.ones_like(c[:, :1])), 1)
    return (c[:, 1:] - c[:, :-1]).clamp_min(0)


def delta(q, A):
    """min over r in the simplex of 1/2 |q - A r|_1."""
    keep = (q > 1e-9) | (A.max(1) > 1e-9); q, A = q[keep], A[keep]; ny, nu = A.shape
    r = linprog(np.r_[np.zeros(nu), np.full(ny, .5)], np.block([[A, -np.eye(ny)], [-A, -np.eye(ny)]]), np.r_[q, -q], np.r_[np.ones(nu), np.zeros(ny)][None], [1.], method='highs')
    return r.fun


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--panel', required=True); ap.add_argument('--runs', required=True); ap.add_argument('--name', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--every', type=int, default=6); ap.add_argument('--queries', type=int, default=12); ap.add_argument('--lost', default='1,3,6,9'); ap.add_argument('--device', default='cpu'); ap.add_argument('--threads', type=int, default=4); a = ap.parse_args()
    if a.device != 'cpu':
        torch.set_default_device(a.device)
    torch.set_num_threads(a.threads); models = [load(r)[0].to(a.device) for r in a.runs.split(',')]
    panel = torch.load(a.panel, weights_only=False, map_location='cpu'); tag = Path(a.panel).stem; sel = np.arange(0, panel['pool']['n'], a.every); p = data.panel_pool(panel, torch.as_tensor(sel, device='cpu'))
    g = torch.Generator().manual_seed(77); lost = [int(v) for v in a.lost.split(',')]; res = {k: [] for k in lost}; t0 = time.time(); P = p['sx'].shape[2]
    for i in range(len(sel)):
        b = take(p, slice(i, i + 1)); cal, ok = b['sx'][0], b['sm'][0] > 0; ys = b['sy'][0].double()
        w = torch.unique(ys); gap = (w[1:] - w[:-1]).min().clamp(1e-4, .02) / 2 if len(w) > 1 else torch.tensor(.01)
        edges = torch.unique(torch.cat((w - gap, w + gap, torch.linspace(-6, 6, 49).double()))).float()
        for k in lost:
            out = []
            for q in range(a.queries):
                nat = b['qnat'][0, q]; here = torch.nonzero(nat > 0)[:, 0]
                if len(here) <= k:
                    continue
                gone = here[torch.randperm(len(here), generator=g)[:k].to(here.device)]; S = nat.clone(); S[gone] = 0; j = int(gone[0]); T = S.clone(); T[j] = 1
                u = torch.cat((torch.linspace(-6, 6, 49), cal[ok[:, j], j])); X = b['qx'][0, q].expand(len(u) + 1, P).clone(); X[1:, j] = u; M = T.expand(len(u) + 1, P).clone(); M[0] = S
                lw, m, v = (t[0].double() for t in predict(models, b, (X * M)[None], M[None])); A = probs(lw, m, v, edges.double()).cpu().numpy()
                out.append(delta(A[0], A[1:].T))
            res[k].append(np.mean(out) if out else np.nan)
        if i % 10 == 9:
            print(i + 1, f'{time.time() - t0:.0f}s', {k: round(float(np.nanmean(v)), 4) for k, v in res.items()}, flush=True)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); np.savez_compressed(out / f'{a.name}__{tag}.npz', sel=sel, groups=np.array([panel['pool']['keys'][i].split('|')[0] for i in sel]), **{f'k{k}': np.array(v) for k, v in res.items()})
    print(a.name, tag, len(sel), 'windows', {k: round(float(np.nanmean(v)), 4) for k, v in res.items()}, f'{time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
