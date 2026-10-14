"""Does the written density know which failures hurt? For every window the cost of losing a set of sensors is forecast
from the density alone (the conditional mutual information between the target and the lost readings, by sampling from Q),
before any query is seen, and compared with the realized increase of the log loss on the 48 queries.

    python forecast.py --panel <panel.pt> --runs a,b,c --out results/forecast
Patterns per window: nothing lost, each of the 11 sensors alone, and one random set of 3 and of 6 sensors.
"""
import argparse, time
from pathlib import Path
import numpy as np
import torch
import data
from joint import escape, predictive, mix_logpdf
from evaluate import load, pool_worlds
from train import take


def draw(w, n, g):
    """n samples (y, x) per window from the written density."""
    B, C, P, R = w.L.shape
    c = torch.multinomial(w.logw.exp(), n, replacement=True, generator=g); a = torch.arange(B)[:, None]
    f = torch.randn(B, n, R, generator=g)
    x = w.mu[a, c] + (w.L[a, c] @ f[..., None])[..., 0] + w.psi[a, c].sqrt() * torch.randn(B, n, P, generator=g)
    v = w.psiy[a, c] + w.tau[a, c] * (torch.rand(B, n, generator=g) < w.eps[a, c])
    return x, w.muy[a, c] + (w.Ly[a, c] * f).sum(-1) + v.sqrt() * torch.randn(B, n, generator=g)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--panel', required=True); ap.add_argument('--runs', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--draws', type=int, default=32); ap.add_argument('--threads', type=int, default=5); ap.add_argument('--chunk', type=int, default=12); ap.add_argument('--device', default='cpu'); a = ap.parse_args()
    if a.device != 'cpu':
        torch.set_default_device(a.device)
    torch.set_num_threads(a.threads); models = [load(r)[0] for r in a.runs.split(',')]
    panel = torch.load(a.panel, weights_only=False, map_location='cpu'); p = data.panel_pool(panel); n, _, P = p['sx'].shape; tag = Path(a.panel).stem
    g = torch.Generator(device=a.device).manual_seed(5151); t0 = time.time()
    keep = torch.ones(n, 3 + P, P); keep[:, 1:P + 1] -= torch.eye(P)                       # (windows, patterns, sensors)
    r = torch.rand(n, 2, P, generator=g).argsort(-1).argsort(-1); keep[:, P + 1] = (r[:, 0] >= 3).float(); keep[:, P + 2] = (r[:, 1] >= 6).float()
    pred, real = [], []
    for s in range(0, n, a.chunk):
        i = slice(s, min(n, s + a.chunk)); b = take(p, i); w = pool_worlds([m.write(b) for m in models]); B = len(b['sx']); K = keep.shape[1]
        x, y = draw(w, a.draws, g)
        for X, Y, nat, out in ((x, y, torch.ones_like(x), pred), (b['qx'], b['qy'], b['qnat'], real)):
            N = X.shape[1]; m = (nat[:, None] * keep[i][:, :, None]).reshape(B, K * N, P)
            q = escape(*predictive(w, X[:, None].expand(B, K, N, P).reshape(B, K * N, P), m)[:3])
            out.append(-mix_logpdf(*q, Y[:, None].expand(B, K, N).reshape(B, K * N)).reshape(B, K, N).mean(-1))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f'forecast__{tag}.npz', pred=torch.cat(pred).cpu().numpy(), real=torch.cat(real).cpu().numpy(), keep=keep.cpu().numpy())
    print(tag, n, f'{time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
