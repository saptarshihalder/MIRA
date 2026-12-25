"""The failure atlas: the cost of all 2^P failure patterns of a window, forecast from the written density before any query is
seen, against the cost that is realized on the 48 queries of the window.

    python atlas.py --panel <panel.pt> --runs a,b,c --out results/atlas [--every 3] [--device cuda]
The cost of a pattern is the increase of the log loss at the reporting step over the case in which nothing is lost. Forecast:
the same increase for samples (x, y) of the written density itself, that is, an estimate of the information about the
target that the lost readings carry beyond the surviving ones, under Q.
"""
import argparse, math, time
from pathlib import Path
import numpy as np
import torch
import data
from joint import ESCAPE, SIZES, escape, predictive, mix_logcell
from evaluate import load, pool_worlds
from train import take


def draw(w, n, g):
    """n samples (x, y) per window from the written density (sizes, two-scale target noise and escape share included)."""
    B, C, P, R = w.L.shape; rn = lambda *s: torch.randn(*s, generator=g); a = torch.arange(B)[:, None]
    c = torch.multinomial(w.logw.exp(), n, replacement=True, generator=g); s = torch.ones(B, n)
    if w.ls is not None:
        s = torch.tensor(SIZES)[torch.multinomial(w.ls[a, c].exp().reshape(B * n, -1), 1, generator=g).reshape(B, n)]
    f = rn(B, n, R)
    x = w.mu[a, c] + s[..., None] * ((w.L[a, c] @ f[..., None])[..., 0] + w.psi[a, c].sqrt() * rn(B, n, P))
    y = w.muy[a, c] + s * ((w.Ly[a, c] * f).sum(-1) + w.psiy[a, c].sqrt() * rn(B, n)) + (w.tau[a, c] * (torch.rand(B, n, generator=g) < w.eps[a, c])).sqrt() * rn(B, n)
    u = torch.rand(B, n, generator=g); lo = 0.
    for p, sd in ESCAPE:
        y = torch.where((u >= lo) & (u < lo + p), sd * rn(B, n), y); lo += p
    return x, y


def losses(w, x, nat, y, half, keep, chunk):
    """Loss at the reporting step of the N queries of one window (B = 1) for all patterns keep (K, P): (K, N)."""
    N = x.shape[1]; out = []
    for k in keep.split(chunk):
        K = len(k); ex = lambda t: t.expand(K, *t.shape[1:]).reshape(1, K * N, *t.shape[2:])
        q = escape(*predictive(w, ex(x), (nat * k[:, None]).reshape(1, K * N, -1))[:3])
        l = -(mix_logcell(*q, ex(y), ex(half)) + torch.log(2 * ex(half).clamp_min(1e-30)))      # the width cancels in a cost; it is zero in double precision for a sampled concentration above 10^15
        out.append(l.reshape(K, N))
    return torch.cat(out)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--panel', required=True); ap.add_argument('--runs', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--draws', type=int, default=48); ap.add_argument('--every', type=int, default=1); ap.add_argument('--chunk', type=int, default=128); ap.add_argument('--threads', type=int, default=5); ap.add_argument('--device', default='cpu'); a = ap.parse_args()
    if a.device != 'cpu':
        torch.set_default_device(a.device)
    torch.set_num_threads(a.threads); models = [load(r)[0].to(a.device) for r in a.runs.split(',')]
    panel = torch.load(a.panel, weights_only=False, map_location='cpu'); tag = Path(a.panel).stem; net = next(n for n in sorted(data.NETS, key=len, reverse=True) if n in tag or tag == 'dev_' + n[:-2])
    sel = np.arange(0, panel['pool']['n'], a.every)
    if 'tabpfn' in panel:
        sel = sel[np.isfinite(panel['tabpfn']['e0_nll'][sel])]
    p = data.panel_pool(panel, torch.as_tensor(sel, device='cpu')); P = p['sx'].shape[2]; loc, sc = p['yloc'].cpu().numpy(), p['yscale'].cpu().numpy()
    keep = ((torch.arange(2 ** P)[:, None] >> torch.arange(P)) & 1).float()                # row k: sensor j works if bit j of k is set
    g = torch.Generator(device=a.device).manual_seed(5151); t0 = time.time(); pred, real, halves = [], [], []
    low = -np.inf if net.startswith('dwd') else 0.                                       # a sampled flow or concentration below zero gets the reporting step of zero
    half = lambda i, y: torch.as_tensor(data.step(net, np.maximum(loc[i] + sc[i] * y.double().cpu().numpy(), low)) / 2 / sc[i], dtype=torch.float32, device=a.device)
    for i in range(len(sel)):
        b = take(p, slice(i, i + 1)); w = pool_worlds([m.write(b) for m in models]); x, y = draw(w, a.draws, g)
        pred.append(losses(w, x, torch.ones_like(x), y, half(i, y), keep, a.chunk).mean(-1)); l = losses(w, b['qx'], b['qnat'], b['qy'], half(i, b['qy']), keep, a.chunk); real.append(l.mean(-1)); halves.append(torch.stack((l[:, ::2].mean(-1), l[:, 1::2].mean(-1))))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f'atlas__{tag}.npz', pred=torch.stack(pred).cpu().numpy(), real=torch.stack(real).cpu().numpy(), halves=torch.stack(halves).cpu().numpy(), sel=sel, groups=np.array([panel['pool']['keys'][i].split('|')[0] for i in sel]))
    print(tag, len(sel), 'windows', f'{time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
