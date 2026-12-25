"""Completion: any predictor that needs all readings, tied into one joint density by the readings that UPT describes.

Let r(y | x) be the answer of a predictor to complete readings and Q(x) the density of the readings that UPT writes. Then
Q*(y, x) = r(y | x) Q(x) is one joint density, and its answer to the surviving readings x_S is the mean of r(y | x_S, u) over the lost
readings u ~ Q(u | x_S). Here r is the matched transformer, and the mean is taken over m samples of u.
"""
import math
import torch
from evaluate import pool_worlds
from joint import ESCAPE, LOG2PI, SIZES, factored
from mosaic import snap, step


def spread(a, y, m, g):
    """m components of a mixture with log weights a (B, Q, C) for every query. The components are put in the order of their mean answers y, and
    one is drawn from each of m slices of equal probability. Every sample alone still follows the weights, and the mean of the m answers varies less."""
    B, Q, C = a.shape; o = y.argsort(-1); c = torch.softmax(a.double(), -1).gather(-1, o).cumsum(-1); u = (torch.arange(m) + torch.rand(B, Q, m, generator=g, dtype=torch.float64)) / m
    return o.gather(-1, torch.searchsorted(c, u * c[..., -1:]).clamp_max(C - 1))


def fill(w, qx, qm, m, g, even=True):
    """m samples of all readings given the surviving ones, from the written density: (B, Q, m, P). Present readings stay as they are.
    even: the worlds and states of the samples are spread evenly over the answers (see spread) instead of being drawn independently."""
    B, Q, P = qx.shape; n = qm.sum(-1, keepdim=True); d, ld, my, _ = factored(w, qx, qm); C = d.shape[-1]; R = w.L.shape[-1]
    a = torch.cat([(w.logw + w.ls[..., i])[:, None] - .5 * (d / s ** 2 + ld + n * (LOG2PI + 2 * math.log(s))) for i, s in enumerate(SIZES)], -1) if w.ls is not None else w.logw[:, None] - .5 * (d + ld + n * LOG2PI)
    G = a.shape[-1]; a = torch.cat([a] + [t.logw[:, None] + t.evidence(qx, qm) for t in w.mosaics], -1)
    if even:
        my = torch.cat([my] * (G // C) + [t.mean()[:, None].expand(B, Q, -1) for t in w.mosaics], -1); j = spread(a, my, m, g)
    else:
        j = torch.multinomial(torch.softmax(a.double(), -1).reshape(B * Q, -1), m, replacement=True, generator=g).reshape(B, Q, m)
    i = j.clamp_max(G - 1); c, s = i % C, torch.tensor(SIZES)[i // C][..., None]
    b = torch.arange(B)[:, None, None]; mu, psi, L = w.mu[b, c].double(), w.psi[b, c].double(), w.L[b, c].double(); s = s.double(); q = qm[:, :, None].double(); x = qx[:, :, None].double()      # (B, Q, m, P[, R])
    A = torch.eye(R, dtype=torch.float64) + torch.einsum('bqmpr,bqmpt,bqmp->bqmrt', L, L, q / psi); h = torch.einsum('bqmpr,bqmp->bqmr', L, q * (x - mu) / (s * psi))
    U = torch.linalg.cholesky(A); rn = lambda *k: torch.randn(*k, generator=g).double()
    f = torch.cholesky_solve(h[..., None], U)[..., 0] + torch.linalg.solve_triangular(U.transpose(-1, -2), rn(B, Q, m, R, 1), upper=True)[..., 0]
    z = mu + s * ((L @ f[..., None])[..., 0] + psi.sqrt() * rn(B, Q, m, P)); k = j - G
    for t in w.mosaics:                                                        # the samples that fell into a mosaic state
        n = t.logw.shape[1]; z = torch.where(((k >= 0) & (k < n))[..., None], t.draw(k.clamp(0, n - 1).reshape(B, Q * m), g).reshape(B, Q, m, P).double(), z); k = k - n
    return torch.where(q > 0, x, z).to(qx.dtype)


@torch.no_grad()
def completed(plain, w, b, qx, qm, m, g, snapped=False, critics=None, even=True):
    """Mixture of y for queries: the mean of the ensemble `plain` over m completions of the readings under the worlds w. The repeated
    calibration values and the broad share are the same in every completion, so only the free components multiply. critics: {name: one
    critic for every reader}; then the completions are weighted by exp(critic), and the result is {name: mixture}, with '' for equal weights."""
    B, Q, P = qx.shape; X = fill(w, qx, qm, m, g, even).reshape(B, Q * m, P); one = torch.ones_like(X); out = {k: [] for k in ('', *(critics or ()))}
    if snapped:                                                                # real or imagined, a reading next to a remembered value is this value
        X = snap(X, b, step(b['sx'], b['sm']))
    for i, net in enumerate(plain):
        l, mean, var, *h = net(b, X, one, hidden=critics is not None); K = net.M; l, mean, var = (t.reshape(B, Q, m, -1) for t in (l, mean, var)); lin = [torch.cat((t[..., :K].reshape(B, Q, -1), t[:, :, 0, K:]), -1) for t in (mean, var)]
        for k in out:
            v = l + (torch.log_softmax(critics[k][i](h[0]).reshape(B, Q, m, 1), 2) if k else -math.log(m)); out[k].append((torch.cat((v[..., :K].reshape(B, Q, -1), torch.logsumexp(v[..., K:], 2)), -1), *lin))
    out = {k: tuple(torch.cat([o[i] for o in v], -1) - (math.log(len(plain)) if i == 0 else 0) for i in range(3)) for k, v in out.items()}
    return out if critics else out['']


# ------------------------------------------------------------------ development windows only (before 10 September 2026)
def main():
    """Zero to ten lost sensors on every second development window, as in ablate.py: UPT, the matched transformer and its completion.

        python complete.py --joint runs/o_joint --plain runs/o_plain --out results/complete_one.json [--device cuda] [--samples 16] [--also nolik=runs/o_joint_lam0]
    """
    import argparse, json, time
    from pathlib import Path
    import numpy as np
    import data
    from analyze import paired, ratio
    from devscore import NETS
    from evaluate import load, metrics, nested_masks, predict
    from joint import escape, predictive
    from train import take
    ap = argparse.ArgumentParser(); ap.add_argument('--joint', required=True); ap.add_argument('--plain', required=True); ap.add_argument('--out', required=True); ap.add_argument('--samples', type=int, default=16); ap.add_argument('--every', type=int, default=2)
    ap.add_argument('--device', default='cpu'); ap.add_argument('--folder', default='dev_panels'); ap.add_argument('--chunk', type=int, default=16); ap.add_argument('--lost', default='0,1,2,3,4,5,6,7,8,9,10')
    ap.add_argument('--also', default='', help='further joint networks to be scored on the same queries: name=run,name=run; run+run is the average of two'); a = ap.parse_args(); also = dict(x.split('=') for x in a.also.split(',') if x); lost = [int(k) for k in a.lost.split(',')]
    J, F = ([load(r)[0].eval() for r in v.split(',')] for v in (a.joint, a.plain)); A = {k: [load(r)[0].eval() for r in v.split('+')] for k, v in also.items()}; t0 = time.time(); R, G = {}, []
    if a.device != 'cpu':
        torch.set_default_device(a.device); J, F = ([m.to(a.device) for m in v] for v in (J, F)); A = {k: [m.to(a.device) for m in v] for k, v in A.items()}
    g = torch.Generator(device=a.device).manual_seed(99)
    with torch.no_grad():
        for n in NETS:
            d = torch.load(Path(a.folder) / f'dev_{n}.pt', weights_only=False, map_location='cpu'); s = np.arange(0, d['pool']['n'], a.every); t = torch.as_tensor(s, device='cpu'); p = data.panel_pool(d, t); masks = nested_masks(p['qnat'])
            half = torch.as_tensor(data.step(n, d['pool']['qy'][t].double().numpy()) / 2, device=a.device) / p['yscale'][:, None].double(); G += [f"{n}|{d['pool']['keys'][i].split('|')[0]}" for i in s]
            for i in range(0, len(s), a.chunk):
                z = slice(i, i + a.chunk); b = take(p, z); w = pool_worlds([m.write(b) for m in J]); wa = {k: pool_worlds([m.write(b) for m in v]) for k, v in A.items()}
                for k in lost:
                    qm = masks[k][z]
                    for name, q in (('upt', escape(*predictive(w, b['qx'], qm)[:3])), ('plain', predict(F, b, b['qx'], qm)), ('completed', completed(F, w, b, b['qx'], qm, a.samples, g)), *((x, escape(*predictive(v, b['qx'], qm)[:3])) for x, v in wa.items())):
                        r = metrics(*q, b['qy'], top=512, half=half[z].float())
                        for x in ('crps', 'bin'):
                            R.setdefault((name, k, x), []).append(r[x].double().mean(1).cpu().numpy())
            print(n, len(s), f'{time.time() - t0:.0f}s', flush=True)
    R = {k: np.concatenate(v) for k, v in R.items()}; G = np.array(G); gm = lambda v: float(np.mean([v[G == q].mean() for q in sorted(set(G))]))
    res = dict(windows=len(G), groups=len(set(G)), samples=a.samples, joint=a.joint, plain=a.plain, lost=lost, mean={f'{m}|{k}|{x}': gm(v) for (m, k, x), v in R.items()})
    for m, r in (('completed', 'plain'), ('completed', 'upt'), ('upt', 'plain'), *((x, r) for x in also for r in ('upt', 'plain'))):
        for k in lost:
            res[f'{m}/{r}|{k}'] = dict(crps=ratio(R[m, k, 'crps'], R[r, k, 'crps'], G), bin=paired(R[r, k, 'bin'], R[m, k, 'bin'], G)); c, l = res[f'{m}/{r}|{k}'].values()
            print(f"{m:9s} / {r:5s} lost {k:2d}: CRPS {c['ratio']:.3f} [{c['lo']:.3f}, {c['hi']:.3f}] | gain in log loss {l['gain']:+.3f} [{l['lo']:+.3f}, {l['hi']:+.3f}]", flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1)); np.savez_compressed(Path(a.out).with_suffix('.npz'), groups=G, **{f'{m}|{k}|{x}': v.astype(np.float32) for (m, k, x), v in R.items()})


if __name__ == '__main__':
    main()
