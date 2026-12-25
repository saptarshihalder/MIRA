"""Exploration on development windows: every constant-weight mixture of several predictors, from one pass over the windows.

The CRPS of a mixture F = sum_e a_e F_e is quadratic in the weights: CRPS(F, y) = sum_ef a_e a_f G_ef with
G_ef = int (F_e - H_y)(F_f - H_y) dz = (E|X_e - y| + E|X_f - y| - E|X_e - X_f|) / 2, so storing G for every window gives the CRPS of all
mixtures. The probability of the reporting step is linear in the weights and is stored for every query.

    python imagine.py --system long=runs/r_joint_long:runs/r_plain_long --out results/explore/x.npz --device cuda
A system is name=writers:readers (several runs joined by +). Its predictors: U the density itself, F the free answers of the readers, D the
completion of the readers by the writers, in which readings next to a remembered value are set to this value, K:kind the same with a critic; further readers given by --extra name=run enter as F and D as well.
"""
import argparse, math, time
from pathlib import Path
import numpy as np
import torch
import data
from complete import completed
from critic import load_critics
from devscore import NETS
from evaluate import load, nested_masks, pool_worlds, predict
from joint import absolute, escape, predictive
from train import take


def prune(lw, m, v, k):
    k = min(k, lw.shape[-1]); l, i = lw.topk(k, -1); return (l - torch.logsumexp(l, -1, keepdim=True)).exp(), m.gather(-1, i), v.gather(-1, i)


def gram(E, y, chunk=96):
    """E: list of (weights, means, variances) with shapes (N, C_e); y (N,) -> (N, E, E)"""
    n = len(E); to_y = torch.stack([(p * absolute(y[:, None] - m, v.sqrt())).sum(-1) for p, m, v in E], -1); X = to_y.new_zeros(len(y), n, n)
    for a in range(0, len(y), chunk):
        s = slice(a, a + chunk)
        for e in range(n):
            for f in range(e + 1):
                (p, m, v), (q, k, u) = E[e], E[f]
                X[s, e, f] = X[s, f, e] = torch.einsum('na,nb,nab->n', p[s], q[s], absolute(m[s, :, None] - k[s, None], (v[s, :, None] + u[s, None]).sqrt()))
    return .5 * (to_y[:, :, None] + to_y[:, None] - X)


def cell(lw, m, v, y, half):
    z, h = ((y[..., None] - m) / v.sqrt()).abs(), half[..., None] / v.sqrt() / math.sqrt(2)
    return (lw.exp() * .5 * (torch.erfc(z / math.sqrt(2) - h) - torch.erfc(z / math.sqrt(2) + h))).sum(-1)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--system', action='append', required=True); ap.add_argument('--extra', action='append', default=[]); ap.add_argument('--critic', action='append', default=[], help='system=run of critic.py, trained for the only reader of this system'); ap.add_argument('--out', required=True); ap.add_argument('--device', default='cpu')
    ap.add_argument('--folder', default='dev_panels'); ap.add_argument('--every', type=int, default=2); ap.add_argument('--nets', default=','.join(NETS)); ap.add_argument('--threads', type=int, default=0); ap.add_argument('--samples', type=int, default=16); ap.add_argument('--independent', action='store_true', help='draw the worlds of the samples independently'); ap.add_argument('--chunk', type=int, default=16); ap.add_argument('--lost', default='0,1,3,6,8,9,10'); ap.add_argument('--top', type=int, default=256)
    a = ap.parse_args(); lost = [int(k) for k in a.lost.split(',')]; t0 = time.time(); S = {}
    if a.threads:
        torch.set_num_threads(a.threads)
    if a.device != 'cpu':
        torch.set_default_device(a.device)
    get = lambda v: [load(r)[0].eval().to(a.device) for r in v.split('+') if r]
    for s in a.system:
        n, v = s.split('='); w, r = v.split(':'); S[n] = (get(w), get(r))
    X = {e.split('=')[0]: get(e.split('=')[1]) for e in a.extra}; K = {e.split('=')[0]: {k: [c.to(a.device)] for k, c in load_critics(e.split('=')[1]).items()} for e in a.critic}
    names = [f'{n}|{k}' for n, (w, r) in S.items() for k in ('U', *(('F', 'D', *(f'K:{c}' for c in K.get(n, ()))) if r else ()), *(f'D:{x}' for x in X))] + [f'F:{x}' for x in X]
    out, G = {}, []; print(names, flush=True)
    for net in a.nets.split(','):
        d = torch.load(Path(a.folder) / f'dev_{net}.pt', weights_only=False, map_location='cpu'); s = np.arange(0, d['pool']['n'], a.every); t = torch.as_tensor(s, device='cpu'); p = data.panel_pool(d, t); masks = nested_masks(p['qnat'])
        half = (torch.as_tensor(data.step(net, d['pool']['qy'][t].double().numpy()) / 2, device=a.device) / p['yscale'][:, None].double()).float(); G += [f"{net}|{d['pool']['keys'][i].split('|')[0]}" for i in s]
        for i in range(0, len(s), a.chunk):
            z = slice(i, i + a.chunk); b = take(p, z); W = {n: pool_worlds([m.write(b) for m in w]) for n, (w, r) in S.items()}; g = {n: torch.Generator(device=a.device).manual_seed(99 + i) for n in S}
            for k in lost:
                qm = masks[k][z]; E = []
                for n, (w, r) in S.items():
                    E.append(escape(*predictive(W[n], b['qx'], qm)[:3])); state = g[n].get_state()
                    if r:
                        o = completed(r, W[n], b, b['qx'], qm, a.samples, g[n], True, K.get(n), not a.independent); E += [predict(r, b, b['qx'], qm), *(o.values() if n in K else [o])]
                    for x in X.values():
                        g[n].set_state(state); E.append(completed(x, W[n], b, b['qx'], qm, a.samples, g[n], True, None, not a.independent))          # the same imagined readings for every reader
                E += [predict(x, b, b['qx'], qm) for x in X.values()]; y = b['qy']; f = lambda t: t.reshape(-1, t.shape[-1])
                M = gram([tuple(f(t) for t in prune(*e, a.top)) for e in E], y.reshape(-1)).reshape(*y.shape, len(E), len(E)).mean(1)
                out.setdefault(('G', k), []).append(M.cpu().numpy()); out.setdefault(('B', k), []).append(torch.stack([cell(*e, y, half[z]) for e in E], -1).cpu().numpy())
        print(net, len(s), f'{time.time() - t0:.0f}s', flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, names=np.array(names), groups=np.array(G), lost=np.array(lost), **{f'{x}{k}': np.concatenate(v).astype(np.float32) for (x, k), v in out.items()}); print('written', a.out, f'{time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
