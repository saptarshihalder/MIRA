"""One window as a worked example of the second design, for Figure 3: the calibration rows, the worlds that the writer writes (seen in the
plane of one sensor and the target), the rows that every sensor repeats in the mosaic states, the imagined rows of every query, and the
answers of the writer, of the reader and of UPT when sensors fail one after another.

    python example_second.py --net dwd_t2m_f --writer runs/g_joint_s1 --reader runs/f_plain_s1 --seed 3 --out results/example_second.npz
"""
import argparse
import numpy as np
import torch
import data
from complete import completed, fill
from evaluate import load, nested_masks
from joint import escape, predictive
from train import take

ap = argparse.ArgumentParser(); ap.add_argument('--net', default='dwd_t2m_f'); ap.add_argument('--writer', default='runs/g_joint_s1'); ap.add_argument('--reader', default='runs/f_plain_s1'); ap.add_argument('--seed', type=int, default=3)
ap.add_argument('--window', type=int, default=0); ap.add_argument('--n', type=int, default=1); ap.add_argument('--split', default='val'); ap.add_argument('--samples', type=int, default=16); ap.add_argument('--out', default='results/example_second.npz'); a = ap.parse_args()
torch.set_num_threads(1); W, R = (load(r)[0].eval() for r in (a.writer, a.reader)); p = data.pool([a.net], a.split, a.n, a.seed); b = take(p, slice(a.window, a.window + 1)); LOST = (0, 3, 6, 9)


def bins(q, e):
    """Exact probability of every bin under a mixture (log weights, means, variances) of one window: (Q, bins)."""
    lw, m, v = (t[0].double() for t in q); z = (e - m[:, :, None]) / v.sqrt()[:, :, None]; return torch.diff((lw.exp()[:, :, None] * .5 * torch.erfc(-z / 2 ** .5)).sum(1), dim=-1)


with torch.no_grad():
    w = W.write(b); m = w.mosaics[0]; S = torch.einsum('bcpr,bcr->bcp', w.L, w.Ly); vx = (w.L ** 2).sum(-1) + w.psi; vy = (w.Ly ** 2).sum(-1) + w.psiy; masks = nested_masks(b['qnat']); e = torch.linspace(-5, 5, 101, dtype=torch.float64); own, read, rows, post = [], [], [], []
    for k in LOST:
        own.append(bins(escape(*predictive(w, b['qx'], masks[k])[:3]), e)); read.append(bins(completed([R], w, b, b['qx'], masks[k], a.samples, torch.Generator().manual_seed(1), True), e))
        rows.append(fill(w, b['qx'], masks[k], a.samples, torch.Generator().manual_seed(1))[0]); t = torch.logsumexp(m.logw[:, None] + m.evidence(b['qx'], masks[k]), -1) - predictive(w, b['qx'], masks[k])[3]; post.append(t.exp()[0])
n = b['sx'].shape[1]; kind = np.repeat([0, 3, 1], [2, n, n])                    # global worlds, value worlds, local worlds: the order in which they are written
np.savez_compressed(a.out, sx=b['sx'][0], sy=b['sy'][0], sm=b['sm'][0], qx=b['qx'][0], qy=b['qy'][0], kind=kind, weight=w.logw[0].exp(), mu=w.mu[0], muy=w.muy[0], cov=S[0], vx=vx[0], vy=vy[0], A=m.A[0], free=m.free[0], state=m.logw[0].exp(), rho=m.rho[0], var=m.var[0], Ay=m.Ay[0],
                    masks=np.stack([masks[k][0] for k in LOST]), edges=e, writer=np.stack(own), reader=np.stack(read), rows=np.stack(rows), mosaic_share=np.stack(post), yloc=b['yloc'], yscale=b['yscale'], net=a.net)
print('worlds', len(kind), 'share written', [round(float(w.logw[0].exp()[torch.as_tensor(kind == k)].sum()), 3) for k in (0, 1, 3)], 'mosaic', round(float(m.logw[0].exp().sum()), 3), '| share of the mosaic states after conditioning', [round(float(t.mean()), 3) for t in post])
