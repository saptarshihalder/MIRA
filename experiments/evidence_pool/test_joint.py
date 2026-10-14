"""Exactness checks: conditioning against brute-force multivariate normals, coherence across sensor subsets, timing."""
import math, time
import numpy as np
import torch
from scipy.stats import multivariate_normal as mvn
import data
from joint import JointNet, condition, predictive, mix_logpdf

torch.manual_seed(0); torch.set_num_threads(6)
b = data.pool(list(data.NETS), 'train', 5, 3)
net = JointNet()
for p in net.parameters():                                         # random, untrained weights: exactness must not need training
    if p.dim() > 1:
        torch.nn.init.normal_(p, std=.05)
with torch.no_grad():
    w = net.write(b).to(torch.float64)
P = data.P
rng = np.random.default_rng(0)
worst = 0.
for _ in range(60):
    e, q, c = rng.integers(len(b['sx'])), rng.integers(48), rng.integers(w.logw.shape[1])
    qm = b['qnat'][e, q].numpy() * (rng.random(P) > .4)
    S = np.flatnonzero(qm)
    L = torch.cat((w.L[e, c], w.Ly[e, c][None])).numpy(); psi = np.r_[w.psi[e, c].numpy(), w.psiy[e, c].item()]
    Sig = L @ L.T + np.diag(psi); mu = np.r_[w.mu[e, c].numpy(), w.muy[e, c].item()]
    x = b['qx'][e, q].double().numpy()
    ev, m, v = condition(w[[e]], torch.tensor(x)[None, None], torch.tensor(qm)[None, None].double())
    if len(S):
        G = np.linalg.solve(Sig[np.ix_(S, S)], Sig[S, P])
        ref = (mvn.logpdf(x[S], mu[S], Sig[np.ix_(S, S)]), mu[P] + G @ (x[S] - mu[S]), Sig[P, P] - G @ Sig[S, P])
    else:
        ref = (0., mu[P], Sig[P, P])
    worst = max(worst, *(abs(float(a[0, 0, c]) - r) / (1 + abs(r)) for a, r in zip((ev, m, v), ref)))
print('conditioning vs brute force, worst relative error', worst)
# coherence: averaging the prediction over a failed sensor's own predictive density returns the prediction without it
e, q = 7, 5
qm = b['qnat'][e:e + 1, q:q + 1].double().clone(); qx = b['qx'][e:e + 1, q:q + 1].double(); j = int(torch.nonzero(qm[0, 0])[2])
grid = torch.linspace(-40, 40, 160001, dtype=torch.float64)
ys = torch.tensor([-.7, 0., .4], dtype=torch.float64)
qm0 = qm.clone(); qm0[0, 0, j] = 0
X = qx.expand(1, len(grid), P).clone(); X[0, :, j] = grid
tot = 0.; norm = 0.
for a in range(0, len(grid), 8000):
    lw, mn, vr, lz = predictive(w[[e]], X[:, a:a + 8000], qm.expand(1, len(X[0, a:a + 8000]), P))
    joint = torch.stack([(mix_logpdf(lw, mn, vr, y.expand(lz.shape)) + lz).exp()[0] for y in ys])
    tot = tot + joint.sum(1); norm = norm + lz.exp().sum()
h = float(grid[1] - grid[0])
lw, mn, vr, lz0 = predictive(w[[e]], qx, qm0)
direct = torch.stack([mix_logpdf(lw, mn, vr, y.expand(1, 1))[0, 0].exp() for y in ys])
print('sensor removal: direct', direct.numpy(), 'integrated', (tot / norm).detach().numpy(), 'evidence ratio', float(norm * h / lz0.exp()))
# speed
net = JointNet(); print('parameters', sum(p.numel() for p in net.parameters()))
bb = data.pool(list(data.NETS), 'train', 10, 4); bb = {k: (v[:32] if torch.is_tensor(v) else {a: c[:32] for a, c in v.items()}) for k, v in bb.items()}
for rep in range(3):
    t0 = time.time(); w = net.write(bb); t1 = time.time()
    qm = bb['qnat'][:, :16] * (torch.rand(32, 16, P) > .3)
    lw, mn, vr, lz = predictive(w, bb['qx'][:, :16], qm); nll = -mix_logpdf(lw, mn, vr, bb['qy'][:, :16]).mean(); t2 = time.time()
    nll.backward(); t3 = time.time()
    print(f'write {t1 - t0:.3f}s  answer {t2 - t1:.3f}s  backward {t3 - t2:.3f}s  nll {nll.item():.3f}')
w64 = net.write(bb).to(torch.float64)
lw6, mn6, vr6, _ = predictive(w64, bb['qx'][:, :16].double(), qm.double())
print('float32 vs float64 nll, max abs diff', float((mix_logpdf(lw, mn, vr, bb['qy'][:, :16]) - mix_logpdf(lw6, mn6, vr6, bb['qy'][:, :16].double())).abs().max()))
