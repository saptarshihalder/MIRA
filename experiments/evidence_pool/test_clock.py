"""Checks of the networks with a clock, without downloads and trained weights: the kriging expert against a direct computation, no use of later reports, no use of lost readings.   python test_clock.py"""
import math, numpy as np, torch, data
from clock import ClockNet
from kriging import KERNELS, kriging
torch.manual_seed(0); rng = np.random.default_rng(0); B, n, Q, P = 3, 48, 12, data.P
T = np.sort(rng.uniform(0, 96, (B, n + Q)), 1); perm = np.stack([rng.permutation(n + Q) for _ in range(B)]); T = np.take_along_axis(T, perm, 1); base = np.sin(T / 9)[..., None] * rng.normal(size=(B, 1, P)) + .3 * rng.normal(size=(B, n + Q, P)); Y = base @ rng.normal(size=P) / 3 + .1 * rng.normal(size=(B, n + Q))
b = data.standardize(base, Y, np.ones((B, n, P), bool), n); b['st'], b['qt'] = torch.tensor(T[:, :n]).float(), torch.tensor(T[:, n:]).float(); b = data.attach_anchor(b); qm = (torch.rand(B, Q, P) > .4).float(); qm[..., 0] = 1.; qx = b['qx'] * qm
lw, m, v, _ = kriging(b, qx, qm); worst = 0.                                    # 1. posterior mean and evidence by plain inversion
for i in range(B):
    for j in range(0, Q, 5):
        w = qm[i, j].double(); X = torch.cat((b['sx'][i], qx[i, j][None])).double() * w; t = torch.cat((b['st'][i], b['qt'][i, j][None])).double(); L = X @ X.T / w.sum(); D = (t[:, None] - t[None]).abs(); R = torch.exp(-((X[:, None] - X[None]) ** 2).sum(-1) / w.sum() / 2); z = b['sy'][i].double(); mu = z.mean(); logs, means = [], []
        for l, r, lt, la, c, ta, s, d, e in KERNELS:
            u = D / ta; K = l * L + r * R + lt * L * torch.exp(-D / la) + c * ((1 + math.sqrt(3) * u) * torch.exp(-math.sqrt(3) * u) if s else torch.exp(-u)) + d * torch.exp(-2 * torch.sin(math.pi * D / 24) ** 2 - D / 500) + .01; A = K[:n, :n] + (e + 1e-8) * torch.eye(n); h = torch.linalg.solve(A, z - mu); means.append(mu + K[n, :n] @ h); logs.append(-n / 2 * torch.log((z - mu) @ h + 1e-6) - .5 * torch.linalg.slogdet(A)[1])
        worst = max(worst, (torch.stack(means) - m[i, j]).abs().max().item(), (torch.log_softmax(torch.stack(logs), 0) - lw[i, j]).exp().sub(1).abs().max().item())
print('kriging against plain inversion: largest difference %.1e' % worst); assert worst < 2e-3
net = ClockNet(d=32, layers=2, ff=64, near=True, pair=True, krige=True).eval(); [p.data.add_(.02 * torch.randn_like(p)) for p in net.parameters()]
f = lambda x, q: (lambda o: (o[0].exp() * o[1]).sum(-1))(net(b, x, q))
with torch.no_grad():
    a = f(qx, qm); late = b['qt'] > b['qt'].median(1, keepdim=True).values; o = f(qx + 5 * late[..., None] * qm, qm); d1, d2 = (a - o)[~late].abs().max().item(), (a - o)[late].abs().max().item(); d3 = (f(qx + 7 * (1 - qm), qm) - a).abs().max().item()
print('later reports change earlier answers by %.1e (their own by %.1e); lost readings change answers by %.1e' % (d1, d2, d3)); assert d1 < 1e-5 < d2 and d3 < 1e-5; print('passed')
