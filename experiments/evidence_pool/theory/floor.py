"""Theorem 1 checked numerically: two sensors that share a disturbance, x_j = a_j y + d_j u + s_j e_j.

A sensor-wise network turns each reading into a vote (precision, weighted location) with its own multilayer perceptron
and adds the votes. It is trained on the four patterns {}, {1}, {2}, {1, 2} by minimizing the exact excess loss on fresh
samples. The lifted network adds votes about (y, u) instead and is otherwise the same. The truth is known, so every
excess loss is a Kullback-Leibler divergence, not an estimate against another model.

    python floor.py --kind sensor --width 64 --d 1.0 --seed 0
"""
import argparse, json, math
import numpy as np
import torch
from torch import nn


def truth(a, d, s, x, S):
    """Exact posterior mean and variance of y given x_S for unit-variance y and u."""
    W = torch.stack((a, d), 1)[S] / s[S, None]
    M = torch.eye(2, dtype=x.dtype) + W.T @ W
    C = torch.linalg.inv(M)
    return (x[:, S] / s[S]) @ W @ C[:, 0], C[0, 0].expand(len(x))


def kl(m, v, mq, vq):
    return .5 * (torch.log(vq / v) + (v + (m - mq) ** 2) / vq - 1)


class Net(nn.Module):
    """Votes from one perceptron per sensor. L = 1: votes about y. L = 2: votes about (y, u), one rank-one site each."""
    def __init__(self, P, width, L):
        super().__init__()
        self.L = L
        mk = lambda o: nn.Sequential(nn.Linear(1, width), nn.GELU(), nn.Linear(width, width), nn.GELU(), nn.Linear(width, o))
        self.f = nn.ModuleList(mk(2 if L == 1 else L + 2) for _ in range(P))
        self.p0 = nn.Parameter(torch.zeros(1)); self.e0 = nn.Parameter(torch.zeros(1))

    def forward(self, x, S):
        N = len(x)
        if self.L == 1:
            lam, eta = self.p0.exp().expand(N), self.e0.expand(N)
            for j in S:
                o = self.f[j](x[:, j:j + 1])
                lam = lam + nn.functional.softplus(o[:, 0]); eta = eta + o[:, 1]
            return eta / lam, 1 / lam
        M = torch.diag_embed(torch.cat((self.p0.exp(), torch.ones(self.L - 1))).expand(N, self.L)); h = torch.zeros(N, self.L)
        h = h + torch.cat((self.e0, torch.zeros(self.L - 1)))
        for j in S:
            o = self.f[j](x[:, j:j + 1]); w = o[:, :self.L]
            M = M + nn.functional.softplus(o[:, self.L])[:, None, None] * w[:, :, None] * w[:, None]
            h = h + w * o[:, self.L + 1:]
        C = torch.linalg.inv(M)
        return (C @ h[..., None])[:, 0, 0], C[:, 0, 0]


def bound(a, d, s, n=2_000_000, seed=0):
    """Right-hand side of Theorem 1, M^2 / (8 + 2 M), M = E|l - median(l | x)|, l the interaction of the pair."""
    rng = np.random.default_rng(seed); g = torch.Generator().manual_seed(seed)
    y, u = torch.randn(n // 200, 1, dtype=torch.float64, generator=g), torch.randn(n // 200, 1, dtype=torch.float64, generator=g)
    x = a * y + d * u + s * torch.randn(n // 200, 2, dtype=torch.float64, generator=g)
    m, v = truth(a, d, s, x, [0, 1])
    t = m[:, None] + v[:, None].sqrt() * torch.randn(len(x), 201, dtype=torch.float64, generator=g)      # y | x
    lp = lambda mm, vv: -.5 * (math.log(2 * math.pi) + torch.log(vv)[:, None] + (t - mm[:, None]) ** 2 / vv[:, None])
    l = lp(m, v) + lp(torch.zeros(len(x), dtype=torch.float64), torch.ones(len(x), dtype=torch.float64)) - lp(*truth(a, d, s, x, [0])) - lp(*truth(a, d, s, x, [1]))
    M = (l - l.median(1, keepdim=True).values).abs().mean().item()
    return M, M * M / (8 + 2 * M)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--kind', choices=('sensor', 'lifted')); ap.add_argument('--width', type=int, default=64)
    ap.add_argument('--d', type=float, default=1.); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--steps', type=int, default=3000)
    ap.add_argument('--sigma', type=float, default=.3); ap.add_argument('--out', default=None)
    b = ap.parse_args()
    torch.manual_seed(b.seed); torch.set_num_threads(1)
    a, d, s = torch.tensor([1., 1.]), torch.tensor([b.d, -b.d]), torch.tensor([b.sigma, b.sigma])
    net = Net(2, b.width, 1 if b.kind == 'sensor' else 2)
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, b.steps, 1e-5)
    pats = [[], [0], [1], [0, 1]]
    def risks(x):
        return torch.stack([kl(*truth(a, d, s, x, S), *net(x, S)).mean() for S in pats])
    for _ in range(b.steps):
        y, u = torch.randn(1024, 1), torch.randn(1024, 1)
        loss = risks(a * y + d * u + s * torch.randn(1024, 2)).sum()
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 5.); opt.step(); sch.step()
    with torch.no_grad():
        y, u = torch.randn(200000, 1), torch.randn(200000, 1)
        r = risks(a * y + d * u + s * torch.randn(200000, 2))
    M, lo = bound(a.double(), d.double(), s.double())
    res = dict(kind=b.kind, width=b.width, d=b.d, sigma=b.sigma, seed=b.seed, params=sum(p.numel() for p in net.parameters()),
               risks=[round(float(t), 5) for t in r], total=round(float(r.sum()), 5), M=round(M, 5), floor=round(lo, 5))
    print(json.dumps(res), flush=True)
    if b.out:
        open(b.out, 'a').write(json.dumps(res) + '\n')


if __name__ == '__main__':
    main()
