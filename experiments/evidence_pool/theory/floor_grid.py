"""Exact value of the Theorem 1 floor for the two-sensor example: the best product of experts over ALL positive expert
functions, found by solving the convex problem on a grid (natural log-experts G0(y), G1(y, x1), G2(y, x2)).
A dual feasible point certifies the value from below."""
import json, math, sys
import numpy as np
import torch
torch.set_num_threads(2); torch.set_default_dtype(torch.float64)


def solve(a, d, s, ny=81, nx=61, iters=400):
    sx = math.sqrt(a * a + d * d + s * s)
    y = torch.linspace(-4.5, 4.5, ny); x = torch.linspace(-4.5 * sx, 4.5 * sx, nx)
    N = lambda t, v: torch.exp(-.5 * t * t / v) / math.sqrt(2 * math.pi * v)
    w = d * d + s * s; c = -d * d; det = w * w - c * c                                    # noise covariance [[w, c], [c, w]]
    r1 = x[None, :] - a * y[:, None]
    q = (w * (r1[:, :, None] ** 2 + r1[:, None, :] ** 2) - 2 * c * r1[:, :, None] * r1[:, None, :]) / det
    p = N(y, 1.)[:, None, None] * torch.exp(-.5 * q) / (2 * math.pi * math.sqrt(det))      # p(y, x1, x2)
    p = p / p.sum()
    G0 = N(y, 1.).log().clone().requires_grad_(); G1 = (-.5 * r1 ** 2 / w).clone().requires_grad_(); G2 = (-.5 * r1 ** 2 / w).clone().requires_grad_()
    p0, p1, p2 = p.sum((1, 2)), p.sum(2), p.sum(1)
    H = lambda j, dim: (j * (j.clamp_min(1e-300).log() - j.sum(dim, keepdim=True).clamp_min(1e-300).log())).sum()   # E log p(y | x_S)
    base = [H(p0, 0), H(p1, 0), H(p2, 0), H(p, 0)]
    def risks():
        A = [G0, G0[:, None] + G1, G0[:, None] + G2, G0[:, None, None] + G1[:, :, None] + G2[:, None, :]]
        return [b - (j * (t - torch.logsumexp(t, 0, keepdim=True))).sum() for b, j, t in zip(base, (p0, p1, p2, p), A)]
    opt = torch.optim.LBFGS([G0, G1, G2], max_iter=iters, history_size=50, line_search_fn='strong_wolfe', tolerance_grad=1e-10, tolerance_change=1e-13)
    def closure():
        opt.zero_grad(); L = sum(risks()); L.backward(); return L
    opt.step(closure)
    with torch.no_grad():
        r = [float(t) for t in risks()]
        cond = lambda j: j / j.sum(0, keepdim=True).clamp_min(1e-300)
        l = (cond(p).clamp_min(1e-300).log() + p0.log()[:, None, None] - cond(p1).clamp_min(1e-300).log()[:, :, None] - cond(p2).clamp_min(1e-300).log()[:, None, :])
        # weighted median of l given x
        o = l.argsort(0); cw = cond(p).gather(0, o).cumsum(0); k = (cw < .5).sum(0, keepdim=True).clamp_max(ny - 1)
        med = l.gather(0, o).gather(0, k); M = float((p * (l - med).abs()).sum())
    return dict(d=d, s=s, risks=[round(t, 4) for t in r], floor_exact=round(sum(r), 4), M=round(M, 4), floor_simple=round(M * M / (8 + 2 * M), 4))


if __name__ == "__main__":
  for d in (0.0, .25, .5, 1., 2.):
      print(json.dumps(solve(1., d, .3)), flush=True)
