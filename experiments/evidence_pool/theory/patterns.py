"""Theorems 2 and 3 checked on a law whose every conditional is known: eight sensors, three regimes, two shared
disturbances (a mixture of three shared-factor Gaussians). Excess losses are measured against the exact conditionals on
all 2^8 = 256 patterns of surviving sensors.

    joint   one density (8 worlds) written by its parameters, answered by exact conditioning
    plain   a mask-aware multilayer perceptron with a 5-component mixture output (3 hidden layers of 256)
Training patterns: 'one' = all sensors working or a single one lost (9 of 256 patterns), predictive loss only;
                   'one+' = the same patterns, and the joint model also gets the likelihood of the surviving readings;
                   'all' = every pattern equally likely (the joint model also gets the likelihood of the readings).
"""
import argparse, itertools, json, math, sys
from pathlib import Path
import torch
from torch import nn
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from joint import Worlds, predictive, mix_logpdf, condition

P, R = 8, 2


def law(seed=0):
    g = torch.Generator().manual_seed(seed); C = 3
    a = torch.randn(1, C, P, 1, generator=g) * .5 + torch.tensor([1., -1.]).repeat(P // 2)[None, None, :, None] * .4
    D = torch.randn(1, C, P, R, generator=g) * .8
    L = torch.cat((a, D), -1)
    Ly = torch.zeros(1, C, R + 1); Ly[..., 0] = .8
    return Worlds(torch.log(torch.tensor([[.45, .35, .2]])), torch.randn(1, C, P, generator=g) * 1.2, torch.full((1, C, P), .12), L,
                  torch.tensor([[-1., .3, 1.4]]), torch.full((1, C), .02), Ly, torch.full((1, C), 1e-9), torch.full((1, C), 1e-9))


def sample(w, n, g=None):
    c = torch.multinomial(w.logw[0].exp(), n, replacement=True, generator=g)
    f = torch.randn(n, w.L.shape[-1], generator=g)
    x = w.mu[0, c] + torch.einsum('npr,nr->np', w.L[0, c], f) + w.psi[0, c].sqrt() * torch.randn(n, P, generator=g)
    y = w.muy[0, c] + (w.Ly[0, c] * f).sum(-1) + w.psiy[0, c].sqrt() * torch.randn(n, generator=g)
    return x, y


class Joint(nn.Module):
    def __init__(self, C=8, K=3, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(100 + seed)
        self.lw = nn.Parameter(torch.zeros(1, C)); self.mu = nn.Parameter(torch.randn(1, C, P, generator=g)); self.lp = nn.Parameter(torch.full((1, C, P), -.5))
        self.L = nn.Parameter(.5 * torch.randn(1, C, P, K, generator=g)); self.my = nn.Parameter(torch.randn(1, C, generator=g))
        self.ly = nn.Parameter(torch.full((1, C), -1.5)); self.Ly = nn.Parameter(.5 * torch.randn(1, C, K, generator=g))

    def worlds(self):
        t = torch.full_like(self.my, 1e-9)
        return Worlds(torch.log_softmax(self.lw, -1), self.mu, self.lp.exp() + 1e-3, self.L, self.my, self.ly.exp() + 1e-4, self.Ly, t, t)

    def forward(self, x, m):
        lw, mn, v, lz = predictive(self.worlds(), x[None], m[None]); return lw[0], mn[0], v[0], lz[0]


class Plain(nn.Module):
    def __init__(self, width=256, M=5, seed=0):
        super().__init__(); self.M = M
        self.f = nn.Sequential(nn.Linear(2 * P, width), nn.GELU(), nn.Linear(width, width), nn.GELU(), nn.Linear(width, width), nn.GELU(), nn.Linear(width, 3 * M))

    def forward(self, x, m):
        o = self.f(torch.cat((x * m, 2 * m - 1), -1)).reshape(-1, 3, self.M)
        return torch.log_softmax(o[:, 0], -1), o[:, 1] * 2, torch.exp(3 * torch.tanh(o[:, 2] / 3)), None


@torch.no_grad()
def hidden_error(q, w, x, inner=256, trial=128, seed=6):
    """D of Theorem 3: the divergence of the mean posterior of the hidden state h = (world c, factors f) under the true law w from
    its prior under q. One state is drawn from the posterior of every sample x, and D is the mean of log r(h) with
    r(h) = mean posterior / prior. Two estimates of r(h) are made, and the one with the smaller relative variance is used:
    (1) the mean of w(x') / q(x') over x' drawn from q given h, which is precise when q is close to w;
    (2) for every regime k of w, the factors are integrated in closed form and the posterior weight of world c, a number between
        zero and one, is averaged over x' from regime k given f; this is exact if q has a single world.
    A trial decides between (1) and (2) for every sample, and the estimate is then made with new draws. (The first version decided with the
    draws of the estimate itself. Because an estimate that is too large by chance has a small relative variance, its values of D were slightly
    too large.) Half of the relative variance is added to log r (second-order correction of the bias of the logarithm).
    Returns D, its standard error, the mean of 1 / r(h), which must be one, its standard error, and the mean relative variance."""
    q, w, x = (v.to(torch.float64) for v in (q, w, x)); g = torch.Generator().manual_seed(seed); n = len(x); K = q.L.shape[-1]; dt = dict(dtype=x.dtype); C, U = q.L.shape[1], w.L.shape[1]
    one = lambda u: torch.ones(1, u.shape[1], P, **dt); weight = lambda u: torch.log_softmax(q.logw + condition(q, u, one(u))[0][0], -1)
    L, psi, mu = q.L[0], q.psi[0], q.mu[0]; V = torch.linalg.inv(torch.eye(K, **dt) + torch.einsum('cpk,cpl->ckl', L / psi[..., None], L)); W = torch.einsum('ckl,cpl->ckp', V, L / psi[..., None])
    c = torch.multinomial(weight(x[None]).exp(), 1, generator=g)[:, 0]
    f = torch.einsum('nkp,np->nk', W[c], x - mu[c]) + torch.einsum('nkl,nl->nk', torch.linalg.cholesky(V)[c], torch.randn(n, K, generator=g, **dt))
    S = w.L[0] @ w.L[0].transpose(1, 2) + torch.diag_embed(w.psi[0]); a = torch.einsum('ckp,ucp->cuk', W, w.mu[0][:, None] - mu)
    F = V[:, None] + torch.einsum('ckp,upq,clq->cukl', W, S, W); G = torch.einsum('upq,ckq,cukl->cupl', S, W, torch.linalg.inv(F)); T = S[None] - torch.einsum('cupl,clq,uqr->cupr', G, W, S); T = torch.linalg.cholesky((T + T.transpose(-1, -2)) / 2 + 1e-12 * torch.eye(P, **dt))
    out, var = [], []

    def two(ci, fi, inner):
        B = len(ci); u = (mu[ci] + torch.einsum('npk,nk->np', L[ci], fi))[:, None] + psi[ci].sqrt()[:, None] * torch.randn(B, inner, P, generator=g, **dt); u = u.reshape(1, -1, P)
        l = (predictive(w, u, one(u))[3] - predictive(q, u, one(u))[3]).reshape(B, inner); r1 = torch.logsumexp(l, 1) - math.log(inner); v1 = (torch.exp(l - r1[:, None]) - 1).square().mean(1) / (inner - 1)
        d = fi[:, None] - a[ci]; k = w.logw + .5 * (fi ** 2).sum(-1, keepdim=True) - q.logw[0, ci][:, None] - .5 * torch.linalg.slogdet(F[ci])[1] - .5 * torch.einsum('nuk,nukl,nul->nu', d, torch.linalg.inv(F[ci]), d)
        u = (w.mu[0] + torch.einsum('nupl,nul->nup', G[ci], d))[:, :, None] + torch.einsum('nupq,numq->nump', T[ci], torch.randn(B, U, inner, P, generator=g, **dt)); h = weight(u.reshape(1, -1, P)).exp().reshape(B, U, inner, C)
        h = h.gather(-1, ci[:, None, None, None].expand(B, U, inner, 1))[..., 0]; e = k.exp() * h.mean(-1); r2 = e.sum(-1); v2 = (k.exp() ** 2 * h.var(-1)).sum(-1) / inner / r2 ** 2
        return r1 + v1 / 2, v1, r2.log() + v2 / 2, v2
    for i in torch.arange(n).split(250):
        _, v1, _, v2 = two(c[i], f[i], trial); first = v1 < v2; r1, v1, r2, v2 = two(c[i], f[i], inner); out.append(torch.where(first, r1, r2)); var.append(torch.where(first, v1, v2))
    out = torch.cat(out); inv = torch.exp(-out); return tuple(t.item() for t in (out.mean(), out.std() / math.sqrt(n), inv.mean(), inv.std() / math.sqrt(n), torch.cat(var).mean()))


@torch.no_grad()
def excess(net, w, n=4000, seed=5):
    """Excess loss at every pattern, and for the joint model its joint excess loss J and the terms of Theorem 3, on one
    common sample."""
    x, y = sample(w, n, torch.Generator().manual_seed(seed))
    pats = torch.tensor(list(itertools.product((0., 1.), repeat=P)))
    r, lp, lq = [], {}, {}
    for m in pats:
        mm = m.expand(n, P)
        lw, mn, v, lz = predictive(w, x[None], mm[None]); t = mix_logpdf(lw[0], mn[0], v[0], y)
        q = net(x, mm); r.append(((t - mix_logpdf(*q[:3], y)).mean().item()))
        if m.sum() >= P - 1 and q[3] is not None:                    # log densities of the readings, all or all but one
            k = 'all' if m.all() else int((m == 0).nonzero()); lp[k], lq[k] = lz[0], q[3]
    if not lp:
        return pats.sum(1).tolist(), r, None
    Jx = (lp['all'] - lq['all']).mean().item(); full = r[-1]
    fill = [Jx - (lp[j] - lq[j]).mean().item() for j in range(P)]   # loss of predicting reading j from the others
    D, err, inv, inv_se, var = hidden_error(net.worlds(), w, x)
    return pats.sum(1).tolist(), r, dict(J=full + Jx, full=full, fill=fill, D=D, D_se=err, D_control=inv, D_control_se=inv_se, D_var=var, bound=full + sum(fill) + D)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--model', default='joint'); ap.add_argument('--train', default='one'); ap.add_argument('--steps', type=int, default=6000)
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--out', default=None); ap.add_argument('--track', action='store_true')
    a = ap.parse_args(); torch.set_num_threads(1); torch.manual_seed(a.seed)
    w = law(); net = (Joint if a.model == 'joint' else Plain)(seed=a.seed)
    opt = torch.optim.Adam(net.parameters(), lr=1e-2 if a.model == 'joint' else 1e-3); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps, 1e-5)
    marks = sorted({int(a.steps * t) for t in (0, .003, .01, .03, .1, .3, 1.)}) if a.track else [a.steps]; B = 512
    for s in range(a.steps + 1):
        if s in marks:
            k, r, J = excess(net, w)
            T, J = J, (J['J'] if J else None)
            d = dict(model=a.model, train=a.train, seed=a.seed, step=s, J=J, theorem3=T, alive=k, excess=[round(t, 6) for t in r])
            by = {int(n): round(sum(t for t, u in zip(r, k) if u == n) / max(1, sum(u == n for u in k)), 4) for n in range(P + 1)}
            print(a.model, a.train, a.seed, s, 'J', J, 'T3 sum', T and round(T['bound'], 4), 'full', T and round(T['full'], 4), 'fill', T and round(sum(T['fill']), 4), 'D', T and round(T['D'], 4), 'max', round(max(r), 4), 'by survivors', by, flush=True)
            if a.out:
                open(a.out, 'a').write(json.dumps(d) + '\n')
        if s == a.steps:
            break
        x, y = sample(w, B)
        if a.train.startswith('one'):
            u = torch.randint(0, P + 1, (B, 1)); m = (torch.arange(P)[None] != u).float()
        else:
            m = (torch.rand(B, P) < .5).float()
        q = net(x, m); loss = -mix_logpdf(*q[:3], y).mean()
        if a.train != 'one' and a.model == 'joint':
            loss = loss - q[3].mean() / P
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 5.); opt.step(); sch.step()


if __name__ == '__main__':
    main()
