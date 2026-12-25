"""The theorem on imagined readings checked on the law of patterns.py (eight sensors, three regimes, every conditional known).

Two networks see complete rows only, never a failure: a reader r(y | x), the multilayer perceptron of patterns.py without its mask input,
and a density Q(x) of the readings with 8 worlds. Every other pattern S is answered by imagining the lost readings,
q_S(y | x_S) = E r(y | x_S, u) with u ~ Q(u | x_S). For all 256 patterns the excess loss is compared with its bound,
R_S <= R_full(r) + F_S, where F_S is the excess loss of Q when it predicts the lost readings from the surviving ones.

    python theory/imagined.py --seed 0 --out results/theory/imagined.jsonl
"""
import argparse, itertools, json, math
import torch
from torch import nn
from patterns import Joint, P, Plain, law, predictive, sample
from joint import mix_logpdf


class Reader(Plain):
    """The same network without the mask: it is never told which readings are real."""
    def __init__(self, width=256, M=5, seed=0):
        super().__init__(width, M, seed); self.f[0] = nn.Linear(P, width)

    def forward(self, x):
        o = self.f(x).reshape(-1, 3, self.M); return torch.log_softmax(o[:, 0], -1), o[:, 1] * 2, torch.exp(3 * torch.tanh(o[:, 2] / 3))


def draw(q, x, m, k, g):
    """k samples of all readings (n, k, P) from the density q given the surviving readings x (n, P) with one common mask m (P,)."""
    n = len(x); a, l = m > 0, m == 0; mu, L, psi = q.mu[0], q.L[0], q.psi[0]; R = L.shape[-1]; X = x[:, None].expand(n, k, P).clone()
    if a.all():
        return X
    lw = q.logw[0].expand(n, -1)
    if a.any():
        S = L[:, a] @ L[:, a].transpose(1, 2) + torch.diag_embed(psi[:, a]); C = torch.linalg.cholesky(S); r = x[:, None, a] - mu[:, a]                     # (n, C, |S|)
        z = torch.linalg.solve_triangular(C, r.permute(1, 2, 0), upper=False); lw = torch.log_softmax(lw - .5 * (z ** 2).sum(1).T - C.diagonal(dim1=1, dim2=2).log().sum(1), -1)
    c = torch.multinomial(lw.exp(), k, replacement=True, generator=g)                                                                                      # (n, k)
    V = torch.linalg.inv(torch.eye(R) + torch.einsum('cpk,cpl->ckl', L[:, a] / psi[:, a, None], L[:, a])); U = torch.linalg.cholesky(V); W = torch.einsum('ckl,cpl->ckp', V, L[:, a] / psi[:, a, None])
    f = torch.einsum('nkrp,nkp->nkr', W[c], x[:, None, a] - mu[c][..., a]) + torch.einsum('nkrs,nks->nkr', U[c], torch.randn(n, k, R, generator=g))
    X[..., l] = mu[c][..., l] + torch.einsum('nkpr,nkr->nkp', L[c][:, :, l], f) + psi[c][..., l].sqrt() * torch.randn(n, k, int(l.sum()), generator=g); return X


@torch.no_grad()
def excess(reader, q, w, n=2000, k=512, seed=5):
    """Excess loss and its bound on all patterns, on one common sample. The logarithm of a mean over k imagined rows is too small on
    average; half of the relative variance of the mean is added to it (second-order correction, as in patterns.py)."""
    x, y = sample(w, n, torch.Generator().manual_seed(seed)); g = torch.Generator().manual_seed(8); one = torch.ones(n, P); pats = torch.tensor(list(itertools.product((0., 1.), repeat=P))); r, b, se = [], [], []
    lx = predictive(w, x[None], one[None])[3][0] - predictive(q, x[None], one[None])[3][0]
    for m in pats:
        mm = m.expand(n, P); lw, mn, v, lz = predictive(w, x[None], mm[None]); t = mix_logpdf(lw[0], mn[0], v[0], y); s = []
        for i in torch.arange(n).split(250):
            X = draw(q, x[i], m, 1 if m.all() else k, g); l, mean, var = reader(X.reshape(-1, P)); j = X.shape[1]; e = mix_logpdf(l, mean, var, y[i][:, None].expand(len(i), j).reshape(-1)).reshape(len(i), j)
            c = torch.logsumexp(e, 1) - math.log(j); s.append(c + (torch.exp(e - c[:, None]) - 1).square().mean(1) / max(1, j - 1) / 2)
        s = torch.cat(s)
        r.append((t - s).mean().item()); se.append((t - s).std().item() / math.sqrt(n)); b.append((lx - (lz[0] - predictive(q, x[None], mm[None])[3][0])).mean().item())
    full = r[-1]; return pats.sum(1).tolist(), r, [full + t for t in b], dict(full=full, readings=lx.mean().item(), J=full + lx.mean().item(), se=max(se))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--steps', type=int, default=6000); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--out', default=None); ap.add_argument('--samples', type=int, default=512); ap.add_argument('--save', default=''); a = ap.parse_args()
    torch.set_num_threads(1); torch.manual_seed(a.seed); w = law(); R, D = Reader(seed=a.seed), Joint(seed=a.seed); o1, o2 = torch.optim.Adam(R.parameters(), lr=1e-3), torch.optim.Adam(D.parameters(), lr=1e-2)
    s1, s2 = (torch.optim.lr_scheduler.CosineAnnealingLR(o, a.steps, 1e-5) for o in (o1, o2)); B = 512
    for s in range(a.steps):
        x, y = sample(w, B); loss = -mix_logpdf(*R(x), y).mean(); o1.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(R.parameters(), 5.); o1.step(); s1.step()
        loss = -D(x, torch.ones(B, P))[3].mean(); o2.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(D.parameters(), 5.); o2.step(); s2.step()
    if a.save:
        torch.save(dict(reader=R.state_dict(), density=D.state_dict()), a.save)
    n, r, b, d = excess(R, D.worlds(), w, k=a.samples); by = lambda v: {int(k): round(sum(t for t, u in zip(v, n) if u == k) / sum(u == k for u in n), 4) for k in range(P + 1)}
    print('seed', a.seed, 'all sensors %.4f, readings %.4f, J %.4f' % (d['full'], d['readings'], d['J']), '| largest excess loss %.4f' % max(r), '| largest excess minus bound %.4f' % max(u - v for u, v in zip(r, b)), '\n by surviving sensors', by(r), '\n bound', by(b))
    if a.out:
        open(a.out, 'a').write(json.dumps(dict(seed=a.seed, steps=a.steps, samples=a.samples, alive=n, excess=[round(t, 6) for t in r], bound=[round(t, 6) for t in b], **d)) + '\n')


if __name__ == '__main__':
    main()
