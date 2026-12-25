"""The theorem on imagined readings checked on the law of patterns.py (eight sensors, three regimes, every conditional known).

Two networks see complete rows only, never a failure: a reader r(y | x), the multilayer perceptron of patterns.py without its mask input,
and a density Q(x) of the readings with 8 worlds. Every other pattern S is answered by imagining the lost readings,
q_S(y | x_S) = E r(y | x_S, u) with u ~ Q(u | x_S), computed with 256
rows from every world of Q, weighted by the weights of the worlds, and with 4,096 rows from every world where the mean is uncertain. A
trial with 64 rows from every world decides which of the two is needed, and the answer is computed with new rows. For all 256 patterns
the excess loss is compared with its bound, R_S <= R_full(r) + F_S, where F_S is the excess loss of Q when it predicts the lost readings
from the surviving ones. As a control, the mean of q_S / p over the samples is computed, which must be one.

The first version kept the answer of an early stage when its own relative variance was small. A mean that is too large by chance has a
small relative variance, so such answers were too large on average, and the excess losses were too small by about 0.01 nats (runs of 25
December 2026, 19:56; found because some estimates were clearly negative).

    python theory/imagined.py --seed 0 --out results/theory/imagined.jsonl
"""
import argparse, dataclasses, itertools, json, math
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
    """k samples of all readings from every world of the density q, given the surviving readings x (n, P) with one common mask m (P,):
    samples (n, C, k, P) and the logarithms of the weights of the worlds (n, C)."""
    n = len(x); a, l = m > 0, m == 0; mu, L, psi = q.mu[0], q.L[0], q.psi[0]; C, R = len(mu), L.shape[-1]; X = x[:, None, None].expand(n, C, k, P).clone(); lw = q.logw[0].expand(n, -1)
    if a.any():
        T = torch.linalg.cholesky(L[:, a] @ L[:, a].transpose(1, 2) + torch.diag_embed(psi[:, a])); r = x[:, None, a] - mu[:, a]                               # (n, C, |S|)
        z = torch.linalg.solve_triangular(T, r.permute(1, 2, 0), upper=False); lw = torch.log_softmax(lw - .5 * (z ** 2).sum(1).T - T.diagonal(dim1=1, dim2=2).log().sum(1), -1)
    if a.all():
        return X, lw
    V = torch.linalg.inv(torch.eye(R, device=x.device) + torch.einsum('cpk,cpl->ckl', L[:, a] / psi[:, a, None], L[:, a])); U = torch.linalg.cholesky(V); W = torch.einsum('ckl,cpl->ckp', V, L[:, a] / psi[:, a, None])
    f = torch.einsum('crp,ncp->ncr', W, x[:, None, a] - mu[:, a])[:, :, None] + torch.einsum('crs,ncks->nckr', U, torch.randn(n, C, k, R, generator=g, device=x.device))
    X[..., l] = mu[:, None, l] + torch.einsum('cpr,nckr->nckp', L[:, l], f) + psi[:, None, l].sqrt() * torch.randn(n, C, k, int(l.sum()), generator=g, device=x.device); return X, lw


def answer(reader, q, x, y, m, k, g):
    """Logarithm of the mean answer at y over k imagined rows from every world, and the relative variance of this mean. The logarithm of a
    mean is too small on average; half of the relative variance is added to it (second-order correction, as in patterns.py)."""
    X, lw = draw(q, x, m, k, g); n, C = lw.shape; l, mean, var = reader(X.reshape(-1, P)); e = mix_logpdf(l, mean, var, y[:, None, None].expand(n, C, k).reshape(-1)).reshape(n, C, k)
    a = torch.logsumexp(e, 2) - math.log(k); s = torch.logsumexp(lw + a, 1); v = (torch.exp(2 * (lw + a - s[:, None])) * (torch.exp(e - a[:, :, None]) - 1).square().mean(2)).sum(1) / (k - 1); return s + v / 2, v


@torch.no_grad()
def excess(reader, q, w, n=2000, rows=(64, 256, 4096), seed=5, device='cpu', chunk=64000, only=None):
    """Excess loss and its bound on all patterns (or the listed ones), on one common sample. rows: rows from every world in the trial, for a
    usual query and for an uncertain one. A query is uncertain if the trial predicts a relative variance above 0.01 for the usual number of
    rows, or if its answer differs by more than 0.5 nats from the truth. The answer never uses the rows of the trial."""
    move = lambda t: dataclasses.replace(t, **{f.name: getattr(t, f.name).to(device) for f in dataclasses.fields(t) if torch.is_tensor(getattr(t, f.name))}); x, y = (t.to(device) for t in sample(w, n, torch.Generator().manual_seed(seed))); w, q, reader = move(w), move(q), reader.to(device); g = torch.Generator(device=device).manual_seed(8); one = torch.ones(n, P, device=device); pats = torch.tensor(list(itertools.product((0., 1.), repeat=P)), device=device); r, b, se, gap, again = [], [], [], [], [0, 0]; pats = pats if only is None else pats[only]
    lx = predictive(w, x[None], one[None])[3][0] - predictive(q, x[None], one[None])[3][0]; T = []
    for m in pats:
        mm = m.expand(n, P); lw, mn, v, lz = predictive(w, x[None], mm[None]); t = mix_logpdf(lw[0], mn[0], v[0], y)
        if m.all():
            s = mix_logpdf(*reader(x), y)
        else:
            run = lambda i, k: tuple(torch.cat(o) for o in zip(*[answer(reader, q, x[c], y[c], m, k, g) for c in i.split(max(1, chunk // (8 * k)))]))
            a, v = run(torch.arange(n, device=device), rows[0]); hard = (v * rows[0] / rows[1] > .01) | ((t - a).abs() > .5); again[0] += int(hard.sum()); s = torch.zeros(n, device=device)
            for i, k in ((~hard, rows[1]), (hard, rows[2])):                   # new rows: the trial only says how many are needed
                i = i.nonzero()[:, 0]
                if len(i):
                    s[i], v = run(i, k); again[1] += int((v > .01).sum())
        T.append(t - s); b.append(lx - (lz[0] - predictive(q, x[None], mm[None])[3][0]))
    full = T[-1]; r = [t.mean().item() for t in T]; ratio = [torch.exp(-t) for t in T]; gap = [t - full - u for t, u in zip(T, b)]                                                              # excess loss minus bound, query by query
    return pats.sum(1).tolist(), r, [r[-1] + t.mean().item() for t in b], dict(full=r[-1], readings=lx.mean().item(), J=r[-1] + lx.mean().item(), se=max(t.std().item() for t in T) / math.sqrt(n), ses=[round(t.std().item() / math.sqrt(n), 6) for t in T], gap_se=[round(t.std().item() / math.sqrt(n), 6) for t in gap], norm=[round(t.mean().item(), 6) for t in ratio], norm_se=[round(t.std().item() / math.sqrt(n), 6) for t in ratio], again=[round(c / (n * max(1, len(pats) - 1)), 6) for c in again])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--steps', type=int, default=6000); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--out', default=None); ap.add_argument('--rows', default='64,256,4096', help='imagined rows from each of the 8 worlds: trial, usual query, uncertain query'); ap.add_argument('--queries', type=int, default=2000); ap.add_argument('--device', default='cpu', help='for the test; the training stays on the processor'); ap.add_argument('--save', default=''); ap.add_argument('--load', default='', help='networks saved by --save, instead of training'); a = ap.parse_args()
    torch.set_num_threads(1); torch.manual_seed(a.seed); w = law(); R, D = Reader(seed=a.seed), Joint(seed=a.seed); o1, o2 = torch.optim.Adam(R.parameters(), lr=1e-3), torch.optim.Adam(D.parameters(), lr=1e-2)
    s1, s2 = (torch.optim.lr_scheduler.CosineAnnealingLR(o, a.steps, 1e-5) for o in (o1, o2)); B = 512
    if a.load:
        z = torch.load(a.load); R.load_state_dict(z['reader']); D.load_state_dict(z['density'])
    for s in range(0 if a.load else a.steps):
        x, y = sample(w, B); loss = -mix_logpdf(*R(x), y).mean(); o1.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(R.parameters(), 5.); o1.step(); s1.step()
        loss = -D(x, torch.ones(B, P))[3].mean(); o2.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(D.parameters(), 5.); o2.step(); s2.step()
    if a.save:
        torch.save(dict(reader=R.state_dict(), density=D.state_dict()), a.save)
    n, r, b, d = excess(R, D.worlds(), w, n=a.queries, rows=[int(k) for k in a.rows.split(',')], device=a.device, chunk=64000 if a.device == 'cpu' else 2000000); by = lambda v: {int(k): round(sum(t for t, u in zip(v, n) if u == k) / sum(u == k for u in n), 4) for k in range(P + 1)}
    print('seed', a.seed, 'all sensors %.4f, readings %.4f, J %.4f' % (d['full'], d['readings'], d['J']), '| largest excess loss %.4f' % max(r), '| largest excess minus bound %.4f' % max(u - v for u, v in zip(r, b)), '| in standard errors %.2f' % max((u - v) / max(e, 1e-9) for u, v, e in zip(r, b, d['gap_se'])), '| uncertain in the trial and at the end', d['again'], '| mean of q / p: %.4f to %.4f, average %.5f' % (min(d['norm']), max(d['norm']), sum(d['norm']) / len(d['norm'])), '| lowest excess %.4f' % min(r), '\n by surviving sensors', by(r), '\n bound', by(b))
    if a.out:
        open(a.out, 'a').write(json.dumps(dict(seed=a.seed, steps=a.steps, rows=[8 * int(k) for k in a.rows.split(',')], queries=a.queries, alive=n, excess=[round(t, 6) for t in r], bound=[round(t, 6) for t in b], **d)) + '\n')


if __name__ == '__main__':
    main()
