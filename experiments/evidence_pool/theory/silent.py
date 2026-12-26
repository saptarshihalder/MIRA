"""The theorem on silent failures checked on the law of patterns.py (eight sensors, three regimes, every conditional known).

A set F of failed sensors is drawn, their readings are replaced by false ones, and nobody is told. The answer that is not told weighs all 256 sets,

    q(y | z) = sum over F of w_F(z) Q(y | z_S),   w_F(z) ~ pi(F) u(z_F) Q(z_S),   S = the sensors outside F,

and the best possible answer that is not told, p(y | z), is the same sum with the true law. Checked are, for a density Q at several stages of its training,
    (1) E log p(y | z) / q(y | z) <= J + D,  where J is the joint excess loss of Q, and D = KL(pi* | pi) + E KL(v | u) compares the true chances pi* and the true law v of the
        false readings with the assumed ones (D = 0 in the first setting);
    (2) for every single report, - log q(y | z) <= - log Q(y | x_S) + log 1 / w_F(z);
    (3) the advantage of being told, E log p(y | x_S) / p(y | z), is at most the missing information about the failed sensors, H(F | z).
Settings: `assumed`  every sensor fails with chance .15 and then reports a value drawn from the assumed density, a Cauchy density of width 2;
          `other`    the chance is .3, and the false readings are normal with mean 1 + the mean of the true readings and standard deviation .5.

    python theory/silent.py --seed 0 --out results/theory/silent.jsonl
"""
import argparse, json, math, sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
from joint import mix_logpdf, predictive
from patterns import Joint, P, law, sample
from silent import evidence_all, patterns

CHANCE, WIDTH, OTHER = .15, 2., .3


def chances(rho, V):
    k = P - V.sum(1); return k * math.log(rho) + (P - k) * math.log1p(-rho)


def assumed(z, V):
    """Log density of the false readings of every set, (n, 2^P)."""
    return (-math.log(math.pi * WIDTH) - torch.log1p((z / WIDTH) ** 2)) @ (1 - V).T


def other(z, V):
    m = 1 + (z @ V.T) / V.sum(1).clamp_min(1); F = 1 - V; n = F.sum(1); s = (z ** 2) @ F.T - 2 * m * (z @ F.T) + n * m ** 2; return -.5 * s / .25 - n * (math.log(.5) + .5 * math.log(2 * math.pi))


def answers(w, z, y, V):
    """log density of the target at y under every set, (n, 2^P)."""
    return torch.stack([mix_logpdf(*(t[0] for t in predictive(w, z[None], m.expand(len(z), P)[None])[:3]), y) for m in V], 1)


@torch.no_grad()
def check(q, w, n, seed):
    V = patterns(P).double(); q, w = q.to(torch.float64), w.to(torch.float64); g = torch.Generator().manual_seed(seed); x, y = (t.double() for t in sample(law(), n, g)); one = torch.ones(1, n, P).double(); se = lambda t: (t.mean().item(), t.std().item() / math.sqrt(n))
    full = [predictive(u, x[None], one) for u in (w, q)]; J = se(mix_logpdf(*(t[0] for t in full[0][:3]), y) + full[0][3][0] - mix_logpdf(*(t[0] for t in full[1][:3]), y) - full[1][3][0]); R = {}
    for name, rho, v in (('assumed', CHANCE, assumed), ('other', OTHER, other)):
        F = (torch.rand(n, P, generator=g) < rho).double(); i = (F @ 2. ** torch.arange(P).double()).long(); S = 1 - F
        if name == 'assumed':
            new = WIDTH * torch.tan(math.pi * (torch.rand(n, P, generator=g).double() - .5))
        else:
            new = 1 + (x * S).sum(1, keepdim=True) / S.sum(1, keepdim=True).clamp_min(1) + .5 * torch.randn(n, P, generator=g).double()
        z = torch.where(F > 0, new, x); at = lambda t: t.gather(1, i[:, None])[:, 0]; a, b = chances(rho, V) + v(z, V), chances(CHANCE, V) + assumed(z, V); D = se(at(a) - at(b))
        lt, lq = (torch.log_softmax(e + evidence_all(u, z[None])[0], 1) for e, u in ((a, w), (b, q))); at_t, at_q = answers(w, z, y, V), answers(q, z, y, V); best, mine = torch.logsumexp(lt + at_t, 1), torch.logsumexp(lq + at_q, 1)
        R[name] = dict(excess=se(best - mine), D=D, told=se(at(at_t) - at(at_q)), advantage=se(at(at_t) - best), missing=se(-at(lt)), price=se(-at(lq)), violation=(at(at_q) + at(lq) - mine).max().item(), failed=F.sum(1).mean().item())
    return dict(J=J, **R)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--steps', type=int, default=4000); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--n', type=int, default=8000); ap.add_argument('--out', default=None); a = ap.parse_args(); torch.set_num_threads(1); torch.manual_seed(a.seed)
    w = law(); net = Joint(seed=a.seed); opt = torch.optim.Adam(net.parameters(), lr=1e-2); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps, 1e-5); marks = [int(a.steps * t) for t in (0, .005, .015, .05, .15, .5, 1.)]
    for s in range(a.steps + 1):
        if s in marks:
            r = check(net.worlds(), w, a.n, 5); print('seed', a.seed, 'step', s, 'J %.4f' % r['J'][0], *(f"| {k}: excess {v['excess'][0]:.4f} <= {r['J'][0] + v['D'][0]:.4f}, told {v['told'][0]:.4f}, advantage of being told {v['advantage'][0]:.4f} <= {v['missing'][0]:.4f}, price {v['price'][0]:.3f}, largest violation {v['violation']:.1e}" for k, v in r.items() if k != 'J'), flush=True)
            if a.out:
                open(a.out, 'a').write(json.dumps(dict(seed=a.seed, step=s, n=a.n, **r)) + '\n')
        if s < a.steps:
            x, y = sample(w, 512); l, m, v, lz = net(x, torch.ones(512, P)); loss = -(mix_logpdf(l, m, v, y) + lz).mean(); opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 5.); opt.step(); sch.step()


if __name__ == '__main__':
    main()
