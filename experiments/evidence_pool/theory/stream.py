"""Numerical check of the statement on streams (supplement): the price of not knowing which readings are false is paid once.

Rows t = 1..T arrive one after the other: readings z_t and, in calibration rows, the target y_t. F_t is the unknown set of false readings of row t, pi a prior on the histories F_1..F_T, Q_t a joint
density that is written before row t arrives, from anything that arrived before, and u the density of false readings. The mixture over all histories loses at most log 1 / pi(F_1..F_T) more than the one
who knows the history and uses the same densities, whatever the rows are. Nobody can lower this price for all histories: if the series shows its history afterwards, the mean excess losses c of any
law satisfy sum exp(-c) <= 1, with equality for the mixture; if not, their mean is at least the mutual information of history and series (kraft).

    python theory/stream.py                      random densities that change with the past: filter against the sum over all histories, and the bound for every history
    python theory/stream.py --windows 6          the written densities on development windows with failing sensors: price paid and price allowed, in nats per window
"""
import argparse, itertools, json, math, sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import silent
from joint import LOG2PI, SIZES


def mixture(e, start, fail, mend):
    """e (T, 2^P): log density of every row under every set of false readings. -> log density of all rows under the mixture over all histories"""
    T, M = e.shape; P = int(math.log2(M)); bad = 1 - silent.patterns(P).double(); A = torch.tensor([[1 - fail, mend], [fail, 1 - mend]], dtype=torch.float64); p = (bad * math.log(start) + (1 - bad) * math.log1p(-start)).sum(1).exp(); total = 0.
    for t in range(T):
        for j in range(P if t else 0):
            p = torch.einsum('ab,xbk->xak', A, p.reshape(2 ** (P - 1 - j), 2, 2 ** j)).reshape(M)
        l = p.clamp_min(1e-300).log() + e[t]; s = torch.logsumexp(l, 0); total += s.item(); p = (l - s).exp()
    return total


def prior(H, start, fail, mend):
    """log pi of a history H (T, P), 1 where a reading is false"""
    a, b = H[:-1], H[1:]; return float(np.where(H[0] > 0, math.log(start), math.log1p(-start)).sum() + np.where(a > 0, np.where(b > 0, math.log1p(-mend), math.log(mend)), np.where(b > 0, math.log(fail), math.log1p(-fail))).sum())


def evidence(w, z, y=None, there=None):
    """Log density of one row under all sets of false readings, z (P,), with the target if it is known; there: which readings exist. -> (2^P,)"""
    P = len(z); V = silent.patterns(P).double(); z = z.double()[None, None]; H = silent.Health(); there = torch.ones(P) if there is None else there; lost = int((there == 0).long() @ 2 ** torch.arange(P))
    w = w.to(torch.float64); d, ld, m, v = (x[0] for x in silent.every(w, z)); d, m = d[:, 0], m[:, 0]; n = V.sum(1); out = []
    for s, S in enumerate(SIZES):
        a = (w.logw[0] + w.ls[0, :, s])[:, None] - .5 * (d / S ** 2 + ld + n * (LOG2PI + 2 * math.log(S)))
        if y is not None:
            f = lambda var: -.5 * (LOG2PI + var.log() + (y - m) ** 2 / var); a = a + torch.logaddexp(torch.log1p(-w.eps[0])[:, None] + f(S * S * v), w.eps[0].log()[:, None] + f(S * S * v + w.tau[0][:, None]))
        out.append(torch.logsumexp(a, 0))
    for k in w.mosaics:
        a = k.logw[0][:, None] + k.each(z)[0, 0] @ V.T
        if y is not None:
            t = torch.logsumexp(k.ly[0] - .5 * (LOG2PI + k.vy[0].log() + (y - k.y[0][:, None]) ** 2 / k.vy[0]), -1); a = a + (k.Ay[0] @ t.exp()).clamp_min(1e-300).log()[:, None]
        out.append(torch.logsumexp(a, 0))
    return torch.logsumexp(torch.stack(out), 0)[torch.arange(2 ** P) | lost] + (1 - V) @ (H.false(z)[0, 0] * (there > 0))                   # a reading that does not exist has no influence


def random(seed, P=2, T=5):
    """Gaussian joint densities whose mean and covariance depend on the rows before"""
    rng = np.random.default_rng(seed); start, fail, mend = rng.uniform(.02, .4, 3); V = silent.patterns(P).numpy(); e, past = [], np.zeros(P + 1)
    for t in range(T):
        W = rng.normal(size=(P + 1, P + 2)); C = W @ W.T / 3 + .05 * np.eye(P + 1); m = np.tanh(past) * rng.normal(size=P + 1); x = rng.normal(size=P + 1) * rng.choice([1., 6.]); past = past + x; r = []
        for v in V:
            i = [*np.flatnonzero(v), P]; d = x[i] - m[i]; K = C[np.ix_(i, i)]; r.append(-.5 * (d @ np.linalg.solve(K, d) + np.linalg.slogdet(K)[1] + len(i) * LOG2PI) - np.sum((1 - v) * np.log(math.pi * 2 * (1 + x[:P] ** 2 / 4))))
        e.append(r)
    e = torch.tensor(np.array(e)); q = mixture(e, start, fail, mend); every = []; slack = np.inf
    for h in itertools.product(range(2 ** P), repeat=T):
        l = sum(e[t, f].item() for t, f in enumerate(h)); p = prior(np.array([[f >> j & 1 for j in range(P)] for f in h]), start, fail, mend); every.append(l + p); slack = min(slack, q - l - p)
    return abs(q - np.logaddexp.reduce(every)), slack


def kraft(seed, H=6, N=40):
    """H laws on a space of N points and any law q -> sum of exp(-KL(law || q)) for laws on disjoint sets, distance of this sum from one if q is their mixture, and for laws that overlap the mean price of q
    minus the mutual information"""
    rng = np.random.default_rng(seed); owner = rng.permutation(np.r_[np.arange(H), rng.integers(H, size=N - H)]); p = np.where(owner == np.arange(H)[:, None], rng.gamma(.5, size=N) + 1e-9, 0.); p /= p.sum(1, keepdims=True); pi = rng.dirichlet(np.ones(H)); q = rng.dirichlet(np.full(N, rng.choice([.3, 1, 10]))); q = .02 * q + .98 * pi @ p if seed % 2 else q
    kl = lambda a, b: np.where(a > 0, a * np.log(np.where(a > 0, a, 1) / np.maximum(b, 1e-300)), 0.).sum(-1); o = rng.dirichlet(np.full(N, .3), H); return np.exp(-kl(p, q)).sum(), abs(np.exp(-kl(p, pi @ p)).sum() - 1), pi @ kl(o, q) - pi @ kl(o, pi @ o)


@torch.no_grad()
def windows(count, part, parts, k=3):
    """price paid and allowed in development windows with k sensors that fail at a random instant of the window; the densities are written from the readings that stream.py trusts so far"""
    import faults, stream, third; from evaluate import load; from score_third import RUNS
    torch.set_num_threads(1); J = load(RUNS['writer'])[0].eval(); out = []; n = 48
    for a, net in enumerate(('usgs_ny', 'usgs_wa', 'dwd_p', 'aurn_pm25')):
        d = torch.load(f'dev_third_panels/{net}.pt', weights_only=False)
        for i in np.linspace(0, len(d['X']) - 1, count + 2).astype(int)[1:-1][part::parts]:
            X, Y = d['X'][i].astype(float), d['Y'][i].astype(float); when = np.r_[np.arange(n) * 2., np.arange(len(X) - n) * 2. + 1]; Z, true = faults.whole(X, when, n, k, third.seed('theory', a, int(i), k)); C = Z[:n]
            if Y[:n].std() < 1e-6:
                continue
            M = stream.forward(J, C, Y[:n]); e = []
            for t in range(stream.FIRST, n):
                b = stream.window(Z[:t + 1], Y[:t + 1], M[:t], t); e.append(evidence(J.write(b), b['qx'][0, 0], b['qy'][0, 0].double(), b['qnat'][0, 0]))
            if e:
                H = (~true[stream.FIRST:n]).astype(int); e = torch.stack(e); told = sum(e[t, int(H[t] @ 2 ** np.arange(H.shape[1]))].item() for t in range(len(e))); q = mixture(e, stream.START, stream.FAIL, stream.MEND); trust = e[:, 0].sum().item()
                out.append(dict(net=net, window=int(i), rows=len(e), paid=told - q, allowed=-prior(H, stream.START, stream.FAIL, stream.MEND), trusting=told - trust)); print(out[-1], flush=True)
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--seeds', type=int, default=200); ap.add_argument('--windows', type=int, default=0); ap.add_argument('--part', default='0/1'); ap.add_argument('--out', default=''); a = ap.parse_args()
    if a.windows:
        r = windows(a.windows, *map(int, a.part.split('/')))
    else:
        v = np.array([random(s) for s in range(a.seeds)]); r = dict(streams=a.seeds, histories=4 ** 5, difference=float(v[:, 0].max()), smallest_slack=float(v[:, 1].min())); k = np.array([kraft(s) for s in range(20 * a.seeds)]); r |= dict(laws=len(k), largest_sum=float(k[:, 0].max()), sum_of_mixtures_minus_one=float(k[:, 1].max()), smallest_price_above_information=float(k[:, 2].min())); print(r)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True); Path(a.out).write_text(json.dumps(r, indent=1))
