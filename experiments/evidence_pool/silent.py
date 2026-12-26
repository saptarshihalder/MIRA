"""Silent failures: answers without being told which sensors have failed.

A sensor can fail without notice: it freezes, drifts or reports noise, and its false readings arrive like true ones. With P sensors there are 2^P possible
sets F of failed sensors. The written density Q gives every one of them its probability, by Bayes' rule and without any training for it:

    w(F | z) ~ pi(F) Q(z_S) u(z_F),    S = the sensors outside F,

where z are the readings as they arrive, pi(F) is the chance of the failures and u is a broad density of false readings. The answer is the mean of the
answers under all sets F with these weights. Over time the set of failed sensors is a Markov chain: a sensor fails with chance `fail` from one report to
the next and recovers with chance `mend`. The sum over all 2^P states of health is exact at every report, because the chain has one factor per sensor.

every          exact conditioning on all 2^P sets at once; evidence_all: log Q(z_S) for all of them
Health         the choices (chances, density of false readings) and the exact filter over the sets
answer, fill, read: the writer's answer, complete rows drawn from the density given the report, and the readers' answers to them
"""
import math
from dataclasses import dataclass
import torch
from complete import spread
from joint import LOG2PI, SIZES, escape, factored, predictive
from mosaic import snap, step


def patterns(P):
    """Working sensors of every set of failed sensors, (2^P, P); bit j of the row number says that sensor j has failed."""
    return 1. - (torch.arange(2 ** P)[:, None] >> torch.arange(P) & 1).float()


def every(w, z, target=True):
    """Exact conditioning on all 2^P sets of working sensors at once, in the order of patterns(). z (B, Q, P) -> for every world the squared Mahalanobis distance (B, C, Q, 2^P)
    and the log determinant (B, C, 2^P) of the readings and the mean (B, C, Q, 2^P) and variance (B, C, 2^P) of the target given them. The sensors are added one after the other:
    one rank-one update of the posterior of the shared factors per set, instead of one factorization per set and report."""
    B, Q, P = z.shape; out, a = [], 0
    for c, R in w.ranks or ((w.L.shape[1], w.L.shape[3]),):
        i = slice(a, a + c); a += c; mu, psi, L, y = w.mu[:, i], w.psi[:, i], w.L[:, i, :, :R], w.Ly[:, i, :R]
        K = torch.eye(R, dtype=z.dtype, device=z.device).expand(B, c, 1, R, R); f = z.new_zeros(B, c, Q, 1, R); d = z.new_zeros(B, c, Q, 1); ld = z.new_zeros(B, c, 1); m = w.muy[:, i, None, None].expand(B, c, Q, 1); v = (w.psiy[:, i] + (y * y).sum(-1))[..., None]
        for p in range(P):
            l = L[:, :, p]; k = (K @ l[:, :, None, :, None])[..., 0]; s = psi[:, :, p, None] + (k * l[:, :, None]).sum(-1); e = (z[:, None, :, p] - mu[:, :, None, p])[..., None] - (f @ l[:, :, None, :, None])[..., 0]      # k (B, c, M, R), s (B, c, M), e (B, c, Q, M): surprise of the reading of sensor p
            g = k / s[..., None]; d = torch.cat((d + e * e / s[:, :, None], d), -1); ld = torch.cat((ld + s.log(), ld), -1)
            if target:
                t = (k * y[:, :, None]).sum(-1); m = torch.cat((m + e * (t / s)[:, :, None], m), -1); v = torch.cat((v - t * t / s, v), -1)
            if p < P - 1:
                K = torch.cat((K - g[..., :, None] * k[..., None, :], K), 2); f = torch.cat((f + e[..., None] * g[:, :, None], f), 3)
        out.append((d, ld, m, v))
    return tuple(torch.cat(t, 1) for t in zip(*out))


def evidence_all(w, z, V=None):
    """log Q(z_S) for every row S of V, by default for all sets: z (B, Q, P), V (M, P) or (B, M, P) -> (B, Q, M). Readings outside S have no influence."""
    B, Q, P = z.shape; full = V is None; V = patterns(P) if full else V; M = V.shape[-2]; V = V.expand(B, M, P)[:, None]; H = V.transpose(-1, -2); size = V.sum(-1)[:, :, None]; out = []; a = 0
    if full:
        d, ld, *_ = every(w, z, target=False); parts = [(slice(None), d, ld)]
    else:
        parts = []
        for c, R in w.ranks or ((w.L.shape[1], w.L.shape[3]),):
            i = slice(a, a + c); a += c; mu, psi, L = w.mu[:, i], w.psi[:, i], w.L[:, i, :, :R]; ip = 1 / psi; A = (V @ (L[..., :, None] * L[..., None, :] * ip[..., None, None]).reshape(B, c, P, R * R)).reshape(B, c, M, R, R) + torch.eye(R)
            U = torch.linalg.cholesky(A); T = torch.linalg.solve_triangular(U, (L * ip[..., None]).transpose(-1, -2)[:, :, None] * V[:, :, :, None], upper=False)                                   # (B, c, M, R, P)
            r = z[:, None] - mu[:, :, None]; parts.append((i, (r * r * ip[:, :, None]) @ H - ((T @ r.transpose(-1, -2)[:, :, None]) ** 2).sum(-2).transpose(-1, -2), 2 * U.diagonal(dim1=-2, dim2=-1).log().sum(-1) + (psi.log()[:, :, None] @ H)[:, :, 0]))
    for i, d, ld in parts:
        for s, S in enumerate(SIZES if w.ls is not None else (1.,)):
            g = w.logw[:, i] + (w.ls[:, i, s] if w.ls is not None else 0); out.append(torch.logsumexp(g[:, :, None, None] - .5 * (d / S ** 2 + ld[:, :, None] + size * (LOG2PI + 2 * math.log(S))), 1))
    for m in w.mosaics:
        out.append(torch.logsumexp(m.logw[:, None, :, None] + m.each(z) @ H, 2))
    return torch.logsumexp(torch.stack(out), 0)


@dataclass
class Health:
    """start: chance that a sensor is out of order at the first report; fail, mend: chances of a failure and of a recovery from one report to the next;
    width: scale of the Cauchy density of false readings, in calibration standard deviations of the sensor."""
    start: float = .05
    fail: float = .01
    mend: float = .1
    width: float = 2.

    def false(self, z):
        """Log density of a false reading, (B, Q, P)."""
        return -math.log(math.pi * self.width) - torch.log1p((z / self.width) ** 2)

    def evidence(self, w, z, there, V=None):
        """Log density of a report under every set of failed sensors, (B, Q, 2^P). there (B, Q, P): 1 where a reading has arrived."""
        c = 2. ** torch.arange(z.shape[-1]); e = evidence_all(w, z, V); V = patterns(z.shape[-1]) if V is None else V
        i = ((1 - V) @ c).long() if there.all() else ((1 - there[:, :, None] * V) @ c).long()                                      # a missing reading has no evidence, whether its sensor works or not
        return (e if i.dim() == 1 else e.gather(-1, i)) + (self.false(z) * there) @ (1 - V).T

    def filter(self, e, memory=True):
        """Log posterior weight of every set at every report given all reports up to it, (B, Q, 2^P); e: evidence(), reports in the order of time.
        Without memory every report is judged alone, with the chance `start` of a failure."""
        B, Q, M = e.shape; P = int(math.log2(M)); e = e.double(); f = 1 - patterns(P).to(e); p0 = (f * math.log(self.start) + (1 - f) * math.log1p(-self.start)).sum(1)
        if not memory:
            return torch.log_softmax(e + p0, -1).to(torch.float32)
        A = torch.tensor([[1 - self.fail, self.mend], [self.fail, 1 - self.mend]], dtype=e.dtype); p = p0.exp().expand(B, M); out = []
        for t in range(Q):
            if t:
                for j in range(P):                                             # one factor per sensor: P 2^P operations instead of 4^P
                    p = torch.einsum('ab,xbk->xak', A, p.reshape(B * 2 ** (P - 1 - j), 2, 2 ** j)).reshape(B, M)
            l = torch.log_softmax(e[:, t] + p.clamp_min(1e-300).log(), -1); out.append(l); p = l.exp()
        return torch.stack(out, 1).to(torch.float32)


def best(lw, V, k=16):
    """The k most probable sets of every report: log weights (B, Q, k), normalized, and working sensors (B, Q, k, P)."""
    l, i = lw.topk(min(k, lw.shape[-1]), -1); return l - torch.logsumexp(l, -1, keepdim=True), V[i]


def answer(w, z, there, lk, mk, keep=256):
    """The writer's answer: the mean of its answers under the sets of best(); the `keep` heaviest components are returned."""
    B, Q, K, P = mk.shape; q = (mk * there[:, :, None]).reshape(B, Q * K, P); x = z[:, :, None].expand(B, Q, K, P).reshape(B, Q * K, P)
    l, m, v = (t.reshape(B, Q, K, -1) for t in predictive(w, x, q)[:3]); l, m, v = (t.reshape(B, Q, -1) for t in (l + lk[..., None], m, v))
    l, i = l.topk(min(keep, l.shape[-1]), -1); return escape(l - torch.logsumexp(l, -1, keepdim=True), m.gather(-1, i), v.gather(-1, i))


def fill(w, z, there, lk, mk, m, g):
    """m complete rows for every report, (B, Q, m, P). A set of failed sensors, a world and the readings of the failed sensors are drawn from their joint law
    given the report. As in complete.fill, sets and worlds are spread evenly over the predicted target. Also returns which readings were kept."""
    B, Q, K, P = mk.shape; q = (mk * there[:, :, None]).reshape(B, Q * K, P); x = z[:, :, None].expand(B, Q, K, P).reshape(B, Q * K, P); n = q.sum(-1, keepdim=True); d, ld, my, _ = factored(w, x, q); C = d.shape[-1]; R = w.L.shape[-1]
    a = torch.cat([(w.logw + w.ls[..., i])[:, None] - .5 * (d / s ** 2 + ld + n * (LOG2PI + 2 * math.log(s))) for i, s in enumerate(SIZES)], -1); G = a.shape[-1]
    a = torch.cat([a] + [t.logw[:, None] + t.evidence(x, q) for t in w.mosaics], -1); D = a.shape[-1]; my = torch.cat([my] * (G // C) + [t.mean()[:, None].expand(B, Q * K, -1) for t in w.mosaics], -1)
    a = (torch.log_softmax(a, -1).reshape(B, Q, K, D) + lk[..., None]).reshape(B, Q, K * D); j = spread(a, my.reshape(B, Q, K * D), m, g); k, j = j // D, j % D
    own = (mk * there[:, :, None]).gather(2, k[..., None].expand(B, Q, m, P)).double()
    i = j.clamp_max(G - 1); c, s = i % C, torch.tensor(SIZES)[i // C][..., None].double(); b = torch.arange(B)[:, None, None]; mu, psi, L = w.mu[b, c].double(), w.psi[b, c].double(), w.L[b, c].double(); y = z[:, :, None].double()
    A = torch.eye(R, dtype=torch.float64) + torch.einsum('bqmpr,bqmpt,bqmp->bqmrt', L, L, own / psi); h = torch.einsum('bqmpr,bqmp->bqmr', L, own * (y - mu) / (s * psi))
    U = torch.linalg.cholesky(A); rn = lambda *k: torch.randn(*k, generator=g).double()
    f = torch.cholesky_solve(h[..., None], U)[..., 0] + torch.linalg.solve_triangular(U.transpose(-1, -2), rn(B, Q, m, R, 1), upper=True)[..., 0]
    o = mu + s * ((L @ f[..., None])[..., 0] + psi.sqrt() * rn(B, Q, m, P)); e = j - G
    for t in w.mosaics:                                                        # the samples that fell into a mosaic state
        n = t.logw.shape[1]; o = torch.where(((e >= 0) & (e < n))[..., None], t.draw(e.clamp(0, n - 1).reshape(B, Q * m), g).reshape(B, Q, m, P).double(), o); e = e - n
    return torch.where(own > 0, y, o).to(z.dtype), own.to(z.dtype)


@torch.no_grad()
def read(plain, b, X, own=None):
    """Mean of the readers' answers to m rows per report, X (B, Q, m, P). own: the readers are told which readings are real (free answers under every set)."""
    B, Q, m, P = X.shape; x = X.reshape(B, Q * m, P); q = torch.ones_like(x) if own is None else own.reshape(B, Q * m, P); x = snap(x, b, step(b['sx'], b['sm'])) if own is None else x; o = [[], [], []]
    for net in plain:
        l, mean, var = net(b, x * q, q); k = net.M; l, mean, var = (t.reshape(B, Q, m, -1) for t in (l, mean, var)); l = l - math.log(m * len(plain))      # the repeated calibration targets are the same in every row
        for r, t in zip(o, (torch.cat((l[..., :k].reshape(B, Q, -1), torch.logsumexp(l[..., k:], 2)), -1), *(torch.cat((t[..., :k].reshape(B, Q, -1), t[:, :, 0, k:]), -1) for t in (mean, var)))):
            r.append(t)
    return tuple(torch.cat(t, -1) for t in o)
