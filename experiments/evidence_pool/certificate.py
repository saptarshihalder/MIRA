"""Certified intervals: they cover the target although sensors fail for any reason or report false readings, whatever these readings are (Theorem 6).

Let D be the n calibration rows of a window and s_S^D(x_S, y) the strangeness of a target y given the readings of the sensors in S under the density that is written from
D. For a family of sets of sensors every calibration row i has one threshold, the largest strangeness of its own target under any set of the family when the density is
written without this row:

    t_i = max over S of s_S^(D without i)(x_i,S, y_i),
    C_S(x_S) = {y : fewer than (1 - alpha)(n + 1) of the n densities written without a row i find y stranger than t_i}.

If the calibration rows and a new row are exchangeable, the target of the new row lies in C_S(x_S) for all sets S of the family at once with probability at least
1 - 2 alpha. Hence
  announced failures   C_S for the set S that has survived covers the target whatever caused the failures, even if they depend on all readings and on the target;
  silent failures      the union of C_S over all sets S of P - k sensors covers the target if at most k readings are false, whatever they are.

The strangeness is minus the logarithm of the two-sided tail probability of y. For silent failures it is at least `FIT` times minus the logarithm of the tail probability of
log Q(x_S): a set whose readings do not fit together under the density then leaves the union. An empty union is an alarm: more than k readings are false, or the
conditions have changed.
"""
import math
import numpy as np
import torch
import data
from complete import fill
from joint import ESCAPE, LOG2PI, SIZES
from silent import every, evidence_all, patterns

FIT = .5


def answers(w, z, V=None):
    """The written density conditioned on every set of sensors in V, (M, P) or (B, M, P), at once, by default on all 2^P sets: z (B, Q, P) -> parts of a mixture for the target, each (log weight
    (B, Q, M, C), mean (B, Q, M, C), variance (B, 1, M, C)) up to dimensions of size one, and log Q(z_S) (B, Q, M)."""
    B, Q, P = z.shape; full = V is None; V = patterns(P) if full else V; M = V.shape[-2]; V = V.expand(B, M, P)[:, None]; H = V.transpose(-1, -2); size = V.sum(-1)[:, :, None]; a = 0
    if full:
        D = [every(w, z)]
    else:
        D = []
        for c, R in w.ranks or ((w.L.shape[1], w.L.shape[3]),):
            i = slice(a, a + c); a += c; mu, psi, L, Ly = w.mu[:, i], w.psi[:, i], w.L[:, i, :, :R], w.Ly[:, i, :R]; ip = 1 / psi; Li = L * ip[..., None]
            A = (V @ (L[..., :, None] * Li[..., None, :]).reshape(B, c, P, R * R)).reshape(B, c, M, R, R) + torch.eye(R); U = torch.linalg.cholesky(A); ld = 2 * U.diagonal(dim1=-2, dim2=-1).log().sum(-1) + (psi.log()[:, :, None] @ H)[:, :, 0]
            k = torch.cholesky_solve(Ly[:, :, None, :, None].expand(B, c, M, R, 1), U)[..., 0]; r = z[:, None] - mu[:, :, None]; T = torch.linalg.solve_triangular(U, Li.transpose(-1, -2)[:, :, None] * V[:, :, :, None], upper=False)
            D.append(((r * r * ip[:, :, None]) @ H - ((T @ r.transpose(-1, -2)[:, :, None]) ** 2).sum(-2).transpose(-1, -2), ld, w.muy[:, i, None, None] + r @ ((k @ Li.transpose(-1, -2)) * V).transpose(-1, -2), w.psiy[:, i, None] + (Ly[:, :, None] * k).sum(-1)))
    d, ld, mean, var = (torch.cat(t, 1) for t in zip(*D)); out = []
    for s, S in enumerate(SIZES if w.ls is not None else (1.,)):
        h = (w.logw + (w.ls[..., s] if w.ls is not None else 0))[:, :, None, None] - .5 * (d / S ** 2 + ld[:, :, None] + size * (LOG2PI + 2 * math.log(S)))
        out += [(h + torch.log1p(-w.eps)[:, :, None, None], S * S * var), (h + w.eps.log()[:, :, None, None], S * S * var + w.tau[..., None])]
    l = torch.stack([t[0] for t in out], -1).permute(0, 2, 3, 1, 4).flatten(3); v = torch.stack([t[1] for t in out], -1).permute(0, 2, 1, 3).flatten(2)[:, None]; m = mean.permute(0, 2, 3, 1)[..., None].expand(*l.shape[:3], -1, len(out)).flatten(3); parts, lz = [(l, m, v)], [torch.logsumexp(l, -1)]
    for t in w.mosaics:
        e = (t.each(z) @ H).transpose(-1, -2) + t.logw[:, None, None]; s = torch.logsumexp(e, -1); q = torch.softmax(e, -1) @ t.Ay[:, None]; n, K = t.ly.shape[1:]; lz.append(s)                                               # e (B, Q, M, n)
        parts.append((((s[..., None] + q.clamp_min(1e-30).log())[..., None] + t.ly[:, None, None]).flatten(3), t.y[:, None, None, :, None].expand(B, 1, 1, n, K).flatten(3), t.vy[:, None, None].flatten(3)))
    lz = torch.logsumexp(torch.stack(lz), 0); keep = math.log1p(-sum(a for a, _ in ESCAPE)); parts = [(l - lz[..., None] + keep, m, v) for l, m, v in parts]
    return parts + [tuple(torch.tensor(x)[None, None, None] for x in ([math.log(a) for a, _ in ESCAPE], [0.] * len(ESCAPE), [b * b for _, b in ESCAPE]))], lz


def tail(parts, y):
    """Two-sided tail probability of y under the mixtures; y (B, Q) -> (B, Q, M)."""
    up = lo = 0.
    for l, m, v in parts:
        z = (y[:, :, None, None] - m) / (2 * v).sqrt(); p = l.exp(); c = p * (.5 * torch.erfc(z.abs())); a = z > 0; up = up + torch.where(a, c, p - c).sum(-1); lo = lo + torch.where(a, p - c, c).sum(-1)
    return (2 * torch.minimum(lo, up)).clamp(1e-12, 1)


def heaviest(parts, k=96):
    """The k heaviest components, normalized, and the broad share, which is the same for every set."""
    *use, broad = parts; B, Q, M, _ = use[0][0].shape; f = lambda i: torch.cat([t[i].expand(B, Q, M, t[i].shape[-1]) for t in use], -1); l, i = f(0).topk(k, -1); l = l - torch.logsumexp(l, -1, keepdim=True) + math.log1p(-sum(a for a, _ in ESCAPE))
    return [tuple(torch.cat((x, y.expand(B, Q, M, y.shape[-1])), -1) for x, y in zip((l, f(1).gather(-1, i), f(2).gather(-1, i)), broad))]


def ends(parts, t, steps=24):
    """Lower and upper point of every mixture beyond which the probability is t / 2 each; t broadcasts to (B, Q, M)."""
    full = max((x[0] for x in parts), key=lambda x: x.dim() and x.shape[2]).shape[:3]; l, m, v = (torch.cat([x[i].expand(*full, x[i].shape[-1]) for x in parts], -1) for i in range(3)); p = l.exp(); s = v.sqrt(); near = p > 1e-3
    a, c = torch.where(near, m - 9 * s, torch.inf).amin(-1), torch.where(near, m + 9 * s, -torch.inf).amax(-1); L, U, R, W = a.clone(), c.clone(), a.clone(), c.clone(); s = s * math.sqrt(2); h = t / 2
    for _ in range(steps):
        x = .5 * (L + U); f = (p * .5 * torch.erfc((m - x[..., None]) / s)).sum(-1) < h; L, U = torch.where(f, x, L), torch.where(f, U, x)
        x = .5 * (R + W); f = (p * .5 * torch.erfc((x[..., None] - m) / s)).sum(-1) < h; W, R = torch.where(f, x, W), torch.where(f, R, x)
    return L, W


def misfit(lz, law):
    """Minus the logarithm of the lower tail probability of log Q(x_S), whose mean and standard deviation under the density itself are `law`: (B, Q, M)."""
    return -torch.special.log_ndtr((lz - law[0][:, None]) / law[1][:, None])


class LeaveOneOut:
    """The n densities that are written from n complete calibration rows without one row each, X (n, P) and Y (n,) in the units of the data. Every density is standardized with
    its own n - 1 rows only."""
    def __init__(self, writer, X, Y):
        n = len(X); i = np.array([[*range(a), *range(a + 1, n), a] for a in range(n)]); d = data.standardize(X[i], Y[i], np.ones((n, n - 1, X.shape[1])), n - 1); A = X[i[:, :-1]]; self.n = n
        self.mean = A.mean(1); self.sd = np.maximum(A.std(1), 1e-4 * (1 + np.abs(self.mean))); self.yloc, self.yscale = (torch.as_tensor(d[k], dtype=torch.float32) for k in ('yloc', 'yscale')); b = data.attach_anchor(d)
        with torch.no_grad():
            self.w = writer.write(b)
        self.x, self.y = b['qx'], b['qy']                                        # every row under the density that was written without it: (n, 1, P), (n, 1)

    def readings(self, x):
        """Reports (Q, P) in the units of every density: (n, Q, P)."""
        return torch.as_tensor(np.clip((x[None] - self.mean[:, None]) / self.sd[:, None], -20, 20), dtype=torch.float32)

    def targets(self, y):
        return (torch.as_tensor(y, dtype=torch.float32)[None] - self.yloc[:, None]) / self.yscale[:, None]

    def strangeness(self, x, y, V=None, chunk=8):
        """Minus the logarithm of the two-sided tail probability of the targets y (n, Q) given the readings x (n, Q, P) for every set of V (M, P), by default all: (n, Q, M)."""
        return torch.cat([-tail(answers(self.w[slice(i, i + chunk)], x[i:i + chunk], V)[0], y[i:i + chunk]).log() for i in range(0, self.n, chunk)])

    def silent(self, V, g, m=64):
        """Thresholds t (n,) of the family V with the fit of the readings, and the law of log Q(X_S) for readings X drawn from every density."""
        q = torch.zeros(self.n, 1, V.shape[1]); e = evidence_all(self.w, fill(self.w, q, q, m, g, even=False)[:, 0], V); law = e.mean(1), e.std(1); parts, lz = answers(self.w, self.x, V)
        return torch.maximum(-tail(heaviest(parts), self.y).log(), FIT * misfit(lz, law)).amax((1, 2)), law

    def intervals(self, x, V, t, alpha, law=None):
        """Limits of C_S(x_S) for the reports x (n, Q, P) and every set of V, in the units of the data; lower > upper means empty. t (n,) or (n, M). -> {alpha: (lower, upper)}, each (Q, M)"""
        parts, lz = answers(self.w, x, V); t = (t if t.dim() == 2 else t[:, None])[:, None].expand(lz.shape); lo, hi = (v * self.yscale[:, None, None] + self.yloc[:, None, None] for v in ends(heaviest(parts), (-t).exp()))
        if law is not None:                                                       # a density under which the readings themselves are stranger than t_i leaves no target
            none = FIT * misfit(lz, law) > t; lo, hi = torch.where(none, torch.inf, lo), torch.where(none, -torch.inf, hi)
        lo, hi = lo.sort(0).values, hi.sort(0, descending=True).values; r = {a: int(math.floor(a * (self.n + 1) + 1e-9)) - 1 for a in alpha}; return {a: (lo[i], hi[i]) for a, i in r.items()}


def union(L, U):
    """Smallest interval that holds the sets (Q, M) of all plausible S, and the share of plausible sets."""
    e = L <= U; return torch.where(e, L, torch.inf).amin(-1), torch.where(e, U, -torch.inf).amax(-1), e.double().mean(-1)
