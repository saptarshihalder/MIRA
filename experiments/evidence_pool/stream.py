"""Sensors that fail while the calibration is still running: the silent mode over the whole window.

silent.py takes the calibration rows as true. Here they may have been collected while sensors were failing. A calibration row is a report whose target is known, so the same rule of
Bayes judges its readings, and nothing has to be trained:

forward    the calibration rows in the order of time. The density is written from the trusted readings of the rows before; it says how probable every reading is given the other trusted
           readings of its row and the target. A reading that is more probably false is not used later. The first rows are taken as true.
smooth     the density is written twelve times, each time without every twelfth row, and judges the rows left out; one Markov chain per sensor links the rows. Repeated until no reading
           changes sides.
history    the filter over all sets of failed sensors runs through calibration rows and reports in the order of time.

The reports are then answered as in silent.py, from the density that is written from the trusted readings of all calibration rows.

This mode failed its test on the twelve networks (PROTOCOL.md, item 6): started from the first rows only, it took up to 19% of the true calibration readings of a network for false ones. It is kept because
items 6 and 8 were scored with it. groups.py replaces it: a second start from all readings, and hidden states for changing conditions.
"""
import math
import numpy as np
import torch
import data
import silent
from joint import LOG2PI, SIZES
from mosaic import BROAD

FIRST, FOLDS, LEAST = 8, 12, 6                                                            # rows that start the forward pass, folds of the smoothing, trusted readings that a sensor needs to be used at all
FAIL, MEND, START, WIDTH = .02, .05, .05, 2.                                              # chances of a failure and of a recovery from one calibration row to the next and of a failure before the first row; scale of the Cauchy density of false readings


def _below(z):
    return .5 * torch.erfc(-z / math.sqrt(2))


def others(w, x, q, y=None, below=False):
    """Exact law of every reading given the other trusted readings of its row and, if y (B, Q) is given, the target. x (B, Q, P), q (B, Q, P): 1 for the trusted readings.
    -> log density (B, Q, P) and, if asked for, the probability below the reading (half of an exact repetition counts). A reading that is not trusted itself is judged in the same way."""
    ev, cdf, a = [], [], 0; x, q = x.double(), q.double(); n = q.sum(-1, keepdim=True); on = q[:, :, None] > 0
    for c, R in w.ranks:
        i = slice(a, a + c); a += c; lg, mu, psi, L = (w.logw[:, i, None] + w.ls[:, i]).double(), w.mu[:, i].double(), w.psi[:, i].double(), w.L[:, i, :, :R].double(); ip = 1 / psi; d = x[:, :, None] - mu[:, None]; r = d * q[:, :, None]
        K = torch.linalg.inv(torch.einsum('bqp,bcpr,bcps,bcp->bqcrs', q, L, L, ip) + torch.eye(R, dtype=x.dtype)); h = torch.einsum('bqcp,bcpr,bcp->bqcr', r, L, ip); Kh = (K @ h[..., None])[..., 0]; G = L[:, None] @ K                  # K: posterior covariance of the shared factors given the trusted readings
        quad, ld = (r * r * ip[:, None]).sum(-1) - (h * Kh).sum(-1), torch.einsum('bqp,bcp->bqc', q, psi.log()) - torch.linalg.slogdet(K)[1]; m, k = (G @ h[..., None])[..., 0], (G * L[:, None]).sum(-1)
        if y is not None:                                                                 # the target is one more reading: a rank-one update for each of the two parts of its law
            eps, tau, my, py, Ly = (t[:, i].double() for t in (w.eps, w.tau, w.muy, w.psiy, w.Ly)); Ly = Ly[..., :R]; g = (G @ Ly[:, None, :, :, None])[..., 0]; vy = ((K @ Ly[:, None, :, :, None])[..., 0] * Ly[:, None]).sum(-1); ey = y[:, :, None].double() - my[:, None] - (Kh * Ly[:, None]).sum(-1)
        for z, S in enumerate(SIZES):
            for part in ((None,) if y is None else (0, 1)):
                lw, Q, D, M, V = lg[:, None, :, z], quad, ld, m, k
                if part is not None:
                    s = vy + (py + part * tau / S ** 2)[:, None]; lw, Q, D, M, V = lw + (eps.log() if part else torch.log1p(-eps))[:, None], quad + ey * ey / s, ld + s.log(), m + g * (ey / s)[..., None], k - g * g / s[..., None]
                s = torch.where(on, ip[:, None] - V * (ip * ip)[:, None], torch.ones_like(V)); e = torch.where(on, (d - M) * ip[:, None] / s, d - M); v = torch.where(on, 1 / s, psi[:, None] + V) * S * S                          # the reading minus its mean given the others, and its variance
                own = -.5 * (LOG2PI + v.log() + e * e / v); ev.append(((lw - .5 * (Q / S ** 2 + D + (n + (part is not None)) * (LOG2PI + 2 * math.log(S))))[..., None] - own * on, own)); cdf += [_below(e / v.sqrt())] if below else []
    for m in w.mosaics:
        own = m.each(x.float()).double(); g = m.logw.double()[:, None, :, None] + (own * on).sum(-1, keepdim=True) - own * on
        if y is not None:
            t = y[:, :, None, None].double() - m.y[:, None, :, None].double(); v = m.vy.double()[:, None]; t = torch.logsumexp(m.ly.double()[:, None] - .5 * (LOG2PI + v.log() + t * t / v), -1); g = g + (t.exp() @ m.Ay.double().transpose(1, 2)).clamp_min(1e-300).log()[..., None]
        ev.append((g, own))
        if below:
            d = x[:, :, None] - m.x.double()[:, None]; rho = m.rho.double()[:, None]; C = (1 - rho) * _below(d / m.var.double()[:, None].sqrt()) + rho * (d / m.h.double()[:, None, None] + .5).clamp(0, 1); cdf.append((C.permute(0, 3, 1, 2) @ m.A.double().transpose(-1, -2)).permute(0, 2, 3, 1) + m.free.double().transpose(1, 2)[:, None] * _below(x / BROAD)[:, :, None])
    g, own = (torch.cat(t, 2) for t in zip(*ev)); g = torch.log_softmax(g, 2); l = torch.logsumexp(g + own, 2); return (l, (g.exp() * torch.cat(cdf, 2)).sum(2).clamp(0, 1)) if below else l


def judge(w, x, y, seen, prior, trust=None, rounds=14):
    """Which readings of the rows x (B, Q, P) are true? prior: log odds that a reading is true before it is seen. The most doubtful trusted reading of every row is dropped first, then the row is
    judged again; a dropped reading may return. -> trusted (B, Q, P) and the evidence of every reading: its log density given the trusted others and the target minus that of a false reading"""
    q = (seen if trust is None else trust & seen).clone(); u = -math.log(math.pi * WIDTH) - torch.log1p((x / WIDTH) ** 2)
    for r in range(rounds):
        e = others(w, x, q, y) - u; o = e + prior; lo, j = torch.where(q, o, torch.inf).min(-1); hi, i = torch.where(seen & ~q, o, -torch.inf).max(-1); drop = lo < 0; add = ~drop & (hi > 0) & (r < rounds - 4)      # no endless exchange
        if not (drop | add).any():
            break
        q = q & ~(torch.nn.functional.one_hot(j, q.shape[-1]).bool() & drop[..., None]) | torch.nn.functional.one_hot(i, q.shape[-1]).bool() & add[..., None]
    return q, e


def window(X, Y, T, n):
    """One window or several, X (n + Q, P) with nan, Y (n + Q,), T (n, P) trusted calibration readings, in the format of the networks. A sensor with fewer than LEAST trusted readings is not used."""
    one = X.ndim == 2; X, Y, T = (a[None] if one else a for a in (X, Y, T)); T = T & np.isfinite(X[:, :n]); few = T.sum(1) < LEAST; few &= ~few.all(1)[:, None]; return data.attach_anchor(data.standardize(np.where(few[:, None], np.nan, X), Y, T & ~few[:, None], n))


@torch.no_grad()
def forward(J, X, Y):
    """X (n, P) calibration rows in the order of time, nan where a reading is missing, Y (n,) targets, J the writer. -> trusted readings (n, P)"""
    n, P = X.shape; seen = np.isfinite(X); M = seen.copy(); p = np.full(P, math.log(1 / START - 1))
    for t in range(n):
        if t >= FIRST:
            use = seen[t] & (M[:t].sum(0) >= LEAST); M[t] = seen[t] & (p > 0)
            if use.any():
                b = window(X[:t + 1], Y[:t + 1], M[:t], t); q, e = judge(J.write(b), b['qx'].double(), b['qy'].double(), torch.as_tensor(use)[None, None], torch.as_tensor(p)[None, None]); M[t] = np.where(use, q[0, 0].numpy(), M[t]); p = p + np.where(use, e[0, 0].numpy(), 0.)
        h = 1 / (1 + np.exp(-np.clip(p, -40, 40))); h = h * (1 - FAIL) + (1 - h) * MEND; p = np.log(h / (1 - h))
    return M


def chain(e):
    """e (n, P): evidence of the calibration readings, nan where there is none. -> log odds that they are true given all rows, and given all other rows"""
    n, P = e.shape; v = np.stack((np.nan_to_num(e), np.zeros_like(e)), -1); A = np.log([[1 - FAIL, FAIL], [MEND, 1 - MEND]]); f, g = np.empty((n, P, 2)), np.zeros((n, P, 2)); f[0] = np.log([1 - START, START])
    for t in range(1, n):
        f[t] = np.logaddexp.reduce((f[t - 1] + v[t - 1])[:, :, None] + A, 1)
    for t in range(n - 2, -1, -1):
        g[t] = np.logaddexp.reduce(A + (v[t + 1] + g[t + 1])[:, None], 2)
    prior = (f + g)[..., 0] - (f + g)[..., 1]; return prior + np.nan_to_num(e), prior


@torch.no_grad()
def smooth(J, X, Y, M, passes=5):
    """-> trusted readings (n, P) and the evidence of every calibration reading (n, P), nan where there is none"""
    n, P = X.shape; seen = np.isfinite(X); out = (np.arange(FOLDS)[:, None] + FOLDS * np.arange(-(-n // FOLDS))) % n; m = n - out.shape[1]; order = np.array([[*np.setdiff1d(np.arange(n), o), *o] for o in out]); prior, E, old = np.full((n, P), 2.), np.empty((n, P)), []
    for k in range(passes):
        T = M[order[:, :m]]; b = window(X[order], Y[order], T, m); w = J.write(b); use = torch.as_tensor(seen[out] & (T.sum(1) >= LEAST)[:, None]); true = M
        for _ in range(2):
            _, e = judge(w, b['qx'].double(), b['qy'].double(), use, torch.as_tensor(prior[out]), torch.as_tensor(true[out])); E[out] = np.where(use, e, np.nan); odds, prior = chain(E); true = seen & (odds > 0)
        if any((true == o).all() for o in (M, *old)):
            return true, E
        old.append(M); M = true
    return M, E


def history(e, c, tc, tr, fail=FAIL / 2, mend=MEND / 2):
    """Filter over the sets of failed sensors through calibration rows (at the times tc) and reports (at tr). e (Q, 2^P): log evidence of the reports; c (n, P): evidence of the calibration readings.
    fail, mend: chances from one row or report to the next. -> log weights of all sets at every report, given all calibration rows and the reports up to it, (1, Q, 2^P)"""
    Q, M = e.shape; P = int(math.log2(M)); e = e.double(); bad = 1 - silent.patterns(P).double(); c = torch.as_tensor(np.nan_to_num(c)).double(); A = torch.tensor([[1 - fail, mend], [fail, 1 - mend]], dtype=torch.float64)
    order = sorted([(t, 0, i) for i, t in enumerate(tc)] + [(t, 1, i) for i, t in enumerate(tr)]); later = torch.zeros(len(order), 2, P, dtype=torch.float64)                            # log message of the later calibration rows for a sensor that works (0) or has failed (1)
    for s in range(len(order) - 2, -1, -1):
        _, kind, i = order[s + 1]; v = later[s + 1].clone(); v[0] += 0 if kind else c[i]; later[s] = torch.logsumexp(A.T.log()[:, :, None] + v[None], 1)
    p = (bad * math.log(START) + (1 - bad) * math.log1p(-START)).sum(1).exp(); out = torch.empty(Q, M, dtype=torch.float64)
    for s, (_, kind, i) in enumerate(order):
        for j in range(P if s else 0):
            p = torch.einsum('ab,xbk->xak', A, p.reshape(2 ** (P - 1 - j), 2, 2 ** j)).reshape(M)
        l = p.clamp_min(1e-300).log() + (e[i] if kind else (1 - bad) @ c[i]); l = l - torch.logsumexp(l, 0); p = l.exp()
        if kind:
            out[i] = torch.log_softmax(l + (1 - bad) @ later[s, 0] + bad @ later[s, 1], 0)
    return out[None].float()
