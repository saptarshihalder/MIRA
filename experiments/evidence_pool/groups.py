"""The silent mode for a stream whose conditions change: the calibration comes first, then a flood, a storm or a sunny day, and sensors fail at any time.

silent.py and stream.py know two states of a sensor: it works or it is false. After a change of the conditions many true readings look false, because the calibration contains nothing like them, and
true readings are lost. A false reading and an unusual true one can be told apart, because they leave different traces: false readings of different sensors have nothing to do with each other, the
other sensors still agree as before, and every failure is an event of its own. Unusual true readings have one common cause. The hidden state of the stream therefore has two parts.

conditions    0  as in the calibration
              1  changed: the relation between the sensors has loosened, and a true reading can lie far away from everything the calibration contains
each sensor   A  it moves with the main group
              B  its reading is true, but it has parted from the main group
              F  its reading is false

    evidence of a report    0:  Q(x_A) Q(x_B) u(x_F)            u: broad density of a false reading, independent for every sensor (silent.py)
                            1:  Q'(x_A) v(x_B) u(x_F)           Q': the written density with independent noise of LOOSE standard deviations on every sensor and on the target
                                                                v: normal density with a standard deviation of WIDE, independent for every sensor

The hidden state follows a Markov chain through calibration rows and reports, and the sum over all 2 * 3^P states (354,294 for 11 sensors) is exact at every step. In a calibration row the target is
known; it belongs to A or, with a small chance, to B. The readings of A and B are used for the answer, with one exception: under the conditions of the calibration, a sensor that is alone in B is
confirmed by nobody and is ignored like a false one. The answers are given as in silent.py. No constant is trained; they were set on development windows and are listed below.

tables     log Q(x_S) and log Q(x_S, y) for all sets S of sensors at once
Chain      the exact filter and smoother over all states
smooth     which calibration readings are used. Every twelfth of the rows is judged by the density that is written from the others. This is repeated with the readings that are then trusted until no
           reading changes sides. It begins twice: with the readings that the forward pass of stream.py trusts, and with all readings. The forward pass knows only the first rows at first; where the
           conditions change slowly, it calls later true readings false, and the judging cannot always correct this. Among all sets of trusted readings on both ways, the one is taken that gives the
           calibration the largest probability
"""
import copy, math
import numpy as np
import torch
import silent
import stream
from joint import LOG2PI, SIZES

FAIL, MEND, START = stream.FAIL / 2, stream.MEND / 2, stream.START                        # chances of a failure and of a recovery per row or report and of a failure before the first row, as in stream.history
PART, JOIN = .03, .3                                                                      # conditions of the calibration: chances per row or report that a sensor parts from the main group and that it returns
CHANGE, SPLIT = .01, .5                                                                   # chance per row or report that the conditions change, in either direction, and that a working sensor then changes its group
MOVE = .05                                                                                # changed conditions: chance per row or report that a working sensor changes its group
LOOSE, WIDE = 1., 8.                                                                      # changed conditions: noise of the relation and standard deviation of a true reading that has parted, in standard deviations of the calibration
OTHER = .1                                                                                # chance that the target belongs to the group that has parted


def loosened(w, s=LOOSE):
    """The written density of all readings and the target, each with independent noise of standard deviation s"""
    v = copy.copy(w); v.psi = w.psi + s * s; v.psiy = w.psiy + s * s; return v


def tables(w, z, there, y=None):
    """z (1, Q, P) reports, there (1, Q, P): 1 where a reading has arrived, y (1, Q) targets if known -> log Q(x_S) and log Q(x_S, y) for every set S, (Q, 2^P), column = sum of 2^j over the
    members j, missing readings left out; log density of every reading if it is false (Q, P)"""
    P = z.shape[-1]; bits = 2 ** torch.arange(P); full = 2 ** P - 1; have = (there[0] > 0).long() @ bits; column = full - (torch.arange(2 ** P)[None] & have[:, None])                   # every() counts the sets of missing sensors
    u = (silent.Health().false(z) * there)[0].double()
    if y is None:
        return silent.evidence_all(w, z)[0].double().gather(1, column), None, u
    V = silent.patterns(P); size = V.sum(-1); d, ld, m, v = (t.double() for t in silent.every(w, z)); x, xy = [], []; t = y[:, None, :, None].double()
    for i, S in enumerate(SIZES):
        g = (w.logw + w.ls[..., i]).double()[:, :, None, None] - .5 * (d / S ** 2 + ld[:, :, None] + size * (LOG2PI + 2 * math.log(S))); law = [a.double()[:, :, None, None] - .5 * (LOG2PI + k.log() + (t - m) ** 2 / k) for a, k in ((torch.log1p(-w.eps), S * S * v[:, :, None]), (w.eps.log(), S * S * v[:, :, None] + w.tau.double()[:, :, None, None]))]
        x.append(torch.logsumexp(g, 1)); xy.append(torch.logsumexp(g + torch.logaddexp(*law), 1))
    for o in w.mosaics:
        g = (o.logw[:, None, :, None] + o.each(z) @ V.T).double(); s = y[:, :, None, None].double() - o.y[:, None, :, None].double(); k = o.vy.double()[:, None]; s = torch.logsumexp(o.ly.double()[:, None] - .5 * (LOG2PI + k.log() + s * s / k), -1)
        x.append(torch.logsumexp(g, 2)); xy.append(torch.logsumexp(g + (s.exp() @ o.Ay.double().transpose(1, 2)).clamp_min(1e-300).log()[..., None], 2))
    return *(torch.logsumexp(torch.stack(a), 0)[0].gather(1, column) for a in (x, xy)), u


def pair(w, z, there, y=None):
    """tables() under both conditions and the readings (Q, P), nan where none has arrived"""
    return tables(w, z, there, y), tables(loosened(w), z, there, y), torch.where(there[0] > 0, z[0], torch.nan)


class Chain:
    """States: conditions (2) times one of 3^P assignments of the sensors to A, B, F; arrays have the shape (2, 3^P)."""
    def __init__(self, P=11, fail=FAIL, mend=MEND, start=START, part=PART, join=JOIN, change=CHANGE, split=SPLIT, move=MOVE, wide=WIDE, other=OTHER):
        s = torch.arange(3 ** P)[:, None] // 3 ** torch.arange(P) % 3; bits = 2 ** torch.arange(P); self.P, self.K, self.wide, self.other = P, 3 ** P, wide, other; self.A, self.B, F = ((s == k).long() @ bits for k in range(3)); alone = (s == 1).sum(1) == 1
        self.false, self.parted = (s == 2).double(), (s == 1).double(); self.ignored = torch.stack((torch.where(alone, F + self.B, F), F)); self.unused = torch.stack((self.false + self.parted * alone[:, None], self.false))
        self.G = torch.tensor([[1 - change, change], [change, 1 - change]], dtype=torch.float64); self.T = {}
        for step, (a, b) in {(0, 0): (part, join), (1, 1): (move, move), (0, 1): (split, 0.), (1, 0): (part, split)}.items():                            # conditions before and after; a: A to B, b: B to A
            t = torch.tensor([[1 - fail - a, b, mend], [a, 1 - b - fail, 0.], [fail, fail, 1 - mend]], dtype=torch.float64); self.T[step] = []           # columns: state before, rows: state after
            for k in range(0, P, 3):                                                      # three sensors at a time
                m = torch.ones(1, 1, dtype=torch.float64)
                for _ in range(min(3, P - k)):
                    m = torch.kron(t, m)
                self.T[step].append(m)
        q = lambda b: torch.tensor([(1 - start) * (1 - b), (1 - start) * b, start], dtype=torch.float64).log()[s].sum(1).exp(); self.first = torch.stack(((1 - change) * q(part / (part + join)), change * q(split)))

    def step(self, p, blocks, back):
        a = 1
        for m in blocks:
            k = len(m); p = ((m.T if back else m) @ p.reshape(-1, k, a)).reshape(-1) if a > 1 else (p.reshape(-1, k) @ (m if back else m.T)).reshape(-1); a *= k
        return p

    def move(self, p, back=False):
        """One step of time for the conditions and all sensors at once; back: the same step for the messages of later rows."""
        return torch.stack([sum(self.G[h, g] * self.step(p[h], self.T[g, h], True) for h in (0, 1)) for g in (0, 1)] if back else [sum(self.G[h, g] * self.step(p[g], self.T[g, h], False) for g in (0, 1)) for h in (0, 1)])

    def far(self, z):
        """log v(x_B) of one row in every assignment"""
        return self.parted @ torch.nan_to_num(-.5 * (z / self.wide) ** 2 - math.log(self.wide) - .5 * LOG2PI).double()

    def calibration(self, one, two, z):
        """Log evidence of calibration rows in every state, (n, 2, 3^P); arguments as pair() returns them."""
        a, b = math.log1p(-self.other), math.log(self.other); return torch.stack([torch.stack((torch.logaddexp(a + q[self.A] + p[self.B], b + p[self.A] + q[self.B]), q1[self.A] + self.far(r))) + self.false @ v for p, q, v, q1, r in zip(*one, two[1], z)])

    def reports(self, one, two, z):
        return torch.stack([torch.stack((p[self.A] + p[self.B], p1[self.A] + self.far(r))) + self.false @ v for p, v, p1, r in zip(one[0], one[2], two[0], z)])

    def advance(self, p, e, first):
        """Filter: chances of all states after a row with the log evidence e, and the log probability of the row given the earlier ones"""
        l = (p if first else self.move(p)).clamp_min(1e-300).log() + e; s = torch.logsumexp(l.reshape(-1), 0); return (l - s).exp(), float(s)

    def smooth(self, E):
        """E (n, 2, 3^P): log evidence of consecutive rows -> chance that a reading is not to be used, given all rows, (n, P); log probability of all rows"""
        f, p, total, out, b = [], self.first, 0., [], torch.ones(2, self.K, dtype=torch.float64)
        for t, e in enumerate(E):
            p, s = self.advance(p, e, t == 0); f.append(p); total += s
        for t in range(len(E) - 1, -1, -1):
            g = f[t] * b; g = g / g.sum(); out.append(g[0] @ self.unused[0] + g[1] @ self.unused[1]); l = b.clamp_min(1e-300).log() + E[t]; b = self.move((l - l.max()).exp(), True)
        return torch.stack(out[::-1]), total

    def answer(self, C, E, tc, tr):
        """C, E: log evidence of calibration rows (at the times tc) and reports (at tr) -> log weights of all sets of ignored sensors at every report, given all calibration rows and the reports up to it,
        (1, Q, 2^P); chance that the conditions have changed (Q,)"""
        order = sorted([(t, 0, i) for i, t in enumerate(tc)] + [(t, 1, i) for i, t in enumerate(tr)]); first = min(k for k, o in enumerate(order) if o[1]); later, b = {}, None; out = torch.zeros(len(tr), 2 ** self.P, dtype=torch.float64); p = self.first; changed = torch.zeros(len(tr))
        for k in range(len(order) - 1, first - 1, -1):                                    # what the later calibration rows say about the states
            _, report, i = order[k]; later[k] = b if report else None
            if b is not None or not report:                                               # None: no calibration row comes later
                l = (0 if b is None else b.clamp_min(1e-300).log()) + (0 if report else C[i]); b = self.move((l - l.max()).exp(), True)
        for k, (_, report, i) in enumerate(order):
            p = self.advance(p, E[i] if report else C[i], k == 0)[0]
            if report:
                g = p if later[k] is None else p * later[k]; g = g / g.sum(); changed[i] = float(g[1].sum()); [out[i].scatter_add_(0, self.ignored[h], g[h]) for h in (0, 1)]
        return out.clamp_min(1e-300).log()[None].float(), changed


class Reports:
    """The log evidence of the reports in every state, made when it is asked for: 2.8 megabytes per report with 11 sensors"""
    def __init__(self, chain, w, z, there, block=64):
        v = [pair(w, z[:, i:i + block], there[:, i:i + block]) for i in range(0, z.shape[1], block)]; self.chain, self.z = chain, torch.cat([a[2] for a in v]); self.one, self.two = ([torch.cat([a[k][0] for a in v]), None, torch.cat([a[k][2] for a in v])] for k in (0, 1))

    def __getitem__(self, i):
        i = slice(i, i + 1); return self.chain.reports(*([a[0][i], None, a[2][i]] for a in (self.one, self.two)), self.z[i])[0]


@torch.no_grad()
def smooth(J, X, Y, starts, chain, passes=5):
    """X (n, P), Y (n,): calibration rows in the order of time, starts: sets of trusted readings (n, P) from which the judging begins -> trusted readings, log evidence of every row in every state"""
    n = len(X); F = stream.FOLDS; seen = np.isfinite(X); out = (np.arange(F)[:, None] + F * np.arange(-(-n // F))) % n; m = n - out.shape[1]; order = np.array([[*np.setdiff1d(np.arange(n), o), *o] for o in out]); best, old = (-math.inf,), []
    for M in starts:
        for _ in range(passes + 1):
            if any((M == o).all() for o in old):                                          # from here on, the path is known
                break
            b = stream.window(X[order], Y[order], M[order[:, :m]], m); w = J.write(b); L = [None] * n
            for i, o in enumerate(out):
                one, two, z = pair(w[i:i + 1], b['qx'][i:i + 1], b['qnat'][i:i + 1].float(), b['qy'][i:i + 1])
                for a, t in enumerate(o):
                    L[t] = [v[a] for v in (*one, *two, z)]
            L = [torch.stack(v) for v in zip(*L)]; C = chain.calibration(L[:3], L[3:6], L[6]); p, total = chain.smooth(C); old.append(M)
            if total > best[0]:
                best = total, M, C
            M = seen & (p.numpy() < .5)
    return best[1:]


@torch.no_grad()
def weights(J, X, Y, when, n, chain=None):
    """X (n + Q, P), nan where a reading is missing: n calibration rows and Q reports, each in the order of time, at the times `when`; Y: targets, used for the calibration rows only.
    -> table for the networks, written density, log weights of all sets of ignored sensors (1, Q, 2^P), trusted calibration readings, chance that the conditions have changed (Q,)"""
    chain = chain or Chain(X.shape[1]); M, C = smooth(J, X[:n], Y[:n], [stream.forward(J, X[:n], Y[:n]), np.isfinite(X[:n])], chain); c = stream.window(X, Y, M, n); w = J.write(c); lw, changed = chain.answer(C, Reports(chain, w, c['qx'], c['qnat'].float()), when[:n], when[n:]); return c, w, lw, M, changed
