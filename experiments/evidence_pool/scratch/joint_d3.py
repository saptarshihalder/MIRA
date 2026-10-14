"""The joint network: a transformer reads the calibration window once and writes one joint density over all sensors and the
target; every query is then answered by exact conditioning on the sensors that survive.

The density is a pool of C "worlds", each a Gaussian over z = (x_1, ..., x_P, y) with low-rank-plus-diagonal covariance:
  global worlds   the closed-form shared-factor Gaussian of the window, corrected by the network;
  local worlds    one per calibration row: the process is near the state seen in that row and moves along the shared
                  factors by a learned amount;
  repeat worlds   one per calibration row: the row happens again, with a small learned noise;
  value worlds    one per calibration row: the target takes the value of that row again (readings are often rounded), while
                  the other factors are free.
Conditioning a mixture on the surviving readings multiplies each world's weight by its evidence, so the gate of the pool
is not a free output: it is Bayes' rule. No network evaluation depends on the query.
"""
import math
from dataclasses import dataclass
import torch
from torch import nn
import torch.nn.functional as F

LOG2PI = math.log(2 * math.pi)


# ------------------------------------------------------------------ the written density
@dataclass
class Worlds:
    """logw (B, C); mu, psi (B, C, P); L (B, C, P, R); muy, psiy (B, C); Ly (B, C, R).
    eps, tau (B, C): with probability eps the target noise of the world has the extra variance tau (a heavy tail). A
    world is therefore a pair of Gaussians that differ only in the target noise, and the density stays one mixture."""
    logw: torch.Tensor
    mu: torch.Tensor
    psi: torch.Tensor
    L: torch.Tensor
    muy: torch.Tensor
    psiy: torch.Tensor
    Ly: torch.Tensor
    eps: torch.Tensor
    tau: torch.Tensor

    def to(self, dtype):
        return Worlds(*(getattr(self, f).to(dtype) for f in self.__dataclass_fields__))

    def __getitem__(self, i):
        return Worlds(*(getattr(self, f)[i] for f in self.__dataclass_fields__))


def condition(w, qx, qm):
    """Exact conditioning. qx, qm (B, Q, P) -> log evidence (B, Q, C) of the surviving readings under each world
    (without the weights), and the mean and variance of y given them (B, Q, C)."""
    B, Q, P = qx.shape
    C, R = w.L.shape[1], w.L.shape[3]
    ip = 1 / w.psi                                                            # (B, C, P)
    LL = (w.L[..., :, None] * w.L[..., None, :]) * ip[..., None, None]        # (B, C, P, R, R)
    M = (qm @ LL.permute(0, 2, 1, 3, 4).reshape(B, P, C * R * R)).reshape(B, Q, C, R, R)
    M = M + torch.eye(R, dtype=qx.dtype, device=qx.device)
    r = (qx[:, :, None] - w.mu[:, None]) * qm[:, :, None]                     # (B, Q, C, P)
    rp = r * ip[:, None]
    quad = (r * rp).sum(-1)
    n = torch.einsum('bqcp,bcpr->bqcr', rp, w.L)
    # Cholesky factor of M and the two forward substitutions, written out because R is small (much faster in a batch)
    m, nr, ly = [[M[..., i, j] for j in range(i + 1)] for i in range(R)], n.unbind(-1), w.Ly[:, None].unbind(-1)
    ch, sn, sl, ld = [], [], [], 0.
    for i in range(R):
        row = []
        for j in range(i):
            t = m[i][j]
            for k in range(j):
                t = t - row[k] * ch[j][k]
            row.append(t * ch[j][j])                                          # ch[j][j] holds 1 / L_jj
        t, a, b = m[i][i], nr[i], ly[i]
        for k in range(i):
            t = t - row[k] * row[k]; a = a - row[k] * sn[k]; b = b - row[k] * sl[k]
        ld = ld + t.log(); row.append(t.rsqrt()); ch.append(row)
        sn.append(a * row[i]); sl.append(b * row[i])
    sn, sl = torch.stack(sn, -1), torch.stack(sl, -1)
    logdet = ld + qm @ w.psi.log().transpose(1, 2)
    ev = -.5 * (quad - (sn * sn).sum(-1) + logdet + qm.sum(-1, keepdim=True) * LOG2PI)
    mean = w.muy[:, None] + (sn * sl).sum(-1)
    var = w.psiy[:, None] + (sl * sl).sum(-1)
    return ev, mean, var


def predictive(w, qx, qm):
    """Gaussian mixture of y given the surviving readings: log weights, means, variances (B, Q, 2C), log Q(x_S) (B, Q)."""
    ev, mean, var = condition(w, qx, qm)
    a = w.logw[:, None] + ev
    lz = torch.logsumexp(a, -1)
    lw = a - lz[..., None]
    return (torch.cat((lw + torch.log1p(-w.eps)[:, None], lw + w.eps.log()[:, None]), -1), torch.cat((mean, mean), -1),
            torch.cat((var, var + w.tau[:, None]), -1), lz)


ESCAPE = ((.0035, 3.), (.001, 30.), (.0005, 300.))


def escape(lw, mean, var):
    """Pool the prediction with a fixed 0.5% of three broad Gaussians (standard deviations 3, 30 and 300 calibration
    standard deviations). In the joint density the broad part shares the law of the readings, so its evidence equals that
    of the rest and its weight is the same for every sensor pattern: the result is still one joint density."""
    p = torch.tensor([a for a, _ in ESCAPE], dtype=lw.dtype); s = torch.tensor([b for _, b in ESCAPE], dtype=lw.dtype)
    sh = lw.shape[:-1] + (len(ESCAPE),)
    return (torch.cat((lw + math.log1p(-sum(a for a, _ in ESCAPE)), p.log().expand(sh)), -1),
            torch.cat((mean, mean.new_zeros(sh)), -1), torch.cat((var, (s * s).expand(sh)), -1))


def mix_logpdf(lw, mean, var, y):
    return torch.logsumexp(lw - .5 * (LOG2PI + var.log() + (y[..., None] - mean) ** 2 / var), -1)


# ------------------------------------------------------------------ the network that writes it
class Block(nn.Module):
    """Attention along the row (sensors of one instant), then along the column (one sensor over the window), then MLP."""
    def __init__(self, d, heads, ff):
        super().__init__()
        self.h = heads
        self.n1, self.n2, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.q1, self.o1 = nn.Linear(d, 3 * d, bias=False), nn.Linear(d, d, bias=False)
        self.q2, self.o2 = nn.Linear(d, 3 * d, bias=False), nn.Linear(d, d, bias=False)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Linear(ff, d))

    def att(self, x, qkv, out):
        N, T, d = x.shape
        q, k, v = qkv(x).reshape(N, T, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        return out(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(N, T, d))

    def forward(self, t):
        B, n, c, d = t.shape
        t = t + self.att(self.n1(t).reshape(B * n, c, d), self.q1, self.o1).reshape(B, n, c, d)
        u = self.n2(t).transpose(1, 2).reshape(B * c, n, d)
        t = t + self.att(u, self.q2, self.o2).reshape(B, c, n, d).transpose(1, 2)
        return t + self.ff(self.n3(t))


def bounded(x, b):
    return b * torch.tanh(x / b)


def tail(p, s, v):
    """Tail probability in (0.002, 0.95) (about 0.08 at zero input) and extra variance around the anchor's residual variance."""
    return .002 + .948 * torch.sigmoid(p - 2.4), v * torch.exp(bounded(s + .7, 4.)) + 1e-6

class JointNet(nn.Module):
    def __init__(self, d=64, layers=3, heads=4, ff=128, K=2, extra=2, G=2, floor_y=1e-3, floor_x=1e-2,
                 use_local=True, use_repeat=True, use_global=True, use_value=True, knn=0):
        super().__init__()
        self.K, self.E, self.G, self.R = K, extra, G, 1 + K + extra
        self.floor_y, self.floor_x = floor_y, floor_x
        self.use = (use_global, use_local, use_repeat, use_value)
        self.knn = knn                                    # > 0: repeat worlds start at the distance to the knn-th nearest reading
        self.xcell = nn.Sequential(nn.Linear(5, d), nn.GELU(), nn.Linear(d, d))
        self.ycell = nn.Sequential(nn.Linear(5, d), nn.GELU(), nn.Linear(d, d))
        self.xcol = nn.Linear(4, d); self.ycol = nn.Linear(4, d)
        self.blocks = nn.ModuleList(Block(d, heads, ff) for _ in range(layers))
        self.norm = nn.LayerNorm(d)
        self.cell = nn.Linear(d, 6)                       # shift and log noise of the local, repeat and value worlds
        self.row = nn.Linear(2 * d, 2 + 1 + self.R + 2)   # log weights (local, repeat), factor scale of repeat, factor scales
                                                          # of local, log weight and factor scale of value
        self.col = nn.Linear(d, (G + 1) * (2 + 1 + K + extra))  # per global world (+ local loadings): shift, log noise, scales
        self.glob = nn.Linear(d, 3 * G)                   # log weight, tail probability and tail scale of the global worlds
        self.tail = nn.Linear(2 * d, 6)                   # tail probability and scale of the local, repeat and value worlds
        for m in (self.cell, self.row, self.glob, self.tail):
            nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
        nn.init.normal_(self.col.weight, std=1e-2); nn.init.zeros_(self.col.bias)
        self.miss = nn.Parameter(torch.tensor(1.))        # log variance added where a calibration reading is missing

    # .............................................. features from the closed-form anchor
    def features(self, b):
        a = b['anc']; sx, sy, sm = b['sx'], b['sy'], b['sm']
        B, n, P = sx.shape
        sq = a['vy'].sqrt()
        Lx = torch.cat(((a['A'] * sq[:, None])[..., None], a['D'][..., :self.K]), -1)       # (B, P, 1 + K)
        psi = a['psi'].clamp_min(self.floor_x ** 2)
        r = (sx - a['mx'][:, None]) * sm
        eye = torch.eye(1 + self.K)
        LL = (Lx[..., :, None] * Lx[..., None, :]) / psi[..., None, None]
        M = (sm @ LL.reshape(B, P, -1)).reshape(B, n, 1 + self.K, 1 + self.K) + eye
        nat = torch.einsum('bnp,bpr->bnr', r / psi[:, None], Lx)
        cov = torch.linalg.inv(M)
        f = (cov @ nat[..., None])[..., 0]
        yhat = a['my'][:, None] + sq[:, None] * f[..., 0]
        vhat = a['vy'][:, None] * cov[..., 0, 0]
        ry = (sy - a['my'][:, None])
        D = a['D'][..., :self.K]
        r2 = (sx - a['mx'][:, None] - a['A'][:, None] * ry[..., None]) * sm
        Mh = (sm @ ((D[..., :, None] * D[..., None, :]) / psi[..., None, None]).reshape(B, P, -1)).reshape(B, n, self.K, self.K)
        h = torch.linalg.solve(Mh + torch.eye(self.K), torch.einsum('bnp,bpr->bnr', r2 / psi[:, None], D)[..., None])[..., 0]
        xhat = a['mx'][:, None] + a['A'][:, None] * ry[..., None] + torch.einsum('bpr,bnr->bnp', D, h)
        big = 1e6
        dx = ((sx[:, :, None] - sx[:, None]).abs() + big * (1 - sm[:, :, None] * sm[:, None])
              + big * torch.eye(n)[None, :, :, None])
        gx = dx.amin(2)
        gk = dx.kthvalue(self.knn, 2).values if self.knn else gx
        gy = ((sy[:, :, None] - sy[:, None]).abs() + big * torch.eye(n)[None]).amin(2)
        lg = lambda g: ((g + 1e-4).log() / 4).clamp(-3, 1)
        cx = torch.stack((sx * sm, sm, xhat, ((sx - xhat) / psi[:, None].sqrt()).clamp(-6, 6) * sm, lg(gx) * sm), -1)
        cy = torch.stack((sy, yhat, ((sy - yhat) / vhat.sqrt()).clamp(-6, 6), .5 * vhat.log(), lg(gy)), -1)
        cv = (D * D).sum(-1); tot = a['A'] ** 2 * a['vy'][:, None] + cv + psi
        fx = torch.stack((a['A'] * sq[:, None] / tot.sqrt(), cv / tot, .5 * psi.log(), sm.mean(1)), -1)
        fy = torch.stack((.5 * vhat.mean(1).log(), (gy < 1e-6).float().mean(1), sy.abs().amax(1) / 4,
                          torch.full_like(sq, n / 48.)), -1)
        self.gk = gk
        return cx, cy, fx, fy, Lx, psi, xhat, vhat.mean(1)

    def write(self, b):
        """Calibration window -> Worlds. The only place where the network runs."""
        sx, sy, sm, a = b['sx'], b['sy'], b['sm'], b['anc']
        B, n, P = sx.shape
        cx, cy, fx, fy, Lx, psi, xhat, vbar = self.features(b)
        t = torch.cat((self.xcell(cx) + self.xcol(fx)[:, None], (self.ycell(cy) + self.ycol(fy)[:, None])[:, :, None]), 2)
        for blk in self.blocks:
            t = blk(t)
        t = self.norm(t)
        cell = self.cell(t)                                                    # (B, n, P + 1, 6)
        row = self.row(torch.cat((t.mean(2), t[:, :, -1]), -1))                # (B, n, 5 + R)
        ct = t.mean(1)                                                         # (B, P + 1, d)
        col = self.col(ct).reshape(B, P + 1, self.G + 1, 3 + self.K + self.E)
        sp = psi.sqrt()
        # loadings of the global worlds and (last slot) of the row worlds: anchor factors rescaled, plus new factors
        scale = torch.exp(bounded(col[..., 2:3 + self.K], 2.))                 # (B, P + 1, G + 1, 1 + K)
        new = col[..., 3 + self.K:]                                            # (B, P + 1, G + 1, E)
        Lg = torch.cat((Lx[:, :, None] * scale[:, :P], new[:, :P] * sp[:, :, None, None]), -1)          # (B, P, G + 1, R)
        ly0 = torch.zeros(B, self.G + 1, 1 + self.K); ly0[..., 0] = a['vy'].sqrt()[:, None]
        sv = vbar.sqrt()
        Lyg = torch.cat((ly0 * scale[:, P], new[:, P] * sv[:, None, None]), -1)                         # (B, G + 1, R)
        fl2x, fl2y = self.floor_x ** 2, self.floor_y ** 2
        parts = []
        if self.use[0]:
            G = self.G
            mu = a['mx'][:, None] + sp[:, None] * col[:, :P, :G, 0].transpose(1, 2)
            ps = psi[:, None] * torch.exp(bounded(col[:, :P, :G, 1].transpose(1, 2) + torch.linspace(0, .7, G)[None, :, None], 4.)) + fl2x
            muy = a['my'][:, None] + sv[:, None] * col[:, P, :G, 0]
            py = .02 * vbar[:, None] * torch.exp(bounded(col[:, P, :G, 1], 6.)) + fl2y
            g = self.glob(t.mean((1, 2))).reshape(B, 3, G)
            parts.append((g[:, 0] + math.log(.5 / G), mu, ps, Lg[:, :, :G].transpose(1, 2), muy, py, Lyg[:, :G],
                          *tail(g[:, 1], g[:, 2], vbar[:, None])))
        c0 = torch.where(sm > 0, sx, xhat)
        extra = (1 - sm) * self.miss
        LR, LyR = Lg[:, :, self.G], Lyg[:, self.G]                             # shared by all row worlds
        base = psi[:, None]
        tl = self.tail(torch.cat((t.mean(2), t[:, :, -1]), -1))                # (B, n, 6)
        if self.use[1]:
            s = torch.exp(bounded(row[..., 3:3 + self.R], 3.)) * .5                      # (B, n, R)
            mu = c0 + sp[:, None] * cell[:, :, :P, 0]
            ps = base * torch.exp(bounded(cell[:, :, :P, 1] + extra, 5.)) + fl2x
            muy = sy + sv[:, None] * cell[:, :, P, 0]
            py = .25 * vbar[:, None] * torch.exp(bounded(cell[:, :, P, 1], 8.)) + fl2y
            lw = row[..., 0] + math.log(.35 / n)
            parts.append((lw, mu, ps, LR[:, None] * s[:, :, None], muy, py, LyR[:, None] * s, *tail(tl[..., 0], tl[..., 1], vbar[:, None])))
        if self.use[2]:
            s = torch.exp(bounded(row[..., 2:3], 5.)) * .1
            mu = c0 + sp[:, None] * cell[:, :, :P, 2]
            br = base
            if self.knn:                                                       # adaptive bandwidth, never above the anchor's noise
                br = torch.where(sm > 0, torch.minimum((.5 * self.gk) ** 2 + 1e-4, psi[:, None]), psi[:, None])
            ps = br * torch.exp(bounded(cell[:, :, :P, 3] + extra, 5.)) + fl2x * (.1 if self.knn else 1.)
            py = 1e-5 * torch.exp(bounded(cell[:, :, P, 3], 6.)) + fl2y
            lw = row[..., 1] + math.log(.15 / n)
            parts.append((lw, mu, ps, LR[:, None] * s[:, :, None], sy, py, LyR[:, None] * s, *tail(tl[..., 2] + 1.5, tl[..., 3], vbar[:, None])))
        if self.use[3]:                                                        # y takes the value of row i, the other factors are free
            s = torch.exp(bounded(row[..., 4 + self.R:], 3.))
            mu = a['mx'][:, None] + a['A'][:, None] * (sy - a['my'][:, None])[..., None] + sp[:, None] * cell[:, :, :P, 4]
            ps = base * torch.exp(bounded(cell[:, :, :P, 5], 5.)) + fl2x
            py = 1e-5 * torch.exp(bounded(cell[:, :, P, 5], 6.)) + fl2y
            free = torch.ones(self.R); free[0] = 0.                            # the first factor is the target itself
            lw = row[..., 3 + self.R] + math.log(.15 / n)
            parts.append((lw, mu, ps, (LR * free)[:, None] * s[:, :, None], sy, py, torch.zeros(B, n, self.R), *tail(tl[..., 4] + 1.5, tl[..., 5], vbar[:, None])))
        z = [torch.cat(v, 1) for v in zip(*parts)]
        return Worlds(torch.log_softmax(z[0], -1), *z[1:])

    def forward(self, b, qx, qm):
        lw, m, v, lz = predictive(self.write(b), qx, qm)
        return (*escape(lw, m, v), lz)


# ------------------------------------------------------------------ scores of the predictive mixture
def crps(lw, mean, var, y, chunk=4096):
    """Closed-form CRPS of a Gaussian mixture (Grimit et al. 2006); inputs (N, C) and (N,)."""
    def A(m, s):
        z = m / s
        return 2 * s * torch.exp(-.5 * z * z) / math.sqrt(2 * math.pi) + m * torch.erf(z / math.sqrt(2))
    out = []
    for a in range(0, len(y), chunk):
        w, m, v, t = lw[a:a + chunk].exp(), mean[a:a + chunk], var[a:a + chunk], y[a:a + chunk, None]
        c = (w * A(t - m, v.sqrt())).sum(1)
        c = c - .5 * (w[:, :, None] * w[:, None] * A(m[:, :, None] - m[:, None], (v[:, :, None] + v[:, None]).sqrt())).sum((1, 2))
        out.append(c)
    return torch.cat(out)
