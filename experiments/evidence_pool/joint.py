"""The joint network: a transformer reads the calibration window once and writes one joint density over all sensors and the
target; every query is then answered by exact conditioning on the sensors that survive.

The density is a pool of C "worlds", each a Gaussian over z = (x_1, ..., x_P, y) with low-rank-plus-diagonal covariance:
  global worlds   the closed-form shared-factor Gaussian of the window, corrected by the network;
  local worlds    one per calibration row: the process is near the state seen in that row and moves along the shared
                  factors by a learned amount, and (slide > 0) along the paths from this row to other observed rows;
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
from mosaic import Mosaic, step

LOG2PI = math.log(2 * math.pi)


# ------------------------------------------------------------------ the written density
@dataclass
class Worlds:
    """logw (B, C); mu, psi (B, C, P); L (B, C, P, R); muy, psiy (B, C); Ly (B, C, R).
    eps, tau (B, C): with probability eps the target noise of the world has the extra variance tau (a heavy tail). A
    world is therefore a pair of Gaussians that differ only in the target noise, and the density stays one mixture.
    ls (B, C, S): log shares of the S sizes of every world; size s has s^2 times the covariance of the world (SIZES).
    ranks: ((number of worlds, number of factors they use), ...) in the order of C; the unused last columns of L are zero."""
    logw: torch.Tensor
    mu: torch.Tensor
    psi: torch.Tensor
    L: torch.Tensor
    muy: torch.Tensor
    psiy: torch.Tensor
    Ly: torch.Tensor
    eps: torch.Tensor
    tau: torch.Tensor
    ls: torch.Tensor = None
    ranks: tuple = None
    mosaics: tuple = ()                       # further states in which every sensor repeats remembered values on its own (mosaic.py)

    def map(self, f):
        return Worlds(*(None if getattr(self, k) is None else f(getattr(self, k)) for k in FIELDS), self.ranks, tuple(m.map(f) for m in self.mosaics))

    def to(self, dtype):
        return self.map(lambda t: t.to(dtype))

    def __getitem__(self, i):
        return self.map(lambda t: t[i])


FIELDS = [k for k in Worlds.__dataclass_fields__ if k not in ('ranks', 'mosaics')]
SIZES = (1., 2., 4.)


def factored(w, qx, qm):
    """Exact conditioning. qx, qm (B, Q, P) -> for every world (B, Q, C): squared Mahalanobis distance and log determinant of
    the surviving readings, and the mean and variance of y given them."""
    out, a = [], 0
    for c, R in w.ranks or ((w.L.shape[1], w.L.shape[3]),):
        i = slice(a, a + c); a += c
        out.append((_condition_blocks if qx.is_cuda else _condition)(w.mu[:, i], w.psi[:, i], w.L[:, i, :, :R], w.muy[:, i], w.psiy[:, i], w.Ly[:, i, :R], qx, qm))
    return out[0] if len(out) == 1 else tuple(torch.cat(v, -1) for v in zip(*out))


def condition(w, qx, qm):
    """Log evidence of the surviving readings under each world at size 1 (without the weights), mean and variance of y."""
    d, ld, mean, var = factored(w, qx, qm)
    return -.5 * (d + ld + qm.sum(-1, keepdim=True) * LOG2PI), mean, var


def _condition(mu, psi, L, muy, psiy, Ly, qx, qm):
    B, Q, P = qx.shape
    C, R = L.shape[1], L.shape[3]
    ip = 1 / psi                                                              # (B, C, P)
    ti, tj = zip(*((i, j) for i in range(R) for j in range(i + 1))); T = len(ti)
    LL = L[..., list(ti)] * L[..., list(tj)] * ip[..., None]                  # (B, C, P, T): lower triangle of L_p L_p' / psi_p
    M = (qm @ LL.transpose(1, 2).reshape(B, P, C * T)).reshape(B, Q, C, T).unbind(-1)
    r = (qx[:, :, None] - mu[:, None]) * qm[:, :, None]                       # (B, Q, C, P)
    rp = r * ip[:, None]
    quad = (r * rp).sum(-1)
    n = (rp.transpose(1, 2) @ L).transpose(1, 2)                              # (B, Q, C, R)
    # Cholesky factor of I + M and the two forward substitutions, written out because R is small (much faster in a batch)
    m = [[M[i * (i + 1) // 2 + j] + (1. if i == j else 0.) for j in range(i + 1)] for i in range(R)]
    nr, ly = n.unbind(-1), Ly[:, None].unbind(-1)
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
    logdet = ld + qm @ psi.log().transpose(1, 2)
    mean = muy[:, None] + (sn * sl).sum(-1)
    var = psiy[:, None] + (sl * sl).sum(-1)
    return quad - (sn * sn).sum(-1), logdet, mean, var


def _condition_blocks(mu, psi, L, muy, psiy, Ly, qx, qm):
    """The same quantities as _condition with few large operations instead of many small ones (faster on a GPU): the factors
    are eliminated one by one from the bordered matrix [[I + M, n, l], [n', 0, 0], [l', 0, 0]]; what is left is minus
    [n, l]' (I + M)^-1 [n, l], and the pivots give the determinant."""
    B, Q, P = qx.shape
    C, R = L.shape[1], L.shape[3]
    ip = 1 / psi
    LL = (L[..., :, None] * L[..., None, :] * ip[..., None, None]).permute(0, 2, 1, 3, 4).reshape(B, P, C * R * R)
    M = (qm @ LL).reshape(B, Q, C, R, R) + torch.eye(R, dtype=qx.dtype, device=qx.device)
    r = (qx[:, :, None] - mu[:, None]) * qm[:, :, None]
    rp = r * ip[:, None]
    n = (rp.transpose(1, 2) @ L).transpose(1, 2)                              # (B, Q, C, R)
    b = torch.stack((n, Ly[:, None].expand(B, Q, C, R)), -1)                  # (B, Q, C, R, 2)
    A = torch.cat((torch.cat((M, b), -1), torch.cat((b.transpose(-1, -2), b.new_zeros(B, Q, C, 2, 2)), -1)), -2)
    pv = []
    for _ in range(R):
        p, u = A[..., 0, 0], A[..., 1:, 0]
        pv.append(p); A = A[..., 1:, 1:] - u[..., :, None] * (u / p[..., None])[..., None, :]
    logdet = torch.stack(pv, -1).log().sum(-1) + qm @ psi.log().transpose(1, 2)
    return (r * rp).sum(-1) + A[..., 0, 0], logdet, muy[:, None] - A[..., 0, 1], psiy[:, None] - A[..., 1, 1]


def predictive(w, qx, qm):
    """Gaussian mixture of y given the surviving readings: log weights, means, variances (B, Q, 2 S C), log Q(x_S) (B, Q)."""
    d, ld, mean, var = factored(w, qx, qm); n = qm.sum(-1, keepdim=True)
    eps, tau = w.eps, w.tau
    if w.ls is None:
        a = w.logw[:, None] - .5 * (d + ld + n * LOG2PI)
    else:                                                                     # all sizes of a world share its factorization
        a = torch.cat([(w.logw + w.ls[..., i])[:, None] - .5 * (d / s ** 2 + ld + n * (LOG2PI + 2 * math.log(s))) for i, s in enumerate(SIZES)], -1)
        k = len(SIZES); mean = torch.cat([mean] * k, -1); var = torch.cat([s * s * var for s in SIZES], -1); eps, tau = torch.cat([eps] * k, -1), torch.cat([tau] * k, -1)
    e = [m.logw[:, None] + m.evidence(qx, qm) for m in w.mosaics]
    lz = torch.logsumexp(torch.cat([a] + e, -1), -1)
    lw = a - lz[..., None]; more = [m.answer(t - lz[..., None]) for m, t in zip(w.mosaics, e)]; also = lambda i: [t[i] for t in more]
    return (torch.cat((lw + torch.log1p(-eps)[:, None], lw + eps.log()[:, None], *also(0)), -1), torch.cat((mean, mean, *also(1)), -1),
            torch.cat((var, var + tau[:, None], *also(2)), -1), lz)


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


def mix_logcell(lw, mean, var, y, half):
    """Log probability of the reporting step [y - half, y + half], divided by its width: the mean density over the step. For a
    step much narrower than a component this is the density at y. Written with the scaled complementary error function, so
    that values and gradients stay finite in single precision for every distance and width."""
    sd = var.sqrt(); z = ((y[..., None] - mean) / sd).abs(); h = half[..., None] / sd; wide = h < .02
    hh = torch.where(wide, .02, h); inside = z < hh; r2 = math.sqrt(2)
    a = torch.where(inside, 0., z - hh); zo = torch.where(inside, hh, z); mills = lambda x: math.sqrt(math.pi / 2) * torch.special.erfcx(x / r2)
    out = -.5 * a * a - .5 * LOG2PI + torch.log(mills(a) - torch.exp(-2 * zo * hh) * mills(zo + hh))
    zi = torch.where(inside, z, 0.); inn = torch.log1p(-.5 * (torch.erfc((hh - zi) / r2) + torch.erfc((hh + zi) / r2)))
    exact = torch.where(inside, inn, out) - torch.log(2 * hh) - sd.log()
    return torch.logsumexp(lw + torch.where(wide, -.5 * (LOG2PI + var.log() + z * z), exact), -1)


# ------------------------------------------------------------------ the network that writes it
class Block(nn.Module):
    """Attention along the row (sensors of one instant), then along the column (one sensor over the window), then MLP. With
    pair features, every head of the column attention adds a learned linear function of the distances between two rows."""
    def __init__(self, d, heads, ff, pair=0):
        super().__init__()
        self.h = heads
        self.n1, self.n2, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.q1, self.o1 = nn.Linear(d, 3 * d, bias=False), nn.Linear(d, d, bias=False)
        self.q2, self.o2 = nn.Linear(d, 3 * d, bias=False), nn.Linear(d, d, bias=False)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Linear(ff, d))
        if pair:                                          # heads start as inverse-distance weights in their own column, y or the row
            self.pair = nn.Linear(pair, heads, bias=False)
            with torch.no_grad():
                w = torch.zeros(heads, pair); w[torch.arange(heads), torch.arange(heads) % 4] = -4.; w[:, 3] = 0.; self.pair.weight.copy_(w)

    def att(self, x, qkv, out, bias=None):
        N, T, d = x.shape
        q, k, v = qkv(x).reshape(N, T, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        return out(F.scaled_dot_product_attention(q, k, v, attn_mask=bias).transpose(1, 2).reshape(N, T, d))

    def bias(self, pr):
        """pr (B, c, T, n, pair) -> (B c, heads, T, n)"""
        return None if pr is None else self.pair(pr).permute(0, 1, 4, 2, 3).flatten(0, 1)

    def forward(self, t, pr=None):
        B, n, c, d = t.shape
        t = t + self.att(self.n1(t).reshape(B * n, c, d), self.q1, self.o1).reshape(B, n, c, d)
        u = self.n2(t).transpose(1, 2).reshape(B * c, n, d)
        t = t + self.att(u, self.q2, self.o2, self.bias(pr)).reshape(B, c, n, d).transpose(1, 2)
        return t + self.ff(self.n3(t))


PAIR = 5


def pairs(xa, ma, ya, xb, mb, yb):
    """Distances between rows a (B, T, P) and calibration rows b (B, n, P): for every column c (sensors, then the target) the
    logarithms of the distance in this column, in the target and over the whole row (one quarter per unit), whether both
    readings exist, and whether they are equal. -> (B, P + 1, T, n, 5)"""
    both = ma[:, :, None] * mb[:, None]                                        # (B, T, n, P)
    dx = (xa[:, :, None] - xb[:, None]).abs() * both; dy = (ya[:, :, None] - yb[:, None]).abs()
    lg = lambda g: ((g + 1e-3).log() / 4).clamp(-2, 1)
    row = ((dx * dx).sum(-1) / both.sum(-1).clamp_min(1)).sqrt()
    c = torch.cat((dx, dy[..., None]), -1); o = torch.cat((both, torch.ones_like(dy)[..., None]), -1); ex = lambda t: t[..., None].expand(c.shape)
    return torch.stack((lg(c) * o, ex(lg(dy)), ex(lg(row)), o, (c < 1e-6) * o), -1).permute(0, 3, 1, 2, 4)


def bounded(x, b):
    return b * torch.tanh(x / b)


def tail(p, s, v):
    """Tail probability in (0.002, 0.95) (about 0.08 at zero input) and extra variance around the anchor's residual variance."""
    return .002 + .948 * torch.sigmoid(p - 2.4), v * torch.exp(bounded(s + .7, 4.)) + 1e-6

class JointNet(nn.Module):
    def __init__(self, d=64, layers=3, heads=4, ff=128, K=2, extra=2, G=2, floor_y=1e-3, floor_x=1e-2,
                 use_local=True, use_repeat=True, use_global=True, use_value=True, knn=0, slide=0, sizes=False, pair=False, vote=False, mosaic=0, states=1):
        super().__init__()
        self.K, self.E, self.G, self.R = K, extra, G, 1 + K + extra
        self.slide = slide                                # number of observed rows towards which a local world can move
        self.floor_y, self.floor_x = floor_y, floor_x
        self.use = (use_global, use_local, use_repeat, use_value)
        self.vote = vote                                  # ablation: no shared factors, one Gaussian vote per sensor about the target
        self.knn = knn                                    # > 0: repeat worlds start at the distance to the knn-th nearest reading
        nf = 6 if slide else 5
        self.xcell = nn.Sequential(nn.Linear(nf, d), nn.GELU(), nn.Linear(d, d))
        self.ycell = nn.Sequential(nn.Linear(nf, d), nn.GELU(), nn.Linear(d, d))
        self.xcol = nn.Linear(4, d); self.ycol = nn.Linear(4, d)
        self.blocks = nn.ModuleList(Block(d, heads, ff, PAIR if pair else 0) for _ in range(layers)); self.pair, self.sizes = pair, sizes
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
        if slide:                                         # pointer from row to row, its temperature, and one scale per direction
            self.pq, self.pk, self.path = nn.Linear(2 * d, d, bias=False), nn.Linear(2 * d, d, bias=False), nn.Linear(2 * d, 1 + slide)
            nn.init.normal_(self.pq.weight, std=1e-3); nn.init.zeros_(self.path.weight); nn.init.zeros_(self.path.bias)
        if sizes:                                         # shares of the sizes of the global worlds and of the three kinds of row worlds
            self.sg, self.sr = nn.Linear(d, G * len(SIZES)), nn.Linear(2 * d, 3 * len(SIZES))
            for m in (self.sg, self.sr):
                nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
        self.miss = nn.Parameter(torch.tensor(1.))        # log variance added where a calibration reading is missing
        self.mosaic = mosaic                              # > 0: mosaic states; size of the vectors that choose the remembered rows
        if mosaic:                                        # states: number of mosaic states per calibration row; the further ones start wider
            self.memory = nn.ModuleList(nn.Module() for _ in range(states - 1))
            for h in (self, *self.memory):
                h.mq, h.mk, h.mqy, h.mky = (nn.Linear(d, mosaic, bias=False) for _ in range(4))
                h.mx, h.my, h.ms = nn.Linear(d, 4), nn.Linear(d, 6), nn.Linear(2 * d, 3)
                for m in (h.mx, h.my, h.ms):
                    nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
                for m in (h.mq, h.mqy):
                    nn.init.normal_(m.weight, std=1e-3)
            for h in self.memory:
                with torch.no_grad():
                    h.mx.bias.copy_(torch.tensor([-1., 1.5, -1., 1.])); h.my.bias.copy_(torch.tensor([-1., 1.5, .5, 1.5, 0., -1.]))

    def remember(self, h, b, t, bw, ny, vbar):
        """The mosaic states: which remembered values every sensor shows in the state of every calibration row."""
        sx, sy, sm = b['sx'], b['sy'], b['sm']; B, n, P = sx.shape; tx, ty = t[:, :, :P], t[:, :, P]; e = torch.cat((t.mean(2), ty), -1)
        s = h.ms(e); eye = torch.eye(n, dtype=torch.bool); far = -.5 * self.near[1].clamp_max(60.); rep = lambda same, on: (same * on).sum(1) / on.sum(1).clamp_min(1)
        c = h.mx(tx); same = ((sx[:, :, None] - sx[:, None]).abs() < 1e-6) & (sm[:, :, None] * sm[:, None] > 0) & ~eye[None, :, :, None]
        share = rep(same.any(2).float(), sm).mul(.9).add(.05)                    # closed-form share of the readings that repeat another one
        rho = torch.sigmoid(c[..., 0] + torch.logit(share)[:, None]); var = bw * torch.exp(bounded(c[..., 1], 5.)) + 1e-6
        A = (h.mq(tx).transpose(1, 2) @ h.mk(tx).permute(0, 2, 3, 1)) / math.sqrt(self.mosaic) + (far * torch.exp(bounded(s[..., 1:2], 2.)) - 1.)[:, None]
        A = torch.where(eye, c[..., 2].transpose(1, 2)[..., None] + 1.5, A); A = torch.where(sm.transpose(1, 2)[:, :, None] > 0, A, -1e4)
        A = torch.softmax(torch.cat((A, (c[..., 3].transpose(1, 2) - 2.5)[..., None]), -1), -1)
        z = h.my(ty); sh = ((sy[:, :, None] - sy[:, None]).abs() < 1e-6) & ~eye; o = rep(sh.any(2).float(), torch.ones_like(sy))[:, None].expand(B, n)
        Ay = h.mqy(ty) @ h.mky(ty).transpose(1, 2) / math.sqrt(self.mosaic) + far * torch.exp(bounded(s[..., 2:], 2.)) - 1.
        Ay = torch.softmax(torch.where(eye, z[..., 5:] + 1.5, Ay), -1)
        ly = torch.log_softmax(torch.stack((z[..., 0] + (.1 + o).log(), z[..., 1] + (1.1 - o).log(), z[..., 2] - 2.), -1), -1)
        vy = torch.stack((torch.full_like(sy, 1e-6), ny * torch.exp(bounded(z[..., 3], 6.)) + 1e-6, vbar[:, None] * torch.exp(bounded(z[..., 4] + .7, 4.)) + 1e-6), -1)
        return s[..., 0] + math.log(.15 / n), Mosaic(None, A[..., :-1], A[..., -1], sx * sm, rho * sm, var, step(sx, sm), Ay, sy, ly, vy)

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
        cx = [sx * sm, sm, xhat, ((sx - xhat) / psi[:, None].sqrt()).clamp(-6, 6) * sm, lg(gx) * sm]
        cy = [sy, yhat, ((sy - yhat) / vhat.sqrt()).clamp(-6, 6), .5 * vhat.log(), lg(gy)]
        if self.slide:
            self.near = self.neighbours(torch.where(sm > 0, sx, xhat), sy, sm)
            vx, vy = self.scatter(*self.near[:1], torch.where(sm > 0, sx, xhat), sy)
            cx.append(lg(vx.sqrt())); cy.append(lg(vy.sqrt()))
        cx, cy = torch.stack(cx, -1), torch.stack(cy, -1)
        cv = (D * D).sum(-1); tot = a['A'] ** 2 * a['vy'][:, None] + cv + psi
        fx = torch.stack((a['A'] * sq[:, None] / tot.sqrt(), cv / tot, .5 * psi.log(), sm.mean(1)), -1)
        fy = torch.stack((.5 * vhat.mean(1).log(), (gy < 1e-6).float().mean(1), sy.abs().amax(1) / 4,
                          torch.full_like(sq, n / 48.)), -1)
        self.gk = gk
        return cx, cy, fx, fy, Lx, psi, xhat, vhat.mean(1)

    @staticmethod
    def neighbours(c0, sy, sm):
        """Closed-form proximity of the calibration rows: weights (B, n, n) over the rows that differ from row i, with the
        distance to the third nearest of them as the scale, and the scaled squared distances."""
        n = sy.shape[1]
        both = sm[:, :, None] * sm[:, None]
        d2 = ((((c0[:, :, None] - c0[:, None]) ** 2) * both).sum(-1) + (sy[:, :, None] - sy[:, None]) ** 2) / (both.sum(-1) + 1)
        d2 = torch.where(d2 < 1e-7, 1e6, d2)                                   # the row itself and its exact repetitions
        d2 = d2 / d2.kthvalue(min(3, n - 1), -1, keepdim=True).values
        return torch.softmax(-.5 * d2, -1), d2

    @staticmethod
    def scatter(a, c0, sy):
        """Local second moments around every row, sum_j a_ij (z_j - z_i)^2, per sensor and for the target."""
        m2 = lambda z: (a @ (z * z) - 2 * z * (a @ z) + z * z).clamp_min(0)
        return m2(c0), m2(sy[..., None])[..., 0]

    def write(self, b):
        """Calibration window -> Worlds. The only place where the network runs."""
        sx, sy, sm, a = b['sx'], b['sy'], b['sm'], b['anc']
        B, n, P = sx.shape
        cx, cy, fx, fy, Lx, psi, xhat, vbar = self.features(b)
        t = torch.cat((self.xcell(cx) + self.xcol(fx)[:, None], (self.ycell(cy) + self.ycol(fy)[:, None])[:, :, None]), 2)
        pr = pairs(sx, sm, sy, sx, sm, sy) if self.pair else None
        for blk in self.blocks:
            t = blk(t, pr)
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
        parts, shares = [], []; nz = len(SIZES)
        if self.sizes:
            z0 = torch.tensor([.6, .3, .1]).log(); sr = torch.log_softmax(self.sr(torch.cat((t.mean(2), t[:, :, -1]), -1)).reshape(B, n, 3, nz) + z0, -1)
        if self.use[0]:
            G = self.G
            if self.sizes:
                shares.append(torch.log_softmax(self.sg(t.mean((1, 2))).reshape(B, G, nz) + z0, -1))
            mu = a['mx'][:, None] + sp[:, None] * col[:, :P, :G, 0].transpose(1, 2)
            own = psi + (a['D'][..., :self.K] ** 2).sum(-1) if self.vote else psi
            ps = own[:, None] * torch.exp(bounded(col[:, :P, :G, 1].transpose(1, 2) + torch.linspace(0, .7, G)[None, :, None], 4.)) + fl2x
            muy = a['my'][:, None] + sv[:, None] * col[:, P, :G, 0]
            py = .02 * vbar[:, None] * torch.exp(bounded(col[:, P, :G, 1], 6.)) + fl2y
            g = self.glob(t.mean((1, 2))).reshape(B, 3, G)
            Lw, Lyw = Lg[:, :, :G].transpose(1, 2), Lyg[:, :G]
            if self.vote:
                one = (torch.arange(self.R) == 0).float(); Lw, Lyw, py = Lw * one, Lyw * one, torch.full_like(py, fl2y)
            parts.append((g[:, 0] + math.log(.5 / G), mu, ps, Lw, muy, py, Lyw,
                          *tail(g[:, 1], g[:, 2], vbar[:, None])))
        c0 = torch.where(sm > 0, sx, xhat)
        extra = (1 - sm) * self.miss
        LR, LyR = Lg[:, :, self.G], Lyg[:, self.G]                             # shared by all row worlds
        base = psi[:, None]
        tl = self.tail(torch.cat((t.mean(2), t[:, :, -1]), -1))                # (B, n, 6)
        if self.slide:                                                         # paths from each row to other observed rows
            e = torch.cat((t.mean(2), t[:, :, -1]), -1); pth = self.path(e)    # (B, n, 1 + slide)
            a2 = torch.softmax(-.5 * self.near[1] * torch.exp(bounded(pth[..., :1], 2.)) + self.pq(e) @ self.pk(e).transpose(1, 2) / math.sqrt(sy.shape[-1]), -1)
            wt, j = a2.topk(self.slide, -1); ar = torch.arange(B)[:, None, None]
            amp = (wt + 1e-12).sqrt() * torch.exp(bounded(pth[..., 1:], 3.))   # (B, n, slide)
            Lp = ((c0[ar, j] - c0[:, :, None]) * amp[..., None]).transpose(2, 3)           # (B, n, P, slide)
            Lpy = (sy[ar[..., 0], j.reshape(B, -1)].reshape(B, n, -1) - sy[:, :, None]) * amp
            vx, vy = self.scatter(a2, c0, sy)
            both = lambda p, q: p * q / (p + q)                                # smooth minimum of two variances
            nx, ny = both(base, .1 * vx + fl2x), both(vbar[:, None], .1 * vy + fl2y)
        if self.use[1]:
            s = torch.exp(bounded(row[..., 3:3 + self.R], 3.)) * (.1 if self.slide else .5)     # (B, n, R)
            mu = c0 + sp[:, None] * cell[:, :, :P, 0]
            ps = (nx if self.slide else base) * torch.exp(bounded(cell[:, :, :P, 1] + extra, 5.)) + fl2x
            muy = sy + sv[:, None] * cell[:, :, P, 0]
            py = (ny if self.slide else .25 * vbar[:, None]) * torch.exp(bounded(cell[:, :, P, 1], 8.)) + fl2y
            lw = row[..., 0] + math.log(.35 / n)
            Ls, Lys = LR[:, None] * s[:, :, None], LyR[:, None] * s
            if self.slide:
                Ls, Lys = torch.cat((Ls, Lp), -1), torch.cat((Lys, Lpy), -1)
            parts.append((lw, mu, ps, Ls, muy, py, Lys, *tail(tl[..., 0], tl[..., 1], vbar[:, None])))
        if self.use[2]:
            s = torch.exp(bounded(row[..., 2:3], 5.)) * .1
            mu = c0 + sp[:, None] * cell[:, :, :P, 2]
            br = both(base, .02 * vx + fl2x) if self.slide else base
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
        if self.mosaic:
            bw = torch.where(sm > 0, torch.minimum((.5 * (self.gk if self.knn else sp[:, None])) ** 2 + 1e-4, psi[:, None]), psi[:, None])
            mos = [self.remember(h, b, t, bw, ny if self.slide else .25 * vbar[:, None], vbar) for h in (self, *self.memory)]; lm = torch.cat([l - math.log(len(mos)) for l, _ in mos], 1)
        if self.sizes:
            shares += [sr[:, :, i] for i in range(3) if self.use[1 + i]]
        if self.slide:                                                         # the other worlds do not use the paths
            pad = lambda L: L if L.shape[-1] == self.R + self.slide else F.pad(L, (0, self.slide))
            if self.use[1]:                                                    # the local worlds come last
                for v in (parts, shares)[:1 + self.sizes]:
                    v.append(v.pop(1 if self.use[0] else 0))
            parts = [(*q[:3], pad(q[3]), *q[4:6], pad(q[6]), *q[7:]) for q in parts]
        z = [torch.cat(v, 1) for v in zip(*parts)]
        c = n if self.slide and self.use[1] else 0; o = z[0].shape[1] - c
        ranks = tuple(x for x in ((o, self.R), (c, self.R + self.slide)) if x[0])
        if self.mosaic:
            lw = torch.log_softmax(torch.cat((z[0], lm), 1), -1); k = z[0].shape[1]; z[0] = lw[:, :k]; mos = tuple(m for _, m in mos)
            for i, m in enumerate(mos):
                m.logw = lw[:, k + i * n:k + (i + 1) * n]
        else:
            z[0] = torch.log_softmax(z[0], -1); mos = ()
        return Worlds(z[0], *z[1:], torch.cat(shares, 1) if self.sizes else None, ranks, mos)

    def forward(self, b, qx, qm):
        lw, m, v, lz = predictive(self.write(b), qx, qm)
        return (*escape(lw, m, v), lz)


# ------------------------------------------------------------------ scores of the predictive mixture
def absolute(m, s):
    """E|m + s N(0, 1)|"""
    z = m / s
    return s * math.sqrt(2 / math.pi) * torch.exp(-.5 * z * z) + m * torch.erf(z / math.sqrt(2))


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
