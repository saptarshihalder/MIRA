"""The matched discriminative transformer: same blocks, same closed-form features, but each query row travels through the
network and the output head is free. Its head is a mixture density network whose location starts at the closed-form
prediction, plus one pointer component per calibration row that can repeat the target of that row, so both networks start
from the same knowledge and can express the same shapes. What it lacks is the tie: its gate is a free function of the
query instead of the evidence of a density."""
import math
import torch
from torch import nn
from joint import Block, JointNet, bounded, escape, tail


class PlainBlock(Block):
    """Column attention reads the calibration rows only, so that queries cannot see each other."""
    def forward(self, t, n):
        B, T, c, d = t.shape
        t = t + self.att(self.n1(t).reshape(B * T, c, d), self.q1, self.o1).reshape(B, T, c, d)
        u = self.n2(t).transpose(1, 2).reshape(B * c, T, d)
        h = self.h; N = B * c
        q, k, v = self.q2(u).reshape(N, T, 3, h, d // h).permute(2, 0, 3, 1, 4)
        o = nn.functional.scaled_dot_product_attention(q, k[:, :, :n], v[:, :, :n]).transpose(1, 2).reshape(N, T, d)
        t = t + self.o2(o).reshape(B, c, T, d).transpose(1, 2)
        return t + self.ff(self.n3(t))


class PlainNet(nn.Module):
    def __init__(self, d=64, layers=3, heads=4, ff=128, K=2, M=8, floor_y=1e-3, copy=True):
        super().__init__()
        self.f = JointNet(d=d, layers=1, heads=heads, ff=ff, K=K, extra=0, G=1)      # reuse of its feature maps only
        del self.f.blocks, self.f.cell, self.f.row, self.f.col, self.f.glob, self.f.norm, self.f.miss, self.f.tail
        self.K, self.M, self.floor_y = K, M, floor_y
        self.qcell = nn.Sequential(nn.Linear(2, d), nn.GELU(), nn.Linear(d, d))
        self.blocks = nn.ModuleList(PlainBlock(d, heads, ff) for _ in range(layers))
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, 3 * M)
        nn.init.zeros_(self.out.weight)
        self.copy = copy
        if copy:                                          # pointer to the calibration rows: score, shift, noise, tail
            self.pq, self.pk = nn.Linear(d, d, bias=False), nn.Linear(d, d, bias=False)
            self.prow = nn.Linear(d, 4); self.pmix = nn.Linear(d, 1)
            for m in (self.prow, self.pmix):
                nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
        with torch.no_grad():
            b = torch.zeros(3, M); b[1] = torch.linspace(-2, 1, M); b[0] = torch.linspace(-.1, .1, M); self.out.bias.copy_(b.reshape(-1))

    def forward(self, b, qx, qm):
        cx, cy, fx, fy, Lx, psi, xhat, vbar = self.f.features(b)
        a = b['anc']; B, Q, P = qx.shape; n = b['sx'].shape[1]
        r = (qx - a['mx'][:, None]) * qm
        LL = (Lx[..., :, None] * Lx[..., None, :]) / psi[..., None, None]
        M = (qm @ LL.reshape(B, P, -1)).reshape(B, Q, 1 + self.K, 1 + self.K) + torch.eye(1 + self.K)
        cov = torch.linalg.inv(M)
        f = (cov @ torch.einsum('bqp,bpr->bqr', r / psi[:, None], Lx)[..., None])[..., 0]
        sq = a['vy'].sqrt()[:, None]
        yhat, vhat = a['my'][:, None] + sq * f[..., 0], a['vy'][:, None] * cov[..., 0, 0]
        xh = a['mx'][:, None] + f @ Lx.transpose(1, 2)
        z = torch.zeros_like(qx)
        qc = self.f.xcell(torch.stack((qx * qm, qm, xh, ((qx - xh) / psi[:, None].sqrt()).clamp(-6, 6) * qm, z), -1))
        qy = self.qcell(torch.stack((yhat, .5 * vhat.log()), -1))
        colx, coly = self.f.xcol(fx)[:, None], self.f.ycol(fy)[:, None]
        t = torch.cat((torch.cat((self.f.xcell(cx), qc), 1) + colx, (torch.cat((self.f.ycell(cy), qy), 1) + coly)[:, :, None]), 2)
        for blk in self.blocks:
            t = blk(t, n)
        hq = self.norm(t[:, n:, P])
        o = self.out(hq).reshape(B, Q, 3, self.M)
        s = vhat.sqrt()[..., None]
        mean = yhat[..., None] + s * o[:, :, 0]
        var = vhat[..., None] * torch.exp(bounded(o[:, :, 1], 10.)) + self.floor_y ** 2
        lw = torch.log_softmax(o[:, :, 2], -1)
        if self.copy:
            hk = self.norm(t[:, :n, P]); r = self.prow(hk)                                  # (B, n, 4)
            a = torch.log_softmax(self.pq(hq) @ self.pk(hk).transpose(1, 2) / math.sqrt(hk.shape[-1]) + r[..., 0][:, None], -1)
            g = self.pmix(hq) - 1.                                                          # share of the pointer, 0.27 at first
            eps, tau = tail(r[..., 2] + 1.5, r[..., 3], vbar[:, None])
            py = 1e-5 * torch.exp(bounded(r[..., 1], 6.)) + self.floor_y ** 2
            ex = lambda z: z[:, None].expand(B, Q, n)
            lw = torch.cat((lw + nn.functional.logsigmoid(-g), a + nn.functional.logsigmoid(g) + torch.log1p(-eps)[:, None],
                            a + nn.functional.logsigmoid(g) + eps.log()[:, None]), -1)
            mean = torch.cat((mean, ex(b['sy']), ex(b['sy'])), -1); var = torch.cat((var, ex(py), ex(py + tau)), -1)
        return escape(lw, mean, var)
