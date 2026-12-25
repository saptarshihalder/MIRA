"""The matched discriminative transformer: same blocks, same closed-form features, but each query row travels through the
network and the output head is free. Its head is a mixture density network whose location starts at the closed-form
prediction, plus one pointer component per calibration row that can repeat the target of that row, so both networks start
from the same knowledge and can express the same shapes. What it lacks is the tie: its gate is a free function of the
query instead of the evidence of a density."""
import math
import torch
from torch import nn
from joint import Block, JointNet, PAIR, bounded, escape, pairs, tail


class PlainBlock(Block):
    """Column attention reads the calibration rows only, so that queries cannot see each other."""
    def forward(self, t, n, pr=None):
        B, T, c, d = t.shape
        t = t + self.att(self.n1(t).reshape(B * T, c, d), self.q1, self.o1).reshape(B, T, c, d)
        u = self.n2(t).transpose(1, 2).reshape(B * c, T, d)
        h = self.h; N = B * c
        q, k, v = self.q2(u).reshape(N, T, 3, h, d // h).permute(2, 0, 3, 1, 4)
        o = nn.functional.scaled_dot_product_attention(q, k[:, :, :n], v[:, :, :n], attn_mask=self.bias(pr)).transpose(1, 2).reshape(N, T, d)
        t = t + self.o2(o).reshape(B, c, T, d).transpose(1, 2)
        return t + self.ff(self.n3(t))


class PlainNet(nn.Module):
    def __init__(self, d=64, layers=3, heads=4, ff=128, K=2, M=8, floor_y=1e-3, copy=True, near=False, pair=False):
        """near: every query also gets the local statistics that the joint network uses (distance to the nearest reading of each
        sensor, scatter of the nearest rows, their mean target); pair: the same distance-biased attention."""
        super().__init__()
        self.near, self.pair = near, pair
        self.f = JointNet(d=d, layers=1, heads=heads, ff=ff, K=K, extra=0, G=1, slide=int(near))      # reuse of its feature maps only
        del self.f.blocks, self.f.cell, self.f.row, self.f.col, self.f.glob, self.f.norm, self.f.miss, self.f.tail
        if near:
            del self.f.pq, self.f.pk, self.f.path
        self.K, self.M, self.floor_y = K, M, floor_y
        self.qcell = nn.Sequential(nn.Linear(4 if near else 2, d), nn.GELU(), nn.Linear(d, d))
        self.blocks = nn.ModuleList(PlainBlock(d, heads, ff, PAIR if pair else 0) for _ in range(layers))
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

    def forward(self, b, qx, qm, hidden=False):
        """hidden: also the state of every query, (B, Q, 2 d): its target cell and the mean of its sensor cells."""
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
        cq, cqy = [qx * qm, qm, xh, ((qx - xh) / psi[:, None].sqrt()).clamp(-6, 6) * qm, torch.zeros_like(qx)], [yhat, .5 * vhat.log()]
        if self.near:
            sx, sy, sm = b['sx'], b['sy'], b['sm']; lg = lambda g: ((g + 1e-4).log() / 4).clamp(-3, 1)
            both = qm[:, :, None] * sm[:, None]; dx = (qx[:, :, None] - sx[:, None]).abs()               # (B, Q, n, P)
            d2 = (dx * dx * both).sum(-1) / both.sum(-1).clamp_min(1) + 1e-7; d2 = d2 / d2.kthvalue(3, -1, keepdim=True).values
            w = torch.softmax(-.5 * d2, -1); c0 = torch.where(sm > 0, sx, xhat); q0 = torch.where(qm > 0, qx, xh)
            cq[4] = lg((dx + 1e6 * (1 - both)).amin(2)) * qm
            cq.append(lg(((w @ (c0 * c0)) - 2 * q0 * (w @ c0) + q0 * q0).clamp_min(0).sqrt()))
            my = (w @ sy[..., None])[..., 0]; cqy += [my, lg(((w @ (sy * sy)[..., None])[..., 0] - my * my).clamp_min(0).sqrt())]
        qc, qy = self.f.xcell(torch.stack(cq, -1)), self.qcell(torch.stack(cqy, -1))
        colx, coly = self.f.xcol(fx)[:, None], self.f.ycol(fy)[:, None]
        t = torch.cat((torch.cat((self.f.xcell(cx), qc), 1) + colx, (torch.cat((self.f.ycell(cy), qy), 1) + coly)[:, :, None]), 2)
        pr = None
        if self.pair:                                                  # distances of calibration and query rows to the calibration rows
            pr = pairs(torch.cat((b['sx'], qx * qm), 1), torch.cat((b['sm'], qm), 1), torch.cat((b['sy'], yhat), 1), b['sx'], b['sm'], b['sy'])
        for blk in self.blocks:
            t = blk(t, n, pr)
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
        out = escape(lw, mean, var)
        return (*out, torch.cat((hq, self.norm(t[:, n:, :P]).mean(2)), -1)) if hidden else out
