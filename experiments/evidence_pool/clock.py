"""A transformer with a clock: every row knows its instant, reads the earlier reports, and corrects its answer by the errors of the calibration rows near it in time."""
import math, torch
from torch import nn
from joint import bounded, escape, pairs, tail
from plain import PlainNet
from kriging import kriging
from bank import bank32
F = nn.functional; TF = 9; DAY, TIDE = 2 * math.pi / 24, 2 * math.pi / 12.4206; TAUS = (1.5, 6., 24., 96.)


def clock(ta, tb, query):
    """(B, T, n, TF): distance in time (hours, logarithm), side, and whether the row b is a report"""
    d = ta[:, :, None] - tb[:, None]; return torch.stack((((d.abs() + .1).log() / 4), (d > 1e-6).float(), (d < -1e-6).float(), query[:, None].expand(d.shape), torch.ones_like(d), torch.cos(DAY * d), torch.sin(DAY * d), torch.cos(TIDE * d), torch.sin(TIDE * d)), -1)


class ClockNet(PlainNet):
    def __init__(self, H=4, reports=True, d=128, heads=4, layers=4, krige=False, **k):
        super().__init__(d=d, heads=heads, layers=layers, **k); self.H, self.reports = H, reports
        self.tb = nn.ModuleList(nn.Linear(TF, heads, bias=False) for _ in range(layers)); self.tp = nn.Linear(TF, 1, bias=False)
        self.ta = nn.Linear(6, d); self.kq, self.kk, self.kt = nn.Linear(d, d, bias=False), nn.Linear(d, d, bias=False), nn.Linear(d, 3 * H); self.kout = nn.Linear(d, 3 * 2 * H)
        for m in (*self.tb, self.tp, self.ta, self.kt, self.kout): nn.init.zeros_(m.weight)
        self.krige = krige; self.kfun = bank32 if krige == 'bank32' else kriging      # the exact expert: the 22 kernels of kriging.py, or the 32 of bank.py
        if krige:                                                              # the exact expert: its answer is an input, and its kernels are further components
            self.kin = nn.Linear(9, d); self.kgate = nn.Linear(d, 4)
            for m in (self.kin, self.kgate): nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
            with torch.no_grad(): self.kgate.bias.copy_(torch.tensor([-.5, 0., 0., 0.]))
        nn.init.zeros_(self.ta.bias); nn.init.normal_(self.kq.weight, std=1e-3)
        with torch.no_grad():
            self.kt.bias.copy_(torch.tensor([math.log(t) for t in (TAUS * H)[:H]] + [0.] * 2 * H)); b = torch.zeros(3, 2 * H); b[1] = -1.; b[2] = -2.; self.kout.bias.copy_(b.reshape(-1))
            for m in self.tb: m.weight[:, 3] = -2.

    def forward(self, b, qx, qm):
        f, a = self.f, b['anc']; cx, cy, fx, fy, Lx, psi, xhat, vbar = f.features(b); B, Q, P = qx.shape; n = b['sx'].shape[1]; st, qt = b['st'], b['qt']; sx, sy, sm = b['sx'], b['sy'], b['sm']
        r = (qx - a['mx'][:, None]) * qm; LL = (Lx[..., :, None] * Lx[..., None, :]) / psi[..., None, None]; M = (qm @ LL.reshape(B, P, -1)).reshape(B, Q, 1 + self.K, 1 + self.K) + torch.eye(1 + self.K); cov = torch.linalg.inv(M)
        g = (cov @ torch.einsum('bqp,bpr->bqr', r / psi[:, None], Lx)[..., None])[..., 0]; sq = a['vy'].sqrt()[:, None]; yhat, vhat = a['my'][:, None] + sq * g[..., 0], a['vy'][:, None] * cov[..., 0, 0]; xh = a['mx'][:, None] + g @ Lx.transpose(1, 2)
        lg = lambda g: ((g + 1e-4).log() / 4).clamp(-3, 1); both = qm[:, :, None] * sm[:, None]; dx = (qx[:, :, None] - sx[:, None]).abs(); d2 = (dx * dx * both).sum(-1) / both.sum(-1).clamp_min(1) + 1e-7; d2 = d2 / d2.kthvalue(3, -1, keepdim=True).values
        w = torch.softmax(-.5 * d2, -1); c0 = torch.where(sm > 0, sx, xhat); q0 = torch.where(qm > 0, qx, xh); my = (w @ sy[..., None])[..., 0]
        cq = [qx * qm, qm, xh, ((qx - xh) / psi[:, None].sqrt()).clamp(-6, 6) * qm, lg((dx + 1e6 * (1 - both)).amin(2)) * qm, lg(((w @ (c0 * c0)) - 2 * q0 * (w @ c0) + q0 * q0).clamp_min(0).sqrt())]
        cqy = [yhat, .5 * vhat.log(), my, lg(((w @ (sy * sy)[..., None])[..., 0] - my * my).clamp_min(0).sqrt())]
        # the target just before and just after the instant of the row (its own value left out)
        T = torch.cat((st, qt), 1); res = sy - cy[..., 1]; D = T[:, :, None] - st[:, None]; own = torch.zeros(n + Q, n); own[:n] = torch.eye(n); near = []
        for s in (1, -1):
            e = torch.where((D * s >= 0) & (own < .5), (D * s), 1e9); v, j = e.min(-1); ok = (v < 1e8).float(); near += [sy.gather(1, j) * ok, res.gather(1, j) * ok, ((v.clamp_max(1e4) + .1).log() / 4)]
        near = self.ta(torch.stack(near, -1))
        if self.krige:
            KW, KM, KV, ev = self.kfun(b, qx, qm); p = KW.exp(); km = (p * KM).sum(-1); kv = (p * (KV + (KM - km[..., None]) ** 2)).sum(-1); ks = kv.sqrt(); far = (km - yhat) / vhat.sqrt()
            near = near + torch.cat((near.new_zeros(B, n, near.shape[-1]), self.kin(torch.stack((km, ks.log() / 2, far.clamp(-6, 6), ev, (p * KW).sum(-1) / 3, ((p * (KM - km[..., None]) ** 2).sum(-1) / kv).sqrt(), (kv / vhat).log().clamp(-12, 6) / 4, lg((qx[:, :, None] - sx[:, None]).abs().add(1e6 * (1 - both)).amin(2)).mul(qm).sum(-1) / qm.sum(-1).clamp_min(1), qm.mean(-1)), -1))), 1)
        qc, qy = f.xcell(torch.stack(cq, -1)), self.qcell(torch.stack(cqy, -1)); t = torch.cat((torch.cat((f.xcell(cx), qc), 1) + f.xcol(fx)[:, None], (torch.cat((f.ycell(cy), qy), 1) + f.ycol(fy)[:, None] + near)[:, :, None]), 2)
        ax, am, ay = torch.cat((sx, qx * qm), 1), torch.cat((sm, qm), 1), torch.cat((sy, yhat), 1); k = n + Q if self.reports else n; query = (torch.arange(k) >= n).float()[None].expand(B, k)
        pr = pairs(ax, am, ay, ax[:, :k], am[:, :k], ay[:, :k]); ck = clock(T, T[:, :k], query); shut = None
        if self.reports:                                                       # a report reads the sensors of earlier reports; the calibration rows read each other only
            see = (T[:, :, None] > T[:, None]) & (torch.arange(n + Q) >= n)[None, :, None]; see = torch.where(query[:, None] > 0, see & (b['alone'][:, None, None] < .5 if 'alone' in b else True), True); see = see[:, None].expand(B, P + 1, n + Q, k).clone(); see[:, P, :, n:] = False; see[:, :P, :, n:] &= qm.transpose(1, 2)[:, :, None] > 0; shut = torch.where(see, 0., -1e4)
        for i, blk in enumerate(self.blocks):
            t = self.block(blk, t, k, blk.pair(pr) + self.tb[i](ck)[:, None], shut)
        hq, hk = self.norm(t[:, n:, P]), self.norm(t[:, :n, P]); o = self.out(hq).reshape(B, Q, 3, self.M); s = vhat.sqrt()[..., None]
        # learned interpolation in time and over the rows: of the targets and of the errors
        dt = (qt[:, :, None] - st[:, None]).abs()[:, :, None]; kt = self.kt(hq)[..., None]; H = self.H; W = torch.softmax(-dt * torch.exp(-kt[:, :, :H].clamp(-2, 8)) + kt[:, :, H:2 * H] * torch.cos(DAY * dt) + kt[:, :, 2 * H:] * torch.cos(TIDE * dt) + torch.einsum('bqhd,bnhd->bqhn', self.kq(hq).reshape(B, Q, self.H, -1), self.kk(hk).reshape(B, n, self.H, -1)) / 8, -1)
        lt, le = torch.einsum('bqhn,bn->bqh', W, sy), torch.einsum('bqhn,bn->bqh', W, res) + yhat[..., None]; z = self.kout(hq).reshape(B, Q, 3, 2 * self.H)
        mean = torch.cat((yhat[..., None] + s * o[:, :, 0], torch.cat((lt, le), -1) + s * z[:, :, 0]), -1); var = vhat[..., None] * torch.exp(bounded(torch.cat((o[:, :, 1], z[:, :, 1]), -1), 10.)) + self.floor_y ** 2; lw = torch.log_softmax(torch.cat((o[:, :, 2], z[:, :, 2]), -1), -1)
        if self.krige:
            u = self.kgate(hq); gate = torch.stack((nn.functional.logsigmoid(-u[..., 0]), nn.functional.logsigmoid(u[..., 0])), -1); lw = torch.cat((lw + gate[..., :1], torch.log_softmax(KW * torch.exp(bounded(u[..., 3:], 2.)), -1) + gate[..., 1:]), -1); mean = torch.cat((mean, KM + ks[..., None] * u[..., 1:2]), -1); var = torch.cat((var, KV * torch.exp(bounded(u[..., 2:3], 3.)) + self.floor_y ** 2 * .01), -1)
        r = self.prow(hk); p = torch.log_softmax(self.pq(hq) @ self.pk(hk).transpose(1, 2) / math.sqrt(hk.shape[-1]) + r[..., 0][:, None] + self.tp(clock(qt, st, torch.zeros_like(st)))[..., 0], -1); g = self.pmix(hq) - 1.; eps, tau = tail(r[..., 2] + 1.5, r[..., 3], vbar[:, None]); py = 1e-5 * torch.exp(bounded(r[..., 1], 6.)) + self.floor_y ** 2; ex = lambda z: z[:, None].expand(B, Q, n)
        lw = torch.cat((lw + F.logsigmoid(-g), p + F.logsigmoid(g) + torch.log1p(-eps)[:, None], p + F.logsigmoid(g) + eps.log()[:, None]), -1); return escape(lw, torch.cat((mean, ex(sy), ex(sy)), -1), torch.cat((var, ex(py), ex(py + tau)), -1))

    @staticmethod
    def block(blk, t, k, bias, shut):
        B, T, c, d = t.shape; t = t + blk.att(blk.n1(t).reshape(B * T, c, d), blk.q1, blk.o1).reshape(B, T, c, d); u = blk.n2(t).transpose(1, 2).reshape(B * c, T, d); h = blk.h; q, key, v = blk.q2(u).reshape(B * c, T, 3, h, d // h).permute(2, 0, 3, 1, 4)
        m = bias.permute(0, 1, 4, 2, 3); m = (m if shut is None else m + shut[:, :, None]).flatten(0, 1); o = F.scaled_dot_product_attention(q, key[:, :, :k], v[:, :, :k], attn_mask=m).transpose(1, 2).reshape(B * c, T, d)
        t = t + blk.o2(o).reshape(B, c, T, d).transpose(1, 2); return t + blk.ff(blk.n3(t))


def adapt(model, state):
    """Weights of an earlier version: inputs and outputs that are new start at their initial values, new inputs at zero, so that the function stays the same"""
    own = model.state_dict(); new = []
    for k, v in own.items():
        if k not in state: new.append(k); continue
        s = state[k]
        if s.shape != v.shape:
            v = v.clone(); v[tuple(slice(0, n) for n in s.shape)] = s
            if v.dim() == 2 and s.shape[1] < v.shape[1]: v[:, s.shape[1]:] = 0
            own[k] = v; new.append(k + ' (larger)')
        else: own[k] = s
    model.load_state_dict(own); return new
