"""The writer with a clock. Time is one more coordinate that is always known: the density is Q(y, x | t), one mixture for all patterns, conditioned exactly as before.
   row worlds        every calibration row's worlds and mosaic state fade with the distance in time, at a rate the network writes
   bridge worlds     Gaussians of the deviations of all sensors and the target from their own interpolation in time: a sensor that is off its own course says by how much the target is"""
import math, torch
from torch import nn
from joint import Block, JointNet, LOG2PI, PAIR, SIZES, _condition, _condition_blocks, bounded, escape, factored, tail
from clock import DAY, TF, clock


class TimeBlock(Block):
    def __init__(self, d, heads, ff):
        super().__init__(d, heads, ff, PAIR); self.tb = nn.Linear(TF, heads, bias=False); nn.init.zeros_(self.tb.weight); self.ck = None

    def bias(self, pr):
        return (self.pair(pr) + self.tb(self.ck)[:, None]).permute(0, 1, 4, 2, 3).flatten(0, 1)


class ClockJoint(JointNet):
    def __init__(self, d=128, layers=4, heads=4, ff=256, H=4, bridge=True, fade=True, **k):
        super().__init__(d=d, layers=layers, heads=heads, ff=ff, slide=3, sizes=True, pair=True, mosaic=32, use_repeat=False, **k); self.H, self.on = H, (fade, bridge)
        self.blocks = nn.ModuleList(TimeBlock(d, heads, ff) for _ in range(layers)); self.fade = nn.Linear(2 * d, 9); self.bg = nn.Linear(d, H * (6 + len(SIZES))); self.bc = nn.Linear(d, H * (3 + self.K + self.E))
        for m in (self.fade, self.bg, self.bc): nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
        nn.init.normal_(self.bc.weight, std=1e-2)
        with torch.no_grad(): self.fade.bias.copy_(torch.tensor([-1.] * 3 + [1.] * 3 + [0.] * 3)); self.bg.bias.view(H, -1)[:, 0] = torch.tensor([-1., 1.1, 2.5, 4.])[:H]
        self.norm.register_forward_hook(lambda m, i, o: setattr(self, 'state', o))

    def features(self, b):
        self.maps = super().features(b); return self.maps

    def write(self, b):
        st = b['st']; ck = clock(st, st, torch.zeros_like(st))
        for m in self.blocks: m.ck = ck
        w = super().write(b); t = self.state; B, n, P = b['sx'].shape; e = torch.cat((t.mean(2), t[:, :, -1]), -1); f = self.fade(e); beta, rate = nn.functional.softplus(f[..., :3]), bounded(f[..., 3:6], 6.)      # (B, n, 3): value, local, mosaic worlds
        w.t = dict(st=st, day=f[..., 6:], beta=beta, tau=torch.exp(rate)); _, _, _, _, Lx, psi, _, vbar = self.maps; a = b['anc']; H = self.H
        g = self.bg(t.mean((1, 2))).reshape(B, H, -1); c = self.bc(t.mean(1)).reshape(B, P + 1, H, -1); sp, sv = psi.sqrt(), vbar.sqrt(); sc = torch.exp(bounded(c[..., 2:3 + self.K], 3.)); new = c[..., 3 + self.K:]
        w.t |= dict(tauh=torch.exp(bounded(g[..., 0], 7.)), near=torch.sigmoid(g[..., 1]), lw=g[..., 2] - 2.5 - math.log(H), gap=g[..., 3], ls=torch.log_softmax(g[..., 6:] + torch.tensor([.6, .3, .1]).log(), -1), keep=torch.sigmoid(c[..., 1] + 2.),
                    psi=(psi[..., None] * torch.exp(bounded(c[:, :P, :, 0], 5.)) + self.floor_x ** 2).transpose(1, 2), L=torch.cat((Lx[:, :, None] * sc[:, :P], new[:, :P] * sp[:, :, None, None]), -1).transpose(1, 2),
                    psiy=.1 * vbar[:, None] * torch.exp(bounded(c[:, P, :, 0], 6.)) + self.floor_y ** 2, Ly=torch.cat((torch.cat((a['vy'].sqrt()[:, None, None].expand(B, H, 1), torch.zeros(B, H, self.K)), -1) * sc[:, P], new[:, P] * sv[:, None, None]), -1), tail=tail(g[..., 4], g[..., 5], vbar[:, None]), z=torch.cat((b['sx'], b['sy'][..., None]), -1), m=torch.cat((b['sm'], torch.ones(B, n, 1)), -1)); return w

    def forward(self, b, qx, qm):
        lw, m, v, lz = answer(self, self.write(b), qx, qm, b['qt']); return (*escape(lw, m, v), lz)


def course(T, qt):
    """Interpolation in time of all columns at the instants qt (B, Q): (B, H, Q, P + 1), and the distance to the nearest calibration row"""
    z, m, st = T['z'], T['m'], T['st']; d = qt[:, :, None] - st[:, None]; far = d.abs(); W = torch.softmax(-far[:, None] / T['tauh'][..., None, None], -1); den = W @ m[:, None]; ker = (W @ (z * m)[:, None]) / den.clamp_min(1e-6)
    big = 1e9 * (1 - m[:, None]); x = d[..., None].expand(*d.shape, z.shape[-1]); lo, i = torch.where(x >= 0, x, 1e9).add(big).min(2); hi, j = torch.where(x < 0, -x, 1e9).add(big).min(2); g = lambda k: z[:, None].expand(-1, d.shape[1], -1, -1).gather(2, k[:, :, None])[:, :, 0]; u = torch.where(lo > 1e8, 1., torch.where(hi > 1e8, 0., lo / (lo + hi + 1e-9))); lin = (1 - u) * g(i) + u * g(j)
    n = T['near'][..., None, None]; return (n * lin[:, None] + (1 - n) * ker) * T['keep'].permute(0, 2, 1)[:, :, None], far.amin(-1)


def answer(self, w, qx, qm, qt):
    """log weights, means, variances of the target and log Q(x_S | t)"""
    T = w.t; B, Q, P = qx.shape; fade, bridge = self.on; dt = (qt[:, :, None] - T['st'][:, None])[..., None]; f = (-T['beta'][:, None] * torch.log1p(dt.abs() / T['tau'][:, None]) + T['day'][:, None] * (torch.cos(DAY * dt) - 1)) * float(fade); n = f.shape[2]; G = w.logw.shape[1] - 2 * n
    lw = w.logw[:, None] + torch.cat((f.new_zeros(B, Q, G), f[..., 0], f[..., 1]), -1); lm = [m.logw[:, None] + f[..., 2] for m in w.mosaics]; N = qm.sum(-1, keepdim=True); d, ld, mean, var = factored(w, qx, qm); size = lambda d, ld, ls, l: [l + ls[..., i] - .5 * (d / s ** 2 + ld + N * (LOG2PI + 2 * math.log(s))) for i, s in enumerate(SIZES)]
    a = [torch.cat(size(d, ld, w.ls[:, None], lw), -1)]; k = len(SIZES); M = [torch.cat([mean] * k, -1)]; V = [torch.cat([s * s * var for s in SIZES], -1)]; E = [torch.cat([w.eps] * k, -1)[:, None].expand(B, Q, -1)]; TA = [torch.cat([w.tau] * k, -1)[:, None].expand(B, Q, -1)]; norm = [lw, *lm]
    if bridge:
        C, gap = course(T, qt); near = ((gap + .1).log() / 4)[..., None]; lb = T['lw'][:, None] + T['gap'][:, None] * near; norm.append(lb); con = _condition_blocks if qx.is_cuda else _condition; r = [con(torch.zeros(B, 1, P), T['psi'][:, h:h + 1], T['L'][:, h:h + 1], torch.zeros(B, 1), T['psiy'][:, h:h + 1], T['Ly'][:, h:h + 1], qx - C[:, h, :, :P], qm) for h in range(self.H)]; d, ld, mean, var = (torch.cat(v, -1) for v in zip(*r)); mean = mean + C[..., P].transpose(1, 2)
        a.append(torch.cat(size(d, ld, T['ls'][:, None], lb), -1)); M.append(torch.cat([mean] * k, -1)); V.append(torch.cat([s * s * var for s in SIZES], -1)); e, t = T['tail']; E.append(torch.cat([e] * k, -1)[:, None].expand(B, Q, -1)); TA.append(torch.cat([t] * k, -1)[:, None].expand(B, Q, -1))
    a, M, V, E, TA = (torch.cat(v, -1) for v in (a, M, V, E, TA)); e = [l + m.evidence(qx, qm) for m, l in zip(w.mosaics, lm)]; lz = torch.logsumexp(torch.cat([a] + e, -1), -1); more = [m.answer(t - lz[..., None]) for m, t in zip(w.mosaics, e)]; also = lambda i: [t[i] for t in more]; l = a - lz[..., None]
    return torch.cat((l + torch.log1p(-E), l + E.log(), *also(0)), -1), torch.cat((M, M, *also(1)), -1), torch.cat((V, V + TA, *also(2)), -1), lz - torch.logsumexp(torch.cat(norm, -1), -1)
