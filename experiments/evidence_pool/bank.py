"""Exact Gaussian-process experts over the surviving sensors and time, with the scale integrated out and every kernel weighted by its evidence on the calibration rows.
   K = l x'x/|S| + r exp(-|x-x'|^2/2|S|) + lt x'x/|S| exp(-dt/la) + sum_c c k_c(dt) + .01 + e I,   k_c: OU, Matern 3/2, daily and tidal rhythm with decay
The evidence equals the product of the one-step predictive densities in time order, so it rewards exactly the kernels that forecast this series well."""
import math, torch
E = torch.float64; S3 = math.sqrt(3); PER = dict(day=24., tide=12.4206)
def tk(kind, tau, dt):
    if kind == 'ou': return torch.exp(-dt / tau)
    if kind == 'm32': u = S3 * dt / tau; return (1 + u) * torch.exp(-u)
    return torch.exp(-2 * torch.sin(math.pi * dt / PER[kind]) ** 2 - dt / tau)
SENS = dict(s0=(0, 0, 0, 1.), s1=(1, 0, 0, 1.), s30=(30, 0, 0, 1.), s1r=(1, .3, 0, 1.), dyn=(1, 0, 1, 48.))
TIME = dict(t0=(), ou6=(('ou', .03, 6.),), ou30=(('ou', .3, 30.),), ou300=(('ou', 1., 300.),), ou3k=(('ou', 1., 3000.),), m12=(('m32', 1., 12.),), m60=(('m32', 1., 60.),), m300=(('m32', 1., 300.),),
            day=(('day', .3, 500.), ('ou', 1., 300.)), tide=(('tide', 1., 500.), ('ou', .3, 300.)), walk=(('ou', 1., 3000.), ('ou', .1, 3.)), mday=(('m32', 1., 300.), ('day', .3, 500.)))
NOISE = (1e-6, 1e-4, 3e-3, .03, .2)
ALL = [(s, t, e) for s in SENS for t in TIME for e in NOISE if not (s == 's0' and t == 't0')]
# 32 kernels chosen greedily on training windows of the atlas (clock_training/pick_bank.py): reports right after the calibration, between calibration rows, and later
SPECS32 = [('s1r', 'walk', 1e-06), ('s1r', 'm12', 0.003), ('s30', 'walk', 0.2), ('s1r', 'day', 0.003), ('s1r', 'walk', 0.2), ('s1', 'walk', 1e-06), ('s0', 'ou3k', 1e-06), ('s0', 'm60', 0.0001),
           ('s1r', 'm12', 0.2), ('s1r', 't0', 1e-06), ('s1', 'ou6', 1e-06), ('s0', 'walk', 1e-06), ('s0', 'tide', 1e-06), ('s0', 'ou3k', 0.0001), ('s1', 'ou300', 0.003), ('s0', 'tide', 0.03),
           ('s1r', 'day', 0.03), ('dyn', 'day', 0.03), ('s1', 'walk', 0.2), ('s0', 'day', 0.03), ('s1r', 'day', 0.2), ('s1', 'm12', 0.03), ('s30', 'mday', 0.2), ('s1r', 'm12', 1e-06),
           ('s1', 't0', 0.003), ('s30', 'm12', 0.03), ('s1', 'walk', 0.0001), ('s30', 'm12', 0.0001), ('s0', 'm300', 0.0001), ('s1', 'ou6', 0.2), ('s0', 'm300', 0.03), ('s1', 'm60', 0.003)]
def bank32(b, qx, qm):
    l, m, v, ev = bank(b, qx, qm, SPECS32); return l.float(), m.float(), v.float(), ev.float()
def full(b):
    a = b['anc']; r = (b['sx'] - a['mx'][:, None]) * b['sm']; D = torch.cat(((a['A'] * a['vy'].sqrt()[:, None])[..., None], a['D']), -1); psi = a['psi'].clamp_min(1e-4); M = torch.einsum('bnp,bpr,bps->bnrs', b['sm'], D / psi[..., None], D) + torch.eye(D.shape[-1]); f = torch.linalg.solve(M, torch.einsum('bnp,bpr->bnr', r / psi[:, None], D)[..., None])[..., 0]; return torch.where(b['sm'] > 0, b['sx'], a['mx'][:, None] + f @ D.transpose(1, 2))
@torch.no_grad()
def bank(b, qx, qm, specs=None, chunk=96, group=24, raw=False):
    """-> log weights, means, variances (B, Q, G) and the evidence per calibration row (B, Q); raw=True gives the unnormalized log evidence"""
    specs = specs or ALL; B, Q, P = qx.shape; n = b['sy'].shape[1]; sx, sy, st, qt = (v.to(E) for v in (full(b), b['sy'], b['st'], b['qt'])); mu = sy.mean(1); z = sy - mu[:, None]; tt = (st[:, :, None] - st[:, None]).abs(); tq = (st[:, None] - qt[:, :, None]).abs(); I = torch.eye(n, dtype=E)
    T = {}
    for s, t, e in specs:
        if t not in T:
            T[t] = (sum((c * tk(k, tau, tt) for k, c, tau in TIME[t]), torch.zeros_like(tt)) + .01, sum((c * tk(k, tau, tq) for k, c, tau in TIME[t]), torch.zeros_like(tq)) + .01, sum(c for _, c, _ in TIME[t]) + .01)
    q = qm.to(E); x = qx.to(E) * q; ib = torch.arange(B)[:, None].expand(B, Q).flatten(); iq = torch.arange(Q)[None].expand(B, Q).flatten(); out = []
    for a in range(0, B * Q, chunk):
        i, j = ib[a:a + chunk], iq[a:a + chunk]; w = q[i, j]; m = w.sum(-1).clamp_min(1); X = torch.cat((sx[i] * w[:, None], x[i, j][:, None]), 1); L = X @ X.transpose(1, 2) / m[:, None, None]; g = L.diagonal(dim1=1, dim2=2); R = torch.exp(-(g[:, :, None] + g[:, None] - 2 * L).clamp_min(0) / 2); res = []
        for c0 in range(0, len(specs), group):
            Ks, ks, os = [], [], []
            for s, t, e in specs[c0:c0 + group]:
                l, r, lt, la = SENS[s]; f, fq, f0 = T[t]; K = l * L[:, :n, :n] + f[i]; k = l * L[:, :n, n] + fq[i, j]; o = l * L[:, n, n] + f0 + r + e
                if r: K = K + r * R[:, :n, :n]; k = k + r * R[:, :n, n]
                if lt: K = K + lt * L[:, :n, :n] * torch.exp(-tt[i] / la); k = k + lt * L[:, :n, n] * torch.exp(-tq[i, j] / la); o = o + lt * L[:, n, n]
                Ks.append(K + e * I); ks.append(k); os.append(o)
            K, k, o = torch.stack(Ks, 1), torch.stack(ks, 1), torch.stack(os, 1); U, bad = torch.linalg.cholesky_ex(K); al = torch.cholesky_solve(torch.stack((z[i][:, None].expand_as(k), k), -1), U); quad = (z[i][:, None] * al[..., 0]).sum(-1).clamp_min(1e-12) + 1e-9
            W = -n / 2 * torch.log(quad) - U.diagonal(dim1=2, dim2=3).log().sum(-1); W = torch.where((bad == 0) & torch.isfinite(W), W, -1e9); Mn = mu[i][:, None] + (k * al[..., 0]).sum(-1); V = quad / (n - 2) * (o - (k * al[..., 1]).sum(-1)).clamp_min(1e-12)
            res.append((W, torch.nan_to_num(Mn), torch.nan_to_num(V, nan=1.)))
        out.append(tuple(torch.cat(v, 1) for v in zip(*res)))
    W, M, V = (torch.cat(v).reshape(B, Q, -1) for v in zip(*out)); ev = torch.logsumexp(W, -1) / n
    return (W if raw else torch.log_softmax(W, -1)), M.clamp(-50, 50), V.clamp(1e-10, 1e4), ev
