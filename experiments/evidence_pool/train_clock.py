"""Training of the networks with a clock on the atlas (85% of the pools) and the seven first networks (15%); resumes from <out>.ck

    ATLAS=../../data_snapshots/atlas python train_clock.py kind steps batch d layers out.pt threads [start.pt] [rate] [seed]        kind: krige (reader), writer (density), clock, plain
"""
import sys, time, math, os, numpy as np, torch
DEV = os.environ.get('DEVICE', 'cpu')
if DEV != 'cpu': torch.set_default_device(DEV); torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
import data
from joint import crps, mix_logcell
from train import query_masks, take
from plain import PlainNet
from clock import ClockNet, adapt; import atlas_windows as atlas
from clockjoint import ClockJoint
def draw(net, split, n, rng, ns):
    """Half of the windows with the calibration between the reports, half with the calibration first -> readings, targets, mask, hours"""
    r = data.raw(net); V, nbr = r['V'], r['nbr']; t = r['ts'].astype('datetime64[s]'); win = np.timedelta64(data.NETS[net][0].NETS[net][4], 'D').astype('timedelta64[s]'); lo, hi = data.periods(net, split); span = (hi - lo - win).astype(int); X, Y, M, H = [], [], [], []
    while len(X) < n:
        s = lo + np.timedelta64(int(rng.random() * span), 's'); a, b = np.searchsorted(t, s), np.searchsorted(t, s + win); tgt = int(rng.choice(r['targets'])); idx = a + np.flatnonzero(~np.isnan(V[a:b, tgt]))
        if len(idx) < ns + 48: continue
        p = rng.choice(idx, ns + 48, replace=False); p = np.sort(p) if rng.random() < .5 else p; x = V[np.ix_(p, nbr[tgt])]; X.append(x); Y.append(V[p, tgt]); M.append(~np.isnan(x[:ns]) & (rng.random((ns, data.P)) > rng.choice([0, .2]))); H.append((t[p] - t[a]).astype(float) / 3600)
    return np.stack(X), np.stack(Y), np.stack(M), np.stack(H)
def pool(nets, split, per, rng, ns):
    z = [draw(n, split, per, rng, ns) for n in nets]; X, Y, M, H = (np.concatenate([a[i] for a in z]) for i in range(4)); d = data.standardize(X, Y, M, ns); h = np.concatenate([data.step(n, a[1][:, ns:]) / 2 for n, a in zip(nets, z)]); d['qh'] = h / d['yscale'][:, None]; d['st'], d['qt'], d['alone'] = H[:, :ns], H[:, ns:], np.zeros(len(H)); return data.attach_anchor(d)
if __name__ == '__main__':
    kind, steps, B, d, L, out, th = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6], int(sys.argv[7]); torch.set_num_threads(th); torch.manual_seed(1); SEED = int(sys.argv[10]) if len(sys.argv) > 10 else 1; torch.manual_seed(SEED); rng = np.random.default_rng(SEED); data.EXCLUDE_DEV = False; nets = list(data.NETS); Q = 24 if kind.startswith('writer') else 16
    LR = float(sys.argv[9]) if len(sys.argv) > 9 else 1e-3; arch = dict(d=d, layers=L, ff=2 * d, near=True, pair=True, heads=int(os.environ.get('HEADS', '4'))); model = PlainNet(**arch) if kind == 'plain' else ClockJoint(d=d, layers=L, ff=2 * d, bridge=kind == 'writer', fade=kind == 'writer') if kind.startswith('writer') else ClockNet(**arch, reports=kind != 'still', krige='bank32' if kind == 'krige32' else kind == 'krige')
    if kind.startswith('krige'): arch['krige'] = 'bank32' if kind == 'krige32' else True
    if len(sys.argv) > 8 and sys.argv[8] != 'none': print(adapt(model, torch.load(sys.argv[8] if sys.argv[8].endswith('.pt') else sys.argv[8] + '/model.pt', weights_only=False, map_location=DEV)['state']))
    ema = [p.detach().clone() for p in model.parameters()]
    dec = [p for p in model.parameters() if p.dim() > 1]; nod = [p for p in model.parameters() if p.dim() <= 1]; opt = torch.optim.AdamW([dict(params=dec, weight_decay=1e-2), dict(params=nod, weight_decay=0.)], lr=LR, betas=(.9, .98)); sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / max(100, steps // 60)) * (.02 + .98 * .5 * (1 + math.cos(math.pi * min(1, s / steps))))); t0 = time.time(); run = [None, None]; pl = None; pos = 0; order, uses = [], 0; import os; ck = out + '.ck'; first = 0
    if os.path.exists(ck):
        c = torch.load(ck, weights_only=False, map_location=DEV); model.load_state_dict(c['m']); opt.load_state_dict(c['o']); sch.load_state_dict(c['s']); [e.copy_(v) for e, v in zip(ema, c['e'])]; first = c['step']; rng = np.random.default_rng(SEED + first); torch.manual_seed(SEED + first); print('resumed at', first, flush=True)
    for step in range(first, steps):
        if pl is None or pos + B > len(order):
            if pl is None or uses >= 2: ns = 36 if rng.random() < .25 else 48; pl = pool(nets, 'full', 40, rng, ns) if rng.random() < .15 else atlas.pool(atlas.names(), 280, rng, ns); uses = 0
            order, pos, uses = rng.permutation(len(pl['sx'])), 0, uses + 1
        b = take(pl, torch.as_tensor(order[pos:pos + B])); pos += B; q = torch.where(b['alone'][:, None] > 0, torch.arange(48.).expand(B, 48), torch.rand(B, 48)).argsort(1)[:, :Q]; ar = torch.arange(B)[:, None]; b['qt'] = b['qt'][ar, q]; qx, qy, nat, qh = (b[k][ar, q] for k in ('qx', 'qy', 'qnat', 'qh')); u = torch.rand(B, Q); k = torch.where(u < .4, torch.randint(0, 2, (B, Q)), torch.randint(0, 10, (B, Q))).float(); qm = query_masks(nat, k)
        opt.zero_grad(); l, m, v, *z = model(b, qx * qm, qm); nll = -mix_logcell(l, m, v, qy, qh).clamp_min(-50).mean(); lk, i = l.topk(24, -1); f = lambda t: t.reshape(-1, t.shape[-1]); c = crps(f(lk - torch.logsumexp(lk, -1, keepdim=True)), f(m.gather(-1, i)), f(v.gather(-1, i)), qy.reshape(-1)).clamp_max(10).mean(); loss = nll + c + (.1 * (-z[0] / qm.sum(-1).clamp_min(1)).clamp_max(20).mean() if z else 0); assert torch.isfinite(loss), step; loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 2.); opt.step(); sch.step(); w = min(float(os.environ.get('EMA', '.998')), (step + 1) / (step + 10)); [e.mul_(w).add_(p.detach(), alpha=1 - w) for e, p in zip(ema, model.parameters())]
        run = [x if r is None else .98 * r + .02 * x for r, x in zip(run, (nll.item(), c.item()))]
        if (step + 1) % 50 == 0: print(kind, step + 1, 'nll %.3f crps %.4f' % tuple(run), f'{time.time() - t0:.0f}s', flush=True)
        if (step + 1) % int(os.environ.get('CKPT_EVERY', '250')) == 0 or step + 1 == steps: cpu = lambda d: {k: v.detach().cpu() for k, v in d.items()}; torch.save(dict(state=cpu({**model.state_dict(), **{k: e for (k, _), e in zip(model.named_parameters(), ema)}}), last=cpu(model.state_dict()), kind=kind, arch=arch, step=step + 1), out + '.tmp'); os.replace(out + '.tmp', out); torch.save(dict(m=model.state_dict(), o=opt.state_dict(), s=sch.state_dict(), e=ema, step=step + 1), ck + '.tmp'); os.replace(ck + '.tmp', ck)
