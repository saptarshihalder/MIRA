"""Train the joint network (or a matched discriminative transformer) on source-period episodes of the seven networks.

    python train.py --out runs/dev_joint --split train --steps 1500
--split train: first 75% of each source period (design choices are made on the last 25%); --split full: final fits.
Query masks: the natural mask with k further observed sensors removed (never all). --drop one: k in {0, 1} (every
sensor pattern seen in training misses at most one sensor); --drop any: k = 0..8.
Loss: mean -log Q(y | surviving readings) + crps * mean CRPS + lam * mean(-log Q(surviving readings) / number of them);
the last term exists only for the joint network.
"""
import argparse, json, math, os, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
import data
import faults
from joint import JointNet, absolute, predictive, escape, mix_logpdf, mix_logcell, crps
import plain


def take(p, i):
    return {k: (take(v, i) if isinstance(v, dict) else v[i]) for k, v in p.items()}


def put(obj, path):
    """Write a file completely or not at all, so that a lost machine never leaves half a checkpoint."""
    tmp = path.with_suffix('.tmp')
    with open(tmp, 'wb') as f:
        torch.save(obj, f); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def query_masks(nat, k):
    """Remove k (B, Q) further observed sensors at random from nat (B, Q, P), keeping at least one."""
    r = torch.rand_like(nat) + 10 * (1 - nat)
    rank = r.argsort(-1).argsort(-1)
    k = torch.minimum(k, (nat.sum(-1) - 1).clamp_min(0))
    return nat * (rank >= k[..., None])


def false_readings(b, qx, nat):
    """Silent faults of the five kinds of faults.py for queries that are seen one by one: 0 to 3 sensors of a window fail at an instant that is
    uniform over the window, so that each of them is faulty at a query with chance 1/2. Nothing tells the network about them."""
    B, Q, P = qx.shape; u = lambda: torch.rand(B, Q, P); s = torch.where(u() < .5, -1., 1.); kind = torch.randint(0, 5, (B, Q, P))
    bad = (u().argsort(-1).argsort(-1) < torch.randint(0, 4, (B, Q, 1))) & (u() < .5) & (nat > 0)
    old = (torch.rand(B, Q, b['sx'].shape[1], P) + 10 * (1 - b['sm'][:, None])).argmin(2)                         # an earlier reading of the sensor
    z = torch.stack((b['sx'].gather(1, old), qx + s * (1 + 2 * u()), qx + s * (.05 + .15 * u()) * (data.NQ * (u() - u()).abs()).ceil(),
                     qx + (1 + u()) * torch.randn(B, Q, P), qx + (u() < 1 / 3) * s * (3 + 7 * u())), -1)
    return torch.where(bad, z.gather(-1, kind[..., None])[..., 0].clamp(-20, 20), qx)


def failing(x, when, ns, rng):
    """Silent faults of the five kinds of faults.py that begin at any instant of a window: 0 to 5 sensors are false from then on, in the calibration rows (the first ns) and in the queries."""
    return faults.whole(x.astype(float), when, ns, int(rng.integers(6)), int(rng.integers(2 ** 31)))[0]


def answer(model, p, qx, qm):
    """(log weights, means, variances) of y for queries (B, Q, P), and log Q(x_S) if the model has one."""
    if isinstance(model, JointNet):
        return model(p, qx, qm)
    return (*model(p, qx, qm), None)


@torch.no_grad()
def validate(model, p, drops=(0, 3, 6), chunk=20, full=False, dtype=torch.float32):
    """Per-episode scores {drop: {metric: (n,)}} in standardized target units under fixed random masks."""
    model.eval(); n, Q, P = p['qx'].shape
    out = {}
    for e in drops:
        g = torch.Generator().manual_seed(100 + e)
        r = torch.rand(n, Q, P, generator=g, device='cpu').to(p['qnat']) + 10 * (1 - p['qnat'])
        rank = r.argsort(-1).argsort(-1)
        k = torch.minimum(torch.full((n, Q), float(e)), (p['qnat'].sum(-1) - 1).clamp_min(0))
        qm = p['qnat'] * (rank >= k[..., None])
        out[e] = score(model, p, qm, chunk, full, dtype)
    model.train()
    return out


@torch.no_grad()
def score(model, p, qm, chunk=20, full=False, dtype=torch.float32):
    n, Q, P = p['qx'].shape
    acc = {}
    for a in range(0, n, chunk):
        i = slice(a, min(n, a + chunk)); b = take(p, i)
        if isinstance(model, JointNet):
            w = model.write(b).to(dtype)
            lw, m, v = escape(*predictive(w, b['qx'].to(dtype), qm[i].to(dtype))[:3])
        else:
            lw, m, v = (t.to(dtype) for t in model(b, b['qx'], qm[i]))
        y = b['qy'].to(dtype); B = y.shape[0]
        mean = (lw.exp() * m).sum(-1)
        r = dict(nll=-mix_logpdf(lw, m, v, y), se=(mean - y) ** 2)
        if full:
            f = lambda t: t.reshape(B * Q, -1)
            l, j = lw.topk(min(32, lw.shape[-1]), -1); l = l - torch.logsumexp(l, -1, keepdim=True)
            r['crps'] = crps(f(l), f(m.gather(-1, j)), f(v.gather(-1, j)), y.reshape(-1)).reshape(B, Q)
            cdf = (lw.exp() * .5 * (1 + torch.erf((y[..., None] - m) / (2 * v).sqrt()))).sum(-1)
            r['cov'] = ((cdf >= .05) & (cdf <= .95)).to(dtype)
        for k, t in r.items():
            acc.setdefault(k, []).append(t.mean(1))
    return {k: torch.cat(v).double().cpu().numpy() for k, v in acc.items()}


def summary(res, net, nets):
    s = {}
    for e, d in res.items():
        s[e] = {m: [round(float(v[net == i].mean()), 4) for i in range(len(nets))] + [round(float(v.mean()), 4)] for m, v in d.items()}
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True); ap.add_argument('--model', default='joint', choices=('joint', 'plain'))
    ap.add_argument('--split', default='train', choices=('train', 'full')); ap.add_argument('--steps', type=int, default=1500)
    ap.add_argument('--batch', type=int, default=32); ap.add_argument('--queries', type=int, default=16)
    ap.add_argument('--lr', type=float, default=1e-3); ap.add_argument('--lam', type=float, default=.1)
    ap.add_argument('--crps', type=float, default=1.); ap.add_argument('--drop', default='any', choices=('any', 'one', 'none')); ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--threads', type=int, default=6); ap.add_argument('--micro', type=int, default=2, help='gradient accumulation: same step, less memory'); ap.add_argument('--per-net', type=int, default=300)
    ap.add_argument('--reuse', type=int, default=2); ap.add_argument('--val-every', type=int, default=500)
    ap.add_argument('--arch', default='{}'); ap.add_argument('--nets', default='all'); ap.add_argument('--small-support', type=float, default=.25)
    ap.add_argument('--device', default='cpu'); ap.add_argument('--val-n', type=int, default=40)
    ap.add_argument('--cell', type=int, default=0, help='1: likelihood of the reporting step that holds the target instead of the density at the target')
    ap.add_argument('--dev', action='store_true', help='keep the targets of the development windows out of training')
    ap.add_argument('--later', action='store_true', help='calibration rows before the queries: the instants of a window are divided in the order of time instead of at random')
    ap.add_argument('--silent', action='store_true', help='some readings of the queries are false, and nothing tells the network which')
    ap.add_argument('--failing', action='store_true', help='sensors fail at any instant of a window: readings of the calibration rows and of the queries are false from then on')
    ap.add_argument('--start', default='', help='a trained network of the same shape whose weights are the starting point')
    ap.add_argument('--teacher', default='', help='run+run: trained networks that see every row complete; the network also learns to predict their answer from the surviving readings')
    ap.add_argument('--distill', type=float, default=.5, help='share of the answers of the teacher in the target loss'); ap.add_argument('--draws', type=int, default=8)
    a = ap.parse_args()
    if a.device != 'cpu':
        torch.set_default_device(a.device)
    data.EXCLUDE_DEV = a.dev; ahead = ProcessPoolExecutor(1) if a.device != 'cpu' else None; nxt = None
    torch.set_num_threads(a.threads); torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    nets = list(data.NETS) if a.nets == 'all' else a.nets.split(',')
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    arch = json.loads(a.arch)
    model = (JointNet if a.model == 'joint' else plain.PlainNet)(**arch); T = []
    if a.start:
        model.load_state_dict(torch.load(Path(a.start) / 'model.pt', weights_only=False, map_location=a.device)['state'])
    if a.teacher:
        from evaluate import load, predict
        T = [load(r)[0].eval().to(a.device).requires_grad_(False) for r in a.teacher.split('+')]
    dec = [p for p in model.parameters() if p.dim() > 1]; nod = [p for p in model.parameters() if p.dim() <= 1]
    opt = torch.optim.AdamW([dict(params=dec, weight_decay=1e-2), dict(params=nod, weight_decay=0.)], lr=a.lr, betas=(.9, .98))
    warm = 100
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * (.02 + .98 * .5 * (1 + math.cos(math.pi * min(1, s / a.steps)))))
    val = data.pool(nets, 'val', a.val_n, 777) if a.split == 'train' else None
    log = open(out / 'log.txt', 'a')
    def say(*x):
        print(*x, flush=True); print(*x, file=log, flush=True)
    say(json.dumps(vars(a)), 'parameters', sum(p.numel() for p in model.parameters()))
    if val is not None:
        say(0, json.dumps(summary(validate(model, val, full=True), val['net'].cpu().numpy(), nets)))
    first, el = 0, 0.
    ck = out / 'ckpt.pt'
    if ck.exists():
        c = torch.load(ck, weights_only=False, map_location=a.device); model.load_state_dict(c['m']); opt.load_state_dict(c['o']); sched.load_state_dict(c['s'])
        first, el = c['step'], c['el']; rng = np.random.default_rng(a.seed + 1000 + first)
    t0, run, runx, pl, order, pos, uses = time.time() - el, None, None, None, None, 0, 0
    for step in range(first, a.steps):
        if pl is None or pos + a.batch > len(order):
            if pl is None or uses >= a.reuse:
                def ask():
                    ns = 36 if rng.random() < a.small_support else data.NS
                    return nets, a.split, a.per_net, int(rng.integers(2 ** 31)), ns, a.dev, a.later, failing if a.failing else None
                if ahead is None:
                    pl = data.attach_anchor(data.drawn(*ask())[0])
                else:                                                          # the next set of windows is drawn while this one is used
                    nxt = nxt or ahead.submit(data.drawn, *ask())
                    pl = data.attach_anchor(nxt.result()[0]); nxt = ahead.submit(data.drawn, *ask())
                uses = 0
            order, pos, uses = rng.permutation(len(pl['sx'])), 0, uses + 1
        b = take(pl, torch.as_tensor(order[pos:pos + a.batch])); pos += a.batch
        B = a.batch
        q = torch.rand(B, data.NQ).argsort(1)[:, :a.queries]; ar = torch.arange(B)[:, None]
        qx, qy, nat, qh = b['qx'][ar, q], b['qy'][ar, q], b['qnat'][ar, q], b['qh'][ar, q]
        u = torch.rand(B, a.queries)
        k = {'any': torch.where(u < .4, torch.randint(0, 2, (B, a.queries)), torch.randint(0, 9, (B, a.queries))),
             'one': torch.randint(0, 2, (B, a.queries)), 'none': torch.zeros(B, a.queries, dtype=torch.long)}[a.drop].float()
        qm = query_masks(nat, k); qx = false_readings(b, qx, nat) if a.silent else qx
        if T:                                                                  # targets drawn from the answer of the teacher to the complete row
            with torch.no_grad():
                l, m, v = predict(T, b, qx, nat); i = torch.multinomial(l.exp().reshape(-1, l.shape[-1]), a.draws, replacement=True).reshape(B, a.queries, -1)
                ty = m.gather(-1, i) + v.gather(-1, i).sqrt() * torch.randn(i.shape)
        opt.zero_grad(set_to_none=True); step_nll = step_x = 0.
        for c in torch.arange(B).chunk(a.micro):
            r = slice(int(c[0]), int(c[-1]) + 1); share = len(c) / B
            lw, m, v, lz = answer(model, take(b, r), qx[r] * qm[r], qm[r])
            nll = -mix_logcell(lw, m, v, qy[r], qh[r]) if a.cell else -mix_logpdf(lw, m, v, qy[r])
            loss = nll.clamp_max(50).mean()
            if T:
                ex = lambda t: t[:, :, None].expand(-1, -1, a.draws, *t.shape[2:]).flatten(1, 2)
                loss = (1 - a.distill) * loss - a.distill * mix_logcell(ex(lw), ex(m), ex(v), ty[r].flatten(1), ex(qh[r])).clamp_min(-50).mean()
            if a.crps:                                                      # CRPS of the 24 heaviest components
                l, i = lw.topk(min(24, lw.shape[-1]), -1); f = lambda t: t.reshape(-1, t.shape[-1]); q3 = f(l - torch.logsumexp(l, -1, keepdim=True)), f(m.gather(-1, i)), f(v.gather(-1, i))
                c = crps(*q3, qy[r].reshape(-1))
                if T:                                                       # the term that does not depend on the target is the same for the drawn targets
                    d = lambda y: (q3[0].exp()[:, None] * absolute(y[..., None] - q3[1][:, None], q3[2][:, None].sqrt())).sum(-1); c = c + a.distill * (d(ty[r].reshape(-1, a.draws)).mean(1) - d(qy[r].reshape(-1, 1))[:, 0])
                loss = loss + a.crps * c.clamp_max(10).mean()
            xn = (-lz / qm[r].sum(-1).clamp_min(1)).clamp_max(20).mean() if lz is not None else torch.zeros(())
            if a.lam and lz is not None:
                loss = loss + a.lam * xn
            if not torch.isfinite(loss):
                raise FloatingPointError(step)
            (loss * share).backward(); step_nll += nll.mean().item() * share; step_x += xn.item() * share
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.); opt.step(); sched.step()
        run = step_nll if run is None else .98 * run + .02 * step_nll
        runx = step_x if runx is None else .98 * runx + .02 * step_x
        if (step + 1) % 100 == 0:
            say(step + 1, f'nll {run:.4f} x {runx:.4f} {time.time() - t0:.0f}s')
        if (step + 1) % a.val_every == 0:
            if val is not None:
                say(step + 1, json.dumps(summary(validate(model, val, full=True), val['net'].cpu().numpy(), nets)))
            put(dict(m=model.state_dict(), o=opt.state_dict(), s=sched.state_dict(), step=step + 1, el=time.time() - t0), ck)
    put(dict(state={k: v.cpu() for k, v in model.state_dict().items()}, model=a.model, arch=arch, args=vars(a), seconds=time.time() - t0), out / 'model.pt')
    if ck.exists():
        ck.unlink()
    say('done', round(time.time() - t0), 's')


if __name__ == '__main__':
    main()
