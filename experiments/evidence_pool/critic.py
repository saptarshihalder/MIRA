"""Critics and readers trained on imagined readings.

A writer Q(x) (UPT) and a reader r(y | x) (a predictor that needs complete rows) give the tied answers
    q_S(y | x_S) = sum_m w_m r(y | x_S, u_m),   u_m ~ Q(u | x_S),   w_m proportional to exp g(x_S, u_m),
and the critic g is any real function of a completed row that is not told which readings are imagined: all answers are the conditionals of
Q(x) exp(g(x)) r(y | x) / Z. The best g is log p(x) / Q(x), the same for every pattern of lost sensors. It can be learned in three ways,
which are compared here on the same rows:
    rank    pick the real row among the imagined ones (noise-contrastive ranking);
    jepa    the weighted mean of the hidden states of the imagined rows should be the hidden state of the real row (regression in the
            space of the representation, as in joint-embedding predictive architectures);
    target  the weighted answer should give the true target a high probability.
With --tune the reader itself is trained as well, on the real rows and on the answers of the imagined ones.

    python critic.py --writer runs/n_any --reader runs/n_reader --out runs/c_any --steps 1500 --device cuda --dev
"""
import argparse, json, math, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
from torch import nn
import data
from complete import fill
from evaluate import load
from joint import crps, mix_logcell
from mosaic import snap, step
from train import query_masks, take


class Critic(nn.Module):
    def __init__(self, d=128, width=256):
        super().__init__(); self.net = nn.Sequential(nn.LayerNorm(2 * d), nn.Linear(2 * d, width), nn.GELU(), nn.Linear(width, width), nn.GELU(), nn.Linear(width, 1))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)

    def forward(self, h):
        return 8 * torch.tanh(self.net(h)[..., 0] / 8)                          # bounded: |g| <= 8


def load_critics(run):
    c = torch.load(Path(run) / 'critics.pt', weights_only=False, map_location='cpu'); out = {}
    for k, s in c['state'].items():
        out[k] = Critic(c['d']); out[k].load_state_dict(s); out[k].eval()
    return out


KINDS = {'rank': (1., 0., 0.), 'jepa': (0., 1., 0.), 'target': (0., 0., 1.), 'rank+jepa': (1., 1., 0.), 'all': (1., 1., 1.)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--writer', required=True); ap.add_argument('--reader', required=True); ap.add_argument('--out', required=True); ap.add_argument('--steps', type=int, default=1500); ap.add_argument('--samples', type=int, default=8)
    ap.add_argument('--batch', type=int, default=64); ap.add_argument('--queries', type=int, default=16); ap.add_argument('--lr', type=float, default=1e-3); ap.add_argument('--per-net', type=int, default=600); ap.add_argument('--reuse', type=int, default=3)
    ap.add_argument('--drop', default='any', choices=('any', 'one')); ap.add_argument('--split', default='full'); ap.add_argument('--seed', type=int, default=11); ap.add_argument('--device', default='cpu'); ap.add_argument('--threads', type=int, default=2); ap.add_argument('--dev', action='store_true')
    ap.add_argument('--tune', type=float, default=0., help='weight of the imagined rows in the training of the reader; 0 keeps it as it is'); ap.add_argument('--small-support', type=float, default=.25); a = ap.parse_args()
    if a.device != 'cpu':
        torch.set_default_device(a.device)
    torch.set_num_threads(a.threads); torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed); data.EXCLUDE_DEV = a.dev; nets = list(data.NETS); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    W, R = [load(r)[0].eval().to(a.device) for r in a.writer.split('+')][0], load(a.reader)[0].to(a.device); info = load(a.reader)[1]; d = R.norm.normalized_shape[0]
    C = {k: Critic(d) for k in KINDS}; par = [p for c in C.values() for p in c.parameters()]
    opt = torch.optim.AdamW([dict(params=par, lr=a.lr, weight_decay=1e-2)] + ([dict(params=[p for p in R.parameters()], lr=.2 * a.lr, weight_decay=1e-2)] if a.tune else []), betas=(.9, .98))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 100) * (.02 + .98 * .5 * (1 + math.cos(math.pi * min(1, s / a.steps))))); g = torch.Generator(device=a.device).manual_seed(a.seed)
    ahead = ProcessPoolExecutor(1); ask = lambda: ahead.submit(data.drawn, nets, a.split, a.per_net, int(rng.integers(2 ** 31)), 36 if rng.random() < a.small_support else data.NS, a.dev); nxt = ask(); log = open(out / 'log.txt', 'a'); t0 = time.time(); run = None; order, pos, uses, pl = None, 0, 0, None
    for s in range(a.steps):
        if pl is None or pos + a.batch > len(order):
            if pl is None or uses >= a.reuse:
                pl = data.attach_anchor(nxt.result()[0]); nxt = ask(); uses = 0
            order, pos, uses = rng.permutation(len(pl['sx'])), 0, uses + 1
        b = take(pl, torch.as_tensor(order[pos:pos + a.batch])); pos += a.batch; B, Q, M = a.batch, a.queries, a.samples
        q = torch.rand(B, data.NQ).argsort(1)[:, :Q]; ar = torch.arange(B)[:, None]; qx, qy, nat, qh = b['qx'][ar, q], b['qy'][ar, q], b['qnat'][ar, q], b['qh'][ar, q]
        k = torch.randint(1, 2 if a.drop == 'one' else 9, (B, Q)).float(); qm = query_masks(nat, k); P = qx.shape[-1]
        with torch.no_grad():
            w = W.write(b); X = torch.cat((fill(w, qx * nat, nat, 1, g), fill(w, qx * qm, qm, M, g)), 2); X = snap(X.reshape(B, Q * (M + 1), P), b, step(b['sx'], b['sm']))
        with torch.set_grad_enabled(a.tune > 0):
            l, mean, var, h = R(b, X, torch.ones_like(X), hidden=True)
        ex = lambda t: t[:, :, None].expand(B, Q, M + 1).reshape(B, -1); lp = mix_logcell(l, mean, var, ex(qy), ex(qh)).reshape(B, Q, M + 1); loss = 0.; note = {}
        H = h.detach().reshape(B, Q, M + 1, -1); hy = H[..., :d]; base = ((hy[:, :, 1:].mean(2) - hy[:, :, 0]) ** 2).sum(-1).mean(); LP = lp.detach()
        for n, (u, v, z) in KINDS.items():
            f = C[n](H); lw = torch.log_softmax(f[..., 1:], -1); rank = (torch.logsumexp(f, -1) - f[..., 0]).mean(); jepa = ((torch.einsum('bqm,bqmd->bqd', lw.exp(), hy[:, :, 1:]) - hy[:, :, 0]) ** 2).sum(-1).mean() / base; tgt = -torch.logsumexp(lw + LP[..., 1:], -1).clamp_min(-50).mean()
            loss = loss + u * rank + v * jepa + z * tgt; note[n] = torch.stack((rank, jepa, tgt)).detach()
        note['none'] = torch.stack((torch.tensor(math.log(M + 1)), torch.tensor(1.), -(torch.logsumexp(LP[..., 1:], -1) - math.log(M)).mean()))
        if a.tune:
            i = lambda t: t.reshape(B, Q, M + 1, -1)[:, :, 0].reshape(B * Q, -1); li, ix = i(l).topk(24, -1)
            real = -lp[..., 0].clamp_min(-50).mean() + crps(li - torch.logsumexp(li, -1, keepdim=True), i(mean).gather(-1, ix), i(var).gather(-1, ix), qy.reshape(-1)).clamp_max(10).mean(); ima = -(torch.logsumexp(lp[..., 1:], -1) - math.log(M)).clamp_min(-50).mean()
            loss = loss + real + a.tune * ima; note['tune'] = torch.stack((real, ima, ima)).detach()
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(par, 5.)
        if a.tune:
            torch.nn.utils.clip_grad_norm_(R.parameters(), 2.)
        opt.step(); sched.step(); run = note if run is None else {n: .98 * run[n] + .02 * v for n, v in note.items()}
        if (s + 1) % 100 == 0:
            t = f'{s + 1} {time.time() - t0:.0f}s ' + ' | '.join(f'{n} ' + ' '.join('%.4f' % x for x in v.tolist()) for n, v in run.items()); print(t, flush=True); print(t, file=log, flush=True)
    torch.save(dict(state={k: {n: v.cpu() for n, v in c.state_dict().items()} for k, c in C.items()}, d=d, args=vars(a)), out / 'critics.pt')
    if a.tune:
        torch.save(dict(state={k: v.cpu() for k, v in R.state_dict().items()}, model=info['model'], arch=info['arch'], args=vars(a), seconds=time.time() - t0), out / 'model.pt')
    ahead.shutdown(wait=False, cancel_futures=True); print('done', round(time.time() - t0), 's')


if __name__ == '__main__':
    main()
