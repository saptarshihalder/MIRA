"""TabPFN-3.5 in the second test (PROTOCOL.md): its own answers, and the same frozen model as the reader of UPT.

    python tabpfn_second.py --panels second_panels --out results/second --nets usgs_ny_f        (needs the licence token TABPFN_TOKEN)
For every window TabPFN-3.5 is fitted once, in context, to the calibration table, and then answers all queries: with the lost readings
marked as missing (tabpfn), and with 16 imagined complete rows per query that the three writers draw (imagined_tabpfn). tied_tabpfn is the
average of the second with the density of the writers, that is, UPT with TabPFN-3.5 as its reader; untied_tabpfn averages the first with it.
Settings as in the first test: version 9.1.0, model v3.5, 8 ensemble members, random state 0. Every third target of a network is used.
--check: development windows with their own masks, compared with the stored outputs of TabPFN-3.5.
--own: only its own answers and their average with the writers (no imagined rows), which a processor can compute as well; --part 0/4: every fourth window;
--join <folder>: put the parts in this folder together, one file for each network in --out, where analyze_second.py reads them.
"""
import argparse, itertools, time
from pathlib import Path
import numpy as np
import torch
import data
from complete import fill
from evaluate import load, nested_masks, pool_worlds
from imagine import cell, prune
from joint import absolute, escape, predictive
from mosaic import snap, step
from score_second import LOST, W, distance, third
from train import take

NAMES = ('tabpfn', 'imagined_tabpfn', 'tied_tabpfn', 'untied_tabpfn', 'writer_all')
MIX = torch.tensor([[1., 0, 0], [0, 1., 0], [0, .5, .5], [.5, 0, .5], [0, 0, 1.]])                      # shares of: own answers, answers to imagined rows, density of the writers


def grouped(p, lo, hi, G=256):
    """A bar distribution (N, bars) as a mixture of G Gaussians: neighbouring bars are joined to groups of equal probability."""
    c = p.cumsum(-1); g = ((c - p / 2) * G).long().clamp(0, G - 1); mid, w = (lo + hi) / 2, hi - lo; add = lambda v: torch.zeros(len(p), G, dtype=p.dtype, device=p.device).scatter_add_(1, g, v)
    q = add(p); m = add(p * mid) / q.clamp_min(1e-30); v = add(p * (mid ** 2 + w ** 2 / 12)) / q.clamp_min(1e-30) - m ** 2; return q, torch.where(q > 0, m, 0.), torch.where(q > 0, v, 1.).clamp_min(1e-10)


def join(folder, out):
    for net in data.NETS:
        z = [np.load(f) for f in sorted(Path(folder).glob(f'tabpfn_{net}_[0-9]*.npz'))]; i = np.concatenate([v['index'] for v in z]); o = np.argsort(i); assert (i[o] == np.arange(len(i))).all(), net
        np.savez_compressed(Path(out) / f'tabpfn_{net}.npz', **{k: z[0][k] for k in ('systems', 'metrics', 'lost')}, keys=np.concatenate([v['keys'] for v in z])[o], scores=np.concatenate([v['scores'] for v in z])[o]); print(net, len(i), 'windows')


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--panels', default='second_panels'); ap.add_argument('--prefix', default='second_'); ap.add_argument('--nets', default=','.join(data.NETS)); ap.add_argument('--out', required=True); ap.add_argument('--every', type=int, default=3, help='3: every third target, as in score_second.py --third; otherwise every n-th window')
    ap.add_argument('--writers', default=','.join(W)); ap.add_argument('--samples', type=int, default=16); ap.add_argument('--limit', type=int, default=None); ap.add_argument('--check', action='store_true')
    ap.add_argument('--own', action='store_true'); ap.add_argument('--device', default='cuda'); ap.add_argument('--part', default='0/1'); ap.add_argument('--join', default=''); a = ap.parse_args()
    if a.join:
        return join(a.join, a.out)
    from tabpfn_colab import make_regressor
    D = a.device; out = Path(a.out); out.mkdir(parents=True, exist_ok=True); part, parts = map(int, a.part.split('/'))
    use = [i for i, r in enumerate(MIX.tolist()) if not (a.own and r[1])]; mix, names = MIX[use], [NAMES[i] for i in use]                          # without the answers to imagined rows
    reg = make_regressor(D, 'v3.5'); torch.set_default_device(D); J = [load(r)[0].eval().to(D) for r in a.writers.split(',')]; A = mix.to(D); need = [(e, f) for e, f in itertools.combinations_with_replacement(range(3), 2) if any(s[e] * s[f] for s in mix.tolist())]
    for net in a.nets.split(','):
        d = torch.load(Path(a.panels) / f'{a.prefix}{net}.pt', weights_only=False, map_location='cpu'); q = d['pool']; s = (third(q['keys']) if a.every == 3 else np.arange(0, q['n'], a.every))[:a.limit]; place = np.arange(len(s))[part::parts]; s = s[part::parts].tolist(); t = torch.as_tensor(s, device='cpu'); lost = tuple(d['conds']) if a.check else LOST
        p = data.panel_pool(d, t); mask = {k: torch.as_tensor(np.asarray(d['conds'][k])[s], dtype=torch.float32, device=D) for k in lost} if a.check or tuple(d['conds']) == LOST else nested_masks(p['qnat']); half = torch.as_tensor(data.step(net, q['qy'][t].double().numpy()) / 2, device=D).double(); O, t0 = [], time.time(); err = []
        for i, j in enumerate(s):
            b = take(p, slice(i, i + 1)); y0, X0 = q['sy'][j].double().numpy(), np.where(q['sm'][j].numpy() > 0, q['sx'][j].double().numpy(), np.nan)
            if np.ptp(y0) == 0:                                                # TabPFN-3.5 is undefined for a constant target
                O.append(np.full((len(lost), len(names), 4), np.nan, 'float32')); continue
            m = q['sm'][j].double().numpy(); n = m.sum(0).clip(1); x0 = q['sx'][j].double().numpy(); mean = (x0 * m).sum(0) / n; sd = np.maximum(np.sqrt((((x0 - mean) * m) ** 2).sum(0) / n), 1e-4 * (1 + np.abs(mean)))      # from the units of the network back to those of the panel
            w = pool_worlds([net_.write(b) for net_ in J]); g = torch.Generator(device=D).manual_seed(1000 + int(place[i])); h = step(b['sx'], b['sm']); own, seen, U = [], [], []
            for k in lost:
                qm = mask[k][i:i + 1]; own.append(np.where(qm[0].cpu().numpy() > 0, q['qx'][j].double().numpy(), np.nan)); U.append([v[0] for v in escape(*predictive(w, b['qx'], qm)[:3])])
                if a.own:
                    continue
                X = snap(fill(w, b['qx'], qm, a.samples, g).reshape(1, -1, data.P), b, h)[0].double().cpu().numpy() * sd + mean
                real = np.repeat(own[-1], a.samples, 0); seen.append(np.where(np.isnan(real), X, real))
            torch.set_default_device('cpu'); reg.fit(X0, y0); r = reg.predict(np.concatenate(own + seen), output_type='full'); torch.set_default_device(D)
            crit = r['criterion'].to(D).double(); lo = torch.as_tensor(r['logits'], device=D).double(); P = torch.softmax(lo, -1); Q = data.NQ; c, sy = float(p['yloc'][i]), float(p['yscale'][i]); y = q['qy'][j].double().to(D); B = (crit.borders - c) / sy; res = []
            for e, k in enumerate(lost):
                pt = (P[e * Q:(e + 1) * Q], P[e * Q:(e + 1) * Q] if a.own else P[len(lost) * Q + e * Q * a.samples:len(lost) * Q + (e + 1) * Q * a.samples].reshape(Q, a.samples, -1).mean(1)); yy = y[:, None] + half[i][:, None] * torch.tensor([-1., 0., 1.], dtype=torch.float64)
                F = [crit.cdf(torch.log(v.clamp_min(1e-300)), yy) for v in pt]; z, hz = b['qy'][0], (half[i] / sy).float(); u = [v[:, None] for v in U[e]]; cu = lambda v: (u[0][:, 0].exp() * .5 * torch.erfc((u[1][:, 0] - v[:, None]) / (2 * u[2][:, 0]).sqrt())).sum(-1)
                M = [tuple(v.float() for v in grouped(v, B[:-1], B[1:])) for v in pt] + [prune(*U[e], 256)]; ty = torch.stack([(q_ * absolute(z[:, None] - m_, v_.sqrt())).sum(-1) for q_, m_, v_ in M], -1); G = torch.zeros(Q, 3, 3)
                for f, l in need:
                    G[:, f, l] = G[:, l, f] = .5 * (ty[:, f] + ty[:, l] - distance(M[f], M[l], 16))
                prob = torch.stack([(v[:, 2] - v[:, 0]).float() for v in F] + [cell(*U[e], z, hz)], -1) @ A.T; cdf = torch.stack([v[:, 1].float() for v in F] + [cu(z)], -1) @ A.T
                mu = torch.stack([(q_ * m_).sum(-1) for q_, m_, _ in M[:2]] + [(U[e][0].exp() * U[e][1]).sum(-1)], -1) @ A.T; x = lambda v: v.double().mean(0)
                res.append(torch.stack((x(torch.einsum('se,nef,sf->ns', A, G, A)), x((mu - z[:, None]) ** 2), x(-prob.clamp_min(1e-12).log()), x(((cdf >= .05) & (cdf <= .95)).float())), -1).float().cpu().numpy())
                if a.check:                                                    # against the stored outputs: mean and log density of every query
                    l = crit(torch.log(pt[0].clamp_min(1e-300)), y).double().cpu().numpy(); err.append((np.abs(l - d['tabpfn_q'][f'e{k}_nll'][j]).max(), np.abs(crit.mean(torch.log(pt[0].clamp_min(1e-300))).cpu().numpy() - d['tabpfn_q'][f'e{k}_mean'][j]).max() / sy, res[-1][0, 0] / (d['tabpfn'][f'e{k}_crps'][j] / sy) - 1))
            O.append(np.stack(res))
            if (i + 1) % 100 == 0:
                print(net, i + 1, 'of', len(s), f'{time.time() - t0:.0f}s', flush=True)
        if a.check:
            v = np.array(err); print(net, 'windows', len(O), f'{(time.time() - t0) / len(O):.2f} s per window | largest difference of the log density {v[:, 0].max():.4f}, median {np.median(v[:, 0]):.5f}, of the mean {v[:, 1].max():.5f} | CRPS from groups / stored CRPS - 1: mean {v[:, 2].mean():+.5f}, largest {np.abs(v[:, 2]).max():.4f}', flush=True)
        np.savez_compressed(out / (f'tabpfn_{net}.npz' if parts == 1 else f'tabpfn_{net}_{part}.npz'), index=place, systems=np.array([n if n != 'writer_all' else 'writer_check' for n in names]), metrics=np.array(['crps', 'se', 'bin', 'cov']), lost=np.array(lost), keys=np.array([q['keys'][i] for i in s]), scores=np.stack(O)); print(net, len(s), 'windows', f'{time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
