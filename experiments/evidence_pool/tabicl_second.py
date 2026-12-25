"""TabICLv2 on the windows of the second test, as itself and as the reader of UPT. Added after the scoring, because TabPFN-3.5 could not be run
(PROTOCOL.md); nothing was chosen from the outcome.

    python tabicl_second.py --nets usgs_ny_f --part 0/2 --device cuda --out results/second/tabicl_usgs_ny_f_0.npz      (needs the package tabicl 2.2.1)
    python tabicl_second.py --summary results/second --out results/second/tabicl.json
TabICLv2 (Qu et al. 2026) is an openly available foundation model for tables with 28.5 million weights. For every window of every third target
of a network it receives the calibration table as its context, once, and then answers all queries, each with 999 quantiles:
    tabicl            with the missing readings marked as missing; its own default replaces them by the means of the calibration table
    imagined_tabicl   with 16 imagined complete rows per query that the three writers of UPT draw, answers averaged
    tied_tabicl       the average of the second with the density of the writers, that is, UPT with TabICLv2 as its reader
writer_check is the density of the writers alone, which must agree with the scores of score_second.py. Windows with a constant calibration
target are left out, as for TabPFN-3.5.
"""
import argparse, json, time, warnings
from pathlib import Path
import numpy as np
import torch
import data
import readers
from complete import fill
from evaluate import load, nested_masks, pool_worlds
from imagine import prune
from joint import absolute, escape, predictive
from mosaic import snap, step
from score_second import LOST, W, distance, third
from train import take

NAMES = ('tabicl', 'imagined_tabicl', 'tied_tabicl', 'writer_check'); MET = ('crps', 'se', 'bin', 'cov')


def spread(x):
    """E|X - X'| of the empirical distributions of the rows of x (Q, N)."""
    x = np.sort(x, 1); n = x.shape[1]; return 2 * ((2 * np.arange(1, n + 1) - n - 1) * x).sum(1) / n ** 2


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--panels', default='second_panels'); ap.add_argument('--nets', default='usgs_ny_f', help='one network'); ap.add_argument('--out', required=True); ap.add_argument('--part', default='0/1'); ap.add_argument('--writers', default=','.join(W)); ap.add_argument('--samples', type=int, default=16); ap.add_argument('--limit', type=int, default=None); ap.add_argument('--device', default='cpu'); ap.add_argument('--summary', default=''); a = ap.parse_args()
    if a.summary:
        return summary(a)
    warnings.filterwarnings('ignore'); torch.set_num_threads(1); readers.DEVICE = D = a.device; torch.set_default_device(D); J = [load(r)[0].eval().to(D) for r in a.writers.split(',')]; net = a.nets; num = lambda v: v.double().cpu().numpy(); d = torch.load(Path(a.panels) / f'second_{net}.pt', weights_only=False, map_location='cpu'); q = d['pool']; k0, n0 = map(int, a.part.split('/')); every = third(q['keys']); s = every[k0::n0][:a.limit].tolist(); place = {int(v): i for i, v in enumerate(every)}
    t = torch.as_tensor(s, device='cpu'); p = data.panel_pool(d, t); mask = {k: torch.as_tensor(np.asarray(d['conds'][k])[s], dtype=torch.float32, device=D) for k in LOST} if tuple(d['conds']) == LOST else nested_masks(p['qnat']); O, t0, m16 = [], time.time(), a.samples
    for i, j in enumerate(s):
        b = take(p, slice(i, i + 1)); y0, X0 = q['sy'][j].double().numpy(), np.where(q['sm'][j].numpy() > 0, q['sx'][j].double().numpy(), np.nan)
        if np.ptp(y0) == 0:
            O.append(np.full((len(LOST), len(NAMES), 4), np.nan, 'float32')); continue
        m = q['sm'][j].double().numpy(); n = m.sum(0).clip(1); x0 = q['sx'][j].double().numpy(); mean = (x0 * m).sum(0) / n; sd = np.maximum(np.sqrt((((x0 - mean) * m) ** 2).sum(0) / n), 1e-4 * (1 + np.abs(mean)))      # from the units of the network back to those of the panel
        w = pool_worlds([net_.write(b) for net_ in J]); g = torch.Generator(device=D).manual_seed(1000 + place[j]); h = step(b['sx'], b['sm']); rows, at, U = [], [], []
        for k in LOST:
            qm = mask[k][i:i + 1]; own = np.where(num(qm[0]) > 0, q['qx'][j].double().numpy(), np.nan); X = num(snap(fill(w, b['qx'], qm, m16, g).reshape(1, -1, data.P), b, h)[0]) * sd + mean
            real = np.repeat(own, m16, 0); X = np.where(np.isnan(real), X, real); full = np.repeat(~np.isnan(own).any(1), m16); full[::m16] = False; at.append((sum(map(len, rows)), sum(map(len, rows)) + len(own), ~full)); rows += [own, X[~full]]; U.append([v[0] for v in escape(*predictive(w, b['qx'], qm)[:3])])           # a complete query needs one row only
        torch.set_default_device('cpu'); f = readers.fit('tabicl', X0, y0); A = (np.asarray(f(np.concatenate(rows))[0], float) - float(p['yloc'][i])) / float(p['yscale'][i]); torch.set_default_device(D); zy = b['qy'][0].float(); y = num(b['qy'][0]); Q = len(y); res = []
        for e in range(len(LOST)):
            o, z, use = at[e]; own = A[o:o + Q]; row = np.maximum.accumulate(np.where(use, np.arange(Q * m16), 0)); pos = np.cumsum(use) - 1; I = A[z:z + use.sum()][pos[row]].reshape(Q, -1); c = lambda v: np.abs(v - y[:, None]).mean(1) - spread(v) / 2
            M = tuple(v.float() for v in prune(*U[e], 256)); K = torch.as_tensor(np.sort(I, 1).reshape(Q, -1, m16 * 3).mean(2), dtype=torch.float32, device=D); ww = num(distance(M, M, 16)); wi = num(torch.stack([(M[0][r, :, None] * absolute(M[1][r, :, None] - K[r][None], M[2][r, :, None].sqrt())).sum(0).mean() for r in range(Q)])); cw = num((M[0] * absolute(zy[:, None] - M[1], M[2].sqrt())).sum(-1)) - ww / 2
            ci = c(I); Fw = num((U[e][0].exp() * .5 * torch.erfc((U[e][1] - zy[:, None]) / (2 * U[e][2]).sqrt())).sum(-1)); mu = (own.mean(1), I.mean(1), num((U[e][0].exp() * U[e][1]).sum(-1))); below = lambda v: (v <= y[:, None]).mean(1); cov = lambda F: ((F >= .05) & (F <= .95)).mean()
            v = [(c(own), mu[0], below(own)), (ci, mu[1], below(I)), ((cw + ci) / 2 - (wi - ww / 2 - spread(I) / 2) / 4, (mu[1] + mu[2]) / 2, (below(I) + Fw) / 2), (cw, mu[2], Fw)]
            res.append(np.array([(t_[0].mean(), ((t_[1] - y) ** 2).mean(), np.nan, cov(t_[2])) for t_ in v], 'float32'))
        O.append(np.stack(res))
        if a.limit or (i + 1) % 25 == 0:
            print(net, i + 1, 'of', len(s), f'{time.time() - t0:.0f}s', np.round(np.nanmean(np.stack(O), 0)[..., 0], 4).tolist() if a.limit else '', flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); np.savez_compressed(a.out, systems=np.array(NAMES), metrics=np.array(MET), lost=np.array(LOST), keys=np.array([q['keys'][i] for i in s]), scores=np.stack(O)); print(net, a.part, len(s), 'windows', f'{time.time() - t0:.0f}s', flush=True)


def summary(a):
    """Ratios of the CRPS on the windows of every third target, with 95% intervals over the groups (analyze_second.py)."""
    from analyze_second import ratio, read
    S, G, N, K = read(a.summary); at = {(n, k): i for i, (n, k) in enumerate(zip(N, K))}; T = {n: np.full((len(G), len(LOST), len(MET)), np.nan) for n in NAMES}; files = sorted(Path(a.summary).glob('tabicl_*_[0-9].npz'))
    for f in files:
        z = np.load(f); net = f.stem[len('tabicl_'):].rsplit('_', 1)[0]
        for i, k in enumerate(z['keys']):
            for e, n in enumerate(z['systems']):
                T[str(n)][at[net, str(k)]] = z['scores'][i, :, e]
    ok = np.isfinite(T['tabicl'][:, 0, 0]); d = np.abs(T['writer_check'][ok, :, 0] / S['writer_all'][ok, :, 0] - 1); r = dict(windows=int(ok.sum()), groups=len(set(G[ok])), writer_check=float(d.max()), rows={}, mean={}); print(r); S = {**S, **T}
    for x, y in (('upt_all', 'tabicl'), ('free_all', 'tabicl'), ('writer_first', 'tabicl'), ('imagined_tabicl', 'tabicl'), ('tied_tabicl', 'tabicl'), ('tied_tabicl', 'upt_all'), ('imagined_tabicl', 'upt_all')):
        o = {str(l): ratio(np.where(ok, S[x][:, e, 0], np.nan), S[y][:, e, 0], G) for e, l in enumerate(LOST)}; r['rows'][f'{x}/{y}'] = o; print(f'{x:16s} / {y:8s}', ' | '.join('%s: %.3f [%.3f, %.3f]' % (l, v['ratio'], v['lo'], v['hi']) for l, v in o.items()))
    for x in ('tabicl', 'imagined_tabicl', 'tied_tabicl', 'upt_all', 'free_all'):
        r['mean'][x] = {str(l): {q: float(np.mean([S[x][ok & (G == g), e, MET.index(q)].mean() for g in sorted(set(G[ok]))])) for q in ('crps', 'cov')} for e, l in enumerate(LOST)}
    r['networks'] = {n: {str(l): ratio(np.where(ok & (N == n), S['upt_all'][:, e, 0], np.nan), S['tabicl'][:, e, 0], G)['ratio'] for e, l in enumerate(LOST)} for n in sorted(set(N))}; print({n: {l: round(v, 3) for l, v in o.items()} for n, o in r['networks'].items()}); Path(a.out).write_text(json.dumps(r, indent=1))


if __name__ == '__main__':
    main()
