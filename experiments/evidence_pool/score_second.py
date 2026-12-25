"""Scores of the second test for every system, window and number of lost sensors (PROTOCOL.md, second test).

    python score_second.py --out results/second --device cuda --only s1,s2,s3,never,first,gauss
    python score_second.py --out results/second --device cuda --only all --third              (the targets on which TabPFN-3.5 is run)
A system is a mixture, with constant weights, of these answers:
    <name>|U  the density of the writers, conditioned on the surviving readings
    <name>|F  the free answers of the readers, which are told which sensors are lost
    <name>|D  the mean answer of the readers to imagined complete rows, which the writers draw given the surviving readings
UPT is half U and half D. Output for every network: the mean over the 48 queries of the CRPS and of the squared error (in standard deviations
of the calibration targets), of the log loss at the reporting step, and of the coverage of the central 90% interval.
--prefix dev_ --nets usgs_ny,...: the development windows, on which the script was tried.
"""
import argparse, itertools, json, math, time
from pathlib import Path
import numpy as np
import torch
import data
from complete import completed
from evaluate import load, nested_masks, pool_worlds, predict
from imagine import cell, prune
from joint import absolute, escape, predictive
from train import take

LOST = (0, 3, 6, 9)
W, R = [f'runs/g_joint_s{s}' for s in (1, 2, 3)], [f'runs/f_plain_s{s}' for s in (1, 2, 3)]
NETWORKS = {'s1': (W[:1], R[:1]), 's2': (W[1:2], R[1:2]), 's3': (W[2:], R[2:]), 'never': (['runs/h_joint'], ['runs/h_plain']), 'all': (W, R), 'first': ([f'runs/f_joint_s{s}' for s in (1, 2, 3)], []), 'gauss': (['closed'], [])}


def systems(names):
    S = {}
    for n in names:
        S[f'writer_{n}'] = {f'{n}|U': 1.}
        if n not in ('first', 'gauss'):
            S |= {f'upt_{n}': {f'{n}|U': .5, f'{n}|D': .5}, f'imagined_{n}': {f'{n}|D': 1.}, f'free_{n}': {f'{n}|F': 1.}, f'untied_{n}': {f'{n}|U': .5, f'{n}|F': .5}}
    for a, b in (('s1', 's2'), ('s2', 's3'), ('s3', 's1')):                    # two free networks, as many weights as one UPT
        if a in names and b in names:
            S[f'pair_{a}'] = {f'{a}|F': .5, f'{b}|F': .5}
    return S


def third(keys):
    """Indices of the windows of every third target of a network (16 of 48)."""
    name = [k.split('|')[1] for k in keys]; use = set(sorted(set(name))[::3]); return np.array([i for i, x in enumerate(name) if x in use])


def distance(e, f, chunk):
    """E|X - Y| for independent X and Y from two mixtures (weights, means, variances), each (N, C)."""
    (p, m, v), (q, k, u) = e, f; o = []
    for a in range(0, len(p), chunk):
        s = slice(a, a + chunk); o.append(torch.einsum('na,nb,nab->n', p[s], q[s], absolute(m[s, :, None] - k[s, None], (v[s, :, None] + u[s, None]).sqrt())))
    return torch.cat(o)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--panels', default='second_panels'); ap.add_argument('--prefix', default='second_'); ap.add_argument('--nets', default=','.join(data.NETS)); ap.add_argument('--out', required=True); ap.add_argument('--device', default='cpu')
    ap.add_argument('--networks', default='', help='json: other runs than those of the protocol'); ap.add_argument('--only', default='', help='names of the networks to be scored'); ap.add_argument('--third', action='store_true', help='every third target only; output in part_<network>.npz'); ap.add_argument('--samples', type=int, default=16); ap.add_argument('--top', type=int, default=256); ap.add_argument('--every', type=int, default=1); ap.add_argument('--chunk', type=int, default=16); ap.add_argument('--pairs', type=int, default=256); ap.add_argument('--threads', type=int, default=0)
    a = ap.parse_args(); t0 = time.time(); D = {k: tuple(v) for k, v in json.loads(a.networks).items()} if a.networks else NETWORKS; D = {k: v for k, v in D.items() if not a.only or k in a.only.split(',')}; S = systems(D); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.threads:
        torch.set_num_threads(a.threads)
    if a.device != 'cpu':
        torch.set_default_device(a.device)
    M = {n: tuple([load(r)[0].eval().to(a.device) for r in v] for v in p) for n, p in D.items()}; E = [f'{n}|{k}' for n, (w, r) in M.items() for k in ('UFD' if r else 'U')]
    need = sorted({tuple(sorted((E.index(x), E.index(y)))) for s in S.values() for x, y in itertools.product(s, s)}); A = torch.zeros(len(S), len(E))
    for i, s in enumerate(S.values()):
        for k, v in s.items():
            A[i, E.index(k)] = v
    for net in a.nets.split(','):
        d = torch.load(Path(a.panels) / f'{a.prefix}{net}.pt', weights_only=False, map_location='cpu'); s = (third(d['pool']['keys']) if a.third else np.arange(d['pool']['n']))[::a.every]; t = torch.as_tensor(s, device='cpu'); p = data.panel_pool(d, t); given = tuple(d['conds']) == LOST
        mask = {k: torch.as_tensor(d['conds'][k][s], dtype=torch.float32, device=a.device) for k in LOST} if given else nested_masks(p['qnat'])
        half = (torch.as_tensor(data.step(net, d['pool']['qy'][t].double().numpy()) / 2, device=a.device) / p['yscale'][:, None].double()).float(); O = {k: [] for k in LOST}
        for i in range(0, len(s), a.chunk):
            z = slice(i, i + a.chunk); b = take(p, z); w = {n: pool_worlds([m.write(b) for m in v[0]]) for n, v in M.items()}; g = {n: torch.Generator(device=a.device).manual_seed(1000 + i) for n in M}; y, h = b['qy'], half[z]; f = lambda t: t.reshape(-1, t.shape[-1])
            for k in LOST:
                qm = mask[k][z]; P = []
                for n, (_, r) in M.items():
                    P.append(escape(*predictive(w[n], b['qx'], qm)[:3]))
                    if r:
                        P += [predict(r, b, b['qx'], qm), completed(r, w[n], b, b['qx'], qm, 1 if k == 0 and bool(qm.all()) else a.samples, g[n], True)]
                Q = [tuple(f(t) for t in prune(*e, a.top)) for e in P]; G = torch.zeros(y.numel(), len(E), len(E)); ty = torch.stack([(q * absolute(y.reshape(-1, 1) - m, v.sqrt())).sum(-1) for q, m, v in Q], -1)
                for e, c in need:
                    G[:, e, c] = G[:, c, e] = .5 * (ty[:, e] + ty[:, c] - distance(Q[e], Q[c], a.pairs))
                x = lambda t: t.reshape(*y.shape, len(S)).double().mean(1); prob = torch.stack([cell(*e, y, h) for e in P], -1) @ A.T; mean = torch.stack([(l.exp() * m).sum(-1) for l, m, _ in P], -1) @ A.T
                cdf = torch.stack([(l.exp() * .5 * torch.erfc((m - y[..., None]) / (2 * v).sqrt())).sum(-1) for l, m, v in P], -1) @ A.T
                O[k].append(torch.stack((x(torch.einsum('se,nef,sf->ns', A, G, A)), x((mean - y[..., None]) ** 2), x(-prob.clamp_min(1e-12).log()), x(((cdf >= .05) & (cdf <= .95)).float())), -1).float().cpu().numpy())
        np.savez_compressed(out / f"{'part_' * a.third}{net}.npz", systems=np.array(list(S)), metrics=np.array(['crps', 'se', 'bin', 'cov']), lost=np.array(LOST), keys=np.array([d['pool']['keys'][i] for i in s]), scores=np.stack([np.concatenate(O[k]) for k in LOST], 1))        # (windows, lost, systems, metrics)
        print(net, len(s), 'windows', f'{time.time() - t0:.0f}s', flush=True)
    (out / f"networks{'_part' * a.third}.json").write_text(json.dumps(dict(networks=D, systems=S, samples=a.samples, top=a.top, every=a.every), indent=1))


if __name__ == '__main__':
    main()
