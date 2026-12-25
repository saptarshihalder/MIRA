"""Two numerical shortcuts of the scores, checked with the final networks on windows of the source period (no test window): the
densities are conditioned in single precision, and the CRPS uses the 512 heaviest components. Reference: double precision and
all components.

    python check_precision.py --runs runs/f_joint_s1,runs/f_joint_s2,runs/f_joint_s3 --out results/precision.json
"""
import argparse, json, multiprocessing as mp
import torch
import data, joint
from evaluate import load, metrics, nested_masks, pool_worlds
from joint import escape, predictive

SINGLE, DOUBLE = torch.float32, torch.float64


def everything(lw, m, v, y):
    k = lw.shape[-1]; f = lambda t: t.reshape(-1, k); return joint.crps(f(lw), f(m), f(v), y.reshape(-1), chunk=2).reshape(y.shape)


@torch.no_grad()
def one(job):
    net, runs, n, seed = job; torch.set_num_threads(1); models = [load(r)[0] for r in runs.split(',')]; cpu, gpu = joint._condition, joint._condition_blocks; D = {}
    p = data.pool([net], 'val', n, seed); w = pool_worlds([m.write(p) for m in models]); wd = w.to(DOUBLE); masks = nested_masks(p['qnat']); s, c = p['yscale'][:, None].double(), p['yloc'][:, None].double()
    half = torch.as_tensor(data.step(net, (c + s * p['qy'].double()).numpy()) / 2) / s
    for k in (0, 3, 6, 9):
        def ask(w, form, t):
            joint._condition = form; q = escape(*predictive(w, p['qx'].to(t), masks[k].to(t))[:3]); joint._condition = cpu
            return q, {n: v.double() for n, v in metrics(*q, p['qy'].to(t), top=512, half=half.to(t)).items()}
        q, ref = ask(wd, cpu, DOUBLE); full = everything(*q, p['qy'].double()).mean(1)
        for name, form in (('processor', cpu), ('graphics', gpu)):
            _, r = ask(w, form, SINGLE); D.setdefault(f'loss_{name}', []).append((r['bin'] - ref['bin']).abs().reshape(-1)); D.setdefault(f'crps_{name}', []).append((r['crps'].mean(1) / full - 1).abs())
        D.setdefault('crps_512', []).append((ref['crps'].mean(1) / full - 1).abs())
    return net, q[0].shape[-1], {k: torch.cat(v) for k, v in D.items()}


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--runs', required=True); ap.add_argument('--out', required=True); ap.add_argument('--n', type=int, default=1); ap.add_argument('--seed', type=int, default=17); ap.add_argument('--workers', type=int, default=4); a = ap.parse_args(); D = {}
    with mp.get_context('spawn').Pool(a.workers) as pool:
        for net, comps, d in pool.imap_unordered(one, [(n, a.runs, a.n, a.seed) for n in data.NETS], chunksize=1):
            print(net, {k: f'{v.max():.1e}' for k, v in d.items()}, flush=True); [D.setdefault(k, []).append(v) for k, v in d.items()]
    D = {k: torch.cat(v) for k, v in D.items()}; res = dict(components=comps, windows=a.n * len(data.NETS), queries=len(D['loss_graphics']), **{f'{k}_max': float(v.max()) for k, v in D.items()}, **{f'{k}_mean': float(v.mean()) for k, v in D.items()})
    print(json.dumps(res, indent=1)); json.dump(res, open(a.out, 'w'), indent=1)
