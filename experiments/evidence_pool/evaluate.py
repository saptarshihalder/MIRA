"""Score trained networks on a stored test panel; per-episode metrics in physical units, per query if asked.

    python evaluate.py --panel ../../artifacts/v16_tabpfn35/panels/real_usgs_ny_f_s16161.pt --runs runs/a,runs/b --out results/B
Several runs of the joint network are also scored as one ensemble: the equal-weight pool of their densities, which is
again one joint density, so its gate over runs is evidence as well. For the discriminative network the ensemble is the
equal-weight pool of its predictions.
--cf 4 also writes the 4-fold cross-fit scores of the calibration rows (the protocol v15 folds and masks), which the
combination with a foundation model needs; no test target enters them.
Runs called 'closed' are the closed-form Gaussian of the window, without any network.
"""
import argparse, json, math, time
from dataclasses import replace
from pathlib import Path
import numpy as np
import torch
import data
import realdata
from joint import FIELDS, JointNet, Worlds, predictive, escape, mix_logpdf, crps
from plain import PlainNet
from train import take


class Closed(JointNet):
    """The closed-form Gaussian of a window (factor analysis with two further factors, fitted by expectation-maximization to the
    incomplete table) as a pool with a single world; scored like the network, with the same broad share."""
    def __init__(self):
        torch.nn.Module.__init__(self)

    def write(self, b):
        a = b['anc']; B, sq = a['mx'].shape[0], a['vy'].sqrt(); o = lambda t: t[:, None]; c = lambda v: torch.full((B, 1), v)
        L = torch.cat(((a['A'] * sq[:, None])[..., None], a['D'][..., :2]), -1); Ly = torch.zeros(B, 1, 3); Ly[..., 0] = sq[:, None]
        return Worlds(c(0.), o(a['mx']), o(a['psi'].clamp_min(1e-4)), o(L), o(a['my']), c(1e-6), Ly, c(1e-6), c(1e-6))


def load(run):
    if run == 'closed':
        return Closed().eval(), {}
    c = torch.load(Path(run) / 'model.pt', weights_only=False, map_location='cpu')
    m = (JointNet if c['model'] == 'joint' else PlainNet)(**c['arch'])
    m.load_state_dict(c['state']); return m.eval(), c


def pool_worlds(ws):
    """Equal-weight pool of several written densities: one density with all their worlds."""
    k = math.log(len(ws))
    f = lambda n: None if getattr(ws[0], n) is None else torch.cat([getattr(w, n) for w in ws], 1)
    ranks = sum((w.ranks or ((w.L.shape[1], w.L.shape[3]),) for w in ws), ())
    return Worlds(f('logw') - k, *(f(n) for n in FIELDS[1:]), ranks, tuple(replace(m, logw=m.logw - k) for w in ws for m in w.mosaics))


@torch.no_grad()
def predict(models, b, qx, qm, dtype=torch.float32):
    """Mixture of y for queries under the ensemble of models (all joint or all discriminative)."""
    if isinstance(models[0], JointNet):
        w = pool_worlds([m.write(b) for m in models]).to(dtype)
        return escape(*predictive(w, qx.to(dtype), qm.to(dtype))[:3])
    out = [m(b, qx * qm, qm) for m in models]
    k = math.log(len(models))
    return tuple(torch.cat([o[i] for o in out], -1).to(dtype) - (k if i == 0 else 0) for i in range(3))


def metrics(lw, m, v, y, top=None, half=None):
    """Per-query nll, squared error, CRPS and 90% coverage in standardized units; the CRPS uses the `top` heaviest components
    (48 on a processor, 512 on a GPU).
    With half (half the reporting step), 'bin' is minus the log probability of the reporting step that holds y."""
    p = lw.exp()
    mean = (p * m).sum(-1)
    z = (y[..., None] - m) / v.sqrt()
    cdf = (p * .5 * torch.erfc(-z / math.sqrt(2))).sum(-1)
    k = min(top or (512 if y.is_cuda else 48), lw.shape[-1])
    l, i = lw.topk(k, -1); l = l - torch.logsumexp(l, -1, keepdim=True)
    f = lambda t: t.reshape(-1, k)
    c = crps(f(l), f(m.gather(-1, i)), f(v.gather(-1, i)), y.reshape(-1), chunk=int(min(4096, max(16, 6e7 // k ** 2)))).reshape(y.shape)
    var = (p * (v + m * m)).sum(-1) - mean ** 2
    x = {}
    if half is not None:
        z, h = z.abs(), (half[..., None] / v.sqrt()) / math.sqrt(2)                # symmetric, so the far tail keeps its precision
        x['bin'] = -(p * .5 * (torch.erfc(z / math.sqrt(2) - h) - torch.erfc(z / math.sqrt(2) + h))).sum(-1).clamp_min(1e-12).log()
    return dict(**x, nll=-mix_logpdf(lw, m, v, y), se=(mean - y) ** 2, crps=c, cov=((cdf >= .05) & (cdf <= .95)).to(y.dtype), mean=mean, var=var)


@torch.no_grad()
def score_many(models, p, masks, chunk=24, per_query=False, dtype=torch.float32, half=None, top=None):
    """{condition: per-window (and per-query) scores} in physical units. Joint networks write each window once and answer
    every condition from the same density."""
    n = len(p['sx']); acc = {e: {} for e in masks}; joint = isinstance(models[0], JointNet)
    for a in range(0, n, chunk):
        i = slice(a, min(n, a + chunk)); b = take(p, i); s, c = b['yscale'][:, None], b['yloc'][:, None]
        w = pool_worlds([m.write(b) for m in models]).to(dtype) if joint else None
        for e, qm in masks.items():
            q = escape(*predictive(w, b['qx'].to(dtype), qm[i].to(dtype))[:3]) if joint else predict(models, b, b['qx'], qm[i], dtype)
            r = {k: v.double() for k, v in metrics(*q, b['qy'].to(dtype), top=top, half=None if half is None else (half[i] / s).to(dtype)).items()}
            r = dict(**({'bin': r['bin']} if half is not None else {}), nll=r['nll'] + s.log(), se=r['se'] * s * s, crps=r['crps'] * s, cov=r['cov'], mean=c + s * r['mean'], var=r['var'] * s * s)
            for k, v in r.items():
                if k not in ('mean', 'var') or per_query:
                    acc[e].setdefault(k, []).append(v)
    return {e: {k: torch.cat(v).cpu().numpy() for k, v in d.items()} for e, d in acc.items()}


def crossfit(panel, K, raw_scale=True):
    """The protocol v15 K-fold cross-fit of every episode's calibration rows, in this module's format."""
    with torch.device('cpu'):
        q = realdata.crossfit_pool_k(panel['pool'], K)
    sx, sm, qx, qn = (q[k].double().numpy() for k in ('sx', 'sm', 'qx', 'qnat'))
    X = np.concatenate([np.where(sm > 0, sx, np.nan), np.where(qn > 0, qx, np.nan)], 1)
    return data.attach_anchor(data.standardize(X, np.concatenate([q['sy'].double().numpy(), q['qy'].double().numpy()], 1), sm > 0, sx.shape[1]))


def nested_masks(nat, kmax=10, seed=4242):
    """{k: mask} with k further sensors lost; every query loses its sensors in one fixed random order, so the masks are nested."""
    g = torch.Generator().manual_seed(seed)
    r = torch.rand(nat.shape, generator=g, device='cpu').to(nat) + 10 * (1 - nat)
    rank = r.argsort(-1).argsort(-1); left = (nat.sum(-1) - 1).clamp_min(0)
    return {k: nat * (rank >= torch.minimum(torch.full_like(left, float(k)), left)[..., None]) for k in range(kmax + 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--panel', required=True); ap.add_argument('--runs', required=True); ap.add_argument('--name', required=True)
    ap.add_argument('--out', required=True); ap.add_argument('--cf', type=int, default=0); ap.add_argument('--threads', type=int, default=6)
    ap.add_argument('--each', action='store_true', help='also score every run on its own')
    ap.add_argument('--show', action='store_true', help='print the mean scores'); ap.add_argument('--limit', type=int, default=None); ap.add_argument('--curve', action='store_true', help='score 0..10 lost sensors with nested random masks instead of the stored conditions')
    ap.add_argument('--floor', type=float, default=None, help='sensitivity: replace the smallest target noise (calibration standard deviations)')
    ap.add_argument('--device', default='cpu'); ap.add_argument('--chunk', type=int, default=24)
    ap.add_argument('--top', type=int, default=None, help='components in the CRPS (default: 512 on a GPU, 48 on a processor)')
    a = ap.parse_args()
    if a.device != 'cpu':
        torch.set_default_device(a.device)
    torch.set_num_threads(a.threads)
    panel = torch.load(a.panel, weights_only=False, map_location='cpu'); tag = Path(a.panel).stem; net = next(n for n in sorted(data.NETS, key=len, reverse=True) if n in tag or tag == 'dev_' + n[:-2])
    runs = a.runs.split(','); models = [load(r)[0] for r in runs]
    sel = slice(0, a.limit); p = data.panel_pool(panel, sel)
    if a.floor is not None:
        for m in models:
            m.floor_y = a.floor
    conds = nested_masks(p['qnat']) if a.curve else {e: torch.as_tensor(qm[sel], dtype=torch.float32, device=a.device) for e, qm in panel['conds'].items()}
    dev = lambda v: torch.as_tensor(v, device=a.device); N = len(p['sx'])
    y, sy = (panel['pool'][k][sel].double().numpy() for k in ('qy', 'sy')); half = dev(data.step(net, y) / 2)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    todo = {a.name: models}
    if a.each and len(models) > 1:
        todo.update({f'{a.name}_{Path(r).name}': [m] for r, m in zip(runs, models)})
    for name, ms in todo.items():
        t0 = time.time(); res = dict(yscale=p['yscale'].cpu().numpy())
        for e, r in score_many(ms, p, conds, chunk=a.chunk, per_query=(name == a.name) and not a.curve, half=half, top=a.top).items():
            for k, v in r.items():
                if k in ('mean', 'var'):
                    res[f'e{e}_q_{k}'] = v.astype(np.float32)
                else:
                    res[f'e{e}_{k}'] = v.mean(1)
                    if k in ('nll', 'bin') and name == a.name and not a.curve:
                        res[f'e{e}_q_{k}'] = v.astype(np.float32)
        if a.cf and name == a.name:
            with torch.device('cpu'):                                      # the stored v15 folds and masks
                m = {e: realdata.crossfit_query_masks_k(realdata.crossfit_masks(panel['pool'], e, realdata.CF_SEED + e), a.cf) for e in panel['conds']}
            m = {e: torch.as_tensor(v, dtype=torch.float32, device=a.device) for e, v in m.items()}
            h = dev(data.step(net, panel['pool']['sy'].double().numpy()).reshape(a.cf * panel['pool']['n'], -1) / 2)      # the folds are contiguous
            for e, r in score_many(ms, crossfit(panel, a.cf), m, chunk=2 * a.chunk, per_query=True, half=h, top=a.top).items():
                for k in ('nll', 'bin'):
                    res[f'cf_e{e}_{k}'] = r[k].reshape(panel['pool']['n'], -1).astype(np.float32)
        np.savez_compressed(out / f'{name}__{tag}.npz', **res)
        print(name, tag, N, {f'e{e}': [round(float(np.mean(res[f'e{e}_{k}'])), 4) for k in ('nll', 'bin', 'crps', 'cov')] for e in conds} if a.show else '',
              f'{time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
