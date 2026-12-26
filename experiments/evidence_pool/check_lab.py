"""Further checks of the laboratory (lab.py), added after its scoring.

The systems that are told in lab.py drop every reading that was sent with less than 2.4 volts or without a voltage, also readings that are still right. Here two systems are told exactly which
readings are false by the definition of the paper (less than 2.4 volts and more than five degrees from the median of the healthy sensors) and keep all others: the two matched
transformers and UPT. No network is changed, and the scores of lab.py are not computed again. Also counted: how many readings the voltage excludes although they are right, and
the ratios without the targets that have sensor 28, whose voltage is missing, as an input; and how often UPT, which never sees a voltage, distrusts a reading by its distance from the median,
for sensors with a low battery and for healthy ones.

    python check_lab.py --data ../../data_snapshots/lab/readings.npz --scores results/lab --out results/lab_check.json
"""
import argparse, json, warnings
from pathlib import Path
import numpy as np
import torch
import lab
import third
from analyze_second import interval
from evaluate import load, predict
from score_third import RUNS, SILENT, join, score, upt
from train import take


@torch.no_grad()
def exact(N, w, false, block=64):
    """CRPS of the two matched transformers and of UPT when they are told exactly which readings are false."""
    p = third.pool(dict(X=w['X'][None], Y=w['Y'][None])); b = take(p, slice(0, 1)); there = b['qnat'].float(); q = there * torch.as_tensor(~false)[None].float(); z = b['qx'] * q; k = N['writer'].write(b); s = int(np.random.default_rng(third.seed('lab', w['sensor'], 1)).integers(2 ** 31))
    cut = [slice(i, i + block) for i in range(0, z.shape[1], block)]; g = lambda: torch.Generator().manual_seed(s)
    return dict(pair=score(join([predict([N['one'], N['two']], b, z[:, i], q[:, i]) for i in cut]), b['qy'])[0], upt=score(join([upt(N, k, b, z[:, i], q[:, i], g()) for i in cut]), b['qy'])[0])


BINS = (0, 1, 2, 3, 4, 5, np.inf)                                              # distance from the median of the healthy sensors in degrees


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--data', default='../../data_snapshots/lab/readings.npz'); ap.add_argument('--scores', default='results/lab'); ap.add_argument('--out', required=True); a = ap.parse_args(); warnings.filterwarnings('ignore', category=RuntimeWarning); torch.set_num_threads(1)
    N = {k: load(RUNS[k])[0].eval() for k in ('writer', 'one', 'two')}; n = dict(readings=0, without_voltage=0, low=0, low_but_right=0); L = {}; at = SILENT.index; D = {'low': [], 'healthy': []}
    for w in lab.windows(a.data):
        X, k, v = w['X'][lab.NS:], w['known'], w['volt']; there = np.isfinite(X) & k[:, None]; low = there & (v < lab.VOLT); n['readings'] += int(there.sum()); n['without_voltage'] += int((there & np.isnan(v)).sum()); n['low'] += int(low.sum()); n['low_but_right'] += int((low & (w['far'] <= 5)).sum())
        if not k.any():
            continue
        doubt = np.load(Path(a.scores) / f"{w['sensor']}.npz")['suspicion'][1].astype(float) > .5; D['low'] += list(zip(w['far'][low], doubt[low])); ok = there & (v >= lab.VOLT); D['healthy'] += list(zip(w['far'][ok], doubt[ok]))
        false = (np.nan_to_num(v, nan=9) < lab.VOLT) & (np.nan_to_num(w['far']) > 5); c = np.load(Path(a.scores) / f"{w['sensor']}.npz")['scores'][:, 0].astype(float); e = exact(N, w, false)
        for name, use in (('all', k), ('healthy', k & ~false.any(1)), ('false', k & false.any(1))):
            if use.any():
                u = {s: c[at(s)][use].mean() for s in ('upt', 'pair_told', 'upt_told')} | {f'{s}_exact': float(e[s][use].astype(float).mean()) for s in e}; L.setdefault(name, []).append((28 in list(w['inputs']), u))
        print('sensor', w['sensor'], {s: round(x, 3) for s, x in L['all'][-1][1].items()}, flush=True)
    D = {k: np.array(v, float) for k, v in D.items()}; share = lambda v, a, b: [int((u := (v[:, 0] >= a) & (v[:, 0] < b)).sum()), float(v[u, 1].mean())]
    R = dict(counts=n, doubt={k: dict(one_to_five=share(v, 1, 5), by_distance=[[float(a), *share(v, a, b)] for a, b in zip(BINS, BINS[1:])]) for k, v in D.items()}, crps={k: {s: float(np.mean([u[s] for _, u in v])) for s in v[0][1]} for k, v in L.items()}, ratio={}, without_28={})
    for k, v in L.items():
        for tag, use in (('ratio', v), ('without_28', [x for x in v if not x[0]])):
            R[tag][k] = {s: dict(zip(('ratio', 'lo', 'hi'), map(float, np.exp(interval(np.log([u['upt'] / u[s] for _, u in use]), .95))))) | dict(targets=len(use)) for s in ('pair_told', 'upt_told', 'pair_exact', 'upt_exact')}
        print(k, {s: round(x, 3) for s, x in R['crps'][k].items()}, '| UPT, not told /', {s: f"{x['ratio']:.3f} [{x['lo']:.3f},{x['hi']:.3f}]" for s, x in R['ratio'][k].items()}, '| without the targets with sensor 28', {s: f"{x['ratio']:.3f} [{x['lo']:.3f},{x['hi']:.3f}]" for s, x in R['without_28'][k].items()})
    print(n, R['doubt']); Path(a.out).write_text(json.dumps(R, indent=1))


if __name__ == '__main__':
    main()
