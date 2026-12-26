"""How much the five chosen numbers of the silent mode matter, on development windows (dev_third.py).

    for i in 0 1 2 3; do python settings.py --panels dev_third_panels --out results/settings --part $i/4 & done; wait
    python settings.py --out results/settings --summary results/settings.json

Each number of silent.Health is halved and doubled (the chance of a failure at the first report, the chances of a failure and of a recovery from one report to the next, the width of the density of
false readings), and 4, 8 or 32 instead of 16 sets of failed sensors are answered. Twenty-four windows of each network, with no, one or three faulty sensors as in score_third.py. The summary gives the
CRPS of UPT, not told, relative to the chosen numbers, averaged over the groups as in the third test. Planned while the scoring of the third test was running; nothing was chosen from it.
"""
import argparse, json, math, time
from pathlib import Path
import numpy as np
import torch
import faults, silent, third
from analyze_second import interval
from evaluate import load
from score_third import ROWS, RUNS, half, score
from train import take

NETS, FAULTS, WINDOWS = ('usgs_ny', 'usgs_wa', 'dwd_p', 'aurn_pm25'), (0, 1, 3), 24
CASES = [('chosen', {}, 16)] + [(f'{k} x {x:g}', {k: x}, 16) for k in ('start', 'fail', 'mend', 'width') for x in (.5, 2.)] + [(f'{s} sets', {}, s) for s in (4, 8, 32)]


@torch.no_grad()
def window(w, F, b, seeds):
    there, y, V, out = b['qnat'].float(), b['qy'], silent.patterns(b['qx'].shape[-1]), []
    for k, seed in zip(FAULTS, seeds):
        z = faults.inject(b, k, [seed])[0] if k else b['qx']; seen, r = {}, []
        for _, change, sets in CASES:
            H = silent.Health(); H = silent.Health(**{n: v * change.get(n, 1.) for n, v in vars(H).items()}); e = seen.get(H.width)
            if e is None:
                e = seen[H.width] = H.evidence(w, z, there)
            lk, mk = silent.best(H.filter(e), V, sets); g = torch.Generator().manual_seed(int(np.random.default_rng(seed).integers(2 ** 31))); X, _ = silent.fill(w, z, there, lk, mk, ROWS, g); r.append(score(half(silent.answer(w, z, there, lk, mk), silent.read(F, b, X)), y)[0].mean())
        out.append(r)
    return np.array(out)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--panels', default='dev_third_panels'); ap.add_argument('--out', required=True); ap.add_argument('--part', default='0/1'); ap.add_argument('--summary', default=''); a = ap.parse_args(); out = Path(a.out)
    if a.summary:
        z = [np.load(f, allow_pickle=False) for f in sorted(out.glob('part_*.npz'))]; C, G = np.concatenate([x['crps'] for x in z]), np.concatenate([x['groups'] for x in z]); u = sorted(set(G)); R = dict(windows=len(G), groups=len(u), ratio={})
        for i, k in enumerate(FAULTS):
            for j, (name, _, _) in enumerate(CASES):
                m, lo, hi = np.exp(interval(np.array([math.log(C[G == g, i, j].mean() / C[G == g, i, 0].mean()) for g in u]), .95)) if j else (1., 1., 1.); R['ratio'][f'{name}|{k}'] = dict(ratio=float(m), lo=float(lo), hi=float(hi))
        Path(a.summary).write_text(json.dumps(R, indent=1)); print(R['windows'], 'windows', R['groups'], 'groups'); [print(n.ljust(12), ' '.join(f"{R['ratio'][f'{n}|{k}']['ratio']:.4f} [{R['ratio'][f'{n}|{k}']['lo']:.4f},{R['ratio'][f'{n}|{k}']['hi']:.4f}]" for k in FAULTS)) for n, _, _ in CASES]; return
    torch.set_num_threads(1); out.mkdir(parents=True, exist_ok=True); part, parts = map(int, a.part.split('/')); J, F = load(RUNS['writer'])[0].eval(), [load(RUNS['one'])[0].eval()]; C, G, t0 = [], [], time.time()
    for n in NETS:
        d = torch.load(Path(a.panels) / f'{n}.pt', weights_only=False); p = third.pool(d)
        for i in np.linspace(0, len(d['X']) - 1, WINDOWS).astype(int)[part::parts]:
            b = take(p, slice(i, i + 1)); C.append(window(J.write(b), F, b, [third.seed('settings', NETS.index(n), int(i), k) for k in FAULTS])); G.append(f"{n}|{d['keys'][i].split('|')[0]}"); print(n, i, f'{time.time() - t0:.0f}s', flush=True)
    np.savez_compressed(out / f'part_{part}.npz', crps=np.stack(C), groups=np.array(G))


if __name__ == '__main__':
    main()
