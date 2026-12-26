"""Two conditions that the tests leave out, on development windows (dev_third.py): fewer calibration rows, and sensors that have already failed during the calibration.

    for i in 0 1 2 3; do python stress.py --panels dev_third_panels --out results/stress --part $i/4 & done; wait
    python stress.py --out results/stress --summary results/stress.json

rows    n of the 48 calibration rows, drawn at random and nested (20, 30, 40 or 48), with 0, 3, 6 and 9 lost sensors that are announced: UPT, two matched transformers and a closed-form Gaussian
dirty   one or three sensors fail at a random instant of the window in one of the five ways of faults.py. Calibration rows and reports lie between each other in time, so the calibration rows after this
        instant are false as well. Clean: the same faults in the reports only. Systems as in score_third.py. Those that are told also know which calibration readings are false, and drop them.
Twenty-four windows of each network, scores in standard deviations of the 48 calibration targets, ratios averaged over the groups as in the third test. Planned after the primary results of the third
test had been read; nothing was chosen from it.
"""
import argparse, json, math, time
from pathlib import Path
import numpy as np
import torch
import data, faults, third
from analyze_second import interval
from evaluate import load, nested_masks, predict
from joint import escape, predictive
from score_third import RUNS, SILENT, score, untold, upt

NETS, WINDOWS, NS, ROWS, FAULTS, SMALL = ('usgs_ny', 'usgs_wa', 'dwd_p', 'aurn_pm25'), 24, 48, (20, 30, 40, 48), (1, 3), ('upt', 'pair', 'gauss')


def batch(X, Y, there, n):
    return data.attach_anchor(data.standardize(X[None], Y[None], there[None], n))


def rows(N, X, Y, masks, seed):
    """CRPS (rows, lost, systems) with n calibration rows"""
    order, out, F = np.random.default_rng(seed).permutation(NS), [], [N['one'], N['two']]
    for n in ROWS:
        i = np.r_[np.sort(order[:n]), np.arange(NS, len(X))]; b = batch(X[i], Y[i], np.isfinite(X[i[:n]]), n); w, c, r = N['writer'].write(b), N['gauss'].write(b), []
        for q in masks:
            g = torch.Generator().manual_seed(int(np.random.default_rng(seed).integers(2 ** 31))); E = dict(upt=upt(N, w, b, b['qx'], q, g), pair=predict(F, b, b['qx'], q), gauss=escape(*predictive(c, b['qx'], q)[:3])); r.append([score(E[s], b['qy'])[0].mean() * float(b['yscale'][0]) for s in SMALL])
        out.append(r)
    return np.array(out) / max(Y[:NS].std(ddof=1), 1e-4 * (1 + abs(Y[:NS].mean())))


def dirty(N, X, Y, k, seed):
    """CRPS (clean or dirty, systems) with k sensors that fail at a random instant of the window"""
    rng = np.random.default_rng(seed); C, R = X[:NS], X[NS:]; m = np.nanmean(C, 0); s = np.maximum(np.nanstd(C, 0), 1e-4 * (1 + np.abs(m))); Z = np.stack((C, R), 1).reshape(-1, X.shape[1]); Z = (Z - m) / s; true = np.ones(Z.shape, bool)      # calibration row 1, report 1, calibration row 2, ...
    for j in rng.permutation(np.flatnonzero(np.isfinite(C).any(0) & np.isfinite(R).any(0)))[:k]:
        kind, t, x = faults.KINDS[rng.integers(len(faults.KINDS))], int(rng.integers(len(Z))), Z[:, j]; seen = np.flatnonzero(np.isfinite(x)); before = seen[seen < t]; y, bad = faults.fault(kind, np.nan_to_num(x), t, x[before[-1]] if len(before) else x[seen[0]], rng)
        y = np.where(bad, x + (y - x) / 2, y) if kind == 'drift' else y; Z[:, j] = np.where(np.isfinite(x), y, np.nan); true[:, j] = ~bad                                        # half the drift per step, because there are twice as many steps
    Z = Z * s + m; out = []
    for c in (C, Z[::2]):
        g = lambda: torch.Generator().manual_seed(int(np.random.default_rng(seed).integers(2 ** 31))); A = np.concatenate((c, Z[1::2])); b = batch(A, Y, np.isfinite(c), NS); there = b['qnat'].float(); told = there * torch.as_tensor(true[1::2])[None].float(); E, _, _ = untold(N, b, b['qx'], there, told, g)
        if c is not C:                                                         # the systems that are told know the false calibration readings, too
            B = batch(np.concatenate((np.where(true[::2], c, np.nan), Z[1::2])), Y, np.isfinite(c) & true[::2], NS); E |= dict(pair_told=predict([N['one'], N['two']], B, B['qx'] * told, told), upt_told=upt(N, N['writer'].write(B), B, B['qx'] * told, told, g()))
        out.append([score(E[a], b['qy'])[0].mean() for a in SILENT])
    return np.array(out)


def summary(out, file):
    z = [np.load(f, allow_pickle=False) for f in sorted(Path(out).glob('part_*.npz'))]; A, B, G = (np.concatenate([x[k] for x in z]) for k in ('rows', 'dirty', 'groups')); u = sorted(set(G)); R = dict(windows=len(G), groups=len(u), rows={}, dirty={}); mean = lambda v: np.array([v[G == g].mean() for g in u])

    def ratio(a, b):
        m, lo, hi = np.exp(interval(np.log(mean(a) / mean(b)), .95)); return dict(ratio=float(m), lo=float(lo), hi=float(hi))
    for i, n in enumerate(ROWS):
        for l, k in enumerate(third.LOST):
            a = dict(zip(SMALL, A[:, i, l].T)); full = dict(zip(SMALL, A[:, -1, l].T)); R['rows'] |= {f'upt/pair|{n}|{k}': ratio(a['upt'], a['pair'])} | {f'{s}/48|{n}|{k}': ratio(a[s], full[s]) for s in SMALL}
    for i, k in enumerate(FAULTS):
        for j, c in enumerate(('clean', 'dirty')):
            a = dict(zip(SILENT, B[:, i, j].T)); R['dirty'] |= {f'{c}|upt/{s}|{k}': ratio(a['upt'], a[s]) for s in SILENT if s != 'upt'}
        R['dirty'] |= {f'cost|{s}|{k}': ratio(B[:, i, 1, q], B[:, i, 0, q]) for q, s in enumerate(SILENT)}
    Path(file).write_text(json.dumps(R, indent=1)); print(R['windows'], 'windows', R['groups'], 'groups'); show = lambda v: f"{v['ratio']:.3f} [{v['lo']:.3f}, {v['hi']:.3f}]"
    for n in ROWS:
        print(n, 'rows, 0/3/6/9 lost: UPT/matched', *(show(R['rows'][f'upt/pair|{n}|{k}']) for k in third.LOST), '| UPT relative to 48 rows', *(show(R['rows'][f'upt/48|{n}|{k}']) for k in third.LOST), '| matched', *(f"{R['rows'][f'pair/48|{n}|{k}']['ratio']:.3f}" for k in third.LOST))
    [print(k.ljust(26), show(v)) for k, v in R['dirty'].items()]


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--panels', default='dev_third_panels'); ap.add_argument('--out', required=True); ap.add_argument('--part', default='0/1'); ap.add_argument('--summary', default=''); ap.add_argument('--limit', type=int, default=0); a = ap.parse_args(); out = Path(a.out)
    if a.summary:
        return summary(out, a.summary)
    torch.set_num_threads(1); out.mkdir(parents=True, exist_ok=True); part, parts = map(int, a.part.split('/')); N = {k: load(r)[0].eval() for k, r in RUNS.items()}; A, B, G, t0 = [], [], [], time.time()
    for n in NETS:
        d = torch.load(Path(a.panels) / f'{n}.pt', weights_only=False); masks = nested_masks(third.pool(d)['qnat'])
        for i in np.linspace(0, len(d['X']) - 1, WINDOWS).astype(int)[part::parts][:a.limit or None]:
            X, Y, s = d['X'][i].astype(float), d['Y'][i].astype(float), lambda *k: [third.seed('stress', NETS.index(n), int(i), *k)]; A.append(rows(N, X, Y, [masks[k][i:i + 1] for k in third.LOST], s(0)[0])); B.append(np.stack([dirty(N, X, Y, k, s(k)[0]) for k in FAULTS])); G.append(f"{n}|{d['keys'][i].split('|')[0]}"); print(n, i, f'{time.time() - t0:.0f}s', flush=True)
        np.savez_compressed(out / f'part_{part}.npz', rows=np.stack(A), dirty=np.stack(B), groups=np.array(G))


if __name__ == '__main__':
    main()
