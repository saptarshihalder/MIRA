"""One report under one false reading of any size, for the figure on certified intervals.

    python example_certificate.py --panels third_panels --folder results/third_certificate

The report is chosen by a rule, not by eye: of all reports of certify.py, the one whose certified interval (one silent sensor, healthy readings, a = .05) has the median length
relative to the interval that takes all readings as true. The false reading is put into its first input, the sensor with the largest correlation with the target, and moves
from -8 to 8 calibration standard deviations. The file holds the limits of three intervals: certified, all readings taken as true (jackknife+ with the same density), and the
central 90% interval of the two matched transformers.
"""
import argparse
from pathlib import Path
import numpy as np
import torch
import certificate as C
import data
import third
from certify import LEAST, NS, REPORTS, family
from evaluate import load, predict

GRID, ALPHA = np.arange(-8, 8.01, .25), .05


def choose(folder):
    """Network, index of the window, number of the report among the six, and the ratio of the lengths."""
    r = []
    for f in sorted(Path(folder).glob('*_[0-9]*.npz')):
        z = np.load(f); q = z[f'silent|1|0|{ALPHA}'][:, 0] / np.maximum(z[f'trust|0|{ALPHA}'][:, 0], 1e-9); r += [(float(q[i, j]), f.name.rsplit('_', 1)[0], int(z['index'][i]), j) for i in range(len(q)) for j in range(q.shape[1])]
    r = sorted(r); return r[len(r) // 2], len(r)


@torch.no_grad()
def example(J, F, X, Y, seed, report):
    whole = np.isfinite(X).all(1); cal, rep = np.flatnonzero(whole[:NS]), NS + np.flatnonzero(whole[NS:]); rng = np.random.default_rng(seed); g = torch.Generator().manual_seed(int(rng.integers(2 ** 31))); assert len(cal) >= LEAST       # the draws of certify.window
    rep = np.sort(rng.choice(rep, REPORTS, replace=False)); A, B, x, y = X[cal], Y[cal], X[rep[report]], float(Y[rep[report]]); n, P = A.shape; D = C.LeaveOneOut(J, A, B); full = torch.ones(1, P); own = D.strangeness(D.x, D.y, full)[:, 0]; m, u = A.mean(0), np.maximum(A.std(0), 1e-4 * (1 + np.abs(A.mean(0))))
    q = np.repeat(x[None], len(GRID) + 1, 0); q[1:, 0] = m[0] + GRID * u[0]; V = family(1); t, law = D.silent(V, g); b = data.attach_anchor(data.standardize(np.concatenate((A, q))[None], np.concatenate((B, np.full(len(q), y)))[None], np.ones((1, n, P)), n)); one = torch.ones_like(b['qx'])
    sure = [C.union(*D.intervals(D.readings(q[i:i + 13]), V, t, (ALPHA,), law)[ALPHA])[:2] for i in range(0, len(q), 13)]; true = D.intervals(D.readings(q), full, own, (ALPHA,))[ALPHA]; s, l = float(b['yscale'][0]), float(b['yloc'][0]); p = [v[0, :, 0].numpy() * s + l for v in C.ends([tuple(k[:, :, None] for k in predict(F, b, b['qx'], one))], torch.tensor(2 * ALPHA))]
    f = lambda v: np.stack([np.asarray(k, float).reshape(-1) for k in v]); return dict(certified=f([torch.cat([k[i] for k in sure]) for i in (0, 1)]), trusting=f(true), matched=f(p), grid=GRID, y=y, sd=B.std(ddof=1), mean=B.mean(), reading=(x[0] - m[0]) / u[0], rows=n)      # the first column belongs to the true reading


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--panels', default='third_panels'); ap.add_argument('--folder', default='results/third_certificate'); a = ap.parse_args(); torch.set_num_threads(1); (r, n, i, j), k = choose(a.folder); print('report', j, 'of window', i, 'of', n, f'ratio of the lengths {r:.3f}, median of {k} reports')
    J = load('runs/g_joint_s1')[0].eval(); F = [load(f'runs/f_plain_s{s}')[0].eval() for s in (1, 2)]; d = torch.load(Path(a.panels) / f'{n}.pt', weights_only=False); e = example(J, F, d['X'][i], d['Y'][i], third.seed(n, i, 6), j); L = lambda v: (v[1] - v[0]) / e['sd']
    print('lengths with the true reading: certified', L(e['certified'])[0].round(3), 'trusting', L(e['trusting'])[0].round(3), 'ratio', (L(e['certified'])[0] / L(e['trusting'])[0]).round(3), '| covered for all false readings:', {k: bool(((e[k][0] <= e['y']) & (e['y'] <= e[k][1])).all()) for k in ('certified', 'trusting', 'matched')})
    np.savez_compressed(Path(a.folder) / 'example.npz', **e, network=n, window=i, report=j, ratio=r, key=str(d['keys'][i]), reports=k)


if __name__ == '__main__':
    main()
