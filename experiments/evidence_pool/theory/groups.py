"""The hidden states of groups.py: the chain against a sum over all histories, and what separates true readings that have parted from false ones.

1. *Exactness.* For two sensors and four rows, all 18^4 histories of the conditions and the states of the sensors are written down one by one. The filter, the smoother, the probability of the rows and the weights of the
   reports in groups.py have to agree with the sums over them.
2. *What the coupling is worth.* Let the readings of a group B be true but independent of the others. The mean log evidence of "parted" against "false, with independent densities u" is, per report,
        E log Q(x_B) / prod u(x_j)  =  TC(x_B) + sum KL(Q_j || u)  >=  0,
   where TC is the total correlation of the group: the sum of the entropies of its sensors minus the entropy of the group. It is zero for a single sensor. If the readings are false and independent, the mean is
   -KL(prod u || Q_B) <= 0. Both sides grow with every report. The second part measures these numbers on the densities that the writer gives for development windows.
   Before that, the tables of densities for all sets of sensors at once are compared with the usual way in which the writer answers a report (joint.predictive), for random sets and for both densities Q and Q'.
3. *What a tight main group is worth.* If the sensors of the main group still agree as in the calibration, the conditions have not changed. The mean log evidence of "as in the calibration" against "changed" from a group
   of true readings is E log Q(x_A) / Q'(x_A), Q' being the loosened density. The third part measures it for groups of 3, 6 and 11 sensors.

    python theory/groups.py --panels dev_third_panels --out results/theory/groups.json
"""
import argparse, itertools, json, math, sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import groups, silent, stream
from evaluate import load
from joint import mix_logpdf, predictive
from score_third import RUNS


def exact(rng):
    """Largest differences between groups.Chain and the sum over all histories, for random evidence, calibration rows and reports mixed in time"""
    P, n, q = 2, 2, 2; c = groups.Chain(P, part=.1, join=.3, fail=.05, mend=.1, start=.2, change=.15, split=.4, move=.2); K = 2 * c.K; T = torch.stack([c.move(torch.eye(K, dtype=torch.float64)[i].reshape(2, -1)).reshape(-1) for i in range(K)], 1); assert (T.sum(0) - 1).abs().max() < 1e-12
    E = torch.tensor(rng.normal(0, 2, (n + q, 2, c.K))); order = rng.permutation(n + q); when = np.argsort(order).astype(float); row = [int(i) for i in np.argsort(when)]; H = torch.cartesian_prod(*[torch.arange(K)] * (n + q)); first = c.first.reshape(-1); assert abs(float(first.sum()) - 1) < 1e-12
    lp = first[H[:, 0]].log() + sum(T[H[:, t], H[:, t - 1]].log() for t in range(1, n + q)); own = torch.stack([E[row[t]].reshape(-1)[H[:, t]] for t in range(n + q)], 1); unused, ignored = c.unused.reshape(K, P), c.ignored.reshape(K)
    s, total = c.smooth(E[row]); all_ = lp + own.sum(1); g = torch.softmax(all_, 0); worst = abs(total - float(torch.logsumexp(all_, 0))); worst = max([worst] + [float((g @ unused[H[:, t]] - s[t]).abs().max()) for t in range(n + q)]); lw, changed = c.answer(E[:n], E[n:], when[:n], when[n:])
    for r in range(q):
        t = row.index(n + r); use = [k for k in range(n + q) if row[k] < n or k <= t]; g = torch.softmax(lp + own[:, use].sum(1), 0); w = torch.zeros(2 ** P, dtype=torch.float64).scatter_add_(0, ignored[H[:, t]], g); worst = max(worst, float((w - lw[0, r].double().exp()).abs().max()), abs(float(g[H[:, t] >= c.K].sum()) - float(changed[r])))
    return worst


@torch.no_grad()
def densities(J, panels, rng, count=20):
    """Largest differences of log Q(x_S) and log Q(y | x_S) between groups.tables and joint.predictive, one window of every network, `count` random sets S"""
    worst = [0., 0.]
    for n in ('usgs_ny', 'usgs_wa', 'dwd_p', 'aurn_pm25'):
        d = torch.load(Path(panels) / f'{n}.pt', weights_only=False); i = len(d['X']) // 2; X, Y = d['X'][i].astype(float), d['Y'][i].astype(float); c = stream.window(X, Y, np.isfinite(X[:48]), 48); w = J.write(c); z, there, y = c['qx'], c['qnat'].float(), c['qy']
        for v in (w, groups.loosened(w)):
            x, xy, _ = groups.tables(v, z, there, y)
            for k in rng.choice(np.arange(1, 2 ** 11), count, replace=False):
                m = there * torch.tensor([(int(k) >> j) & 1 for j in range(11)], dtype=torch.float32); *law, lz = predictive(v, z, m); use = m[0].sum(-1) > 0; worst = [max(worst[0], float((lz[0] - x[:, k])[use].abs().max())), max(worst[1], float((mix_logpdf(*law, y)[0] - (xy - x)[:, k])[use].abs().max()))]
    return worst


@torch.no_grad()
def coupling(J, panels, count, rng):
    """Mean log evidence per report of "parted" against "false" for groups of 1 to 5 random sensors, when their readings are true (drawn from another report of the window) and when they are false (every sensor from another report on its own)"""
    R = {}
    for n in ('usgs_ny', 'usgs_wa', 'dwd_p', 'aurn_pm25'):
        d = torch.load(Path(panels) / f'{n}.pt', weights_only=False)
        for i in np.linspace(5, len(d['X']) - 6, count).astype(int):
            X, Y = d['X'][i].astype(float), d['Y'][i].astype(float); c = stream.window(X, Y, np.isfinite(X[:48]), 48); w = J.write(c); z, there = c['qx'], c['qnat'].float(); full = np.flatnonzero(there[0].all(1).numpy())
            if len(full) < 12:
                continue
            for k in (1, 2, 3, 5):
                B = rng.choice(11, k, replace=False); bits = int((2 ** B).sum())
                for name in ('true', 'false'):
                    r = rng.permutation(full); v = z[:, r].clone()                          # every row is a true report; only the sensors of B are looked at
                    if name == 'false':
                        for j in B:
                            v[0, :, j] = z[0, rng.permutation(full), j]
                    x, _, u = groups.tables(w, v, torch.ones_like(v)); R.setdefault(f'{name}|{k}', []).append(float((x[:, bits] - u[:, B].sum(1)).mean()))
            one, two, _ = groups.pair(w, z[:, full], torch.ones_like(z[:, full]))
            for k in (3, 6, 11):
                B = rng.choice(11, k, replace=False); bits = int((2 ** B).sum()); R.setdefault(f'tight|{k}', []).append(float((one[0][:, bits] - two[0][:, bits]).mean()))
    return {k: dict(windows=len(v), mean=float(np.mean(v)), median=float(np.median(v)), share_right=float(np.mean((np.array(v) > 0) != k.startswith('false')))) for k, v in R.items()}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--panels', default='dev_third_panels'); ap.add_argument('--count', type=int, default=12); ap.add_argument('--out'); a = ap.parse_args(); torch.set_num_threads(1); rng = np.random.default_rng(0)
    e = max(exact(rng) for _ in range(5)); print('largest difference between the chain and the sum over all histories', e); assert e < 1e-6                   # the weights are returned in single precision
    J = load(RUNS['writer'])[0].eval(); t = densities(J, a.panels, rng); print('largest differences between the tables of all sets and the usual answers: log Q(x_S), log Q(y | x_S)', t); assert max(t) < 1e-2                   # single precision
    R = dict(largest_difference=e, largest_difference_densities=t, coupling=coupling(J, a.panels, a.count, rng)); [print(k, v) for k, v in R['coupling'].items()]
    if a.out:
        Path(a.out).write_text(json.dumps(R, indent=1))


if __name__ == '__main__':
    main()
