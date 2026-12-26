"""Certified diagnosis: name the sensors that report false values, with a guaranteed rate of false accusations (Theorem 6, part (c)).

The strangeness of a set S of sensors says how badly one of its readings fits to the others: the largest misfit of log Q(x_j | x_S without j) over the sensors j of S, where the
misfit is minus the logarithm of the lower tail probability under the density itself (normal law with the mean and the standard deviation of 64 rows drawn from the density). A state
that moves all sensors together, such as a flood, is not strange in this sense. The family holds all sets of at least P - K sensors. Every calibration row i has one threshold t_i, its
largest strangeness under any set of the family when the density is written without this row. A set is *consistent* with a report if fewer than
(1 - alpha)(n + 1) of the n densities find its readings stranger than their t_i. If the calibration rows and the report are exchangeable, then with probability at least 1 - 2 alpha
every set of the family that holds only true readings is consistent. On this event, for every k <= K at once:

  accused   if at most k readings are false, a sensor that belongs to no consistent set of P - k sensors has reported a false value;
  at least  if no set of P - k sensors is consistent, more than k readings are false.

    python diagnose.py --panels third_panels --nets ca_flow,... --out results/third_diagnosis --part 0/4 [--every 2]
    python diagnose.py --out results/third_diagnosis --summary results/third_diagnosis/analysis.json
    python diagnose.py --lab ../../data_snapshots/lab/readings.npz --out results/lab_diagnosis.npz --summary results/lab_diagnosis.json        the laboratory of lab.py

A window gives its complete calibration rows (at least 39) and all complete reports. Faults of faults.py are put into the reports as in score_third.py, in 0, 1, 2 or 3 sensors.
"""
import argparse, itertools, json, time
from pathlib import Path
import numpy as np
import torch
import certificate as C
import faults
import third
from certify import ALPHA, LEAST, NS, REPORTS, turn
from complete import fill
from evaluate import load
from silent import evidence_all

MOST = 2                                                                         # K, the largest number of false readings that is allowed for


def sets(K=MOST, P=11):
    """All sets of at least P - K sensors, (M, P)."""
    return torch.tensor([[0. if j in c else 1. for j in range(P)] for k in range(K + 1) for c in itertools.combinations(range(P), k)])


class Judge:
    """D: certificate.LeaveOneOut of the n complete calibration rows. kind: 'each' compares every reading with the others of its set; 'joint' uses the density of all readings of the
    set (only for the comparison on development windows)."""
    def __init__(self, D, g, K=MOST, kind='each', m=64, chunk=8):
        n, P = D.n, D.x.shape[2]; q = torch.zeros(n, 1, P); self.D, self.V, self.chunk, self.kind = D, sets(K, P), chunk, kind; self.W = sets(K + 1, P) if kind == 'each' else self.V; code = {tuple(v): i for i, v in enumerate(self.W.int().tolist())}
        self.pair = [[(code[tuple(v)], code[tuple(v[:j] + [0] + v[j + 1:])]) for j in range(P) if v[j]] for v in self.V.int().tolist()] if kind == 'each' else None; e = self.fit(fill(D.w, q, q, m, g, even=False)[:, 0]); self.law = [(a.mean(1), a.std(1)) for a in e]; self.own = self.strange(D.x)[:, 0]

    def fit(self, x):
        """List over the sets of the family: log densities (n, Q, readings of the set) of every reading given the others, or of all of them together."""
        e = torch.cat([evidence_all(self.D.w[slice(i, i + self.chunk)], x[i:i + self.chunk], self.W) for i in range(0, self.D.n, self.chunk)])
        return [torch.stack([e[..., a] - e[..., b] for a, b in p], -1) for p in self.pair] if self.kind == 'each' else [e[..., i:i + 1] for i in range(len(self.V))]

    def strange(self, x):
        """Strangeness of every set for the reports x (n, Q, P): (n, Q, M)."""
        return torch.stack([C.misfit(a, l).amax(-1) for a, l in zip(self.fit(x), self.law)], -1)

    def consistent(self, z, alpha):
        """Which sets are consistent with the reports z (Q, P), in the units of the data: {level: (Q, M)}, for the family of the sets of at least P - K sensors, K = 1, 2, ... in turn."""
        s = self.strange(self.D.readings(z)); P = self.V.shape[1]; out = {}
        for K in range(1, int(P - self.V.sum(1).min()) + 1):
            use = self.V.sum(1) >= P - K; c = (s > self.own[:, use].amax(1)[:, None, None]).sum(0); out |= {(K, a): (c < (1 - a) * (self.D.n + 1) - 1e-9) & use for a in alpha}
        return out

    def verdict(self, ok, k):
        """Accused sensors (Q, P) if at most k readings are false, and whether more than k must be false (Q,)."""
        s = ok[:, self.V.sum(1) == self.V.shape[1] - k]; V = self.V[self.V.sum(1) == self.V.shape[1] - k]; return (s.float() @ V) == 0, ~s.any(1)


@torch.no_grad()
def window(J, X, Y, seed, kinds=('each',)):
    whole = np.isfinite(X).all(1); cal, rep = np.flatnonzero(whole[:NS]), NS + np.flatnonzero(whole[NS:])
    if len(cal) < LEAST or len(rep) < REPORTS:
        return None
    A, x = X[cal], X[rep]; n, P = A.shape; g = torch.Generator().manual_seed(int(np.random.default_rng(seed).integers(2 ** 31))); D = C.LeaveOneOut(J, A, Y[cal]); T = {t: Judge(D, g, kind=t) for t in kinds}; R = dict(n=n, reports=len(rep), place=np.pad(rep, (0, NS - len(rep)), constant_values=-1)); pad = lambda a: np.pad(a, ((0, NS - len(rep)),) + ((0, 0),) * (a.ndim - 1))
    m, u = A.mean(0), np.maximum(A.std(0), 1e-4 * (1 + np.abs(A.mean(0)))); b = dict(qx=torch.as_tensor((x - m) / u)[None], qnat=torch.ones(1, len(rep), P), sx=torch.as_tensor((A - m) / u)[None], sm=torch.ones(1, n, P))
    for c in range(4):
        z, ok = [v[0].numpy() for v in faults.inject(b, c, [(*seed, c)])[:2]] if c else (b['qx'][0].numpy(), np.ones((len(rep), P))); R[f'false|{c}'], R[f'size|{c}'] = pad(ok < 1), pad(np.abs(z - b['qx'][0].numpy())).astype('float16')
        for t, judge in T.items():
            for (K, a), ok in judge.consistent(z * u + m, ALPHA).items():
                for k in range(K + 1):
                    who, more = judge.verdict(ok, k); name = f'{K}|{k}|{a}|{c}' + ('' if t == 'each' else f'|{t}'); R[f'accused|{name}'], R[f'more|{name}'] = pad(who.numpy()), pad(more.numpy())
    return {k: np.array(v) for k, v in R.items()}


def summary(folder, out, kind='each'):
    """Shares with the groups of network and period as units. If no set is consistent, the report raises an alarm and nobody is named."""
    from analyze_third import read, share
    from fetch_third import NETS
    names = {f.name.rsplit('_', 1)[0] for f in folder.glob('*_[0-9]*.npz')}; A, G, N = read(folder, [n for n in NETS if n in names] + sorted(names - set(NETS))); R = dict(windows=len(G), groups=len(set(G)), reports=int(A['reports'].sum()), per_network={str(n): int((N == n).sum()) for n in dict.fromkeys(N)}); there = A['place'] >= 0
    x = '' if kind == 'each' else f'|{kind}'
    for a, K, c in itertools.product(ALPHA, range(1, MOST + 1), range(4)):
        f = A[f'false|{c}'].astype(bool); n = f.sum(-1); w, alarm = A[f'accused|{K}|{K}|{a}|{c}{x}'].astype(bool), A[f'more|{K}|{K}|{a}|{c}{x}'].astype(bool); few = there & (n <= K); w = w & ~alarm[..., None]; bad = (w & ~f).any(-1); r = R[f'{a}|{K}|{c}'] = {}
        least = np.maximum.reduce([np.where(A[f'more|{K}|{k}|{a}|{c}{x}'].astype(bool), k + 1, 0) for k in range(K + 1)])                      # at least so many readings are false
        r['error'] = share(np.where(few, bad | alarm | (least > n), np.nan), G); r['wrong_name'] = share(np.where(there, bad & ~alarm, np.nan), G); r['alarm'] = share(np.where(there, alarm, np.nan), G); r['alarm_few'] = share(np.where(few, alarm, np.nan), G)
        if c:
            z = A[f'size|{c}'].astype(float); r['named'] = share(np.where(f, w, np.nan), G); r['named_or_alarm'] = share(np.where(f, w | alarm[..., None], np.nan), G); r['by_size'] = [[lo, hi, int((f & (z >= lo) & (z < hi)).sum()), float(w[f & (z >= lo) & (z < hi)].mean())] for lo, hi in ((0, 1), (1, 2), (2, 3), (3, 5), (5, 40)) if (f & (z >= lo) & (z < hi)).any()]
        r['networks'] = {str(m): share(np.where(few, bad | alarm | (least > n), np.nan)[N == m], G[N == m])['mean'] for m in dict.fromkeys(N)}
        print(f'level {a} K {K} faulty {c} | error {r["error"]["mean"]:.3f} [{r["error"]["lo"]:.3f}, {r["error"]["hi"]:.3f}] (guarantee {2 * a:.2f}) alarm {r["alarm"]["mean"]:.3f}' + (f' | false readings named {r["named"]["mean"]:.3f}, by size {[round(b[3], 2) for b in r["by_size"]]} {[b[2] for b in r["by_size"]]}' if c else ''))
    Path(out).write_text(json.dumps(R, indent=1))


@torch.no_grad()
def laboratory(file, out, table):
    """The same for every eighth report with all readings of every target of lab.py. The reports come after the calibration, so nothing is guaranteed."""
    import lab
    J = load('runs/g_joint_s1')[0].eval(); R = {}
    for w in lab.windows(file):
        q = np.flatnonzero(w['known'] & np.isfinite(w['X'][NS:]).all(1))[::lab.EVERY]
        if not len(q):
            continue
        T = Judge(C.LeaveOneOut(J, w['X'][:NS], w['Y'][:NS]), torch.Generator().manual_seed(int(np.random.default_rng(third.seed('lab', w['sensor'], 7)).integers(2 ** 31)))); low, far = (w[k][q] for k in ('volt', 'far')); low = np.where(np.isfinite(low), low < lab.VOLT, np.nan)
        for (K, a), ok in {k: torch.cat([o[k] for o in I]) for I in [[T.consistent(w['X'][NS:][q[i:i + 8]], ALPHA) for i in range(0, len(q), 8)]] for k in I[0]}.items():
            for k in range(K + 1):
                who, more = T.verdict(ok, k); R.setdefault(f'accused|{K}|{k}|{a}', []).append(who.numpy()); R.setdefault(f'more|{K}|{k}|{a}', []).append(more.numpy())
        [R.setdefault(k, []).append(v) for k, v in dict(sensor=np.full(len(q), w['sensor']), low=low.astype('float16'), far=far.astype('float16'), report=q).items()]
    R = {k: np.concatenate(v) for k, v in R.items()}; np.savez_compressed(out, **R); low, far = R['low'] == 1, R['far'].astype(float); f = low & (far > 5); n = f.sum(1); S = dict(reports=len(n), targets=len(set(R['sensor'])), false=int(f.sum()), with_false=int((n > 0).sum()))
    for a, K in itertools.product(ALPHA, range(1, MOST + 1)):
        alarm = R[f'more|{K}|{K}|{a}']; w = R[f'accused|{K}|{K}|{a}'] & ~alarm[:, None]; r = S[f'{a}|{K}'] = dict(named=float(w[f].mean()), named_or_alarm=float((w | alarm[:, None])[f].mean()), healthy=float(w[R['low'] == 0].mean()), low_but_right=float(w[low & ~f].mean()), by_number={})
        for m in range(4):
            u = n == m if m < 3 else n >= 3; least = np.maximum.reduce([np.where(R[f'more|{K}|{k}|{a}'], k + 1, 0) for k in range(K + 1)])
            r['by_number'][str(m)] = dict(reports=int(u.sum()), named=float(w[u][f[u]].mean()) if m else None, alarm=float(alarm[u].mean()), wrong_name=float((w & (R['low'] == 0))[u].any(1).mean()), wrong_number=float((least > (low & (far > 1)).sum(1))[u].mean()), found_a_fault=float((least > 0)[u].mean()))
        print('level', a, 'K', K, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k != 'by_number'}, {m: {k: (round(v, 3) if isinstance(v, float) else v) for k, v in x.items()} for m, x in r['by_number'].items()})
    Path(table).write_text(json.dumps(S, indent=1))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--panels', default='third_panels'); ap.add_argument('--lab', default=''); ap.add_argument('--nets', default=''); ap.add_argument('--summary', default=''); ap.add_argument('--out', required=True); ap.add_argument('--part', default='0/1'); ap.add_argument('--every', type=int, default=1); ap.add_argument('--limit', type=int, default=0); ap.add_argument('--kinds', default='each'); a = ap.parse_args()
    if a.lab:
        torch.set_num_threads(1); return laboratory(a.lab, a.out, a.summary)
    if a.summary:
        return summary(Path(a.out), a.summary, a.kinds)
    torch.set_num_threads(1); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); part, parts = map(int, a.part.split('/')); J = load('runs/g_joint_s1')[0].eval(); t0 = time.time()
    for n in a.nets.split(','):
        d = torch.load(Path(a.panels) / f'{n}.pt', weights_only=False); use = turn(d['keys'], a.every)[:a.limit or None][part::parts]; R, done = {}, []
        for i in use:
            r = window(J, d['X'][i], d['Y'][i], third.seed(n, int(i), 7), a.kinds.split(','))
            if r is not None:
                done.append(i); [R.setdefault(k, []).append(v) for k, v in r.items()]
        np.savez_compressed(out / f'{n}_{part}.npz', index=np.array(done), keys=np.array(d['keys'])[done], digest=d['digest'], asked=len(use), **{k: np.stack(v) for k, v in R.items()}); print(n, len(done), 'of', len(use), 'windows', f'{time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
