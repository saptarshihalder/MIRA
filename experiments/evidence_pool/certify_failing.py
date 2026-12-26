"""Certified intervals although sensors report false readings during the calibration as well (Theorem 6, last part; PROTOCOL.md, third test, item 7).

certificate.py writes its densities from all columns of the calibration table. Its guarantee for silent failures needs calibration rows without false readings. Here every set S of P - k sensors
has densities of its own, written from the columns of S and the target only. If the false readings come from at most k sensors, one of the sets holds none of them, and its interval depends on
exchangeable rows only. The union of the intervals over all sets therefore covers the target with probability at least 1 - 2 alpha, whatever these sensors report in calibration rows and
reports, and nobody has to know which sensors they are.

    for i in 0 1 2 3; do python certify_failing.py --panels third_panels --out results/third_failing --every 4 --part $i/4 & done; wait
    python certify_failing.py --out results/third_failing --summary results/third_failing/analysis.json

Windows and reports as in certify.py: the calibration rows in which all sensors were read (at least 39) and six reports drawn from those in which all were read; k = 1. Conditions:
healthy    no fault
faulty     one sensor fails at a random instant of the window, in one of the five ways of faults.py, and is false from then on, in calibration rows and reports
impostor   one sensor repeats the target in all calibration rows. In every report it is wrong by .1 to 3 standard deviations of the target (log-uniform), up or down. A system that weighs the readings can recognize
           this only as far as the other sensors contradict it.
The central 90% intervals of the systems without a certificate are made from all calibration rows and all reports of the window and are judged at the same six reports.
"""
import argparse, json, time
from pathlib import Path
import numpy as np
import torch
import certificate as C
import faults, third
from analyze_second import ratio
from analyze_third import read, share
from certify import LEAST, NS, REPORTS, family, nominal, turn
from evaluate import load
from fetch_third import NETS
from score_third import RUNS
from stream_third import MORE, answers

ALPHA, CONDITIONS, NOMINAL = (.05, .1), ('healthy', 'faulty', 'impostor'), ('stream', 'upt', 'trust', 'trained', 'whole', 'told')


@torch.no_grad()
def window(N, X, Y, when, seed):
    """X (96, P) with nan for missing readings, Y (96,), times of the rows -> dict of arrays, or None if too few rows are complete"""
    whole = np.isfinite(X).all(1); cal, rep = np.flatnonzero(whole[:NS]), NS + np.flatnonzero(whole[NS:]); rng = np.random.default_rng(seed); g = lambda: torch.Generator().manual_seed(int(np.random.default_rng((*seed, 9)).integers(2 ** 31))); J = N['writer']
    if len(cal) < LEAST or len(rep) < REPORTS:
        return None
    rep = np.sort(rng.choice(rep, REPORTS, replace=False)); n, P = len(cal), X.shape[1]; B = Y[cal]; sd = B.std(ddof=1); y = torch.as_tensor(Y[rep], dtype=torch.float32); V, full = family(1, P), torch.ones(1, P); R = dict(n=n)
    size = lambda L, U: ((U - L).clamp_min(0) / sd).numpy(); hit = lambda L, U: ((y >= L) & (y <= U)).numpy(); Z, true = {'healthy': X}, {'healthy': np.ones(X.shape, bool)}; Z['faulty'], true['faulty'] = faults.whole(X, when, NS, 1, (*seed, 1)); j, lie = int(rng.integers(P)), rng.choice([-1., 1.], len(X)) * np.exp(rng.uniform(np.log(.1), np.log(3), len(X))); R['lie'] = lie[rep]; some = np.isfinite(X).any(1); Z['impostor'], true['impostor'] = X.copy(), np.ones(X.shape, bool)
    Z['impostor'][:, j] = np.where(np.isfinite(X[:, j]), Y + np.where(np.arange(len(X)) < NS, 0., lie * sd), np.nan); true['impostor'][:, j] = False
    for c in CONDITIONS:
        A = Z[c]; D = C.LeaveOneOut(J, A[cal], B); own = D.strangeness(D.x, D.y, full)[:, 0]; t, law = D.silent(V, g()); R[f'false|{c}'] = (~true[c][rep]).any(1)
        for a, (L, U) in D.intervals(D.readings(A[rep]), full, own, ALPHA).items():
            R[f'ordinary|{c}|{a}'] = np.stack((size(L[:, 0], U[:, 0]), hit(L[:, 0], U[:, 0])))
        for a, (L, U) in D.intervals(D.readings(A[rep]), V, t, ALPHA, law).items():
            L, U, _ = C.union(L, U); R[f'all|{c}|{a}'] = np.stack((size(L, U), hit(L, U)))
        ends, each = {a: [] for a in ALPHA}, {a: [] for a in ALPHA}
        for S in V:
            i = np.flatnonzero(S.numpy()); D = C.LeaveOneOut(J, A[cal][:, i], B); one = torch.ones(1, len(i)); t, law = D.silent(one, g())
            for a, (L, U) in D.intervals(D.readings(A[rep][:, i]), one, t, ALPHA, law).items():
                ends[a].append((L[:, 0], U[:, 0])); each[a].append(hit(L[:, 0], U[:, 0]))
        for a in ALPHA:
            L, U, _ = C.union(*(torch.stack([v[m] for v in ends[a]], -1) for m in (0, 1))); R[f'own|{c}|{a}'] = np.stack((size(L, U), hit(L, U))); R[f'each|{c}|{a}'] = np.stack(each[a])
        E, ys, _, _ = answers(N, A[some], Y[some], when[some], true[c][some], int(some[:NS].sum()), g); at = (np.cumsum(some) - 1)[rep] - some[:NS].sum(); R[f'nominal|{c}'] = np.stack([nominal(E[s], ys[0])[at] for s in NOMINAL])                # rows without any reading are left out
    return {k: np.array(v) for k, v in R.items()}


def summary(folder, out):
    nets = sorted({f.name.rsplit('_', 1)[0] for f in Path(folder).glob('*_[0-9]*.npz')}); A, G, _ = read(folder, nets); R = dict(windows=len(G), groups=len(set(G)), rows=float(A['n'].mean()), covered={}, length={}, nominal={}, each={}); show = lambda v: f"{100 * v['mean']:.1f} [{100 * v['lo']:.1f}, {100 * v['hi']:.1f}]"
    for c in CONDITIONS:
        for a in ALPHA:
            for k in ('ordinary', 'all', 'own'):
                R['covered'][f'{k}|{c}|{a}'] = share(A[f'{k}|{c}|{a}'][:, 1], G)
                if k != 'ordinary':
                    R['length'][f'{k}|{c}|{a}'] = ratio(A[f'{k}|{c}|{a}'][:, 0].mean(-1), A[f'ordinary|healthy|{a}'][:, 0].mean(-1), G)
            e = A[f'each|{c}|{a}']; R['each'][f'{c}|{a}'] = share(e, G) | dict(lowest=float(e.mean((0, 2)).min()))
        for i, s in enumerate(NOMINAL):
            R['nominal'][f'{s}|{c}'] = share(A[f'nominal|{c}'][:, i], G)
    Path(out).write_text(json.dumps(R, indent=1)); print(R['windows'], 'windows', R['groups'], 'groups,', round(R['rows'], 1), 'calibration rows')
    for a in ALPHA:
        print(f'alpha {a}, guarantee {100 - 200 * a:.0f}%'); [print(f'  {c:9s}', ' '.join(f"{k} {show(R['covered'][f'{k}|{c}|{a}'])}" for k in ('ordinary', 'all', 'own')), '| length / ordinary without fault', ' '.join(f"{k} {v['ratio']:.2f} [{v['lo']:.2f}, {v['hi']:.2f}]" for k in ('all', 'own') for v in [R['length'][f'{k}|{c}|{a}']]), '| each set', show(R['each'][f'{c}|{a}']), 'lowest', round(100 * R['each'][f'{c}|{a}']['lowest'], 1)) for c in CONDITIONS]
    print('nominal 90% intervals', {c: {s: show(R['nominal'][f'{s}|{c}']) for s in NOMINAL} for c in CONDITIONS})


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--panels', default='third_panels'); ap.add_argument('--out', required=True); ap.add_argument('--nets', default=''); ap.add_argument('--every', type=int, default=4); ap.add_argument('--windows', type=int, default=0, help='this many windows of every network, for development'); ap.add_argument('--part', default='0/1'); ap.add_argument('--summary', default=''); a = ap.parse_args()
    if a.summary:
        return summary(a.out, a.summary)
    torch.set_num_threads(1); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); part, parts = map(int, a.part.split('/')); N = {k: load(r)[0].eval() for k, r in (RUNS | MORE).items()}; t0 = time.time(); names = a.nets.split(',') if a.nets else [n for n in (*NETS, 'usgs_ny', 'usgs_wa', 'dwd_p', 'aurn_pm25') if (Path(a.panels) / f'{n}.pt').exists()]
    for n in names:
        d = torch.load(Path(a.panels) / f'{n}.pt', weights_only=False); use = (np.linspace(0, len(d['X']) - 1, a.windows).astype(int) if a.windows else turn(d['keys'], a.every))[part::parts]; R, done = {}, []
        for i in use:
            X, Y = d['X'][i].astype(float), d['Y'][i].astype(float); seed = third.seed(n, int(i), 90); when = np.asarray(d['time'][i]).astype(float) if 'time' in d else np.r_[np.arange(NS) * 2., np.random.default_rng((*seed, 5)).permutation(len(X) - NS) * 2. + 1]; r = window(N, X, Y, when, seed)
            if r is not None:
                done.append(i); [R.setdefault(k, []).append(v) for k, v in r.items()]; print(n, i, f'{time.time() - t0:.0f}s', flush=True)
        np.savez_compressed(out / f'{n}_{part}.npz', index=np.array(done), keys=np.array(d['keys'])[done], digest=d.get('digest', ''), asked=len(use), **{k: np.stack(v) for k, v in R.items()}); print(n, len(done), 'of', len(use), 'windows', f'{time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
