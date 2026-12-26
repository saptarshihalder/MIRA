"""Certified intervals from all subsets of the working sensors (PROTOCOL.md, item 11): the guarantee of Theorem 6 for announced failures, with shorter intervals.

With one threshold per calibration row for a family of sets, the certified intervals C_R(x_R) of all sets R of the family cover the target at once with probability at least 1 - 2 alpha. So the
intersection of C_R(x_R) over all subsets R of the working sensors S covers it as well, for all S at once, and it is never longer than C_S(x_S). An empty intersection has probability at most
2 alpha; then C_S(x_S) is used, which can only add coverage. "All 2,048 intersections cover the target" and "all 2,048 intervals C_S cover it" are the same event, because each C_S is one of the
intersected sets of S.

    python lattice.py --panels third_panels --out results/third_lattice --part 0/4          windows that certify.py --every 2 did not use
    python lattice.py --out results/third_lattice --summary results/third_lattice/analysis.json

A window gives its complete calibration rows (at least 39) and two reports in which all sensors were read; 0, 3, 6 or 9 sensors are lost in a random order. `own`: ordinary interval, every set with a threshold of
its own (valid only if the failures do not depend on the readings); `all`: one threshold for all 2,048 sets; `inside`: the intersection. Lengths are in standard deviations of the calibration targets.
"""
import argparse, json, math, time
from pathlib import Path
import numpy as np
import torch
import certificate as C
import third
from certify import ALPHA, LEAST, LOST, NS, turn
from evaluate import load
from fetch_third import NETS

REPORTS, RULES = 2, ('own', 'all', 'inside')


def inside(L, U, P):
    """L, U (Q, 2^P): lower and upper ends for all sets of sensors, column i without the sensors of the bits of i. -> ends of the intersection over all subsets of every set; the interval of the set itself where it is empty"""
    lo, hi = L.clone(), U.clone(); index = torch.arange(2 ** P)
    for j in range(P):                                                                     # one sensor after the other: a set with sensor j also gets the ends of the set without it
        i = index[((index >> j) & 1) == 0]; lo[:, i] = torch.maximum(lo[:, i], lo[:, i + 2 ** j]); hi[:, i] = torch.minimum(hi[:, i], hi[:, i + 2 ** j])
    none = lo > hi; return torch.where(none, L, lo), torch.where(none, U, hi)


def ends(D, x, t, alpha, chunk=6):
    """Ends of C_S(x_S) for all 2^P sets with the thresholds t (n,), in the units of the data, as LeaveOneOut.intervals, a few densities at a time because of the memory: {alpha: (Q, 2^P) twice}"""
    z = D.readings(x); lo, hi = [], []
    for i in range(0, D.n, chunk):
        s = slice(i, i + chunk); parts, lz = C.answers(D.w[s], z[s]); l, u = C.ends(C.heaviest(parts), (-t[s]).exp()[:, None, None].expand(lz.shape)); lo.append(l * D.yscale[s][:, None, None] + D.yloc[s][:, None, None]); hi.append(u * D.yscale[s][:, None, None] + D.yloc[s][:, None, None])
    lo, hi = torch.cat(lo).sort(0).values, torch.cat(hi).sort(0, descending=True).values; r = {a: int(math.floor(a * (D.n + 1) + 1e-9)) - 1 for a in alpha}; return {a: (lo[i], hi[i]) for a, i in r.items()}


@torch.no_grad()
def window(J, X, Y, seed):
    """X (96, P) with NaN for missing readings, Y (96,) -> dict of arrays, or None if too few rows are complete"""
    whole = np.isfinite(X).all(1); cal, rep = np.flatnonzero(whole[:NS]), NS + np.flatnonzero(whole[NS:]); rng = np.random.default_rng(seed)
    if len(cal) < LEAST or len(rep) < REPORTS:
        return None
    rep = np.sort(rng.choice(rep, REPORTS, replace=False)); A, B, x, y = X[cal], Y[cal], X[rep], torch.as_tensor(Y[rep], dtype=torch.float32); n, P = A.shape; sd = B.std(ddof=1); D = C.LeaveOneOut(J, A, B); own = D.strangeness(D.x, D.y, None, 6)[:, 0]; worst = own.amax(1)
    V = torch.ones(REPORTS, len(LOST), P); [V[r, i].__setitem__(torch.as_tensor(o[:k]), 0.) for r, o in enumerate([rng.permutation(P) for _ in range(REPORTS)]) for i, k in enumerate(LOST)]; code = ((1 - V) @ 2. ** torch.arange(P)).long(); R = dict(n=n, mask=V.numpy().astype(bool))
    I = [D.intervals(D.readings(x[r:r + 1]), V[r], own[:, code[r]], ALPHA) for r in range(REPORTS)]; E = ends(D, x, worst, ALPHA)
    for a in ALPHA:
        L, U = E[a]; lo, hi = inside(L, U, P); r = torch.arange(REPORTS)[:, None]
        for name, (l, u) in dict(own=tuple(torch.cat([i[a][s] for i in I]) for s in (0, 1)), all=(L[r, code], U[r, code]), inside=(lo[r, code], hi[r, code])).items():
            R[f'length|{name}|{a}'] = ((u - l).clamp_min(0) / sd).numpy(); R[f'hit|{name}|{a}'] = ((y[:, None] >= l) & (y[:, None] <= u)).numpy()
        R[f'whole|{a}'] = ((y[:, None] >= L) & (y[:, None] <= U)).all(1).numpy(); R[f'whole_inside|{a}'] = ((y[:, None] >= lo) & (y[:, None] <= hi)).all(1).numpy(); R[f'empty|{a}'] = (L.amax(1) > U.amin(1)).numpy()
    return {k: np.array(v) for k, v in R.items()}


def summary(folder, out):
    from analyze_third import read, share
    A, G, N = read(folder, [n for n in (*NETS, 'usgs_ny', 'usgs_wa', 'dwd_p', 'aurn_pm25') if list(Path(folder).glob(f'{n}_[0-9]*.npz'))]); res = dict(windows=len(G), groups=len(set(G)), per_network={n: int((N == n).sum()) for n in dict.fromkeys(N)}, whole={}, hit={}, length={}, without={}, empty={}); print(res['windows'], 'windows,', res['groups'], 'groups')
    from analyze_second import interval
    for a in ALPHA:
        for k in ('whole', 'whole_inside'):
            res['whole'][f'{k}|{a}'] = share(A[f'{k}|{a}'].astype(float).mean(1), G)
        res['empty'][str(a)] = float(A[f'empty|{a}'].mean()); print('alpha', a, '| target covered under all 2,048 sets at once', res['whole'][f'whole|{a}'], '| with the intersections', res['whole'][f'whole_inside|{a}'], '| empty intersections', round(res['empty'][str(a)], 4))
        for i, k in enumerate(LOST):
            for r in RULES:
                res['hit'][f'{r}|{k}|{a}'] = share(A[f'hit|{r}|{a}'][:, :, i].astype(float).mean(1), G)
            v = {r: A[f'length|{r}|{a}'][:, :, i].astype(float) for r in RULES}; ok = np.all([np.isfinite(x) for x in v.values()], 0); u = ok.any(1); res['without'][f'{k}|{a}'] = int((~ok).sum())      # reports without a finite interval (for example a constant target) are left out of the ratios
            v = {r: np.log(np.maximum(np.where(ok, x, np.nan), 1e-6))[u] for r, x in v.items()}; v = {r: np.nanmean(x, 1) for r, x in v.items()}
            for p, q in (('all', 'own'), ('inside', 'own'), ('inside', 'all')):
                m = np.array([(v[p] - v[q])[G[u] == g].mean() for g in sorted(set(G[u]))]); x = dict(zip(('ratio', 'lo', 'hi'), map(float, np.exp(interval(m, .95))))); res['length'][f'{p}/{q}|{k}|{a}'] = x | dict(shorter=float((v[p] < v[q] - 1e-6).mean()))
            print(f'  {k} lost: length', ' '.join(f"{p} {x['ratio']:.3f} [{x['lo']:.3f}, {x['hi']:.3f}]" for p in ('all/own', 'inside/own', 'inside/all') for x in [res['length'][f'{p}|{k}|{a}']]), '| covered', {r: round(100 * res['hit'][f'{r}|{k}|{a}']['mean'], 1) for r in RULES})
    Path(out).write_text(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--panels', default='third_panels'); ap.add_argument('--nets', default=','.join(NETS)); ap.add_argument('--out', required=True); ap.add_argument('--part', default='0/1'); ap.add_argument('--windows', type=int, default=0, help='this many windows of every network, evenly spread (development windows)'); ap.add_argument('--writer', default='runs/g_joint_s1'); ap.add_argument('--summary', default=''); a = ap.parse_args()
    if a.summary:
        return summary(a.out, a.summary)
    torch.set_num_threads(1); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); part, parts = map(int, a.part.split('/')); J = load(a.writer)[0].eval(); t0 = time.time()
    for n in a.nets.split(','):
        d = torch.load(Path(a.panels) / f'{n}.pt', weights_only=False); use = (np.linspace(0, len(d['X']) - 1, a.windows).astype(int) if a.windows else np.setdiff1d(np.arange(len(d['X'])), turn(d['keys'], 2)))[part::parts]; R, done = {}, []
        for i in use:
            r = window(J, np.asarray(d['X'][i], float), np.asarray(d['Y'][i], float), third.seed(n, int(i), 8))
            if r is not None:
                done.append(i); [R.setdefault(k, []).append(v) for k, v in r.items()]; print(n, len(done), f'{time.time() - t0:.0f}s', flush=True) if a.windows else None
        if done:
            np.savez_compressed(out / f'{n}_{part}.npz', index=np.array(done), keys=np.array(d['keys'])[done], digest=d.get('digest', ''), asked=len(use), **{k: np.stack(v) for k, v in R.items()})
        print(n, len(done), 'of', len(use), 'windows', f'{time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
