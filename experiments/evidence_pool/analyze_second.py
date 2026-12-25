"""All comparisons of the second test (PROTOCOL.md, second test), from the files of score_second.py and tabpfn_second.py.

    python analyze_second.py --scores results/second --out results/second/analysis.json
The scores of the 48 targets are averaged within each group (one network and one window of time); the logarithm of the ratio of two
methods is averaged over the groups, with a t interval. The scores of the three training seeds are averaged before the ratio is taken.
Primary: eleven comparisons with Bonferroni intervals (joint level 95%). Everything else is descriptive, with 95% intervals.
"""
import argparse, json, math
from pathlib import Path
import numpy as np
from scipy import stats
import data

LOST, SEEDS = (0, 3, 6, 9), ('s1', 's2', 's3'); MET = ('crps', 'se', 'bin', 'cov')


def read(folder, nets=tuple(data.NETS)):
    """{system: (windows, lost, metrics)}, groups, names of the networks, keys of the windows"""
    S, G, N, K = {}, [], [], []
    for n in nets:
        z = np.load(Path(folder) / f'{n}.npz'); v, names = z['scores'].astype(float), [str(s) for s in z['systems']]; k = [str(x) for x in z['keys']]
        for f in [f for f in (Path(folder) / f'part_{n}.npz', Path(folder) / f'tabpfn_{n}.npz') if f.exists()]:      # TabPFN-3.5 and the averages of three networks: a part of the windows
            t = np.load(f); i = {str(x): j for j, x in enumerate(t['keys'])}; w = np.full((len(k), *t['scores'].shape[1:]), np.nan); w[[k.index(x) for x in i]] = t['scores']; v = np.concatenate((v, w), 2); names += [str(s) for s in t['systems']]
        for j, s in enumerate(names):
            S.setdefault(s, []).append(v[:, :, j])
        G += [f"{n}|{x.split('|')[0]}" for x in k]; N += [n] * len(k); K += k
    S = {s: np.concatenate(v) for s, v in S.items()}
    for kind in sorted({s.rsplit('_', 1)[0] for s in S if s.endswith('_s1')}):
        S[kind] = np.mean([S[f'{kind}_{s}'] for s in SEEDS], 0)                  # mean score of the three seeds
    return S, np.array(G), np.array(N), np.array(K)


def ratio(a, b, g, level=.95, block=1):
    """Geometric mean over the groups of mean(a) / mean(b); block: this many consecutive groups of a network count as one."""
    ok = np.isfinite(a) & np.isfinite(b); u = sorted(set(g[ok])); m = np.array([math.log(a[ok & (g == k)].mean() / b[ok & (g == k)].mean()) for k in u])
    if block > 1:
        n = [k.split('|')[0] for k in u]; m = np.array([m[[i for i in range(len(u)) if n[i] == x][j:j + block]].mean() for x in sorted(set(n)) for j in range(0, n.count(x), block)])
    return dict(zip(('ratio', 'lo', 'hi'), np.exp(interval(m, level))), p=float(stats.ttest_1samp(m, 0).pvalue), wilcoxon=float(stats.wilcoxon(m).pvalue), t=float(stats.ttest_1samp(m, 0).statistic), groups=len(m), windows=int(ok.sum()), better=int((m < 0).sum()), level=level)


def gain(a, b, g, level=.95):
    """Mean over the groups of mean(b) - mean(a): positive if a has the lower loss."""
    ok = np.isfinite(a) & np.isfinite(b); m = np.array([(b - a)[ok & (g == k)].mean() for k in sorted(set(g[ok]))]); return dict(zip(('gain', 'lo', 'hi'), map(float, interval(m, level))), groups=len(m), better=int((m > 0).sum()))


def interval(m, level):
    h = stats.t.ppf(.5 + level / 2, len(m) - 1) * m.std(ddof=1) / math.sqrt(len(m)); return m.mean(), m.mean() - h, m.mean() + h


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--scores', default='results/second'); ap.add_argument('--out', required=True); ap.add_argument('--nets', default=','.join(data.NETS)); a = ap.parse_args(); S, G, N, K = read(a.scores, a.nets.split(',')); T = 'tabpfn' in S; net = sorted(set(N))
    P = [(f'A{k}', 'upt', 'pair', k) for k in LOST] + [(f'B{k}', 'upt_all', 'tabpfn', k) for k in LOST[:3] if T] + [(f'C{k}', 'upt_never', 'pair_s1', k) for k in LOST]; level = 1 - .05 / 11; c = lambda s, k, m='crps': S[s][:, LOST.index(k), MET.index(m)]
    r = dict(windows=len(G), groups=len(set(G)), per_network={n: [int((N == n).sum()), len(set(G[N == n]))] for n in net}, primary={}, secondary={}, networks={}, blocks={}, table={})
    for name, x, y, k in P:
        v = ratio(c(x, k), c(y, k), G, level); v['adjusted'] = min(1., 11 * v['p']); r['primary'][name] = dict(new=x, base=y, lost=k, **v); print(f"{name:3s} {x:10s} / {y:8s} lost {k}: {v['ratio']:.4f} [{v['lo']:.4f}, {v['hi']:.4f}] P {v['p']:.2e} ({v['better']} of {v['groups']} groups)", flush=True)
    pairs = [(x, y) for x, y in (('upt', 'pair'), ('upt', 'free'), ('pair', 'free'), ('writer', 'free'), ('imagined', 'free'), ('untied', 'free'), ('upt', 'untied'), ('upt', 'writer'), ('upt', 'imagined'), ('upt_never', 'pair_s1'), ('upt_never', 'free_s1'), ('upt_never', 'free_never'), ('upt_never', 'upt_s1'), ('imagined_never', 'free_s1'), ('writer_never', 'free_s1'), ('free_never', 'free_s1'),
                                  ('upt_all', 'free_all'), ('upt_all', 'writer_first'), ('writer_first', 'free_all'), ('writer_all', 'writer_first'), ('writer_all', 'free_all'), ('upt_all', 'writer_gauss'), ('upt_all', 'tabpfn'), ('free_all', 'tabpfn'), ('writer_first', 'tabpfn'), ('tied_tabpfn', 'tabpfn'), ('imagined_tabpfn', 'tabpfn'), ('tied_tabpfn', 'upt_all')) if x in S and y in S]
    for x, y in pairs:
        for k in LOST:
            if np.isfinite(c(x, k)).any() and np.isfinite(c(y, k)).any():
                r['secondary'][f'{x}/{y}|{k}'] = dict(crps=ratio(c(x, k), c(y, k), G), se=ratio(c(x, k, 'se'), c(y, k, 'se'), G), bin=gain(c(x, k, 'bin'), c(y, k, 'bin'), G))
    for name, x, y, k in P:
        r['networks'][name] = {n: ratio(c(x, k)[N == n], c(y, k)[N == n], G[N == n]) for n in net}; r['blocks'][name] = {b: ratio(c(x, k), c(y, k), G, level, b) for b in (2, 4)}
    for s in S:
        for k in LOST:
            ok = np.isfinite(c(s, k)); m = {q: float(np.mean([c(s, k, q)[ok & (G == g)].mean() for g in sorted(set(G[ok]))])) for q in MET} if ok.any() else None; r['table'][f'{s}|{k}'] = m
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); Path(a.out).write_text(json.dumps(r, indent=1))
    for x, y in pairs:
        print(f'{x:14s} / {y:12s}', ' | '.join('%d: %.3f [%.3f, %.3f] %+.3f' % (k, *(v['crps'][q] for q in ('ratio', 'lo', 'hi')), v['bin']['gain']) for k in LOST if (v := r['secondary'].get(f'{x}/{y}|{k}'))))


if __name__ == '__main__':
    main()
