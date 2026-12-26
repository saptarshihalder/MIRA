"""Second computation of items 10 and 11 of the third test (PROTOCOL.md) from the single scores, without the functions of tabpfn_third.py, lattice.py and analyze_*.py: TabPFN-3.5 on the twelve
networks, and the certified intervals from all subsets of the working sensors. Further checks for the primary comparisons: one network left out at a time, all windows with equal weight, a signed-rank
test, permutation tests that flip the sign of whole groups and of whole networks. For the intersections: never longer than the certified interval, and both cover all sets in the same reports.
Written before the results of items 10 and 11 were known; the part `late` was written after them.

    python check_added.py --out results/added_check.json
"""
import argparse, itertools, json, math
from pathlib import Path
import numpy as np
from scipy import stats

R = Path('results'); CONDITIONS = ('lost|0', 'lost|3', 'lost|6', 'lost|9', 'seen|3', 'new|5'); near = lambda u, v, t=2e-5: abs(u - v) <= t * max(1, abs(v)); rng = np.random.default_rng(0)


def interval(x, level):
    q = stats.t.ppf(.5 + level / 2, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x)); return x.mean(), x.mean() - q, x.mean() + q


def tabpfn():
    """The twelve primary comparisons: {(network, day): [sum of the scores of the first system, of the second]} from the files of TabPFN-3.5 and of the earlier tests"""
    S = json.loads((R / 'third_tabpfn/systems.json').read_text())['systems']; given = json.loads((R / 'third_tabpfn/analysis.json').read_text()); own = {}
    for folder, part, kind in (('third', 'announced', 'lost'), ('third', 'silent', 'seen'), ('third_unseen', 'silent', 'new')):
        names = json.loads((R / folder / 'systems.json').read_text())[part]
        for p in (R / folder).glob('*_[0-9]*.npz'):
            z = np.load(p); n = p.stem.rsplit('_', 1)[0]
            for c in CONDITIONS:
                if c.startswith(kind):
                    v = z[f"{part}|{c.split('|')[1]}"][:, names.index('upt'), 0].astype(np.float64); own.update({(n, str(k), c): v[i] for i, k in enumerate(z['keys'])})
    rows = {(c, a): [] for c in CONDITIONS for a in ('tabpfn_tied', 'upt')}; seen = set()
    for p in sorted((R / 'third_tabpfn').glob('*_[0-9]*.npz')):
        z = np.load(p); n = p.stem.rsplit('_', 1)[0]
        for i, k in enumerate(map(str, z['keys'])):
            assert (n, k) not in seen; seen.add((n, k))
            for c in CONDITIONS:
                v = z[c][i].astype(np.float64)[:, 0]; other = v[S.index('told' if c == 'lost|0' else 'context')]; use = np.isfinite(other)
                if use.any():
                    [rows[c, a].append(((n, k.split('|')[0]), n, x[use].sum(), other[use].sum(), int(use.sum()))) for a, x in (('tabpfn_tied', v[S.index('tied')]), ('upt', own[n, k, c]))]
    out = dict(windows=len(seen))
    for (c, a), r in rows.items():
        s = {}; [s.setdefault(u, np.zeros(2)).__iadd__((x, y)) for u, _, x, y, _ in r]; x = np.array([math.log(v[0] / v[1]) for v in s.values()]); big = np.array([u[0] for u in s]); names = sorted(set(big)); m, lo, hi = interval(x, 1 - .05 / 12)
        g = [v for k, v in given['primary'].items() if k.startswith(f'{c}|{a}')]; assert len(g) == 1; g = g[0]; assert near(math.exp(m), g['ratio']) and near(math.exp(lo), g['lo']) and near(math.exp(hi), g['hi']) and g['groups'] == len(x) and g['windows'] == len(r), (c, a, math.exp(m), g)
        one = {n: math.exp(x[big != n].mean()) for n in names}; w = np.array([math.log(p / q) for _, _, p, q, _ in r]); net = np.array([x[big == n].mean() for n in names]); every = np.array(list(itertools.product((-1., 1.), repeat=len(net)))); flips = rng.choice([-1., 1.], (20000, len(x)))
        out[f'{c}|{a}'] = dict(ratio=math.exp(m), lo=math.exp(lo), hi=math.exp(hi), groups=len(x), better=int((x < 0).sum()), windows=len(r), reports=sum(k[4] for k in r), leave_one_out=[min(one.values()), max(one.values())], without_which=[min(one, key=one.get), max(one, key=one.get)], windows_equal=math.exp(w.mean()),
                               wilcoxon=float(stats.wilcoxon(x).pvalue), permutation=float((1 + (np.abs(flips @ x / len(x)) >= abs(m) - 1e-15).sum()) / 20001), permutation_networks=float((np.abs(every @ net / len(net)) >= abs(net.mean()) - 1e-12).mean()), networks_better=int((net < 0).sum()))
        d = out[f'{c}|{a}']; print(f"{c:7s} {a:12s} {d['ratio']:.4f} [{d['lo']:.4f}, {d['hi']:.4f}] windows {d['windows']} reports {d['reports']} | one network left out {d['leave_one_out'][0]:.3f} to {d['leave_one_out'][1]:.3f} (without {d['without_which'][0]}, {d['without_which'][1]}) | windows with equal weight {d['windows_equal']:.3f} | P signed ranks {d['wilcoxon']:.1e}, groups flipped {d['permutation']:.1e}, networks flipped {d['permutation_networks']:.4f}")
    return out


def late():
    """The two comparisons that were added after item 10: TabPFN-3.5 with a context of its own for the 5th, 13th, ... 45th report of the windows with silent faults"""
    given = json.loads((R / 'third_tabpfn_silent/analysis.json').read_text()); own, out, rows = {}, {}, {'seen|3': [], 'new|5': []}; where = np.arange(4, 48, 8)
    for folder, k, c in (('third', 3, 'seen|3'), ('third_unseen', 5, 'new|5')):
        j = json.loads((R / folder / 'systems.json').read_text())['silent'].index('upt')
        for p in (R / folder).glob('*_[0-9]*.npz'):
            z = np.load(p); [own.__setitem__((p.stem.rsplit('_', 1)[0], str(key), c), v[j, 0].astype(np.float64)) for key, v in zip(z['keys'], z[f'silent|{k}'])]
    for p in sorted((R / 'third_tabpfn_silent').glob('*_[0-9]*.npz')):
        z = np.load(p); n = p.stem.rsplit('_', 1)[0]
        for c in rows:
            for key, v in zip(map(str, z['keys']), z[c]):
                assert np.isfinite(v[0, where]).all(); rows[c].append((n, key.split('|')[0], own[n, key, c][where].sum(), v[0, where].astype(np.float64).sum()))
    for c, r in rows.items():
        s = {}; [s.setdefault((n, day), np.zeros(2)).__iadd__((x, y)) for n, day, x, y in r]; x = np.array([math.log(v[0] / v[1]) for v in s.values()]); big = np.array([u[0] for u in s]); names = sorted(set(big)); m, lo, hi = interval(x, 1 - .05 / 2); g = given['primary'][f'{c}|upt/tabpfn_context']
        assert near(math.exp(m), g['ratio']) and near(math.exp(lo), g['lo']) and near(math.exp(hi), g['hi']) and g['groups'] == len(x) and g['windows'] == len(r), (c, math.exp(m), g)
        net = np.array([x[big == n].mean() for n in names]); every = np.array(list(itertools.product((-1., 1.), repeat=len(net)))); flips = rng.choice([-1., 1.], (20000, len(x)))
        d = out[c] = dict(ratio=math.exp(m), lo=math.exp(lo), hi=math.exp(hi), groups=len(x), better=int((x < 0).sum()), windows=len(r), reports=len(r) * len(where), leave_one_out=[min(v := [math.exp(x[big != n].mean()) for n in names]), max(v)], windows_equal=math.exp(np.mean([math.log(p / q) for *_, p, q in r])), wilcoxon=float(stats.wilcoxon(x).pvalue), permutation=float((1 + (np.abs(flips @ x / len(x)) >= abs(m) - 1e-15).sum()) / 20001), permutation_networks=float((np.abs(every @ net / len(net)) >= abs(net.mean()) - 1e-12).mean()), networks_better=int((net < 0).sum()))
        print(f"{c:7s} upt / own context, added {d['ratio']:.4f} [{d['lo']:.4f}, {d['hi']:.4f}] windows {d['windows']} reports {d['reports']} | one network left out {d['leave_one_out'][0]:.3f} to {d['leave_one_out'][1]:.3f} | windows with equal weight {d['windows_equal']:.3f} | P signed ranks {d['wilcoxon']:.1e}, groups flipped {d['permutation']:.1e}, networks flipped {d['permutation_networks']:.4f}")
    return out


def lattice():
    given = json.loads((R / 'third_lattice/analysis.json').read_text()); used, out = set(), {}; whole, length, empty, longer, same = {}, {}, {}, 0, True
    for p in sorted((R / 'third_lattice').glob('*_[0-9]*.npz')):
        z = np.load(p); n = p.stem.rsplit('_', 1)[0]
        for i, k in enumerate(map(str, z['keys'])):
            assert (n, k) not in used; used.add((n, k)); u = n, k.split('|')[0]
            for a in ('0.05', '0.1'):
                w, v = z[f'whole|{a}'][i], z[f'whole_inside|{a}'][i]; same &= bool((w == v).all()); whole.setdefault(a, {}).setdefault(u, []).append(w.mean()); empty.setdefault(a, []).extend(z[f'empty|{a}'][i].tolist()); L = {r: z[f'length|{r}|{a}'][i].astype(np.float64) for r in ('own', 'all', 'inside')}
                longer += int((L['inside'] > L['all'] * (1 + 1e-6)).sum())
                for j, lost in enumerate((0, 3, 6, 9)):
                    ok = np.isfinite([x[:, j] for x in L.values()]).all(0)
                    for b in ('own', 'all'):
                        if ok.any():
                            length.setdefault(f'inside/{b}|{lost}|{a}', {}).setdefault(u, []).append(np.log(np.maximum(L['inside'][ok, j], 1e-6) / np.maximum(L[b][ok, j], 1e-6)).mean())
    old = {(p.stem.rsplit('_', 1)[0], str(k)) for p in (R / 'third_certificate').glob('*_[0-9]*.npz') for k in np.load(p)['keys']}; assert old and not used & old; assert same and longer == 0
    for a, s in whole.items():
        m = interval(np.array([np.mean(v) for v in s.values()]), .95); g = given['whole'][f'whole|{a}']; assert near(m[0], g['mean']) and near(m[1], g['lo']) and near(m[2], g['hi']); out[f'whole|{a}'] = m; print(f'alpha {a}: all 2,048 sets at once {100 * m[0]:.1f}% [{100 * m[1]:.1f}, {100 * m[2]:.1f}], empty intersections {100 * np.mean(empty[a]):.2f}% of {len(empty[a])} reports')
    for c, s in length.items():
        m = [math.exp(v) for v in interval(np.array([np.mean(v) for v in s.values()]), .95)]; g = given['length'][c]; assert near(m[0], g['ratio']) and near(m[1], g['lo']) and near(m[2], g['hi']), (c, m, g); out[f'length|{c}'] = m; print(f'  length {c:18s} {m[0]:.3f} [{m[1]:.3f}, {m[2]:.3f}]')
    return out | dict(windows=len(used))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--out', default='results/added_check.json'); ap.add_argument('--results', default='results'); a = ap.parse_args(); R = Path(a.results); out = {}
    for name, folder, f in (('TabPFN-3.5', 'third_tabpfn', tabpfn), ('intersections', 'third_lattice', lattice), ('TabPFN-3.5, silent faults, added', 'third_tabpfn_silent', late)):
        if (R / folder / 'analysis.json').exists():
            print(name); out[name] = f()
    Path(a.out).write_text(json.dumps(out, indent=1)); print('the summaries agree with the single scores')
