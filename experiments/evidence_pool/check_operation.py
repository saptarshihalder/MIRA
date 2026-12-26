"""Second computation of the comparisons in which sensors fail at any time (items 6 to 9 of the third test in PROTOCOL.md), without the functions of stream_third.py, certify_failing.py,
lab_stream.py, groups_third.py and analyze_*.py. Further checks: one network or one day left out at a time, all windows with equal weight, a signed-rank test, and permutation tests that flip the
sign of whole groups and of whole networks. Item 7: the certified shares, and that the union covers whenever one of its sets does. Written before the results of items 6, 7 and 9 were known.
Results that do not exist are skipped.

    python check_operation.py --out results/operation_check.json
"""
import argparse, itertools, json, math
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy import stats

TEN = ('stream', 'upt', 'told', 'trust', 'trained', 'pair_told', 'detector', 'pair_stream', 'trained_stream', 'whole'); NEW = ('groups', 'told', 'opponent', 'last', 'stream', 'whole', 'trained', 'trust', 'detector', 'single')      # order of the systems in the files
TESTS = {                                                                      # name: folder, summary, systems, pair of the primary comparisons, conditions or tables, number of primary comparisons
    'item 6': ('results/third_stream', 'results/third_stream/analysis.json', TEN, ('stream', 'whole'), ('known|0', 'known|1', 'known|3', 'known|5', 'new|3', 'new|5'), 5),
    'item 9, networks': ('results/third_groups', 'results/third_groups/analysis.json', NEW, ('groups', 'opponent'), ('known|0', 'known|3', 'new|5'), 5),
    'item 8': ('results/lab_stream', 'results/lab_stream.json', TEN, ('stream', 'whole'), {'control, before the batteries ran down': (8, 9, None), 'false calibration readings': (12, 21, True)}, 2),
    'item 9, laboratory': ('results/lab_groups', 'results/lab_groups.json', NEW, ('groups', 'opponent'), {'healthy days': (2, 9, None), 'false calibration readings': (12, 21, True)}, 5)}
rng = np.random.default_rng(0)


def interval(x, level):
    q = stats.t.ppf(.5 + level / 2, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x)); return [math.exp(v) for v in (x.mean(), x.mean() - q, x.mean() + q)]


def logs(rows, keep=lambda r: True, single=False):
    """rows: (unit, larger unit, sums of the two scores, number of reports) -> log ratio of the summed scores of every unit (or window), larger units"""
    s, big = defaultdict(lambda: np.zeros(2)), {}
    for i, (u, b, v, _) in enumerate(rows):
        if keep((u, b)):
            k = i if single else u; s[k] += v; big[k] = b
    return np.array([math.log(v[0] / v[1]) for v in s.values()]), [big[k] for k in s]


def network_rows(folder, systems, pair, condition):
    rows = []
    for p in sorted(Path(folder).glob('*_[0-9]*.npz')):
        z = np.load(p); n = p.stem.rsplit('_', 1)[0]; c = z[f'crps|{condition}'].astype(np.float64)
        for i, k in enumerate(z['keys']):
            rows.append(((n, str(k).split('|')[0]), n, c[i][[systems.index(s) for s in pair]].sum(1), c.shape[2]))
    return rows


def laboratory_rows(folder, systems, pair, rule):
    first, last, bad = rule; rows = []
    for p in sorted(Path(folder).glob('*_[0-9][0-9].npz')):
        z = np.load(p); day = int(str(z['day'])[-2:]); assert day == int(p.stem[-2:])
        if first <= day <= last and (bad is None or bool(z['false'][:48].any()) == bad):
            rows.append((int(z['sensor']), day, z['crps'].astype(np.float64)[[systems.index(s) for s in pair]].sum(1) * float(z['scale']), z['crps'].shape[1]))
    return rows


def check(rows, given, many, nets):
    """The comparison from the single scores, its agreement with the summary, and the further checks"""
    near = lambda u, v, t=2e-5: abs(u - v) <= t * max(1, abs(v)); x, big = logs(rows); r, s = interval(x, .95), interval(x, 1 - .05 / many); assert near(r[0], given['ratio']) and near(r[1], given['lo']) and near(r[2], given['hi']) and near(s[1], given['strict_lo']) and near(s[2], given['strict_hi']), (r, s, given)
    names = sorted({k[1] for k in rows}); out = [math.exp(logs(rows, lambda k: k[1] != b)[0].mean()) for b in names]; w, _ = logs(rows, single=True); flips = rng.choice([-1., 1.], (20000, len(x)))
    R = dict(ratio=r[0], lo=r[1], hi=r[2], strict_lo=s[1], strict_hi=s[2], units=len(x), better=int((x < 0).sum()), windows=len(rows), reports=int(sum(k[3] for k in rows)), leave_one_out=[min(out), max(out)], without_which=[str(names[int(np.argmin(out))]), str(names[int(np.argmax(out))])],
             windows_equal=math.exp(w.mean()), windows_better=float((w < 0).mean()), wilcoxon=float(stats.wilcoxon(x).pvalue), permutation=float((1 + (np.abs(flips @ x / len(x)) >= abs(x.mean()) - 1e-15).sum()) / 20001))
    if nets:
        m = np.array([np.mean([v for v, b in zip(x, big) if b == n]) for n in names]); u = interval(m, .95); g = given['networks']; assert near(u[0], g['ratio']) and near(u[1], g['lo']) and near(u[2], g['hi']), (u, g); every = np.array(list(itertools.product((-1., 1.), repeat=len(m))))
        R |= dict(networks=u, networks_better=int((m < 0).sum()), per_network=dict(zip(names, np.exp(m).round(4).tolist())), networks_permutation=float((np.abs(every @ m / len(m)) >= abs(m.mean()) - 1e-12).mean()))
    return R


def covered(folder, given):
    """Item 7: share of the targets in the union of the intervals of all sets, mean over the groups, for every condition and level"""
    T, count = defaultdict(lambda: defaultdict(list)), 0
    for p in sorted(Path(folder).glob('*_[0-9]*.npz')):
        z = np.load(p); n = p.stem.rsplit('_', 1)[0]; count += len(z['keys'])
        for c in ('healthy', 'faulty', 'impostor'):
            for a in (.05, .1):
                hit = z[f'own|{c}|{a}'][:, 1] > .5; assert (hit >= z[f'each|{c}|{a}'].any(1)).all()
                for i, k in enumerate(z['keys']):
                    T[f'{c}|{a}'][n, str(k).split('|')[0]].append(float(hit[i].mean()))
    assert count == given['windows']; R = {}
    for k, v in T.items():
        x = np.array([np.mean(t) for t in v.values()]); q = stats.t.ppf(.975, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x)); g = given['covered'][f'own|{k}']; R[f'item 7|{k}'] = dict(mean=x.mean(), lo=x.mean() - q, hi=x.mean() + q, groups=len(x), windows=count, lowest=float(x.min())); assert abs(x.mean() - g['mean']) < 1e-6 and abs(x.mean() - q - g['lo']) < 1e-6, (k, x.mean(), g)
        print(f"item 7, {k}: {100 * x.mean():.1f}% [{100 * (x.mean() - q):.1f}, {100 * (x.mean() + q):.1f}] covered, guarantee {100 - 200 * float(k.split('|')[1]):.0f}%, {count} windows, {len(x)} groups, lowest group {100 * x.min():.0f}%")
    print('item 7 reproduced'); return R


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out'); ap.add_argument('--root', default='', help='another folder with the same structure, for trials'); a = ap.parse_args(); R = {}
    for name, (folder, summary, systems, pair, conditions, many) in TESTS.items():
        folder, summary = (Path(a.root) / Path(p).relative_to('results') if a.root else Path(p) for p in (folder, summary))
        if not summary.exists():
            print(name, 'does not exist yet'); continue
        A = json.loads(summary.read_text()); nets = isinstance(conditions, tuple)
        for c in conditions:
            rows = network_rows(folder, systems, pair, c) if nets else laboratory_rows(folder, systems, pair, conditions[c]); given = A['ratio'][f"{'/'.join(pair)}|{c}"] if nets else A['groups'][c]['ratio']['/'.join(pair)]; assert len(rows) == (A['windows'] if nets else A['groups'][c]['windows'])
            r = R[f'{name}|{c}'] = check(rows, given, many, nets)
            print(f"{name}, {c}: {'/'.join(pair)} {r['ratio']:.4f} [{r['lo']:.4f}, {r['hi']:.4f}], strict [{r['strict_lo']:.4f}, {r['strict_hi']:.4f}] | {r['better']} of {r['units']} units, {r['windows']} windows, {r['reports']} reports | one {'network' if nets else 'day'} left out {r['leave_one_out'][0]:.4f} (without {r['without_which'][0]}) to {r['leave_one_out'][1]:.4f} (without {r['without_which'][1]}) | windows equal {r['windows_equal']:.4f}, better in {100 * r['windows_better']:.0f}% | signed rank P {r['wilcoxon']:.1e}, permutation P {r['permutation']:.5f}" + (f" | networks {r['networks'][0]:.4f} [{r['networks'][1]:.4f}, {r['networks'][2]:.4f}], better in {r['networks_better']} of {len(r['per_network'])}, permutation P {r['networks_permutation']:.4f}" if nets else ''))
        print(name, 'reproduced')
    f = Path(a.root or 'results') / 'third_failing'
    if (f / 'analysis.json').exists():
        R |= covered(f, json.loads((f / 'analysis.json').read_text()))
    else:
        print('item 7 does not exist yet')
    if a.out:
        Path(a.out).write_text(json.dumps(R, indent=1))


if __name__ == '__main__':
    main()
