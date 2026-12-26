"""All comparisons of the third test (PROTOCOL.md, third test), from the files of score_third.py and certify.py.

    python analyze_third.py --scores results/third --certificate results/third_certificate --out results/third/analysis.json

The scores of the targets are averaged within each group (one network and one window of time); the logarithm of the ratio of two systems is averaged over the groups, with a
t interval. Primary: eleven comparisons with Bonferroni intervals (joint level 95%). Everything else is descriptive, with 95% intervals. The second analysis takes the
networks as the units: the logarithms are averaged within each network first, and the interval describes networks that were not in the test.
"""
import argparse, json, math
from pathlib import Path
import numpy as np
from scipy import stats
from analyze_second import interval, ratio
from fetch_third import NETS

LOST, FAULTS, ALPHA, BINS = (0, 3, 6, 9), (0, 1, 2, 3), (.05, .1), (0, .5, 1, 2, 4, np.inf)


def read(folder, nets=None):
    """{name: array over all windows}, group and network of every window"""
    folder = Path(folder); nets = nets or [n for n in NETS if list(folder.glob(f'{n}_[0-9]*.npz'))]; A, G, N = {}, [], []
    for n in nets:
        z = [np.load(f) for f in sorted(folder.glob(f'{n}_[0-9]*.npz'))]; i = np.concatenate([t['index'] for t in z]); o = np.argsort(i); assert len(set(i)) == len(i), n
        for k in z[0].files:
            if k not in ('digest', 'asked', 'index', 'keys'):
                A.setdefault(k, []).append(np.concatenate([t[k] for t in z])[o])
        k = np.concatenate([t['keys'] for t in z])[o]; G += [f"{n}|{str(x).split('|')[0]}" for x in k]; N += [n] * len(k)
    return {k: np.concatenate(v) for k, v in A.items()}, np.array(G), np.array(N)


def logs(a, b, g):
    """{group: logarithm of mean(a) / mean(b)}; windows without a value are left out"""
    ok = np.isfinite(a) & np.isfinite(b); return {k: math.log(a[ok & (g == k)].mean() / b[ok & (g == k)].mean()) for k in sorted(set(g[ok]))}


def networks(a, b, g):
    """The same comparison with the networks as the units."""
    m = logs(a, b, g); n = sorted({k.split('|')[0] for k in m}); v = np.array([np.mean([x for k, x in m.items() if k.split('|')[0] == s]) for s in n])
    return dict(zip(('ratio', 'lo', 'hi'), np.exp(interval(v, .95)))) | dict(p=float(stats.ttest_1samp(v, 0).pvalue), networks=len(n), better=int((v < 0).sum()), each={s: float(np.exp(x)) for s, x in zip(n, v)})


def share(a, g, level=.95):
    """Mean over the groups of the mean of a (windows, ...), with a t interval."""
    a = a.reshape(len(a), -1).astype(float); a = np.array([np.nan if not np.isfinite(r).any() else np.nanmean(r) for r in a]); ok = np.isfinite(a); m = np.array([a[ok & (g == k)].mean() for k in sorted(set(g[ok]))]); return dict(zip(('mean', 'lo', 'hi'), map(float, interval(m, level))), groups=len(m), windows=int(ok.sum()))


def scores(folder, out):
    A, G, N = read(folder); J = json.loads((Path(folder) / 'systems.json').read_text()); level = 1 - .05 / 11; net = [n for n in NETS if n in set(N)] or sorted(set(N)); out |= dict(windows=len(G), groups=len(set(G)), per_network={n: [int((N == n).sum()), len(set(G[N == n]))] for n in net})
    c = lambda kind, s, k, use=None: (A[f'{kind}|{k}'][:, J[kind].index(s), 0].astype(float) if use is None else np.where(use, A[f'{kind}|{k}'][:, J[kind].index(s), 0], np.nan)); mean = lambda a: np.array([np.nan if not np.isfinite(r).any() else np.nanmean(r) for r in a]); C = lambda *a: mean(c(*a))
    P = [(f'A{k}', 'announced', 'upt', 'pair', k) for k in LOST] + [(f'B{k}', 'silent', 'upt', 'pair_trained', k) for k in FAULTS[1:]] + [(f'C{k}', 'silent', 'upt', 'pair_told', k) for k in FAULTS]; out |= dict(primary={}, networks={}, secondary={}, kinds={}, table={})
    for name, kind, x, y, k in P:
        a, b = C(kind, x, k), C(kind, y, k); v = ratio(a, b, G, level); out['primary'][name] = dict(new=x, base=y, number=k, **v, adjusted=min(1., 11 * v['p'])); out['networks'][name] = w = networks(a, b, G)
        print(f"{name} {x} / {y} {k}: {v['ratio']:.4f} [{v['lo']:.4f}, {v['hi']:.4f}] P {v['p']:.1e}, better in {v['better']} of {v['groups']} groups | networks as units {w['ratio']:.4f} [{w['lo']:.4f}, {w['hi']:.4f}] P {w['p']:.1e}, better in {w['better']} of {w['networks']}")
    base = {'announced': 'pair', 'silent': 'pair_told'}
    for kind, numbers in (('announced', LOST), ('silent', FAULTS)):
        for s in J[kind]:
            for k in numbers:
                out['table'][f'{kind}|{s}|{k}'] = ratio(C(kind, s, k), C(kind, base[kind], 0), G) if (s, k) != (base[kind], 0) else dict(ratio=1., lo=1., hi=1.)
                pit = A[f'{kind}|{k}'][:, J[kind].index(s), 1].astype(float); out['table'][f'{kind}|{s}|{k}']['cover90'] = share(np.where(np.isfinite(pit), (pit >= .05) & (pit <= .95), np.nan), G)['mean']
                if s != 'upt':
                    a, b = C(kind, 'upt', k), C(kind, s, k); out['secondary'][f'{kind}|upt/{s}|{k}'] = ratio(a, b, G) | dict(networks=networks(a, b, G))
    for kind, numbers in (('announced', LOST), ('silent', FAULTS)):
        print(kind, 'CRPS relative to', base[kind], 'without a failure | coverage of the central 90% interval | UPT / system')
        for s in J[kind]:
            t = [out['table'][f'{kind}|{s}|{k}'] for k in numbers]; u = [out['secondary'].get(f'{kind}|upt/{s}|{k}') for k in numbers]; print(f'  {s:14s}', ' '.join(f"{x['ratio']:.3f}" for x in t), '|', ' '.join(f"{x['cover90']:.3f}" for x in t), '|', ' '.join(f"{x['ratio']:.3f} [{x['lo']:.3f},{x['hi']:.3f}]" for x in u if x))
    # reports with a false reading, and the kinds of faults (one failed sensor)
    for k in FAULTS[1:]:
        bad = A[f'false|{k}'].any(-1)
        for tag, use in (('with', bad), ('without', ~bad)):
            for s in ('pair_trust', 'pair_told', 'pair_trained', 'pair_detector', 'upt_told', 'upt_alone'):
                out['secondary'][f'{tag}|upt/{s}|{k}'] = ratio(C('silent', 'upt', k, use), C('silent', s, k, use), G)
    kind = A['info|1'][:, 0, 1]
    for i, name in enumerate(J['kinds']):
        use = (kind == i)[:, None] & A['false|1'].any(-1); told = C('silent', 'upt_told', 1, use); out['kinds'][name] = dict(windows=int(np.isfinite(told).sum())) | {s: ratio(C('silent', s, 1, use), told, G) for s in J['silent'] if s != 'upt_told'}
    print('reports with a false reading, UPT /', {s: [round(out['secondary'][f'with|upt/{s}|{k}']['ratio'], 3) for k in FAULTS[1:]] for s in ('pair_trust', 'pair_trained', 'pair_detector', 'pair_told', 'upt_told')}); print('reports without one, UPT /', {s: [round(out['secondary'][f'without|upt/{s}|{k}']['ratio'], 3) for k in FAULTS[1:]] for s in ('pair_trust', 'pair_trained', 'pair_detector', 'pair_told', 'upt_told')})
    print('one fault, reports with a false reading, CRPS relative to UPT that is told'); [print(f'  {n:7s} {v["windows"]:4d} windows', {s: round(v[s]['ratio'], 3) for s in ('upt', 'upt_alone', 'pair_trained', 'pair_detector', 'pair_trust')}) for n, v in out['kinds'].items()]
    # diagnosis: which readings are recognized as false
    out['diagnosis'] = {}
    for j, s in enumerate(('detector', 'upt', 'upt_alone')):
        for k in FAULTS:
            p, f, t = A[f'suspicion|{k}'][:, j].astype(float) > .5, A[f'false|{k}'], A['there']; d = dict(alarms=share(np.where(t & ~f, p, np.nan), G)['mean'])
            if k:
                d['found'] = share(np.where(f, p, np.nan), G)['mean']
                if f'size|{k}' in A:
                    z = A[f'size|{k}'].astype(float); d['by_size'] = [[float(a), float(b), int((f & (z >= a) & (z < b)).sum()), float(p[f & (z >= a) & (z < b)].mean())] for a, b in zip(BINS, BINS[1:]) if (f & (z >= a) & (z < b)).any()]
            out['diagnosis'][f'{s}|{k}'] = d
        print('diagnosis', s, 'false readings found', [round(out['diagnosis'][f'{s}|{k}']['found'], 3) for k in FAULTS[1:]], 'false alarms', [round(out['diagnosis'][f'{s}|{k}']['alarms'], 4) for k in FAULTS], 'by size', [round(b[3], 2) for b in out['diagnosis'][f'{s}|1'].get('by_size', [])])
    out['price'] = {f'{s}|{k}': share(A[f'price|{s}|{k}'], G) for s in ('upt', 'upt_alone') for k in FAULTS}; print('price in nats', {s: [round(out['price'][f'{s}|{k}']['mean'], 3) for k in FAULTS] for s in ('upt', 'upt_alone')})


def certificate(folder, out):
    A, G, N = read(folder); net = [n for n in NETS if n in set(N)] or sorted(set(N)); R = out['certificate'] = dict(windows=len(G), groups=len(set(G)), rows=[int(A['n'].min()), float(A['n'].mean())], per_network={n: int((N == n).sum()) for n in net}); size = lambda a: a.reshape(len(a), -1).astype(float).mean(1)
    for a in ALPHA:
        full, one = (np.unpackbits(A[f'{k}|{a}'], axis=-1).astype(bool) for k in ('all', 'one')); r = R[str(a)] = dict(guarantee=1 - 2 * a); trust = size(A[f'trust|0|{a}'][:, 0])
        r['announced'] = dict(all_sets=share(full.all(-1), G), ordinary_all_sets=share(one.all(-1), G), per_set=share(full.mean(-1), G), ordinary_per_set=share(one.mean(-1), G), length={str(k): dict(certified=float(A[f'length|all|{a}'][:, :, i].mean()), ordinary=float(A[f'length|one|{a}'][:, :, i].mean()), ratio=ratio(size(A[f'length|all|{a}'][:, :, i]), size(A[f'length|one|{a}'][:, :, i]), G)) for i, k in enumerate(LOST)})
        r['trust'] = {str(c): dict(cover=share(A[f'trust|{c}|{a}'][:, 1], G), length=ratio(size(A[f'trust|{c}|{a}'][:, 0]), trust, G) if c else dict(ratio=1., lo=1., hi=1.)) for c in range(3)}
        for k in (1, 2):
            r[f'silent{k}'] = dict(sure=share(A[f'sure|{k}|{a}'], G), networks={n: share(A[f'sure|{k}|{a}'][N == n], G[N == n])['mean'] for n in net}, **{('faults' if c else 'healthy'): dict(cover=share(A[f'silent|{k}|{c}|{a}'][:, 1], G), length=ratio(size(A[f'silent|{k}|{c}|{a}'][:, 0]), trust, G), plausible=share(A[f'silent|{k}|{c}|{a}'][:, 2], G)['mean'], alarms=share(A[f'silent|{k}|{c}|{a}'][:, 2] == 0, G)['mean']) for c in (0, k)})
        r['attack'] = share(A[f'attack|jackknife|{a}'], G); r['announced_networks'] = {n: share(full.all(-1)[N == n], G[N == n])['mean'] for n in net}
    R['nominal'] = {k: dict(cover=share(A[f'nominal|{k}'], G), attack=share(A[f'attack|{k}'], G)) for k in ('writer', 'pair', 'trained')}; s = lambda v: f"{v['mean']:.3f} [{v['lo']:.3f},{v['hi']:.3f}]"; print('certificate:', R['windows'], 'windows', R['groups'], 'groups, calibration rows', R['rows'])
    for a in ALPHA:
        r = R[str(a)]; print(f'level {a}, guarantee {1 - 2 * a:.2f} | announced: all 2,048 sets at once {s(r["announced"]["all_sets"])}, ordinary intervals {s(r["announced"]["ordinary_all_sets"])}, per set {r["announced"]["ordinary_per_set"]["mean"]:.3f}, length ratio', {k: round(v['ratio']['ratio'], 2) for k, v in r['announced']['length'].items()})
        print('   all readings taken as true: coverage', [round(r['trust'][str(c)]['cover']['mean'], 3) for c in range(3)], '| under the most harmful single false reading', s(r['attack']))
        for k in (1, 2):
            v = r[f'silent{k}']; print(f'   {k} silent: covered whatever is reported {s(v["sure"])} | healthy: length {v["healthy"]["length"]["ratio"]:.2f} plausible {v["healthy"]["plausible"]:.2f} | faults: coverage {v["faults"]["cover"]["mean"]:.3f} length {v["faults"]["length"]["ratio"]:.2f} alarms {v["faults"]["alarms"]:.3f} | networks', {n: round(x, 2) for n, x in v['networks'].items()})
    print('   nominal 90% intervals: coverage and coverage under the most harmful single false reading', {k: (round(v['cover']['mean'], 3), round(v['attack']['mean'], 3)) for k, v in R['nominal'].items()})


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--scores'); ap.add_argument('--certificate'); ap.add_argument('--out', required=True); a = ap.parse_args(); out = {}
    if a.scores:
        scores(a.scores, out)
    if a.certificate:
        certificate(a.certificate, out)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
