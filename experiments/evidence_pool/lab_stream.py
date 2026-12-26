"""Real sensors that fail while the calibration is still running: the laboratory of lab.py, calibrated anew every day while its batteries run down (PROTOCOL.md, third test, item 8).

    for i in 0 1 2 3; do python lab_stream.py --out results/lab_stream --part $i/4 & done; wait
    python lab_stream.py --summary results/lab_stream --out results/lab_stream.json

targets, inputs   as in lab.py: every sensor that was healthy from 5 to 9 March and read in at least 60% of these half hours, with the eleven others that were most correlated with it on these days
windows           one per target and day. Calibration: 48 half hours, drawn at random from the three days before, in which the target was read with at least 2.4 volts and at least one input was read.
                  Reports: the half hours of the day in which the same holds. A day with fewer than 48 such half hours before it or fewer than 12 on it is left out.
days              12 to 21 March, the days on which the batteries ran down; 8 and 9 March, before, as a control
Nothing else is removed: readings of 122 degrees stay in the calibration rows. The systems are those of stream_third.py. Only the systems that are told see the voltage; for them a reading with less than
2.4 volts or an unknown voltage is false, in the calibration and in the reports. A reading is counted as false below if its voltage is under 2.4 and it is more than five degrees off the median of the healthy sensors.
"""
import argparse, json, time
from pathlib import Path
import numpy as np
import torch
import lab, third
from analyze_second import interval
from evaluate import load
from lab import NS, VOLT
from score_third import RUNS, score
from stream_third import MORE, SYSTEMS, answers

DAYS, CONTROL, BACK, FEW, FAR = [f'2004-03-{d}' for d in range(12, 22)], ['2004-03-08', '2004-03-09'], 3, 12, dict(temperature=5., humidity=10.)                   # from the median of the healthy sensors, in degrees or percentage points


def windows(file, days):
    ts, T, V, ids, quantity = lab.readings(file); ids = list(ids); well = V >= VOLT; far = np.abs(T - np.nanmedian(np.where(well, T, np.nan), 1, keepdims=True)) > FAR[quantity]
    for w in lab.windows(file):
        t, i = ids.index(w['sensor']), [ids.index(j) for j in w['inputs']]; good = np.isfinite(T[:, t]) & well[:, t] & np.isfinite(T[:, i]).any(1)
        for day in days:
            a = np.datetime64(day); pick = lambda lo, hi: np.flatnonzero(good & (ts >= a + np.timedelta64(lo, 'D')) & (ts < a + np.timedelta64(hi, 'D'))); before, q = pick(-BACK, 0), pick(0, 1); seed = third.seed('lab_stream', int(w['sensor']), int(day[-2:]))
            if len(before) >= NS and len(q) >= FEW:
                rows = np.r_[np.sort(np.random.default_rng(seed).choice(before, NS, replace=False)), q]; yield dict(sensor=w['sensor'], day=day, seed=seed, X=T[rows][:, i], Y=T[rows, t], when=ts[rows].astype('datetime64[s]').astype(float), told=well[rows][:, i], false=(np.nan_to_num(V[rows][:, i], nan=9) < VOLT) & np.isfinite(T[rows][:, i]) & far[rows][:, i])


def battery(w, k):
    """Development only: k inputs of a healthy window fail as the batteries do. From a random instant on, the reading climbs to 122 degrees within 6 to 36 hours and stays there."""
    rng = np.random.default_rng((*w['seed'], k)); X, t = w['X'].copy(), w['when']; told = w['told'].copy()
    for j in rng.permutation(X.shape[1])[:k]:
        a = rng.uniform(t[0], t[-1]); X[:, j] += (122 - X[:, j]) * np.clip((t - a) / (3600 * rng.uniform(6, 36)), 0, 1); told[:, j] &= t < a
    return w | dict(X=X, told=told, false=~told & np.isfinite(X) & (np.abs(X - w['X']) > FAR['temperature']))


def summary(folder, out):
    Z = [np.load(f) for f in sorted(Path(folder).glob('*_*.npz'))]; S = [int(z['sensor']) for z in Z]; early = np.array([str(z['day']) in CONTROL for z in Z]); bad = np.array([z['false'][:NS].any(0).sum() for z in Z]); R = dict(windows=len(Z), groups={}); c = [z['crps'].astype(float) * float(z['scale']) for z in Z]

    def table(name, use, rows=lambda z: slice(None)):
        P = {s: [c[a][:, rows(Z[a])] for a in range(len(Z)) if S[a] == s and use[a]] for s in sorted(set(S))}; P = {s: v for s, v in ((s, np.concatenate(v, 1)) for s, v in P.items() if v) if v.shape[1]}; M = np.array([v.mean(1) for v in P.values()]); R['groups'][name] = g = dict(targets=len(P), windows=int(use.sum()), reports=int(sum(v.shape[1] for v in P.values())), crps=dict(zip(SYSTEMS, M.mean(0).round(4).tolist())), ratio={})
        for a, b in [('stream', s) for s in SYSTEMS[1:]] + [('upt', 'whole'), ('upt', 'trained'), ('whole', 'trained'), ('trained_stream', 'trained'), ('pair_stream', 'trust')]:
            v = np.log(M[:, SYSTEMS.index(a)] / M[:, SYSTEMS.index(b)]); g['ratio'][f'{a}/{b}'] = dict(zip(('ratio', 'lo', 'hi'), map(float, np.exp(interval(v, .95))))) | dict(zip(('strict_lo', 'strict_hi'), map(float, np.exp(interval(v, 1 - .05 / 2)[1:])))) | dict(better=int((v < 0).sum()))                       # strict: level of the two primary comparisons
        print(f"\n{name}: {g['targets']} targets, {g['windows']} windows, {g['reports']} reports | CRPS in degrees", g['crps']); print('  '.join(f"{k} {v['ratio']:.3f} [{v['lo']:.3f}, {v['hi']:.3f}] ({v['better']})" for k, v in g['ratio'].items()))
    table('control, before the batteries ran down', early); table('no false calibration reading', ~early & (bad == 0)); table('false calibration readings', ~early & (bad > 0))
    for k, u in (('of one input', bad == 1), ('of two inputs', bad == 2), ('of three or more inputs', bad > 2)):
        table('false calibration readings ' + k, ~early & u)
    table('false calibration readings, reports without a false reading', ~early & (bad > 0), lambda z: ~z['false'][NS:].any(1)); table('false calibration readings, reports with a false reading', ~early & (bad > 0), lambda z: z['false'][NS:].any(1)); table('all windows from 12 March', ~early)
    late = [z for z, e in zip(Z, early) if not e]; share = lambda f: float(np.mean(np.concatenate([f(z) for z in late]))); R['recognized'] = r = dict(calibration=share(lambda z: ~z['trusted'][z['false'][:NS]]), calibration_alarms=share(lambda z: ~z['trusted'][z['told'][:NS] & z['seen'][:NS]]), stream=share(lambda z: z['suspicion'][0][z['false'][NS:]] > .5), stream_alarms=share(lambda z: z['suspicion'][0][z['told'][NS:] & z['seen'][NS:]] > .5), upt=share(lambda z: z['suspicion'][1][z['false'][NS:]] > .5), upt_alarms=share(lambda z: z['suspicion'][1][z['told'][NS:] & z['seen'][NS:]] > .5))
    R['coverage'] = {s: share(lambda z: (z['pit'][i] >= .05) & (z['pit'][i] <= .95)) for i, s in enumerate(SYSTEMS)}; print('\nrecognized', {k: round(v, 3) for k, v in r.items()}, '\ncoverage of 90% intervals', {k: round(v, 3) for k, v in R['coverage'].items()}); Path(out).write_text(json.dumps(R, indent=1))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--data', default='../../data_snapshots/lab/readings.npz'); ap.add_argument('--out', required=True); ap.add_argument('--part', default='0/1'); ap.add_argument('--summary'); ap.add_argument('--days', default=','.join(CONTROL + DAYS)); ap.add_argument('--count', action='store_true', help='only count the windows'); ap.add_argument('--battery', type=int, default=0, help='for development on healthy days: so many inputs fail as batteries do'); a = ap.parse_args()
    if a.summary:
        return summary(a.summary, a.out)
    W = list(windows(a.data, a.days.split(',')))
    if a.count:
        for day in a.days.split(','):
            w = [w for w in W if w['day'] == day]; n = [int(v['false'][:NS].any(0).sum()) for v in w]; print(day, len(w), 'windows, with false calibration readings', sum(v > 0 for v in n), '| inputs with false calibration readings', np.bincount(n).tolist(), '| share of false calibration readings %.3f' % np.mean([v['false'][:NS].mean() for v in w] or [0]), '| reports with a false reading', sum(int(v['false'][NS:].any(1).sum()) for v in w), 'of', sum(len(v['Y']) - NS for v in w))
        return
    torch.set_num_threads(1); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); part, parts = map(int, a.part.split('/')); N = {k: load(r)[0].eval() for k, r in (RUNS | MORE).items()}; t0 = time.time()
    for w in W[part::parts]:
        w = battery(w, a.battery) if a.battery else w
        g = lambda: torch.Generator().manual_seed(int(np.random.default_rng(w['seed']).integers(2 ** 31))); E, y, M, D = answers(N, w['X'], w['Y'], w['when'], w['told'], NS, g); s = [score(E[k], y) for k in SYSTEMS]
        np.savez_compressed(out / f"{w['sensor']}_{w['day'][-2:]}.npz", crps=np.stack([v[0] for v in s]), pit=np.stack([v[1] for v in s]).astype('float16'), scale=w['Y'][:NS].std(), trusted=M, suspicion=np.stack([v.numpy() for v in D]).astype('float16'), seen=np.isfinite(w['X']), told=w['told'], false=w['false'], sensor=w['sensor'], day=w['day']); print(w['sensor'], w['day'], f'{time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
