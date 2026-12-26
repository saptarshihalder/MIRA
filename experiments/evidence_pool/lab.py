"""Real silent failures: temperature sensors in a laboratory whose batteries ran down in March 2004 (PROTOCOL.md, third test, part E).

54 small wireless sensors of the Intel Berkeley Research Lab sent their temperature and the voltage of their battery every 31 seconds (https://db.csail.mit.edu/labdata/labdata.html).
A sensor whose battery falls below about 2.3 volts keeps sending, but its temperatures climb to 122 degrees within hours. The reports themselves do not announce this. The
voltage is an independent witness: readings sent with at least 2.4 volts are called healthy here (1.1% of the healthy readings of the inputs in the reports differ by more than five degrees from the
median of all healthy sensors), and only the systems *_told may use it.

    python lab.py --table data.txt.gz --data ../../data_snapshots/lab/readings.npz       last reading and voltage of every sensor in every half hour
    python lab.py --table data.txt.gz --quantity humidity --data ../../data_snapshots/lab/humidity.npz        the same for the relative humidity, which the same devices measured (groups_third.py)
    python lab.py --data ../../data_snapshots/lab/readings.npz --out results/lab --part 0/4
    python lab.py --summary results/lab --out results/lab.json

Every system is calibrated once and then runs for twelve days while the batteries run down:
sensors       healthy at every half hour of 5 to 9 March (the last days before a gap in the record) and read in at least 60% of them; each is a target once
inputs        the eleven others with the largest absolute correlation with the target on these days
calibration   48 of these half hours, drawn at random from those in which the target and all inputs were read
reports       all half hours of 10 to 21 March in the order of time, scored where the target was read and healthy
Scores are in standard deviations of the calibration targets. The networks never saw these data. An earlier method of this project was developed on them with all readings
outside 0 to 50 degrees removed.
"""
import argparse, json, math, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import certificate as C
import third
from certify import family
from evaluate import load
from score_third import RUNS, SILENT, score, top, untold
from train import take

VOLT, CALIBRATE, RUN, P, NS, K, EVERY, ALPHA = 2.4, ('2004-03-05', '2004-03-10'), ('2004-03-10', '2004-03-22'), 11, 48, (1, 2), 8, (.05, .1); SHOW = ('upt', 'pair_trust', 'pair_trained', 'pair_detector', 'upt_told')
COLUMN = dict(temperature='temp', humidity='hum')


def table(source, out, quantity='temperature'):
    d = pd.read_csv(source, sep=r'\s+', names='date time epoch mote temp hum light volt'.split(), header=None, on_bad_lines='skip'); d['t'] = pd.to_datetime(d.date + ' ' + d.time, errors='coerce', format='mixed'); d = d.dropna(subset=['t', 'mote']); d = d[d.mote.between(1, 54)].sort_values('t', kind='stable'); d['b'] = d.t.dt.floor('30min')
    g = d.groupby(['b', 'mote']); full = pd.date_range('2004-02-28', '2004-04-03 23:30', freq='30min'); T, V = (g[k].last().unstack().reindex(index=full, columns=range(1, 55)) for k in (COLUMN[quantity], 'volt')); Path(out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, ts=full.to_numpy('datetime64[s]'), sensor=np.arange(1, 55), voltage=V.to_numpy('float32'), **{quantity: T.to_numpy('float32')}); print(len(d), 'readings,', int(T.notna().sum().sum()), 'half hours with a reading')


def readings(file):
    """times, readings and voltages (half hours, sensors), numbers of the sensors, measured quantity"""
    d = np.load(file); k = next(k for k in COLUMN if k in d.files); return d['ts'], d[k].astype(float), d['voltage'].astype(float), d['sensor'], k


def windows(file):
    """One window per target: X (48 + reports, 11), Y, voltage of the inputs, whether the target is known, deviation of every reading from the median of the healthy sensors."""
    ts, T, V, ids, _ = readings(file); at = lambda a: (ts >= np.datetime64(a[0])) & (ts < np.datetime64(a[1])); cal, run = np.flatnonzero(at(CALIBRATE)), np.flatnonzero(at(RUN)); well = V >= VOLT; out = []
    use = [j for j in range(len(ids)) if (well[cal, j] | np.isnan(V[cal, j])).all() and np.isfinite(T[cal, j]).mean() >= .6]; R = pd.DataFrame(T[cal][:, use]).corr().abs().to_numpy(copy=True); np.fill_diagonal(R, -1); far = np.abs(T - np.nanmedian(np.where(well, T, np.nan), 1, keepdims=True))
    for a, t in enumerate(use):
        i = np.array(use)[np.argsort(-R[a], kind='stable')[:P]]; ok = cal[np.isfinite(T[cal][:, [t, *i]]).all(1)]; r = np.sort(np.random.default_rng(third.seed('lab', int(ids[t]))).choice(ok, NS, replace=False)); q = run[np.isfinite(T[run][:, i]).any(1)]; rows = np.r_[r, q]; known = np.isfinite(T[q, t]) & well[q, t]
        out.append(dict(sensor=int(ids[t]), inputs=ids[i], X=T[rows][:, i], Y=np.where(np.r_[np.ones(NS, bool), known], T[rows, t], np.nan), known=known, volt=V[q][:, i], far=far[q][:, i], time=ts[q]))
    return out


@torch.no_grad()
def certified(J, w, g):
    """Intervals that hold with k false readings, for every eighth report with all readings: {k: (reports, lower, upper, share of plausible sets) per level}"""
    q = np.flatnonzero(w['known'] & np.isfinite(w['X'][NS:]).all(1))[::EVERY]
    if not len(q):                     # sensor 28: the record has its temperatures but not its voltage in this period, so no report can be scored
        return dict(reports=q) | {f'certified|{k}|{a}': np.zeros((3, 0)) for k in (0, *K) for a in ALPHA}
    D = C.LeaveOneOut(J, w['X'][:NS], w['Y'][:NS]); x = D.readings(w['X'][NS:][q]); R = dict(reports=q); full = torch.ones(1, P); own = D.strangeness(D.x, D.y, full)[:, 0, 0]
    for k in (0, *K):
        V = family(k); t, law = D.silent(V, g) if k else (own, None); I = [D.intervals(x[:, i:i + 8], V, t, ALPHA, law) for i in range(0, len(q), 8)]
        for a in ALPHA:
            L, U = (torch.cat([v[a][j] for v in I]) for j in (0, 1)); R[f'certified|{k}|{a}'] = np.stack([v.numpy() for v in C.union(L, U)])
    return R


@torch.no_grad()
def run(N, w, certify=True):
    """All systems on the reports of one target."""
    p = third.pool(dict(X=w['X'][None], Y=w['Y'][None])); b = take(p, slice(0, 1)); there = b['qnat'].float(); s = int(np.random.default_rng(third.seed('lab', w['sensor'], 1)).integers(2 ** 31)); g = lambda: torch.Generator().manual_seed(s); told = there * torch.as_tensor(np.nan_to_num(w['volt']) >= VOLT)[None].float(); scale, loc = float(p['yscale'][0]), float(np.mean(w['Y'][:NS]))
    E, D, _ = untold(N, b, b['qx'], there, told, g); R = dict(scores=np.stack([score(E[k], b['qy']) for k in SILENT]), suspicion=torch.stack([d[0] for d in D]).numpy().astype('float16'), scale=scale, there=there[0].numpy().astype(bool), told=told[0].numpy().astype(bool)); q = lambda e, t: [v[0, :, 0].numpy() * scale + loc for v in C.ends([tuple(x[:, :, None] for x in top(e, 256))], torch.tensor(t))]
    R['shown'] = np.stack([np.stack((q(E[k], 1.)[0], *q(E[k], .1))) for k in SHOW]).astype('float32'); return R | (certified(N['writer'], w, g()) if certify else {})


def summary(folder, file, out):
    """Ratios of the CRPS with the targets as units, by day and by the number of false inputs; diagnosis; certified intervals."""
    from analyze_second import interval
    W = {w['sensor']: w for w in windows(file)}; Z = {int(f.stem): np.load(f) for f in Path(folder).glob('[0-9]*.npz')}; assert set(Z) == set(W), set(W) - set(Z); R = dict(targets=len(W), days={}, false={}, ratio={}); days = np.unique(np.concatenate([w['time'].astype('datetime64[D]') for w in W.values()])); bad = {s: (np.nan_to_num(w['volt'], nan=9) < VOLT) & (np.nan_to_num(w['far']) > 5) for s, w in W.items()}
    c = {s: z['scores'][:, 0].astype(float) for s, z in Z.items()}; n = {s: np.where(W[s]['known'], b.sum(1), -1) for s, b in bad.items()}; R |= dict(reports=int(sum(w['known'].sum() for w in W.values())), with_false=int(sum((v > 0).sum() for v in n.values())))
    mean = lambda j, use: np.array([c[s][j][use(s)].mean() if use(s).any() else np.nan for s in W])

    def ratio(a, b, use):
        v = np.log(mean(SILENT.index(a), use) / mean(SILENT.index(b), use)); v = v[np.isfinite(v)]; return dict(zip(('ratio', 'lo', 'hi'), map(float, np.exp(interval(v, .95))))) | dict(targets=len(v), better=int((v < 0).sum()))
    groups = dict(all=lambda s: n[s] >= 0, healthy=lambda s: n[s] == 0, false=lambda s: n[s] > 0, one=lambda s: n[s] == 1, two=lambda s: n[s] == 2, three=lambda s: n[s] >= 3)
    for k, use in groups.items():
        R['false'][k] = dict(reports=int(sum(use(s).sum() for s in W)), crps={x: float(np.nanmean(mean(j, use))) for j, x in enumerate(SILENT)}, cover90={x: float(np.nanmean([((p := Z[s]['scores'][j, 1][use(s)]) >= .05)[p <= .95].sum() / len(p) if use(s).any() else np.nan for s in W])) for j, x in enumerate(SILENT)}); R['ratio'][k] = {x: ratio('upt', x, use) for x in SILENT if x != 'upt'}
        print(f"{k:8s}{R['false'][k]['reports']:6d} reports | CRPS", {x: round(v, 3) for x, v in R['false'][k]['crps'].items()}, '| UPT /', {x: f"{v['ratio']:.3f} [{v['lo']:.3f},{v['hi']:.3f}]" for x, v in R['ratio'][k].items()})
    for d in days:
        use = lambda s: (n[s] >= 0) & (W[s]['time'].astype('datetime64[D]') == d); R['days'][str(d)] = dict(reports=int(sum(use(s).sum() for s in W)), false=float(np.concatenate([n[s][use(s)] for s in W]).mean()), crps={x: float(np.nanmean(mean(j, use))) for j, x in enumerate(SILENT)}); print(d, R['days'][str(d)]['reports'], 'reports, false inputs %.2f' % R['days'][str(d)]['false'], {x: round(v, 3) for x, v in R['days'][str(d)]['crps'].items()})
    for j, x in enumerate(('detector', 'upt', 'upt_alone')):
        f, t = (np.concatenate([Z[s]['suspicion'][j][m] > .5 for s, m in M.items()]) for M in (bad, {s: Z[s]['told'] for s in W})); R.setdefault('diagnosis', {})[x] = dict(found=float(f.mean()), alarms=float(t.mean()), readings=[len(f), len(t)]); print(x, 'false readings recognized %.3f, false alarms %.4f' % (f.mean(), t.mean()), len(f), len(t))
    for a in ALPHA:
        for k in (0, *K):
            r = []
            for s, z in Z.items():
                q = z['reports']; L, U, e = z[f'certified|{k}|{a}']; y = W[s]['Y'][NS:][q]; r += list(zip(bad[s][q].sum(1), (y >= L) & (y <= U), (U - L).clip(0) / z['scale'], e == 0, [s] * len(q)))
            r = np.array(r, float); R.setdefault('certificate', {})[f'{k}|{a}'] = v = {f'{m} false': dict(reports=int(u.sum()), cover=float(r[u, 1].mean()), length=float(np.median(r[u, 2])), alarms=float(r[u, 3].mean())) for m in (0, 1, 2, 3) if (u := (r[:, 0] == m) if m < 3 else (r[:, 0] >= 3)).any()}; print('certified for', k, 'false readings, level', a, {m: {i: round(j, 3) for i, j in x.items()} for m, x in v.items()})
    Path(out).write_text(json.dumps(R, indent=1))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--table'); ap.add_argument('--quantity', default='temperature', choices=COLUMN); ap.add_argument('--data', default='../../data_snapshots/lab/readings.npz'); ap.add_argument('--out'); ap.add_argument('--part', default='0/1'); ap.add_argument('--summary'); a = ap.parse_args()
    if a.table:
        return table(a.table, a.data, a.quantity)
    if a.summary:
        return summary(a.summary, a.data, a.out)
    torch.set_num_threads(1); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); part, parts = map(int, a.part.split('/')); N = {k: load(r)[0].eval() for k, r in RUNS.items()}; t0 = time.time()
    for w in windows(a.data)[part::parts]:
        np.savez_compressed(out / f"{w['sensor']}.npz", **run(N, w)); print('sensor', w['sensor'], int(w['known'].sum()), 'scored reports', f'{time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
