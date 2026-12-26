"""Real silent failures in a national network: the 919 automatic snow stations of the western United States (PROTOCOL.md, third test, item 12).

The Snow Telemetry network of the US Department of Agriculture keeps every reading twice: as the station sent it, and as its experts left it after their review, often months later. Readings that its
automatic check finds suspect are marked at once. A silent failure is a reading that passed this check and that the experts changed.

    python snow.py --fetch ../../data_snapshots/snow                                    stations and ten winters of daily values from the public service (https://wcc.sc.egov.usda.gov/awdbRestApi)
    for i in 0 1 2 3; do python snow.py --out results/snow --part $i/4 & done; wait
    python snow.py --summary results/snow --out results/snow/analysis.json

The task is a review by lot. The experts check 48 days of a winter that are drawn at random; all other days of this winter are answered from the readings as the stations sent them.

quantities    depth: snow depth (inches);  water: snow water equivalent (inches);  air: mean air temperature of the day (degrees Fahrenheit)
a run         one station (the target) in one winter, 1 December to 30 April, one report per day, named after the year in which the winter begins; stations are drawn at random
inputs        the eleven other stations with the largest absolute correlation with the target in the three winters before
false         a reading that passed the automatic check although it differs from the final value by more than half a standard deviation of the final values of its station in this winter
true          the reading as the station sent it, or the final value if the reading is false. The checked days show the true readings of all twelve stations
the lot       48 days, drawn from the days on which all twelve stations sent a reading that passed the check and have a final value. The other days of this kind are exchangeable with them by design
reports       all other days in the order of time, with the readings as sent; readings that are missing or were marked at once are missing for every system. Only *told* knows the false ones

upt           UPT in the silent mode of score_third.py;   told: two matched transformers without the false readings;   trust: they take every reading as true
trained       two transformers trained further on five kinds of silent faults;   detector: matched transformers without the readings that the classical detector drops
classical     linear regression on the readings that this detector keeps, the conditional law of a Gaussian fitted to the checked days
time          the target's own values on the checked days, interpolated in time, without any other station (compared by the mean absolute error, for UPT that of its median)

A) the virtual sensor: CRPS, in standard deviations of the target on the checked days, on days on which the target's own reading is true
B) repair of the record: the target's own reading is compared with the answer. Its state is a two-state chain with the constants of silent.Health and the density of the answer as evidence. If it is false with
   the chance f, the true value is this reading with the chance 1 - f and follows the answer with the chance f; the repaired value is the median of this law, which is the reading itself for f < 1/2
C) certified intervals that allow for one or two false inputs (Theorem 6b), for DRAWN days of the lot's kind drawn at random and up to DRAWN further ones with a false input and with a false own reading,
   in every CERTIFY-th run. The guarantee holds for the average over the days of the lot's kind whatever the weather, the network and the faults are
"""
import argparse, json, math, subprocess, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import certificate as C
import silent
import third
from certify import family
from evaluate import load, predict
from joint import escape, mix_logpdf, predictive
from score_third import ROWS, RUNS as NETWORKS, SETS, detector, half, score
from train import take

QUANTITIES, STATES = dict(depth='SNWD', water='WTEQ', air='TAVG'), 'AK AZ CA CO ID MT NM NV OR SD UT WA WY'.split(); FIRST, LAST = 2016, 2025; SITE = 'https://wcc.sc.egov.usda.gov/awdbRestApi/services/v1/'
P, NS, REST, BEFORE, LIMIT, SUSPECT = 11, 48, 24, 3, .5, ('S', 'M', ''); RUNS = dict(depth=300, water=300, air=100); WINTERS = (2023, 2024, 2025)
SYSTEMS, ALPHA, K, DRAWN, CERTIFY, PLANNED = ('upt', 'told', 'trust', 'trained', 'detector', 'classical'), (.05, .1), (1, 2), 4, 3, 5


def get(url, file, fields):
    for wait in (0, 5, 15, 30):
        time.sleep(wait); subprocess.run(['curl', '-sS', '-m', '280', '-A', 'research-script/1.0', '-G', SITE + url, '-o', str(file), *sum((['--data-urlencode', f'{k}={v}'] for k, v in fields.items()), [])])
        try:
            d = json.load(open(file)); assert isinstance(d, list), str(d)[:200]; return d
        except (ValueError, AssertionError) as e:
            print('again', url, e, flush=True)
    raise SystemExit('no answer')


def fetch(folder):
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True); tmp = folder / 'answer'; T = []
    for s in STATES:
        T += [{k: x.get(k) for k in ('stationTriplet', 'name', 'stateCode', 'huc', 'latitude', 'longitude', 'elevation')} for x in get('stations', f'{tmp}_{s}.json', dict(stationTriplets=f'*:{s}:SNTL', activeOnly='true', durations='DAILY'))]
    ids = [t['stationTriplet'] for t in T]; col = {s: i for i, s in enumerate(ids)}; days = np.concatenate([pd.date_range(f'{y}-10-01', f'{y + 1}-06-30').values for y in range(FIRST, LAST + 1)]).astype('datetime64[D]'); row = {str(d): i for i, d in enumerate(days)}
    A = {c: dict(value=np.full((len(days), len(ids)), np.nan, 'float32'), raw=np.full((len(days), len(ids)), np.nan, 'float32'), check=np.full((len(days), len(ids)), '', 'U1'), review=np.full((len(days), len(ids)), '', 'U1')) for c in QUANTITIES.values()}
    jobs = [(y, i) for y in range(FIRST, LAST + 1) for i in range(0, len(ids), 100)]; ask = lambda j: get('data', f'{tmp}_{j[0]}_{j[1]}.json', dict(stationTriplets=','.join(ids[j[1]:j[1] + 100]), elements=','.join(f'{c}::*' for c in A), duration='DAILY', beginDate=f'{j[0]}-10-01', endDate=f'{j[0] + 1}-06-30', returnFlags='true', returnOriginalValues='true', returnSuspectData='true'))
    with ThreadPoolExecutor(3) as pool:
        for j, d in zip(jobs, pool.map(ask, jobs)):
            for s in d:
                for e in s['data']:
                    if e['stationElement'].get('ordinal', 1) == 1:
                        a, c = A[e['stationElement']['elementCode']], col[s['stationTriplet']]
                        for x in e['values']:
                            i = row[x['date'][:10]]; a['value'][i, c], a['raw'][i, c] = (np.nan if x.get(k) is None else x[k] for k in ('value', 'origValue')); a['check'][i, c], a['review'][i, c] = x.get('origQcFlag') or '', x.get('qaFlag') or ''
            print(*j, flush=True); Path(f'{tmp}_{j[0]}_{j[1]}.json').unlink()
    [Path(f'{tmp}_{s}.json').unlink() for s in STATES]; (folder / 'stations.json').write_text(json.dumps(T))
    for q, c in QUANTITIES.items():
        np.savez_compressed(folder / f'{q}.npz', days=days, ids=np.array(ids), **A[c])


def season(days, y):
    m = days.astype('datetime64[M]').astype(int) % 12 + 1; return np.flatnonzero((days.astype('datetime64[Y]').astype(int) + 1970 - (m < 7) == y) & np.isin(m, (12, 1, 2, 3, 4)))


def runs(folder, quantity, y, number=None):
    """The runs of one quantity and one winter."""
    d = np.load(Path(folder) / f'{quantity}.npz'); E, O, ids, days = d['value'].astype(float), d['raw'].astype(float), d['ids'], d['days']; now, old = season(days, y), np.concatenate([season(days, y - k) for k in range(BEFORE, 0, -1)]); sent = np.isfinite(O) & ~np.isin(d['check'], SUSPECT); E, O, sent, before = E[now], O[now], sent[now], E[old]
    sd = np.array([np.nanstd(v) if len(np.unique(v[np.isfinite(v)])) >= 5 else np.nan for v in E.T]); final = np.isfinite(E); false = sent & final & (np.abs(O - E) > LIMIT * sd); true = np.where(sent & ~false, O, E); whole = sent & final
    use = np.flatnonzero((np.isfinite(before).mean(0) >= .9) & np.isfinite(sd)); R = pd.DataFrame(before[:, use]).corr(min_periods=len(old) // 2).abs().to_numpy(copy=True); np.fill_diagonal(R, np.nan); rng = np.random.default_rng(third.seed('snow ' + quantity, y)); out = []
    for a in rng.permutation(len(use)):
        t = use[a]; c = np.where(np.isfinite(R[a]), R[a], -1); i = use[np.argsort(-c, kind='stable')[:P]]; pool = np.flatnonzero(whole[:, [t, *i]].all(1))
        if np.sort(c)[-P] < 0 or len(pool) < NS + REST:
            continue
        r = np.sort(rng.choice(pool, NS, replace=False)); q = np.setdiff1d(np.arange(len(now)), r); q = q[sent[q][:, i].any(1) & final[q, t]]
        if min(len(np.unique(true[r, j])) for j in (t, *i)) < 5:
            continue
        out.append(dict(name=f'{quantity}_{y}_{ids[t].split(":")[0]}{ids[t].split(":")[1]}', target=str(ids[t]), inputs=ids[i], X=np.r_[true[r][:, i], np.where(sent[q][:, i], O[q][:, i], np.nan)], Y=true[np.r_[r, q], t], false=false[q][:, i], known=sent[q, t] & ~false[q, t], lot=np.isin(q, pool), own=np.where(sent[q, t], O[q, t], np.nan), own_false=false[q, t], limit=LIMIT * sd[t],
                        final=E[q, t], days=days[now][q], checked=days[now][r], picked=rng.permutation(len(q))))
        if len(out) == (number or RUNS[quantity]):
            break
    return out


def own(e, z, H=silent.Health()):
    """e: log density of the answer at the target's own reading, z: this reading in standard units, nan where it is missing, both in the order of time -> chance that it is false given all readings up to it"""
    p, out = H.start, []
    for t, (a, x) in enumerate(zip(e, z)):
        p = p * (1 - H.mend) + (1 - p) * H.fail if t else p
        if np.isfinite(x):
            l = -math.log(math.pi * H.width) - math.log1p((x / H.width) ** 2) - a; p = p / (p + (1 - p) * math.exp(min(max(-l, -700), 700)))
        out.append(p)
    return np.array(out)


@torch.no_grad()
def answers(N, b, false, g, block=64):
    """Answers of all systems to the reports, and the chance of every reading to be false according to UPT and to the detector"""
    F, T, z, q, V, H = [N['one'], N['two']], [N['trained_one'], N['trained_two']], b['qx'], b['qnat'].float(), silent.patterns(P), silent.Health(); w, c = N['writer'].write(b), N['gauss'].write(b); cut = [slice(i, i + block) for i in range(0, z.shape[1], block)]
    lw = H.filter(torch.cat([H.evidence(w, z[:, i], q[:, i]) for i in cut], 1)); m, told = detector(c, z * q, q), q * torch.as_tensor(~false)[None].float(); E = {s: [] for s in SYSTEMS}
    for i in cut:
        lk, mk = silent.best(lw[:, i], V, SETS); x, _ = silent.fill(w, z[:, i], q[:, i], lk, mk, ROWS, g); E['upt'].append(half(silent.answer(w, z[:, i], q[:, i], lk, mk), silent.read(F[:1], b, x)))
        for s, net, k in (('told', F, told), ('trust', F, q), ('trained', T, q), ('detector', F, m)):
            E[s].append(predict(net, b, z[:, i] * k[:, i], k[:, i]))
        E['classical'].append(escape(*predictive(c, z[:, i] * m[:, i], m[:, i])[:3]))
    return E, torch.stack(((lw.exp() @ (1 - V))[0], (q - m)[0])).numpy()


@torch.no_grad()
def certified(J, w, days, g):
    """Certified intervals for k = 0, 1, 2 false inputs on the given days: {name: (lower, upper) per day}"""
    D = C.LeaveOneOut(J, w['X'][:NS], w['Y'][:NS]); x = D.readings(w['X'][NS:][days]); full = torch.ones(1, P); base = D.strangeness(D.x, D.y, full)[:, 0, 0]; R = {}
    for k in (0, *K):
        V = family(k); t, law = D.silent(V, g) if k else (base, None); I = [D.intervals(x[:, i:i + 8], V, t, ALPHA, law) for i in range(0, len(days), 8)]
        for a in ALPHA:
            R[f'certified|{k}|{a}'] = np.stack([v.numpy() for v in C.union(*(torch.cat([v[a][j] for v in I]) for j in (0, 1)))[:2]])
    return R


@torch.no_grad()
def run(N, w, certify=False):
    p = third.pool(dict(X=w['X'][None], Y=w['Y'][None])); b = take(p, slice(0, 1)); scale, loc = float(p['yscale'][0]), float(np.mean(w['Y'][:NS])); g = lambda: torch.Generator().manual_seed(int(np.random.default_rng(third.seed(w['name'], 1)).integers(2 ** 31))); E, D = answers(N, b, w['false'], g()); z = (w['own'] - loc) / scale; y = b['qy'][0]
    cut = [slice(i, i + 64) for i in range(0, len(y), 64)]; out = dict(scores=[], median=[], repaired=[], own_suspicion=[])
    for s in SYSTEMS:
        r = [score(x, y[None, i]) for x, i in zip(E[s], cut)]; e = np.concatenate([mix_logpdf(*(t[0] for t in x), torch.as_tensor(np.nan_to_num(z[i])).float()).numpy() for x, i in zip(E[s], cut)]); f = own(e.astype(float), z); m, v = [], []
        for x, i in zip(E[s], cut):
            l, k, u = (t[0] for t in x); o = l.argsort(-1, descending=True)[:, :256]; parts = [tuple(t.gather(-1, o)[None, :, None] for t in (l, k, u))]; t = torch.as_tensor(np.stack([np.ones_like(f[i]), 2 - 1 / np.maximum(f[i], .5 + 1e-6)], 1))[None].float(); lo, hi = (q[0].numpy() for q in C.ends(parts, t)); m.append(lo[:, 0]); v.append(np.where(f[i] > .5, np.clip(z[i], lo[:, 1], hi[:, 1]), z[i]))
        for name, value in dict(scores=np.stack([np.concatenate([a[j] for a in r]) for j in (0, 1)]).astype('float32'), median=np.concatenate(m) * scale + loc, repaired=np.concatenate(v) * scale + loc, own_suspicion=f.astype('float32')).items():
            out[name].append(value)
    out = {k: np.stack(v) for k, v in out.items()} | dict(suspicion=D.astype('float16'), there=np.isfinite(w['X'][NS:]), scale=scale)
    if certify:
        i = w['picked']; pick = [i[ok[i]][:DRAWN] for ok in (w['lot'], w['lot'] & w['false'].any(1), w['lot'] & w['own_false'])]; days = np.unique(np.concatenate(pick)); out |= dict(certified_days=days, **{f'sample_{n}': np.isin(days, v) for n, v in zip(('random', 'input', 'own'), pick)}) | certified(N['writer'], w, days, g())
    return out


def summary(folder, file):
    from analyze_second import interval
    Z = [np.load(f) for f in sorted(Path(folder).glob('*_*_*.npz'))]; Z = [{k: z[k] for k in z.files} for z in Z]; G = [f"{z['quantity']} {z['winter']} {str(z['target']).split(':')[1]}" for z in Z]; R = dict(runs=len(Z), groups=len(set(G)), ratio={}, repair={}, certified={}); rng = np.random.default_rng(0); sets = dict(snow=('depth', 'water'), **{q: (q,) for q in QUANTITIES})
    grouped = lambda v, i: np.array([np.mean([x for x, j in zip(v, i) if G[j] == g]) for g in sorted({G[j] for j in i})])

    def ratios(part, use, qs):
        i = [j for j, z in enumerate(Z) if str(z['quantity']) in qs and use(z).any()]
        if len({G[j] for j in i}) < 3:
            return
        m = {s: np.array([Z[j]['scores'][k, 0][use(Z[j])].mean() for j in i]) for k, s in enumerate(SYSTEMS)}; u = {s: float(np.concatenate([(lambda v: (v >= .05) & (v <= .95))(Z[j]['scores'][k, 1][use(Z[j])]) for j in i]).mean()) for k, s in enumerate(SYSTEMS)}; r = dict(runs=len(i), groups=len({G[j] for j in i}), reports=int(sum(use(Z[j]).sum() for j in i)), crps={s: float(v.mean()) for s, v in m.items()}, cover90=u, upt={})
        for z in (Z[j] for j in i):
            z.setdefault('time', np.interp(z['days'].astype('datetime64[D]').astype(float), z['checked'].astype('datetime64[D]').astype(float), z['Y'][:NS]))
        far = {s: np.array([np.abs((Z[j]['median'][0] if s == 'upt' else Z[j]['time']) - Z[j]['final'])[use(Z[j])].mean() / Z[j]['scale'] for j in i]) for s in ('upt', 'time')}; r['distance'] = {s: float(v.mean()) for s, v in far.items()}
        for s in (*SYSTEMS[1:], 'time'):
            v = grouped(np.log(m['upt'] / m[s]) if s != 'time' else np.log(far['upt'].clip(1e-6) / far['time'].clip(1e-6)), i); r['upt'][s] = dict(zip(('ratio', 'lo', 'hi'), map(float, np.exp(interval(v, .95))))) | dict(zip(('strict_lo', 'strict_hi'), map(float, np.exp(interval(v, 1 - .05 / PLANNED)[1:])))) | dict(better=int((v < 0).sum()))
        R['ratio'][part] = r; print(f"\n{part}: {r['runs']} runs, {r['groups']} groups, {r['reports']} reports | CRPS", {s: round(v, 3) for s, v in r['crps'].items()}, '| cover', {s: round(v, 3) for s, v in u.items()}, '\n   UPT /', '  '.join(f"{s} {v['ratio']:.3f} [{v['lo']:.3f},{v['hi']:.3f}] strict [{v['strict_lo']:.3f},{v['strict_hi']:.3f}] ({v['better']})" for s, v in r['upt'].items()))
    for q, qs in sets.items():
        n = lambda z: z['false'].sum(1)
        for part, use in dict(false=lambda z: z['known'] & (n(z) > 0), one=lambda z: z['known'] & (n(z) == 1), two=lambda z: z['known'] & (n(z) == 2), three=lambda z: z['known'] & (n(z) > 2), healthy=lambda z: z['known'] & (n(z) == 0), all=lambda z: z['known']).items():
            ratios(f'{q}|{part}', use, qs)
        i = [j for j, z in enumerate(Z) if str(z['quantity']) in qs]; bad, good = (np.concatenate([(Z[j]['suspicion'] > .5)[:, k(Z[j])] for j in i], 1).mean(1) if i else [np.nan] * 2 for k in (lambda z: z['false'], lambda z: z['there'] & ~z['false'])); R.setdefault('recognized', {})[q] = {s: dict(found=float(bad[k]), alarms=float(good[k])) for k, s in enumerate(('upt', 'detector'))}; print('  false inputs recognized', R['recognized'][q])
        # B) repair of the record
        if not i:
            continue
        T = {}; units = sorted({G[j] for j in i}); have = {j: np.isfinite(Z[j]['own']) for j in i}
        for s in ('raw', *SYSTEMS):
            v = {}
            for j in i:
                z, h = Z[j], have[j]; k = SYSTEMS.index(s) if s != 'raw' else 0; w = z['own_suspicion'][k] > .5 if s != 'raw' else np.zeros(len(h), bool); e = np.abs((z['repaired'][k] if s != 'raw' else z['own']) - z['final']); f = z['own_false']; v[j] = np.array([h.sum(), (e > z['limit'])[h].sum(), np.minimum(e / z['limit'] * LIMIT, 10)[h].sum(), e[h].sum(), f[h].sum(), (w & f)[h].sum(), (w & ~f)[h].sum(), (e * f)[h].sum(), (e * ~f)[h].sum()])
            T[s] = np.array([sum(v[j] for j in i if G[j] == g) for g in units])
        boot = rng.integers(len(units), size=(2000, len(units))); show = {}
        for s, t in T.items():
            a = t.sum(0); b = t[boot].sum(1); raw, rb = T['raw'].sum(0), T['raw'][boot].sum(1); rel = lambda c: dict(zip(('lo', 'hi', 'strict_lo', 'strict_hi'), map(float, np.quantile(b[:, c] / rb[:, c].clip(1e-9), (.025, .975, .025 / PLANNED, 1 - .025 / PLANNED))))) | dict(ratio=float(a[c] / raw[c]))
            show[s] = dict(readings=int(a[0]), false=int(a[4]), wrong=float(a[1] / a[0]), error=float(a[3] / a[0]), capped=float(a[2] / a[0]), found=float(a[5] / max(a[4], 1)), alarms=float(a[6] / (a[0] - a[4])), wrong_ratio=rel(1), capped_ratio=rel(2), error_ratio=rel(3), error_false=float(a[7] / max(a[4], 1)), error_true=float(a[8] / (a[0] - a[4])))
        R['repair'][q] = show; print('  repair', *(f"\n    {s:10s} wrong {100 * v['wrong']:.3f}%  mean error {v['error']:.4f}  found {v['found']:.3f}  alarms {v['alarms']:.4f}  | relative to raw: wrong {v['wrong_ratio']['ratio']:.3f} [{v['wrong_ratio']['lo']:.3f},{v['wrong_ratio']['hi']:.3f}]  capped error {v['capped_ratio']['ratio']:.3f} [{v['capped_ratio']['lo']:.3f},{v['capped_ratio']['hi']:.3f}]  error {v['error_ratio']['ratio']:.3f}" for s, v in show.items()), f"\n    {show['raw']['readings']} readings, {show['raw']['false']} false")
        # C) certified intervals
        c = [j for j in i if 'certified_days' in Z[j]]
        for sample, few in (('random', None), ('random', 1), ('input', 1), ('input', 2), ('input', None), ('own', None)):
            for a in ALPHA:
                r = {}
                for k in (0, *K):
                    cov, inside, size, empty, w = [], [], [], [], []
                    for j in c:
                        z = Z[j]; d = z['certified_days']; use = z[f'sample_{sample}'] & (z['false'][d].sum(1) <= (few if few else P))
                        if use.any():
                            L, U = z[f'certified|{k}|{a}']; O = z[f'certified|0|{a}']; y, x = z['Y'][NS:][d], z['own'][d]; cov.append(((y >= L) & (y <= U))[use].mean()); inside.append(((x >= L) & (x <= U))[use].mean()); size.append(np.log((U - L).clip(1e-9) / (O[1] - O[0]).clip(1e-9))[use & (U >= L) & (O[1] > O[0])]); empty.append((L > U)[use].mean()); w.append((j, use.sum()))
                    if len({G[j] for j, _ in w}) > 2:
                        v = interval(grouped(cov, [j for j, _ in w]), .95); r[k] = dict(days=int(sum(n for _, n in w)), cover=float(np.mean(cov)), lo=float(v[1]), hi=float(v[2]), own_inside=float(np.nanmean(inside)), length=float(np.exp(np.mean(np.concatenate(size)))) if size else None, empty=float(np.mean(empty)))
                if r:
                    R['certified'][f'{q}|{sample}|{few or "any"}|{a}'] = r; print(f'  certified, {sample} days, at most {few or "any"} false, alpha {a}:', '  '.join(f"k={k} {100 * v['cover']:.1f}% [{100 * v['lo']:.1f},{100 * v['hi']:.1f}] length {v['length']:.2f} own reading inside {100 * v['own_inside']:.1f}% empty {100 * v['empty']:.1f}%" for k, v in r.items()), f"| {r[0]['days']} days")
    Path(file).write_text(json.dumps(R, indent=1))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--fetch'); ap.add_argument('--data', default='../../data_snapshots/snow'); ap.add_argument('--winters', default=','.join(map(str, WINTERS))); ap.add_argument('--quantities', default=','.join(QUANTITIES)); ap.add_argument('--number', type=int, default=0); ap.add_argument('--count', action='store_true'); ap.add_argument('--out'); ap.add_argument('--part', default='0/1'); ap.add_argument('--summary'); a = ap.parse_args()
    if a.fetch:
        return fetch(a.fetch)
    if a.summary:
        return summary(a.summary, a.out)
    torch.set_num_threads(1); part, parts = map(int, a.part.split('/')); W = [(q, int(y), w) for q in a.quantities.split(',') for y in a.winters.split(',') for w in runs(a.data, q, int(y), a.number)]
    if a.count:
        for q, y in dict.fromkeys(w[:2] for w in W):
            V = [w for k, z, w in W if (k, z) == (q, y)]; print(q, y, len(V), 'runs', sum(int(w['known'].sum()) for w in V), 'scored reports,', sum(int((w['known'] & w['false'].any(1)).sum()) for w in V), 'with a false reading,', len({w['target'].split(':')[1] for w in V}), 'states')
        return
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); N = {k: load(r)[0].eval() for k, r in NETWORKS.items()}; t0 = time.time()
    for q, y, w in W[part::parts]:
        np.savez_compressed(out / f"{w['name']}.npz", **run(N, w, int(third.seed(w['name'])[1]) % CERTIFY == 0), quantity=q, winter=y, **{k: w[k] for k in ('target', 'inputs', 'false', 'known', 'lot', 'own', 'own_false', 'final', 'limit', 'days', 'checked', 'Y')}); print(w['name'], int(w['known'].sum()), 'scored', int((w['known'] & w['false'].any(1)).sum()), 'with a false reading', f'{time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
