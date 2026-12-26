"""Conditions of operation: the calibration comes first, conditions change, and sensors fail at any time (PROTOCOL.md, third test, item 9).

    python lab.py --table data.txt.gz --quantity humidity --data ../../data_snapshots/lab/humidity.npz
    for i in 0 1 2 3; do python groups_third.py --out results/third_groups --part $i/4 & done; wait                    # twelve networks
    python groups_third.py --out results/third_groups --summary results/third_groups/analysis.json
    for i in 0 1 2 3; do python groups_third.py --lab ../../data_snapshots/lab/humidity.npz --out results/lab_groups --part $i/4 & done; wait
    python groups_third.py --lab x --out results/lab_groups --summary results/lab_groups.json

networks    every second one of the windows of the third test that items 1, 6 and 7 did not use, with their 96 instants in the order of time: the first 48 are the calibration rows, the last 48 the reports.
            A window is left out if its target shows fewer than five different values in the calibration rows, as in the third test.
            Every faulty sensor fails at a random instant of the window and is false from then on, in calibration rows and reports (faults.whole)
laboratory  the relative humidity that the sensors of lab_stream.py sent together with their temperature; targets, inputs, days and calibration rows are chosen by the same rules.
            2 to 9 March: before the batteries ran down; 12 to 21 March: while they ran down

systems     groups     UPT with the hidden states of groups.py; its writer and its reader were trained further on windows whose calibration comes first (train.py --later), never on a failure
            told       the same networks; UPT is told which readings are false
            opponent   two matched transformers that were trained for exactly this situation: on silent failures that begin at any instant (item 6) and then on such failures with the calibration first (train.py --failing --later)
            last       the opponent with the weights at the end of its training. In all systems above, the weights before and after the last training are averaged (average.py)
            stream     UPT as in item 6;   whole, trained, trust, detector: the rivals of item 6
            single     the reader of `groups` alone, which takes all readings as true
"""
import argparse, json, time
from pathlib import Path
import numpy as np
import torch
import data, faults, groups, silent, stream, third, unseen
from analyze_second import interval, ratio
from analyze_third import networks, read
from certify import turn
from evaluate import load, predict
from fetch_third import NETS
from score_third import ROWS, RUNS, SETS, detector, half, score, upt
from stream_third import MORE

LATER = dict(later_writer='runs/u_joint', later_one='runs/u_plain', opponent_one='runs/y_plain_s1', opponent_two='runs/y_plain_s2', last_one='runs/x_plain_s1', last_two='runs/x_plain_s2')
SYSTEMS = ('groups', 'told', 'opponent', 'last', 'stream', 'whole', 'trained', 'trust', 'detector', 'single'); CONDITIONS = (('known', 0), ('known', 3), ('new', 5)); NS = 48
HEALTHY, FAILING, PRIMARY = [f'2004-03-0{d}' for d in range(2, 10)], [f'2004-03-{d}' for d in range(12, 22)], 5                      # days in the laboratory; number of primary comparisons


@torch.no_grad()
def answers(N, X, Y, when, true, n, g, chain):
    """X (n + Q, P): readings as they arrive, calibration rows and reports each in the order of time; true: only for the system that is told. -> {system: mixture}, targets, trusted calibration
    readings and suspicion of every report (groups, stream), chance that the conditions have changed (groups)"""
    F, T, W, O, U = ([N[k + 'one'], N[k + 'two']] for k in ('', 'trained_', 'whole_', 'opponent_', 'last_')); V, H, seen = silent.patterns(X.shape[1]), silent.Health(), np.isfinite(X); b = data.attach_anchor(data.standardize(X[None], Y[None], seen[None, :n], n)); z, q = b['qx'], b['qnat'].float(); m = detector(N['gauss'].write(b), z, q); L = dict(one=N['later_one'])

    def answer(w, b, lw, reader):
        z, q = b['qx'], b['qnat'].float(); lk, mk = silent.best(lw, V, SETS); x, _ = silent.fill(w, z, q, lk, mk, ROWS, g()); return half(silent.answer(w, z, q, lk, mk), silent.read([reader], b, x)), (lw.exp() @ (1 - V))[0]
    E = dict(opponent=predict(O, b, z, q), last=predict(U, b, z, q), whole=predict(W, b, z, q), trained=predict(T, b, z, q), trust=predict(F, b, z, q), detector=predict(F, b, z * m, m), single=predict([N['later_one']], b, z, q))
    c = stream.window(np.where(true, X, np.nan), Y, (seen & true)[:n], n); E['told'] = upt(L, N['later_writer'].write(c), c, c['qx'], c['qnat'].float(), g())
    c, w, lw, A, changed = groups.weights(N['later_writer'], X, Y, when, n, chain); E['groups'], a = answer(w, c, lw, N['later_one'])
    J = N['writer']; B, e = stream.smooth(J, X[:n], Y[:n], stream.forward(J, X[:n], Y[:n])); c = stream.window(X, Y, B, n); w = J.write(c); E['stream'], d = answer(w, c, stream.history(H.evidence(w, c['qx'], c['qnat'].float())[0], e, when[:n], when[n:]), N['one']); return E, b['qy'], np.stack((A, B)), torch.stack((a, d)).numpy(), changed.numpy()


def unused(keys, every=2):
    """Windows that items 1, 6 and 7 did not use, every second one, such that all targets take their turn."""
    t, k = zip(*(str(x).split('|', 1) for x in keys)); i, j = (np.unique(v, return_inverse=True)[1] for v in (t, k)); use = np.flatnonzero((i + j) % (2 * every) == 1); assert not set(use) & set(turn(keys, 2)); return use


def chosen(d, every=2):
    """The windows of unused() whose target shows at least five different values in the calibration rows, the rule of the third test (third.py, later_third.py)"""
    return np.array([i for i in unused(d['keys'], every) if len(np.unique(d['Y'][i][np.argsort(d['time'][i], kind='stable')[:NS]])) >= 5])


def found(M, D, seen, bad):
    """Shares of false readings that are not used and of true ones that are not used, in calibration rows (M) and reports (D); first the shape (windows, ...)"""
    n = M.shape[1]; s = lambda a, b: float((a & b).sum() / max(b.sum(), 1)); return dict(calibration=s(~M, seen[:, :n] & bad[:, :n]), calibration_alarms=s(~M, seen[:, :n] & ~bad[:, :n]), reports=s(D > .5, seen[:, n:] & bad[:, n:]), alarms=s(D > .5, seen[:, n:] & ~bad[:, n:]))


def nets(folder, out):
    A, G, _ = read(folder); R = dict(windows=len(G), groups=len(set(G)), ratio={}, coverage={}, recognized={}); show = lambda v: f"{v['ratio']:.3f} [{v['lo']:.3f}, {v['hi']:.3f}]"; print(R['windows'], 'windows', R['groups'], 'groups')
    for f, k in CONDITIONS:
        c = A[f'crps|{f}|{k}'].astype(float); m = {s: c[:, i].mean(-1) for i, s in enumerate(SYSTEMS)}; u = A[f'pit|{f}|{k}']; R['coverage'] |= {f'{s}|{f}|{k}': float(((u[:, i] >= .05) & (u[:, i] <= .95)).mean()) for i, s in enumerate(SYSTEMS)}
        for a, b in [('groups', s) for s in SYSTEMS[1:]] + [('stream', s) for s in SYSTEMS[5:9]] + [('opponent', 'whole'), ('opponent', 'last')]:
            r = ratio(m[a], m[b], G) | dict(networks=networks(m[a], m[b], G)); r |= {'strict_' + x: v for x, v in ratio(m[a], m[b], G, 1 - .05 / PRIMARY).items() if x in ('lo', 'hi')}; R['ratio'][f'{a}/{b}|{f}|{k}'] = r
        for i, s in enumerate(('groups', 'stream')):
            R['recognized'][f'{s}|{f}|{k}'] = found(A[f'trusted|{f}|{k}'][:, i], A[f'suspicion|{f}|{k}'][:, i], A[f'seen|{f}|{k}'], A[f'false|{f}|{k}'])
        R['recognized'][f'groups|{f}|{k}']['changed'] = float((A[f'changed|{f}|{k}'] > .5).mean())
    for a, b in dict.fromkeys(tuple(k.split('|')[0].split('/')) for k in R['ratio']):
        v = [R['ratio'][f'{a}/{b}|{f}|{k}'] for f, k in CONDITIONS]; print(f'{a}/{b}'.ljust(20), '  '.join(map(show, v)), '| strict', ' '.join(f"[{x['strict_lo']:.3f}, {x['strict_hi']:.3f}]" for x in v), '| networks', ' '.join(f"{x['networks']['ratio']:.3f} [{x['networks']['lo']:.3f}, {x['networks']['hi']:.3f}] ({x['networks']['better']}/{x['networks']['networks']})" for x in v))
    print('conditions', CONDITIONS, '\ncoverage of 90% intervals', {s: [round(R['coverage'][f'{s}|{f}|{k}'], 3) for f, k in CONDITIONS] for s in SYSTEMS}); [print(k, {a: round(x, 3) for a, x in v.items()}) for k, v in R['recognized'].items()]; Path(out).write_text(json.dumps(R, indent=1))


def lab(folder, out):
    Z = [np.load(f) for f in sorted(Path(folder).glob('*_*.npz'))]; S = [int(z['sensor']) for z in Z]; day = np.array([str(z['day']) for z in Z]); early = np.isin(day, HEALTHY); bad = np.array([z['false'][:NS].any(0).sum() for z in Z]); R = dict(windows=len(Z), groups={}); c = [z['crps'].astype(float) * float(z['scale']) for z in Z]

    def table(name, use, rows=lambda z: slice(None), unit=S):
        if not use.any():
            return
        P = {s: [c[a][:, rows(Z[a])] for a in range(len(Z)) if unit[a] == s and use[a]] for s in sorted(set(unit))}; P = {s: v for s, v in ((s, np.concatenate(v, 1)) for s, v in P.items() if v) if v.shape[1]}; M = np.array([v.mean(1) for v in P.values()]); R['groups'][name] = g = dict(units=len(P), windows=int(use.sum()), reports=int(sum(v.shape[1] for v in P.values())), crps=dict(zip(SYSTEMS, M.mean(0).round(4).tolist())), ratio={})
        for a, b in [('groups', s) for s in SYSTEMS[1:]] + [('stream', s) for s in SYSTEMS[5:9]] + [('opponent', 'whole'), ('opponent', 'last')]:
            v = np.log(M[:, SYSTEMS.index(a)] / M[:, SYSTEMS.index(b)]); g['ratio'][f'{a}/{b}'] = dict(zip(('ratio', 'lo', 'hi'), map(float, np.exp(interval(v, .95))))) | dict(zip(('strict_lo', 'strict_hi'), map(float, np.exp(interval(v, 1 - .05 / PRIMARY)[1:])))) | dict(better=int((v < 0).sum()))
        print(f"\n{name}: {g['units']} units, {g['windows']} windows, {g['reports']} reports | CRPS in percentage points", g['crps']); print('  '.join(f"{k} {v['ratio']:.3f} [{v['lo']:.3f}, {v['hi']:.3f}] strict [{v['strict_lo']:.3f}, {v['strict_hi']:.3f}] ({v['better']})" for k, v in g['ratio'].items()))
    fault = lambda z: z['false'][NS:].any(1)
    table('healthy days', early); table('healthy days, days as units', early, unit=list(day)); table('healthy days, 8 and 9 March', np.isin(day, HEALTHY[-2:])); table('from 12 March', ~early); table('false calibration readings', ~early & (bad > 0)); table('no false calibration reading', ~early & (bad == 0))
    table('from 12 March, reports with a false reading', ~early, fault); table('from 12 March, reports without a false reading', ~early, lambda z: ~fault(z))
    for name, use in (('healthy days', early), ('from 12 March', ~early)):
        w = [z for z, e in zip(Z, use) if e]; cat = lambda f: np.concatenate([f(z) for z in w]); share = lambda x, y: float((x & y).sum() / max(y.sum(), 1)); R.setdefault('recognized', {})[name] = {s: dict(calibration=share(cat(lambda z: ~z['trusted'][i]), cat(lambda z: z['false'][:NS])), calibration_alarms=share(cat(lambda z: ~z['trusted'][i]), cat(lambda z: z['told'][:NS] & z['seen'][:NS])), reports=share(cat(lambda z: z['suspicion'][i] > .5), cat(lambda z: z['false'][NS:])), alarms=share(cat(lambda z: z['suspicion'][i] > .5), cat(lambda z: z['told'][NS:] & z['seen'][NS:]))) for i, s in enumerate(('groups', 'stream'))}
        R.setdefault('coverage', {})[name] = {s: float(np.mean(cat(lambda z: (z['pit'][i] >= .05) & (z['pit'][i] <= .95)))) for i, s in enumerate(SYSTEMS)}; print('\n' + name, {s: {k: round(v, 3) for k, v in r.items()} for s, r in R['recognized'][name].items()}, '\ncoverage of 90% intervals', {k: round(v, 3) for k, v in R['coverage'][name].items()})
    Path(out).write_text(json.dumps(R, indent=1))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--panels', default='third_panels'); ap.add_argument('--out', required=True); ap.add_argument('--nets', default=''); ap.add_argument('--every', type=int, default=2); ap.add_argument('--part', default='0/1'); ap.add_argument('--summary', default=''); ap.add_argument('--lab', default=''); ap.add_argument('--days', default=''); ap.add_argument('--count', action='store_true', help='only count the windows'); a = ap.parse_args()
    if a.summary:
        return (lab if a.lab else nets)(a.out, a.summary)
    torch.set_num_threads(1); out = Path(a.out); part, parts = map(int, a.part.split('/')); t0 = time.time()
    if a.count:
        C = {n: chosen(torch.load(Path(a.panels) / f'{n}.pt', weights_only=False), a.every) for n in NETS}; return print({n: len(v) for n, v in C.items()}, sum(map(len, C.values())))
    out.mkdir(parents=True, exist_ok=True); N = {k: load(r)[0].eval() for k, r in (RUNS | MORE | LATER).items()}; chain = groups.Chain()

    def scores(X, Y, when, true, seed):
        g = lambda: torch.Generator().manual_seed(int(np.random.default_rng(seed).integers(2 ** 31))); E, y, M, D, changed = answers(N, X, Y, when, true, NS, g, chain); s = [score(E[k], y) for k in SYSTEMS]; return dict(crps=np.stack([v[0] for v in s]), pit=np.stack([v[1] for v in s]).astype('float16'), seen=np.isfinite(X), trusted=M, suspicion=D.astype('float16'), changed=changed.astype('float16'))
    if a.lab:
        import lab_stream
        for w in list(lab_stream.windows(a.lab, a.days.split(',') if a.days else HEALTHY + FAILING))[part::parts]:
            np.savez_compressed(out / f"{w['sensor']}_{w['day'][-2:]}.npz", **scores(w['X'], w['Y'], w['when'], w['told'], w['seed']), told=w['told'], false=w['false'], scale=w['Y'][:NS].std(), sensor=w['sensor'], day=w['day']); print(w['sensor'], w['day'], f'{time.time() - t0:.0f}s', flush=True)
        return
    for n in a.nets.split(',') if a.nets else list(NETS):
        d = torch.load(Path(a.panels) / f'{n}.pt', weights_only=False); use = chosen(d, a.every)[part::parts]; R = {}
        for i in use:
            o = np.argsort(d['time'][i], kind='stable'); X, Y, when = d['X'][i][o].astype(float), d['Y'][i][o].astype(float), np.asarray(d['time'][i])[o].astype(float)
            for f, k in CONDITIONS:
                s = third.seed(n, int(i), 90 + k + 10 * (f == 'new')); Z, true = faults.whole(X, when, NS, k, s, unseen.inject if f == 'new' else None)
                for name, v in (scores(Z, Y, when, true, s) | dict(false=~true)).items():
                    R.setdefault(f'{name}|{f}|{k}', []).append(v)
            if i == use[0]:
                print(n, 'first window', f'{time.time() - t0:.0f}s', flush=True)
        np.savez_compressed(out / f'{n}_{part}.npz', index=use, keys=np.array(d['keys'])[use], digest=d.get('digest', ''), **{k: np.stack(v) for k, v in R.items()}); print(n, len(use), 'windows', f'{time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
