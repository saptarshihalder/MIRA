"""Sensors that fail while the calibration is still running: scores of stream.py on the networks of the third test (PROTOCOL.md, third test, item 6).

    for i in 0 1 2 3; do python stream_third.py --panels third_panels --out results/third_stream --every 2 --part $i/4 & done; wait
    python stream_third.py --out results/third_stream --summary results/third_stream/analysis.json
    python stream_third.py --panels dev_third_panels --out results/stream_dev --windows 24        # development windows; they have no times: calibration row 1, report 1, calibration row 2, ...

Every sensor that fails does so at a random instant of the window. Calibration rows and reports lie between each other in time, and both are false from this instant on. Conditions:
known|k    k = 0, 1, 3 or 5 sensors, the five kinds of faults.py, which the transformers `trained` and `whole` have learned
new|k      k = 3 or 5 sensors, the six kinds of unseen.py, which no network has learned

systems: stream    UPT with the silent mode over the whole window (stream.py);   upt: with the silent mode for the reports only (silent.py), which takes the calibration as true
         told      UPT is told which readings are false, in the calibration and in the reports
         whole     two matched transformers that were trained further on exactly this situation: failures that begin at any instant of the window, in calibration rows and reports (train.py --failing)
         trust, trained, pair_told, detector: two matched transformers that take all readings as true, were trained further on silent faults in the reports, are told the false readings, use the classical detector
         pair_stream       the matched transformers with the calibration that stream.py trusts, answers to every set of sensors averaged with its weights
         trained_stream    the fault-trained transformers with the calibration that stream.py trusts
"""
import argparse, json, time
from pathlib import Path
import numpy as np
import torch
import data, faults, silent, stream, third, unseen
from analyze_second import interval, ratio
from analyze_third import networks, read
from certify import turn
from evaluate import load, predict
from fetch_third import NETS
from score_third import ROWS, RUNS, SETS, detector, half, score, upt

SYSTEMS = ('stream', 'upt', 'told', 'trust', 'trained', 'pair_told', 'detector', 'pair_stream', 'trained_stream', 'whole')
CONDITIONS = (('known', 0), ('known', 1), ('known', 3), ('known', 5), ('new', 3), ('new', 5))
MORE, PRIMARY = dict(whole_one='runs/w_plain_s1', whole_two='runs/w_plain_s2'), 5                                             # the further networks; number of primary comparisons (stream against whole, all conditions but the first)


@torch.no_grad()
def answers(N, X, Y, when, true, n, g):
    """X (n + Q, P): readings as they arrive, calibration rows and reports each in the order of time; true: only for the systems that are told. -> {system: mixture}, targets, trusted calibration readings, suspicion of every report (stream, upt)"""
    F, T, W = ([N[k + 'one'], N[k + 'two']] for k in ('', 'trained_', 'whole_')); V, H, seen = silent.patterns(X.shape[1]), silent.Health(), np.isfinite(X); write = N['writer'].write; b = data.attach_anchor(data.standardize(X[None], Y[None], seen[None, :n], n)); w, z, q = write(b), b['qx'], b['qnat'].float(); m = detector(N['gauss'].write(b), z, q)

    def answer(w, b, lw, pair=True):
        z, q = b['qx'], b['qnat'].float(); lk, mk = silent.best(lw, V, SETS); x, own = silent.fill(w, z, q, lk, mk, ROWS, g()); return half(silent.answer(w, z, q, lk, mk), silent.read(F[:1], b, x)), silent.read(F, b, x, own) if pair else None
    lw = H.filter(H.evidence(w, z, q)); E = dict(upt=answer(w, b, lw, False)[0], trust=predict(F, b, z, q), trained=predict(T, b, z, q), whole=predict(W, b, z, q), detector=predict(F, b, z * m, m)); D = [(lw.exp() @ (1 - V))[0]]
    c = stream.window(np.where(true, X, np.nan), Y, (seen & true)[:n], n); q = c['qnat'].float(); E |= dict(told=upt(N, write(c), c, c['qx'], q, g()), pair_told=predict(F, c, c['qx'], q))
    M, e = stream.smooth(N['writer'], X[:n], Y[:n], stream.forward(N['writer'], X[:n], Y[:n])); c = stream.window(X, Y, M, n); w = write(c); lw = stream.history(H.evidence(w, c['qx'], c['qnat'].float())[0], e, when[:n], when[n:]); E['stream'], E['pair_stream'] = answer(w, c, lw); E['trained_stream'] = predict(T, c, c['qx'], c['qnat'].float()); return E, b['qy'], M, [(lw.exp() @ (1 - V))[0], *D]


def summary(folder, out):
    nets = sorted({f.name.rsplit('_', 1)[0] for f in Path(folder).glob('*_[0-9]*.npz')}); A, G, _ = read(folder, nets); R = dict(windows=len(G), groups=len(set(G)), ratio={}, coverage={}, recognized={}); show = lambda v: f"{v['ratio']:.3f} [{v['lo']:.3f}, {v['hi']:.3f}]"; print(R['windows'], 'windows', R['groups'], 'groups')
    for f, k in CONDITIONS:
        c = A[f'crps|{f}|{k}'].astype(float); m = {s: c[:, i].mean(-1) for i, s in enumerate(SYSTEMS)}
        for a, b in [('stream', s) for s in SYSTEMS[1:]] + [('upt', s) for s in (*SYSTEMS[2:7], 'whole')] + [('whole', 'trained'), ('trained_stream', 'trained'), ('pair_stream', 'trust')]:
            r = ratio(m[a], m[b], G) | dict(networks=networks(m[a], m[b], G)); r |= {'strict_' + x: v for x, v in ratio(m[a], m[b], G, 1 - .05 / PRIMARY).items() if x in ('lo', 'hi')}; R['ratio'][f'{a}/{b}|{f}|{k}'] = r
        u = A[f'pit|{f}|{k}']; R['coverage'] |= {f'{s}|{f}|{k}': float(((u[:, i] >= .05) & (u[:, i] <= .95)).mean()) for i, s in enumerate(SYSTEMS)}; seen, bad, M, D = (A[f'{x}|{f}|{k}'] for x in ('seen', 'false', 'trusted', 'suspicion')); n = M.shape[1]; share = lambda a, b: float((a & b).sum() / max(b.sum(), 1))
        R['recognized'][f'{f}|{k}'] = dict(calibration=share(~M, seen[:, :n] & bad[:, :n]), calibration_alarms=share(~M, seen[:, :n] & ~bad[:, :n]), stream=share(D[:, 0] > .5, seen[:, n:] & bad[:, n:]), stream_alarms=share(D[:, 0] > .5, seen[:, n:] & ~bad[:, n:]), upt=share(D[:, 1] > .5, seen[:, n:] & bad[:, n:]), upt_alarms=share(D[:, 1] > .5, seen[:, n:] & ~bad[:, n:]))
    for a, b in dict.fromkeys(tuple(k.split('|')[0].split('/')) for k in R['ratio']):
        v = [R['ratio'][f'{a}/{b}|{f}|{k}'] for f, k in CONDITIONS]; print(f'{a}/{b}'.ljust(24), '  '.join(map(show, v)), '| networks', ' '.join(f"{x['networks']['ratio']:.3f} ({x['networks']['better']}/{x['networks']['networks']})" for x in v))
    print('conditions', CONDITIONS, '\ncoverage of 90% intervals', {s: [round(R['coverage'][f'{s}|{f}|{k}'], 3) for f, k in CONDITIONS] for s in SYSTEMS}); [print(k, {a: round(x, 3) for a, x in v.items()}) for k, v in R['recognized'].items()]; Path(out).write_text(json.dumps(R, indent=1))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--panels', default='third_panels'); ap.add_argument('--out', required=True); ap.add_argument('--nets', default=''); ap.add_argument('--every', type=int, default=2); ap.add_argument('--windows', type=int, default=0, help='this many windows of every network, for development'); ap.add_argument('--part', default='0/1'); ap.add_argument('--summary', default=''); ap.add_argument('--conditions', default=''); a = ap.parse_args()
    if a.summary:
        return summary(a.out, a.summary)
    torch.set_num_threads(1); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); part, parts = map(int, a.part.split('/')); N = {k: load(r)[0].eval() for k, r in (RUNS | MORE).items()}; t0 = time.time(); names = a.nets.split(',') if a.nets else [n for n in (*NETS, 'usgs_ny', 'usgs_wa', 'dwd_p', 'aurn_pm25') if (Path(a.panels) / f'{n}.pt').exists()]
    todo = [(c.split('|')[0], int(c.split('|')[1])) for c in a.conditions.split(',')] if a.conditions else CONDITIONS
    for i_, n in enumerate(names):
        d = torch.load(Path(a.panels) / f'{n}.pt', weights_only=False); use = (np.linspace(0, len(d['X']) - 1, a.windows).astype(int) if a.windows else turn(d['keys'], a.every))[part::parts]; ns = 48; R = {}
        for i in use:
            X, Y = d['X'][i].astype(float), d['Y'][i].astype(float); when = np.asarray(d['time'][i]).astype(float) if 'time' in d else np.r_[np.arange(ns) * 2., np.arange(len(X) - ns) * 2. + 1]
            for f, k in todo:
                s = third.seed('stress', i_, int(i), k) if a.windows else third.seed(n, int(i), 70 + k + 10 * (f == 'new')); Z, true = faults.whole(X, when, ns, k, s, unseen.inject if f == 'new' else None); g = lambda: torch.Generator().manual_seed(int(np.random.default_rng(s).integers(2 ** 31))); E, y, M, D = answers(N, Z, Y, when, true, ns, g); c = [score(E[x], y) for x in SYSTEMS]
                for name, v in (('crps', np.stack([x[0] for x in c])), ('pit', np.stack([x[1] for x in c]).astype('float16')), ('false', ~true), ('seen', np.isfinite(Z)), ('trusted', M), ('suspicion', np.stack([x.numpy() for x in D]).astype('float16'))):
                    R.setdefault(f'{name}|{f}|{k}', []).append(v)
            if i == use[0]:
                print(n, 'first window', f'{time.time() - t0:.0f}s', flush=True)
        np.savez_compressed(out / f'{n}_{part}.npz', index=use, keys=np.array(d['keys'])[use], digest=d.get('digest', ''), **{k: np.stack(v) for k, v in R.items()}); print(n, len(use), 'windows', f'{time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
