"""The third test with the calibration first (PROTOCOL.md, third test; planned while the scoring was running and before any of its results was read).

In the three tests, the calibration rows and the reports of a window are random instants. In operation, the calibration comes first. Here the same 96 instants of a window
are put in the order of time: the first 48 are the calibration rows, the last 48 are the reports. Systems, faults, scores and programs are those of the third test.

    python later_third.py --panels third_panels --out later_third_panels --every 4                      every fourth window, such that all targets take their turn
    for i in 0 1 2 3; do python score_third.py --panels later_third_panels --out results/third_later --part $i/4 & done; wait
    for i in 0 1 2 3; do python certify.py --panels later_third_panels --nets <all> --out results/third_later_certificate --part $i/4 & done; wait
    python analyze_third.py --scores results/third_later --out results/third_later/analysis.json          (and --certificate, as for the third test)
    python later_third.py --panels third_panels --later later_third_panels --out results/third_later/compare.json

The last step compares the CRPS in the units of the target with that of the same systems on the same windows in the third test. A window is left out if the target shows
fewer than five different values in the calibration rows, as in third.py. The guarantee of the certified intervals does not hold here, because calibration rows and reports
are not exchangeable; the shares of covered targets show how much is lost.
"""
import argparse, hashlib, json, math
from pathlib import Path
import numpy as np
import torch
from analyze_second import interval
from certify import turn
from fetch_third import NETS
from third import LOST, NS


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--panels', default='third_panels'); ap.add_argument('--later', default=''); ap.add_argument('--out', required=True); ap.add_argument('--every', type=int, default=4); ap.add_argument('--scores', nargs=2, default=('results/third', 'results/third_later'))
    a = ap.parse_args(); out = Path(a.out)
    if not a.later:
        out.mkdir(parents=True, exist_ok=True)
        for n in NETS:
            d = torch.load(Path(a.panels) / f'{n}.pt', weights_only=False); keep, X, Y, W = [], [], [], []
            for i in turn(d['keys'], a.every):
                o = np.argsort(d['time'][i], kind='stable'); assert len(set(d['time'][i])) == len(o)
                if len(np.unique(d['Y'][i][o[:NS]])) >= 5:
                    keep.append(int(i)); X.append(d['X'][i][o]); Y.append(d['Y'][i][o]); W.append(d['time'][i][o])
            X, Y = np.array(X), np.array(Y); t = np.array(W); assert (t[:, :NS].max(1) < t[:, NS:].min(1)).all()
            torch.save(dict(X=X, Y=Y, keys=[d['keys'][i] for i in keep], time=t, planned=len(turn(d['keys'], a.every)), inputs=d['inputs'], origin=keep, digest=hashlib.sha256(np.ascontiguousarray(X).tobytes() + np.ascontiguousarray(Y).tobytes()).hexdigest()[:16]), out / f'{n}.pt')
            print(n, len(keep), 'of', len(turn(d['keys'], a.every)), 'windows, the same instants in the order of time', flush=True)
        return
    S = {k: json.loads((Path(f) / 'systems.json').read_text()) for k, f in zip(('random', 'later'), a.scores)}; assert S['random'] == S['later']; S = S['random']; R, G, C = {}, [], []
    for n in NETS:
        d, e = (torch.load(Path(p) / f'{n}.pt', weights_only=False) for p in (a.panels, a.later)); sd = lambda Y: Y[:, :NS].std(1, ddof=1); z = {}
        for k, f in zip(('random', 'later'), a.scores):
            q = [np.load(x) for x in sorted(Path(f).glob(f'{n}_[0-9]*.npz'))]; i = np.concatenate([x['index'] for x in q]); o = np.argsort(i); assert (i[o] == np.arange(len(i))).all() and all(str(x['digest']) == (d if k == 'random' else e)['digest'] for x in q)
            z[k] = {f'{t}|{c}': np.concatenate([x[f'{t}|{c}'] for x in q])[o][:, :, 0].mean(-1) for t, m in (('announced', LOST), ('silent', range(4))) for c in m}
        i = np.array(e['origin']); assert [d['keys'][j] for j in i] == e['keys']; G += [f"{n}|{k.split('|')[0]}" for k in e['keys']]; C += list(np.abs(e['Y'][:, NS:].mean(1) - e['Y'][:, :NS].mean(1)) / sd(e['Y']))
        for k in z['later']:
            R.setdefault(k, []).append(np.stack((z['later'][k] * sd(e['Y'])[:, None], z['random'][k][i] * sd(d['Y'])[i][:, None])))
    G = np.array(G); u = sorted(set(G)); res = dict(windows=len(G), groups=len(u), shift=float(np.median(C)), later_over_random={})
    for k, v in R.items():
        v = np.concatenate(v, 1); names = S[k.split('|')[0]]                                               # (later or random, windows, systems)
        for j, s in enumerate(names):
            r = np.array([math.log(v[0][G == g, j].mean() / v[1][G == g, j].mean()) for g in u]); m, lo, hi = np.exp(interval(r, .95)); res['later_over_random'][f'{k}|{s}'] = dict(ratio=float(m), lo=float(lo), hi=float(hi))
    out.parent.mkdir(parents=True, exist_ok=True); out.write_text(json.dumps(res, indent=1)); print(res['windows'], 'windows', res['groups'], 'groups; mean of the reports minus mean of the calibration, median', round(res['shift'], 2), 'standard deviations')
    for k in ('announced|0', 'announced|9', 'silent|1', 'silent|3'):
        print(k, {s: round(res['later_over_random'][f'{k}|{s}']['ratio'], 2) for s in S[k.split('|')[0]]})


if __name__ == '__main__':
    main()
