"""Windows of the fourth test (PROTOCOL.md, fourth test) from the data of fetch_fourth.py, with the rules of third.py: 24 targets per network, the eleven most correlated
other sensors as inputs, windows of three days (every 30 minutes) or seven days (every hour) with 48 calibration rows and 48 reports at random instants.

    python fourth.py --part test --out fourth_panels --later later_fourth_panels      both designs with fixed calibration rows (the third is built when scoring, see dev_clock.py)
    python fourth.py --part choice --out fourth_pilot --later later_fourth_pilot      the days on which stations and inputs were chosen, for trying the programs
Calibration first: the same 96 instants of every second window in the order of time, the first 48 as calibration rows (as later_third.py, which took every fourth window).
"""
import argparse, hashlib
from pathlib import Path
import numpy as np
import torch
import data, fetch_fourth, third
for k in ('NETS', 'DAYS', 'EARLIER', 'SEED'): setattr(third, k, getattr(fetch_fourth, k))
NS = third.NS


def later(d, every=2):
    """the same instants in the order of time, every `every`-th window; left out if the target shows fewer than five values in the calibration rows"""
    X, Y, K, W = [], [], [], []
    for i in range(0, len(d['X']), every):
        o = np.argsort(d['time'][i], kind='stable'); y = d['Y'][i][o]
        if len(np.unique(y[:NS])) >= 5: X.append(d['X'][i][o]); Y.append(y); K.append(d['keys'][i]); W.append(d['time'][i][o])
    return dict(X=np.array(X), Y=np.array(Y), keys=K, time=np.array(W), planned=d['planned'], inputs=d['inputs'])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--part', choices=fetch_fourth.DAYS, required=True); ap.add_argument('--data', default=str(data.ROOT / 'data_snapshots' / 'fourth')); ap.add_argument('--out', required=True); ap.add_argument('--later', required=True)
    ap.add_argument('--nets', default=','.join(fetch_fourth.NETS)); a = ap.parse_args()
    for f in (a.out, a.later): Path(f).mkdir(parents=True, exist_ok=True)
    for n in a.nets.split(','):
        d = third.windows(n, a.data, a.part); e = later(d)
        for x, f in ((d, a.out), (e, a.later)):
            x['digest'] = hashlib.sha256(np.ascontiguousarray(x['X']).tobytes() + np.ascontiguousarray(x['Y']).tobytes()).hexdigest()[:16]; torch.save(x, Path(f) / f'{n}.pt')
        print(n, 'windows', len(d['X']), 'of', d['planned'], '| calibration first', len(e['X']), '| groups', len({k.split('|')[0] for k in d['keys']}), 'targets', len(d['inputs']), f"readings present {np.isfinite(d['X']).mean():.3f}", 'digests', d['digest'], e['digest'], flush=True)


if __name__ == '__main__':
    main()
