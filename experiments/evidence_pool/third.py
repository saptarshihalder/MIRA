"""Windows of the third test (PROTOCOL.md, third test) from the data of fetch_third.py.

    python third.py --part test --out third_panels          3 to 23 December 2026 (British wind farms: 3 to 23 November)
    python third.py --part choice --out third_pilot         the days on which stations and inputs were chosen, for trying the programs

Per network 24 targets are drawn at random from the stations of the first part that show at least ten different values there. The inputs of a target are the eleven other
sensors with the largest absolute correlation with it on the days of the first part. A sensor that repeats more than half of the target's readings is the same instrument
under another name and is not an input. A window has three days (readings every 30 minutes) or seven days (every hour): 48 calibration rows and 48 reports at random instants
at which the target was measured, the reports in the order of time. Readings that are missing in the data stay missing, and nothing else is hidden. A window is left out if the
target was measured at fewer than 96 instants or has fewer than five different values in the calibration rows.
"""
import argparse, hashlib, zlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import data
from fetch_third import DAYS, EARLIER, NETS, SEED

TARGETS, P, NS, NQ, LOST = 24, 11, 48, 48, (0, 3, 6, 9)


def seed(name, *k):
    """Seed of a random draw for the network `name`; the draws do not depend on how the work is divided."""
    return (SEED, zlib.crc32(name.encode()), *k)


def values(name, V):
    V = V.astype(float); return np.log1p(np.where(V >= 0, V, np.nan)) if NETS[name][3] == 'log1p' else V


def inputs(V, rng):
    """V (T, N) of the first part -> targets and their inputs (indices of stations)."""
    ok = np.isfinite(V); C = pd.DataFrame(V).corr(min_periods=len(V) // 2).abs().to_numpy(copy=True); np.fill_diagonal(C, np.nan); many = np.array([len(np.unique(V[ok[:, j], j])) >= 10 for j in range(V.shape[1])]); out = {}
    for t in rng.permutation(np.flatnonzero(many)):
        same = np.array([np.mean(V[b, j] == V[b, t]) > .5 if (b := ok[:, j] & ok[:, t]).any() else False for j in range(V.shape[1])]); c = np.where(same | ~np.isfinite(C[t]), -1, C[t]); o = np.argsort(-c, kind='stable')[:P]
        if (c[o] >= 0).all():
            out[int(t)] = o
        if len(out) == TARGETS:
            break
    return dict(sorted(out.items()))


def windows(name, folder, part):
    rng = np.random.default_rng([SEED, 3, list(NETS).index(name)]); old = np.load(Path(folder) / f'{name}_choice.npz'); pick = inputs(values(name, old['V']), rng); d = np.load(Path(folder) / f'{name}_{part}.npz'); assert (d['ids'] == old['ids']).all()
    V, ts = values(name, d['V']), d['ts'].astype('datetime64[s]'); shift = np.timedelta64(EARLIER.get(name, 0), 'D'); lo, hi = (np.datetime64(x) - shift for x in DAYS[part]); win = np.timedelta64(NETS[name][5], 'D'); starts = np.arange(lo, hi, win).astype('datetime64[s]'); starts = starts[starts + win <= hi]; X, Y, K, W = [], [], [], []
    for s in starts:
        rows = np.flatnonzero((ts >= s) & (ts < s + win))
        for t, use in pick.items():
            i = rows[np.isfinite(V[rows, t])]
            if len(i) < NS + NQ:
                continue
            i = rng.choice(i, NS + NQ, replace=False); i = np.r_[np.sort(i[:NS]), np.sort(i[NS:])]
            if len(np.unique(V[i[:NS], t])) >= 5:
                X.append(V[i][:, use]); Y.append(V[i, t]); K.append(f"{str(s)[:10]}|{d['ids'][t]}"); W.append(ts[i])
    return dict(X=np.array(X), Y=np.array(Y), keys=K, time=np.array(W).astype('int64'), planned=len(starts) * len(pick), inputs={str(d['ids'][t]): [str(d['ids'][j]) for j in o] for t, o in pick.items()})


def pool(d, sel=slice(None)):
    """The windows in the format of the networks: everything is standardized by the calibration rows of its window."""
    X, Y = d['X'][sel], d['Y'][sel]; return data.attach_anchor(data.standardize(X, Y, np.isfinite(X[:, :NS]), NS))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--part', choices=DAYS, required=True); ap.add_argument('--data', default=str(data.ROOT / 'data_snapshots' / 'third')); ap.add_argument('--out', required=True); ap.add_argument('--nets', default=','.join(NETS)); a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for n in a.nets.split(','):
        d = windows(n, a.data, a.part); d['digest'] = hashlib.sha256(np.ascontiguousarray(d['X']).tobytes() + np.ascontiguousarray(d['Y']).tobytes()).hexdigest()[:16]; torch.save(d, out / f'{n}.pt')
        print(n, 'windows', len(d['X']), 'of', d['planned'], 'groups', len({k.split('|')[0] for k in d['keys']}), 'targets', len(d['inputs']), f"readings present {np.isfinite(d['X']).mean():.3f}", 'digest', d['digest'], flush=True)


if __name__ == '__main__':
    main()
