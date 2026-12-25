"""Windows of the second test (PROTOCOL.md, second test): the 48 test targets of every network from 13 October to 23 December 2026.

    python second.py --out second_panels
Construction as in the first test (realdata_v16 / v17: 48 calibration rows, 48 queries, 20% of the calibration cells hidden), on the data of
fetch_second.py: windows of three days for the rivers and of seven days for weather and air quality, the first one starting on
13 October. The input sensors are those of the first test, chosen on the source period. The four conditions lose 0, 3, 6 and 9 further
sensors per query in one random order, so that the masks are nested, and always keep one reading.
"""
import argparse, hashlib
from pathlib import Path
import numpy as np
import torch
import data, realdata
from evaluate import nested_masks
from fetch_second import FROM, TO

SEED = 20261013
LOST = (0, 3, 6, 9)


def windows(net, folder):
    mod, old = data.NETS[net]; r = mod.load(net, old); tf, *_, days, drop, k, _ = mod.NETS[net]; d = np.load(Path(folder) / f'{net}.npz'); assert [str(i) for i in d['ids']] == r['ids']
    V = d['V'].astype(float); ts = d['ts'].astype('datetime64[s]'); V = np.log1p(np.where(V >= 0, V, np.nan)) if tf == 'log1p' else V; win = np.timedelta64(days, 'D'); rng = np.random.default_rng([SEED, sorted(data.NETS).index(net)])
    starts = np.arange(np.datetime64(FROM), np.datetime64(TO), win).astype('datetime64[s]'); starts = starts[starts + win <= np.datetime64(TO)]; targets = mod.new_targets(V.shape[1], data.PANEL_SEED[net], k)[0]; out = []
    for s in starts:
        rows = np.flatnonzero((ts >= s) & (ts < s + win))
        for t in targets:
            idx = rows[~np.isnan(V[rows, t])]
            if len(idx) >= data.NS + data.NQ:
                out.append(realdata._episode(rng, V[:, r['nbr'][t]], V[:, t], idx, drop) + (f"{str(s)[:10]}|{r['ids'][t]}",))
    return out, len(starts) * len(targets)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--data', default=str(data.ROOT / 'data_snapshots' / 'second')); ap.add_argument('--out', default='second_panels'); a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for n in data.NETS:
        e, planned = windows(n, a.data); pool = realdata.to_pool(e); pool.pop('anchors', None); m = nested_masks(pool['qnat'].float()); conds = {k: m[k].numpy() for k in LOST}
        h = hashlib.sha256(b''.join(np.ascontiguousarray(np.asarray(v, np.float64)).tobytes() for v in [*(pool[k].double().numpy() for k in ('sx', 'sy', 'sm', 'qx', 'qy', 'qnat')), *conds.values()])).hexdigest()[:16]
        torch.save(dict(pool=pool, conds=conds, digest=h), out / f'second_{n}.pt')
        print(n, 'windows', len(e), 'of', planned, 'groups', len({k[-1].split('|')[0] for k in e}), 'digest', h, flush=True)


if __name__ == '__main__':
    main()
