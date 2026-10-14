"""Rebuild the v10 windows (4 networks, April/July to September 2026) as a development set with stored TabPFN-3.5 outputs.

The targets of these windows are the 48 old targets of each network, never the test targets of this study, and only windows that
end before the test period of this study (10 September 2026) are kept. The reconstruction is accepted only if the targets
reproduce the stored squared errors and the stored windows of TabPFN-3.5.
    python devpanel.py --out dev_panels
"""
import argparse
from pathlib import Path
import numpy as np
import torch
import data
import realdata, realdata_v10, realdata_v16

SEED, CUT = 10101, np.datetime64('2026-09-10')


def build(n):
    raw = realdata_v16.load(f'{n}_f', data.ROOT / 'data_snapshots' / 'v16')
    pool = realdata.to_pool(realdata_v10.episodes(n, raw, 'test', SEED))
    conds = {e: realdata.condition_masks(pool, e, SEED + 100 + e) for e in (0, 3, 6)}
    return pool, conds


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', default='dev_panels'); a = ap.parse_args()
    out = Path(a.out); out.mkdir(exist_ok=True); torch.set_num_threads(3)
    for n in realdata_v10.NETS:
        pool, conds = build(n)
        r = data.ROOT / 'artifacts' / 'v13_tabpfn35' / n
        T, Q = np.load(r / f'cells_real_{n}_s{SEED}.npz'), np.load(r / f'pq_real_{n}_s{SEED}.npz')
        assert len(T['e0_nll']) == pool['n'], (n, len(T['e0_nll']), pool['n'])
        y = pool['qy'].double().numpy(); ok = np.isfinite(T['e0_nll'])
        err = max(float(np.abs(((Q[f'e{e}_mean'].astype(float) - y) ** 2).mean(1)[ok] / T[f'e{e}_se'][ok] - 1).max()) for e in (0, 3, 6))
        start = np.array([np.datetime64(k.split('|')[0]) for k in pool['keys']]); win = np.timedelta64(realdata_v10.NETS[n][4], 'D')
        sel = np.flatnonzero(start + win <= CUT)
        print(n, 'windows', pool['n'], 'undefined', int((~ok).sum()), 'largest relative error of the squared errors', err, '| kept', len(sel), 'groups', len(set(start[sel])), flush=True)
        t = torch.as_tensor(sel)
        sub = {k: (v[t] if torch.is_tensor(v) and v.dim() else v) for k, v in pool.items() if k not in ('anchors', 'n', 'keys')}
        sub['n'], sub['keys'] = len(sel), [pool['keys'][i] for i in sel]
        torch.save(dict(pool=sub, conds={e: m[sel] for e, m in conds.items()}, sel=sel,
                        tabpfn={k: T[k][sel] for k in T.files}, tabpfn_q={k: Q[k][sel] for k in Q.files}), out / f'dev_{n}.pt')


if __name__ == '__main__':
    main()
