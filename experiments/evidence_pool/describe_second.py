"""Description of the windows of the second test: counts, repeated values and missing readings (no model is used).

    python describe_second.py --panels second_panels --out results/second/windows.json
"""
import argparse, json
from pathlib import Path
import numpy as np
import torch
import data
from second import LOST, windows                                            # noqa: F401  (the number of planned windows follows from the grid of second.py)
from fetch_second import FROM, TO

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--panels', default='second_panels'); ap.add_argument('--data', default=str(data.ROOT / 'data_snapshots' / 'second')); ap.add_argument('--out', required=True); a = ap.parse_args(); R = {}
    for n in data.NETS:
        d = torch.load(Path(a.panels) / f'second_{n}.pt', weights_only=False, map_location='cpu'); q = d['pool']; sx, sm, qx, qn, sy, qy = (q[k].double().numpy() for k in ('sx', 'sm', 'qx', 'qnat', 'sy', 'qy')); hit = np.zeros(qx.shape, bool)
        for i in range(sx.shape[1]):
            hit |= (np.abs(qx - sx[:, i:i + 1]) < 1e-5) & (sm[:, i:i + 1] > 0)
        days = 3 if n.startswith('usgs') else 7; periods = int((np.datetime64(TO) - np.datetime64(FROM)).astype(int)) // days; keys = [k.split('|') for k in q['keys']]; left = {k: float((d['conds'][k] > 0).sum(-1).mean()) for k in LOST}
        R[n] = dict(windows=len(keys), planned=periods * 48, groups=len({k[0] for k in keys}), targets=len({k[1] for k in keys}), repeated_targets=float((np.abs(qy[:, :, None] - sy[:, None]) < 1e-6).any(-1).mean()), repeated_readings=float(hit[qn > 0].mean()), missing_in_queries=float((qn <= 0).mean()), missing_in_calibration=float((sm <= 0).mean()), sensors_left=left, constant_calibration_target=int((np.ptp(sy, 1) == 0).sum()), digest=d['digest'], snapshot=json.loads((Path(a.data) / f'{n}.json').read_text())); print(n, {k: v for k, v in R[n].items() if k != 'snapshot'}, flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); Path(a.out).write_text(json.dumps(R, indent=1))
