"""How often a reading of a query repeats a calibration value of the same sensor exactly (development windows; added for the second design).

    python readings.py --folder dev_panels --prefix dev_ --out results/readings.json
"""
import argparse, json
from pathlib import Path
import numpy as np
import torch
from evaluate import nested_masks                                            # noqa: F401  (keeps the import path of the project)

ap = argparse.ArgumentParser(); ap.add_argument('--folder', default='dev_panels'); ap.add_argument('--prefix', default='dev_'); ap.add_argument('--nets', default='usgs_ny,usgs_wa,dwd_p,aurn_pm25'); ap.add_argument('--out', required=True); a = ap.parse_args(); res = {}
for n in a.nets.split(','):
    q = torch.load(Path(a.folder) / f'{a.prefix}{n}.pt', weights_only=False)['pool']; sx, sm, qx, qn, sy, qy = (q[k].double().numpy() for k in ('sx', 'sm', 'qx', 'qnat', 'sy', 'qy'))
    hit = np.zeros(qx.shape, bool)
    for i in range(sx.shape[1]):                                              # stored values are single precision and share one scale per sensor and window
        hit |= (np.abs(qx - sx[:, i:i + 1]) < 1e-5) & (sm[:, i:i + 1] > 0)
    y = (np.abs(qy[:, :, None] - sy[:, None]) < 1e-6).any(-1); res[n] = dict(windows=len(qx), readings=float(hit[qn > 0].mean()), targets=float(y.mean())); print(n, res[n])
Path(a.out).write_text(json.dumps(res, indent=1))
