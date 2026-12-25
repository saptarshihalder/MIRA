"""Where UPT loses against the matched transformer: log loss at the reporting step on test queries whose target value already occurs in
the calibration rows, and on queries with a new value. Added after the scoring; it only reads the stored scores of evaluate.py.

    python repeats.py --scores results/test --out results/repeats.json
Queries are averaged within each group (test period) of a network; t intervals over the groups of the network.
"""
import argparse, json
from pathlib import Path
import numpy as np
import torch
import data
from analyze import files, interval

ap = argparse.ArgumentParser(); ap.add_argument('--scores', default='results/test'); ap.add_argument('--out', required=True); a = ap.parse_args(); res = {}
for n in data.NETS:
    tag, f = files(n)[:2]; U, F = (np.load(Path(a.scores) / f'{m}__{tag}.npz') for m in ('upt', 'plain')); d = torch.load(f, weights_only=False)['pool']
    y, sy = d['qy'].double().numpy(), d['sy'].double().numpy(); g = np.array([k.split('|')[0] for k in d['keys']]); old = (np.abs(y[:, :, None] - sy[:, None]) < 1e-6).any(-1); r = res[n] = dict(share=float(old.mean()))
    for e in (0, 3, 6):
        D = U[f'e{e}_q_bin'].astype(float) - F[f'e{e}_q_bin']
        for name, m in (('repeated', old), ('new', ~old)):
            v = [D[g == k][m[g == k]].mean() for k in sorted(set(g)) if m[g == k].any()]; c = interval(v, .95)
            r[f'{name}|{e}'] = dict(difference=c[0], lo=c[1], hi=c[2], groups=len(v), queries=int(m.sum()), upt=float(U[f'e{e}_q_bin'][m].mean()), plain=float(F[f'e{e}_q_bin'][m].mean()), part=float((D * m).sum() / m.size))
    print(f"{n:12s} repeated {r['share']:.2f} |", ' | '.join(f"{e} lost: repeated {r[f'repeated|{e}']['difference']:+.3f} [{r[f'repeated|{e}']['lo']:+.3f}, {r[f'repeated|{e}']['hi']:+.3f}] new {r[f'new|{e}']['difference']:+.3f} [{r[f'new|{e}']['lo']:+.3f}, {r[f'new|{e}']['hi']:+.3f}]" for e in (0, 3, 6)))
Path(a.out).write_text(json.dumps(res, indent=1))
