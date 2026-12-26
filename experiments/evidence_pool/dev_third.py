"""Development windows (dev_panels, before 10 September 2026) in the format of the programs of the third test.

    python dev_third.py --panels dev_panels --out dev_third_panels
    python score_third.py --panels dev_third_panels --nets usgs_ny,usgs_wa,dwd_p,aurn_pm25 --out results/third_dev --part 7/46
    python certify.py --panels dev_third_panels/certificate --nets usgs_ny,usgs_wa,dwd_p,aurn_pm25 --out results/third_dev/certificate --part 3/24

<network>.pt               the stored windows with their queries in the order of time
certificate/<network>.pt   20% of the calibration readings of these windows are hidden, so that few calibration rows are complete. For the certified intervals, calibration
                           rows and reports are therefore both drawn at random from those queries of a window in which all sensors were read: six reports, the others are the rows
The instants are drawn again from the stored data, which checks that they give the stored windows.
"""
import argparse
from pathlib import Path
import numpy as np
import torch
import devpanel, realdata_v9
from realdata import NQ, NS

NETS, first = ('usgs_ny', 'usgs_wa', 'dwd_p', 'aurn_pm25'), realdata_v9._episode


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--panels', default='dev_panels'); ap.add_argument('--out', default='dev_third_panels'); a = ap.parse_args(); out = Path(a.out); (out / 'certificate').mkdir(parents=True, exist_ok=True); P = []

    def keep(rng, X, y, idx, drop):
        s = rng.bit_generator.state; P.append(rng.choice(idx, NS + NQ, replace=False)); rng.bit_generator.state = s; return first(rng, X, y, idx, drop)
    realdata_v9._episode = keep
    for n in NETS:
        P.clear(); new = devpanel.build(n)[0]; old = torch.load(Path(a.panels) / f'dev_{n}.pt', weights_only=False, map_location='cpu'); sel, p = np.asarray(old['sel']), old['pool']; assert all(torch.equal(new[k][torch.as_tensor(sel)], p[k]) for k in ('sx', 'sy', 'qx', 'qy')), 'the stored windows'
        o = np.stack(P)[sel][:, NS:].argsort(1); f = lambda x, m: np.where(m.numpy() > 0, x.double().numpy(), np.nan); q, y = np.take_along_axis(f(p['qx'], p['qnat']), o[..., None], 1), np.take_along_axis(p['qy'].double().numpy(), o, 1)
        X, Y = np.concatenate((f(p['sx'], p['sm']), q), 1), np.concatenate((p['sy'].double().numpy(), y), 1); torch.save(dict(X=X, Y=Y, keys=p['keys'], digest='dev'), out / f'{n}.pt'); rng = np.random.default_rng(5); A, B, ok = np.full_like(X, np.nan), np.zeros_like(Y), 0
        for i in range(len(X)):
            c = NS + rng.permutation(np.flatnonzero(np.isfinite(X[i, NS:]).all(1))); r, k = c[:6], np.sort(c[6:]); A[i, :len(k)], B[i, :len(k)], A[i, NS:NS + len(r)], B[i, NS:NS + len(r)] = X[i, k], Y[i, k], X[i, r], Y[i, r]; ok += len(k) >= 39
        torch.save(dict(X=A, Y=B, keys=p['keys'], digest='dev'), out / 'certificate' / f'{n}.pt'); print(n, len(X), 'windows; at least 39 complete calibration rows in', ok, flush=True)


if __name__ == '__main__':
    main()
