"""Pipeline check without the new networks: (1) the inputs of data.panel_pool are, window by window and sensor by sensor,
one affine map of the stored inputs, the same for calibration rows and queries; (2) targets map back to the stored
physical units; (3) masks agree and every test condition only removes sensors; (4) the stored TabPFN-3.5 outputs belong to
the same queries (their squared errors are reproduced from the stored means); (5) the cross-fit folds line up."""
import sys
import numpy as np
import torch
import data, analyze, realdata
from evaluate import crossfit

torch.set_num_threads(3)
for n in (sys.argv[1:] or data.NETS):
    tag, fp, fc, fq, fk = analyze.files(n)
    panel = torch.load(fp, weights_only=False); q = panel['pool']; p = data.panel_pool(panel); N = q['n']
    a, b, m = q['sx'].double().numpy(), p['sx'].double().numpy(), q['sm'].numpy() > 0
    c, d, mq = q['qx'].double().numpy(), p['qx'].double().numpy(), q['qnat'].numpy() > 0
    worst = 0.
    for t in range(N):
        for j in range(a.shape[2]):
            u, v = a[t, m[t, :, j], j], b[t, m[t, :, j], j]
            if len(u) > 2 and u.std() > 1e-6 and v.std() > 1e-6:
                k, i = np.polyfit(u, v, 1); keep = mq[t, :, j] & (np.abs(d[t, :, j]) < 19.9)
                worst = max(worst, np.abs(k * u + i - v).max(), np.abs((k * c[t, keep, j] + i - d[t, keep, j]) / (1 + np.abs(d[t, keep, j]))).max(initial=0))
    y = p['qy'].double() * p['yscale'][:, None] + p['yloc'][:, None]; ey = (y - q['qy'].double()).abs().max().item()
    T, Q, K = np.load(fc), np.load(fq), np.load(fk); ok = np.isfinite(T['e0_nll'])
    es = max(np.abs(((Q[f'e{e}_mean'] - q['qy'].double().numpy()) ** 2).mean(1) - T[f'e{e}_se'])[ok].max() / T[f'e{e}_se'][ok].mean() for e in (0, 3, 6))
    en = max(np.abs(Q[f'e{e}_nll'].mean(1) - T[f'e{e}_nll'])[ok].max() for e in (0, 3, 6))
    sub = all(((panel['conds'][e] <= q['qnat'].numpy()).all() and (panel['conds'][e].sum(-1) >= np.minimum(1, q['qnat'].numpy().sum(-1))).all()) for e in (0, 3, 6))
    nat = bool((p['qnat'].numpy() == q['qnat'].numpy()).all() and (p['sm'].numpy() == q['sm'].numpy()).all())
    cf = crossfit(panel, 4); yc = (cf['qy'].double() * cf['yscale'][:, None] + cf['yloc'][:, None]).reshape(N, -1); ec = (yc - q['sy'].double()).abs().max().item()
    print(f'{n:13s} {N} affine {worst:.1e} target {ey:.1e} tabpfn se {es:.1e} nll {en:.1e} masks {nat} subset {sub} crossfit {ec:.1e} cf shape {K["cf_e0_nll"].shape} undefined {int((~ok).sum())}', flush=True)
