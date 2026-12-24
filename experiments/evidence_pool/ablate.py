"""Ablations on the development windows (before 10 September 2026): every run against the full design with the same training
budget, paired by window; t intervals over the 92 groups of network and period. No test window is used.

    python ablate.py --runs a_full,a_nopath,... --out results/ablate.json [--every 2] [--device cuda]
"""
import argparse, json
from pathlib import Path
import numpy as np
import torch
import data
from analyze import paired, ratio
from devscore import NETS
from evaluate import load, score_many

ap = argparse.ArgumentParser(); ap.add_argument('--runs', required=True); ap.add_argument('--out', required=True); ap.add_argument('--every', type=int, default=2)
ap.add_argument('--device', default='cpu'); ap.add_argument('--folder', default='dev_panels'); ap.add_argument('--root', default='runs'); ap.add_argument('--chunk', type=int, default=96); a = ap.parse_args()
if a.device != 'cpu':
    torch.set_default_device(a.device)
runs = a.runs.split(','); M = {}; G, N, ok = [], [], []; W = {}
models = {r: load(Path(a.root) / r) for r in runs}
for n in NETS:
    d = torch.load(Path(a.folder) / f'dev_{n}.pt', weights_only=False, map_location='cpu'); s = np.arange(0, d['pool']['n'], a.every); t = torch.as_tensor(s, device='cpu'); p = data.panel_pool(d, t)
    y = d['pool']['qy'][t].double().numpy(); w = data.step(n, y); half = torch.as_tensor(w / 2, device=a.device); sd = p['yscale'].cpu().numpy(); T = d['tabpfn']; T0 = d['tabpfn_q']; f = np.isfinite(T['e0_nll'][s])
    conds = {e: torch.as_tensor(m[s], dtype=torch.float32, device=a.device) for e, m in d['conds'].items()}; ok.append(f); N += [n] * len(s); G += [f"{n}|{d['pool']['keys'][i].split('|')[0]}" for i in s]
    for e in (0, 3, 6):
        M.setdefault(('tabpfn', e, 'crps'), []).append(T[f'e{e}_crps'][s] / sd); M.setdefault(('tabpfn', e, 'bin'), []).append(np.maximum(T0[f'e{e}_nll'][s].astype(float) - np.log(w), 0.).mean(1))
    for r, (m, c) in models.items():
        W[r] = sum(v.numel() for v in m.parameters())
        for e, q in score_many([m.to(a.device).eval()], p, conds, chunk=a.chunk, half=half, top=512).items():
            M.setdefault((r, e, 'crps'), []).append(q['crps'].mean(1) / sd); M.setdefault((r, e, 'bin'), []).append(q['bin'].mean(1))
M = {k: np.where(np.concatenate(ok), np.concatenate(v), np.nan) for k, v in M.items()}; G, N = np.array(G), np.array(N); base = runs[0]; res = dict(weights=W, windows=int(np.concatenate(ok).sum()), groups=len(set(G)))
for r in runs:
    res[r] = {str(e): dict(tabpfn=ratio(M[r, e, 'crps'], M['tabpfn', e, 'crps'], G), full=ratio(M[r, e, 'crps'], M[base, e, 'crps'], G) if r != base else None, bin=paired(M[r, e, 'bin'], M[base, e, 'bin'], G) if r != base else None) for e in (0, 3, 6)}
    print(f'{r:12s} {W[r]:8d}', ' | '.join(f"{e} lost: to TabPFN {v['tabpfn']['ratio']:.3f}" + (f" to full {v['full']['ratio']:.3f} [{v['full']['lo']:.3f}, {v['full']['hi']:.3f}] loss {v['bin']['gain']:+.3f}" if v['full'] else '') for e, v in res[r].items()), flush=True)
Path(a.out).write_text(json.dumps(res, indent=1))
