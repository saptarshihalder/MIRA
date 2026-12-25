"""The CRPS of UPT on the test windows with all components of its pool. The declared scores use the 512 heaviest of 2,631 components
(PROTOCOL.md); this check was added after the scoring, uses the same networks, windows and failures, and also repeats the
declared scores, so that both can be compared with the stored files.

    python exact_crps.py --runs runs/f_joint_s1,runs/f_joint_s2,runs/f_joint_s3 --out results/exact [--device cuda]
"""
import argparse, time
from pathlib import Path
import numpy as np
import torch
import data
from analyze import files
from evaluate import load, metrics, pool_worlds
from joint import crps, escape, predictive
from train import take


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--runs', required=True); ap.add_argument('--out', required=True); ap.add_argument('--device', default='cpu'); ap.add_argument('--chunk', type=int, default=16); ap.add_argument('--every', type=int, default=1); a = ap.parse_args()
    models = [load(r)[0] for r in a.runs.split(',')]; out = Path(a.out); out.mkdir(parents=True, exist_ok=True); t0 = time.time()
    if a.device != 'cpu':
        torch.set_default_device(a.device); models = [m.to(a.device) for m in models]
    for n in data.NETS:
        tag, f = files(n)[:2]; panel = torch.load(f, weights_only=False, map_location='cpu'); sel = torch.arange(0, panel['pool']['n'], a.every, device='cpu'); p = data.panel_pool(panel, sel); res = {}
        conds = {e: torch.as_tensor(m[sel.numpy()], dtype=torch.float32, device=a.device) for e, m in panel['conds'].items()}
        for i in range(0, len(p['sx']), 8):
            s = slice(i, i + 8); b = take(p, s); w = pool_worlds([m.write(b) for m in models])
            for e, m in conds.items():
                q = escape(*predictive(w, b['qx'], m[s])[:3]); k = q[0].shape[-1]; flat = lambda t: t.reshape(-1, k)
                full = crps(flat(q[0]), flat(q[1]), flat(q[2]), b['qy'].reshape(-1), chunk=a.chunk).reshape(b['qy'].shape); top = metrics(*q, b['qy'], top=512)['crps']
                for name, v in (('crps', full), ('crps512', top)):
                    res.setdefault(f'e{e}_{name}', []).append((v.double().mean(1) * b['yscale'].double()).cpu().numpy())
        res = {k: np.concatenate(v) for k, v in res.items()}; np.savez_compressed(out / f'upt__{tag}.npz', index=sel.numpy(), **res)
        print(n, len(sel), 'windows, components', k, '| all / heaviest 512:', ' '.join(f"{e} lost {res[f'e{e}_crps'].sum() / res[f'e{e}_crps512'].sum():.5f}" for e in conds), f'{time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
