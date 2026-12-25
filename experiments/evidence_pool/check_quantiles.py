"""The CRPS of TabPFN-3.5 was computed from 100 quantiles of its prediction, that of the networks in closed form. This check applies
both formulas to the same predictions of UPT on development windows and prints their difference (added after the scoring).

    python check_quantiles.py --run runs/a_full --folder dev_panels --every 50 --out results/quantiles.json
"""
import argparse, json, math
from pathlib import Path
import torch
import data
from devscore import NETS
from evaluate import load, nested_masks, predict
from joint import crps
from train import take

ap = argparse.ArgumentParser(); ap.add_argument('--run', required=True); ap.add_argument('--folder', default='dev_panels'); ap.add_argument('--every', type=int, default=50); ap.add_argument('--out', required=True); a = ap.parse_args()
model, res, p100 = [load(a.run)[0]], {}, (torch.arange(100).double() + .5) / 100


def quantiles(w, m, s):
    """The 100 quantiles of every mixture (N, C), by bisection."""
    lo = torch.full((len(w), 100), -3000.).double(); hi = -lo
    for _ in range(60):
        c = (lo + hi) / 2; F = torch.stack([(w * .5 * torch.erfc(-(c[:, j:j + 1] - m) / s / math.sqrt(2))).sum(-1) for j in range(100)], 1)
        lo, hi = torch.where(F < p100, c, lo), torch.where(F < p100, hi, c)
    return (lo + hi) / 2


with torch.no_grad():
    for n in NETS:
        d = torch.load(Path(a.folder) / f'dev_{n}.pt', weights_only=False, map_location='cpu'); p = data.panel_pool(d, torch.arange(0, d['pool']['n'], a.every)); masks = nested_masks(p['qnat'])
        for k in (0, 6):
            exact, quant = [], []
            for i in range(0, len(p['sx']), 8):
                b = take(p, slice(i, i + 8)); l, m, v = (t.reshape(-1, t.shape[-1]) for t in predict(model, b, b['qx'], masks[k][i:i + 8], torch.float64)); y = b['qy'].double().reshape(-1)
                exact.append(crps(l, m, v, y, chunk=16)); u = y[:, None] - quantiles(l.exp(), m, v.sqrt()); quant.append(2 * (u * (p100 - (u < 0).double())).mean(1))      # as in tabpfn_colab.py
            e, q = torch.cat(exact).mean().item(), torch.cat(quant).mean().item(); res[f'{n}|{k}'] = dict(windows=len(p['sx']), exact=e, quantiles=q, percent=100 * (q / e - 1)); print(n, k, res[f'{n}|{k}'], flush=True)
Path(a.out).write_text(json.dumps(res, indent=1)); print('largest difference', max(abs(r['percent']) for r in res.values()), '%')
