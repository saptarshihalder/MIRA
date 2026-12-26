"""Second computation of the primary comparisons of the second test without the functions of analyze_second.py, and checks that were added after
the scoring: windows with a constant calibration target left out, one network left out at a time, all windows with equal weight, and a
permutation test that flips the sign of whole groups.

    python check_second.py --scores results/second --panels second_panels --out results/second/check.json
"""
import argparse, json, math
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from scipy import stats

ap = argparse.ArgumentParser(); ap.add_argument('--scores', default='results/second'); ap.add_argument('--panels', default='second_panels'); ap.add_argument('--out', required=True); a = ap.parse_args(); F = Path(a.scores); A = json.loads((F / 'analysis.json').read_text()); R = {}; rows = []
NET = sorted(p.stem for p in F.glob('*_f.npz') if not p.stem.startswith(('part_', 'tabpfn_')))
for n in NET:                                                                 # one record per window: network, period, constant target or not, CRPS of every system
    d = np.load(F / f'{n}.npz'); s = [str(x) for x in d['systems']]; k = [str(x) for x in d['keys']]; p = torch.load(Path(a.panels) / f'second_{n}.pt', weights_only=False)['pool']; assert [str(x) for x in p['keys']] == k
    flat = (p['sy'].double().max(1).values - p['sy'].double().min(1).values).numpy() < 1e-9; c = d['scores'][..., 0]
    rows += [(n, k[i].split('|')[0], bool(flat[i]), {(s[j], int(l)): float(c[i, q, j]) for j in range(len(s)) for q, l in enumerate(d['lost'])}) for i in range(len(k))]
    for f in (F / f'part_{n}.npz', F / f'tabpfn_{n}.npz'):                                      # averages of three networks and TabPFN-3.5: every third target, no answer to windows with a constant target
        if f.exists():
            t = np.load(f); at = {str(x): j for j, x in enumerate(t['keys'])}
            for i in range(len(k)):
                j = at.get(k[i])
                if j is not None:
                    rows[len(rows) - len(k) + i][3].update({(str(x), int(l)): float(t['scores'][j, q, v, 0]) for v, x in enumerate(t['systems']) for q, l in enumerate(t['lost']) if np.isfinite(t['scores'][j, q, v, 0])})
print(len(rows), 'windows,', sum(r[2] for r in rows), 'with a constant calibration target')
SEEDS = {'A': (('upt_s1', 'upt_s2', 'upt_s3'), ('pair_s1', 'pair_s2', 'pair_s3')), 'B': (('upt_all',), ('tabpfn',)), 'C': (('upt_never',), ('pair_s1',))}


def logs(which, lost, keep=lambda r: True, single=False):
    num, den = defaultdict(list), defaultdict(list); u, v = SEEDS[which]
    for i, r in enumerate(rows):
        if keep(r) and all((x, lost) in r[3] for x in u + v):
            g = (i,) if single else r[:2]; num[g].append(sum(r[3][x, lost] for x in u) / len(u)); den[g].append(sum(r[3][x, lost] for x in v) / len(v))
    return np.array([math.log(sum(num[g]) / sum(den[g])) for g in sorted(num)]), sorted(num)


rng = np.random.default_rng(0)
for w, l in [(w, l) for w in 'ACB' for l in (0, 3, 6, 9) if f'{w}{l}' in A['primary']]:
    x, g = logs(w, l); t = stats.ttest_1samp(x, 0); q = stats.t.ppf(1 - .05 / 11 / 2, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x)); P = A['primary'][f'{w}{l}']; r = math.exp(x.mean())
    assert abs(r - P['ratio']) < 1e-6 and abs(math.exp(x.mean() - q) - P['lo']) < 1e-6 and abs(math.exp(x.mean() + q) - P['hi']) < 1e-6 and abs(t.pvalue / P['p'] - 1) < 1e-3 and len(x) == P['groups'], (w, l, r, P)
    y, _ = logs(w, l, lambda r: not r[2]); out = [math.exp(np.mean([v for v, h in zip(x, g) if h[0] != n])) for n in NET]; z, _ = logs(w, l, single=True); net = [np.mean([v for v, h in zip(x, g) if h[0] == n]) for n in NET]
    flips = rng.choice([-1., 1.], (20000, len(x))); perm = (1 + (np.abs(flips @ x / len(x)) >= abs(x.mean()) - 1e-15).sum()) / 20001
    R[f'{w}{l}'] = dict(ratio=r, without_constant=math.exp(y.mean()), without_lo=math.exp(y.mean() - stats.t.ppf(1 - .05 / 22, len(y) - 1) * y.std(ddof=1) / math.sqrt(len(y))), without_hi=math.exp(y.mean() + stats.t.ppf(1 - .05 / 22, len(y) - 1) * y.std(ddof=1) / math.sqrt(len(y))), leave_one_out=[min(out), max(out)], networks_equal=math.exp(np.mean(net)), windows_equal=math.exp(z.mean()), windows_better=float((z < 0).mean()), permutation=perm)
    v = R[f'{w}{l}']; print(f"{w}{l}: {r:.4f} | without constant targets {v['without_constant']:.4f} [{v['without_lo']:.4f}, {v['without_hi']:.4f}] | one network left out {min(out):.4f} to {max(out):.4f} | networks equal {v['networks_equal']:.4f} | windows equal {v['windows_equal']:.4f}, better in {100 * v['windows_better']:.0f}% of the windows | permutation P {perm:.5f}")
R['windows'] = len(rows); R['constant'] = sum(r[2] for r in rows); Path(a.out).write_text(json.dumps(R, indent=1)); print(sum(k[0] in 'ABC' for k in R), 'primary results reproduced')
