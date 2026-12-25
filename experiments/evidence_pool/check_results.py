"""Second computation of the nine primary comparisons from the raw score files, written without the functions of analyze.py, and
the tests that the journal asks for. Stops if a value of analysis.json is not reproduced.

    python check_results.py --results results --out results/check.json
For every comparison: the two-sided t test over the 49 group values (the test behind the intervals of the protocol), the
Shapiro-Wilk test of normality of these values, and two tests that do not need normality, the Wilcoxon signed-rank test and a
sign-flip test with 200,000 draws. Only the t test belongs to the protocol; the others were added after the scoring.
With the files of exact_crps.py in results/exact, the six CRPS comparisons are repeated with all components of the pool.
"""
import argparse, json, math
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy import stats
import data
from analyze import files                                                 # names of the files only

GRID = sorted({.001, .003, .01, .99, .997, .999} | {round(.02 * k, 2) for k in range(1, 50)})


def width(net, y):
    """Reporting step around one target value, in the units of the study. The targets are stored in single precision, so a reading of
    100 comes back as 99.99999 and is rounded to six digits first."""
    if net.startswith('dwd'):
        return .1
    v = float(f'{math.expm1(y):.6g}'); s = .1 if net.startswith('aurn') or 10 <= v < 100 else .01 if v < 10 else 10. ** (len(str(int(v))) - 3)
    return math.log1p(v + s / 2) - math.log1p(max(v - s / 2, -.9))


def windows(R, net):
    """One row per window with the scores that the nine comparisons need."""
    tag, panel, cells, per_query, folds = files(net); P = torch.load(panel, weights_only=False)['pool']; T, Q, K = np.load(cells), np.load(per_query), np.load(folds)
    U, V = (np.load(R / 'test' / f'{m}__{tag}.npz') for m in ('upt', 'plain')); X = np.load(R / 'exact' / f'upt__{tag}.npz') if (R / 'exact' / f'upt__{tag}.npz').exists() else None; W = np.vectorize(lambda y: width(net, y)); wq, wc = W(P['qy'].double().numpy()), W(P['sy'].double().numpy()); rows = []
    for i, key in enumerate(P['keys']):
        r = dict(network=net, group=f"{net}|{key.split('|')[0]}", defined=bool(np.isfinite(T['e0_nll'][i])))
        for e in (0, 3, 6):
            r[f'upt{e}'], r[f'plain{e}'], r[f'tab{e}'] = (float(Z[f'e{e}_crps'][i] / U['yscale'][i]) for Z in (U, V, T))
            if X is not None:
                r[f'exact{e}'], r[f'again{e}'] = (float(X[f'e{e}_{k}'][i] / U['yscale'][i]) for k in ('crps', 'crps512'))
            pt = np.minimum(np.exp(-Q[f'e{e}_nll'][i].astype(float)) * wq[i], 1.); pu = np.exp(-U[f'e{e}_q_bin'][i].astype(float))
            ct = np.minimum(np.exp(-K[f'cf_e{e}_nll'][i].astype(float)) * wc[i], 1.); cu = np.exp(-U[f'cf_e{e}_bin'][i].astype(float)); ok = np.isfinite(ct) & np.isfinite(cu)
            with np.errstate(divide='ignore', invalid='ignore'):
                g = GRID[int(np.argmax([np.log(w * cu[ok] + (1 - w) * ct[ok]).sum() for w in GRID]))] if ok.any() else 1.
                r[f'tabbin{e}'], r[f'combbin{e}'], r[f'w{e}'] = float(-np.log(pt).mean()), float(-np.log(g * pu + (1 - g) * pt).mean()), g
        rows.append(r)
    return pd.DataFrame(rows)


def tests(v, level):
    v = np.asarray(v, float); n = len(v); t = stats.ttest_1samp(v, 0.); lo, hi = stats.t.interval(level, n - 1, v.mean(), stats.sem(v)); g = np.random.default_rng(7)
    flip = np.concatenate([np.abs((g.choice([-1., 1.], (20000, n)) * v).mean(1)) for _ in range(10)])
    return dict(mean=float(v.mean()), lo=float(lo), hi=float(hi), sd=float(v.std(ddof=1)), n=n, t=float(t.statistic), p=float(t.pvalue), shapiro_p=float(stats.shapiro(v).pvalue), skew=float(stats.skew(v)),
                wilcoxon_p=float(stats.wilcoxon(v).pvalue), flip_p=float((1 + (flip >= abs(v.mean()) - 1e-15).sum()) / (1 + len(flip))))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--results', default='results'); ap.add_argument('--out', required=True); a = ap.parse_args(); R = Path(a.results)
    D = pd.concat([windows(R, n) for n in data.NETS], ignore_index=True); A = json.loads((R / 'analysis.json').read_text())['primary']; res, worst = {}, 0.; level = 1 - .05 / 9
    for e in (0, 3, 6):
        for name, sel, f in ((f'crps upt/plain|{e}', D, lambda g: math.log(g[f'upt{e}'].mean() / g[f'plain{e}'].mean())),
                             (f'crps upt/tabpfn35|{e}', D[D.defined], lambda g: math.log(g[f'upt{e}'].mean() / g[f'tab{e}'].mean())),
                             (f'bin upt+tabpfn35-tabpfn35|{e}', D[D.defined], lambda g: (g[f'tabbin{e}'] - g[f'combbin{e}']).mean())):
            v = np.array([f(g) for _, g in sel.groupby('group')]); x = tests(v, level); b = A[name]; h = math.exp if 'ratio' in b else float
            d = max(abs(h(x[k]) - b[j]) for k, j in (('mean', 'ratio' if 'ratio' in b else 'gain'), ('lo', 'lo'), ('hi', 'hi'))); worst = max(worst, d)
            res[name] = dict(value=h(x['mean']), lower=h(x['lo']), upper=h(x['hi']), windows=len(sel), better=int(((v < 0) if 'ratio' in b else (v > 0)).sum()), difference=d, **{k: x[k] for k in ('n', 'sd', 't', 'p', 'shapiro_p', 'skew', 'wilcoxon_p', 'flip_p')})
            assert (res[name]['windows'], res[name]['better'], x['n']) == (b['windows'], b['better'], b['groups']), (name, b, res[name])
    assert worst < 1e-5, worst
    if 'exact0' in D and D[[f'exact{e}' for e in (0, 3, 6)]].notna().all().all():
        for e in (0, 3, 6):
            for m, t, sel in (('plain', 'plain', D), ('tabpfn35', 'tab', D[D.defined])):
                x = tests([math.log(g[f'exact{e}'].mean() / g[f'{t}{e}'].mean()) for _, g in sel.groupby('group')], level); d = res[f'crps upt/{m}|{e}']
                res[f'exact crps upt/{m}|{e}'] = dict(value=math.exp(x['mean']), lower=math.exp(x['lo']), upper=math.exp(x['hi']), p=x['p'], change=math.exp(x['mean']) - d['value'])
            q = D[f'exact{e}'] / D[f'upt{e}'].where(D[f'upt{e}'] > 0); z = D[f'again{e}'] / D[f'upt{e}'].where(D[f'upt{e}'] > 0)
            res[f'exact windows|{e}'] = dict(largest=float((q - 1).abs().max()), mean=float((q - 1).mean()), total=float(D[f'exact{e}'].sum() / D[f'upt{e}'].sum() - 1), repeated_scoring=float((z - 1).abs().max()))
        print({k: {a: round(b, 7) for a, b in v.items()} for k, v in res.items() if k.startswith('exact')}, flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1)); print('largest difference from analysis.json', worst)
    print(pd.DataFrame({k: v for k, v in res.items() if not k.startswith('exact')}).T[['value', 'lower', 'upper', 'p', 'shapiro_p', 'wilcoxon_p', 'flip_p', 'better']].astype(float).to_string(float_format=lambda z: f'{z:.4g}'))
