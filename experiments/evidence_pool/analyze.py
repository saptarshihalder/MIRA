"""All comparisons on the 2026 test windows, from the score files of evaluate.py and the stored outputs of TabPFN-3.5.

    python analyze.py --scores results/test --out results/analysis.json
Main score: CRPS of a window divided by the standard deviation of its calibration targets. Second score: log loss at the
reporting step of the instrument (TabPFN-3.5: density times step, at most one). Windows are averaged within each of the 49
groups (network and test period); t intervals over the groups; ratios are compared on the logarithmic scale. Windows on which
TabPFN-3.5 is undefined are left out of every comparison with it and of the table.
Primary (PROTOCOL.md, addendum): nine comparisons, Bonferroni, joint level 95%.
"""
import argparse, json, math, sys
from pathlib import Path
import numpy as np
import torch
from scipy import stats
import data
sys.path.append(str(data.ROOT / 'experiments' / 'lifted_cavity'))
E = (0, 3, 6)
MET = ('crps', 'bin', 'nll', 'se', 'cov')
ART = {n: (data.ROOT / 'artifacts' / ('v16_tabpfn35' if data.PANEL_SEED[n] == 16161 else 'v17_tabpfn35')) for n in data.NETS}


def files(n):
    s = data.PANEL_SEED[n]; tag = f'real_{n}_s{s}'; r = ART[n]
    return tag, r / 'panels' / f'{tag}.pt', r / n / f'cells_{tag}.npz', r / n / f'pq_{tag}.npz', r / n / f'pqk4_{tag}.npz'


def interval(m, level):
    m = np.asarray(m, float); k = len(m); t = stats.t.ppf(.5 + level / 2, k - 1); se = m.std(ddof=1) / math.sqrt(k)
    return float(m.mean()), float(m.mean() - t * se), float(m.mean() + t * se)


def paired(base, new, groups, level=.95):
    """Gain = base - new (positive: new is better)."""
    ok = np.isfinite(base) & np.isfinite(new); d, g = (base - new)[ok], groups[ok]
    m = np.array([d[g == k].mean() for k in sorted(set(g))]); a, lo, hi = interval(m, level)
    return dict(gain=a, lo=lo, hi=hi, level=level, groups=len(m), windows=int(ok.sum()), better=int((m > 0).sum()))


def ratio(new, base, groups, level=.95):
    """Ratio of the mean scores new / base (below one: new is better), geometric mean over the groups."""
    ok = np.isfinite(base) & np.isfinite(new); a, b, g = new[ok], base[ok], groups[ok]
    m = np.array([math.log(a[g == k].mean() / b[g == k].mean()) for k in sorted(set(g))]); c, lo, hi = interval(m, level)
    return dict(ratio=math.exp(c), lo=math.exp(lo), hi=math.exp(hi), level=level, groups=len(m), windows=int(ok.sum()), better=int((m < 0).sum()))


def stack(cu, ct, G1):
    """Weight of the first model per window: the grid value with the highest cross-fit score (rows are calibration rows)."""
    ok = np.isfinite(cu) & np.isfinite(ct); g = G1[:, None, None]
    s = (np.logaddexp(np.log(g) + np.where(ok, cu, 0.), np.log1p(-g) + np.where(ok, ct, 0.)) * ok).sum(-1)
    return np.where(ok.any(1), G1[s.argmax(0)], 1.)


@np.errstate(divide='ignore', invalid='ignore')                      # windows on which TabPFN-3.5 is undefined
def collect(S, names, nets):
    from pool_eval15 import G1
    M, G, N, ok = {}, [], [], []
    put = lambda *k, v: M.setdefault(k, []).append(np.asarray(v, float))
    for n in nets:
        tag, fp, fc, fq, fk = files(n); p = torch.load(fp, weights_only=False); T, Q, K = np.load(fc), np.load(fq), np.load(fk); q = p['pool']
        y, sy = q['qy'].double().numpy(), q['sy'].double().numpy(); w, ws = data.step(n, y), data.step(n, sy)
        s = np.load(S / f'{names[0]}__{tag}.npz')['yscale']; put('yscale', v=s)
        G += [f'{n}|{k.split("|")[0]}' for k in q['keys']]; N += [n] * q['n']; ok.append(np.isfinite(T['e0_nll']))
        rep = (np.abs(y[:, :, None] - sy[:, None]) < 1e-6).any(-1); put('repeated', v=rep.mean(1))
        for e in E:
            put('alive', e, v=np.asarray(p['conds'][e], float).sum(-1).mean(1)); lt = -Q[f'e{e}_nll'].astype(float); bt = np.minimum(lt + np.log(w), 0.); mt = Q[f'e{e}_mean'].astype(float)
            for m in ('nll', 'se', 'cov'):
                put('tabpfn35', e, m, v=T[f'e{e}_{m}'])
            put('tabpfn35', e, 'crps', v=T[f'e{e}_crps'] / s); put('tabpfn35', e, 'bin', v=-bt.mean(1)); put('capped', e, v=(lt + np.log(w) > 0).mean(1))
            for r, nm in (('blr_cc', 'blr'), ('em_gauss', 'em')):
                for m in ('nll', 'se', 'cov', 'crps'):
                    v = np.asarray(p['refs'][e][r][m], float); put(nm, e, m, v=v / s if m == 'crps' else v)
            for nm in names:
                z = np.load(S / f'{nm}__{tag}.npz')
                for m in MET:
                    put(nm, e, m, v=z[f'e{e}_{m}'] / s if m == 'crps' else z[f'e{e}_{m}'])
                if f'cf_e{e}_bin' not in z.files:
                    continue
                cu, ct = -z[f'cf_e{e}_bin'].astype(float), np.minimum(-K[f'cf_e{e}_nll'].astype(float) + np.log(ws), 0.)
                a = stack(cu, ct, G1); a1 = a[:, None]; c = nm + '+tabpfn35'; mix = lambda u, t: np.logaddexp(np.log(a1) + u, np.log1p(-a1) + t)
                put(c, e, 'w', v=a); put(c, e, 'bin', v=-mix(-z[f'e{e}_q_bin'].astype(float), bt).mean(1)); put(c, e, 'nll', v=-mix(-z[f'e{e}_q_nll'].astype(float), lt).mean(1))
                put(c, e, 'se', v=((a1 * z[f'e{e}_q_mean'].astype(float) + (1 - a1) * mt - y) ** 2).mean(1))
                put(c, e, 'crps_bound', v=a * z[f'e{e}_crps'] / s + (1 - a) * T[f'e{e}_crps'] / s)            # CRPS is convex in the forecast
    return {k: np.concatenate(v) for k, v in M.items()}, np.array(G), np.array(N), np.concatenate(ok)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--scores', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--names', default='upt,plain,closed'); a = ap.parse_args()
    names, nets = a.names.split(','), list(data.NETS); M, G, N, ok = collect(Path(a.scores), names, nets); up, pl = names[:2]; UT, PT = up + '+tabpfn35', pl + '+tabpfn35'
    nan = lambda v: np.where(ok, v, np.nan); fam = 1 - .05 / 9; pr, sec = {}, {}
    for e in E:
        pr[f'crps {up}/{pl}|{e}'] = ratio(M[up, e, 'crps'], M[pl, e, 'crps'], G, fam)
        pr[f'crps {up}/tabpfn35|{e}'] = ratio(nan(M[up, e, 'crps']), nan(M['tabpfn35', e, 'crps']), G, fam)
        pr[f'bin {UT}-tabpfn35|{e}'] = paired(nan(M['tabpfn35', e, 'bin']), nan(M[UT, e, 'bin']), G, fam)
    meth = sorted({k[0] for k in M if len(k) == 3}); T0 = ('tabpfn35',)
    for m in meth:
        for b in (('tabpfn35', pl, 'closed', 'blr', UT) if m in (up, UT, PT) else T0):
            for e in E:
                for x in MET[:4]:
                    if m != b and (m, e, x) in M and (b, e, x) in M:
                        u, v = nan(M[m, e, x]), nan(M[b, e, x])
                        sec[f'{x} {m}|{b}|{e}'] = ratio(u, v, G) if x in ('crps', 'se') else paired(v, u, G)
    table, per = {}, {}
    for m in meth:
        for e in E:
            for x in (*MET, 'w', 'crps_bound'):
                if (m, e, x) not in M:
                    continue
                v = M[m, e, x]; table.setdefault(f'{m}|{e}', {})[x] = float(np.mean([v[(G == k) & ok].mean() for k in sorted(set(G))]))
                for n in nets:
                    s = (N == n) & ok; per.setdefault(n, {}).setdefault(f'{m}|{e}', {})[x] = float(v[s].mean())
    pn = {}
    for n in nets:
        for m in meth:
            for e in E:
                if m != 'tabpfn35':
                    s = lambda v: np.where(ok & (N == n), v, np.nan)
                    if (m, e, 'crps') in M:
                        pn[f'crps {m}|{n}|{e}'] = ratio(s(M[m, e, 'crps']), s(M['tabpfn35', e, 'crps']), G)
                        pn[f'se {m}|{n}|{e}'] = ratio(s(M[m, e, 'se']), s(M['tabpfn35', e, 'se']), G)
                    if (m, e, 'bin') in M:
                        pn[f'bin {m}|{n}|{e}'] = paired(s(M['tabpfn35', e, 'bin']), s(M[m, e, 'bin']), G)
                if m == up:
                    s = lambda v: np.where(N == n, v, np.nan); pn[f'crps {up}/{pl}|{n}|{e}'] = ratio(s(M[up, e, 'crps']), s(M[pl, e, 'crps']), G)
    info = {k: {n: float(M[(k, e) if e is not None else (k,)][(N == n) & ok].mean()) for n in nets} for k, e in (('repeated', None),)}
    info['alive'] = {str(e): float(np.mean([M['alive', e][(G == g) & ok].mean() for g in sorted(set(G))])) for e in E}; info['capped'] = {n: float(M['capped', 0][(N == n) & ok].mean()) for n in nets}
    res = dict(windows=int(len(ok)), undefined=int((~ok).sum()), undefined_by_network={n: int((~ok & (N == n)).sum()) for n in nets}, groups=len(set(G)), info=info, primary=pr, secondary=sec, table=table, networks=per, per_network=pn)
    Path(a.out).write_text(json.dumps(res, indent=1)); print('written', a.out)
    for k, v in pr.items():
        print(k, {x: (round(y, 4) if isinstance(y, float) else y) for x, y in v.items()})


if __name__ == '__main__':
    main()
