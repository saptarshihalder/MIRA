"""Numbers and tables of the paper from the result files: writes tools/values.json (used by build.py).

    python tools/make_results.py [folder with analysis.json, extra.json, ablate.json, timing_*.json, lam.npz]
"""
import json, math, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; EP = HERE.parents[2] / 'experiments' / 'evidence_pool'
R = Path(sys.argv[1]) if len(sys.argv) > 1 else EP / 'results'
load = lambda n: json.loads((R / n).read_text()) if (R / n).exists() else None
A, X, B, TG, TC, CH, RP, C1, C8, PR = (load(n) for n in ('analysis.json', 'extra.json', 'ablate.json', 'timing_gpu.json', 'timing_cpu.json', 'check.json', 'repeats.json', 'complete_one.json', 'complete_any.json', 'precision.json'))
V = {}; E = (0, 3, 6)
NET = [('usgs_ny_f', 'River flow, New York'), ('usgs_wa_f', 'River flow, Washington'), ('usgs_q_f', 'River flow, Pennsylvania'), ('dwd_p_f', 'Air pressure'), ('dwd_t2m_f', 'Air temperature'), ('aurn_pm25_f', 'PM$_{2.5}$'), ('aurn_no2_f', 'NO$_2$')]
ROW = {'upt': 'UPT-G', 'plain': 'Matched transformer', 'tabpfn35': 'TabPFN-3.5', 'closed': 'Gaussian model', 'blr': 'Linear regression', 'upt+tabpfn35': 'UPT-G with TabPFN-3.5', 'plain+tabpfn35': 'Matched transformer with TabPFN-3.5'}


def f(x, d=3, sign=False):
    if x is None or not math.isfinite(x):
        return '--'
    s = f'{abs(x):.{d}f}'; neg = x < 0 and float(s) != 0
    return ('$-$' if neg else ('$+$' if sign and float(s) != 0 else '')) + s


ci = lambda v, k='ratio', d=2, sign=False: f"{f(v[k], d, sign)} [{f(v['lo'], d, sign)}, {f(v['hi'], d, sign)}]"
big = lambda n: f'{n:,}'.replace(',', '{,}')
pv = lambda p: f'${p:.3f}$' if p >= .001 else '${}\\times10^{{{}}}$'.format(*(lambda m, e: (m, int(e)))(*f'{p:.1e}'.split('e')))
span = lambda v, d=0: (f(min(v), d), f(max(v), d))                      # smallest and largest of several percentages
RIVER = ('usgs_ny_f', 'usgs_wa_f', 'usgs_q_f')


def table(label, caption, cols, head, rows, note='', size='small', pos='ht', sep=None):
    n = f"\n\n\\smallskip\n\\begin{{minipage}}{{\\linewidth}}\\footnotesize\n{note}\n\\end{{minipage}}" if note else ''
    return (f"\\begin{{table}}[{pos}]\n\\caption{{\\label{{{label}}}{caption}}}\n\\centering\\{size}\n{sep or ''}\\begin{{tabular}}{{@{{}}{cols}@{{}}}}\n\\toprule\n{head} \\\\\n\\midrule\n"
            + '\n'.join(r if r.startswith('\\') else r + ' \\\\' for r in rows) + f"\n\\bottomrule\n\\end{{tabular}}{n}\n\\end{{table}}")


# ---------------------------------------------------------------- main scores
if A:
    P, S, T, PN = A['primary'], A['secondary'], A['table'], A['per_network']
    for e in E:
        for k, n in ((f'crps upt/plain|{e}', 'plain'), (f'crps upt/tabpfn35|{e}', 'tab')):
            v = P[k]; V.update({f'r_{n}_{e}': f(v['ratio']), f'lo_{n}_{e}': f(v['lo']), f'hi_{n}_{e}': f(v['hi']), f'pct_{n}_{e}': f(abs(100 * (1 - v['ratio'])), 1), f'better_{n}_{e}': str(v['better'])})
        assert S[f'bin upt|tabpfn35|{e}']['lo'] < 0 < S[f'bin upt|tabpfn35|{e}']['hi'], 'log loss of UPT-G and TabPFN-3.5: the 95% intervals contain zero'
        v = P[f'bin upt+tabpfn35-tabpfn35|{e}']; V.update({f'g_comb_{e}': f(v['gain']), f'lo_comb_{e}': f(v['lo']), f'hi_comb_{e}': f(v['hi']), f'better_comb_{e}': str(v['better'])})
    V['bin_tab_lo'], V['bin_tab_hi'] = span([-S[f'bin upt|tabpfn35|{e}']['gain'] for e in E], 2)
    V.update(windows_all=big(A['windows']), windows=big(A['windows'] - A['undefined']), undefined=str(A['undefined']), groups=str(A['groups']))
    c = lambda m, e, x, d, s=1.: f(s * T[f'{m}|{e}'][x], d) if x in T.get(f'{m}|{e}', {}) else '--'
    rows = []
    for m, t in ROW.items():
        cr = [('$\\le$' + c(m, e, 'crps_bound', 1, 100.)) if '+' in m else c(m, e, 'crps', 1, 100.) for e in E]
        rows.append(' & '.join([t, *cr, *(c(m, e, 'bin', 2) for e in E), *(c(m, e, 'cov', 0, 100.) for e in (0, 6))]))
        if m in ('blr',):
            rows.append('\\midrule')
    V['table_main'] = table('tab:main', 'Scores in the first test.', 'lrrrrrrrr', ' & \\multicolumn{3}{c}{CRPS (\\%)} & \\multicolumn{3}{c}{Log loss (nats)} & \\multicolumn{2}{c}{Coverage (\\%)} \\\\\n\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(l){8-9}\nLost sensors & 0 & 3 & 6 & 0 & 3 & 6 & 0 & 6', rows,
        'Means over the $49$ groups of network and period. CRPS is given in percent of the standard deviation of the calibration targets, log loss at the reporting step of the instrument; lower is better for both. Coverage is the share of targets inside the central $90\\%$ interval. The last two rows are weighted averages of two predictive densities; their CRPS is given as an upper bound.', 'footnotesize', 't', '\\setlength{\\tabcolsep}{5pt}\n')
    NAME = {'crps upt/plain': 'CRPS, UPT-G divided by the matched transformer', 'crps upt/tabpfn35': 'CRPS, UPT-G divided by TabPFN-3.5', 'bin upt+tabpfn35-tabpfn35': 'Log loss, TabPFN-3.5 minus the combination of UPT-G and TabPFN-3.5'}; rows = []
    for m, t in NAME.items():
        rows += ['\\midrule'] * bool(rows) + ['\\multicolumn{7}{@{}l@{}}{\\emph{' + t + '}} \\\\']
        for e in E:
            v = P[f'{m}|{e}']; rows.append(' & '.join([str(e), f(v.get('ratio', v.get('gain'))), f"[{f(v['lo'])}, {f(v['hi'])}]", *((pv(CH[f'{m}|{e}'][q]) if CH else '--') for q in ('p', 'wilcoxon_p', 'flip_p')), str(v['better'])]))
    V['table_primary'] = table('tab:s-primary', 'The nine primary comparisons.', 'lrrrrrr', ' & & & \\multicolumn{3}{c}{$P$ value} & \\\\\n\\cmidrule(lr){4-6}\nLost sensors & Value & $99.44\\%$ interval & $t$ test & Signed rank & Sign flip & Better', rows, 'The first six values are ratios (below one: UPT-G is better). The last three are differences in nats (positive: the weighted average of UPT-G and TabPFN-3.5 is better than TabPFN-3.5 alone). All tests are two-sided, use the $49$ groups of network and period ($n=49$) and are not adjusted; the level for nine comparisons is $0.05/9=0.0056$. The $t$ test belongs to the protocol. The signed-rank test and the sign-flip test do not assume a normal distribution and were added after the scoring. The last column counts the groups in which UPT-G or the combination is better.', 'footnotesize')
    for m, lab in (('upt', 'UPT-G'), ('plain', 'the matched transformer')):
        rows = [' & '.join([t, *(ci(PN[f'crps {m}|{n}|{e}']) for e in E)]) for n, t in NET] + ['\\midrule', ' & '.join(['Mean', *(ci(S[f'crps {m}|tabpfn35|{e}']) for e in E)])]
        V[f'table_net_{m}'] = table(f'tab:s-net-{m}', f'CRPS of {lab} relative to TabPFN-3.5.', 'lrrr', 'Network & No sensor lost & Three lost & Six lost', rows, 'Ratios with $95\\%$ intervals. Values below one mean a better forecast than that of TabPFN-3.5.')
    rows = [' & '.join([t, *(ci(PN[f'crps upt/plain|{n}|{e}']) for e in E)]) for n, t in NET] + ['\\midrule', ' & '.join(['Mean', *(ci(S[f'crps upt|plain|{e}']) if f'crps upt|plain|{e}' in S else ci(P[f'crps upt/plain|{e}']) for e in E)])]
    V['table_net_ratio'] = table('tab:s-net-ratio', 'CRPS of UPT-G relative to the matched transformer.', 'lrrr', 'Network & No sensor lost & Three lost & Six lost', rows, 'Ratios with $95\\%$ intervals. Values below one mean that UPT-G is better.')
    rows = []
    for n, t in NET:
        q = A['networks'][n]; rows.append(' & '.join([t, *(f(q[f'{m}|{e}']['bin'], 2) for e in (0, 6) for m in ('tabpfn35', 'upt', 'plain', 'upt+tabpfn35')), f(q['upt+tabpfn35|0']['w'], 2)]))
    V['table_net_bin'] = table('tab:s-net-bin', 'Log loss at the reporting step.', 'lrrrrrrrrr', ' & \\multicolumn{4}{c}{No sensor lost} & \\multicolumn{4}{c}{Six lost} & \\\\\n\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\nNetwork & TabPFN & UPT-G & Matched & Comb. & TabPFN & UPT-G & Matched & Comb. & $w$', rows,
        'Means over the windows of a network, in nats. Comb.\\ is the weighted average of UPT-G and TabPFN-3.5, and $w$ is the mean weight of UPT-G in it when no sensor is lost. The values for TabPFN-3.5 use the approximation described at the start of this section.', 'footnotesize', sep='\\setlength{\\tabcolsep}{2.9pt}\n')
    rows = []
    for n, t in NET:
        q = A['networks'][n]; rows.append(' & '.join([t, *(f(math.sqrt(PN[f'se {m}|{n}|{e}']['ratio']), 2) for m in ('upt', 'plain') for e in (0, 6)), *(f(100 * q[f'{m}|{e}']['cov'], 0) for m in ('tabpfn35', 'upt', 'plain') for e in (0, 6))]))
    g = lambda m, e: f(math.sqrt(S[f'se {m}|tabpfn35|{e}']['ratio']), 2); rows += ['\\midrule', ' & '.join(['Mean', *(g(m, e) for m in ('upt', 'plain') for e in (0, 6)), *(f(100 * T[f'{m}|{e}']['cov'], 0) for m in ('tabpfn35', 'upt', 'plain') for e in (0, 6))])]
    V['table_net_rmse'] = table('tab:s-net-rmse', 'Error of the predictive mean and coverage.', 'lrrrrrrrrrr', ' & \\multicolumn{4}{c}{RMSE relative to TabPFN-3.5} & \\multicolumn{6}{c}{Coverage (\\%)} \\\\\n\\cmidrule(lr){2-5}\\cmidrule(l){6-11}\n & \\multicolumn{2}{c}{UPT-G} & \\multicolumn{2}{c}{Matched} & \\multicolumn{2}{c}{TabPFN-3.5} & \\multicolumn{2}{c}{UPT-G} & \\multicolumn{2}{c}{Matched} \\\\\nLost sensors & 0 & 6 & 0 & 6 & 0 & 6 & 0 & 6 & 0 & 6', rows,
        'The root mean squared error (RMSE) of the predictive mean is compared by geometric means over the groups. Coverage is the share of targets inside the central $90\\%$ interval.', 'footnotesize')
    rows = [' & '.join([ROW[m], *(f(T[f'{m}|{e}']['nll'], 2) for e in E)]) for m in ROW if 'nll' in T.get(f'{m}|0', {})]
    V['table_density'] = table('tab:s-density', 'Log loss of the density.', 'lrrr', 'Lost sensors & 0 & 3 & 6', rows, 'Mean negative log density at the target in physical units (nats). Narrow peaks on repeated values dominate this score, and it should not be used to rank the methods.')
    rep = A['info']['repeated']; V.update({f'rep_{n}': f(rep[n], 2) for n in rep}); V['cap_rivers'] = f(100 * np.mean([A['info']['capped'][n] for n in ('usgs_ny_f', 'usgs_wa_f', 'usgs_q_f')]), 0)
    for e in E:
        for m in ('upt', 'plain', 'tabpfn35', 'closed', 'blr'):
            V[f'crps_{m}_{e}'] = f(100 * T[f'{m}|{e}']['crps'], 1); V[f'cov_{m}_{e}'] = f(100 * T[f'{m}|{e}']['cov'], 0)
        for m in ('closed', 'blr'):
            k = f'crps upt|{m}|{e}'
            if k in S:
                V[f'pct_{m}_{e}'] = f(100 * (1 - S[k]['ratio']), 0)
        for n, _ in NET:
            V[f'r_{n}_{e}'] = f(PN[f'crps upt|{n}|{e}']['ratio'], 2)

    other = [n for n, _ in NET if n not in RIVER]; pc = lambda m, n, e: 100 * (PN[f'crps {m}|{n}|{e}']['ratio'] - 1)
    V['tab_others_lo'], V['tab_others_hi'] = span([-pc('upt', n, 0) for n in other]); V['tab_rivers_lo'], V['tab_rivers_hi'] = span([pc('upt', n, 0) for n in RIVER])
    V['pl_rivers_lo'], V['pl_rivers_hi'] = span([pc('upt/plain', n, e) for n in RIVER for e in E]); q = [pc('upt/plain', n, e) for n in other for e in E]; V['pl_others_below'], V['pl_others_above'] = f(-min(q), 0), f(max(q), 0); assert min(q) < 0 < max(q)
    assert max(P[f'crps upt/plain|{e}']['ratio'] for e in E) < 1.055 and all(CH[f'crps upt/plain|{e}']['p'] < 1e-6 and CH[f'bin upt+tabpfn35-tabpfn35|{e}']['p'] < 1e-10 and P[f'bin upt+tabpfn35-tabpfn35|{e}']['better'] == 49 for e in E), 'P values and groups named in the text'
    V.update({f'g_combplain_{e}': f(S[f'bin plain+tabpfn35|tabpfn35|{e}']['gain']) for e in E}); q = [100 * (1 - S[f'crps upt|{m}|{e}']['ratio']) for m in ('closed', 'blr') for e in E]; V['classic_lo'], V['classic_hi'] = span(q)
    q = [100 * T[f'upt|{e}']['cov'] for e in E]; V['cov_lo'], V['cov_hi'] = span(q)
    if CH:
        for e in E:
            for k, n in ((f'crps upt/plain|{e}', 'plain'), (f'crps upt/tabpfn35|{e}', 'tab'), (f'bin upt+tabpfn35-tabpfn35|{e}', 'comb')):
                V[f'p_{n}_{e}'] = f"{CH[k]['p']:.2f}" if CH[k]['p'] >= .01 else pv(CH[k]['p']).strip('$')      # for use inside math
        if 'exact windows|0' in CH:
            V['exact_ratio'] = f(max(abs(v['change']) for k, v in CH.items() if k.startswith('exact crps')), 4); V['exact_total'] = f(100 * max(abs(CH[f'exact windows|{e}']['total']) for e in E), 2); V['exact_window'] = f(100 * max(CH[f'exact windows|{e}']['largest'] for e in E), 1)
if RP:
    q = [100 * RP[n]['share'] for n in RIVER]; V['old_rivers_lo'], V['old_rivers_hi'] = span(q); q = [100 * RP[n]['share'] for n, _ in NET if n not in RIVER]; V['old_others_lo'], V['old_others_hi'] = span(q)
    assert all(q * a / (q * a + (1 - q) * b) > .9 for n in RIVER for e in E for q, a, b in [(RP[n]['share'], RP[n][f'repeated|{e}']['difference'], RP[n][f'new|{e}']['difference'])]), 'share of repeated values in the difference on rivers'
    V['old_gain_lo'], V['old_gain_hi'] = span([RP[n]['repeated|0']['difference'] for n in RIVER], 2); V['new_gain_lo'], V['new_gain_hi'] = span([RP[n]['new|0']['difference'] for n in RIVER], 2)
    rows = [' & '.join([t, f(100 * RP[n]['share'], 0), *(f"{f(v['difference'], 2)}$\\,\\pm\\,${f((v['hi'] - v['lo']) / 2, 2)}" for e in (0, 6) for v in (RP[n][f'repeated|{e}'], RP[n][f'new|{e}']))]) for n, t in NET]
    V['table_repeats'] = table('tab:s-repeats', 'Log loss of UPT-G minus that of the matched transformer, for repeated and new target values.', 'lrrrrr', ' & & \\multicolumn{2}{c}{No sensor lost} & \\multicolumn{2}{c}{Six lost} \\\\\n\\cmidrule(lr){3-4}\\cmidrule(l){5-6}\nNetwork & Share (\\%) & Repeated & New & Repeated & New', rows,
        'Log loss at the reporting step in nats. The number after $\\pm$ is half the width of the $95\\%$ interval over the groups of the network; positive values mean that the matched transformer is better. A target value is repeated if it occurs among the $48$ calibration targets of its window. The first column gives the share of the repeated ones among all queries.', 'footnotesize')

# ---------------------------------------------------------------- unseen failures on the development windows: the tie without UPT-G's own answers, and UPT-G without the likelihood of the readings
for Q, t, words in ((C1, 'one', 'at most one lost sensor'), (C8, 'any', 'up to eight lost sensors')):
    if Q:
        has = 'nolik/plain|0' in Q; c = lambda m, k: ci(Q[f'{m}/plain|{k}']['crps'], d=3) if f'{m}/plain|{k}' in Q else '--'
        V[f'table_dev_{t}'] = table(f'tab:s-dev-{t}', f'CRPS relative to the matched transformer on the development windows, for networks trained with {words}.', 'rrrr', 'Lost sensors & UPT-G & UPT-G without likelihood & Completed matched transformer', [' & '.join([str(k), *(c(m, k) for m in ('upt', 'nolik', 'completed'))]) for k in Q['lost']],
            f"Every second development window (${big(Q['windows'])}$ windows, ${Q['groups']}$ groups); ratios with $95\\%$ intervals. Values below one are better than the direct answers of the matched transformer. The third column belongs to a network trained without the likelihood of the readings. The last column gives the answers of the matched transformer to complete readings, averaged over ${Q['samples']}$ samples of the lost readings from the density of UPT-G.", 'footnotesize')
        for k in Q['lost']:
            for m in ('upt', 'completed') + (('nolik',) if has else ()):
                x = Q[f'{m}/plain|{k}']; V.update({f'dev_{t}_{m}_{k}': f(x['crps']['ratio'], 2), f'dev_{t}_{m}_pct_{k}': f(abs(100 * (1 - x['crps']['ratio'])), 0), f'dev_{t}_{m}_bin_{k}': f(x['bin']['gain'], 2)})
            if has:
                x = Q[f'nolik/upt|{k}']; V.update({f'nolikp{s}_{t}_{k}': f(100 * (x['crps'][q] - 1), 0) for s, q in (('', 'ratio'), ('lo', 'lo'), ('hi', 'hi'))}); V.update({f'nolik_{t}_{k}': f(100 * (x['crps']['ratio'] - 1), 1, True), f'noliklo_{t}_{k}': f(100 * (x['crps']['lo'] - 1), 1, True), f'nolikhi_{t}_{k}': f(100 * (x['crps']['hi'] - 1), 1, True), f'nolikbin_{t}_{k}': f(x['bin']['gain'], 3, True), f'nolikbinlo_{t}_{k}': f(x['bin']['lo'], 3, True), f'nolikbinhi_{t}_{k}': f(x['bin']['hi'], 3, True)})

if C1 and C8 and 'nolik/plain|0' in C1 and 'nolik/plain|0' in C8:
    r = lambda Q, m, k: Q[f'{m}|{k}']['crps']; K = C1['lost']
    V.update(nolikp_any_max=f(100 * max(r(C8, 'nolik/upt', k)['ratio'] - 1 for k in K), 1), complete_any_max=f(100 * max(r(C8, 'completed/plain', k)['ratio'] - 1 for k in K), 1), **{f'complete_upt_{k}': f(100 * (r(C1, 'completed/upt', k)['ratio'] - 1), 1) for k in K})
    # statements in the text that carry no number of their own
    assert all(abs(r(C1, 'nolik/upt', k)['ratio'] - 1) < .006 for k in (0, 1)) and all(r(C1, 'nolik/upt', k + 1)['ratio'] > r(C1, 'nolik/upt', k)['ratio'] for k in K[1:-1]), 'without the likelihood UPT-G falls behind with every further loss'
    assert all(r(C1, 'nolik/plain', k)['lo'] > 1 for k in K if k >= 3) and all(r(C1, 'nolik/plain', k)['lo'] < 1 for k in (0, 1, 2)), 'without the likelihood UPT-G is worse than the matched transformer from three lost sensors on'

# ---------------------------------------------------------------- the runs with at most one lost sensor, repeated with other seeds and with longer training
S2, S3, SM, SL = (load(f'complete_{n}.json') for n in ('s2', 's3', 'mean', 'long'))
if C1 and S2 and S3 and SM and SL:
    K = C1['lost']; pm = lambda Q, m, k: (lambda v: f"{f(v['ratio'])}$\\,\\pm\\,${f((v['hi'] - v['lo']) / 2)}")(Q[f'{m}|{k}']['crps']) if f'{m}|{k}' in Q else '--'; rows = []
    for m, t in (('upt/plain', 'UPT-G divided by the matched transformer'), ('nolik/upt', 'UPT-G without the likelihood of the readings divided by UPT-G')):
        rows += ['\\midrule'] * bool(rows) + ['\\multicolumn{6}{@{}l@{}}{\\emph{' + t + '}} \\\\'] + [' & '.join([str(k), *(pm(Q, m, k) for Q in (C1, S2, S3, SM, SL))]) for k in K]
    V['table_seeds'] = table('tab:s-seeds', 'The runs with at most one lost sensor, repeated.', 'rrrrrr', 'Lost & Seed 1 & Seed 2 & Seed 3 & Average & $10{,}000$ steps', rows, 'CRPS ratios on every second development window. The number after $\\pm$ is half the width of the $95\\%$ interval over the $92$ groups. Average is the average of the three networks of each kind. The last column belongs to networks with seed 1 that were trained for $10{,}000$ instead of $3{,}000$ steps.', 'footnotesize')
    for k in K:
        q = [100 * (1 - Q[f'upt/plain|{k}']['crps']['ratio']) for Q in (C1, S2, S3)]; V[f'seeds_lo_{k}'], V[f'seeds_hi_{k}'] = span(q); V[f'seeds_mean_{k}'], V[f'seeds_long_{k}'] = (f(100 * (1 - Q[f'upt/plain|{k}']['crps']['ratio']), 0) for Q in (SM, SL))
        q = [100 * (Q[f'nolik/upt|{k}']['crps']['ratio'] - 1) for Q in (C1, S2, S3)]; V[f'seedsnl_lo_{k}'], V[f'seedsnl_hi_{k}'] = span(q); V[f'seedsnl_mean_{k}'] = f(100 * (SM[f'nolik/upt|{k}']['crps']['ratio'] - 1), 0)

# ---------------------------------------------------------------- further analyses
if X:
    C = X['curve']; rows = []
    for k in range(11):
        rows.append(' & '.join([str(k), *(f(100 * C[f'{m}|crps'][k], 1) for m in ('joint_one', 'plain_one', 'joint_any', 'plain_any')), *(f(C[f'{m}|bin'][k], 2) for m in ('joint_one', 'plain_one', 'joint_any', 'plain_any'))]))
    V['table_curve'] = table('tab:s-curve', 'Zero to ten lost sensors.', 'rrrrrrrrr', ' & \\multicolumn{4}{c}{CRPS (\\%)} & \\multicolumn{4}{c}{Log loss (nats)} \\\\\n\\cmidrule(lr){2-5}\\cmidrule(l){6-9}\n & \\multicolumn{2}{c}{At most one} & \\multicolumn{2}{c}{Up to eight} & \\multicolumn{2}{c}{At most one} & \\multicolumn{2}{c}{Up to eight} \\\\\nLost & UPT-G & Matched & UPT-G & Matched & UPT-G & Matched & UPT-G & Matched', rows,
        'Single networks with the same training budget of $3{,}000$ steps. ``At most one\'\' and ``up to eight\'\' refer to the number of sensors removed during training.', 'footnotesize')
    rows = [' & '.join([str(k), *(q for t in ('one', 'any') for q in (ci(C[f'joint_{t}/plain_{t}|crps'][k], d=3), ci(C[f'joint_{t}/plain_{t}|bin'][k], 'gain', 3, True)))]) for k in range(11)]
    V['table_unseen'] = table('tab:s-unseen', 'UPT-G against the matched transformer with zero to ten lost sensors.', 'rrrrr', ' & \\multicolumn{2}{c}{Trained with at most one lost} & \\multicolumn{2}{c}{Trained with up to eight lost} \\\\\n\\cmidrule(lr){2-3}\\cmidrule(l){4-5}\nLost & CRPS ratio & Log loss (nats) & CRPS ratio & Log loss (nats)', rows, 'CRPS of UPT-G divided by that of the matched transformer, and log loss of the matched transformer minus that of UPT-G, with $95\\%$ intervals over the $49$ groups. UPT-G is better where the ratio is below one and the difference is positive.', 'footnotesize')
    rows = [' & '.join([str(k), *(ci(C[f'{m}_one/{m}_any|{x}'][k], *q) for m in ('joint', 'plain') for x, q in (('crps', ('ratio', 3)),))]) for k in range(11)]
    V['table_few'] = table('tab:s-few-many', 'CRPS after training with at most one lost sensor, relative to training with up to eight.', 'rrr', 'Lost & UPT-G & Matched transformer', rows, 'Test windows, ratios with $95\\%$ intervals over the $49$ groups. Values above one are the price of training with single failures only.', 'footnotesize', sep='\\setlength{\\tabcolsep}{22pt}\n')
    for k in range(11):
        v, w = C['joint_one/plain_one|bin'][k], C['joint_any/plain_any|bin'][k]; V.update({f'oneb_{k}': f(v['gain'], 2), f'onebetter_{k}': str(v['better']), f'anyb_{k}': f(w['gain'], 2), f'anylo_{k}': f(w['lo'], 2), f'anyhi_{k}': f(w['hi'], 2)})
        v = C['joint_one/plain_one|crps'][k]; V.update({f'one_pct_{k}': f(abs(100 * (1 - v['ratio'])), 0), f'one_r_{k}': f(v['ratio']), f'one_lo_{k}': f(v['lo']), f'one_hi_{k}': f(v['hi']), f'one_pctlo_{k}': f(100 * (1 - v['lo']), 0), f'one_pcthi_{k}': f(100 * (1 - v['hi']), 0)})
        for m in ('joint', 'plain'):
            v = C[f'{m}_one/{m}_any|crps'][k]; V.update({f'gap_{m}_{k}': f(100 * (v['ratio'] - 1), 1, True), f'gapr_{m}_{k}': f(100 * (v['ratio'] - 1), 0), f'gaplo_{m}_{k}': f(100 * (v['lo'] - 1), 1, True), f'gaphi_{m}_{k}': f(100 * (v['hi'] - 1), 1, True)})
        v = C['growth|bin'][k]; V.update({f'growth_{k}': f(v['gain'], 2), f'growthlo_{k}': f(v['lo'], 2), f'growthhi_{k}': f(v['hi'], 2)})
    if 'atlas' in X:
        a = X['atlas']; V.update(atlas_windows=str(a['windows']), atlas_rho=f(a['rank_all'][0], 2), atlas_rho_lo=f(a['rank_all'][1], 2), atlas_rho_hi=f(a['rank_all'][2], 2),
                                 **{f'atlas_{n}': f(a[n][0], 2) for n in ('worst_tenth_3', 'mildest_tenth_3', 'mean_3', 'oracle_worst_3', 'worst_single', 'mean_single')}, **{f'atlas3_{n}': f(a[n][0], 3) for n in ('worst_single', 'mean_single')}, **{f'atlas_rho_{k}': f(v[0], 2) for k, v in a['rank_by_lost'].items()}, **{f'atlas_{q}_{k}': f(v[0], 2) for q in ('trial', 'half') for k, v in a.get(f'{q}_by_lost', {}).items()})
        V['table_atlas'] = table('tab:s-atlas', 'Forecast and realized cost of failures.', 'lrrrrrrrr', 'Lost sensors & ' + ' & '.join(str(k) for k in (1, 2, 3, 4, 6, 8, 10, 11)), ['Forecast cost (nats) & ' + ' & '.join(f(a['mean_by_lost'][str(k)][0], 2) for k in (1, 2, 3, 4, 6, 8, 10, 11)), 'Realized cost (nats) & ' + ' & '.join(f(a['mean_by_lost'][str(k)][1], 2) for k in (1, 2, 3, 4, 6, 8, 10, 11)), *(f'{t} & ' + ' & '.join(f(a[q][str(k)][0], 2) if str(k) in a.get(q, {}) else '--' for k in (1, 2, 3, 4, 6, 8, 10, 11)) for q, t in (('rank_by_lost', 'Rank correlation, forecast and all queries'), ('half_by_lost', 'Rank correlation, forecast and half of the queries'), ('trial_by_lost', 'Rank correlation, two halves of the queries')))],
            'Means over the groups of network and period. The rank correlations compare the costs of all patterns of a window that lose the same number of sensors, and are averaged over windows. In the last two rows the realized costs are averages over $24$ of the $48$ queries.', 'footnotesize', sep='\\setlength{\\tabcolsep}{4.5pt}\n')
        assert all(a['trial_by_lost'][k][0] > a['half_by_lost'][k][0] for k in a['half_by_lost']) and all(1.7 < u / v < 2.3 for u, v in a['bins'][3:]), 'a trial ranks better than the forecast throughout; the forecasts are about twice too high'; q = {k: u / v for k, (u, v) in a['mean_by_lost'].items()}; assert 2.8 < q['3'] < 3.2 and 1.45 < q['8'] < 1.6 and abs(q['11'] - 1) < .03, 'ratios of forecast and realized cost named in the supplement'
    v = [C['joint_one/plain_one|crps'][k] for k in range(7)]; V['one_low06'], V['one_high06'] = span([q['ratio'] for q in v], 3); assert all(q['lo'] < 1 < q['hi'] for q in v), 'equally accurate up to six lost sensors'
    assert all(C['joint_one/plain_one|bin'][k]['better'] == 49 for k in (8, 9, 10)), 'better in all groups'
    for k in ('3e-4', '3e-3'):
        if f'floor{k}' in X:
            v = X[f'floor{k}']; t = k.replace('-', 'm'); V.update({f'floor{t}_crps_{e}': f(100 * (v[f'crps|{e}']['ratio'] - 1), 2, True) for e in (0, 6)}); V.update({f'floor{t}_{x}_{e}': f(-v[f'{x}|{e}']['gain'], 3, True) for x in ('bin', 'nll') for e in (0, 6)})

# ---------------------------------------------------------------- ablation, time, constant of the inequality without a hidden state
AB = [('a_full', 'UPT-G'), ('a_lam0', 'No likelihood of the readings in the loss'), ('a_global', 'Two global worlds only'), ('a_vote', 'One vote per sensor'), ('a_plain', 'Matched transformer')]
if B:
    V.update(av0=f(100 * (B['a_vote']['0']['full']['ratio'] - 1), 0), ag0=f(100 * (B['a_global']['0']['full']['ratio'] - 1), 0)); assert all(abs(B['a_lam0'][str(e)]['full']['ratio'] - 1) < .01 for e in E), 'the likelihood of the readings changes the CRPS by less than one percent'
    rows = [' & '.join([t, big(B['weights'][r]), *((ci(B[r][str(e)]['full'], d=3) if r != 'a_full' else '1') for e in (0, 6))]) for r, t in AB if r in B]
    V['table_ablation'] = table('tab:ablation', 'Parts of UPT-G.', 'lrrr', ' & & \\multicolumn{2}{c}{CRPS relative to UPT-G} \\\\\n\\cmidrule(l){3-4}\nVariant & Weights & No sensor lost & Six lost', rows, f"Development windows of four networks between April and early September 2026 (${big(B['windows'])}$ windows, ${B['groups']}$ groups), one network per variant, $3{{,}}000$ training steps. Ratios with $95\\%$ intervals; values above one mean that the variant is worse.", 'footnotesize', 't')
    for r, _ in AB[1:]:
        if r in B:
            V.update({f'{r}_{e}': f(100 * (B[r][str(e)]['full']['ratio'] - 1), 1, True) for e in E})
if TG and TC:
    ms = lambda t, k: (f(1000 * t[k], 0) if t[k] >= .01 else f(1000 * t[k], 1)) if k in t else '--'
    rows = [' & '.join([t, *(ms(q, k) if k else '--' for q in (TG, TC) for k in ks)]) for t, ks in (('Closed-form model of the window', ('closed_form', 'closed_form')), ('Writing the density', ('write', None)), ('$48$ queries, one failure pattern', ('queries48', 'plain_queries48')), ('One query, all $2{,}048$ failure patterns', ('patterns2048', 'plain_patterns2048')))]
    V['table_time'] = table('tab:s-time', 'Computing time for one window.', 'lrrrr', ' & \\multicolumn{2}{c}{L4 graphics processor} & \\multicolumn{2}{c}{Server processor} \\\\\n\\cmidrule(lr){2-3}\\cmidrule(l){4-5}\nStep & UPT-G & Matched & UPT-G & Matched', rows, 'Milliseconds, medians over repeated runs, for the average of three networks. The server processor is an Intel Xeon with $2.1$~GHz, of which four threads were used. The matched transformer reads the calibration table and the queries together, so it has no separate step for writing.')
for t, n in ((TG, 'gpu'), (TC, 'cpu')):
    if t:
        V.update({f't_{n}_{k}': f(v, 1) if k.startswith('job') else (f(1000 * v, 0) if v >= .01 else f(1000 * v, 1)) for k, v in t.items() if isinstance(v, float)}); V[f't_{n}_window'] = f(1000 * sum(t[k] for k in ('closed_form', 'write', 'queries48')), 0); V[f't_{n}_plain_window'] = f(1000 * (t['closed_form'] + t['plain_queries48']), 0)
if (R / 'lam.npz').exists():
    z = np.load(R / 'lam.npz'); lo, me = (np.concatenate([z[k] for k in z.files if k.endswith(s)]) for s in ('|min', '|mean')); q = np.median(lo)
    V.update(lam_min=f'{q:.4f}' if q < .001 else f'{q:.3f}', lam_mean=f(float(np.median(me)), 3), lam_inv=big(int(round(1 / q, -1))))

# ---------------------------------------------------------------- experiments with a known law
th = EP / 'results' / 'theory'; D = [json.loads(l) for l in open(th / 'patterns.jsonl')]; last = {}
for d in D:
    k = (d['model'], d['train'], d['seed'])
    if k not in last or d['step'] > last[k]['step']:
        last[k] = d
fin = lambda m, t: [d for (a, b, s), d in sorted(last.items()) if (a, b) == (m, t) and d['step'] == 6000]
rng = lambda v, d: f'{min(v):.{d}f} to {max(v):.{d}f}' if f'{min(v):.{d}f}' != f'{max(v):.{d}f}' else f'{max(v):.{d}f}'
assert all(d['theorem3']['J'] <= d['theorem3']['bound'] <= 9 * d['theorem3']['J'] for d in D if d['theorem3']); q = [d['theorem3']['bound'] / d['theorem3']['J'] for d in D if d['model'] == 'joint' and d['train'] == 'one+']; V['pat_ratio'] = f(math.ceil(10 * max(q)) / 10, 1)
V['pat_joint_max'] = f"{max(max(d['excess']) for d in fin('joint', 'one+')):.4f}"
n = fin('joint', 'one'); V['pat_nolik_seen'] = f"{max(np.mean([e for e, a in zip(d['excess'], d['alive']) if a >= 7]) for d in n):.3f}"; V['pat_nolik_max'] = rng([max(d['excess']) for d in n], 2); V['pat_nolik_J'] = rng([d['theorem3']['J'] for d in n], 2); V['pat_nolik_D'] = rng([100 * d['theorem3']['D'] / d['theorem3']['bound'] for d in n], 0)
V['pat_plain_seen'] = f"{max(np.mean([e for e, a in zip(d['excess'], d['alive']) if a >= 7]) for d in fin('plain', 'one')):.3f}"
V['pat_plain4'] = rng([np.mean([e for e, a in zip(d['excess'], d['alive']) if a == 4]) for d in fin('plain', 'one')], 2)
V['pat_plain_all'] = rng([np.mean([e for e, a in zip(d['excess'], d['alive']) if a == 4]) for d in fin('plain', 'all')], 3) if fin('plain', 'all') else '--'
N = [json.loads(l) for l in open(th / 'floor_nets.jsonl')]; X0 = [json.loads(l) for l in open(th / 'floor_exact.jsonl')]
one, two = ([d for d in N if (d['kind'] == 'sensor') == k and d['d'] == 1.] for k in (True, False)); sci = lambda v: f"${v / 10 ** math.floor(math.log10(v)):.0f}\\times10^{{{math.floor(math.log10(v))}}}$"
V.update(floor_pmin=big(min(d['params'] for d in one)), floor_pmax=big(max(d['params'] for d in one)), floor_best=f(min(d['total'] for d in one)), lifted_best=sci(max(1e-9, min(d['total'] for d in two))))
V['floor_exact'] = f(next(d for d in X0 if d['d'] == 1.)['floor_exact']); print('floor', {k: v for k, v in V.items() if k.startswith('floor_') or 'lifted' in k})
from second_test import values
V.update(values(R, dict(f=f, pv=pv, big=big, table=table, NET=NET, span=span)))
from third_test import values3
V.update(values3(R, dict(f=f, pv=pv, big=big, table=table, span=span), R.parents[2] / 'data_snapshots' / 'third'))
from third_more import more3
M = more3(R, dict(f=f, pv=pv, big=big, table=table, span=span)); assert not set(M) & set(V), sorted(set(M) & set(V)); V.update(M)
from third_operation import operation, added, theory
from snow_test import snow
for part in (operation, added, theory, snow):
    M = part(R, dict(f=f, pv=pv, big=big, table=table, span=span)); assert not set(M) & set(V), sorted(set(M) & set(V)); V.update(M)
from fourth_test import fourth, extend
M = fourth(R, dict(f=f, pv=pv, big=big, table=table, span=span)); assert not set(M) & set(V), sorted(set(M) & set(V)); V.update(M); V['table_both'] = extend(V['table_both'], V)
(HERE / 'values.json').write_text(json.dumps(V, indent=1, ensure_ascii=False), encoding='utf-8'); print(len(V), 'values;', {k: v for k, v in V.items() if k.startswith('pat')})
