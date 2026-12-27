"""Numbers and tables of the snow stations (item 12) for the paper: snow(folder, helpers of make_results.py) reads snow/analysis.json (snow.py) and snow/check.json (check_snow.py)."""
import json

SYS = (('trust', 'Matched, trusting'), ('trained', 'Matched, trained on faults'), ('detector', 'Matched, with a detector'), ('told', 'Matched, told'), ('classical', 'Regression with a detector'), ('time', 'Interpolation in time'))


def snow(R, fmt):
    f, big, table, pv = (fmt[k] for k in ('f', 'big', 'table', 'pv')); A, C = (json.loads((R / 'snow' / x).read_text()) for x in ('analysis.json', 'check.json')); Q = A['ratio']; pc = lambda x, d=0: f(100 * x, d)
    V = dict(sn_runs=big(A['runs']), sn_reports=big(Q['snow|all']['reports']), sn_false=big(Q['snow|false']['reports']), sn_groups=str(Q['snow|all']['groups']), sn_groups_false=str(Q['snow|false']['groups']))
    for part, r in Q.items():
        p = part.replace('snow|', '').replace('|', '_')
        for s, v in r['upt'].items():
            V |= {f'sn_{s}_{p}': f(v['ratio']), f'sn_{s}_{p}_pct': pc(abs(v['ratio'] - 1)), f'sn_{s}_{p}_ci': f"{pc(1 - v['hi'])} to {pc(1 - v['lo'])}", f'sn_{s}_{p}_sci': f"{pc(1 - v['strict_hi'], 1)} to {pc(1 - v['strict_lo'], 1)}"} | {f'sn_{s}_{p}_{e}': f(v[k]) for e, k in (('lo', 'lo'), ('hi', 'hi'), ('slo', 'strict_lo'), ('shi', 'strict_hi'))}
        V[f'sn_cov_{p}'] = pc(r['cover90']['upt'])
    for q, g in A['recognized'].items():
        V |= {f'sn_found_{q}_{s}': pc(g[s]['found']) for s in g} | {f'sn_alarm_{q}_{s}': pc(g[s]['alarms'], 1) for s in g}
    for k in (0, 1, 2):
        c = C['certified'][f'snow|{k}|0.05']; V |= {f'sn_cert{k}': pc(c['groups'][0], 1), f'sn_cert{k}_lo': pc(c['groups'][1], 1), f'sn_cert{k}_hi': pc(min(c['groups'][2], 1), 1), f'sn_cert{k}_0': pc(c['groups'][0]), f'sn_len{k}': f(c['length'], 1), f'sn_more{k}': pc(c['more_false'])}
    V |= dict(sn_cert_days=big(C['certified']['snow|1|0.05']['days']))
    for k, v in C.items():
        if k in 'abcd':
            V |= {f'sn_{k}_perm': pv(v['permutation']).strip('$'), f'sn_{k}_better': str(v['better']), f'sn_{k}_median': f(v['median']), f'sn_{k}_runs': f(v['runs_equal'][0]), f'sn_{k}_approved': f(v['approved'][0]), f'sn_{k}_approved_ci': f"{f(v['approved'][1])} to {f(v['approved'][2])}", f'sn_{k}_out_lo': f(min(x[0] for x in v['left_out'].values())), f'sn_{k}_out_hi': f(max(x[1] for x in v['left_out'].values()))}
    for q in ('depth', 'water'):
        for c in ('error', 'wrong'):
            v = A['repair'][q]['upt'][c + '_ratio']; V |= {f'sn_repair_{q}_{c}': f(v['ratio'], 2), f'sn_repair_{q}_{c}_ci': f"{f(v['lo'], 2)} to {f(v['hi'], 2)}"}
    ci = lambda v, s='': f"{f(v['ratio'], 2)} [{f(v[s + 'lo'], 2)}, {f(v[s + 'hi'], 2)}]"; head = lambda t: '\\multicolumn{5}{@{}l@{}}{\\emph{' + t + '}} \\\\'; cols = lambda q: [Q[f'{q}|{p}'] for p in ('false', 'two', 'healthy', 'all')]; planned = {('trust', 'false'), ('trained', 'false'), ('detector', 'all'), ('told', 'all')}; rows = []
    for q, t in (('snow', 'Snow depth and water equivalent'), ('air', 'Air temperature')):
        rows += ['\\midrule'] * bool(rows) + [head(t)] + ['Runs, groups & ' + ' & '.join(f"{r['runs']}, {r['groups']}" for r in cols(q)), 'Reports & ' + ' & '.join(f"${big(r['reports'])}$" for r in cols(q))]
        rows += [' & '.join([n, *(ci(r['upt'][s], 'strict_') + '*' if q == 'snow' and (s, p) in planned else ci(r['upt'][s]) for p, r in zip(('false', 'two', 'healthy', 'all'), cols(q)))]) for s, n in SYS]
    V['table_snow'] = table('tab:s-snow', 'Real failures in the snow stations of the western United States.', 'lllll', ' & With a & Two false & No false & All \\\\\nUPT, not told, divided by & false input & inputs & input & reports', rows, 'CRPS of UPT divided by the CRPS of the other system, on days on which the reading of the target itself is true. Geometric means over the groups of quantity, winter and state, with $95\\%$ intervals. A star marks the four planned comparisons, with $99\\%$ intervals. The interpolation in time gives no density and is compared by the mean absolute error, with the median of UPT.', 'footnotesize', sep='\\setlength{\\tabcolsep}{4pt}\n')
    rows = []; G = A['certified']; hd = lambda t: '\\multicolumn{4}{@{}l@{}}{\\emph{' + t + '}} \\\\'
    for q, qt in (('snow', 'Snow'), ('air', 'Air temperature')):
        for a, t in (('0.05', '$\\alpha=0.05$, guarantee $90\\%$'), ('0.1', '$\\alpha=0.1$, guarantee $80\\%$')):
            rows += ['\\midrule'] * bool(rows) + [hd(f'{qt}, {t}')] + [f"{n} ({G[f'{q}|{s}|any|{a}']['0']['days']}) & " + ' & '.join(f"{pc((v['lo'] + v['hi']) / 2, 1)} [{pc(v['lo'], 1)}, {pc(min(v['hi'], 1), 1)}], {f(v['length'], 2)}" for v in (G[f'{q}|{s}|any|{a}'][k] for k in '012')) for s, n in (('random', 'Days drawn at random'), ('input', 'Days with a false input'))]
    V['table_snow_cert'] = table('tab:s-snow-cert', 'Certified intervals in the snow test.', 'llll', 'False inputs that are allowed for & none & one & two', rows, 'Covered targets in percent, mean over the groups, with $95\\%$ intervals; then the length relative to the interval that allows for no false input. The number after the name is the number of days. The guarantee holds for days drawn at random. Days with a false input are given for comparison.', 'footnotesize')
    return V
