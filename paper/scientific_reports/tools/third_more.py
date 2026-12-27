"""Further numbers and tables of the third test: more3(folder, helpers of make_results.py) reads the analyses that were planned while and after the scoring ran and before its results were
read: silent faults of kinds that no network has seen (unseen.py), named sensors (diagnose.py), remembered readings (memory.py), the calibration first (later_third.py), the settings of the
silent mode (settings.py) and the computing times (timing_third.py). Files that are missing are skipped."""
import json

import numpy as np

LOST, FAULTS, MANY = (0, 3, 6, 9), (0, 1, 2, 3), (1, 3, 5)
SIX = {'delay': 'Readings arrive late', 'exchange': 'Exchanged sensors', 'gain': 'Wrong gain', 'growth': 'Accelerating shift', 'common': 'Common shift', 'code': 'Error code'}
RIVAL = [('pair_trust', 'Matched, trusting'), ('pair_trained', 'Matched, trained on faults'), ('pair_detector', 'Matched, with a detector'), ('pair_gauss', 'Matched, Gaussian weights'), ('pair_upt', 'Matched, weights of UPT'), ('pair_told', 'Matched, told'), ('upt_alone', 'UPT, without memory'),
         ('upt_trust', 'UPT, trusting'), ('upt_told', 'UPT, told')]
SHORT = {'ca_flow': 'River flow, Canada', 'gb_level': 'River level, England', 'de_level': 'Waterway level, Germany', 'us_tide': 'Sea level, USA', 'gb_wind': 'Output of wind farms, Great Britain', 'at_humid': 'Relative humidity, Austria', 'us_speed': 'Speed of road traffic, New York', 'in_pm25': 'PM$_{2.5}$, India',
         'us_ozone': 'Ozone, North America', 'se_wind': 'Wind speed, Sweden', 'us_dew': 'Dew point, US Midwest', 'us_wave': 'Wave height, USA'}


def more3(R, fmt):
    f, big, table, span = (fmt[k] for k in ('f', 'big', 'table', 'span')); V = {}; load = lambda *p: json.loads(R.joinpath(*p).read_text()) if R.joinpath(*p).exists() else None; pc = lambda v: 100 * (v['ratio'] - 1); head = lambda n, t: '\\multicolumn{' + str(n) + '}{@{}l@{}}{\\emph{' + t + '}} \\\\'
    ci = lambda v, d=2: f"{f(v['ratio'], d)} [{f(v['lo'], d)}, {f(v['hi'], d)}]"; cut = lambda v, d=0: f"{f(100 * (1 - v['hi']), d)} to {f(100 * (1 - v['lo']), d)}"; share = lambda v, d=1: f"{f(100 * v['mean'], d)} [{f(100 * max(v['lo'], 0), d)}, {f(100 * min(v['hi'], 1), d)}]"

    def three(name, v, d=0):                                                                      # the ratio, its distance from one in percent, and the interval of the reduction in percent
        V.update({name: f(v['ratio'], 3), f'{name}_pct': f(abs(pc(v)), d), f'{name}_ci': cut(v, d), f'{name}_lo': f(v['lo'], 3), f'{name}_hi': f(v['hi'], 3)})
        if 'networks' in v and isinstance(v['networks'], dict):
            u = v['networks']; V.update({f'{name}_npct': f(abs(pc(u)), d), f'{name}_nci': cut(u, d), f'{name}_nbetter': str(u['better']), f'{name}_nr': f(u['ratio'], 3), f'{name}_nlo': f(u['lo'], 3), f'{name}_nhi': f(u['hi'], 3)})
    # ---------------------------------------------------------------- single networks and kinds of faults of the third test
    A = load('third', 'analysis.json')
    if A:
        V |= {f'e3_{k}_{n}': f(x, 3) for k, u in A['networks'].items() for n, x in u['each'].items()} | {f'e3pct_{k}_{n}': f(abs(100 * (x - 1)), 0) for k, u in A['networks'].items() for n, x in u['each'].items()}
        for s in ('upt', 'upt_alone', 'pair_trained', 'pair_detector', 'pair_trust'):
            v = [pc(k[s]) for k in A['kinds'].values()]; V[f'k3_{s}_lo'], V[f'k3_{s}_hi'] = span(v, 1 if s == 'upt' else 0); V |= {f'k3_{s}_{n}': f(pc(k[s]), 1 if s == 'upt' else 0) for n, k in A['kinds'].items()}
        S, T = A['secondary'], A['table']
        for s in ('pair_trust', 'pair_trained', 'pair_detector', 'pair_told'):
            for tag in ('silent', 'with'):
                for k in FAULTS[1:]:
                    q = S.get(f'{tag}|upt/{s}|{k}')
                    if q:
                        three(f'x3_{tag}_{s}_{k}', q)
        for s in ('upt', 'writer', 'pair', 'single', 'gauss'):
            V |= {f'a3_{s}_{k}': f(T[f'announced|{s}|{k}']['ratio'], 3) for k in LOST} | {f'a3pct_{s}_{k}': f(abs(pc(T[f'announced|{s}|{k}'])), 1) for k in LOST}
        for s in ('pair_trust', 'pair_trained', 'pair_detector', 'pair_told', 'pair_gauss', 'pair_upt', 'upt', 'upt_told', 'upt_trust'):
            V |= {f'w3pct_{s}_{k}': f(abs(pc(T[f'silent|{s}|{k}'])), 1) for k in FAULTS}
        for s in ('pair_gauss', 'pair_upt', 'upt_alone', 'pair_detector'):
            V[f's3_{s}_lo'], V[f's3_{s}_hi'] = span([100 * abs(S[f'silent|upt/{s}|{k}']['ratio'] - 1) for k in FAULTS], 1)
            for k in FAULTS:
                three(f'v3_{s}_{k}', S[f'silent|upt/{s}|{k}'], 1)
    # ---------------------------------------------------------------- kinds of faults that no network has seen
    A = load('third_unseen', 'analysis.json')
    if A:
        V |= dict(u3_windows=big(A['windows']), u3_groups=str(A['groups']), u3_nets=str(len(A['per_network'])))
        for s, _ in RIVAL:
            for k in MANY:
                three(f'u3_{s}_{k}', A['ratio'][f'all|{s}|{k}']); three(f'u3w_{s}_{k}', A['ratio'][f'with|{s}|{k}']); V |= {f'u3k_{s}_{k}_{n}': f(abs(pc(v)), 0) for n, v in A['kinds'][f'{s}|{k}'].items()}
        rows = [head(7, 'All reports')] + [' & '.join([n, *(ci(A['ratio'][f'all|{s}|{k}']) for k in MANY), *(f"{f(A['ratio'][f'all|{s}|{k}']['networks']['ratio'], 2)} ({A['ratio'][f'all|{s}|{k}']['networks']['better']})" for k in MANY)]) for s, n in RIVAL]
        rows += ['\\midrule', head(7, 'Reports with a false reading')] + [' & '.join([n, *(ci(A['ratio'][f'with|{s}|{k}']) for k in MANY), *(f"{f(A['ratio'][f'with|{s}|{k}']['networks']['ratio'], 2)} ({A['ratio'][f'with|{s}|{k}']['networks']['better']})" for k in MANY)]) for s, n in RIVAL if s != 'upt_alone']
        V['table_newkinds'] = table('tab:s-new-kinds', 'Silent faults of six kinds that no network has seen.', 'lllllll', 'UPT, not told, & \\multicolumn{3}{l}{Groups as units} & \\multicolumn{3}{l}{Networks as units} \\\\\ndivided by & 1 faulty & 3 faulty & 5 faulty & 1 & 3 & 5', rows,
                                  f"CRPS of UPT, not told, divided by the CRPS of the other system, with $95\\%$ intervals over the {V['u3_groups']} groups (${V['u3_windows']}$ windows). The number in brackets counts the {V['u3_nets']} networks on which UPT is more accurate.", 'footnotesize', sep='\\setlength{\\tabcolsep}{3.5pt}\n')
        K = A['kinds']; cell = lambda s, k, n: f(K[f'{s}|{k}'][n]['ratio'], 2)
        V['table_newkinds_each'] = table('tab:s-new-kinds-each', 'The six kinds one by one.', 'lrrrrrrrrrr', ' & & \\multicolumn{3}{c}{UPT / trained} & \\multicolumn{3}{c}{UPT / detector} & \\multicolumn{3}{c}{UPT / told} \\\\\n\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}\\cmidrule(l){9-11}\nFaulty sensors & Windows & 1 & 3 & 5 & 1 & 3 & 5 & 1 & 3 & 5',
                                        [' & '.join([t, str(K['pair_trained|5'][n]['windows']), *(cell(s, k, n) for s in ('pair_trained', 'pair_detector', 'pair_told') for k in MANY)]) for n, t in SIX.items()],
                                        'CRPS of UPT, not told, divided by the CRPS of two matched transformers that were trained on the five other kinds of faults, that have a classical detector, or that are told which readings are false. All reports of the windows with this kind of fault; the number of windows is given for five faulty sensors.', 'footnotesize', sep='\\setlength{\\tabcolsep}{4pt}\n')
        for s in ('upt', 'detector', 'upt_alone'):
            V |= {f'u3found_{s}_{k}': f(100 * A[f'diagnosis|{k}'][s]['recognized'], 0) for k in MANY} | {f'u3alarm_{s}_{k}': f(100 * A[f'diagnosis|{k}'][s]['alarms'], 1) for k in MANY}
    # ---------------------------------------------------------------- named sensors
    A = load('third_diagnosis', 'analysis.json')
    if A:
        V |= dict(n3_windows=big(A['windows']), n3_groups=str(A['groups']), n3_reports=big(A['reports'])); rows = []; worst = {a: 0 for a in ('0.05', '0.1')}
        for a, t in (('0.05', '$\\alpha=0.05$: errors in at most $10\\%$ of the reports'), ('0.1', '$\\alpha=0.1$: errors in at most $20\\%$ of the reports')):
            rows += ['\\midrule'] * bool(rows) + [head(9, t)]; q = a.replace('0.', '')
            for K in (1, 2):
                for c in FAULTS:
                    r = A[f'{a}|{K}|{c}']; e = r['error'] if c <= K else None; z = {tuple(b[:2]): b[3] for b in r.get('by_size', [])}
                    rows.append(' & '.join([str(K), str(c), share(e) if e else '--', f(100 * r['alarm']['mean'], 1), f(100 * r['named']['mean'], 1) if c else '--', *((f(100 * z[b], 0) if b in z else '--') for b in ((0, 1), (1, 2), (2, 3), (3, 5), (5, 40)))]))
                    V |= {f'n3_alarm_{q}_{K}_{c}': f(100 * r['alarm']['mean'], 1)} | ({f'n3_err_{q}_{K}_{c}': f(100 * e['mean'], 1), f'n3_errhi_{q}_{K}_{c}': f(100 * e['hi'], 1)} if e else {}) | ({f'n3_named_{q}_{K}_{c}': f(100 * r['named']['mean'], 0), f'n3_big_{q}_{K}_{c}': f(100 * z[5, 40], 0)} if c else {})
                    if e:
                        worst[a] = max(worst[a], e['mean']); assert e['lo'] <= 2 * float(a), 'Theorem 6 is not contradicted'
            V[f'n3_worst_{q}'] = f(100 * worst[a], 1)
        V['table_diagnosis'] = table('tab:s-diagnosis', 'False sensors that are named with a guarantee.', 'rrlrrrrrrr', ' & & & & \\multicolumn{6}{c}{False readings that are named (\\%)} \\\\\n\\cmidrule(l){5-10}\n & Faulty & Reports with & Alarms & & \\multicolumn{5}{c}{by the size of the error} \\\\\n$K$ & sensors & an error (\\%) & (\\%) & all & $<1$ & 1 to 2 & 2 to 3 & 3 to 5 & $>5$', [r.replace('{9}{@{}l@{}}', '{10}{@{}l@{}}') for r in rows],
                                     f"Theorem~\\ref{{thm:s-certificate}}(c) with the family of all sets of at least $11-K$ sensors, on ${V['n3_windows']}$ windows in {V['n3_groups']} groups with ${V['n3_reports']}$ reports. An error is a sensor that is named although its reading is true, an alarm although at most $K$ readings are false, or a statement that more readings are false than there are. It is counted for reports with at most $K$ faulty sensors, with $95\\%$ intervals over the groups. In a report with an alarm no sensor is named. The size of the error of a reading is given in calibration standard deviations.", 'footnotesize', sep='\\setlength{\\tabcolsep}{4pt}\n')
    A = load('lab_diagnosis.json')
    if A:
        V |= dict(nl_reports=big(A['reports']), nl_targets=str(A['targets']), nl_false=big(A['false']), nl_with=big(A['with_false']))
        for a in ('0.05', '0.1'):
            for K in (1, 2):
                r = A[f'{a}|{K}']; q = f"{a.replace('0.', '')}_{K}"; V |= {f'nl_named_{q}': f(100 * r['named'], 0), f'nl_either_{q}': f(100 * r['named_or_alarm'], 0), f'nl_healthy_{q}': f(100 * r['healthy'], 1)}
                for m, x in r['by_number'].items():
                    V |= {f'nl_named_{q}_{m}': f(100 * x['named'], 0) if x['named'] is not None else '--', f'nl_alarm_{q}_{m}': f(100 * x['alarm'], 0 if m != '0' else 1), f'nl_wrong_{q}_{m}': f(100 * x['wrong_name'], 1), f'nl_found_{q}_{m}': f(100 * x['found_a_fault'], 0)}
    # ---------------------------------------------------------------- remembered readings
    B = {k: load(n, 'analysis.json') for k, n in (('m3', 'third_memory'), ('m3l', 'third_later_memory'))}; NAME = [('upt', 'UPT'), ('upt_memory', 'UPT, with remembered readings'), ('pair_memory', 'Matched, with remembered readings'), ('upt_columns', 'UPT, remembered readings always used'), ('pair_columns', 'Matched, remembered readings always used'), ('past', 'Target interpolated in time, no sensor')]; rows = []
    for q, A in B.items():
        if not A:
            continue
        V |= {f'{q}_windows': big(A['windows']), f'{q}_groups': str(A['groups'])}
        for x, v in A['ratio'].items():
            p, k = x.split('|'); three(f"{q}_{p.replace('/', '_vs_')}_{k}", v, 1 if k == '0' else 0)
        rows += ['\\midrule'] * bool(rows) + [head(7, ('Calibration rows between the reports' if q == 'm3' else 'Calibration rows before all reports') + f", ${V[q + '_windows']}$ windows in {V[q + '_groups']} groups")] + [' & '.join([n, *(ci(A['ratio'][f'{s}/pair|{k}']) for k in LOST), *(f(100 * A['cover90'][s][i], 0) for i in (0, 3))]) for s, n in NAME]
        V |= {f'{q}_cov_{s}_{k}': f(100 * v[i], 0) for s, v in A['cover90'].items() for i, k in enumerate(LOST)}
    if rows:
        V['table_memory'] = table('tab:s-memory', 'Remembered readings as further sensors.', 'llllllrr'[1:], ' & \\multicolumn{4}{l}{Lost sensors} & \\multicolumn{2}{c}{Coverage (\\%)} \\\\\n & 0 & 3 & 6 & 9 & 0 & 9', rows, 'CRPS divided by that of two matched transformers that answer every report by itself, with $95\\%$ intervals over the groups. Coverage is the share of targets in the central $90\\%$ interval, with no and with nine lost sensors.', 'footnotesize', sep='\\setlength{\\tabcolsep}{3pt}\n')
    # ---------------------------------------------------------------- the calibration first
    A, C, Q = load('third_later', 'analysis.json'), load('third_later_certificate', 'analysis.json'), load('third_later', 'compare.json')
    if A:
        P, U = A['primary'], A['networks']; V |= dict(l3_windows=big(A['windows']), l3_groups=str(A['groups'])); lev = lambda v: dict(ratio=v['ratio'], lo=v['lo'], hi=v['hi'])
        S = A['secondary']; key = {'A': 'announced|upt/pair|', 'B': 'silent|upt/pair_trained|', 'C': 'silent|upt/pair_told|'}; low = {k: S.get(key[k[0]] + k[1:]) for k in P}
        for k, v in P.items():
            q = low[k] or v; three(f'l3_{k}', q, 1); V |= {f'l3_n_{k}': f(U[k]['ratio'], 3), f'l3_nlo_{k}': f(U[k]['lo'], 3), f'l3_nhi_{k}': f(U[k]['hi'], 3)}
        T = A['table']; W = {'A': ('Announced failures: UPT / two matched transformers', 'announced', 'pair'), 'B': ('Silent faults: UPT, not told / two transformers trained on such faults', 'silent', 'pair_trained'), 'C': ('Silent faults: UPT, not told / two matched transformers that are told', 'silent', 'pair_told')}; rows = []
        for c, (t, kind, other) in W.items():
            rows += ['\\midrule'] * bool(rows) + [head(6, t)] + [' & '.join([k[1:], ci(low[k] or v, 3), f"{f(U[k]['ratio'], 3)} [{f(U[k]['lo'], 3)}, {f(U[k]['hi'], 3)}]", f(100 * T[f'{kind}|upt|{k[1:]}']['cover90'], 0), f(100 * T[f'{kind}|{other}|{k[1:]}']['cover90'], 0), *([f(Q['later_over_random'][f'{kind}|{k[1:]}|upt']['ratio'], 2)] if Q else ['--'])]) for k, v in P.items() if k[0] == c]
        V['table_later3'] = table('tab:s-later-third', 'The third test with the calibration first.', 'rllrrr', ' & CRPS of UPT / other system & & \\multicolumn{2}{c}{Coverage (\\%)} & CRPS of UPT, \\\\\n & groups as units & networks as units & UPT & other & later / random', rows,
                                   f"Every fourth window of the third test, in which the first $48$ instants are the calibration rows and the last $48$ the reports (${V['l3_windows']}$ windows in {V['l3_groups']} groups). Intervals have a level of $95\\%$. The first column is the number of lost or faulty sensors. The last column compares the CRPS in the units of the target with that of the same windows in the third test, where calibration rows and reports are mixed.", 'footnotesize', sep='\\setlength{\\tabcolsep}{4pt}\n')
        cov = [100 * T[f'{kind}|upt|{k}']['cover90'] for kind, n in (('announced', LOST), ('silent', FAULTS)) for k in n]; V['l3_cov_lo'], V['l3_cov_hi'] = span(cov, 0); cov = [100 * T[f'{kind}|{s}|{k}']['cover90'] for kind, s, n in (('announced', 'pair', LOST), ('silent', 'pair_trained', FAULTS)) for k in n]; V['l3_covother_lo'], V['l3_covother_hi'] = span(cov, 0)
    if Q:
        V |= dict(l3_shift=f(Q['shift'], 1)); v = [x['ratio'] for k, x in Q['later_over_random'].items()]; V |= {f"l3_more_{k.replace('|', '_')}": f(x['ratio'], 1) for k, x in Q['later_over_random'].items()}
    if C:
        C = C['certificate']; V |= dict(lc_windows=big(C['windows']), lc_groups=str(C['groups']))
        for a in ('0.05', '0.1'):
            r, q = C[a], a.replace('0.', ''); V |= {f'lc_all_{q}': f(100 * r['announced']['all_sets']['mean'], 0), f'lc_ord_{q}': f(100 * r['announced']['ordinary_all_sets']['mean'], 0), f'lc_attack_{q}': f(100 * r['attack']['mean'], 0)} | {f'lc_sure{k}_{q}': f(100 * r[f'silent{k}']['sure']['mean'], 0) for k in (1, 2)}
        Z = [np.load(x) for x in sorted((R / 'third_later_certificate').glob('*.npz'))]                               # reports without an interval, and the share of targets that the others contain
        for k in (1, 2):
            B = np.concatenate([z[f'silent|{k}|0|0.05'] for z in Z]); given = B[:, 2] > 0; V |= {f'lc_refuse{k}': f(100 * (1 - given.mean()), 0), f'lc_given{k}': f(100 * B[:, 1][given].mean(), 0)}
        V |= {f'lc_nominal_{k}': f(100 * v['cover']['mean'], 0) for k, v in C['nominal'].items()} | {f'lc_nominal_attack_{k}': f(100 * v['attack']['mean'], 0) for k, v in C['nominal'].items()}
    # ---------------------------------------------------------------- a foundation model for tables on the twelve networks
    A = load('third_tabicl', 'analysis.json')
    if A:
        Q = A['ratio']; V |= dict(i3_windows=big(A['windows']), i3_groups=str(A['groups'])); pm = lambda v: f"{f(v['ratio'], 2)}$\\,\\pm\\,${f((v['hi'] - v['lo']) / 2, 2)}"; TEN = ['seen|1', 'seen|2', 'seen|3', 'new|1', 'new|3', 'new|5']
        for k, v in Q.items():
            c, x = k.split('|', 1)[0] + k.split('|')[1], k.split('|')[2]; three(f"i3_{x.replace('/tabicl_', '_vs_').replace('/', '_vs_')}_{c}", v)
        rows = [' & '.join([n, pm(Q[f'seen|0|{"upt" if x == "upt" else "pair_told"}/tabicl_told']), *(pm(Q[f'lost|{k}|{x}/tabicl_told']) for k in LOST[1:]), '', '']) for x, n in (('upt', 'UPT / TabICLv2'), ('pair', 'Matched / TabICLv2'))]
        rows += ['\\midrule', '\\emph{Silent faults} & \\multicolumn{3}{c}{The five kinds} & \\multicolumn{3}{c}{Kinds no network has seen} \\\\', '\\cmidrule(lr){2-4}\\cmidrule(l){5-7}', '\\emph{Faulty sensors} & 1 & 2 & 3 & 1 & 3 & 5 \\\\', '\\midrule']
        rows += [' & '.join([n, *(pm(Q[f'{k}|{x}']) if f'{k}|{x}' in Q else '--' for k in TEN)]) for x, n in (('upt/tabicl_trust', 'UPT / TabICLv2, trusting'), ('upt/tabicl_detector', 'UPT / TabICLv2, with a detector'), ('upt/tabicl_told', 'UPT / TabICLv2, told'), ('tabicl_imagined/tabicl_trust', 'TabICLv2, protected by UPT / trusting'), ('tabicl_imagined/tabicl_detector', 'TabICLv2, protected by UPT / with a detector'), ('tabicl_imagined/tabicl_told', 'TabICLv2, protected by UPT / told'))]
        V['table_tabicl3'] = table('tab:s-tabicl-third', 'TabICLv2 on the twelve networks of the third test.', 'lrrrrrr', '\\emph{Announced failures} & \\multicolumn{4}{c}{Lost sensors} & & \\\\\n\\cmidrule(lr){2-5}\n & 0 & 3 & 6 & 9 & & ', rows, f"Ratio of the CRPS of two systems on every eighth window (${V['i3_windows']}$ windows in {V['i3_groups']} groups); the number after $\\pm$ is half the width of the $95\\%$ interval over the groups. UPT is not told which readings are false. TabICLv2 receives a new context for every set of readings. This comparison was added after the primary results had been read.", 'footnotesize', sep='\\setlength{\\tabcolsep}{4pt}\n')
    # ---------------------------------------------------------------- settings and computing times
    A = load('settings.json')
    if A:
        v = {k: x['ratio'] for k, x in A['ratio'].items() if not k.startswith('chosen')}; w = [x for k, x in v.items() if 'sets' not in k]; V |= dict(set_windows=str(A['windows']), set_groups=str(A['groups']), set_most=f(100 * max(abs(x - 1) for x in w), 1), set_sets4=f(100 * max(abs(v[f'4 sets|{k}'] - 1) for k in (0, 1, 3)), 1), set_sets32=f(100 * max(abs(v[f'32 sets|{k}'] - 1) for k in (0, 1, 3)), 1))
        k = max((x for x in v if 'sets' not in x), key=lambda x: abs(v[x] - 1)); V |= dict(set_worst=k.split('|')[0], set_worst_faults=k.split('|')[1])
    A = load('stress.json')
    if A:
        Q, D = A['rows'], A['dirty']; V |= dict(st_windows=str(A['windows']), st_groups=str(A['groups'])); pm = lambda v, d=2: f"{f(v['ratio'], d)}$\\,\\pm\\,${f((v['hi'] - v['lo']) / 2, d)}"
        for k, v in Q.items():
            x, n, l = k.split('|'); three(f"st_{x.replace('/', '_vs_')}_{n}_{l}", v)
        for k, v in D.items():
            c, x, l = k.split('|'); three(f"sd_{c}_{x.replace('/', '_vs_')}_{l}", v)
        rows = [head(9, 'Fewer calibration rows') , ' & \\multicolumn{4}{c}{UPT / two matched transformers} & \\multicolumn{4}{c}{UPT / UPT with 48 rows} \\\\', '\\cmidrule(lr){2-5}\\cmidrule(l){6-9}', 'Lost sensors & 0 & 3 & 6 & 9 & 0 & 3 & 6 & 9 \\\\'] + [' & '.join([f'{n} rows', *(pm(Q[f'upt/pair|{n}|{l}']) for l in LOST), *((pm(Q[f'upt/48|{n}|{l}']) if n < 48 else '1') for l in LOST)]) for n in (20, 30, 40, 48)]
        V['table_stress_rows'] = table('tab:s-rows', 'Fewer calibration rows.', 'lrrrrrrrr', rows[1][:-3] + ' \\\\\n' + rows[2] + '\n' + rows[3][:-3], rows[4:], f"Ratio of the CRPS on ${V['st_windows']}$ development windows in {V['st_groups']} groups; the number after $\\pm$ is half the width of the $95\\%$ interval over the groups. The rows are drawn at random from the 48.", 'footnotesize', sep='\\setlength{\\tabcolsep}{4pt}\n')
        S = [('pair_trust', 'Matched, trusting'), ('pair_trained', 'Matched, trained on faults'), ('pair_detector', 'Matched, with a detector'), ('pair_told', 'Matched, told')]
        V['table_stress_dirty'] = table('tab:s-dirty', 'Sensors that fail during the calibration.', 'lrrrrrr', ' & \\multicolumn{2}{c}{UPT / system,} & \\multicolumn{2}{c}{UPT / system,} & \\multicolumn{2}{c}{System, false /} \\\\\n & \\multicolumn{2}{c}{healthy calibration} & \\multicolumn{2}{c}{false calibration} & \\multicolumn{2}{c}{healthy calibration} \\\\\n\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(l){6-7}\nFaulty sensors & 1 & 3 & 1 & 3 & 1 & 3',
                                       [' & '.join(['UPT, not told', '1', '1', '1', '1', *(pm(D[f'cost|upt|{k}']) for k in (1, 3))])] + [' & '.join([n, *(pm(D[f'{c}|upt/{s}|{k}']) for c in ('clean', 'dirty') for k in (1, 3)), *(pm(D[f'cost|{s}|{k}']) for k in (1, 3))]) for s, n in S],
                                       f"Ratio of the CRPS on the same ${V['st_windows']}$ development windows. One or three sensors fail at a random instant of the window. With a healthy calibration, only the reports after this instant are false; otherwise the calibration rows after it are false as well.", 'footnotesize', sep='\\setlength{\\tabcolsep}{4pt}\n')
    A = load('timing_third.json')
    if A:
        s = lambda x: f(x, 0) if x >= 10 else f(x, 1) if x >= 1 else f(x, 2); V |= {f'tm_{k}': s(v) for k, v in A.items() if isinstance(v, float)} | dict(tm_silent=s(A['weights'] + A['answer']), tm_rows=str(A['rows']), tm_once1=s(A['leave_one_out'] + A['threshold_1']), tm_once2=s(A['leave_one_out'] + A['threshold_2']), tm_oncea=s(A['leave_one_out'] + A['threshold_announced']), tm_once_lo=span([A['leave_one_out'] + A[f'threshold_{k}'] for k in (1, 2, 'announced')], 1)[0], tm_once_hi=span([A['leave_one_out'] + A[f'threshold_{k}'] for k in (1, 2, 'announced')], 1)[1], tm_report_hi=s(max(A[f'interval_{k}'] for k in (1, 2, 'announced'))))
    return V
