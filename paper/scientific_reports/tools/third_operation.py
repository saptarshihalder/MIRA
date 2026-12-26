"""Numbers and tables of the tests in which sensors fail at any time: operation(folder, helpers of make_results.py) reads the analyses of items 6 to 9 of the third test in PROTOCOL.md: failures that
begin during the calibration on the twelve networks (stream_third.py) and in the laboratory (lab_stream.py), certified intervals without a healthy calibration (certify_failing.py), and the calibration
first with changing conditions (groups_third.py: twelve networks and the humidity of the laboratory). Files that are missing are skipped."""
import json

SIX = ('known|0', 'known|1', 'known|3', 'known|5', 'new|3', 'new|5'); THREE = ('known|0', 'known|3', 'new|5')
NAME6 = dict(whole='Trained on this situation', trained='Trained on faults in reports', detector='Matched, with a detector', trust='Matched, trusting', upt='UPT, calibration taken as true', told='UPT, told', pair_told='Matched, told')
NAME9 = dict(opponent='Trained on this situation', last='{}\\quad weights not averaged', whole='Trained as in Table~\\ref{tab:s-stream}', trained='Trained on faults in reports', detector='Matched, with a detector', trust='Matched, trusting', single='Reader of UPT alone, trusting', stream='UPT as in Table~\\ref{tab:s-stream}', told='UPT, told')
LAB8 = {'control, before the batteries ran down': '8, 9 March, healthy', 'all windows from 12 March': 'From 12 March, all', 'no false calibration reading': '{}\\quad healthy calibration', 'false calibration readings': '{}\\quad false calibration rows', 'false calibration readings, reports with a false reading': '{}\\quad the same, false reports',
        'false calibration readings of three or more inputs': '{}\\quad three or more inputs false'}
LAB9 = {'healthy days': '2 to 9 March, healthy', 'healthy days, 8 and 9 March': '{}\\quad 8 and 9 March only', 'from 12 March': 'From 12 March, all', 'no false calibration reading': '{}\\quad healthy calibration', 'false calibration readings': '{}\\quad false calibration rows', 'from 12 March, reports with a false reading': '{}\\quad reports with a false reading'}
KEY8 = dict(zip(LAB8, ('control', 'late', 'clean', 'dirty', 'dirtyfalse', 'three'))); KEY9 = dict(zip(LAB9, ('healthy', 'last', 'late', 'clean', 'dirty', 'false')))


def operation(R, fmt):
    f, big, table, span = (fmt[k] for k in ('f', 'big', 'table', 'span')); V = {}; load = lambda *p: json.loads(R.joinpath(*p).read_text()) if R.joinpath(*p).exists() else None; pc = lambda v: 100 * (v['ratio'] - 1); head = lambda n, t: '\\multicolumn{' + str(n) + '}{@{}l@{}}{\\emph{' + t + '}} \\\\'
    ci = lambda v, d=2, s='': f"{f(v['ratio'], d)} [{f(v[s + 'lo'], d)}, {f(v[s + 'hi'], d)}]"; cut = lambda v, d=0, s='': f"{f(100 * (1 - v[s + 'hi']), d)} to {f(100 * (1 - v[s + 'lo']), d)}"; share = lambda v, d=1: f"{f(100 * v['mean'], d)} [{f(100 * max(v['lo'], 0), d)}, {f(100 * min(v['hi'], 1), d)}]"

    def three(name, v, d=0):                                                                      # ratio, distance from one in percent, reduction in percent (95% interval and strict interval), networks as units
        V.update({name: f(v['ratio'], 3), f'{name}_pct': f(abs(pc(v)), d), f'{name}_ci': cut(v, d), f'{name}_lo': f(v['lo'], 3), f'{name}_hi': f(v['hi'], 3), f'{name}_better': str(v['better'])})
        if 'strict_lo' in v:
            V.update({f'{name}_slo': f(v['strict_lo'], 3), f'{name}_shi': f(v['strict_hi'], 3), f'{name}_sci': cut(v, d, 'strict_')})
        if isinstance(v.get('networks'), dict):
            u = v['networks']; V.update({f'{name}_npct': f(abs(pc(u)), d), f'{name}_nci': cut(u, d), f'{name}_nbetter': str(u['better']), f'{name}_nr': f(u['ratio'], 3), f'{name}_nlo': f(u['lo'], 3), f'{name}_nhi': f(u['hi'], 3)})
    safe = lambda k: k.replace('/', '_vs_').replace('|', '')

    def networks_table(A, first, names, conditions, label, caption, columns, note):
        """One row per rival, one column per condition, then the primary comparison with the networks as units; shares of recognized readings below"""
        main = next(iter(names)); q = lambda s, c: A['ratio'][f'{first}/{s}|{c}']; n = len(conditions) + 1; rows = [' & '.join([names[main] + ', primary', *(ci(q(main, c), 2, 'strict_') for c in conditions)]), ' & '.join(['{}\\quad networks as units', *(ci(q(main, c)['networks']) for c in conditions)]), ' & '.join(['{}\\quad networks, UPT better', *(f"{q(main, c)['networks']['better']} of {q(main, c)['networks']['networks']}" for c in conditions)])]
        rows += [' & '.join([t, *(ci(q(s, c)) for c in conditions)]) for s, t in names.items() if s != main]; return table(label, caption, 'l' * n, ' & '.join(['UPT, not told, divided by', *columns]), rows, note, 'footnotesize', sep='\\setlength{\\tabcolsep}{3.5pt}\n')
    # ---------------------------------------------------------------- item 6: failures that begin at any instant, calibration rows and reports mixed in time
    A = load('third_stream', 'analysis.json')
    if A:
        V |= dict(f6_windows=big(A['windows']), f6_groups=str(A['groups']))
        for k, v in A['ratio'].items():
            three('f6_' + safe(k), v)
        for c, r in A['recognized'].items():
            V |= {f'f6found_{k}_{safe(c)}': f(100 * x, 0 if not k.endswith('alarms') else 1) for k, x in r.items()}
        V |= {f'f6cov_{safe(k)}': f(100 * x, 0) for k, x in A['coverage'].items()}
        V['table_stream'] = networks_table(A, 'stream', NAME6, SIX, 'tab:s-stream', 'Sensors that fail while the calibration is still running.', ['no fault', '1 faulty', '3 faulty', '5 faulty', '3, new kinds', '5, new kinds'], f"CRPS of UPT, not told, divided by the CRPS of the other system (${V['f6_windows']}$ windows in {V['f6_groups']} groups). Every faulty sensor fails at a random instant and is false from then on, in calibration rows and reports. New kinds are the six kinds of faults that no network has seen. The primary intervals have a level of $99\\%$, the others of $95\\%$.")
        r = A['recognized']; g = lambda c, k: f"{f(100 * r[c][k], 0)} / {f(100 * r[c][k + '_alarms'], 1)}"
        V['table_stream_found'] = table('tab:s-stream-found', 'Readings that UPT does not use.', 'lrrrrr', ' & 1 faulty & 3 faulty & 5 faulty & 3, new kinds & 5, new kinds', [' & '.join([t, *(g(c, k) for c in SIX[1:])]) for k, t in (('calibration', 'Calibration rows'), ('stream', 'Reports'), ('upt', 'Reports, calibration taken as true'))], 'Share of the false readings that are recognized / share of the true readings that are called false, in percent.', 'footnotesize')
    # ---------------------------------------------------------------- item 7: certified intervals without a healthy calibration
    A = load('third_failing', 'analysis.json')
    if A:
        V |= dict(f7_windows=big(A['windows']), f7_groups=str(A['groups']), f7_rows=f(A['rows'], 0)); C3 = ('healthy', 'faulty', 'impostor'); rows = []
        for k, v in A['covered'].items():
            q = 'f7_' + k.replace('|', '_').replace('0.05', '05').replace('0.1', '1'); V |= {q: f(100 * v['mean'], 1), q + '_lo': f(100 * v['lo'], 1), q + '_hi': f(100 * min(v['hi'], 1), 1), q + '_0': f(100 * v['mean'], 0)}
        for k, v in A['length'].items():
            V['f7len_' + k.replace('|', '_').replace('0.05', '05').replace('0.1', '1')] = f(v['ratio'], 2)
        V |= {f"f7nom_{k.replace('|', '_')}": f(100 * v['mean'], 0) for k, v in A['nominal'].items()}
        for a, m in (('0.05', 90), ('0.1', 80)):
            rows += ['\\midrule'] * bool(rows) + [head(4, f'$\\alpha={a}$, guarantee ${m}\\%$')] + [' & '.join([t, *(share(A['covered'][f'{k}|{c}|{a}']) for c in C3)]) for k, t in (('own', 'Densities from the columns of each set'), ('all', 'Densities from all columns'), ('ordinary', 'Ordinary interval'))]
            rows += [' & '.join([t, *(ci(A['length'][f'{k}|{c}|{a}']) for c in C3)]) for k, t in (('own', 'Length, columns of each set / ordinary'), ('all', 'Length, all columns / ordinary'))]
        rows += ['\\midrule', head(4, 'Central $90\\%$ intervals without a certificate')] + [' & '.join([t, *(share(A['nominal'][f'{s}|{c}']) for c in C3)]) for s, t in (('stream', 'UPT, not told'), ('trust', 'Matched, trusting'), ('trained', 'Transformers trained on faults in the reports'), ('whole', 'Transformers trained on this situation'), ('told', 'UPT, told'))]
        V['table_failing'] = table('tab:s-failing', 'Certified intervals although a sensor is false in the calibration as well.', 'llll', 'Covered targets (\\%) & no fault & one sensor fails & one sensor copies the target', rows, f"Six reports in each of ${V['f7_windows']}$ windows ({V['f7_groups']} groups), $k=1$. In the last column one sensor repeats the target in all calibration rows and is wrong in the reports. Lengths are divided by that of the ordinary interval without a fault. Intervals have a level of $95\\%$.", 'footnotesize')
    # ---------------------------------------------------------------- item 8: the laboratory, calibrated anew every day while its batteries run down
    A = load('lab_stream.json')
    if A:
        G = A['groups']; V |= dict(f8_windows=big(A['windows'])); S = ('whole', 'trained', 'detector', 'trust', 'upt', 'told', 'pair_told'); rows = []
        for n, k in KEY8.items():
            if n in G:
                V |= {f'f8_{k}_targets': str(G[n]['targets']), f'f8_{k}_windows': big(G[n]['windows']), f'f8_{k}_reports': big(G[n]['reports'])}; [three(f'f8_{k}_{safe(p)}', v) for p, v in G[n]['ratio'].items()]; rows.append(' & '.join([LAB8[n], f"{G[n]['targets']}, {G[n]['windows']}", *(ci(G[n]['ratio'][f'stream/{s}']) for s in S[:2]), *(f(G[n]['ratio'][f'stream/{s}']['ratio'], 2) for s in S[2:])]))
        V |= {f'f8found_{k}': f(100 * v, 0 if not k.endswith('alarms') else 1) for k, v in A['recognized'].items()} | {f'f8cov_{k}': f(100 * v, 0) for k, v in A['coverage'].items()}
        V['table_lab_stream'] = table('tab:s-lab-stream', 'The laboratory, calibrated anew every day while its batteries run down.', 'lrllrrrrr', ' & & \\multicolumn{7}{l}{UPT, not told, divided by} \\\\\n\\cmidrule(l){3-9}\n & Targets, & trained on & trained on faults & with a & matched, & UPT, cal. & UPT, & matched, \\\\\nWindows & windows & this situation & in reports & detector & trusting & trusted & told & told', rows, 'Ratio of the CRPS of the temperature in degrees, with $95\\%$ intervals over the targets for the first two systems. The calibration rows come from the last three days before the reports.', 'footnotesize', sep='\\setlength{\\tabcolsep}{3pt}\n')
    # ---------------------------------------------------------------- item 9: calibration first, changing conditions, failures at any time
    A = load('third_groups', 'analysis.json')
    if A:
        V |= dict(f9_windows=big(A['windows']), f9_groups=str(A['groups']))
        for k, v in A['ratio'].items():
            three('f9_' + safe(k), v)
        for k, r in A['recognized'].items():
            V |= {f'f9found_{safe(k)}_{x}': f(100 * v, 0 if not x.endswith('alarms') else 1) for x, v in r.items()}
        V |= {f'f9cov_{safe(k)}': f(100 * x, 0) for k, x in A['coverage'].items()}
        V['table_operation'] = networks_table(A, 'groups', NAME9, THREE, 'tab:s-operation', 'Calibration first, changing conditions, sensors that fail at any time.', ['no failure', 'three known failures', 'five unknown failures'], f"CRPS of UPT, not told, divided by the CRPS of the other system (${V['f9_windows']}$ windows in {V['f9_groups']} groups). The first $48$ instants of a window are the calibration rows, the last $48$ the reports. The primary intervals have a level of $99\\%$, the others of $95\\%$.")
        r = A['recognized']; g = lambda s, c, k, a: ('--' if c == 'known|0' else f(100 * r[f'{s}|{c}'][k], 0)) + ' / ' + f(100 * r[f'{s}|{c}'][a], 1); rows = []
        for s, t in (('groups', 'Hidden state with changing conditions'), ('stream', 'Silent mode of Table~\\ref{tab:s-stream}')):
            rows += ['\\midrule'] * bool(rows) + [head(4, t), ' & '.join(['Calibration rows', *(g(s, c, 'calibration', 'calibration_alarms') for c in THREE)]), ' & '.join(['Reports', *(g(s, c, 'reports', 'alarms') for c in THREE)])] + ([' & '.join(['Reports with changed conditions (\\%)', *(f(100 * r[f'{s}|{c}']['changed'], 0) for c in THREE)])] if s == 'groups' else [])
        V['table_operation_found'] = table('tab:s-operation-found', 'Readings that UPT does not use when the calibration comes first.', 'lrrr', ' & no failure & three known failures & five unknown failures', rows, 'Share of the false readings that are recognized / share of the true readings that are not used, in percent. Changed conditions: share of the reports in which this state is the more probable one.', 'footnotesize')
    A = load('lab_groups.json')
    if A:
        G = A['groups']; V |= dict(f9l_windows=big(A['windows'])); S = ('opponent', 'whole', 'trained', 'detector', 'trust', 'stream', 'told'); rows = []
        for n, k in KEY9.items():
            if n in G:
                V |= {f'f9l_{k}_targets': str(G[n]['units']), f'f9l_{k}_windows': big(G[n]['windows']), f'f9l_{k}_reports': big(G[n]['reports'])}; [three(f'f9l_{k}_{safe(p)}', v) for p, v in G[n]['ratio'].items()]; rows.append(' & '.join([LAB9[n], f"{G[n]['units']}, {G[n]['windows']}", *(ci(G[n]['ratio'][f'groups/{s}']) for s in S[:2]), *(f(G[n]['ratio'][f'groups/{s}']['ratio'], 2) for s in S[2:])]))
        [three('f9l_days_' + safe(p), v) for p, v in G.get('healthy days, days as units', {}).get('ratio', {}).items()]
        for d, k in (('healthy days', 'healthy'), ('from 12 March', 'late')):
            if d in A['recognized']:
                V |= {f'f9lfound_{k}_{s}_{x}': f(100 * v, 0 if not x.endswith('alarms') else 1) for s, r in A['recognized'][d].items() for x, v in r.items()} | {f'f9lcov_{k}_{s}': f(100 * v, 0) for s, v in A['coverage'][d].items()}
        V['table_lab_groups'] = table('tab:s-lab-groups', 'The relative humidity of the laboratory.', 'lrllrrrrr', ' & & \\multicolumn{7}{l}{UPT, not told, divided by} \\\\\n\\cmidrule(l){3-9}\n & Targets, & trained on & trained as in & trained on & with a & matched, & UPT as in & UPT, \\\\\nWindows & windows & this situation & Table~\\ref{tab:s-stream} & faults in reports & detector & trusting & Table~\\ref{tab:s-stream} & told', rows, 'Ratio of the CRPS in percentage points, with $95\\%$ intervals over the targets for the first two systems.', 'footnotesize', sep='\\setlength{\\tabcolsep}{3pt}\n')
    return V



def added(R, fmt):
    """Items 10 and 11: TabPFN-3.5 on the twelve networks (tabpfn_third.py, also with contexts of its own for more reports with silent faults) and intersections of the certified intervals (lattice.py)"""
    f, big, table = (fmt[k] for k in ('f', 'big', 'table')); V = {}; load = lambda *p: json.loads(R.joinpath(*p).read_text()) if R.joinpath(*p).exists() else None; head = lambda n, t: '\\multicolumn{' + str(n) + '}{@{}l@{}}{\\emph{' + t + '}} \\\\'
    ci = lambda v, d=2: f"{f(v['ratio'], d)} [{f(v['lo'], d)}, {f(v['hi'], d)}]"; pm = lambda v: f"{f(v['ratio'], 2)}$\\,\\pm\\,${f((v['hi'] - v['lo']) / 2, 2)}" if v else '--'; cut = lambda v: f"{f(100 * (1 - v['hi']), 0)} to {f(100 * (1 - v['lo']), 0)}"

    def three(name, v):
        V.update({name: f(v['ratio'], 3), f'{name}_pct': f(abs(100 * (v['ratio'] - 1)), 0), f'{name}_pct1': f(abs(100 * (v['ratio'] - 1)), 1), f'{name}_ci': cut(v), f'{name}_lo': f(v['lo'], 3), f'{name}_hi': f(v['hi'], 3), f'{name}_better': str(v['better']), f'{name}_nbetter': str(v['networks']['better'])})
    A, B = load('third_tabpfn', 'analysis.json'), load('third_tabpfn_silent', 'analysis.json')
    if A:
        Q, P = A['ratio'], A['primary']; V |= dict(t10_windows=big(A['windows']), t10_groups=str(A['groups'])); safe = lambda k: k.replace(' some', 's').replace('tabpfn_', '').replace('/', '_vs_'); COND = ('lost|0', 'lost|3', 'lost|6', 'lost|9', 'seen|3', 'new|5')
        for d, tag in ((Q, 't10_'), (P, 't10p_')):
            for k, v in d.items():
                c, x = k.rsplit('|', 1); three(f"{tag}{safe(x)}_{c.replace('|', '')}", v)
        V |= {f"t10cov_{k.split('|')[2].replace('tabpfn_', 'pfn_')}_{k.split('|')[0]}{k.split('|')[1]}": f(100 * v, 0) for k, v in A['coverage'].items() if v == v}; q = {c: 'tabpfn_told' if c == 'lost|0' else 'tabpfn_context' for c in COND}
        own = lambda d, s: [d.get(f"{c}|{s if c[:4] == 'lost' or s != 'pair' else 'pair_detector'}{'' if c == 'lost|0' else ' some'}/{q[c]}") for c in COND]; one = lambda s: [Q.get(f"{c}|{s if c[:4] == 'lost' or s != 'pair' else 'pair_detector'}/{'tabpfn_told' if c[:4] == 'lost' else 'tabpfn_detector'}") for c in COND]; late = [None] * 4 + [B['primary'][f'{c}|upt/tabpfn_context'] for c in COND[4:]] if B else None
        if B:
            V |= dict(t10l_windows=big(B['windows']), t10l_groups=str(B['groups']))
            for d in (B['primary'], B['ratio']):
                for k, v in d.items():
                    c, x = k.rsplit('|', 1); three(f"t10l_{safe(x)}_{c.replace('|', '')}", v)
        line = lambda n, v: ' & '.join([n, *map(pm, v)]); silent = lambda x: [None] * 4 + [Q[f'{c}|{x}'] for c in COND[4:]]
        rows = [head(7, 'Divided by TabPFN-3.5 with a context of its own for every report'), line('UPT, planned', own(P, 'upt')), line('UPT with TabPFN-3.5 as reader, planned', own(P, 'tabpfn_tied')), line('Matched', own(Q, 'pair')), line('TabPFN-3.5, protected by UPT', own(Q, 'tabpfn_imagined'))] + ([line('UPT, six further reports, added', late)] if B else [])
        rows += ['\\midrule', head(7, 'Divided by TabPFN-3.5 with one context for all reports'), line('UPT', one('upt')), line('Matched', one('pair')), line('TabPFN-3.5, protected by UPT', one('tabpfn_imagined')), '\\midrule', head(7, 'Divided by TabPFN-3.5 that takes all readings as true'), line('UPT', silent('upt/tabpfn_trust')), line('TabPFN-3.5, protected by UPT', silent('tabpfn_imagined/tabpfn_trust'))]
        rows += ['\\midrule', head(7, 'Divided by TabPFN-3.5 that is told which readings are false'), line('UPT', silent('upt/tabpfn_told')), '\\midrule', head(7, 'Divided by UPT'), line('UPT with TabPFN-3.5 as reader', [Q[f'{c}|tabpfn_tied/upt'] for c in COND])]
        V['table_tabpfn3'] = table('tab:s-tabpfn-third', 'TabPFN-3.5 on the twelve networks of the third test.', 'lrrrrrr', ' & \\multicolumn{4}{c}{Lost sensors, announced} & \\multicolumn{2}{c}{Silent faults} \\\\\n\\cmidrule(lr){2-5}\\cmidrule(l){6-7}\nCRPS of the system named, & 0 & 3 & 6 & 9 & 3, five & 5, new \\\\\ndivided by that of TabPFN-3.5 & & & & & kinds & kinds', rows,
                                   f"Ratios on ${V['t10_windows']}$ windows in {V['t10_groups']} groups; the number after $\\pm$ is half the width of the interval over the groups. The intervals have a level of $99.58\\%$ for the twelve planned comparisons, $97.5\\%$ for the added one and $95\\%$ otherwise. A context of its own leaves out the lost sensors or those that the classical detector drops; it was given to two reports of every second of these windows. With one context for all reports, these readings are marked as missing. With all sensors, both forms are the same. UPT is not told which readings are false, and neither are the matched transformers, which have a detector in the last two columns.", 'footnotesize', sep='\\setlength{\\tabcolsep}{3pt}\n')
    A = load('third_lattice', 'analysis.json')
    if A:
        V |= dict(l11_windows=big(A['windows']), l11_groups=str(A['groups']), l11_reports=big(2 * A['windows'])); rows = []; K = (0, 3, 6, 9)
        for a, m in (('0.05', 90), ('0.1', 80)):
            t = a.replace('0.', ''); w = A['whole'][f'whole|{a}']; V |= {f'l11_all_{t}': f(100 * w['mean'], 1), f'l11_all_{t}_lo': f(100 * w['lo'], 1), f'l11_all_{t}_hi': f(100 * w['hi'], 1), f'l11_empty_{t}': f(100 * A['empty'][a], 1)}
            for k in K:
                V |= {f'l11_shorter_{t}_{k}': f(100 * (1 - A['length'][f'inside/all|{k}|{a}']['ratio']), 0)} | {f"l11_{x.replace('/', '_vs_')}_{t}_{k}": f(A['length'][f'{x}|{k}|{a}']['ratio'], 2) for x in ('all/own', 'inside/own', 'inside/all')} | {f'l11_cov_{x}_{t}_{k}': f(100 * A['hit'][f'{x}|{k}|{a}']['mean'], 0) for x in ('own', 'all', 'inside')}
            rows += ['\\midrule'] * bool(rows) + [head(5, f'$\\alpha={a}$, guarantee ${m}\\%$')] + [' & '.join([n, *(ci(A['length'][f'{x}|{k}|{a}']) for k in K)]) for x, n in (('all/own', 'Length, certified / ordinary'), ('inside/own', 'Length, intersection / ordinary'), ('inside/all', 'Length, intersection / certified'))]
            rows += [' & '.join([n, *(f(100 * A['hit'][f'{x}|{k}|{a}']['mean'], 1) for k in K)]) for x, n in (('own', 'Covered targets (\\%), ordinary'), ('all', 'Covered targets (\\%), certified'), ('inside', 'Covered targets (\\%), intersection'))]
        V['table_lattice'] = table('tab:s-lattice', 'Every group of surviving sensors has a say.', 'lllll', 'Lost sensors & 0 & 3 & 6 & 9', rows, f"Certified intervals of Theorem~\\ref{{thm:s-certificate}} and their intersections over all subsets of the surviving sensors (Corollary~\\ref{{cor:s-lattice}}) on ${V['l11_windows']}$ windows in {V['l11_groups']} groups that Supplementary Table~\\ref{{tab:s-certificate}} does not use, with two reports each. Lengths are compared report by report, and the logarithms of their ratios are averaged; the intervals have a level of $95\\%$.", 'footnotesize', sep='\\setlength{\\tabcolsep}{4pt}\n')
    return V


def theory(R, fmt):
    """Numerical checks of the theorems on silent failures (folder theory/ of the code)"""
    f, big = fmt['f'], fmt['big']; load = lambda n: json.loads((R / 'theory' / n).read_text()); med = lambda v: sorted(v)[len(v) // 2] if len(v) % 2 else sum(sorted(v)[len(v) // 2 - 1:len(v) // 2 + 1]) / 2
    p, w, g, d, n = (load(k + '.json') for k in ('prices', 'stream_windows', 'groups', 'double', 'necessity')); a, b = p['shifted'], p['noise']; e = g['largest_difference']; k = f'{e:.0e}'.split('e'); pairs = [x['rules_and_sets'] for x in d['discrete'].values()]; few = [x for x in n.values() if not x['all_rules']]; assert len({x['rules'] for x in few}) == 1
    assert max(-x['smallest_difference'] for x in d['discrete'].values()) < 1e-14 and all(x['guarantee_is_joint_coverage'] and x['union_is_part'] for x in n.values()) and all(x['paid'] <= x['allowed'] for x in w) and len({x['rows'] for x in w}) == 1
    V = dict(th_copy=str(p['copy']), th_fail=str(p['fail']), th_ignore=f(a['price_of_ignoring'], 3), th_untold=f(a['price_of_not_being_told'], 3), th_untold_noise=f(b['price_of_not_being_told'], 3), th_windows=str(len(w)), th_rows=str(w[0]['rows']), gc_exact=f"${k[0]}\\times10^{{{int(k[1])}}}$")
    V |= {f'th_{x}': f(med([v[y] for v in w]), 1) for x, y in (('paid', 'paid'), ('allowed', 'allowed'), ('trust', 'trusting'))} | dict(gc_windows=str(g['coupling']['true|1']['windows']), db_pairs=big(sum(pairs)), nc_rules=str(n['3 sensors, 1 false']['rules']), nc_random=big(few[0]['rules']))
    return V | {f"gc_{x}_{m}": f(g['coupling'][f'{x}|{m}']['mean'], 1) for x in ('true', 'false') for m in (1, 2, 3, 5)}
