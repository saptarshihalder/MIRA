"""Numbers and tables of the fourth test (PROTOCOL.md item 13) for the paper: fourth(R, helpers) reads fourth/stats.json and the scores of score_fourth.py,
fourth/dev.json (development windows) and the descriptions of the downloaded networks in data_snapshots/fourth; extend(table) adds its rows to Table 1."""
import json, math, re
import numpy as np

DES = (('mix', 'Calibration rows between the reports'), ('later', 'Calibration first'), ('roll', 'Past data only'))
NAME = dict(ie_level='River and lake levels, Ireland', fr_level='River levels, France', nz_flow='River flow, Wellington region', sg_temp='Air temperature, Singapore',
            us_soil='Soil moisture, United States', fi_pm25='Fine particles, Finland', ch_temp='Air temperature, Switzerland')
LOST = (0, 3, 6, 9)


def per_network(R, design, c):
    out = {}
    for n in NAME:
        u, p = (np.load(R / 'fourth' / f'{s}_{design}_{n}.npz') for s in ('upt', 'tabpfn')); g = np.unique(u['keys'])
        out[n] = math.exp(np.mean([math.log(u['crps'][u['keys'] == x, c].mean() / p['crps'][p['keys'] == x, c].mean()) for x in g]))
    return out


def fourth(R, fmt):
    f, big, table = fmt['f'], fmt['big'], fmt['table']; S = json.loads((R / 'fourth' / 'stats.json').read_text()); D = json.loads((R / 'fourth' / 'dev.json').read_text()); V = {}
    for d, _ in DES:
        V[f'f4_windows_{d}'] = big(S[d]['windows'])
        for k, r in S[d]['lost'].items():
            V |= {f'f4_{d}_{k}': f(r['ratio']), f'f4_{d}_{k}_lo': f(r['low']), f'f4_{d}_{k}_hi': f(r['high'], 4 if abs(r['high'] - 1) < .0005 else 3), f'f4_{d}_{k}_pct': f(100 * (1 - r['ratio']), 0), f'f4_{d}_{k}_better': str(r['better'])}
        V[f'f4_more_{d}'] = str(sum(r['verdict'] == 'more accurate' for r in S[d]['lost'].values()))
    V['f4_groups'] = str(S['mix']['lost']['0']['groups']); V['f4_more'] = str(sum(r['verdict'] == 'more accurate' for d in S for r in S[d]['lost'].values())); V['f4_more_word'] = 'zero one two three four five six seven eight nine ten eleven twelve'.split()[int(V['f4_more'])]
    V['f4_windows'] = big(sum(S[d]['windows'] for d in S))
    for d, _ in DES:
        for c, k in enumerate(LOST):
            for n, x in per_network(R, d, c).items(): V[f'f4n_{d}_{k}_{n}'] = f(x, 2)
    W = D['windows']; V |= {f'f4dev_windows_{k}': str(v) for k, v in W.items()}
    for s, key in (('A', 'candidate_A'), ('K', 'reader_K'), ('R1', 'R1_colab'), ('paper', 'paper_upt'), ('pfn', 'tabpfn_without_time')):
        for d, v in D[key].items():
            if isinstance(v, list): V |= {f'f4dev_{s}_{d}_{k}': f(x) for k, x in zip(LOST, v)}
    V['f4abl_mix'] = str(round(100 * (1 - D['reader_K']['mix'][0] / D['paper_upt']['mix'][0])))                 # a reader with a clock against UPT without one, same windows
    V['f4abl_later'] = str(round(100 * (1 - D['reader_K']['later'][0] / D['paper_upt']['later'][0])))
    V['f4dev_R1_params'] = big(D['R1_colab']['parameters']); V['f4dev_R1_steps'] = big(D['R1_colab']['steps'])
    # Supplementary Table: networks and per-network ratios
    snap = R.parents[2] / 'data_snapshots' / 'fourth'; rows = []
    for n, t in NAME.items():
        c, e = (json.loads((snap / f'{n}_{p}.json').read_text()) for p in ('choice', 'test'))
        rows.append(f"{t} & {c['stations']} & {'30 min' if c['grid'] == '30min' else '1 h'} & {c['days']} & " + ' & '.join(V[f'f4n_{d}_0_{n}'] for d, _ in DES) + ' & ' + ' & '.join(V[f'f4n_{d}_9_{n}'] for d, _ in DES))
    V['table_fourth_nets'] = table('tab:s-fourth', 'Networks of the fourth test and the CRPS ratio of UPT to TabPFN-3.5 with time on each of them.', 'lrrrrrrrrr',
                                   ' & & & & \\multicolumn{3}{c}{no lost sensor} & \\multicolumn{3}{c}{nine lost} \\\\\nNetwork & Stations & Step & Days & between & first & past & between & first & past', rows,
                                   'Stations with readings on at least $80\\%$ of the days of the choice (29 November to 5 December 2026); windows of three days for a step of $30$ minutes and of seven days for one hour; test days 6 to 26 December 2026. Ratios: geometric mean over the periods of the ratio of the mean CRPS; below one means that UPT is more accurate. Between: calibration rows between the reports; first: calibration first; past: past data only.', size='footnotesize')
    cells = lambda key, roll='roll': [D[key][d][k] for d in ('mix', 'later', roll) for k in range(4)]
    rows = [' & '.join([n, *(f(x) for x in c)]) for n, c in (('UPT, main tests', cells('paper_upt')), ('TabPFN-3.5, no time$^{a}$', cells('tabpfn_without_time', 'roll_455')),
            ('Reader K, clock', cells('reader_K')), ('Pool A (test)', cells('candidate_A')), ('Reader R1$^{b}$', cells('R1_colab')))]
    V['table_fourth_dev'] = table('tab:s-fourth-dev', 'Development windows of the fourth test: CRPS ratio to TabPFN-3.5 with time.', 'lrrrrrrrrrrrr',
                                  ' & \\multicolumn{4}{c}{between the reports} & \\multicolumn{4}{c}{calibration first} & \\multicolumn{4}{c}{past data only} \\\\\nLost sensors & 0 & 3 & 6 & 9 & 0 & 3 & 6 & 9 & 0 & 3 & 6 & 9', rows,
                                  f"The twelve networks of the third test, development data since 27 December 2026: {W['mix']}, {W['later']} and {W['roll']} windows (the UPT of the main tests on {W['roll_paper_upt']} of the last). Ratio of the mean CRPS per network, geometric mean over the twelve networks; below one means more accurate than TabPFN-3.5 with time. $^{{a}}$ Past data only: {W['roll_tabpfn_without_time']} windows. $^{{b}}$ The larger reader, which was not used in the test.", size='footnotesize', sep='\\setlength{\\tabcolsep}{3pt}\n')
    return V


def extend(t, V):
    """Table 1 with a block for the fourth test; the rows of the second test against TabPFN-3.5 without the time stay in the Supplementary Information"""
    t = re.sub(r'UPT / & [^\n]*\n\{\}\\quad TabPFN-3\.5 &[^\n]*\n\\addlinespace\[3pt\]\n', '', t); assert 'TabPFN-3.5 &' not in t
    row = lambda d, n: [f"{n} / & " + ' & '.join(('\\textbf{%s}' % V[f'f4_{d}_{k}']) if float(V[f'f4_{d}_{k}_hi']) < 1 else V[f'f4_{d}_{k}'] for k in LOST) + ' \\\\',
                        "{}\\quad TabPFN-3.5 with time & " + ' & '.join(f"[{V[f'f4_{d}_{k}_lo']}, {V[f'f4_{d}_{k}_hi']}]" for k in LOST) + ' \\\\', '\\addlinespace[3pt]']
    block = ['\\midrule', f"\\multicolumn{{5}}{{@{{}}l}}{{\\emph{{Fourth test, seven new networks, UPT with a clock, {V['f4_groups']} groups}}}} \\\\[2pt]", '\\multicolumn{1}{@{}r}{Lost sensors, announced:} & 0 & 3 & 6 & 9 \\\\[2pt]',
             *row('mix', 'UPT, between the reports'), *row('later', 'UPT, calibration first'), *row('roll', 'UPT, past data only')]
    t = t.replace('\\setlength{\\tabcolsep}{4pt}', '\\setlength{\\tabcolsep}{3.5pt}', 1).replace('\\bottomrule', '\n'.join(block) + '\n\\bottomrule', 1).replace('All primary comparisons of the second and the third test.', 'Primary comparisons of the second, third and fourth test.')
    old = 'In each test, the intervals have a joint level of $95\\%$ for its eleven planned comparisons.'; assert old in t
    return t.replace(old, 'In each test, the intervals have a joint level of $95\\%$ for its planned comparisons (eleven in the second and the third test, $99.55\\%$ each; twelve in the fourth, $99.58\\%$ each). In the fourth test, TabPFN-3.5 had the hours since the start of the window as a further column. All planned comparisons, also those with TabPFN-3.5 without the time, are given in the Supplementary Information.')
