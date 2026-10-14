"""Endpoint tables of protocols v10 to v17, built directly from the result files in data/ (no hand-copied numbers).

generated/fresh_endpoints_table.tex  every main endpoint of v10 to v17, in protocol order (Table tab:fresh)
generated/v10_networks_table.tex     protocol v10 network by network: UPT-SF alone against every baseline (tab:v10-networks)

    python tools/endpoint_tables.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA, OUT = ROOT / 'data', ROOT / 'generated'
C = {v: json.loads((DATA / f'confirm_v{v}.json').read_text(encoding='utf-8')) for v in range(10, 18)}
OK, NO = '\\checkmark', '$\\times$'


def cell(r, digits=3):
    if r is None:
        return 'n/a'
    half = (r['hi'] - r['lo']) / 2
    return f"${r['gain']:+.{digits}f}\\pm{half:.{digits}f}$ " + (OK if r.get('passed') else NO)


def main_table():
    rows = [
        ('v10', 'UPT-SF alone vs TabPFN v2', [C[10]['W1_sf_vs_tabpfn_nll_e0'], C[10]['W2_sf_vs_tabpfn_nll_e3'],
                                              C[10]['W2_sf_vs_tabpfn_nll_e6']]),
        ('v11', 'pool vs TabPFN v2', [C[11]['X1_pool_vs_tabpfn_nll_e0'], C[11]['X2_pool_vs_tabpfn_nll_e3'],
                                      C[11]['X2_pool_vs_tabpfn_nll_e6']]),
        ('v11', 'pool vs UPT-SF alone', [C[11]['X3_pool_vs_uptsf_nll_e0'], None, None]),
        ('v12', 'pool vs PFN-L$\\oplus$TabPFN v2', [C[12][f'Y1_uptsfpool_vs_pfnLpool_nll_e{e}'] for e in (0, 3, 6)]),
        ('v12', 'pool vs FA$\\oplus$TabPFN v2', [C[12][f'Y2_uptsfpool_vs_fapool_nll_e{e}'] for e in (0, 3, 6)]),
        ('v13', 'pool vs TabPFN-3.5', [C[13]['Z1_pool_vs_tabpfn35_nll_e0'], C[13]['Z2_pool_vs_tabpfn35_nll_e3'],
                                       C[13]['Z2_pool_vs_tabpfn35_nll_e6']]),
        ('v13', 'pool vs UPT-SF alone', [C[13]['Z3_pool_vs_uptsf_nll_e0'], None, None]),
        ('v14', 'logarithmic pool vs TabPFN-3.5', [C[14]['R1_uptcol_vs_tabpfn35_nll_e0'],
                                                   C[14]['R2_uptcol_vs_tabpfn35_nll_e3'],
                                                   C[14]['R2_uptcol_vs_tabpfn35_nll_e6']]),
        ('v14$^\\dagger$', 'logarithmic pool vs linear pool',
         [C[14]['secondary'][f'uptcol_vs_pool35_nll_e{e}'] for e in (0, 3, 6)]),
        ('v15', 'fourfold pool vs TabPFN-3.5', [C[15]['V1_sel_vs_tabpfn35_nll_e0'], C[15]['V2_sel_vs_tabpfn35_nll_e3'],
                                                C[15]['V2_sel_vs_tabpfn35_nll_e6']]),
        ('v16', 'fourfold pool vs TabPFN-3.5, new tasks', [C[16]['F1_pool_vs_tabpfn35_nll_e0'],
                                                           C[16]['F2_pool_vs_tabpfn35_nll_e3'],
                                                           C[16]['F2_pool_vs_tabpfn35_nll_e6']]),
        ('v17', 'the same, seven networks (97.5\\%)', [C[17]['G1_pool_vs_tabpfn35_nll_e0_all7'],
                                                       C[17]['G2_pool_vs_tabpfn35_nll_e3_all7'],
                                                       C[17]['G2_pool_vs_tabpfn35_nll_e6_all7']]),
    ]
    tests = C[15]['V3_noninferior_every_network']['tests']
    nonin = []
    for e in (0, 3, 6):
        res = [v['passed'] for k, v in tests.items() if k.endswith(f'|e{e}')]
        nonin.append(f'{sum(res)} of {len(res)} ' + (OK if all(res) else NO))
    lines = [
        '\\begin{table*}[t]\\centering\\small',
        '\\caption{\\textbf{Main preregistered endpoints of protocols v10 to v17.} NLL gain in nats of the first model '
        'over the second (positive favours the first), with the half width of its paired interval, clustered by network '
        'and window; the interval is 95\\% except for v17, a second look at 97.5\\%. \\checkmark: the test passes (gain '
        'at least 0.01 and lower bound above zero). ``Pool'' is UPT-SF attached to TabPFN v2 (v11, v12) or to '
        'TabPFN-3.5 (v13 to v17). Protocols v10 to v15 use the four networks recorded in 2026 by protocol v10; v16 '
        'scores the frozen fourfold rule on new tasks recorded on them after TabPFN-3.5 was released, and v17 adds the '
        'three networks of protocol v9. $^\\dagger$: secondary comparison. The noninferiority row counts the networks '
        'on which the attached model is never worse than TabPFN-3.5 by more than 0.005 nats. Every endpoint of v6 to v10 '
        'is listed in Table~\\ref{tab:all-endpoints}.}',
        '\\label{tab:fresh}',
        '\\setlength{\\tabcolsep}{3pt}',
        '\\begin{adjustbox}{max width=\\linewidth}',
        '\\begin{tabular}{llccc}',
        '\\toprule',
        'Protocol & Comparison & All inputs & 3 dropped & 6 dropped \\\\',
        '\\midrule']
    for proto, label, cells in rows:
        lines.append(f'{proto} & {label} & ' + ' & '.join(cell(c) for c in cells) + ' \\\\')
        if proto == 'v15':
            lines.append('v15 & noninferior on every network & ' + ' & '.join(nonin) + ' \\\\')
    lines += ['\\bottomrule', '\\end{tabular}', '\\end{adjustbox}', '\\end{table*}']
    (OUT / 'fresh_endpoints_table.tex').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def v10_table():
    sec = C[10]['secondary']
    nets = [('usgs_ny', 'USGS NY'), ('usgs_wa', 'USGS WA'), ('dwd_p', 'DWD pressure'), ('aurn_pm25', 'AURN PM$_{2.5}$')]
    bases = [('tabpfn', 'TabPFN v2'), ('pfnLsf', 'PFN-L'), ('tnp', 'TNP-D'), ('krigcal', 'Krig.\\ (cal.)')]

    def g(r, digits=2):
        if r is None:
            return 'n/a'
        if abs(r['gain']) > 10:
            return 'broken'
        s = f"{r['gain']:+.{digits}f}"
        return s if r['lo'] > 0 or r['hi'] < 0 else s + '$^\\circ$'

    lines = [
        '\\begin{table*}[t]\\centering\\footnotesize',
        '\\caption{\\label{tab:v10-networks}Protocol v10 network by network: NLL gain of UPT-SF alone over each '
        'baseline (positive favours UPT-SF) with all inputs and with three and six further inputs dropped. '
        '$^\\circ$: the 95\\% interval includes zero; every other gain is significant. Comparisons with TabPFN v2 '
        'exclude the episodes on which it is undefined. ``broken'': the mean is dominated by the 15 New York episodes '
        'whose support targets are all identical (Section~\\ref{sec:res-failures}). The pooled rows are the '
        'preregistered tests over all four networks; the last row scores the same comparisons by the CRPS divided by '
        'the support standard deviation, which these episodes do not break.}',
        '\\setlength{\\tabcolsep}{3.5pt}',
        '\\begin{tabular}{@{}l' + 'ccc' * len(bases) + '@{}}',
        '\\toprule',
        ' & ' + ' & '.join(f'\\multicolumn{{3}}{{c}}{{vs {lab}}}' for _, lab in bases) + ' \\\\',
        ''.join(f'\\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}' for i in range(len(bases))),
        'Network' + ' & all & $-3$ & $-6$' * len(bases) + ' \\\\',
        '\\midrule']
    for net, lab in nets:
        cells = [g(sec.get(f'{net}|sf_vs_{b}_nll_e{e}')) for b, _ in bases for e in (0, 3, 6)]
        lines.append(lab + ' & ' + ' & '.join(cells) + ' \\\\')
    lines.append('\\midrule')
    pooled = [g(sec.get(f'sf_vs_{b}_nll_e{e}')) for b, _ in bases for e in (0, 3, 6)]
    lines.append('All four, NLL & ' + ' & '.join(pooled) + ' \\\\')
    crps = [g(sec.get(f'sf_vs_{b}_crps_e{e}'), 3) for b, _ in bases for e in (0, 3, 6)]
    lines.append('All four, CRPS$/\\sigma$ & ' + ' & '.join(crps) + ' \\\\')
    lines += ['\\bottomrule', '\\end{tabular}', '\\end{table*}']
    (OUT / 'v10_networks_table.tex').write_text('\n'.join(lines) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main_table()
    v10_table()
    print('wrote fresh_endpoints_table.tex and v10_networks_table.tex')
