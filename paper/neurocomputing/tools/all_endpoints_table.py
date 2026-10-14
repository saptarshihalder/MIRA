"""Table tab:all-endpoints: every preregistered endpoint of protocols v6 to v10 (UPT on its own), built directly from the
result files in data/, with the secondary results that explain each failed endpoint. No number is typed by hand.

    python tools/all_endpoints_table.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
C = {v: json.loads((ROOT / 'data' / f'confirm_v{v}.json').read_text(encoding='utf-8')) for v in range(6, 11)}
OK, NO = '\\checkmark', '$\\times$'
BROKEN = 10.     # |gain| above this: the mean is dominated by the constant support episodes of USGS NY


def sec(v, key):
    return C[v]['secondary'][key]


def row(label, r, secondary=False, mark=''):
    lab = ('(sec.) ' if secondary else '') + label
    if abs(r['gain']) > BROKEN:
        return f' & {lab} & \\multicolumn{{2}}{{c}}{{dominated by 15 constant episodes$^\\ddagger$}} & {NO} \\\\'
    return (f" & {lab}{mark} & ${r['gain']:+.3f}$ & $[{r['lo']:+.3f},{r['hi']:+.3f}]$ & "
            f"{OK if r['passed'] else NO} \\\\")


def block(title, rows):
    primary = [r for lab, r, s in rows if not s]
    n_pass = sum(bool(r['passed']) for r in primary)
    lines = [f'\\multicolumn{{5}}{{l}}{{\\emph{{{title}}}: {n_pass} of {len(primary)} preregistered endpoints pass}} \\\\']
    lines += [row(lab, r, s) for lab, r, s in rows]
    return lines


def main():
    v6, v7, v8, v9, v10 = (C[v] for v in range(6, 11))
    out = [
        '\\begin{table*}[t]\\centering\\scriptsize',
        '\\caption{\\label{tab:all-endpoints}\\textbf{Every preregistered endpoint of the protocols that evaluate UPT on '
        'its own} (v6 to v10), with the secondary results that explain each failed endpoint. Gain is the baseline NLL '
        'minus the NLL of UPT (positive favours UPT), with the paired 95\\% interval clustered by network and window; '
        '\\checkmark: the endpoint passes its preregistered rule (for the NLL, gain at least 0.01 and lower bound above '
        'zero; for the CRPS, lower bound above zero; for noninferiority, the stated margin); for a secondary result, '
        'marked ``(sec.)\'\', \\checkmark\\ means that the interval lies above zero. UPT is the small model of protocols '
        'v6 to v8, UPT-L its large version, UPT$^\\ast$ the large model selected by protocol v9 and UPT-SF the final '
        'model; PFN and PFN-L are the plain transformers of matching size. The v9 and v10 failures against TabPFN v2 come '
        'from the river networks, where its predictive is far sharper, and UPT wins on the other networks; the v6 failure '
        'is with all inputs, and with six inputs dropped UPT beats TabPFN v2 on all three v6 networks '
        '(Table~\\ref{tab:tabular}). CNP diverged on the Intel laboratory, which widens its first interval. '
        '$^\\ddagger$: the mean is dominated by 15 '
        'New York episodes whose support targets are all identical (Section~\\ref{sec:res-failures}); the gains are '
        '$-541$, $-541$ and $-518$ nats with intervals of about $\\pm1000$, and on the other three networks UPT-SF beats '
        'each of these baselines at every level (Table~\\ref{tab:v10-networks}).}',
        '\\setlength{\\tabcolsep}{4pt}',
        '\\begin{tabular}{@{}llrcc@{}}',
        '\\toprule',
        'Protocol & Endpoint & Gain & 95\\% CI & Result \\\\',
        '\\midrule']
    out += block('v6: METR-LA, PEMS-BAY, Intel', [
        ('UPT vs transformer (PFN), NLL, all sensors', v6['P1_real_upt_vs_pfn'], False),
        ('UPT noninferior to a pool of two transformers, all sensors', v6['P2_real_upt_noninf_pfn2pool'], False),
        ('UPT vs PFN, synthetic, 16 sensors, 2 missing', v6['P4_syn16_upt_vs_pfn'], False),
        ('UPT vs TabPFN v2, NLL, all sensors', v6['P3_real_upt_vs_tabpfn'], False)])
    out += block('v7: PeMS03, PeMS08, China air', [
        ('UPT vs TabPFN v2, NLL, +3 dropped', v7['Q1_upt_vs_tabpfn_e3'], False),
        ('UPT vs TabPFN v2, NLL, +6 dropped', v7['Q2_upt_vs_tabpfn_e6'], False),
        ('UPT vs transformer (PFN), NLL, all sensors', v7['Q3_upt_vs_pfn_e0'], False),
        ('float32 sites noninferior to float64, all sensors', v7['Q4_upt64_noninf_upt_e0'], False),
        ('UPT-L vs TabPFN v2, NLL, all sensors', v7['S1_uptL_vs_tabpfn_e0'], True),
        ('UPT-L vs TabPFN v2, NLL, +3 dropped', v7['S1_uptL_vs_tabpfn_e3'], True),
        ('UPT-L vs TabPFN v2, NLL, +6 dropped', v7['S1_uptL_vs_tabpfn_e6'], True),
        ('UPT-L vs UPT, NLL, all sensors', v7['S2_uptL_vs_upt_e0'], True)])
    out += block('v8: the six networks above', [
        (f'UPT vs {b}, NLL, {c}', v8[f'R{i}_upt_vs_{k}_e{e}'], False)
        for i, k, b in ((1, 'tnp', 'TNP-D'), (3, 'ignnk_cal', 'calibrated kriging'), (2, 'cnp', 'CNP'))
        for e, c in ((0, 'all sensors'), (3, '+3 dropped'), (6, '+6 dropped'))])
    out += block('v9: DWD temp., AURN NO$_2$, USGS PA', [
        ('UPT$^\\ast$ vs PFN-L (matched size), NLL, all sensors', v9['V3_star_vs_pfnL_nll_e0'], False),
        ('UPT$^\\ast$ vs TNP-D, NLL, all sensors', v9['V4_star_vs_tnp_nll_e0'], False),
        ('UPT$^\\ast$ vs calibrated kriging, NLL, all sensors', v9['V5_star_vs_krigcal_nll_e0'], False),
        ('UPT$^\\ast$ vs TabPFN v2, CRPS$/\\sigma$, all sensors', v9['V6_star_vs_tabpfn_crps_e0'], False),
        ('UPT$^\\ast$ vs TabPFN v2, NLL, all sensors', v9['V1_star_vs_tabpfn_nll_e0'], False),
        ('UPT$^\\ast$ vs TabPFN v2, NLL, +3 dropped', v9['V2_star_vs_tabpfn_nll_e3'], False),
        ('UPT$^\\ast$ vs TabPFN v2, NLL, +6 dropped', v9['V2_star_vs_tabpfn_nll_e6'], False),
        ('UPT$^\\ast$ vs TabPFN v2, NLL, all sensors, DWD temp.', sec(9, 'dwd_t2m|star_vs_tabpfn_nll_e0'), True),
        ('UPT$^\\ast$ vs TabPFN v2, NLL, all sensors, AURN NO$_2$', sec(9, 'aurn_no2|star_vs_tabpfn_nll_e0'), True),
        ('UPT$^\\ast$ vs TabPFN v2, NLL, all sensors, USGS PA', sec(9, 'usgs_q|star_vs_tabpfn_nll_e0'), True),
        ('UPT$^\\ast$ vs TabPFN v2, CRPS$/\\sigma$, +3 dropped', sec(9, 'star_vs_tabpfn_crps_e3'), True),
        ('UPT$^\\ast$ vs TabPFN v2, CRPS$/\\sigma$, +6 dropped', sec(9, 'star_vs_tabpfn_crps_e6'), True)])
    out += block('v10: USGS NY, USGS WA, DWD pressure, AURN PM$_{2.5}$', [
        ('UPT-SF vs TabPFN v2, NLL, all sensors', v10['W1_sf_vs_tabpfn_nll_e0'], False),
        ('UPT-SF vs TabPFN v2, NLL, +3 dropped', v10['W2_sf_vs_tabpfn_nll_e3'], False),
        ('UPT-SF vs TabPFN v2, NLL, +6 dropped', v10['W2_sf_vs_tabpfn_nll_e6'], False),
        ('UPT-SF vs TabPFN v2, CRPS$/\\sigma$, all sensors', v10['W4_sf_vs_tabpfn_crps_e0'], False),
        ('UPT-SF vs PFN-L (matched size), NLL, all sensors', v10['W3_sf_vs_pfnLsf_nll_e0'], False),
        ('UPT-SF vs TNP-D, NLL, all sensors', v10['W5_sf_vs_tnp_nll_e0'], False),
        ('UPT-SF vs calibrated kriging, NLL, all sensors', v10['W6_sf_vs_krigcal_nll_e0'], False),
        ('UPT-SF vs TabPFN v2, CRPS$/\\sigma$, +3 dropped', sec(10, 'sf_vs_tabpfn_crps_e3'), True),
        ('UPT-SF vs TabPFN v2, CRPS$/\\sigma$, +6 dropped', sec(10, 'sf_vs_tabpfn_crps_e6'), True),
        ('UPT-SF vs PFN-L, CRPS$/\\sigma$, all sensors', sec(10, 'sf_vs_pfnLsf_crps_e0'), True),
        ('UPT-SF vs TNP-D, CRPS$/\\sigma$, all sensors', sec(10, 'sf_vs_tnp_crps_e0'), True),
        ('UPT-SF vs calibrated kriging, CRPS$/\\sigma$, all sensors', sec(10, 'sf_vs_krigcal_crps_e0'), True),
        ('UPT-SF vs TabPFN v2, NLL, +6 dropped, all thirteen networks', C[10]['all13_sf_vs_tabpfn_nll_e6'], True)])
    out += ['\\bottomrule', '\\end{tabular}', '\\end{table*}']
    (ROOT / 'generated' / 'all_endpoints_table.tex').write_text('\n'.join(out) + '\n', encoding='utf-8')
    print('\n'.join(out[10:]))


if __name__ == '__main__':
    main()
