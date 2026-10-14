"""Controlled ablations of the lifted sites, from the descriptive cells of protocol v10 (data/confirm_v10.json).

Two comparisons hold the target pipeline fixed, so that the plain transformer and UPT differ only in the lifted site
head, the gate and, for the SF pair, the mixture head:
  without SF: UPT-L (Gaussian free head, NLL objective) against PFN-L (the same recipe without the site head and gate);
  with SF:    UPT-SF against PFN-L-SF (SF pipeline and CRPS term for both).
Entries are the mean NLL of the plain transformer minus that of UPT, so positive values favour the lifted sites.
No number is computed by hand.

    python tools/ablation_table.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NETS = [('metr_la', 'METR-LA'), ('pems_bay', 'PEMS-BAY'), ('intel', 'Intel Lab'), ('pems03', 'PeMS03'),
        ('pems08', 'PeMS08'), ('air_cn', 'China air'), ('dwd_t2m', 'DWD temp.'), ('aurn_no2', 'AURN NO$_2$'),
        ('usgs_q', 'USGS PA'), ('usgs_ny', 'USGS NY'), ('usgs_wa', 'USGS WA'), ('dwd_p', 'DWD pressure'),
        ('aurn_pm25', 'AURN PM$_{2.5}$')]
BROKEN = 10.     # a mean NLL above this is dominated by constant support episodes (Section 8.7)


def nll(desc, net, e, m):
    r = desc.get(f'{net}|e{e}', {}).get(m)
    return None if not r else r['nll']


def gain(desc, net, e, base, new):
    b, n = nll(desc, net, e, base), nll(desc, net, e, new)
    if b is None or n is None:
        return 'n/a'
    if b > BROKEN or n > BROKEN:
        return 'broken'
    plain = nll(desc, net, e, 'pfn_L')            # PFN-L-SF more than 1 nat worse than PFN-L: near-flat river episodes
    if base == 'pfn_L_sf' and plain is not None and b - plain > 1.:
        return 'broken'
    return f'${b - n:+.3f}$'


def main():
    d = json.loads((ROOT / 'data' / 'confirm_v10.json').read_text())
    desc = {**d['descriptive_old'], **d['descriptive_v10']}
    lines = [
        '\\begin{table*}[t]',
        '\\caption{\\label{tab:ablation}Controlled ablations of the lifted sites on the original test periods. Each entry '
        'is the mean NLL of the plain transformer minus that of UPT, so a positive value favours the lifted sites. '
        'Without SF, UPT-L and PFN-L share the target pipeline, the Gaussian free head and the NLL objective, and differ '
        'only in the lifted site head and the gate. With SF, UPT-SF and PFN-L-SF share the SF pipeline and the CRPS '
        'term, and UPT-SF also has the mixture head. n/a: the pair was not trained on that network. broken: the mean of '
        'at least one model is dominated by river episodes whose support targets are constant or nearly so, on which '
        'the SF variants can fail (Section~\\ref{sec:res-failures}). Descriptive values from the result file of '
        'protocol v10.}',
        '\\centering\\footnotesize',
        '\\begin{tabular}{@{}lcccccc@{}}',
        '\\toprule',
        ' & \\multicolumn{3}{c}{Without SF: PFN-L minus UPT-L} & \\multicolumn{3}{c}{With SF: PFN-L-SF minus UPT-SF} \\\\',
        '\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}',
        'Network & All inputs & 3 dropped & 6 dropped & All inputs & 3 dropped & 6 dropped \\\\',
        '\\midrule']
    for net, lab in NETS:
        if net == 'dwd_t2m':
            lines.append('\\midrule')
        cells = [gain(desc, net, e, 'pfn_L', 'upt_L') for e in (0, 3, 6)]
        cells += [gain(desc, net, e, 'pfn_L_sf', 'sf') for e in (0, 3, 6)]
        lines.append(lab + ' & ' + ' & '.join(cells) + ' \\\\')
    lines += ['\\bottomrule', '\\end{tabular}', '\\end{table*}']
    (ROOT / 'generated' / 'ablation_table.tex').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
