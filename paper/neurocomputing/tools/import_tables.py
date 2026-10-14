"""Journal versions of the generated tables and macros of paper/upt.

The sources in src_generated/ are produced by experiments/lifted_cavity/make_paper_pool.py and make_paper_upt.py on
branch lifted-site-pool-v5 from the preregistered result files. This script changes only layout and wording: wide
tables become table* floats for the two column CAS layout, captions are rewritten in plain language, the dash used for
empty cells becomes n/a, and protocol jargon in row labels is spelled out. No number is changed.

    python tools/import_tables.py
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC, OUT = ROOT / 'src_generated', ROOT / 'generated'
OUT.mkdir(exist_ok=True)


def caption(s, new):
    i = s.index('\\caption{')
    depth, j = 0, i + len('\\caption')
    for j in range(i + len('\\caption'), len(s)):
        depth += s[j] == '{'
        depth -= s[j] == '}'
        if depth == 0:
            break
    return s[:i] + '\\caption{' + new + '}' + s[j + 1:]


def wide(s):
    s = re.sub(r'\\begin\{table\}\[[a-z]*\]', r'\\begin{table*}[t]', s)
    return s.replace('\\end{table}', '\\end{table*}')


def empty_cells(s):
    return re.sub(r'(?<=[&/ ])--(?=[ /\\])', 'n/a', s)


CAPTIONS = {   # fresh_endpoints_table.tex is built from the result files by tools/endpoint_tables.py
    'main_table.tex': (
        '\\textbf{UPT on its own.} Mean test NLL in nats (lower is better) with all inputs, left of the slash, and with '
        'six further inputs dropped, right of the slash. Learned models are averaged over three seeds; the best value '
        'in each row is in bold. Networks recorded in 2026 are below the rule. UPT-SF is the final model, scored on '
        'every network by protocol v10. It differs from PFN-L in the SF pipeline, the mixture head and the CRPS term as '
        'well as in the lifted sites; Table~\\ref{tab:ablation} isolates the lifted sites. The means of UPT-SF and '
        'calibrated kriging on USGS NY are dominated by 15 episodes whose support targets are all identical '
        '(Section~\\ref{sec:res-failures}); on the other 1,422 episodes UPT-SF scores $-2.29$ with all inputs. On USGS '
        'WA, 28 such episodes whose queries share the constant value flatter UPT-SF, whose mean is $-3.17$ without '
        'them.'),
    'pool_table.tex': (
        '\\textbf{UPT attached to TabPFN v2 on the four networks recorded in 2026.} Mean test NLL (lower is better) on '
        'the episodes where TabPFN v2 is defined. In parentheses: the mean weight on the partner, chosen per episode by '
        'the twofold cross fit of the episode\'s own support. Every partner uses the same rule; best per row in bold.'),
}   # all_endpoints_table.tex is built from the result files by tools/all_endpoints_table.py


ENDPOINT_LABELS = [   # spell out the input condition of every endpoint (from the protocol documents)
    (' & UPT vs transformer (PFN), NLL & ', ' & UPT vs transformer (PFN), NLL, all sensors & '),
    ('UPT non-inferior to 2-model pool &', 'UPT non-inferior to 2-model pool, all sensors &'),
    ('UPT vs PFN, synthetic, 16 sensors &', 'UPT vs PFN, synthetic, 16 sensors, 2 missing &'),
    ('float32 sites non-inferior to float64 &', 'float32 sites non-inferior to float64, all sensors &'),
    ('(sec.) UPT-L vs UPT &', '(sec.) UPT-L vs UPT, all sensors &'),
    ('(matched scale), NLL &', '(matched size), NLL, all sensors &'),
    ('vs TNP-D, NLL &', 'vs TNP-D, NLL, all sensors &'),
    ('vs calibrated kriging, NLL &', 'vs calibrated kriging, NLL, all sensors &'),
    ('CRPS$/\\sigma$ &', 'CRPS$/\\sigma$, all sensors &'),
    (', +3 &', ', +3 dropped &'),
    (', +6 &', ', +6 dropped &'),
]
MAIN_DECIMALS = [('+2024.7/+1305.6', '+2024.70/+1305.58'), ('+85.3/+85.8', '+85.31/+85.80')]


def main():
    for name in ('numbers_auto.tex', 'numbers_pool.tex'):
        (OUT / name).write_text((SRC / name).read_text(encoding='utf-8'), encoding='utf-8')
    for name, cap in CAPTIONS.items():
        s = (SRC / name).read_text(encoding='utf-8')
        s = caption(wide(s), cap)
        s = empty_cells(s)
        s = s.replace('4-fold pool', 'fourfold pool').replace('log pool', 'logarithmic pool')
        s = s.replace('\\small\n', '\\footnotesize\n') if name == 'main_table.tex' else s
        for old, new in (ENDPOINT_LABELS if name == 'all_endpoints_table.tex' else
                         MAIN_DECIMALS if name == 'main_table.tex' else []):
            assert old in s, (name, old)
            s = s.replace(old, new)
        (OUT / name).write_text(s, encoding='utf-8')
    s = (SRC / 'per_network_tables.tex').read_text(encoding='utf-8')
    s = empty_cells(wide(s)).replace('Per-network metrics', 'Metrics per network').replace('+3 sensors dropped',
                                                                                          'three further inputs dropped')
    s = s.replace('+6 sensors dropped', 'six further inputs dropped').replace('all sensors:', 'all inputs:')
    s = s.replace('90\\% coverage.}', '90\\% coverage; n/a: not recorded by the protocol.}')
    caps = re.findall(r'\\caption\{[^\n]*\}', s)
    for cap, tag in zip(caps, ('0', '3', '6')):
        s = s.replace(cap, cap + f'\n\\label{{tab:per-network-{tag}}}', 1)
    (OUT / 'per_network_tables.tex').write_text(s, encoding='utf-8')
    print('wrote', sorted(p.name for p in OUT.glob('*.tex')))


if __name__ == '__main__':
    main()
