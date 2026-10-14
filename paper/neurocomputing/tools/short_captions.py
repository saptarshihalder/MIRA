"""Give the generated tables short captions and move the explanations into a note set below each table.

Run after the table generators (endpoint_tables.py, all_endpoints_table.py, ablation_table.py, import_tables.py):

    python tools/short_captions.py

The script is idempotent. Tables are matched by their label; the note uses the \\tabnote macro of main.tex.
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GEN = ROOT / 'generated'

SHORT = {
    'tab:ablation': (
        'Controlled ablations of the lifted sites.',
        r'Mean NLL of the plain transformer minus that of UPT on the original test periods; positive values favour the '
        r'lifted sites. Without SF the two models differ only in the lifted site head and the gate; with SF, UPT-SF '
        r'also has the mixture head. n/a: pair not trained; broken: mean dominated by river episodes with constant or '
        r'nearly constant support targets (Section~\ref{sec:res-failures}). Descriptive values of protocol v10.'),
    'tab:all-endpoints': (
        'Preregistered endpoints of protocols v6 to v10.',
        r'Gain: NLL of the baseline minus NLL of UPT, with the paired 95\% interval clustered by network and window. '
        r'\checkmark: the endpoint passes its preregistered rule (Section~\ref{sec:stats}); for a secondary result '
        r'(sec.), the interval lies above zero. UPT: small model of v6 to v8; UPT-L: its large version; UPT$^\ast$: '
        r'large model selected by v9; UPT-SF: final model; PFN, PFN-L: plain transformers of matching size. '
        r'$^\ddagger$: mean dominated by 15 New York episodes with identical support targets '
        r'(Section~\ref{sec:res-failures}); the gains are $-541$, $-541$ and $-518$ nats with intervals of about '
        r'$\pm1000$.'),
    'tab:fresh': (
        'Main preregistered endpoints of protocols v10 to v17.',
        r'NLL gain in nats of the first model over the second, with the half width of its paired interval clustered by '
        r'network and window (95\%; 97.5\% for v17). \checkmark: gain at least 0.01 and lower bound above zero. Pool: '
        r'UPT-SF attached to TabPFN v2 (v11, v12) or to TabPFN-3.5 (v13 to v17). $^\dagger$: secondary comparison. '
        r'Noninferiority: networks on which the pool is never worse than TabPFN-3.5 by more than 0.005 nats.'),
    'tab:main': (
        'Mean test NLL of UPT-SF and the baselines.',
        r'Lower is better; all inputs / six further inputs dropped. Learned models are averaged over three seeds; best '
        r'value per row in bold; networks recorded in 2026 below the rule. On USGS NY the means of UPT-SF and '
        r'calibrated kriging are dominated by 15 episodes with identical support targets (UPT-SF scores $-2.29$ on the '
        r'other 1,422 with all inputs); on USGS WA, 28 such episodes flatter UPT-SF ($-3.17$ without them).'),
    'tab:per-network-0': ('Metrics per network, all inputs.', None),
    'tab:per-network-3': ('Metrics per network, three further inputs dropped.', None),
    'tab:per-network-6': ('Metrics per network, six further inputs dropped.', None),
    'tab:pool': (
        'Pools with TabPFN v2 on the networks recorded in 2026.',
        r'Mean test NLL (lower is better) on the episodes where TabPFN v2 is defined. In parentheses: mean weight on the '
        r'partner, chosen per episode by the twofold cross fit of its support. Best value per row in bold.'),
    'tab:v10-networks': (
        'Gains of UPT-SF per network in protocol v10.',
        r'NLL gain of UPT-SF over each baseline (positive favours UPT-SF). $^\circ$: the 95\% interval includes zero. '
        r'broken: mean dominated by 15 New York episodes with identical support targets. Pooled rows: preregistered '
        r'tests over all four networks; last row: CRPS divided by the support standard deviation $s_y$.'),
}
PER_NETWORK_NOTE = (r'Entries: NLL / CRPS$/s_y$ / RMSE$/s_y$ / 90\% coverage, where $s_y$ is the support standard '
                    r'deviation; n/a: not recorded by the protocol.')


def caption_span(text, start):
    """Return (begin, end) of the braced argument of the \\caption that starts at `start`."""
    i = text.index('{', start)
    depth = 0
    for j in range(i, len(text)):
        if text[j] == '{':
            depth += 1
        elif text[j] == '}':
            depth -= 1
            if depth == 0:
                return i, j + 1
    raise ValueError('unbalanced caption')


def process(text):
    # the support standard deviation is written s_y throughout the paper
    text = text.replace(r'CRPS$/\sigma$', 'CRPS$/s_y$')
    out, pos = [], 0
    for m in re.finditer(r'\\begin\{table\*?\}', text):
        if m.start() < pos:
            continue
        env = 'table*' if text[m.start():m.end()].endswith('*}') else 'table'
        end = text.index(f'\\end{{{env}}}', m.end())
        block = text[m.start():end]
        lab = re.search(r'\\label\{(tab:[^}]+)\}', block)
        if lab and lab.group(1) in SHORT:
            key = lab.group(1)
            cap, note = SHORT[key]
            if note is None:
                note = PER_NETWORK_NOTE
            c = block.index('\\caption')
            a, b = caption_span(block, c)
            block = block[:c] + f'\\caption{{\\label{{{key}}}{cap}}}' + block[b:]
            # drop a separate \label line now that the label sits in the caption
            block = re.sub(r'\n\\label\{' + re.escape(key) + r'\}', '', block)
            block = re.sub(r'\n?\\tabnote\{.*\}\s*$', '', block, flags=re.S)
            block = block.rstrip('\n') + f'\n\\tabnote{{{note}}}\n'
        out.append(text[pos:m.start()] + block)
        pos = end
    out.append(text[pos:])
    return ''.join(out)


def main():
    for f in sorted(GEN.glob('*.tex')):
        old = f.read_text(encoding='utf-8')
        new = process(old)
        if new != old:
            f.write_text(new, encoding='utf-8')
            print('shortened captions in', f.name)


if __name__ == '__main__':
    main()
