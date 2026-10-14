"""Build references.bib for the manuscript.

Sources, in order of precedence:
  old/references_lifted_cavity_audited.bib   the audited bibliography of the earlier draft (evidence/bibliography_audit.md)
  data/references_upt.bib                    the bibliography of paper/upt, with the field completions below
  data/references_new.bib                    entries added for this manuscript (checked October 14, 2026)
Only cited entries are written, sorted by key.

    python tools/build_bib.py
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_bib import cited_keys, entries  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

# Missing fields of conference papers in data/references_upt.bib (proceedings records).
COMPLETE = {
    'guo2019astgcn': {'booktitle': 'Proceedings of the AAAI Conference on Artificial Intelligence', 'volume': '33',
                      'pages': '922--929'},
    'song2020stsgcn': {'booktitle': 'Proceedings of the AAAI Conference on Artificial Intelligence', 'volume': '34',
                       'pages': '914--921'},
    'wu2021ignnk': {'booktitle': 'Proceedings of the AAAI Conference on Artificial Intelligence', 'volume': '35',
                    'pages': '4478--4485'},
    'nguyen2022tnp': {'booktitle': 'Proceedings of the 39th International Conference on Machine Learning',
                      'series': 'Proceedings of Machine Learning Research', 'volume': '162', 'pages': '16569--16594'},
    'zheng2015forecasting': {'pages': '2267--2276'},
    'grimit2006crps': {'number': '621C'},
}


def complete(key, text):
    for field, value in COMPLETE.get(key, {}).items():
        if re.search(rf'^\s*{field}\s*=', text, re.M):
            text = re.sub(rf'^(\s*){field}\s*=\s*\{{.*\}},?\s*$', rf'\g<1>{field}={{{value}}},', text, flags=re.M)
        else:
            text = text.rstrip().rstrip('}').rstrip().rstrip(',') + f',\n  {field}={{{value}}}\n}}'
    return text


def main():
    old = entries(ROOT / 'old' / 'references_lifted_cavity_audited.bib')
    upt = entries(ROOT / 'data' / 'references_upt.bib')
    new = entries(ROOT / 'data' / 'references_new.bib')
    out, missing = [], []
    for k in sorted(cited_keys()):
        if k in old:
            out.append(old[k])
        elif k in upt:
            out.append(complete(k, upt[k]))
        elif k in new:
            out.append(new[k])
        else:
            missing.append(k)
    (ROOT / 'references.bib').write_text('\n\n'.join(out) + '\n', encoding='utf-8')
    print(f'wrote {len(out)} entries; missing: {missing}')


if __name__ == '__main__':
    main()
