"""List the citation keys of the manuscript and where each bibliography entry comes from.

    python tools/check_bib.py
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CITE = re.compile(r'\\cite[pt]?\{([^}]*)\}')
KEY = re.compile(r'^@\w+\{([^,]+),', re.M)


def cited_keys():
    out = set()
    for f in list((ROOT / 'sections').glob('*.tex')) + [ROOT / 'main.tex']:
        for m in CITE.finditer(f.read_text(encoding='utf-8')):
            out |= {k.strip() for k in m.group(1).split(',')}
    return out


def entries(path):
    """Map key -> full entry text."""
    text = Path(path).read_text(encoding='utf-8')
    starts = [m.start() for m in re.finditer(r'^@', text, re.M)] + [len(text)]
    out = {}
    for a, b in zip(starts, starts[1:]):
        chunk = text[a:b].strip()
        m = KEY.match(chunk)
        if m:
            out[m.group(1).strip()] = chunk
    return out


if __name__ == '__main__':
    cited = cited_keys()
    old = entries(ROOT / 'old' / 'references_lifted_cavity_audited.bib')
    upt = entries(ROOT / 'data' / 'references_upt.bib')
    new = entries(ROOT / 'data' / 'references_new.bib') if (ROOT / 'data' / 'references_new.bib').exists() else {}
    print('cited:', len(cited))
    print('from the audited bibliography:', sorted(cited & set(old)))
    print('from the UPT bibliography:', sorted((cited - set(old)) & set(upt)))
    print('from the new entries:', sorted((cited - set(old) - set(upt)) & set(new)))
    print('MISSING:', sorted(cited - set(old) - set(upt) - set(new)))
