"""Assemble main.tex and supplementary.tex (one file each, as the template asks) from the parts, fill in the numbers and check the text.

    python tools/build.py [--draft]          --draft marks missing numbers as [name] instead of stopping
"""
import json, re, sys
from pathlib import Path

R = Path(__file__).resolve().parents[1]; draft = '--draft' in sys.argv
MAIN = ['front', 'part_intro', 'part_related', 'part_problem', 'part_model', 'part_theory', 'part_setup', 'part_results', 'part_ablation', 'part_discussion', 'part_limitations', 'part_conclusion', 'part_methods', 'part_methods_end', 'back']
TEXT = MAIN[1:MAIN.index('part_methods')]                                       # the main text in the sense of the word limit
SUPP = ['si_front', 'si_theory', 'si_silent', 'si_theory2', 'si_method', 'si_data', 'si_second', 'si_third', 'si_operation', 'si_snow', 'si_fourth', 'si_results', 'si_earlier', 'si_back']
V = {}
for f in ('values.json', 'text.json'):
    p = R / 'tools' / f
    V.update(json.loads(p.read_text(encoding='utf-8')) if p.exists() else {})
read = lambda n: (R / f'{n}.tex').read_text(encoding='utf-8') if (R / f'{n}.tex').exists() else f'% missing part {n}\n'


def fill(s):
    for _ in range(3):
        s = re.sub(r'@@(\w+)@@', lambda m: str(V[m.group(1)]) if m.group(1) in V else (f'[{m.group(1)}]'.replace('_', '-') if draft else m.group(0)), s)
    return s


def prose(s):
    s = re.sub(r'(?<!\\)%.*', '', s)
    s = re.sub(r'\\begin\{(equation|table|figure|thebibliography)\*?\}.*?\\end\{\1\*?\}', ' ', s, flags=re.S)
    s = re.sub(r'\\(cite|label|ref|eqref|url|email|includegraphics|bibliography)(\[[^\]]*\])?\{[^}]*\}', ' ', s)
    s = re.sub(r'\$[^$]*\$', ' X ', s)
    s = re.sub(r'\\(begin|end)\{[^}]*\}(\[[^\]]*\])?', ' ', s)
    s = re.sub(r'\\[a-zA-Z]+\*?', ' ', s)
    return re.sub(r'[{}~\\]', ' ', s)


words = lambda s: len(re.findall(r"[A-Za-z0-9][A-Za-z0-9,.'\-]*", prose(s)))
tabs = re.findall(r'\\label\{(tab:[^}]+)\}', fill('\n'.join(read(p) for p in SUPP)))                 # Supplementary Tables in the order of their numbers
V |= {'num_' + t[6:].replace('-', '_'): str(i) for i, t in enumerate(tabs, 1) if t.startswith('tab:s-')}                       # tab:s-pairs -> num_pairs, for the main text
V |= {'sec_' + l: str(i) for i, l in enumerate(re.findall(r'\\section\{[^\n]*\}\\label\{sn:([^}]+)\}', '\n'.join(read(p) for p in SUPP)), 1)}     # numbers of the sections of the Supplementary Note, for the main text
V |= {'num_' + l.replace('-', '_') + '_cor': str(i) for i, l in enumerate(re.findall(r'\\begin\{corollary\}(?:\[[^\]]*\])?\\label\{cor:s-([^}]+)\}', '\n'.join(read(p) for p in SUPP)), 1)}     # numbers of the corollaries, for the main text
bib = set(re.findall(r'@\w+\{([^,]+),', (R / 'references.bib').read_text(encoding='utf-8')))
bad = []
for out, parts in (('main', MAIN), ('supplementary', SUPP)):
    s = fill('\n'.join(read(p).rstrip() + '\n' for p in parts))
    (R / f'{out}.tex').write_text(s, encoding='utf-8', newline='\n')
    lab = re.findall(r'\\label\{([^}]+)\}', s); refs = set(re.findall(r'\\(?:eq)?ref\{([^}]+)\}', s))
    cites = {c.strip() for m in re.findall(r'\\cite\{([^}]+)\}', s) for c in m.split(',')}
    chk = {'unfilled': sorted(set(re.findall(r'@@(\w+)@@', s))), 'double labels': sorted({l for l in lab if lab.count(l) > 1}), 'undefined refs': sorted(refs - set(lab)), 'unknown citations': sorted(cites - bib)}
    p = prose(s[s.find('\\maketitle'):])
    chk['first person singular or second person'] = sorted(set(re.findall(r'\b(?:I|my|your|you)\b', p)))
    chk['question marks'] = [p[max(0, i - 40):i + 1].replace('\n', ' ') for i in [m.start() for m in re.finditer(r'\?', p)]]
    chk['unnumbered equations'] = len(re.findall(r'(?<!\\)\\\[|\$\$|\\begin\{(?:align|equation|gather)\*\}|\\nonumber|\\notag', s))
    chk['missing figures'] = [g for g in re.findall(r'\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}', s) if not (R / g).exists()]
    for k, v in chk.items():
        if v:
            bad.append((out, k, v))
    if out == 'main':
        unc = bib - cites; supp_c = {c.strip() for m in re.findall(r'\\cite\{([^}]+)\}', '\n'.join(read(q) for q in SUPP)) for c in m.split(',')}
        print('abstract words', words(fill('@@abstract@@')), '| title words', len(fill('@@title@@').split()),
              '| main text words', {q: words(fill(read(q))) for q in TEXT}, 'sum', sum(words(fill(read(q))) for q in TEXT), '| methods', words(read('part_methods')) + words(read('part_methods_end')),
              '| figures', s.count('\\begin{figure'), 'tables', s.count('\\begin{table'), '| cited', len(cites), 'cited in neither file', sorted(unc - supp_c))
        for c in re.findall(r'\\caption\{(?!\\label)(.*?)\}\s*\\label', s, flags=re.S):
            n = words(c)
            if n > 350:
                bad.append(('main', 'long legend', n))
for b in bad:
    print('CHECK', *b)
print('ok' if not bad else f'{len(bad)} findings')
