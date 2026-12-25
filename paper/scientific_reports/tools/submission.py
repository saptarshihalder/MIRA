"""The files to upload: the paper as one .tex file with the references inside it (the journal does not take .bib files), its figures and
the class, all in one flat folder, and the supplement as one PDF. Both papers are compiled and the logs are checked.

    python tools/submission.py <folder> --cls <folder with sn-jnl.cls and sn-nature.bst of the Springer Nature template>
"""
import argparse, re, shutil, subprocess, tempfile
from pathlib import Path

R = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser(); ap.add_argument('out', type=Path); ap.add_argument('--cls', type=Path, required=True); a = ap.parse_args()


def compiled(folder, name):
    r = subprocess.run(['latexmk', '-pdf', '-interaction=nonstopmode', '-halt-on-error', '-no-shell-escape', f'{name}.tex'], cwd=folder, capture_output=True, text=True, errors='replace')
    log = (folder / f'{name}.log').read_text(encoding='latin-1'); w = [l for l in log.splitlines() if re.search(r'Warning|Overfull|^!', l) and 'rerunfilecheck' not in l]
    print(name, '| exit', r.returncode, '| pages', re.findall(r'Output written on .*?\((\d+) pages', log), '| warnings', len(w)); [print('   ', l) for l in w[:10]]
    if r.returncode:
        raise SystemExit(log[-1500:])


a.out.mkdir(parents=True, exist_ok=True)
if any(a.out.iterdir()):
    raise SystemExit(f'{a.out} is not empty')
with tempfile.TemporaryDirectory() as t:
    t = Path(t)
    for f in ('main.tex', 'supplementary.tex', 'references.bib'):
        shutil.copy(R / f, t)
    shutil.copytree(R / 'figures', t / 'figures')
    for f in ('sn-jnl.cls', 'sn-nature.bst'):
        shutil.copy(a.cls / f, t)
    for n in ('main', 'supplementary'):
        compiled(t, n)
    s, b = (t / 'main.tex').read_text(encoding='utf-8'), (t / 'main.bbl').read_text(encoding='utf-8'); k = '\\bibliography{references}'
    if s.count(k) != 1 or '[' + 'floor' in s or '@@' in s:
        raise SystemExit('main.tex is not final')
    s = s.replace(k, b.strip()); figs = sorted(set(re.findall(r'\\includegraphics(?:\[[^\]]*\])?\{figures/([^}]+)\}', s))); s = s.replace('{figures/', '{')
    (a.out / 'main.tex').write_text(s, encoding='utf-8', newline='\n'); shutil.copy(t / 'sn-jnl.cls', a.out)
    for f in figs:
        shutil.copy(t / 'figures' / f, a.out)
    shutil.copy(t / 'supplementary.pdf', a.out / 'Supplementary_Information.pdf'); shutil.copy(t / 'main.pdf', t / 'first.pdf')
    u = t / 'upload'; shutil.copytree(a.out, u); compiled(u, 'main'); shutil.copy(u / 'main.pdf', a.out / 'main.pdf')
    text = lambda p: subprocess.run(['pdftotext', '-layout', p, '-'], capture_output=True, text=True).stdout
    print('same text with the references inside:', text(t / 'first.pdf') == text(u / 'main.pdf'))
print('files:', ', '.join(sorted(p.name for p in a.out.iterdir())))
