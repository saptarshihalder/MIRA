"""Zip the files Overleaf needs to compile the manuscript (no build inputs, no preserved old draft).

    python tools/package_overleaf.py [output.zip]
"""
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ('upt_architecture', 'shared_noise_example', 'pool_fresh', 'crossfit', 'fresh_curves', 'weights')


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'upt_neurocomputing_overleaf.zip'
    files = [ROOT / f for f in ('main.tex', 'references.bib', 'cas-dc.cls', 'cas-sc.cls', 'cas-common.sty',
                                'cas-model2-names.bst', 'cas-model2-names-unsrt.bst')]
    files += sorted((ROOT / 'sections').glob('*.tex')) + sorted((ROOT / 'generated').glob('*.tex'))
    files += [ROOT / 'figures' / f'{f}.pdf' for f in FIGURES]
    with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
        for f in files:
            if not f.exists():
                raise FileNotFoundError(f)
            z.write(f, f.relative_to(ROOT).as_posix())
    print(f'{len(files)} files, {out.stat().st_size // 1024} KB -> {out}')


if __name__ == '__main__':
    main()
