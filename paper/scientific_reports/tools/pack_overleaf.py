"""Pack the files for Overleaf into one JSON file (name -> base64), which the upload helper in the browser unpacks.

    python tools/pack_overleaf.py [output]
"""
import base64, json, re, sys
from pathlib import Path

R = Path(__file__).resolve().parents[1]; out = Path(sys.argv[1]) if len(sys.argv) > 1 else R / 'tools' / 'overleaf.json'
names = ['main.tex', 'supplementary.tex', 'references.bib']
names += sorted({g for n in names[:2] for g in re.findall(r'\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}', (R / n).read_text(encoding='utf-8'))})
out.write_text(json.dumps({n: base64.b64encode((R / n).read_bytes()).decode() for n in names})); print(names, out.stat().st_size, 'bytes')
