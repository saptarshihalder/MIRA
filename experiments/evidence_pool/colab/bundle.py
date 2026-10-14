"""Pack the code of this folder for Google Colab (it is not pushed anywhere).

    python colab/bundle.py        -> colab/bundle.tgz, uploaded to /content of the runtime and unpacked by the notebook cell
Data and stored TabPFN-3.5 outputs come from the public repository (sparse clone, see the first cell of colab/upt_gpu.ipynb).
"""
import sys, tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
files = sorted([p for p in HERE.glob('*.py')] + [p for p in (HERE / 'theory').glob('*.py')] + [p for p in (HERE / 'colab').glob('remote*.py')] + ([p for p in (HERE / 'dev_panels').glob('devcf_*.npz')] if '--masks' in sys.argv else []))
out = HERE / 'colab' / 'bundle.tgz'
with tarfile.open(out, 'w:gz', compresslevel=9) as t:
    for p in files:
        t.add(p, arcname=str(p.relative_to(HERE)).replace('\\', '/'))
print(len(files), 'files', out.stat().st_size, 'bytes')
