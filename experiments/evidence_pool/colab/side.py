"""Several Python commands side by side on one machine, separated by ++ ; the output of each goes to runs/<its --out name>.out.

    python colab/side.py critic.py --out runs/c_a ... ++ critic.py --out runs/c_b ...
"""
import os, subprocess, sys, time
from pathlib import Path

jobs, part = [], []
for x in sys.argv[1:] + ['++']:
    if x == '++':
        jobs.append(part); part = []
    else:
        part.append(x)
Path('runs').mkdir(exist_ok=True); t0 = time.time(); P = []
for j in jobs:
    name = Path(j[j.index('--out') + 1]).stem
    P.append((name, subprocess.Popen([sys.executable, *j], stdout=open(f'runs/{name}.out', 'a'), stderr=subprocess.STDOUT, env=dict(os.environ, OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', PYTHONPATH=os.getcwd()))))
bad = 0
for name, p in P:
    c = p.wait(); bad |= c; print(name, 'exit', c, f'{time.time() - t0:.0f}s', flush=True)
sys.exit(1 if bad else 0)
