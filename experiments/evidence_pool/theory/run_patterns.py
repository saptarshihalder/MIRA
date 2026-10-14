"""All runs behind the figure on Theorems 2 and 3 (3 seeds each); one single-thread worker; results/theory/patterns.jsonl."""
import json, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
H = Path(__file__).resolve().parent; R = H.parent / 'results' / 'theory'; R.mkdir(parents=True, exist_ok=True); F = R / 'patterns.jsonl'
done = {(d['model'], d['train'], d['seed']) for d in map(json.loads, open(F)) if d['step'] == 6000} if F.exists() else set()
jobs = [(m, t, s) for s in (0, 1, 2) for m, t in (('joint', 'one+'), ('plain', 'one'), ('joint', 'one'), ('joint', 'all'), ('plain', 'all'))]
def go(j):
    if j not in done:
        subprocess.run([sys.executable, str(H / 'patterns.py'), '--model', j[0], '--train', j[1], '--seed', str(j[2]), '--steps', '6000', '--track', '--out', str(F)],
                       check=True, stdout=subprocess.DEVNULL)
with ThreadPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 1) as ex:
    list(ex.map(go, jobs))
print('done')
