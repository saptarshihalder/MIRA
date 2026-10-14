"""All runs behind the figure on Theorem 1: network size against excess loss (8 widths, 3 seeds, 2 kinds) and the exact
floor against the strength of the shared disturbance. Two single-thread workers; results in results/theory/."""
import json, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
H = Path(__file__).resolve().parent; R = H.parent / 'results' / 'theory'; R.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(H))
done = {(d['kind'], d['width'], d['seed'], d['d']) for f in R.glob('floor_nets.jsonl') for d in map(json.loads, open(f))}
jobs = [(k, w, s, 1.) for w in (2, 4, 8, 16, 32, 64, 128, 256) for s in (0, 1, 2) for k in ('sensor', 'lifted')]
jobs += [('sensor', 64, 0, d) for d in (.25, .5, 1.5, 2.)] + [('lifted', 64, 0, d) for d in (.25, .5, 1.5, 2.)]
def go(j):
    if j in done:
        return
    subprocess.run([sys.executable, str(H / 'floor.py'), '--kind', j[0], '--width', str(j[1]), '--seed', str(j[2]), '--d', str(j[3]), '--steps', '2000',
                    '--out', str(R / 'floor_nets.jsonl')], check=True, stdout=subprocess.DEVNULL)
with ThreadPoolExecutor(2) as ex:
    list(ex.map(go, jobs))
from floor_grid import solve
f = R / 'floor_exact.jsonl'; have = {json.loads(l)['d'] for l in open(f)} if f.exists() else set()
for d in (0., .1, .2, .3, .4, .5, .75, 1., 1.25, 1.5, 1.75, 2.):
    if d not in have:
        open(f, 'a').write(json.dumps(solve(1., d, .3)) + '\n')
print('done')
