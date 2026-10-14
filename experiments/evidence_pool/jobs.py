"""Run a list of training jobs with a fixed number of workers; each job writes runs/<name>.out. Finished runs are skipped.

    python jobs.py --workers 2 name1='--model joint --steps 800' name2='...'
"""
import argparse, shlex, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ap = argparse.ArgumentParser(); ap.add_argument('--workers', type=int, default=2); ap.add_argument('--threads', type=int, default=5)
ap.add_argument('jobs', nargs='+'); a = ap.parse_args()


def go(j):
    name, args = j.split('=', 1); out = Path('runs') / name
    if (out / 'model.pt').exists():
        return name, 'skipped'
    with open(f'runs/{name}.out', 'a') as f:
        r = subprocess.run([sys.executable, 'train.py', '--out', str(out), '--threads', str(a.threads), *shlex.split(args)], stdout=f, stderr=subprocess.STDOUT)
    print(name, 'exit', r.returncode, flush=True)


with ThreadPoolExecutor(a.workers) as ex:
    list(ex.map(go, a.jobs))
