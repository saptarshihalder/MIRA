"""Train several networks at once on one GPU; score each on the development windows when it is done.

    python colab/remote_sweep.py --workers 6 --score 2 "name=--model joint --steps 5000 ..." ...
Finished runs are skipped. runs/<name>.out holds the log, results/dev.jsonl the scores, runs/<name>.dev the printed scores.
"""
import argparse, os, shlex, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ap = argparse.ArgumentParser(); ap.add_argument('--workers', type=int, default=6); ap.add_argument('--score', type=int, default=2, help='every k-th development window, 0: none'); ap.add_argument('jobs', nargs='+'); a = ap.parse_args()
Path('runs').mkdir(exist_ok=True); Path('results').mkdir(exist_ok=True)
env = dict(os.environ, OMP_NUM_THREADS='2', MKL_NUM_THREADS='2')


def go(j):
    name, args = j.split('=', 1); out = Path('runs') / name
    if not (out / 'model.pt').exists():
        with open(f'runs/{name}.out', 'a') as f:
            r = subprocess.run([sys.executable, 'train.py', '--out', str(out), '--device', 'cuda', '--threads', '2', *shlex.split(args)], stdout=f, stderr=subprocess.STDOUT, env=env)
        print(name, 'exit', r.returncode, flush=True)
    if a.score and (out / 'model.pt').exists() and not Path(f'runs/{name}.dev').exists():
        with open(f'runs/{name}.dev', 'w') as f:
            subprocess.run([sys.executable, 'devscore.py', '--runs', str(out), '--every', str(a.score), '--device', 'cuda', '--out', 'results/dev.jsonl'], stdout=f, stderr=subprocess.STDOUT, env=env)
        print(name, 'scored', flush=True)


with ThreadPoolExecutor(a.workers) as ex:
    list(ex.map(go, a.jobs))
print('sweep done', flush=True)
