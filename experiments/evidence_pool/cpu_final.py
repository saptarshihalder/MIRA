"""The networks of colab/remote_final.py with the same arguments, trained on a processor instead of a graphics card.

    python cpu_final.py [--workers 2] [--only f_]
--val-every only sets how often a checkpoint is written here (with --split full nothing is validated). Finished runs are skipped,
interrupted ones continue from their checkpoint.
"""
import argparse, json, os, re, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent / 'colab'))
from remote_final import BASE, JOBS, JOINT, PLAIN                 # noqa: E402


def go(j):
    name, model, extra, arch = j; out = Path('runs') / name
    if (out / 'model.pt').exists():
        return
    base = BASE.replace('--device cuda', '--device cpu'); extra = re.sub(r'--val-every \d+', '--val-every 200', extra)
    with open(f'runs/{name}.out', 'a') as f:
        for _ in range(3):                                                  # a killed run continues; a failed one is left for the protocol
            r = subprocess.run([sys.executable, 'train.py', '--out', str(out), '--model', model, *base.split(), *extra.split(), '--arch', json.dumps({**(JOINT if model == 'joint' else PLAIN), **arch})],
                               stdout=f, stderr=subprocess.STDOUT, env=dict(os.environ, OMP_NUM_THREADS='2', MKL_NUM_THREADS='2'))
            if r.returncode >= 0:
                break
    print(name, 'exit', r.returncode, flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--workers', type=int, default=2); ap.add_argument('--only', default='f_'); a = ap.parse_args()
    os.chdir(Path(__file__).resolve().parent); Path('runs').mkdir(exist_ok=True)
    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(go, [j for k in a.only.split(',') for j in JOBS if j[0].startswith(k)]))
    print('all done', flush=True)
