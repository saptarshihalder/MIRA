"""All networks of the paper, trained on one GPU (PROTOCOL.md, addendum of 24 December 2026).

    python colab/remote_final.py --workers 6 [--only f_,o_,a_]
f_*: final networks, any number of lost sensors in training; o_*: at most one lost sensor; a_*: ablations of the final design,
scored on the development windows only (ablate.py). Finished runs are skipped, interrupted ones continue from their checkpoint.
"""
import argparse, json, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE = '--split full --micro 1 --batch 64 --queries 24 --per-net 600 --reuse 3 --cell 1 --device cuda --threads 2'
JOINT = dict(d=128, layers=4, ff=256, slide=3, sizes=True, pair=True)
PLAIN = dict(d=128, layers=4, ff=256, near=True, pair=True)
JOBS = [(f'f_{m}_s{s}', m, f'--steps 10000 --val-every 1000 --seed {s}', {}) for s in (1, 2, 3) for m in ('joint', 'plain')]
JOBS += [(f'o_{m}_s{s}', m, f'--steps 5000 --val-every 1000 --drop one --seed {s}', {}) for s in (1, 2) for m in ('joint', 'plain')]
JOBS += [('o_joint_lam0_s1', 'joint', '--steps 5000 --val-every 1000 --drop one --lam 0 --seed 1', {})]
A = '--steps 3000 --val-every 1000 --dev --seed 1'
JOBS += [('a_full', 'joint', A, {}), ('a_nopath', 'joint', A, dict(slide=0)), ('a_nosize', 'joint', A, dict(sizes=False)), ('a_norepeat', 'joint', A, dict(use_repeat=False, use_value=False)),
         ('a_nolocal', 'joint', A, dict(use_local=False)), ('a_nopair', 'joint', A, dict(pair=False)), ('a_density', 'joint', A + ' --cell 0', {}),
         ('a_lam0', 'joint', A + ' --lam 0', {}), ('a_plain', 'plain', A, {})]


def go(j):
    name, model, extra, arch = j; out = Path('runs') / name
    if not (out / 'model.pt').exists():
        with open(f'runs/{name}.out', 'a') as f:
            r = subprocess.run([sys.executable, 'train.py', '--out', str(out), '--model', model, *BASE.split(), *extra.split(), '--arch', json.dumps({**(JOINT if model == 'joint' else PLAIN), **arch})],
                               stdout=f, stderr=subprocess.STDOUT, env=dict(os.environ, OMP_NUM_THREADS='2', MKL_NUM_THREADS='2'))
        print(name, 'exit', r.returncode, flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--workers', type=int, default=6); ap.add_argument('--only', default='f_,o_,a_'); a = ap.parse_args()
    Path('runs').mkdir(exist_ok=True); Path('results').mkdir(exist_ok=True); order = a.only.split(',')
    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(go, [j for k in order for j in JOBS if j[0].startswith(k)]))
    if 'a_' in order:
        with open('runs/ablate.log', 'w') as f:
            subprocess.run([sys.executable, 'ablate.py', '--runs', ','.join(j[0] for j in JOBS if j[0].startswith('a_')), '--device', 'cuda', '--out', 'results/ablate.json'], stdout=f, stderr=subprocess.STDOUT)
    print('all done', flush=True)
