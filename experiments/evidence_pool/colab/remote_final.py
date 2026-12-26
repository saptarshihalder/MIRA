"""All networks of the paper, trained on one GPU (PROTOCOL.md, addendum of 24 December 2026).

    python colab/remote_final.py --workers 6 [--only f_,o_,a_]
f_*: final networks, any number of lost sensors in training; o_*: at most one lost sensor; a_*: ablations of the final design,
scored on the development windows only (ablate.py); r_*: the o runs with other seeds and with longer training, scored on the
development windows only (complete.py). Finished runs are skipped, interrupted ones continue from their checkpoint.
"""
import argparse, json, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE = '--split full --micro 1 --batch 64 --queries 24 --per-net 600 --reuse 3 --cell 1 --device cuda --threads 2'
JOINT = dict(d=128, layers=4, ff=256, slide=3, sizes=True, pair=True)
PLAIN = dict(d=128, layers=4, ff=256, near=True, pair=True)
JOBS = [(f'f_{m}_s{s}', m, f'--steps 10000 --val-every 1000 --seed {s}', {}) for s in (1, 2, 3) for m in ('joint', 'plain')]
A = '--steps 3000 --val-every 1000 --dev --seed 1'
JOBS += [('o_joint', 'joint', A + ' --drop one', {}), ('o_plain', 'plain', A + ' --drop one', {}), ('a_full', 'joint', A, {}), ('a_plain', 'plain', A, {}), ('a_lam0', 'joint', A + ' --lam 0', {}), ('o_joint_lam0', 'joint', A + ' --drop one --lam 0', {}),
         ('a_global', 'joint', A, dict(use_local=False, use_repeat=False, use_value=False)), ('a_vote', 'joint', A, dict(use_local=False, use_repeat=False, use_value=False, G=1, slide=0, sizes=False, vote=True))]
D = '--val-every 1000 --dev --drop one'                            # repetitions of the o runs, added after the scoring: other seeds, longer training
JOBS += [(f'r_{n}_s{s}', m, f'--steps 3000 {D} --seed {s}{x}', {}) for s in (2, 3) for n, m, x in (('joint', 'joint', ''), ('plain', 'plain', ''), ('lam0', 'joint', ' --lam 0'))]
JOBS += [(f'r_{m}_long', m, f'--steps 10000 {D} --seed 1', {}) for m in ('joint', 'plain')]
MOSAIC = dict(mosaic=32, use_repeat=False)                       # development of the second design: mosaic states, a reader of complete rows
JOBS += [(f'n_{k}', 'joint', f'--steps 3000 --val-every 1000 --dev --seed 1 --drop {k}', MOSAIC) for k in ('any', 'one', 'none')] + [('n_reader', 'plain', '--steps 3000 --val-every 1000 --dev --seed 1 --drop none', {})]
TEACH = ' --teacher runs/a_plain+runs/o_plain+runs/n_reader'        # the answer of three networks to the complete row, to be predicted from the surviving readings
JOBS += [('t_two', 'joint', A, dict(MOSAIC, states=2)), ('t_teach', 'joint', A + TEACH, MOSAIC), ('t_plain', 'plain', A + TEACH, {}), ('t_lam3', 'joint', A + ' --lam .3', MOSAIC)]
F2 = '--steps 10000 --val-every 1000 --seed'                       # networks of the second test: writers with mosaic states, and a writer and a reader that never see a failure
JOBS += [(f'g_joint_s{s}', 'joint', f'{F2} {s}', MOSAIC) for s in (1, 2, 3)] + [('h_joint', 'joint', f'{F2} 1 --drop none', MOSAIC), ('h_plain', 'plain', f'{F2} 1 --drop none', {})]

L = '--steps 1000 --val-every 1000 --dev --seed 1 --lr 5e-4 --later --start'                 # further training on windows whose calibration rows come before the queries
JOBS += [('l_joint', 'joint', f'{L} runs/n_any', MOSAIC), ('l_plain', 'plain', f'{L} runs/a_plain', {})]
JOBS += [('b_plain', 'plain', '--steps 3000 --val-every 1000 --dev --seed 1', dict(layers=8))]                       # one matched transformer with about as many weights as UPT
JOBS += [(f'q_plain_s{s}', 'plain', f'--steps 3000 --val-every 1000 --lr 5e-4 --drop none --seed {s} --silent --start runs/f_plain_s{s}', {}) for s in (1, 2)]            # the rivals of the third test: further training on silent faults
JOBS += [(f'w_plain_s{s}', 'plain', f'--steps 3000 --val-every 1000 --lr 5e-4 --drop none --seed {s} --failing --start runs/f_plain_s{s}', {}) for s in (1, 2)]           # item 6 of the third test: the same, with failures that may begin during the calibration
P = '--steps 1000 --val-every 100 --lr 5e-4 --later --seed'                                      # item 9 of the third test: the calibration first. The networks of the paper ran on a processor (--device cpu --threads 1 --micro 8, four at a time)
JOBS += [(f'x_plain_s{s}', 'plain', f'{P} {s} --drop none --failing --start runs/w_plain_s{s}', {}) for s in (1, 2)] + [('p_joint_s1', 'joint', f'{P} 1 --start runs/g_joint_s1', MOSAIC), ('p_plain_s1', 'plain', f'{P} 1 --start runs/f_plain_s1', {})]          # x_: the opponent, trained on failures; p_: UPT, never trained on one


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
            subprocess.run([sys.executable, 'ablate.py', '--runs', 'a_full,a_vote,a_global,a_lam0,a_plain', '--device', 'cuda', '--out', 'results/ablate.json'], stdout=f, stderr=subprocess.STDOUT)
    print('all done', flush=True)
