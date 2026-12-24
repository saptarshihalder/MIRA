"""The single scoring of the test windows (PROTOCOL.md, addendum), all seven panels, on one GPU.

    python colab/remote_score.py [--part main,curve,floor,atlas]
"""
import argparse, subprocess, sys, time
from pathlib import Path
import data
from analyze import files

ap = argparse.ArgumentParser(); ap.add_argument('--part', default='main,curve,floor,atlas'); ap.add_argument('--device', default='cuda'); a = ap.parse_args(); t0 = time.time()
F = lambda m, k='f', s=(1, 2, 3): ','.join(f'runs/{k}_{m}_s{i}' for i in s); G = ['--device', a.device, '--chunk', '40' if a.device == 'cuda' else '16', '--top', '512']


def run(script, *x):
    r = subprocess.run([sys.executable, script, *x], capture_output=True, text=True); print(r.stdout.strip() if r.returncode == 0 else (r.stdout + r.stderr)[-3000:], f'[{time.time() - t0:.0f}s]', flush=True)


for part in a.part.split(','):
    for n in data.NETS:
        p = str(files(n)[1])
        if part == 'main':
            run('evaluate.py', '--panel', p, '--runs', F('joint'), '--name', 'upt', '--out', 'results/test', '--cf', '4', '--each', *G)
            run('evaluate.py', '--panel', p, '--runs', F('plain'), '--name', 'plain', '--out', 'results/test', '--cf', '4', '--each', *G)
            run('evaluate.py', '--panel', p, '--runs', 'closed', '--name', 'closed', '--out', 'results/test', '--cf', '4', *G)
        if part == 'curve':
            for name, r in ((k, f'runs/{k}') for k in ('o_joint', 'o_plain', 'a_full', 'a_plain')):
                run('evaluate.py', '--panel', p, '--runs', r, '--name', name, '--out', 'results/curve', '--curve', *G)
        if part == 'floor':
            for f in ('3e-4', '3e-3'):
                run('evaluate.py', '--panel', p, '--runs', F('joint'), '--name', f'upt{f}', '--floor', f, '--out', 'results/floor', *G)
        if part == 'atlas':
            run('atlas.py', '--panel', p, '--runs', F('joint'), '--out', 'results/atlas', '--every', '6', '--device', a.device)
print('scoring done', flush=True)
