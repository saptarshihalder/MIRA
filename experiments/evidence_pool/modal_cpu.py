"""Commands on the processors of Modal, one container with one core for each command; networks and windows come from the volume of modal_run.py.

    python -m modal deploy modal_cpu.py
    python modal_cpu.py <name> "readers.py --net usgs_ny ... --out results/readers/x.npz" "theory/patterns.py ... --out results/theory/y.jsonl"
Files that a command writes below results/ are copied to the volume, its output goes to runs/<name>_<number>.log. The price is added to the
meter of modal_run.py, whose limit holds here too.
"""
import json, os, shutil, subprocess, sys, time, uuid
from pathlib import Path
import modal

CAP, CPU, GIB = 18., 1., 4.; RATE = (.0473 * CPU + .008 * GIB) / 3600         # US dollars per second
app = modal.App('upt-scirep-cpu'); vol = modal.Volume.from_name('upt-scirep'); EP = '/repo/experiments/evidence_pool'
image = (modal.Image.debian_slim(python_version='3.13').pip_install('torch==2.16.0', index_url='https://download.pytorch.org/whl/cpu').pip_install('numpy==2.5.5', 'pandas==3.1.2', 'scikit-learn==1.10.0', 'scipy==1.18.1', 'tabicl==2.2.1')
         .run_commands("python -c \"import numpy as np; from tabicl import TabICLRegressor; X = np.random.rand(20, 3); print(TabICLRegressor(device='cpu').fit(X, X[:, 0]).predict(X[:2]))\""))      # stores the weights of TabICLv2 in the image
if modal.is_local():
    H = Path(__file__).resolve().parent; py = lambda p: p.suffix != '.py' or p.parts[0] in ('runs', 'results', 'scratch')
    image = image.add_local_dir(H, EP, ignore=py).add_local_dir(H.parent / 'lifted_cavity', '/repo/experiments/lifted_cavity', ignore=lambda p: p.suffix != '.py')


@app.function(image=image, volumes={'/vol': vol}, cpu=CPU, memory=int(1024 * GIB), timeout=3600, max_containers=20, scaledown_window=2)
def run(name, i, command, minutes=50):
    t0 = time.time(); f = Path('/vol/meter') / f'{int(t0)}_CPU_{uuid.uuid4().hex[:8]}.json'; before = sum(json.loads(p.read_text())['usd'] for p in f.parent.glob('*.json'))
    if before + 60 * minutes * RATE > CAP:
        raise RuntimeError(f'spending limit: {before:.2f} US dollars so far')
    put = lambda s: (f.write_text(json.dumps(dict(gpu='CPU', minutes=round(s / 60, 1), usd=round((s + 15) * RATE, 4)))), vol.commit()); put(60 * minutes); ep = Path(EP)
    for k in ('runs', 'dev_panels', 'second_panels'):
        if not (ep / k).exists():
            (ep / k).symlink_to(f'/vol/{k}')
    for k in [command[j + 1] for j, x in enumerate(command[:-1]) if x == '--out']:
        (ep / k).parent.mkdir(parents=True, exist_ok=True)
    log = Path(f'/vol/runs/{name}_{i}.log'); env = {**os.environ, 'PYTHONPATH': EP, 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'}
    with open(log, 'w') as o:
        try:
            c = subprocess.run([sys.executable, *command], cwd=EP, stdout=o, stderr=subprocess.STDOUT, env=env, timeout=60 * minutes).returncode
        except subprocess.TimeoutExpired:
            c = 124
    for p in (ep / 'results').rglob('*'):
        if p.is_file() and p.stat().st_mtime > t0:
            q = Path('/vol') / p.relative_to(ep); q.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(p, q)
    put(time.time() - t0); return i, c, round(time.time() - t0), log.read_text()[-300:]


if __name__ == '__main__':
    F = modal.Function.from_name('upt-scirep-cpu', 'run')
    for i, x in enumerate(sys.argv[2:]):
        print('started', i, F.spawn(sys.argv[1], i, x.split()).object_id)
