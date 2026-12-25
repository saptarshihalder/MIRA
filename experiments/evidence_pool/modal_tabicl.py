"""TabICLv2 on one H100 of Modal for the second test (tabicl_second.py); networks, windows and results are on the volume of modal_run.py.

    python -m modal deploy modal_tabicl.py
    python modal_tabicl.py <name> <minutes> "<arguments of tabicl_second.py>" "<arguments>" ...        (eight processes side by side)
The price is added to the meter of modal_run.py.
"""
import json, os, shutil, subprocess, sys, time, uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import modal

CAP, RATE = 19., (4.29 + .0473 * 8 + .008 * 32) / 3600                       # US dollars; the limit of the project is 20
app = modal.App('upt-scirep-tabicl'); vol = modal.Volume.from_name('upt-scirep'); EP = '/repo/experiments/evidence_pool'
image = (modal.Image.debian_slim(python_version='3.13').pip_install('torch==2.16.0', 'numpy==2.5.5', 'pandas==3.1.2', 'scikit-learn==1.10.0', 'scipy==1.18.1', 'tabicl==2.2.1')
         .run_commands("python -c \"import numpy as np; from tabicl import TabICLRegressor; X = np.random.rand(20, 3); print(TabICLRegressor(device='cpu').fit(X, X[:, 0]).predict(X[:2]))\""))      # stores the weights of TabICLv2 in the image
if modal.is_local():
    H = Path(__file__).resolve().parent; py = lambda p: p.suffix != '.py' or p.parts[0] in ('runs', 'results', 'scratch')
    image = image.add_local_dir(H, EP, ignore=py).add_local_dir(H.parent / 'lifted_cavity', '/repo/experiments/lifted_cavity', ignore=lambda p: p.suffix != '.py')


@app.function(image=image, volumes={'/vol': vol}, gpu='H100', cpu=8, memory=32768, timeout=1500, scaledown_window=2)
def run(name, commands, minutes=8):
    t0 = time.time(); f = Path('/vol/meter') / f'{int(t0)}_H100_{uuid.uuid4().hex[:8]}.json'; before = sum(json.loads(p.read_text())['usd'] for p in f.parent.glob('*.json'))
    if before + 60 * minutes * RATE > CAP:
        raise RuntimeError(f'spending limit: {before:.2f} US dollars so far')
    put = lambda s: (f.write_text(json.dumps(dict(gpu='H100', minutes=round(s / 60, 1), usd=round((s + 30) * RATE, 4)))), vol.commit()); put(60 * minutes); ep = Path(EP)
    for k in ('runs', 'second_panels'):
        if not (ep / k).exists():
            (ep / k).symlink_to(f'/vol/{k}')
    env = {**os.environ, 'PYTHONPATH': EP, 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'}; end = t0 + 60 * minutes

    def go(i):
        log = Path(f'/tmp/{name}_{i}.log')
        with open(log, 'w') as o:
            try:
                c = subprocess.run([sys.executable, 'tabicl_second.py', *commands[i]], cwd=EP, stdout=o, stderr=subprocess.STDOUT, env=env, timeout=max(1, end - time.time())).returncode
            except subprocess.TimeoutExpired:
                c = 124
        shutil.copyfile(log, f'/vol/runs/{name}_{i}.log')
        for p in (ep / 'results').rglob('tabicl_*.npz'):
            q = Path('/vol') / p.relative_to(ep); q.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(p, q)
        return i, c, round(time.time() - t0), log.read_text()[-300:]
    with ThreadPoolExecutor(8) as ex:
        r = list(ex.map(go, range(len(commands))))
    put(time.time() - t0); return r


if __name__ == '__main__':
    c = modal.Function.from_name('upt-scirep-tabicl', 'run').spawn(sys.argv[1], [x.split() for x in sys.argv[3:]], int(sys.argv[2])); print('started', c.object_id)
