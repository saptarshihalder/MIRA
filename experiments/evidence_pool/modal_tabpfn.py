"""TabPFN-3.5 on one L4 of Modal for the second and the third test; networks and results are on the volume of modal_run.py.

    python -m modal deploy modal_tabpfn.py
    python modal_tabpfn.py <name> <minutes at most> "tabpfn_third.py <arguments>" "<program> <arguments>" ...        (up to four processes side by side)
The licence token of TabPFN-3.5 comes from a secret of the workspace. The price is added to the meter of modal_run.py, whose limit holds here too.
"""
import json, os, shutil, subprocess, sys, time, uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import modal

CAP, RATE = 22.8, (.74 + .0473 * 4 + .008 * 12) / 3600                       # US dollars; L4 with 4 cores and 12 GiB
app = modal.App('upt-scirep-tabpfn'); vol = modal.Volume.from_name('upt-scirep'); EP = '/repo/experiments/evidence_pool'
image = modal.Image.debian_slim(python_version='3.11').pip_install('tabpfn==9.1.0', 'numpy', 'pandas', 'scipy', 'scikit-learn')
if modal.is_local():
    H = Path(__file__).resolve().parent; py = lambda p: p.suffix != '.py' or p.parts[0] in ('runs', 'results', 'scratch')
    image = image.add_local_dir(H, EP, ignore=py).add_local_dir(H.parent / 'lifted_cavity', '/repo/experiments/lifted_cavity', ignore=lambda p: p.suffix != '.py')
    for k in ('third_panels', 'dev_third_panels'):
        image = image.add_local_dir(H / k, f'{EP}/{k}', ignore=lambda p: p.suffix != '.pt' or 'certificate' in p.parts)


@app.function(image=image, volumes={'/vol': vol}, secrets=[modal.Secret.from_name('custom-secret')], gpu='L4', cpu=4, memory=12288, timeout=1500, scaledown_window=2)
def run(name, commands, minutes):
    t0 = time.time(); f = Path('/vol/meter') / f'{int(t0)}_L4_{uuid.uuid4().hex[:8]}.json'; before = sum(json.loads(p.read_text())['usd'] for p in f.parent.glob('*.json'))
    if before + 60 * minutes * RATE > CAP:
        raise RuntimeError(f'spending limit: {before:.2f} US dollars so far')
    put = lambda s: (f.write_text(json.dumps(dict(gpu='L4', minutes=round(s / 60, 1), usd=round((s + 30) * RATE, 4)))), vol.commit()); put(60 * minutes)
    for k in ('runs', 'dev_panels', 'second_panels'):
        if not Path(f'{EP}/{k}').exists():
            Path(f'{EP}/{k}').symlink_to(f'/vol/{k}')
    env = {**os.environ, 'TABPFN_TOKEN': (os.environ.get('tabpfn_auth') or os.environ.get('TABPFN_TOKEN') or '').strip(), 'TABPFN_MODEL_CACHE_DIR': '/vol/tabpfn', 'OMP_NUM_THREADS': '2', 'PYTHONPATH': EP}; end = t0 + 60 * minutes

    def go(i):
        log = Path(f'/vol/runs/{name}_{i}.log')
        with open(log, 'w') as o:
            try:
                c = subprocess.run([sys.executable, *commands[i]], cwd=EP, stdout=o, stderr=subprocess.STDOUT, env=env, timeout=max(1, end - time.time())).returncode
            except subprocess.TimeoutExpired:
                c = 124
        return i, c, log.read_text()[-600:]
    with ThreadPoolExecutor(4) as ex:
        r = list(ex.map(go, range(len(commands))))
    for p in Path(f'{EP}/results').rglob('*.*'):
        if p.suffix in ('.npz', '.json') and p.stat().st_mtime > t0:
            q = Path('/vol') / p.relative_to(EP); q.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(p, q)
    put(time.time() - t0); return r


if __name__ == '__main__':
    c = modal.Function.from_name('upt-scirep-tabpfn', 'run').spawn(sys.argv[1], [x.split() for x in sys.argv[3:]], float(sys.argv[2])); print('started', c.object_id)
