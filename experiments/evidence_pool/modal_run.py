"""The steps of steps.sh on one GPU of Modal. The state is kept on a volume, so a stopped container continues where it was.

    MIRA_GPU=A100-40GB python -m modal deploy modal_run.py       (the application is named after its GPU)
    MIRA_GPU=A100-40GB python modal_run.py probe|start|status|timing|fetch
"""
import json, os, shutil, subprocess, sys, threading, time
from pathlib import Path
import modal

GPU = os.environ.get('MIRA_GPU', 'A100-40GB'); APP = 'upt-scirep-' + GPU.lower(); REPO, WORK, VOL = Path('/repo'), Path('/tmp/work'), Path('/vol')
vol = modal.Volume.from_name('upt-scirep', create_if_missing=True); app = modal.App(APP)
image = (modal.Image.debian_slim(python_version='3.13').pip_install('torch==2.16.0', 'numpy==2.5.5', 'pandas==3.1.2', 'scikit-learn==1.10.0', 'scipy==1.18.1').env({'MIRA_GPU': GPU}))
if modal.is_local():
    HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
    code = lambda p: not (p.suffix in ('.py', '.sh') or p.name.startswith('devcf_')) or p.parts[0] in ('runs', 'results', 'scratch')
    image = image.add_local_dir(HERE, '/repo/experiments/evidence_pool', ignore=code).add_local_dir(ROOT / 'experiments' / 'lifted_cavity', '/repo/experiments/lifted_cavity', ignore=lambda p: p.suffix != '.py')
    for d in ('data_snapshots/v16', 'data_snapshots/v17', 'artifacts/v13_tabpfn35', 'artifacts/v15_tabpfn35_cf4', 'artifacts/v16_tabpfn35', 'artifacts/v17_tabpfn35'):
        image = image.add_local_dir(ROOT / d, f'/repo/{d}')


def prepare():
    """A writable copy of the code with the saved state of the volume."""
    ep = WORK / 'experiments' / 'evidence_pool'
    if not ep.exists():
        shutil.copytree(REPO / 'experiments', WORK / 'experiments')
        for d in ('data_snapshots', 'artifacts'):
            (WORK / d).symlink_to(REPO / d)
    for k in ('runs', 'results'):
        (ep / k).mkdir(exist_ok=True)
        if (VOL / k).exists():
            shutil.copytree(VOL / k, ep / k, dirs_exist_ok=True)
    return ep


def save(ep, seen):
    """Copy new and changed files of runs/ and results/ to the volume."""
    for p in [p for k in ('runs', 'results') for p in (ep / k).rglob('*') if p.is_file() and p.suffix not in ('.tmp', '.part')]:
        s = p.stat(); key = (s.st_size, s.st_mtime_ns)
        if seen.get(p) != key:
            q = VOL / p.relative_to(ep); q.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(p, f'{q}.part'); os.replace(f'{q}.part', q); seen[p] = key
    vol.commit()


@app.function(image=image, gpu=GPU, cpu=8, memory=40960, volumes={str(VOL): vol}, timeout=5 * 3600, max_containers=1)
def steps():
    ep = prepare(); seen, stop = {}, threading.Event()

    def loop():
        while not stop.wait(60):
            try:
                save(ep, seen)
            except Exception as e:
                print('not saved this time:', repr(e), flush=True)
    t = threading.Thread(target=loop, daemon=True); t.start()
    with open(ep / 'runs' / 'steps.out', 'a') as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} UTC, {subprocess.run(['nvidia-smi', '-L'], capture_output=True, text=True).stdout}"); f.flush()
        r = subprocess.run(['bash', 'steps.sh'], cwd=ep, env=dict(os.environ, DEVICE='cuda', PYTHON=sys.executable), stdout=f, stderr=subprocess.STDOUT)
    stop.set(); t.join(); save(ep, seen)
    return dict(code=r.returncode, log=(ep / 'runs' / 'steps.out').read_text()[-1500:])


@app.function(image=image, gpu='L4', cpu=4, memory=16384, volumes={str(VOL): vol}, timeout=3600)
def timing():
    """Computing time on an L4, the graphics card on which TabPFN-3.5 was timed."""
    ep = prepare(); f = lambda m: ','.join(f'runs/f_{m}_s{i}' for i in (1, 2, 3))
    r = subprocess.run([sys.executable, 'timing.py', '--joint', f('joint'), '--plain', f('plain'), '--out', 'results/timing_gpu.json', '--device', 'cuda', '--job'], cwd=ep, capture_output=True, text=True)
    if r.returncode == 0:
        (VOL / 'results').mkdir(exist_ok=True); shutil.copyfile(ep / 'results' / 'timing_gpu.json', VOL / 'results' / 'timing_gpu.json'); vol.commit()
    return dict(code=r.returncode, log=(r.stdout + r.stderr)[-1500:])


@app.function(image=image, gpu=GPU, cpu=8, memory=40960, volumes={str(VOL): vol}, timeout=900)
def probe(seconds=60):
    """Seconds per step of the six final trainings side by side; nothing is saved."""
    ep = prepare(); sys.path.insert(0, str(ep / 'colab')); sys.path.insert(0, str(ep)); from remote_final import BASE, JOBS, JOINT, PLAIN; P = []
    for name, model, extra, arch in [j for j in JOBS if j[0].startswith('f_')]:
        P.append(subprocess.Popen([sys.executable, 'colab/bench.py', str(seconds), name, '--out', f'/tmp/{name}', '--model', model, *BASE.split(), *extra.replace('--val-every 1000', '--val-every 1').split(), '--arch', json.dumps(JOINT if model == 'joint' else PLAIN)],
                                  cwd=ep, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=dict(os.environ, OMP_NUM_THREADS='2', MKL_NUM_THREADS='2')))
    time.sleep(seconds); smi = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.used,memory.total,utilization.gpu', '--format=csv,noheader'], capture_output=True, text=True).stdout.strip()
    return smi + '\n' + '\n'.join(p.communicate()[0].strip().splitlines()[-1][:300] for p in P)


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd in ('probe', 'start', 'timing'):
        c = modal.Function.from_name(APP, {'start': 'steps'}.get(cmd, cmd)).spawn(); print(cmd, APP, c.object_id)
    if cmd == 'status':
        for p in sorted(vol.listdir('runs', recursive=True), key=lambda e: e.path):
            if p.path.endswith('steps.out') or (p.path.endswith('.out') and '/' not in p.path[5:]):
                print(p.path, '|', ' / '.join(b''.join(vol.read_file(p.path)).decode(errors='replace').strip().splitlines()[-1:])[:150])
    if cmd == 'fetch':
        for k in ('runs', 'results'):
            subprocess.run([sys.executable, '-m', 'modal', 'volume', 'get', '--force', 'upt-scirep', k, sys.argv[2]], check=True)
