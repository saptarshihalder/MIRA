"""The steps of steps.sh on one GPU of Modal. The state is kept on a volume, so a stopped container continues where it was.
Every container adds its price to a meter on the volume, and all work stops when the sum reaches CAP.

    MIRA_GPU=A100-40GB python -m modal deploy modal_run.py       (the application is named after its GPU)
    MIRA_GPU=A100-40GB python modal_run.py probe|start|status|timing|fetch
    MIRA_GPU=L4 python modal_run.py more <name> "script.py --option value" "other.py ..."
"""
import json, os, shutil, signal, subprocess, sys, threading, time, uuid
from pathlib import Path
import modal

GPU = os.environ.get('MIRA_GPU', 'A100-40GB'); APP = 'upt-scirep-' + GPU.lower(); REPO, WORK, VOL = Path('/repo'), Path('/tmp/work'), Path('/vol')
vol = modal.Volume.from_name('upt-scirep', create_if_missing=True); app = modal.App(APP)
CAP = 18.                                                         # US dollars of all containers together; the limit of the project is 20, the rest is for start-up and idle seconds
PRICE = {'L4': .74, 'A10': .99, 'L40S': 1.99, 'A100-40GB': 2.19, 'RTX-PRO-6000': 3.39, 'H100': 4.29}                # per hour, 25 December 2026; .0473 per core, .008 per GiB
image = (modal.Image.debian_slim(python_version='3.13').pip_install('torch==2.16.0', 'numpy==2.5.5', 'pandas==3.1.2', 'scikit-learn==1.10.0', 'scipy==1.18.1').env({'MIRA_GPU': GPU}))
if modal.is_local():
    HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
    code = lambda p: not (p.suffix in ('.py', '.sh') or p.name.startswith('devcf_')) or p.parts[0] in ('runs', 'results', 'scratch')
    image = image.add_local_dir(HERE, '/repo/experiments/evidence_pool', ignore=code).add_local_dir(ROOT / 'experiments' / 'lifted_cavity', '/repo/experiments/lifted_cavity', ignore=lambda p: p.suffix != '.py')
    for d in ('data_snapshots/v16', 'data_snapshots/v17', 'artifacts/v13_tabpfn35', 'artifacts/v15_tabpfn35_cf4', 'artifacts/v16_tabpfn35', 'artifacts/v17_tabpfn35'):
        image = image.add_local_dir(ROOT / d, f'/repo/{d}')


class Meter:
    """Price of this container, written to the volume next to that of all containers before it."""

    def __init__(self, gpu, cpu, gib, reserve=0):
        self.gpu, self.rate, self.t0 = gpu, (PRICE[gpu] + .0473 * cpu + .008 * gib) / 3600, time.time(); self.file = VOL / 'meter' / f'{int(self.t0)}_{gpu}_{uuid.uuid4().hex[:8]}.json'
        self.file.parent.mkdir(parents=True, exist_ok=True); self.before = sum(json.loads(p.read_text())['usd'] for p in self.file.parent.glob('*.json'))
        if self.before >= CAP:
            raise RuntimeError(f'spending limit reached: {self.before:.2f} US dollars')
        self.file.write_text(json.dumps(dict(gpu=gpu, minutes=reserve / 60, usd=round((reserve + 30) * self.rate, 4)))); vol.commit()     # the whole time limit, until the true time is known

    def total(self):
        usd = (time.time() - self.t0 + 30) * self.rate                                      # 30 s for the start of the container
        self.file.write_text(json.dumps(dict(gpu=self.gpu, minutes=round((time.time() - self.t0) / 60, 1), usd=round(usd, 4)))); return self.before + usd


EVERY = 60


def prepare():
    """A writable copy of the code with the saved state of the volume and the windows of the second test (second.py), which are uploaded to it."""
    ep = WORK / 'experiments' / 'evidence_pool'
    if not ep.exists():
        shutil.copytree(REPO / 'experiments', WORK / 'experiments')
        for d in ('data_snapshots', 'artifacts'):
            (WORK / d).symlink_to(REPO / d)
    for k in ('runs', 'results', 'second_panels'):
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


@app.function(image=image, gpu=GPU, cpu=8, memory=40960, volumes={str(VOL): vol}, timeout=6 * 3600, max_containers=1, scaledown_window=5)
def steps():
    ep = prepare(); seen, stop, meter = {}, threading.Event(), Meter(GPU, 8, 40)
    with open(ep / 'runs' / 'steps.out', 'a') as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} UTC, {subprocess.run(['nvidia-smi', '-L'], capture_output=True, text=True).stdout}"); f.flush()
        job = subprocess.Popen(['bash', 'steps.sh'], cwd=ep, env=dict(os.environ, DEVICE='cuda', PYTHON=sys.executable), stdout=f, stderr=subprocess.STDOUT, start_new_session=True)

        def loop():
            while not stop.wait(EVERY):
                usd = CAP                                         # a meter that cannot be read counts as a full one
                try:
                    usd = meter.total(); save(ep, seen)
                except Exception as e:
                    print('not saved this time:', repr(e), flush=True)
                if usd >= CAP:
                    f.write(f'STOPPED at the spending limit, {usd:.2f} US dollars\n'); f.flush(); os.killpg(job.pid, signal.SIGTERM); return
        t = threading.Thread(target=loop, daemon=True); t.start(); job.wait(); stop.set(); t.join()
    meter.total(); save(ep, seen)
    return dict(code=job.returncode, log=(ep / 'runs' / 'steps.out').read_text()[-1500:])


@app.function(image=image, gpu='L4', cpu=4, memory=16384, volumes={str(VOL): vol}, timeout=3600, scaledown_window=5)
def timing():
    """Computing time on an L4, the graphics card on which TabPFN-3.5 was timed."""
    ep = prepare(); meter = Meter('L4', 4, 16, 3600); f = lambda m: ','.join(f'runs/f_{m}_s{i}' for i in (1, 2, 3))
    r = subprocess.run([sys.executable, 'timing.py', '--joint', f('joint'), '--plain', f('plain'), '--out', 'results/timing_gpu.json', '--device', 'cuda', '--job'], cwd=ep, capture_output=True, text=True)
    if r.returncode == 0:
        (VOL / 'results').mkdir(exist_ok=True); shutil.copyfile(ep / 'results' / 'timing_gpu.json', VOL / 'results' / 'timing_gpu.json')
    meter.total(); vol.commit()
    return dict(code=r.returncode, log=(r.stdout + r.stderr)[-1500:])


@app.function(image=image, gpu=GPU, cpu=8, memory=40960, volumes={str(VOL): vol}, timeout=3600, scaledown_window=5)
def more(name, commands, minutes=50):
    """Further commands after the scoring (checks and additions), one after the other: each is the list of arguments of one Python call.
    Output in runs/<name>.log. The price of the whole time limit is on the meter from the start."""
    ep = prepare(); meter, end, code = Meter(GPU, 8, 40, 60 * minutes), time.time() + 60 * minutes, 0
    seen = {p: (p.stat().st_size, p.stat().st_mtime_ns) for k in ('runs', 'results') for p in (ep / k).rglob('*') if p.is_file()}      # another container may be writing newer versions
    with open(ep / 'runs' / f'{name}.log', 'w') as f:
        for c in commands:
            t = time.time(); f.write('>> ' + ' '.join(c) + '\n'); f.flush()
            try:
                code = subprocess.run([sys.executable, *c], cwd=ep, stdout=f, stderr=subprocess.STDOUT, timeout=max(1, end - time.time()), env=dict(os.environ, PYTHONPATH=str(ep))).returncode
            except subprocess.TimeoutExpired:
                code = 124
            f.write(f'<< exit {code}, {time.time() - t:.0f} s\n'); f.flush(); save(ep, seen)
            if code:
                break
    meter.total(); save(ep, seen); return dict(code=code, log=(ep / 'runs' / f'{name}.log').read_text()[-1500:])


@app.function(image=image, gpu=GPU, cpu=8, memory=40960, volumes={str(VOL): vol}, timeout=600, scaledown_window=5)
def probe(seconds=60):
    """Seconds per step of the six final trainings side by side; nothing but the meter is saved."""
    ep = prepare(); meter = Meter(GPU, 8, 40, 600); sys.path.insert(0, str(ep / 'colab')); sys.path.insert(0, str(ep)); from remote_final import BASE, JOBS, JOINT, PLAIN; P = []
    for name, model, extra, arch in [j for j in JOBS if j[0].startswith('f_')]:
        P.append(subprocess.Popen([sys.executable, 'colab/bench.py', str(seconds), name, '--out', f'/tmp/{name}', '--model', model, *BASE.split(), *extra.replace('--val-every 1000', '--val-every 1').split(), '--arch', json.dumps(JOINT if model == 'joint' else PLAIN)],
                                  cwd=ep, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=dict(os.environ, OMP_NUM_THREADS='2', MKL_NUM_THREADS='2')))
    time.sleep(seconds); smi = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.used,memory.total,utilization.gpu', '--format=csv,noheader'], capture_output=True, text=True).stdout.strip()
    out, end = [smi], time.time() + 180
    for p in P:
        try:
            out.append((p.communicate(timeout=max(1, end - time.time()))[0].strip().splitlines() or ['no output'])[-1][:300])
        except subprocess.TimeoutExpired:
            p.kill(); out.append('no result in time')
    meter.total(); vol.commit(); return '\n'.join(out)


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd in ('probe', 'start', 'timing'):
        c = modal.Function.from_name(APP, {'start': 'steps'}.get(cmd, cmd)).spawn(); print(cmd, APP, c.object_id)
    if cmd == 'more':
        c = modal.Function.from_name(APP, 'more').spawn(sys.argv[2], [x.split() for x in sys.argv[3:]]); print(cmd, APP, c.object_id)
    if cmd == 'status':
        spent = [json.loads(b''.join(vol.read_file(e.path))) for e in vol.listdir('meter')]; print(f"spent {sum(x['usd'] for x in spent):.2f} US dollars", [(x['gpu'], x['minutes'], round(x['usd'], 2)) for x in spent])
        for p in sorted(vol.listdir('runs', recursive=True) if any(e.path == 'runs' for e in vol.listdir('/')) else [], key=lambda e: e.path):
            if p.path.endswith('steps.out') or (p.path.endswith('.out') and '/' not in p.path[5:]):
                print(p.path, '|', ' / '.join(b''.join(vol.read_file(p.path)).decode(errors='replace').strip().splitlines()[-1:])[:150])
    if cmd == 'fetch':
        for k in ('runs', 'results'):
            subprocess.run([sys.executable, '-m', 'modal', 'volume', 'get', '--force', 'upt-scirep', k, sys.argv[2]], check=True)
