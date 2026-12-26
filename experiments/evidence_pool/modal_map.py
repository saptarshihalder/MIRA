"""Many commands at once on the processors of Modal: one container with one thread for each command. Windows and networks are taken along
from this folder; whatever a command writes to the folder @ comes back here. No graphics processor, no change of the programs.

    python -m modal deploy modal_map.py
    python modal_map.py <folder for the files> <limit in US dollars for this call> < commands.txt        (one command per line, for example:
    groups_third.py --panels third_panels --out @ --nets us_wave --part 0/8)
The commands still running are stopped when their price reaches the limit; the price is added to the meter of modal_run.py, and nothing
starts if the sum on the meter and the limit of the call exceed CAP.
"""
import json, os, subprocess, sys, tempfile, time, uuid
from pathlib import Path
import modal

CAP = 22.8                                                                      # US dollars of everything on the meter; the limit of the project is 23 since 26 December 2026, 23:44 (IST)
CPU, GIB = .5, 1.25; RATE = (.0473 * CPU + .008 * GIB) / 3600                  # US dollars per second of one container (half a core is one thread)
app = modal.App('upt-scirep-map'); EP = '/repo/experiments/evidence_pool'
RUNS = 'g_joint_s1 f_plain_s1 f_plain_s2 q_plain_s1 q_plain_s2 w_plain_s1 w_plain_s2 u_joint u_plain x_plain_s1 x_plain_s2 y_plain_s1 y_plain_s2'.split()
image = (modal.Image.debian_slim(python_version='3.13').pip_install('torch==2.16.0', index_url='https://download.pytorch.org/whl/cpu').pip_install('numpy==2.5.5', 'pandas==3.1.2', 'scikit-learn==1.10.0', 'scipy==1.18.1', 'tabicl==2.2.1')
         .run_commands("python -c \"import numpy as np; from tabicl import TabICLRegressor; X = np.random.rand(20, 3); print(TabICLRegressor(device='cpu').fit(X, X[:, 0]).predict(X[:2]))\""))      # the image of modal_cpu.py
if modal.is_local():
    H = Path(__file__).resolve().parent; image = image.add_local_dir(H, EP, ignore=lambda p: p.suffix != '.py' or p.parts[0] in ('runs', 'results', 'scratch')).add_local_dir(H.parent / 'lifted_cavity', '/repo/experiments/lifted_cavity', ignore=lambda p: p.suffix != '.py').add_local_dir(H.parents[1] / 'data_snapshots' / 'lab', '/repo/data_snapshots/lab')
    for d in ('third_panels', 'later_third_panels', 'dev_third_panels'):
        image = image.add_local_dir(H / d, f'{EP}/{d}')
    for r in RUNS:
        if (H / 'runs' / r / 'model.pt').exists():
            image = image.add_local_file(H / 'runs' / r / 'model.pt', f'{EP}/runs/{r}/model.pt')


@app.function(image=image, cpu=CPU, memory=int(1024 * GIB), timeout=3600, max_containers=95, scaledown_window=2)
def run(command):
    t0 = time.time(); out = Path(tempfile.mkdtemp()) / 'out'; out.mkdir(); env = {**os.environ, 'PYTHONPATH': EP, 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'HF_HUB_OFFLINE': '1'}
    p = subprocess.run([sys.executable, '-W', 'ignore', *[str(out) if c == '@' else c for c in command]], cwd=EP, capture_output=True, text=True, env=env)
    return p.returncode, {str(f.relative_to(out)): f.read_bytes() for f in out.rglob('*') if f.is_file()}, (p.stdout + p.stderr)[-1500:], time.time() - t0


def main(folder, limit):
    vol = modal.Volume.from_name('upt-scirep'); before = sum(json.loads(b''.join(vol.read_file(e.path)))['usd'] for e in vol.listdir('meter'))
    if before + limit > CAP:
        sys.exit(f'{before:.2f} US dollars on the meter; {limit} more would exceed {CAP}')
    lines = [x.split() for x in sys.stdin.read().splitlines() if x.strip()]; folder = Path(folder); folder.mkdir(parents=True, exist_ok=True); t0 = time.time(); F = modal.Function.from_name('upt-scirep-map', 'run')
    calls = {i: F.spawn(c) for i, c in enumerate(lines)}; (folder / 'calls.json').write_text(json.dumps({i: (c.object_id, ' '.join(lines[i])) for i, c in calls.items()}, indent=1)); spent, bad = 0., []; print(len(lines), 'commands started,', f'{before:.2f} US dollars on the meter', flush=True)
    while calls:
        for i, c in list(calls.items()):
            try:
                code, files, log, s = c.get(timeout=0)
            except TimeoutError:
                continue
            except Exception as e:                                             # the container was lost or stopped
                code, files, log, s = 1, {}, f'{type(e).__name__}: {e}', 0.
            del calls[i]; spent += (s + 10) * RATE; (folder / f'{i}.log').write_text(' '.join(lines[i]) + '\n' + log + f'\nexit {code}, {s:.0f} s\n'); bad += [i] * (code != 0)
            for k, v in files.items():
                (folder / k).parent.mkdir(parents=True, exist_ok=True); (folder / k).write_bytes(v)
            print(f"{time.strftime('%H:%M:%S')} {i} exit {code} {s:.0f}s, {len(files)} files, {len(calls)} left, {spent:.3f} US dollars", flush=True)
        if spent + min(len(calls), 95) * min(time.time() - t0, 600) * RATE > limit:      # finished commands and at most ten minutes of those still running
            [c.cancel() for c in calls.values()]; print('STOPPED at the limit', limit, 'with', len(calls), 'commands left', sorted(calls), flush=True); break
        time.sleep(2)
    m = json.dumps(dict(gpu='CPU', minutes=round((time.time() - t0) / 60, 1), usd=round(spent, 4)))
    with tempfile.TemporaryDirectory() as d, vol.batch_upload() as b:
        f = Path(d) / 'm.json'; f.write_text(m); b.put_file(f, f'/meter/{int(t0)}_CPU_{uuid.uuid4().hex[:8]}.json')
    print('finished' if not bad and not calls else f'NOT COMPLETE: failed {bad}, stopped {sorted(calls)}', m, flush=True)


if __name__ == '__main__':
    main(sys.argv[1], float(sys.argv[2]))
