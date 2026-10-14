"""Write colab/upt_restart.ipynb: the runs of PROTOCOL.md from the current code, with runs and results kept on Google Drive.

    python colab/make_restart.py
Running the notebook again after a lost machine continues every run from its last checkpoint.
"""
import base64, io, json, tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]; buf = io.BytesIO()
files = sorted([*HERE.glob('*.py'), *(HERE / 'theory').glob('*.py'), *(HERE / 'colab').glob('remote*.py'), HERE / 'colab' / 'after.sh', *(HERE / 'dev_panels').glob('devcf_*.npz')])
with tarfile.open(fileobj=buf, mode='w:gz', compresslevel=9) as t:
    for p in files:
        d = p.read_bytes() if p.suffix == '.npz' else p.read_bytes().replace(b'\r\n', b'\n')
        i = tarfile.TarInfo(p.relative_to(HERE).as_posix()); i.size = len(d); t.addfile(i, io.BytesIO(d))
START = '''import base64, io, os, subprocess, tarfile
from google.colab import drive
drive.mount('/content/drive')
R = '/content/MIRA'; W = R + '/experiments/evidence_pool'; D = '/content/drive/MyDrive/upt_scirep'
sh = lambda c: subprocess.run(c, shell=True, check=True)
assert subprocess.run('nvidia-smi', shell=True).returncode == 0, 'Choose a GPU: Runtime, Change runtime type'
if not os.path.exists(R):
    sh(f'git clone -q --depth 1 --filter=blob:none --sparse -b codex/mira-research https://github.com/saptarshihalder/MIRA.git {R}')
    sh(f'cd {R} && git sparse-checkout set experiments/lifted_cavity data_snapshots/v16 data_snapshots/v17 artifacts/v13_tabpfn35 artifacts/v15_tabpfn35_cf4 artifacts/v16_tabpfn35 artifacts/v17_tabpfn35')
os.makedirs(W, exist_ok=True); os.chdir(W)
busy = subprocess.run('pgrep -f "[r]emote_final.py|[a]fter.sh"', shell=True, capture_output=True).returncode == 0
if busy:
    print('already running, nothing started')
else:
    for k in ('runs', 'results'):
        os.makedirs(f'{D}/{k}', exist_ok=True)
        if not os.path.lexists(k):
            os.symlink(f'{D}/{k}', k)
        assert os.path.realpath(k) == os.path.realpath(f'{D}/{k}'), f'{k} is not on Drive: this machine holds an earlier run, save it first'
    tarfile.open(fileobj=io.BytesIO(base64.b64decode(B))).extractall(W)
    if os.path.exists('runs/after.done'):
        print('everything is finished')
    else:
        subprocess.Popen('nohup python colab/remote_final.py --workers 6 --only f_ >> runs/final_f.log 2>&1 &', shell=True, start_new_session=True)
        subprocess.Popen('nohup bash colab/after.sh >> runs/after.log 2>&1 &', shell=True, start_new_session=True)
        print('started')
'''
LOOK = '''import glob, os, time
while not os.path.exists('runs/after.done'):
    print(time.strftime('%H:%M:%S UTC'), '| main results:', os.path.exists('runs/main.done'))
    for p in sorted(glob.glob('runs/*/log.txt')):
        print('  ', p.split('/')[1], open(p).read().strip().splitlines()[-1][:90])
    time.sleep(300)
print('everything is finished')
'''
cell = lambda s: dict(cell_type='code', execution_count=None, metadata={}, outputs=[], source=s.splitlines(True))
nb = dict(nbformat=4, nbformat_minor=0, metadata=dict(accelerator='GPU', colab=dict(gpuType='A100', provenance=[]), kernelspec=dict(name='python3', display_name='Python 3')),
          cells=[cell("B = '" + base64.b64encode(buf.getvalue()).decode() + "'\n" + START), cell(LOOK)])
(HERE / 'colab' / 'upt_restart.ipynb').write_text(json.dumps(nb), encoding='utf-8'); print(len(files), 'files', (HERE / 'colab' / 'upt_restart.ipynb').stat().st_size, 'bytes')
