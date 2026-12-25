"""Digests of the trained networks behind the results. The weights themselves are not in the repository (*.pt is ignored); whoever receives them can check
here that they are the networks that were tested.

    python weights.py                 # compares runs/<name>/model.pt with results/weights.json
    python weights.py --write         # stores digest, size and settings of every network in runs/
"""
import argparse, hashlib, json
from pathlib import Path

FILE = Path('results/weights.json')
ROLE = {'f_joint': 'first test, UPT-G', 'f_plain': 'first test, matched transformer; second test, matched transformer and reader of UPT', 'g_joint': 'second test, writer of UPT',
        'h_joint': 'second test, writer that never saw a failure', 'h_plain': 'second test, reader and matched transformer that never saw a failure',
        'l_joint': 'development, writer n_any after further training in the order of time', 'l_plain': 'development, matched transformer a_plain after further training in the order of time', 'b_plain': 'development, matched transformer with eight blocks'}
KEEP = ('seed', 'steps', 'drop', 'lam', 'dev', 'cell', 'lr', 'batch', 'data_seed', 'later', 'start')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--write', action='store_true'); ap.add_argument('--runs', default='runs'); a = ap.parse_args(); old = json.loads(FILE.read_text()) if FILE.exists() else {}; new = {}
    for p in sorted(Path(a.runs).glob('*/model.pt')):
        n = p.parent.name; new[n] = dict(role=next((t for k, t in ROLE.items() if n.startswith(k)), 'development'), sha256=hashlib.sha256(p.read_bytes()).hexdigest(), bytes=p.stat().st_size)
        if a.write:
            import torch
            c = torch.load(p, weights_only=False, map_location='cpu'); new[n] |= dict(kind=c['model'], weights=sum(t.numel() for t in c['state'].values()), settings={k: v for k, v in c['args'].items() if k in KEEP})
        else:
            print(n.ljust(14), 'same as in the paper' if n in old and old[n]['sha256'] == new[n]['sha256'] else 'DIFFERENT' if n in old else 'not listed')
    if a.write:
        FILE.write_text(json.dumps(new, indent=1)); print(len(new), 'networks')
    elif set(old) - set(new):
        print('missing:', ', '.join(sorted(set(old) - set(new))))


if __name__ == '__main__':
    main()
