"""One network from two: the weights before and after a further training are averaged (Wortsman et al., Robust fine-tuning of zero-shot models, CVPR 2022). The size of the network does not change.

    python average.py runs/g_joint_s1 runs/p_joint_s1 runs/u_joint --share .7            # share of the later weights
"""
import argparse
from pathlib import Path
import torch


def mean(before, after, share):
    a, b = before['state'], after['state']; assert before['arch'] == after['arch'] and a.keys() == b.keys()
    return dict(after, state={k: (1 - share) * a[k] + share * b[k] if b[k].is_floating_point() else b[k] for k in b})


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); [ap.add_argument(k) for k in ('before', 'after', 'out')]; ap.add_argument('--share', type=float, default=.7); a = ap.parse_args(); c = [torch.load(Path(r) / 'model.pt', weights_only=False, map_location='cpu') for r in (a.before, a.after)]
    m = mean(*c, a.share); m['averaged'] = dict(before=a.before, after=a.after, share=a.share); Path(a.out).mkdir(parents=True, exist_ok=True); torch.save(m, Path(a.out) / 'model.pt'); print(a.out, '=', 1 - a.share, a.before, '+', a.share, a.after)
