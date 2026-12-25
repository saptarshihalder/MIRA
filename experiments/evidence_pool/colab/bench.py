"""Real training steps of train.py with a timer in place of the checkpoint: seconds per step.

    python colab/bench.py <seconds> <name> <arguments of train.py, with --val-every 1>
"""
import multiprocessing, os, statistics, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch                                                      # noqa: E402
import train                                                      # noqa: E402
LIM, NAME = float(sys.argv.pop(1)), sys.argv.pop(1); T = []


def put(o, path):
    T.append(time.time())
    if len(T) > 12 and T[-1] - T[0] > LIM:
        d = [b - a for a, b in zip(T[5:], T[6:])]
        print(f'{NAME} steps {len(T)} median {statistics.median(d):.3f} mean {statistics.mean(d):.3f}' + (f' memory {torch.cuda.max_memory_reserved() / 1e9:.1f} GB' if torch.cuda.is_available() else ''), flush=True)
        for c in multiprocessing.active_children():                 # the process that draws the next windows would keep the output open
            c.kill()
        os._exit(0)


train.put = put; train.main()
