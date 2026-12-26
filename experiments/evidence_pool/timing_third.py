"""Computing time of the silent mode and of the certified intervals on one processor core, for one development window with 48 reports (dev_third.py). Median of several repetitions, in seconds.

    python timing_third.py --panels dev_third_panels --out results/timing_third.json

write          the writer reads the calibration table and writes the density, once per window
told           UPT's answers to 48 reports with known failures;   pair: the same for two matched transformers
weights        the weights of all 2,048 sets of failed sensors for 48 reports, with the memory;   answer: the answers under the 16 most probable sets and 16 imagined rows per report
stream         calibration rows judged and weights of the 48 reports in the silent mode over the whole window (stream.py), once per window;   groups: the same with the hidden states of groups.py
leave_one_out  the densities without one calibration row each, once per window;   threshold_*: the thresholds of the calibration rows, once per window
interval_*     the certified interval of one report: known failures (all 2,048 patterns covered), one or two silent sensors
"""
import argparse, json, platform, time
from pathlib import Path
import numpy as np
import torch
import certificate as C
import groups, silent, stream, third
from certify import LEAST, family
from evaluate import load, predict
from score_third import ROWS, RUNS, SETS, half, upt
from train import take


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--panels', default='dev_third_panels'); ap.add_argument('--net', default='dwd_p'); ap.add_argument('--out', required=True); ap.add_argument('--repeat', type=int, default=7); a = ap.parse_args(); torch.set_num_threads(1)
    J, F = load(RUNS['writer'])[0].eval(), [load(RUNS[k])[0].eval() for k in ('one', 'two')]; H, V, g = silent.Health(), silent.patterns(11), lambda: torch.Generator().manual_seed(1)

    def clock(f, repeat=0):
        f(); v = []
        for _ in range(repeat or a.repeat):
            t = time.perf_counter(); f(); v.append(time.perf_counter() - t)
        return round(sorted(v)[len(v) // 2], 5)
    d = torch.load(Path(a.panels) / f'{a.net}.pt', weights_only=False); b = take(third.pool({k: (v[:1] if k in 'XY' else v) for k, v in d.items()}), slice(0, 1)); x, there = b['qx'], b['qnat'].float(); w = J.write(b); lost = there * V[7]                      # three sensors are lost
    lk, mk = silent.best(H.filter(H.evidence(w, x, there)), V, SETS); R = dict(processor=platform.processor() or platform.machine(), threads=1, reports=x.shape[1], write=clock(lambda: J.write(b)), told=clock(lambda: upt({'one': F[0]}, w, b, x, lost, g())), pair=clock(lambda: predict(F, b, x, lost)), weights=clock(lambda: H.filter(H.evidence(w, x, there))),
                                                                              answer=clock(lambda: half(silent.answer(w, x, there, lk, mk), silent.read(F[:1], b, silent.fill(w, x, there, lk, mk, ROWS, g())[0]))))
    X, Y, when, chain = d['X'][0].astype(float), d['Y'][0].astype(float), np.arange(96.), groups.Chain()

    def whole():
        M, e = stream.smooth(J, X[:48], Y[:48], stream.forward(J, X[:48], Y[:48])); q = stream.window(X, Y, M, 48); return stream.history(H.evidence(J.write(q), q['qx'], q['qnat'].float())[0], e, when[:48], when[48:])
    R |= dict(stream=clock(whole, 3), groups=clock(lambda: groups.weights(J, X, Y, when, 48, chain), 3))
    c = torch.load(Path(a.panels) / 'certificate' / f'{a.net}.pt', weights_only=False); X, Y = next((X, Y) for X, Y in zip(c['X'], c['Y']) if np.isfinite(X[:48]).all(1).sum() >= LEAST and np.isfinite(X[48]).all()); cal = np.flatnonzero(np.isfinite(X[:48]).all(1)); D = C.LeaveOneOut(J, X[cal], Y[cal]); z = D.readings(X[48:49]); R |= dict(rows=len(cal), leave_one_out=clock(lambda: C.LeaveOneOut(J, X[cal], Y[cal])))
    t = D.strangeness(D.x, D.y).amax((1, 2)); R |= dict(threshold_announced=clock(lambda: D.strangeness(D.x, D.y)), interval_announced=clock(lambda: D.intervals(z, V[7:8], t, (.05,))))
    for k in (1, 2):
        S = family(k); t, law = D.silent(S, g()); R |= {f'threshold_{k}': clock(lambda: D.silent(S, g())), f'interval_{k}': clock(lambda: C.union(*D.intervals(z, S, t, (.05,), law)[.05]))}
    Path(a.out).write_text(json.dumps(R, indent=1)); print(json.dumps(R))


if __name__ == '__main__':
    main()
