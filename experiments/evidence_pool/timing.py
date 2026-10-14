"""Computing time. (1) The job that TabPFN-3.5 did on the river gauges of Pennsylvania: 528 windows, three failure conditions and
a two-fold cross-fit of the calibration rows; it took 993 s on one L4 GPU (artifacts/v17_tabpfn35). (2) One window alone:
writing its density (closed-form model included), answering its 48 queries, and answering one query under all 2,048 patterns.

    python timing.py --joint a,b,c --plain a,b,c --out results/timing_gpu.json [--device cuda] [--job]
"""
import argparse, json, time
import torch
import data
from analyze import files
from evaluate import crossfit, load, pool_worlds, predict
from joint import escape, predictive
from train import take


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--joint', required=True); ap.add_argument('--plain', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--device', default='cpu'); ap.add_argument('--job', action='store_true'); ap.add_argument('--threads', type=int, default=6); ap.add_argument('--panel', default=''); ap.add_argument('--repeat', type=int, default=20); a = ap.parse_args()
    if a.device != 'cpu':
        torch.set_default_device(a.device)
    torch.set_num_threads(a.threads); wait = torch.cuda.synchronize if a.device != 'cpu' else (lambda: None)
    J, F = ([load(r)[0].to(a.device) for r in v.split(',')] for v in (a.joint, a.plain)); panel = torch.load(a.panel or files('usgs_q_f')[1], weights_only=False, map_location='cpu'); res = dict(device=torch.cuda.get_device_name() if a.device != 'cpu' else 'cpu', threads=a.threads)

    def clock(f, k):
        f(); wait(); v = []
        for _ in range(k):
            t = time.perf_counter(); f(); wait(); v.append(time.perf_counter() - t)
        return sorted(v)[len(v) // 2]

    def job(ms, chunk=96):
        for p, c in ((data.panel_pool(panel), panel['conds']), (crossfit(panel, 2), {0: None, 3: None, 6: None})):
            nat = p['qnat']; masks = [nat if v is None else torch.as_tensor(v, dtype=torch.float32, device=a.device) for v in c.values()]
            for i in range(0, len(p['sx']), chunk):
                s = slice(i, i + chunk); b = take(p, s)
                if ms is J:
                    w = pool_worlds([m.write(b) for m in ms])
                    for q in masks:
                        escape(*predictive(w, b['qx'], q[s])[:3])[0].sum().item()
                else:
                    for q in masks:
                        predict(ms, b, b['qx'], q[s])[0].sum().item()
    if a.job:
        for k, ms in (('job_joint', J), ('job_plain', F)):
            job(ms); wait(); t = time.perf_counter(); job(ms); wait(); res[k] = time.perf_counter() - t; print(k, round(res[k], 2), 's', flush=True)
    one = {k: v[:1] if torch.is_tensor(v) else v for k, v in panel['pool'].items()}; one['n'] = 1
    p = data.panel_pool(dict(pool=one)); keep = ((torch.arange(2 ** data.P)[:, None] >> torch.arange(data.P)) & 1).float()[None]; qa = p['qx'][:, :1].expand(1, 2 ** data.P, data.P) * keep
    w = pool_worlds([m.write(p) for m in J])
    res['closed_form'] = clock(lambda: data.panel_pool(dict(pool=one)), 5)
    res['write'] = clock(lambda: pool_worlds([m.write(p) for m in J]), a.repeat); res['queries48'] = clock(lambda: escape(*predictive(w, p['qx'], p['qnat'])[:3]), a.repeat)
    res['patterns2048'] = clock(lambda: [escape(*predictive(w, qa[:, i:i + 256], keep[:, i:i + 256])[:3]) for i in range(0, 2048, 256)], 5)
    res['plain_queries48'] = clock(lambda: predict(F, p, p['qx'], p['qnat']), a.repeat); res['plain_patterns2048'] = clock(lambda: [predict(F, p, qa[:, i:i + 256], keep[:, i:i + 256]) for i in range(0, 2048, 256)], 3)
    print(json.dumps(res)); json.dump(res, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
