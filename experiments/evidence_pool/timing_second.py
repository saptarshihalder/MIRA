"""Computing time of the final design for one window of 48 queries: closed-form model, writing the density, answering with it, answering with the
reader and 16 imagined rows per query, and the free answers of two matched transformers. Median of several repetitions.

    python timing_second.py --panel second_panels/second_usgs_q_f.pt --out results/second/timing_gpu.json --device cuda
"""
import argparse, json, time
import torch
import data
from complete import completed
from evaluate import load, nested_masks, pool_worlds, predict
from joint import escape, predictive


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--writer', default='runs/g_joint_s1'); ap.add_argument('--reader', default='runs/f_plain_s1'); ap.add_argument('--second', default='runs/f_plain_s2'); ap.add_argument('--panel', required=True); ap.add_argument('--out', required=True); ap.add_argument('--device', default='cpu'); ap.add_argument('--threads', type=int, default=4); ap.add_argument('--repeat', type=int, default=20); a = ap.parse_args()
    if a.device != 'cpu':
        torch.set_default_device(a.device)
    torch.set_num_threads(a.threads); wait = torch.cuda.synchronize if a.device != 'cpu' else (lambda: None); W, R, F = (load(r)[0].eval().to(a.device) for r in (a.writer, a.reader, a.second)); pool = torch.load(a.panel, weights_only=False, map_location='cpu')['pool']

    def clock(f, k=a.repeat):
        f(); wait(); v = []
        for _ in range(k):
            t = time.perf_counter(); f(); wait(); v.append(time.perf_counter() - t)
        return sorted(v)[len(v) // 2]
    one = {k: v[:1] if torch.is_tensor(v) else v for k, v in pool.items()}; one['n'] = 1; p = data.panel_pool(dict(pool=one)); mask = nested_masks(p['qnat'])[6]; w = pool_worlds([W.write(p)]); g = torch.Generator(device=a.device).manual_seed(0)
    keep = ((torch.arange(2 ** data.P)[:, None] >> torch.arange(data.P)) & 1).float()[None]; qa = p['qx'][:, :1].expand(1, 2 ** data.P, data.P) * keep
    res = dict(device=torch.cuda.get_device_name() if a.device != 'cpu' else 'cpu', threads=a.threads, closed_form=clock(lambda: data.panel_pool(dict(pool=one)), 5), write=clock(lambda: pool_worlds([W.write(p)])), writer_queries48=clock(lambda: escape(*predictive(w, p['qx'], mask)[:3])), writer_patterns2048=clock(lambda: [escape(*predictive(w, qa[:, i:i + 256], keep[:, i:i + 256])[:3]) for i in range(0, 2048, 256)], 5),
               reader_queries48=clock(lambda: completed([R], w, p, p['qx'], mask, 16, g, True)), reader_complete48=clock(lambda: completed([R], w, p, p['qx'], torch.ones_like(mask), 1, g, True)), pair_queries48=clock(lambda: predict([R, F], p, p['qx'], mask)), one_queries48=clock(lambda: predict([R], p, p['qx'], mask)))
    res['upt'] = res['write'] + res['writer_queries48'] + res['reader_queries48']; res['upt_complete'] = res['write'] + res['writer_queries48'] + res['reader_complete48']; print(json.dumps(res)); json.dump(res, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
