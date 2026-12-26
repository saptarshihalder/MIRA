"""Silent faults of kinds that no network has seen (PROTOCOL.md, third test; planned while the scoring was running and before any of its results was read).

The transformers `pair_trained` have learned the five kinds of faults.py. UPT has learned none, neither those nor these six. Sizes are in calibration standard deviations:

    delay      every reading arrives 3 to 12 reports late
    exchange   the faulty sensors report under each other's names; one faulty sensor means that two sensors are exchanged
    gain       the difference from the calibration mean is multiplied by 0, .3, 2 or 3
    growth     a shift of .3 (exp(n / r) - 1) at the n-th faulty report, with r between 4 and 12 and one sign for all faulty sensors
    common     the same shift of 1 to 3 in all faulty sensors, from the same report on
    code       a constant error code that lies 2 to 8 from the calibration mean

One kind is drawn per window; 1, 3 or 5 of the eleven sensors fail, each from a report on that is drawn uniformly (the same one for `exchange` and `common`). The systems and the
scores are those of the silent part of score_third.py.

    for i in 0 1 2 3; do python unseen.py --panels third_panels --out results/third_unseen --every 2 --part $i/4 & done; wait
    python unseen.py --out results/third_unseen --summary results/third_unseen/analysis.json
"""
import argparse, json, time
from pathlib import Path
import numpy as np
import torch
import third
from analyze_second import ratio
from analyze_third import networks, read
from certify import turn
from evaluate import load
from fetch_third import NETS
from score_third import RUNS, SILENT, score, untold
from train import take

KINDS, NUMBERS = ('delay', 'exchange', 'gain', 'growth', 'common', 'code'), (1, 3, 5)


def inject(b, k, seed):
    """b: one window whose reports are in the order of time. -> reports as they arrive, mask of the true readings (told systems only), kind"""
    x = b['qx'][0].double().numpy(); z = x.copy(); there = b['qnat'][0].numpy() > 0; bad = np.zeros_like(there); rng = np.random.default_rng(seed); Q = len(x); kind = KINDS[rng.integers(len(KINDS))]
    use = rng.permutation(np.flatnonzero(there.any(0)))[:max(k, 2) if kind == 'exchange' else k]; m = len(use); start = np.full(m, rng.integers(Q)) if kind in ('exchange', 'common') else rng.integers(Q, size=m)
    sign, size, late = rng.choice([-1., 1.]), rng.uniform(1, 3), rng.integers(3, 13); code = rng.uniform(2, 8, m) * rng.choice([-1., 1.], m); gain = rng.choice([0., .3, 2., 3.], m); rate = rng.uniform(4, 12, m)
    for a, j in enumerate(use):
        r = np.arange(start[a], Q); v = x[r, j]
        if kind == 'delay':
            old = np.flatnonzero(there[:, j]); i = np.searchsorted(old, r - late, 'right') - 1; v = np.where(i >= 0, x[old[np.maximum(i, 0)], j], v)       # the last reading that is old enough
        elif kind == 'exchange':
            o = use[a - 1]; v = np.where(there[r, o], x[r, o], v)
        elif kind == 'gain':
            v = gain[a] * v
        elif kind == 'growth':
            v = v + sign * .3 * np.expm1((r - start[a] + 1) / rate[a])
        elif kind == 'common':
            v = v + sign * size
        else:
            v = np.full(len(r), code[a])
        z[r, j] = np.clip(v, -20, 20)
    z *= there; bad = there & (np.abs(z - x) > 1e-9); f = lambda a: torch.as_tensor(a, dtype=b['qx'].dtype)[None]; return f(z), f(~bad), kind


def summary(folder, out):
    nets = sorted({f.name.rsplit('_', 1)[0] for f in Path(folder).glob('*_[0-9]*.npz')}); A, G, N = read(folder, nets); J = json.loads((Path(folder) / 'systems.json').read_text())['silent']; res = dict(windows=len(G), groups=len(set(G)), per_network={n: int((N == n).sum()) for n in nets}, ratio={}, kinds={})
    for k in NUMBERS:
        c = A[f'silent|{k}'][:, :, 0].astype(float); bad = A[f'false|{k}'].any(-1); kind = A[f'kind|{k}']
        for tag, use in (('all', np.ones_like(bad)), ('with', bad)):
            m = np.array([np.where(u.any(), (w * u).sum(-1) / max(u.sum(), 1), np.nan) for w, u in zip(c, use)]); u = m[:, J.index('upt')]
            for s in J:
                if s != 'upt':
                    res['ratio'][f'{tag}|{s}|{k}'] = ratio(u, m[:, J.index(s)], G) | dict(networks=networks(u, m[:, J.index(s)], G))
                    if tag == 'all':
                        res['kinds'][f'{s}|{k}'] = {n: ratio(u[kind == i], m[kind == i, J.index(s)], G[kind == i]) for i, n in enumerate(KINDS)}
        there = A[f'there|{k}']; hit = {}
        for j, s in enumerate(('detector', 'upt', 'upt_alone')):
            d = A[f'suspicion|{k}'][:, j] > .5; f = A[f'false|{k}']; hit[s] = dict(recognized=float((d & f).sum() / f.sum()), alarms=float((d & ~f & there).sum() / (~f & there).sum()))
        res[f'diagnosis|{k}'] = hit
    Path(out).write_text(json.dumps(res, indent=1)); print(res['windows'], 'windows,', res['groups'], 'groups')
    for tag in ('all', 'with'):
        print({'all': 'all reports', 'with': 'reports with a false reading'}[tag], '| UPT / system for', NUMBERS, 'faulty sensors | networks as units')
        for s in J:
            if s != 'upt':
                v = [res['ratio'][f'{tag}|{s}|{k}'] for k in NUMBERS]; print(f'  {s:14s}', ' '.join(f"{x['ratio']:.3f} [{x['lo']:.3f}, {x['hi']:.3f}]" for x in v), '|', ' '.join(f"{x['networks']['ratio']:.3f} [{x['networks']['lo']:.3f}, {x['networks']['hi']:.3f}]" for x in v))
    for s in ('pair_trained', 'pair_detector', 'pair_told'):
        print('by kind, UPT /', s, {n: [round(res['kinds'][f'{s}|{k}'][n]['ratio'], 2) for k in NUMBERS] for n in KINDS})
    print('recognized false readings and false alarms', {k: {s: [round(x, 3) for x in v.values()] for s, v in res[f'diagnosis|{k}'].items()} for k in NUMBERS})


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--panels', default='third_panels'); ap.add_argument('--out', required=True); ap.add_argument('--nets', default=','.join(NETS)); ap.add_argument('--every', type=int, default=2); ap.add_argument('--part', default='0/1'); ap.add_argument('--summary', default=''); a = ap.parse_args()
    if a.summary:
        return summary(a.out, a.summary)
    torch.set_num_threads(1); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); part, parts = map(int, a.part.split('/')); N = {k: load(r)[0].eval() for k, r in RUNS.items()}; t0 = time.time()
    for n in a.nets.split(','):
        d = torch.load(Path(a.panels) / f'{n}.pt', weights_only=False); p = third.pool(d); use = turn(d['keys'], a.every)[part::parts]; R = {}
        for i in use:
            b = take(p, slice(i, i + 1)); there = b['qnat'].float(); g = lambda: torch.Generator().manual_seed(int(np.random.default_rng(third.seed(n, int(i), 20)).integers(2 ** 31)))
            for k in NUMBERS:
                z, true, kind = inject(b, k, third.seed(n, int(i), 20 + k)); E, D, _ = untold(N, b, z, there, there * true, g)
                for key, v in ((f'silent|{k}', np.stack([score(E[s], b['qy']) for s in SILENT])), (f'false|{k}', ((1 - true) * there)[0].numpy().astype(bool)), (f'there|{k}', there[0].numpy().astype(bool)), (f'kind|{k}', KINDS.index(kind)), (f'suspicion|{k}', torch.stack([x[0] for x in D]).numpy().astype('float16'))):
                    R.setdefault(key, []).append(v)
        np.savez_compressed(out / f'{n}_{part}.npz', index=use, keys=np.array(d['keys'])[use], digest=d['digest'], **{k: np.stack(v) for k, v in R.items()}); print(n, len(use), 'windows', f'{time.time() - t0:.0f}s', flush=True)
    (out / 'systems.json').write_text(json.dumps(dict(runs=RUNS, silent=SILENT, numbers=NUMBERS, kinds=KINDS, every=a.every), indent=1))


if __name__ == '__main__':
    main()
