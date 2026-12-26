"""Scores of the third test for every system, window and report (PROTOCOL.md, third test). Runs on a processor.

    for i in 0 1 2 3; do python score_third.py --panels third_panels --out results/third --part $i/4 & done; wait

announced failures   0, 3, 6 or 9 further sensors are lost per report; every system is told which
silent failures      0 to 3 sensors of a window become faulty at an unknown instant (faults.py); only the systems named *_told are told

systems: upt        UPT (one density of the writer, reader with imagined readings). Silent: exact weights of all 2,048 sets of failed sensors, carried from report to report
         upt_alone  the same, every report judged alone;   upt_told: told which readings are false;   upt_trust: takes all readings as true
         writer     answers of the density alone;   gauss: a closed-form Gaussian of the calibration rows instead of the written density (announced failures)
         pair       two matched transformers, together as many weights as UPT;   single: the first one alone
         pair_trust, pair_told, pair_trained: they take all readings as true, are told the false ones, were trained further on silent faults of the same five kinds
         pair_detector   a classical detector drops readings that lie more than three standard deviations from their Gaussian prediction, the worst one first
         pair_upt        their answers to every set of sensors, averaged with UPT's weights;   pair_gauss: with the weights that the closed-form Gaussian gives
"""
import argparse, json, math, time
from pathlib import Path
import numpy as np
import torch
import faults
import silent
import third
from complete import completed
from evaluate import load, nested_masks, predict
from fetch_third import NETS
from joint import crps, escape, predictive
from train import take

RUNS = dict(writer='runs/g_joint_s1', one='runs/f_plain_s1', two='runs/f_plain_s2', trained_one='runs/q_plain_s1', trained_two='runs/q_plain_s2', gauss='closed')
ANNOUNCED = ('upt', 'pair', 'single', 'writer', 'gauss')
SILENT = ('upt', 'upt_alone', 'upt_told', 'upt_trust', 'pair_trust', 'pair_told', 'pair_trained', 'pair_detector', 'pair_upt', 'pair_gauss')
SETS, ROWS = 16, 16                                                                       # most probable sets that are answered, imagined rows per report


def top(e, k=128):
    l, i = e[0].topk(min(k, e[0].shape[-1]), -1); return l - torch.logsumexp(l, -1, keepdim=True), e[1].gather(-1, i), e[2].gather(-1, i)


def half(a, c):
    a, c = top(a), top(c); return torch.cat((a[0], c[0]), -1) - math.log(2), torch.cat((a[1], c[1]), -1), torch.cat((a[2], c[2]), -1)


def score(e, y):
    """CRPS of every report and the probability below its target, for one window."""
    l, m, v = (t[0] for t in top(e, 256)); return crps(l, m, v, y[0], chunk=64).numpy(), (l.exp() * .5 * torch.erfc((m - y[0][:, None]) / (2 * v).sqrt())).sum(-1).numpy()


def detector(c, z, there, limit=3.):
    """Classical detector. Every reading is compared with its prediction from the other trusted sensors under the Gaussian c of the window; the worst one beyond `limit`
    standard deviations is dropped, and so on. -> mask of the trusted readings"""
    L, psi, mu = c.L[0, 0].double(), c.psi[0, 0].double(), c.mu[0, 0].double(); C = L @ L.T + torch.diag(psi); m = there[0].double().clone(); x = z[0].double() - mu
    for q in range(len(m)):
        while m[q].sum() > 1:
            i = torch.nonzero(m[q])[:, 0]; A = torch.linalg.inv(C[i][:, i]); r = ((A @ x[q, i]) / A.diagonal().sqrt()).abs(); k = r.argmax()
            if r[k] <= limit:
                break
            m[q, i[k]] = 0
    return m.to(z.dtype)[None]


def upt(N, w, b, z, q, g):
    """UPT on the readings z that q (B, Q, P) marks as present: half the density, half the reader's answers to imagined rows."""
    return half(escape(*predictive(w, z, q)[:3]), completed([N['one']], w, b, z, q, 1 if bool(q.all()) else ROWS, g, True))


def join(parts):
    """Mixtures for consecutive reports as one; a shorter list of components is filled up with components of weight zero."""
    k = max(p[0].shape[-1] for p in parts); return tuple(torch.cat([torch.nn.functional.pad(p[i], (0, k - p[i].shape[-1]), value=x) for p in parts], 1) for i, x in enumerate((-torch.inf, 0., 1.)))


@torch.no_grad()
def untold(N, b, z, there, told, g, H=silent.Health(), block=64):
    """Answers of every silent system to the reports z of one window, in the order of time. there: which readings have arrived; told: which of them are true, used only by the
    systems *_told; g: a function that returns the same random generator every time. -> {system: answer}, suspicion of every reading (detector, upt, upt_alone) and the log
    weights of all sets of failed sensors (upt, upt_alone). Long series are worked through in blocks; the memory of UPT runs over all of them."""
    F, T = [N['one'], N['two']], [N['trained_one'], N['trained_two']]; w, c, V = N['writer'].write(b), N['gauss'].write(b), silent.patterns(z.shape[-1]); cut = [slice(i, i + block) for i in range(0, z.shape[1], block)]; long = lambda f: join([f(i) for i in cut])
    free = lambda f, x, q: long(lambda i: predict(f, b, x[:, i], q[:, i])); tied = lambda x, q: long(lambda i: upt(N, w, b, x[:, i], q[:, i], g())); m = detector(c, z * there, there)
    E = dict(upt_trust=tied(z, there), pair_trust=free(F, z, there), pair_trained=free(T, z, there), pair_detector=free(F, z * m, m)); same = bool((told == there).all())
    E |= dict(upt_told=E['upt_trust'], pair_told=E['pair_trust']) if same else dict(upt_told=tied(z * told, told), pair_told=free(F, z * told, told)); evidence = lambda w: torch.cat([H.evidence(w, z[:, i], there[:, i]) for i in cut], 1); e = evidence(w); D, L = [1 - m], []

    def rows(lw):
        """The most probable sets of every report, and complete rows drawn given them, block by block."""
        lk, mk = silent.best(lw, V, SETS); return [(i, lk[:, i], mk[:, i], *silent.fill(w, z[:, i], there[:, i], lk[:, i], mk[:, i], ROWS, g())) for i in cut]
    for name, memory in (('upt', True), ('upt_alone', False)):
        lw = H.filter(e, memory); r = rows(lw); E[name] = join([half(silent.answer(w, z[:, i], there[:, i], lk, mk), silent.read(F[:1], b, X)) for i, lk, mk, X, _ in r]); D.append(lw.exp() @ (1 - V)); L.append(lw)
        if memory:
            E['pair_upt'] = join([silent.read(F, b, X, own) for _, _, _, X, own in r])
    E['pair_gauss'] = join([silent.read(F, b, X, own) for _, _, _, X, own in rows(H.filter(evidence(c)))]); return E, D, L


@torch.no_grad()
def window(N, b, masks, seeds):
    """All scores of one window. masks: {lost: mask}; seeds: one tuple per number of silent faults -> dict of arrays"""
    F = [N['one'], N['two']]; w, c, there, y, x = N['writer'].write(b), N['gauss'].write(b), b['qnat'].float(), b['qy'], b['qx']; R = {}; g = lambda: torch.Generator().manual_seed(int(np.random.default_rng(seeds[0]).integers(2 ** 31)))
    for k, q in masks.items():
        E = dict(upt=upt(N, w, b, x, q, g()), pair=predict(F, b, x, q), single=predict(F[:1], b, x, q), writer=escape(*predictive(w, x, q)[:3]), gauss=escape(*predictive(c, x, q)[:3])); R[f'announced|{k}'] = np.stack([score(E[s], y) for s in ANNOUNCED])
    for k, seed in enumerate(seeds):
        z, true, info = faults.inject(b, k, [seed]) if k else (x, torch.ones_like(x), [[]]); E, D, L = untold(N, b, z, there, there * true, g); i = ((1 - true)[0] @ 2. ** torch.arange(x.shape[-1])).long()
        R[f'silent|{k}'] = np.stack([score(E[s], y) for s in SILENT]); R[f'suspicion|{k}'] = torch.stack([d[0] for d in D]).numpy().astype('float16'); R[f'false|{k}'] = ((1 - true) * there)[0].numpy().astype(bool); R[f'size|{k}'] = ((z - x).abs() * there)[0].numpy().astype('float16')
        R |= {f'price|{name}|{k}': -lw[0].gather(-1, i[:, None])[:, 0].numpy() for name, lw in zip(('upt', 'upt_alone'), L)}; R[f'info|{k}'] = np.array([[a[0], faults.KINDS.index(a[1]), a[2]] for a in info[0]] + [[-1] * 3] * (3 - len(info[0])))
    R['there'] = there[0].numpy().astype(bool); return R


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--panels', default='third_panels'); ap.add_argument('--out', required=True); ap.add_argument('--part', default='0/1'); ap.add_argument('--nets', default=','.join(NETS)); ap.add_argument('--limit', type=int, default=0, help='first windows of every network only (to try the program)'); a = ap.parse_args()
    torch.set_num_threads(1); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); part, parts = map(int, a.part.split('/')); N = {k: load(r)[0].eval() for k, r in RUNS.items()}; t0 = time.time()
    for n in a.nets.split(','):
        d = torch.load(Path(a.panels) / f'{n}.pt', weights_only=False); p = third.pool(d); masks = nested_masks(p['qnat']); R = {}; use = np.arange(len(d['X']))[:a.limit or None][part::parts]
        for i in use:
            for k, v in window(N, take(p, slice(i, i + 1)), {k: masks[k][i:i + 1] for k in third.LOST}, [third.seed(n, int(i), k) for k in range(4)]).items():
                R.setdefault(k, []).append(v)
        np.savez_compressed(out / f'{n}_{part}.npz', index=use, keys=np.array(d['keys'])[use], digest=d['digest'], **{k: np.stack(v) for k, v in R.items()}); print(n, len(use), 'windows', f'{time.time() - t0:.0f}s', flush=True)
    (out / 'systems.json').write_text(json.dumps(dict(runs=RUNS, announced=ANNOUNCED, silent=SILENT, lost=third.LOST, kinds=faults.KINDS, health=vars(silent.Health()), sets=SETS, rows=ROWS), indent=1))


if __name__ == '__main__':
    main()
