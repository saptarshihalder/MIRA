"""Certified intervals in windows of real data (PROTOCOL.md, third test): coverage under the worst failures and the length that this costs.

    python certify.py --panels third_panels --nets ca_flow,... --out results/third_certificate --part 0/4 [--every 2]

A window gives 48 calibration rows and 48 reports at random instants. The experiment uses the calibration rows in which all eleven sensors were read (at least 39) and six
reports drawn at random from those in which all were read, so that calibration rows and reports are exchangeable by design.

announced   For two reports: is the target covered under each of the 2,048 sets of surviving sensors? With one threshold for all sets together (certificate) and with one per
            set (the ordinary interval, valid only if the failures do not depend on the readings). Lengths for 0, 3, 6 and 9 sensors lost at random.
silent      The union over all sets of P - k sensors, k = 1 and 2. `sure`: the target is covered whatever the k false readings are. Lengths without a fault and with k faults
            of faults.py that have already begun.
attack      The most harmful single false reading: 11 sensors x 25 values from -6 to 6 calibration standard deviations. Coverage of intervals that take all readings as true if
            every report carries the most harmful one of these 275 false readings.
Lengths are in standard deviations of the calibration targets.
"""
import argparse, itertools, time
from pathlib import Path
import numpy as np
import torch
import certificate as C
import data
import faults
import third
from evaluate import load, predict
from joint import predictive, escape
from silent import patterns

ALPHA = (.05, .1); LOST = (0, 3, 6, 9); GRID = np.arange(-6, 6.01, .5); NS, LEAST, REPORTS = 48, 39, 6


def family(k, P=11):
    return torch.tensor([[0. if j in c else 1. for j in range(P)] for c in itertools.combinations(range(P), k)])


def nominal(e, y):
    """Is y inside the central 90% interval of the mixture?"""
    l, m, v = (t[0] for t in e); p = (l.exp() * .5 * torch.erfc((m - y[:, None]) / (2 * v).sqrt())).sum(-1); return ((p >= .05) & (p <= .95)).numpy()


@torch.no_grad()
def window(J, F, X, Y, seed):
    """X (96, P) with NaN for missing readings, Y (96,) -> dict of arrays, or None if too few rows are complete"""
    whole = np.isfinite(X).all(1); cal, rep = np.flatnonzero(whole[:NS]), NS + np.flatnonzero(whole[NS:]); rng = np.random.default_rng(seed); g = torch.Generator().manual_seed(int(rng.integers(2 ** 31)))
    if len(cal) < LEAST or len(rep) < REPORTS:
        return None
    rep = np.sort(rng.choice(rep, REPORTS, replace=False)); A, B, x, y = X[cal], Y[cal], X[rep], Y[rep]; n, P = A.shape; sd = B.std(ddof=1); D = C.LeaveOneOut(J, A, B); R = dict(n=n); full = torch.ones(1, P); few = lambda s, a: s.sum(0) < (1 - a) * (n + 1) - 1e-9
    size = lambda L, U: ((U - L).clamp_min(0) / sd).numpy(); hit = lambda L, U: ((torch.as_tensor(y, dtype=torch.float32) >= L) & (torch.as_tensor(y, dtype=torch.float32) <= U)).numpy()
    # announced failures: all 2,048 sets, two of the reports
    s = D.strangeness(torch.cat((D.x, D.readings(x[:2])), 1), torch.cat((D.y, D.targets(y[:2])), 1)); own, s = s[:, 0], s[:, 1:]; worst = own.amax(1); lost = np.stack([rng.permutation(P) for _ in range(2)])
    V = torch.ones(2, len(LOST), P); [V[r, i].__setitem__(torch.as_tensor(lost[r, :k]), 0.) for r in range(2) for i, k in enumerate(LOST)]; code = ((1 - V) @ 2. ** torch.arange(P)).long(); R['mask'] = V.numpy().astype(bool)
    for a in ALPHA:
        R[f'all|{a}'], R[f'one|{a}'] = np.packbits(few(s > worst[:, None, None], a).numpy(), -1), np.packbits(few(s > own[:, None], a).numpy(), -1)
    for name, t in (('all', None), ('one', own)):
        I = [D.intervals(D.readings(x[r:r + 1]), V[r], worst if t is None else t[:, code[r]], ALPHA) for r in range(2)]
        for a in ALPHA:
            R[f'length|{name}|{a}'] = np.stack([size(*i[a])[0] for i in I])
    # silent failures; the faults are put into the reports in calibration units
    m, u = A.mean(0), np.maximum(A.std(0), 1e-4 * (1 + np.abs(A.mean(0)))); b = dict(qx=torch.as_tensor((x - m) / u)[None], qnat=torch.ones(1, len(rep), P), sx=torch.as_tensor((A - m) / u)[None], sm=torch.ones(1, n, P)); Z = [x] + [faults.inject(b, k, [(*seed, k)], onset=0)[0][0].numpy() * u + m for k in (1, 2)]
    for k in (1, 2):
        V = family(k, P); t, law = D.silent(V, g); parts, lz = C.answers(D.w, D.readings(x), V); s = torch.maximum(-C.tail(C.heaviest(parts), D.targets(y)).log(), C.FIT * C.misfit(lz, law))
        for a in ALPHA:
            R[f'sure|{k}|{a}'] = few(s > t[:, None, None], a).all(-1).numpy()
        for c in (0, k):
            for a, (L, U) in D.intervals(D.readings(Z[c]), V, t, ALPHA, law).items():
                L, U, e = C.union(L, U); R[f'silent|{k}|{c}|{a}'] = np.stack((size(L, U), hit(L, U), e.numpy()))
    # intervals that take all readings as true
    for c in range(3):
        for a, (L, U) in D.intervals(D.readings(Z[c]), full, own[:, :1], ALPHA).items():
            R[f'trust|{c}|{a}'] = np.stack((size(L[:, 0], U[:, 0]), hit(L[:, 0], U[:, 0])))
    G = len(GRID); q = np.repeat(x[:, None], P * G, 1)
    for j in range(P):
        q[:, j * G:(j + 1) * G, j] = m[j] + GRID * u[j]
    q = q.reshape(-1, P); yq = np.repeat(y, P * G); s = torch.cat([-C.tail(C.heaviest(C.answers(D.w, D.readings(q[i:i + 275]), full)[0]), D.targets(yq[i:i + 275])).log()[..., 0] for i in range(0, len(q), 275)], 1)
    for a in ALPHA:
        R[f'attack|jackknife|{a}'] = few(s > own[:, :1], a).reshape(len(rep), -1).all(-1).numpy()
    st = data.attach_anchor(data.standardize(np.concatenate((A, x, q))[None], np.concatenate((B, y, yq))[None], np.ones((1, n, P)), n)); W = J.write(st); xs, ys = st['qx'], st['qy'][0]; one = torch.ones_like(xs)
    for name, f in dict(writer=lambda x, o: escape(*predictive(W, x, o)[:3]), pair=lambda x, o: predict(F['pair'], st, x, o), trained=lambda x, o: predict(F['trained'], st, x, o)).items():
        h = np.concatenate([nominal(f(xs[:, i:i + 552], one[:, i:i + 552]), ys[i:i + 552]) for i in range(0, len(ys), 552)]); R[f'nominal|{name}'], R[f'attack|{name}'] = h[:len(rep)], h[len(rep):].reshape(len(rep), -1).all(-1)
    R['x'], R['y'] = ((x[:2] - m) / u).astype('float32'), ((y[:2] - B.mean()) / sd).astype('float32'); return {k: np.array(v) for k, v in R.items()}


def turn(keys, every):
    """Every `every`-th window such that all targets take their turn: window of time i and target j are used if i + j is a multiple of `every`."""
    t, k = zip(*(str(x).split('|', 1) for x in keys)); i, j = (np.unique(v, return_inverse=True)[1] for v in (t, k)); return np.flatnonzero((i + j) % every == 0)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--panels', default='third_panels'); ap.add_argument('--nets', required=True); ap.add_argument('--out', required=True); ap.add_argument('--part', default='0/1'); ap.add_argument('--every', type=int, default=1); ap.add_argument('--limit', type=int, default=0); a = ap.parse_args()
    torch.set_num_threads(1); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); part, parts = map(int, a.part.split('/')); J = load('runs/g_joint_s1')[0].eval(); F = {k: [load(f'runs/{r}_plain_s{s}')[0].eval() for s in (1, 2)] for k, r in (('pair', 'f'), ('trained', 'q'))}; t0 = time.time()
    for n in a.nets.split(','):
        d = torch.load(Path(a.panels) / f'{n}.pt', weights_only=False); use = turn(d['keys'], a.every)[:a.limit or None][part::parts]; R, done = {}, []
        for i in use:
            r = window(J, F, d['X'][i], d['Y'][i], third.seed(n, int(i), 6))
            if r is not None:
                done.append(i); [R.setdefault(k, []).append(v) for k, v in r.items()]
        np.savez_compressed(out / f'{n}_{part}.npz', index=np.array(done), keys=np.array(d['keys'])[done], digest=d['digest'], asked=len(use), **{k: np.stack(v) for k, v in R.items()}); print(n, len(done), 'of', len(use), 'windows', f'{time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
