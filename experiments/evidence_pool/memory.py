"""Remembered readings as further sensors (PROTOCOL.md, third test; planned while the scoring was running and before any of its results was read).

UPT and the matched transformers answer every report by itself. The number of columns of their tables is free, so what a sensor showed at other instants can be handed to them as
one more sensor, without new training. Every sensor, and the target, gets one further column: the value that its own readings at other instants predict for the instant of the row.

    prediction   a Gaussian process in time for the calibration values of the series: exponential or Matern-3/2 kernel with a share of noise, averaged over 48 combinations of
                 kernel, share and time and "no memory" with their probabilities given the calibration values. Exact, by filtering from both sides
    in a report  from the calibration values before and after it and the readings of earlier reports (values of the target are known in the calibration rows only)
    calibration  the column must be as reliable in the calibration rows as in the reports. Eight consecutive reports share a table; calibration row i takes the gaps of report
                 i mod 8 of the block, a to the last known value before it and b to the first one after it, and is predicted from the values that are at least a older or b younger. If a
                 report has values on one side only, the row uses the side that has more of them. A column with fewer than 12 values in the calibration rows stays empty

systems: upt, pair                  as in score_third.py (every report by itself)
         upt_memory, pair_memory    half of the answer without and half of the answer with the further columns, for both in the same way
         upt_columns, pair_columns  the answer with the further columns alone
         past                       the prediction of the target from its own calibration values alone, without any sensor

    for i in 0 1 2 3; do python memory.py --panels third_panels --out results/third_memory --every 4 --part $i/4 & done; wait
    for i in 0 1 2 3; do python memory.py --panels later_third_panels --out results/third_later_memory --every 1 --part $i/4 & done; wait
    python memory.py --out results/third_memory --summary results/third_memory/analysis.json
"""
import argparse, json, math, time
from pathlib import Path
import numpy as np
import torch
import data
import third
from analyze_second import ratio
from analyze_third import networks, read
from certify import turn
from evaluate import load, nested_masks, predict
from fetch_third import NETS
from score_third import RUNS, half, score, upt
from train import take

BLOCK, LEAST, NS = 8, 12, third.NS
SYSTEMS = ('upt', 'pair', 'upt_memory', 'pair_memory', 'upt_columns', 'pair_columns', 'past')
GRID = [(0, 0., 1.)] + [(k, c, t) for k in (0, 1) for c in (.5, .8, .95, .995) for t in (1.5, 4., 12., 36., 108., 324.)]          # kernel, share of the signal, hours
SMOOTH, SHARE, TAU = (np.array(v) for v in zip(*GRID)); RATE = np.where(SMOOTH == 1, math.sqrt(3) / TAU, 1 / TAU); PRIOR = np.log(np.r_[.1, np.full(len(GRID) - 1, .9 / (len(GRID) - 1))])
START = np.maximum(SHARE, 1e-8)[:, None, None] * np.eye(2)                                 # the state is the value and its slope, the slope in units of its own scale


def step(dt):
    """Transition matrices (..., G, 2, 2) of the state over dt (...,) hours."""
    x = RATE * dt[..., None]; e = np.exp(-np.minimum(x, 700)); A = np.zeros((*x.shape, 2, 2)); s = SMOOTH == 1; A[..., 0, 0] = np.where(s, (1 + x) * e, e); A[..., 0, 1] = np.where(s, x * e, 0); A[..., 1, 0] = np.where(s, -x * e, 0); A[..., 1, 1] = np.where(s, (1 - x) * e, 0); return A


def ahead(M, V, dt):
    A = step(dt); return np.einsum('...ab,...b->...a', A, M), A @ (V - START) @ np.swapaxes(A, -1, -2) + START


def forward(t, z):
    """Means (n, G, 2) and covariances of the state after every value of a series, and the log likelihood of all values for every pair of constants."""
    M, V = np.zeros((len(t), len(GRID), 2)), np.zeros((len(t), len(GRID), 2, 2)); m, P, l = np.zeros((len(GRID), 2)), START, np.zeros(len(GRID))
    for i in range(len(t)):
        if i:
            m, P = ahead(m, P, np.array(t[i] - t[i - 1]))
        s = P[:, 0, 0] + 1 - SHARE + 1e-6; e = z[i] - m[:, 0]; k = P[:, :, 0] / s[:, None]; m = m + k * e[:, None]; P = P - k[:, :, None] * P[:, None, 0, :]; l = l - .5 * (e * e / s + np.log(2 * math.pi * s)); M[i], V[i] = m, P
    return M, V, l


def inverse(P):
    a, b, c, d = P[..., 0, 0], P[..., 0, 1], P[..., 1, 0], P[..., 1, 1]; return np.stack((np.stack((d, -b), -1), np.stack((-c, a), -1)), -2) / (a * d - b * c)[..., None, None]


class Past:
    """The calibration values z of one series at the instants t (hours)."""
    def __init__(self, t, z):
        o = np.argsort(t, kind='stable'); self.t = t[o]; self.mean, self.sd = z.mean(), max(z.std(), 1e-9); self.z = (z[o] - self.mean) / self.sd; self.old = forward(self.t, self.z); self.new = forward(-self.t[::-1], self.z[::-1]); w = self.old[2] + PRIOR; w = np.exp(w - w.max()); self.w = w / w.sum()

    def predict(self, u, i, j, known=None):
        """Law of the series at the instants u given its values up to number i (-1: none) and from number j on (len: none), as means and variances (..., G) with the weights self.w."""
        t, f = known or (self.t, self.old); n = len(self.t); a, b = i >= 0, j < n; M, V = np.zeros((2, *u.shape, len(GRID), 2)), np.broadcast_to(START, (2, *u.shape, len(GRID), 2, 2)).copy(); turn_ = np.array([1., -1.])
        if a.any():
            M[0][a], V[0][a] = ahead(f[0][i[a]], f[1][i[a]], u[a] - t[i[a]])
        if b.any():
            r = n - 1 - j[b]; m, v = ahead(self.new[0][r], self.new[1][r], self.t[j[b]] - u[b]); M[1][b], V[1][b] = m * turn_, v * turn_[:, None] * turn_   # in reversed time the slope has the other sign
        A, B = inverse(V[0] + 1e-9 * START), inverse(V[1] + 1e-9 * START); P = inverse(A + B - inverse(START)); m = np.einsum('...ab,...b->...a', P, np.einsum('...ab,...b->...a', A, M[0]) + np.einsum('...ab,...b->...a', B, M[1]))
        return self.mean + self.sd * m[..., 0], self.sd ** 2 * (P[..., 0, 0] + 1 - SHARE)

    def reports(self, u, tr=(), zr=()):
        """Law of the series in the reports at u, which may use the readings zr of the reports at tr that lie before them, and the gaps to the last and to the next known value."""
        known = None; t = self.t; n = len(t)
        if len(tr):
            t = np.r_[t, tr]; o = np.argsort(t, kind='stable'); t = t[o]; known = t, forward(t, np.r_[self.z, (zr - self.mean) / self.sd][o])
        i, j = np.searchsorted(t, u - 1e-6) - 1, np.searchsorted(self.t, u + 1e-6); return *self.predict(u, i, j, known), np.where(i >= 0, u - t[np.maximum(i, 0)], np.inf), np.where(j < n, self.t[np.minimum(j, n - 1)] - u, np.inf)

    def rows(self, u, a, b):
        """The same prediction for calibration rows at u from the values that are at least a older or b younger."""
        n = len(self.t); before = lambda g: np.searchsorted(self.t, u - g + 1e-6) - 1; after = lambda g: np.searchsorted(self.t, u + g - 1e-6); i, j = before(a), after(b); p, q = after(a), before(b)
        f, g = np.isinf(b) & np.isfinite(a) & (n - p > i + 1), np.isinf(a) & np.isfinite(b) & (q + 1 > n - j); i, j = np.where(f, -1, np.where(g, q, i)), np.where(f, p, np.where(g, n, j)); return np.where((i < 0) & (j >= n), np.nan, self.predict(u, i, j)[0] @ self.w)


def tables(t, X, Y, there):
    """t (NS + R,) hours, X (NS + R, P) readings with nan where one is missing, Y (NS + R,), there (R, P): readings that have arrived. -> one table per block of reports, X (B, NS + BLOCK,
    2P + 1) and Y (B, NS + BLOCK), and the law of the target in every report given its own calibration values (log weights, means, variances)"""
    (R, P), B = there.shape, len(there) // BLOCK; tc, tr = t[:NS], t[NS:]; at, cal = np.full((R, P + 1), np.nan), np.full((B, NS, P + 1), np.nan); r = np.arange(B)[:, None] * BLOCK + np.arange(NS) % BLOCK
    for p in range(P + 1):
        z = X[:NS, p] if p < P else Y[:NS]; ok = np.isfinite(z)
        if ok.sum() < LEAST or np.ptp(z[ok]) < 1e-9:
            continue
        s = Past(tc[ok], z[ok]); h = np.flatnonzero(there[:, p]) if p < P else []; m, v, a, b = s.reports(tr, tr[h], X[NS + np.array(h), p]) if len(h) else s.reports(tr); at[:, p] = m @ s.w; cal[:, :, p] = s.rows(np.broadcast_to(tc, (B, NS)), a[r], b[r])
    own = (np.log(s.w + 1e-300)[None].repeat(R, 0), m, v) if ok.all() and np.ptp(z) >= 1e-9 else None; at = at.reshape(B, BLOCK, P + 1); few = np.isfinite(cal).sum(1) < LEAST; at[np.broadcast_to(few[:, None], at.shape)] = np.nan; cal[np.broadcast_to(few[:, None], cal.shape)] = np.nan
    return np.concatenate((np.concatenate((np.broadcast_to(X[:NS], (B, NS, P)), cal), 2), np.concatenate((np.where(there, X[NS:], np.nan).reshape(B, BLOCK, P), at), 2)), 1), np.concatenate((np.broadcast_to(Y[:NS], (B, NS)), Y[NS:].reshape(B, BLOCK)), 1), own


@torch.no_grad()
def window(N, t, X, Y, b, masks, g):
    """b: the window in the format of the networks. -> {announced|k: (systems, reports, 2)}: CRPS and probability below the target"""
    F = [N['one'], N['two']]; w, y, x = N['writer'].write(b), b['qy'], b['qx']; loc, scale = float(b['yloc'][0]), float(b['yscale'][0]); R = {}; flat = lambda e: tuple(v.flatten(0, 1)[None] for v in e)
    for k, q in masks.items():
        Z, V, own = tables(t, X, Y, q[0].numpy() > 0); c = data.attach_anchor(data.standardize(Z, V, np.isfinite(Z[:, :NS]), NS)); there = c['qnat'].float(); assert torch.allclose(c['qy'].flatten(), y[0], atol=1e-4)
        E = dict(upt=upt(N, w, b, x, q, g()), pair=predict(F, b, x, q), upt_columns=flat(upt(N, N['writer'].write(c), c, c['qx'], there, g())), pair_columns=flat(predict(F, c, c['qx'], there))); E |= dict(upt_memory=half(E['upt'], E['upt_columns']), pair_memory=half(E['pair'], E['pair_columns']))
        E['past'] = tuple(torch.as_tensor(v, dtype=torch.float64)[None] for v in (own[0], (own[1] - loc) / scale, own[2] / scale ** 2)); R[f'announced|{k}'] = np.stack([np.stack(score(tuple(v.double() for v in E[s]), y.double()), -1) for s in SYSTEMS])
    return R


def summary(folder, out):
    nets = sorted({f.name.rsplit('_', 1)[0] for f in Path(folder).glob('*_[0-9]*.npz')}); A, G, N = read(folder, nets); res = dict(windows=len(G), groups=len(set(G)), per_network={n: int((N == n).sum()) for n in nets}, ratio={}, cover90={})
    pairs = [(s, 'pair') for s in SYSTEMS if s != 'pair'] + [('upt_memory', 'pair_memory'), ('upt_memory', 'upt'), ('upt_columns', 'pair_columns'), ('upt_memory', 'past'), ('pair', 'past'), ('pair_memory', 'past')]; print(res['windows'], 'windows,', res['groups'], 'groups | 0, 3, 6, 9 lost sensors | networks as units')
    for x, y in pairs:
        for k in third.LOST:
            c = lambda s: A[f'announced|{k}'][:, SYSTEMS.index(s), :, 0].astype(float).mean(-1); res['ratio'][f'{x}/{y}|{k}'] = ratio(c(x), c(y), G) | dict(networks=networks(c(x), c(y), G))
        v = [res['ratio'][f'{x}/{y}|{k}'] for k in third.LOST]; print(f'  {x + " / " + y:28s}', ' '.join(f"{z['ratio']:.3f} [{z['lo']:.3f}, {z['hi']:.3f}]" for z in v), '|', ' '.join(f"{z['networks']['ratio']:.3f} [{z['networks']['lo']:.3f}, {z['networks']['hi']:.3f}]" for z in v))
    for s in SYSTEMS:
        res['cover90'][s] = [float(np.mean([((p := A[f'announced|{k}'][G == g, SYSTEMS.index(s), :, 1]) >= .05).astype(float).mean() - (p > .95).mean() for g in sorted(set(G))])) for k in third.LOST]
    print('targets inside the central 90% interval', {s: np.round(v, 3).tolist() for s, v in res['cover90'].items()}); print('each network, nine lost:', {f'{x}/{y}': {n: round(v, 2) for n, v in res['ratio'][f'{x}/{y}|9']['networks']['each'].items()} for x, y in (('upt_memory', 'pair'), ('pair_memory', 'pair'), ('past', 'pair'))}); Path(out).write_text(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--panels', default='third_panels'); ap.add_argument('--out', required=True); ap.add_argument('--nets', default=','.join(NETS)); ap.add_argument('--every', type=int, default=4); ap.add_argument('--part', default='0/1'); ap.add_argument('--summary', default=''); a = ap.parse_args()
    if a.summary:
        return summary(a.out, a.summary)
    torch.set_num_threads(1); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); part, parts = map(int, a.part.split('/')); N = {k: load(RUNS[k])[0].eval() for k in ('writer', 'one', 'two')}; t0 = time.time()
    for n in a.nets.split(','):
        d = torch.load(Path(a.panels) / f'{n}.pt', weights_only=False); p = third.pool(d); masks = nested_masks(p['qnat']); use = turn(d['keys'], a.every)[part::parts]; R = {}
        for i in use:
            g = lambda: torch.Generator().manual_seed(int(np.random.default_rng(third.seed(n, int(i), 30)).integers(2 ** 31))); t = d['time'][i] / 3600.
            for k, v in window(N, t - t.min(), d['X'][i].astype(float), d['Y'][i].astype(float), take(p, slice(i, i + 1)), {k: masks[k][i:i + 1] for k in third.LOST}, g).items():
                R.setdefault(k, []).append(v.astype('float32'))
        np.savez_compressed(out / f'{n}_{part}.npz', index=use, keys=np.array(d['keys'])[use], digest=d['digest'], **{k: np.stack(v) for k, v in R.items()}); print(n, len(use), 'windows', f'{time.time() - t0:.0f}s', flush=True)
    (out / 'systems.json').write_text(json.dumps(dict(runs=RUNS, systems=SYSTEMS, lost=third.LOST, block=BLOCK, least=LEAST, every=a.every), indent=1))


if __name__ == '__main__':
    main()
