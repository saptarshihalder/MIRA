"""Episodes of the seven 2026 sensor networks for the evidence-gated joint network.

Sources: data_snapshots/v16 and v17 (the snapshots used by the earlier protocols). Training episodes come only from the
source periods of protocols v9/v10; the neighbour lists are computed on those periods as well (realdata_v16/v17.load).
Differences from realdata.episodes('source'): window starts are uniform over the source period instead of on a fixed
grid, and each episode also carries 48 query rows whose masks are drawn at training time.

Every array of an episode is standardized by its own support rows: inputs by the support mean and standard deviation of
the observed cells, the target by the support mean and standard deviation (floors relative to the magnitude), so the
network never sees physical units.
"""
import sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT / 'experiments' / 'lifted_cavity'))
import anchors as an                                              # noqa: E402
import realdata_v16, realdata_v17                                 # noqa: E402

NETS = {**{n: (realdata_v16, ROOT / 'data_snapshots' / 'v16') for n in realdata_v16.NETS},
        **{n: (realdata_v17, ROOT / 'data_snapshots' / 'v17') for n in realdata_v17.NETS}}
NS = NQ = 48
P = 11
_RAW = {}
EXCLUDE_DEV = False                                               # True: the targets of the development windows are not training targets either


PANEL_SEED = {**{n: 16161 for n in realdata_v16.NETS}, **{n: 17171 for n in realdata_v17.NETS}}


def raw(net):
    """Readings, times, neighbours and ids of a network; 'targets' are the sensors that may be training targets: all
    except the 48 test targets of the network, which are never a target during development or training."""
    if net not in _RAW:
        mod, folder = NETS[net]
        r = mod.load(net, folder); N = r['V'].shape[1]
        new, old = mod.new_targets(N, PANEL_SEED[net]); test = set(new) | (set(old) if EXCLUDE_DEV else set())
        _RAW[net] = dict(V=r['V'].astype(np.float32), ts=r['ts'], nbr=r['nbr'], ids=r['ids'], targets=np.array([i for i in range(N) if i not in test]))
    return _RAW[net]


def step(net, y):
    """Width of the reporting step around the target values y (in the units of the study), in the same units. River flow is
    reported to 0.01 below 10 ft3/s and to three significant digits above; pressure and temperature to 0.1; 0.1 ug/m3 is
    used for the air-quality networks."""
    y = np.asarray(y, float)
    if net.startswith('dwd'):
        return np.full(y.shape, .1)
    v = np.expm1(y)
    s = np.full(y.shape, .1) if net.startswith('aurn') else 10. ** (np.floor(np.log10(np.maximum(v, 1.) * (1 + 1e-6))) - 2).clip(-2)
    return np.log1p(v + s / 2) - np.log1p(np.maximum(v - s / 2, -.9))


def periods(net, split):
    """Source period of a network; 'train' = first 75%, 'val' = last 25% (design choices), 'full' = all (final fit)."""
    mod, _ = NETS[net]
    lo, hi = np.datetime64(mod.NETS[net][1]), np.datetime64(mod.SOURCE_END[net])
    lo, hi = lo.astype('datetime64[s]'), hi.astype('datetime64[s]')
    cut = lo + np.timedelta64(int(.75 * (hi - lo).astype(int)), 's')
    return {'train': (lo, cut), 'val': (cut, hi), 'full': (lo, hi)}[split]


def draw(net, split, n, rng, ns=NS, support_missing=.2, later=False, fail=None):
    """n episodes: x (n, ns + NQ, P) with NaN, y (n, ns + NQ), support mask. later: the instants of an episode in the order of time, support rows first. fail(x, times, ns, rng) puts false
    readings into the rows of an episode."""
    r = raw(net); V, ts, nbr = r['V'], r['ts'], r['nbr']
    win = np.timedelta64(NETS[net][0].NETS[net][4], 'D').astype('timedelta64[s]')
    lo, hi = periods(net, split)
    t = ts.astype('datetime64[s]')
    span = (hi - lo - win).astype(int)
    X, Y, M = [], [], []
    while len(X) < n:
        s = lo + np.timedelta64(int(rng.random() * span), 's')
        a, b = np.searchsorted(t, s), np.searchsorted(t, s + win)
        tgt = int(rng.choice(r['targets']))
        idx = a + np.flatnonzero(~np.isnan(V[a:b, tgt]))
        if len(idx) < ns + NQ:
            continue
        pick = rng.choice(idx, ns + NQ, replace=False); pick = np.sort(pick) if later else pick
        x = V[np.ix_(pick, nbr[tgt])]; x = x if fail is None else fail(x, pick, ns, rng)
        X.append(x); Y.append(V[pick, tgt]); M.append(~np.isnan(x[:ns]) & (rng.random((ns, P)) > support_missing))
    return np.stack(X), np.stack(Y), np.stack(M)


def standardize(X, Y, M, ns):
    """Per-episode standardization by the support rows. X may hold NaN; M is the support mask."""
    x0 = np.nan_to_num(X).astype(np.float64); y = Y.astype(np.float64); m = M.astype(np.float64)
    cnt = m.sum(1).clip(1)
    mean = (x0[:, :ns] * m).sum(1) / cnt
    sd = np.sqrt((((x0[:, :ns] - mean[:, None]) * m) ** 2).sum(1) / cnt)
    sd = np.maximum(sd, 1e-4 * (1 + np.abs(mean)))
    sx = (x0[:, :ns] - mean[:, None]) / sd[:, None] * m
    qnat = ~np.isnan(X[:, ns:])
    qx = np.clip((x0[:, ns:] - mean[:, None]) / sd[:, None], -20, 20) * qnat
    ym = y[:, :ns].mean(1); ys = np.maximum(y[:, :ns].std(1, ddof=1), 1e-4 * (1 + np.abs(ym)))
    return dict(sx=sx, sy=(y[:, :ns] - ym[:, None]) / ys[:, None], sm=m, qx=qx, qy=(y[:, ns:] - ym[:, None]) / ys[:, None],
                qnat=qnat.astype(np.float64), yloc=ym, yscale=ys)


def attach_anchor(d, K=2, chunk=2000):
    """Closed-form joint Gaussian (EM) and its supervised factor analysis: the structured hypothesis at initialization."""
    out = []
    for a in range(0, len(d['sx']), chunk):
        mu, sig = an.em_batched(d['sx'][a:a + chunk], d['sy'][a:a + chunk], d['sm'][a:a + chunk])
        out.append(an.fa_batched(mu, sig, K))
    anc = {k: torch.cat([o[k] for o in out]) for k in out[0]}
    t = {k: torch.as_tensor(v, dtype=torch.float32) for k, v in d.items() if k not in ('yloc', 'yscale')}
    t['yloc'], t['yscale'] = torch.as_tensor(d['yloc']), torch.as_tensor(d['yscale'])
    t['anc'] = {k: v.float() for k, v in anc.items()}
    return t


def drawn(nets, split, n_per_net, seed, ns=NS, exclude_dev=None, later=False, fail=None):
    """Concatenated standardized episodes of several networks (numpy), shuffled; 'net' holds the network index and 'qh' half the
    reporting step around every query target."""
    global EXCLUDE_DEV
    if exclude_dev is not None:
        EXCLUDE_DEV = exclude_dev
    rng = np.random.default_rng(seed)
    parts = [draw(net, split, n_per_net, rng, ns, later=later, fail=fail) for net in nets]
    X, Y, M = (np.concatenate([p[i] for p in parts]) for i in range(3))
    net = np.repeat(np.arange(len(nets)), n_per_net)
    o = rng.permutation(len(X))
    d = standardize(X[o], Y[o], M[o], ns); net = net[o]; h = np.zeros(d['qy'].shape)
    for i, name in enumerate(nets):
        h[net == i] = step(name, Y[o][net == i][:, ns:]) / 2
    d['qh'] = h / d['yscale'][:, None]
    return d, net


def pool(nets, split, n_per_net, seed, ns=NS):
    d, net = drawn(nets, split, n_per_net, seed, ns)
    t = attach_anchor(d)
    t['net'] = torch.as_tensor(net)
    return t


def panel_pool(p, sel=None):
    """A stored test panel (realdata.to_pool format) in this module's format: inputs are re-standardized because the
    stored ones used a floor of 0.1 in raw units; targets are standardized as realdata.zpool does."""
    q = p['pool']; sel = slice(None) if sel is None else sel
    sx, sm, qx, qn = (q[k][sel].double().numpy() for k in ('sx', 'sm', 'qx', 'qnat'))
    sy, qy = q['sy'][sel].double().numpy(), q['qy'][sel].double().numpy()
    X = np.concatenate([np.where(sm > 0, sx, np.nan), np.where(qn > 0, qx, np.nan)], 1)
    return attach_anchor(standardize(X, np.concatenate([sy, qy], 1), sm > 0, sx.shape[1]))
