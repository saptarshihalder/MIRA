"""Silent faults that are put into the reports of a window. Nothing announces them; the calibration rows stay healthy.

The reports of a window are its queries in the order of time. A failing sensor works until an instant drawn uniformly from the window and is faulty from then on, in
one of the five ways of the literature on sensor networks (Ni et al. 2009, Sharma et al. 2010). Sizes are in calibration standard deviations of the sensor:

    stuck     repeats its last reading before the failure
    offset    a constant shift of 1 to 3, up or down
    drift     a shift that grows with every report by .05 to .2, up or down
    noise     Gaussian noise with a standard deviation of 1 to 2
    spikes    every third report, on average, is off by 3 to 10, up or down

inject returns the reports as they arrive and the mask of the true readings, which only the systems that are told may see.
"""
import numpy as np
import torch

KINDS = ('stuck', 'offset', 'drift', 'noise', 'spikes')


def fault(kind, x, t, last, rng):
    """x (Q,): readings of one sensor in the order of time, t: first faulty report. -> reported readings and which of them are false"""
    z = x.copy(); n = len(x) - t; bad = np.arange(len(x)) >= t; sign = rng.choice([-1., 1.])
    if kind == 'stuck':
        z[t:] = last
    elif kind == 'offset':
        z[t:] += sign * rng.uniform(1, 3)
    elif kind == 'drift':
        z[t:] += sign * rng.uniform(.05, .2) * np.arange(1, n + 1)
    elif kind == 'noise':
        z[t:] += rng.uniform(1, 2) * rng.standard_normal(n)
    else:
        hit = rng.random(n) < 1 / 3; z[t:] += hit * rng.choice([-1., 1.], n) * rng.uniform(3, 10, n); bad[t:] = hit
    return z, bad


def inject(b, k, seeds, kinds=KINDS, onset=None):
    """b: windows whose queries are in the order of time. k sensors fail in every window; seeds: one number or tuple per window. onset: first faulty report of all."""
    z = b['qx'].double().cpu().numpy().copy(); nat = b['qnat'].cpu().numpy() > 0; sx, sm = b['sx'].double().cpu().numpy(), b['sm'].cpu().numpy() > 0; ok = np.ones_like(z); info = []
    for i in range(len(z)):
        rng = np.random.default_rng(seeds[i]); P = z.shape[2]; use = rng.permutation(np.flatnonzero(nat[i].any(0)))[:k]; who = []
        for j in use:
            kind = kinds[rng.integers(len(kinds))]; t = int(rng.integers(z.shape[1])) if onset is None else onset; before = np.flatnonzero(nat[i, :t, j]); old = np.flatnonzero(sm[i, :, j])
            last = z[i, before[-1], j] if len(before) else (sx[i, old[rng.integers(len(old))], j] if len(old) else 0.)
            y, bad = fault(kind, z[i, :, j], t, last, rng); z[i, :, j] = np.clip(y, -20, 20) * nat[i, :, j]; ok[i, bad, j] = 0; who.append((int(j), kind, t))
        info.append(who)
    f = lambda a: torch.as_tensor(a, dtype=b['qx'].dtype, device=b['qx'].device)
    return f(z), f(ok), info
