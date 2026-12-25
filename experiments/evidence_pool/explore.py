"""Development of the final design on development windows: CRPS of every variant relative to one matched transformer (a_plain).

    python explore.py --folder <folder> --out results/explore.json
Input: c16.npz and m64.npz (imagine.py: writer n_any, reader a_plain, the critics of critic.py; 16 and 64 imagined rows), none.<network>.npz
(imagine.py: n_none with n_reader, o-type networks with at most one lost sensor) and tri.<network>.npz (density_only.py: writers of the third trial
alone, and the matched transformers). All networks have 3,000 training steps, one seed and no target sensor of these windows (--dev).
Every ratio is a geometric mean over the 92 groups of network and period, with a 95% t interval; gain is the difference in log loss in nats.
"""
import argparse, json, math
from pathlib import Path
import numpy as np
from scipy import stats

NETS = ('usgs_ny', 'usgs_wa', 'dwd_p', 'aurn_pm25'); LOST = (0, 3, 6, 8, 10); U, D, F = 'any|U', 'any|D', 'any|F'; H = lambda a, b: {a: .5, b: .5}


class Mixtures:
    """Files of imagine.py: the CRPS of every mixture with constant weights is a quadratic form, its probability of a reporting step is linear."""
    def __init__(s, files):
        Z = [np.load(f, allow_pickle=True) for f in files]; s.names = [str(n) for n in Z[0]['names']]; s.g = np.concatenate([z['groups'] for z in Z]); s.G, s.B = ({k: np.concatenate([z[f'{x}{k}'].astype(float) for z in Z]) for k in LOST} for x in 'GB')

    def __call__(s, spec, k):
        a = np.zeros(len(s.names)); a[[s.names.index(n) for n in spec]] = list(spec.values()); return np.einsum('e,nef,f->n', a, s.G[k], a), -np.log(np.maximum(s.B[k] @ a, 1e-12)).mean(1)


class Densities:
    """Files of density_only.py: the scores of single predictors."""
    def __init__(s, files):
        Z = [np.load(f) for f in files]; s.g = np.concatenate([z['g'] for z in Z]); s.R = {k: np.concatenate([z[k] for z in Z]).astype(float) for k in Z[0].files if k != 'g'}

    def __call__(s, spec, k):
        (n, _), = spec.items(); return s.R[f'{n}|{k}'].T


def compare(e, a, b):
    u = sorted(set(e.g)); gm = lambda v: np.array([v[e.g == i].mean() for i in u]); o = {}
    for k in LOST:
        (c, l), (d, m) = e(a, k), e(b, k); x, y = np.log(gm(c) / gm(d)), gm(m) - gm(l); h = [stats.t.ppf(.975, len(u) - 1) * v.std(ddof=1) / math.sqrt(len(u)) for v in (x, y)]
        o[k] = dict(ratio=float(np.exp(x.mean())), lo=float(np.exp(x.mean() - h[0])), hi=float(np.exp(x.mean() + h[0])), gain=float(y.mean()), gain_lo=float(y.mean() - h[1]), gain_hi=float(y.mean() + h[1]))
    return o


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--folder', required=True); ap.add_argument('--out', default='results/explore.json'); a = ap.parse_args(); P = Path(a.folder); each = lambda n: [P / f'{n}.{x}.npz' for x in NETS]
    A, M, B, C = Mixtures([P / 'c16.npz']), Mixtures([P / 'm64.npz']), Mixtures(each('none')), Densities(each('tri')); one = lambda n: {n: 1.}
    ROWS = [('writer', A, one(U), one(F)), ('imagined', A, one(D), one(F)), ('upt', A, H(U, D), one(F)), ('untied', A, H(U, F), one(F)), *((f'critic_{c}', A, H(U, f'any|K:{c}'), one(F)) for c in ('rank', 'jepa', 'target', 'all')), *((f'alone_{c}', A, one(f'any|K:{c}'), one(F)) for c in ('rank', 'jepa', 'target', 'all')),
            ('imagined64', M, one(D), one(F)), ('upt64', M, H(U, D), one(F)), ('one_upt', B, H('one|U', 'one|D'), one('F:any')), ('one_free', B, one('one|F'), one('F:any')), ('none_upt', B, H('none|U', 'none|D'), one('F:any')), ('none_writer', B, one('none|U'), one('F:any')), ('none_free', B, one('none|F'), one('F:any')),
            *((f'tri_{n}', C, one(n), one('plain')) for n in ('any', 'two', 'teach', 'lam3', 'plain_teach')), ('tri_two/any', C, one('two'), one('any')), ('tri_teach/any', C, one('teach'), one('any')), ('tri_lam3/any', C, one('lam3'), one('any'))]
    R = dict(windows={n: len(e.g) for n, e in (('A', A), ('M', M), ('B', B), ('C', C))}, groups=len(set(A.g)), lost=LOST, rows={n: dict(set='AMBC'[[A, M, B, C].index(e)], **{str(k): v for k, v in compare(e, x, y).items()}) for n, e, x, y in ROWS})
    Path(a.out).write_text(json.dumps(R, indent=1)); print(R['windows'], R['groups'])
    for n, v in R['rows'].items():
        print(f'{n:14s}', ' '.join('%.3f [%.3f,%.3f] %+.3f' % (v[str(k)]['ratio'], v[str(k)]['lo'], v[str(k)]['hi'], v[str(k)]['gain']) for k in LOST))
