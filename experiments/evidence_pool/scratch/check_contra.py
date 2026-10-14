"""R_S + R_T >= (E Delta)^2 on random discrete laws; Delta by linear programming over all ways of averaging the lost reading."""
import numpy as np
from scipy.optimize import linprog
rng = np.random.default_rng(0); worst = 0; k = 0; tight = []
def delta(qs, A):                       # min_r 1/2 |qs - A r|_1, r on the simplex; A: (ny, nu)
    ny, nu = A.shape; c = np.r_[np.zeros(nu), .5 * np.ones(ny)]
    G = np.block([[A, -np.eye(ny)], [-A, -np.eye(ny)]]); h = np.r_[qs, -qs]
    r = linprog(c, G, h, np.r_[np.ones(nu), np.zeros(ny)][None], [1.], method='highs'); return r.fun
for t in range(1500):
    ny, ns, nu = rng.integers(2, 6), rng.integers(1, 4), rng.integers(2, 5); a = 10 ** rng.uniform(-1, 1)
    p = rng.dirichlet(np.full(ny * ns * nu, a)).reshape(ny, ns, nu) + 1e-12; p /= p.sum()
    pT = p / p.sum(0); pS = p.sum(2) / p.sum((0, 2)); eps = 10 ** rng.uniform(-2, 1)
    qT = pT * np.exp(eps * rng.normal(size=pT.shape)); qT /= qT.sum(0); qS = pS * np.exp(eps * rng.normal(size=pS.shape)); qS /= qS.sum(0)
    RT = (p * np.log(pT / qT)).sum(); RS = (p.sum(2) * np.log(pS / qS)).sum(); D = sum(p[:, s].sum() * delta(qS[:, s], qT[:, s]) for s in range(ns))
    r = D ** 2 / (RS + RT); worst = max(worst, r); k += r > 1 + 1e-9; tight.append(r)
    # consistent answers: Delta must vanish
    if t < 200:
        Q = rng.dirichlet(np.full(ny * ns * nu, 1.)).reshape(ny, ns, nu) + 1e-9; d = max(delta(Q.sum(2)[:, s] / Q[:, s].sum(), Q[:, s] / Q[:, s].sum(0)) for s in range(ns)); assert d < 1e-9, d
print('violations', k, 'largest ratio', round(worst, 4), 'median', round(float(np.median(tight)), 4))
