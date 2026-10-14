"""Check of the forecast bound (Supplementary Note 3). For a joint density Q and sensor sets S in T, let
phi = log Q(y|x_T) - log Q(y|x_S). Forecast = E_Q[phi], realized cost = E_p[phi]. Claim: for every s with
log E_Q exp(s (phi - E_Q phi)) finite and any p, |E_p phi - E_Q phi| <= inf_{s>0} (J + max(psi(s), psi(-s))) / s.
Gaussian p and Q: every quantity is exact. phi is a quadratic form in z = (y, x), so psi has a closed form."""
import numpy as np
rng = np.random.default_rng(0)


def quad(S, idx):
    """log N(y | x_idx) as z'Az + c for z = (y, x) with covariance S and zero mean."""
    n = len(S); A = np.zeros((n, n))
    if len(idx):
        b = np.linalg.solve(S[np.ix_(idx, idx)], S[idx, 0]); v = S[0, 0] - S[0, idx] @ b
    else:
        b, v = np.zeros(0), S[0, 0]
    u = np.zeros(n); u[0] = 1; u[idx] = -b
    return -.5 * np.outer(u, u) / v, -.5 * np.log(2 * np.pi * v)


worst, used = 0., 0
for t in range(4000):
    P = rng.integers(2, 6); n = P + 1
    B = rng.normal(size=(n, n)); Q = B @ B.T + .3 * np.eye(n); C = np.eye(n) + .25 * rng.normal(size=(n, n)); p = C @ Q @ C.T
    T = np.sort(rng.choice(np.arange(1, n), rng.integers(1, P + 1), replace=False)); S = T[rng.random(len(T)) < .5]
    (A1, c1), (A2, c2) = quad(Q, T), quad(Q, S); A, c = A1 - A2, c1 - c2
    fq, fp = np.trace(A @ Q) + c, np.trace(A @ p) + c
    J = .5 * (np.trace(np.linalg.solve(Q, p)) - n + np.linalg.slogdet(Q)[1] - np.linalg.slogdet(p)[1])
    R = np.linalg.cholesky(Q); e = np.linalg.eigvalsh(R.T @ A @ R)
    best = np.inf
    for s in np.geomspace(1e-3, 50, 400):
        m = -np.inf
        for sg in (1, -1):
            d = 1 - 2 * sg * s * e
            m = max(m, np.inf if (d <= 0).any() else -.5 * np.log(d).sum() - sg * s * e.sum())
        best = min(best, (J + m) / s)
    if np.isfinite(best) and best > 0:
        worst = max(worst, abs(fp - fq) / best); used += 1
    assert abs(fq) < 1e9 and fq >= -1e-9                                      # the forecast is a mutual information, never negative
print('cases', used, 'largest |realized - forecast| / bound', round(worst, 4))
