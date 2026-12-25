"""Theorems 3 and 4 together: with imagined readings, P + 2 numbers control the answers of any predictor (Corollary in Supplementary Note, Section 5).

For random Gaussian laws p(y, x), random densities Q(x) with a hidden factor and random linear predictors r(y | x), every quantity has a closed form:
    max_S R_S  <=  R_T(r) + I_1 + ... + I_P + D,    T = all sensors.
    python theory/check_combined.py [number of laws]
"""
import itertools, sys
import numpy as np


def kl(m, A, n, B):
    """KL(N(m, A) || N(n, B))"""
    d = n - m; X = np.linalg.solve(B, A); return .5 * (np.trace(X) + d @ np.linalg.solve(B, d) - len(m) + np.linalg.slogdet(B)[1] - np.linalg.slogdet(A)[1])


def excess(law, S, a, b, v):
    """E KL(p(y | x_S) || N(b + a x_S, v)) for the Gaussian law of (y, x) with mean m and covariance C."""
    m, C = law; i = [j + 1 for j in S]
    if i:
        w = np.linalg.solve(C[np.ix_(i, i)], C[i, 0]); s = C[0, 0] - w @ C[i, 0]; e = m[0] - b - a @ m[i]; u = (w - a) @ C[np.ix_(i, i)] @ (w - a) + e * e
    else:
        s, u = C[0, 0], (m[0] - b) ** 2
    return .5 * (s / v + u / v - 1 + np.log(v / s))


def one(g):
    P = int(g.integers(2, 7)); R = int(g.integers(1, 4)); z = lambda *k: g.normal(size=k) * np.exp(g.normal() * .7)
    F = z(P + 1, P + 1); C = F @ F.T + np.diag(np.exp(g.normal(size=P + 1))); m = z(P + 1)                                                # the true law of (y, x)
    near = g.random() < .5; L = z(P, R); psi = np.exp(g.normal(size=P)); mu = z(P)                                                       # Q(x): readings independent given f ~ N(0, I)
    if near:                                                                                                                             # half of the densities lie close to the truth
        w, U = np.linalg.eigh(C[1:, 1:]); k = min(R, P); L = U[:, -k:] * np.sqrt(np.maximum(w[-k:] - w[0], 0)); psi = np.maximum(np.diag(C[1:, 1:]) - (L * L).sum(1), .1 * w[0]); mu = m[1:] + .1 * z(P)
    K = L @ L.T + np.diag(psi); a = np.linalg.solve(C[1:, 1:], C[1:, 0]) * near + z(P) * (.1 if near else 1); b = m[0] - a @ m[1:] + .3 * g.normal(); v = np.exp(g.normal())      # the predictor r(y | x) = N(b + a x, v)
    law, T = (m, C), range(P); full = excess(law, T, a, b, v); worst = -np.inf
    for S in itertools.chain.from_iterable(itertools.combinations(T, k) for k in range(P + 1)):
        S = list(S); U = [j for j in T if j not in S]
        if U:                                                                                                                            # the lost readings are averaged out under Q
            W = np.linalg.solve(K[np.ix_(S, S)], K[np.ix_(S, U)]).T if S else np.zeros((len(U), 0)); V = K[np.ix_(U, U)] - (W @ K[np.ix_(S, U)] if S else 0)
            worst = max(worst, excess(law, S, a[S] + a[U] @ W, b + a[U] @ (mu[U] - W @ mu[S]), v + a[U] @ V @ a[U]))
        else:
            worst = max(worst, full)
    readings = kl(m[1:], C[1:, 1:], mu, K); fill = sum(readings - kl(np.delete(m[1:], j), np.delete(np.delete(C[1:, 1:], j, 0), j, 1), np.delete(mu, j), np.delete(np.delete(K, j, 0), j, 1)) for j in T)
    B = np.linalg.solve(K, L).T; k = L.shape[1]; D = kl(B @ (m[1:] - mu), np.eye(k) - B @ L + B @ C[1:, 1:] @ B.T, np.zeros(k), np.eye(k))
    return worst, full, readings, fill, D, P


if __name__ == '__main__':
    g = np.random.default_rng(5); X = np.array([one(g) for _ in range(int(sys.argv[1]) if len(sys.argv) > 1 else 20000)]); w, f, r, i, d, P = X.T; q = w / (f + i + d)
    assert np.isfinite(X).all() and (X[:, :5] > -1e-9).all()
    print(len(X), 'laws | largest ratio of the worst excess loss to the bound', q.max().round(4), 'median', np.median(q).round(4), '| violations of Theorem 4', int((w > f + r + 1e-9).sum()), 'of the bound', int((w > f + i + d + 1e-9).sum()), 'of KL <= fill + D', int((r > i + d + 1e-9).sum()), 'of fill + D <= (P + 1) KL', int((i + d > (P + 1) * r + 1e-9).sum()))
