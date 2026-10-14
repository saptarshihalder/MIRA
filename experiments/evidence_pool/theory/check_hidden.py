"""Theorem 3 on random laws: KL(p(x) || Q(x)) <= sum_j I_j + D <= (P + 1) KL(p(x) || Q(x)), D = KL(mean posterior of the
hidden state || its prior).   python theory/check_hidden.py <seed> <gauss|pool>   (the paper uses gauss 0, gauss 1, pool 0)"""
import numpy as np, sys
rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 0); part = sys.argv[2] if len(sys.argv) > 2 else 'gauss'
def kl(m, S, n, T):                     # KL(N(m,S) || N(n,T))
    d = len(m); Ti = np.linalg.inv(T); return .5 * (np.trace(Ti @ S) - d + (n - m) @ Ti @ (n - m) + np.linalg.slogdet(T)[1] - np.linalg.slogdet(S)[1])
if part == 'gauss':                     # one world, Gaussian truth: everything in closed form
    lo, hi, old, viol = [], [], [], 0
    for t in range(12000):
        P, R = rng.integers(2, 9), rng.integers(1, 4); L = rng.normal(size=(P, R)) * 10 ** rng.uniform(-1, 1.3); psi = 10 ** rng.uniform(-2, 1, P); T = L @ L.T + np.diag(psi)
        if rng.random() < .5:           # truth close to Q
            B = np.eye(P) + 10 ** rng.uniform(-3, 0) * rng.normal(size=(P, P)); S = B @ T @ B.T; m = 10 ** rng.uniform(-3, 1) * np.sqrt(np.diag(T)) * rng.normal(size=P)
        else:
            B = rng.normal(size=(P, P + 1)) * 10 ** rng.uniform(-1, 1); S = B @ B.T + 1e-3 * np.eye(P); m = rng.normal(size=P) * 10 ** rng.uniform(-1, 1)
        n = np.zeros(P); K = kl(m, S, n, T)
        if K < 1e-7: continue
        I = [K - kl(np.delete(m, j), np.delete(np.delete(S, j, 0), j, 1), np.zeros(P - 1), np.delete(np.delete(T, j, 0), j, 1)) for j in range(P)]
        A = np.eye(R) + (L.T / psi) @ L; Ai = np.linalg.inv(A); W = Ai @ (L.T / psi); D = kl(W @ m, Ai + W @ S @ W.T, np.zeros(R), np.eye(R))
        s = sum(I) + D; lo.append(K / s); hi.append(s / ((P + 1) * K)); viol += (K > s * (1 + 1e-7)) + (s > (P + 1) * K * (1 + 1e-7)); G = np.linalg.inv(T); g = np.sqrt(np.diag(G)); old.append(sum(I) / np.linalg.eigvalsh(G / np.outer(g, g))[0] / s)
    print('gauss', len(lo), 'violations', viol, 'max KL/(sum I + D)', round(max(lo), 6), 'max (sum I + D)/((P+1)KL)', round(max(hi), 6), '| old bound / new bound: quantiles', np.round(np.quantile(old, [0, .05, .25, .5, .75, .95]), 2))
if part == 'pool':                      # discrete hidden states, discrete readings: exact sums, any (non-Gaussian) truth
    lo, hi, viol = [], [], 0
    for t in range(12000):
        P, H = rng.integers(2, 5), rng.integers(1, 5); K = rng.integers(2, 4, P); nu = rng.dirichlet(np.ones(H)); f = [rng.dirichlet(np.full(k, 10 ** rng.uniform(-.7, 1)), H) + 1e-6 for k in K]; f = [v / v.sum(1, keepdims=True) for v in f]
        J = nu.reshape(-1, *[1] * P)
        for j in range(P): J = J * f[j].reshape(H, *[K[j] if i == j else 1 for i in range(P)])
        q = J.sum(0); p = rng.dirichlet(np.full(q.size, 10 ** rng.uniform(-.5, 1))).reshape(q.shape) + 1e-9
        if rng.random() < .5: p = q * np.exp(10 ** rng.uniform(-2, .5) * rng.normal(size=q.shape))
        p /= p.sum(); k = lambda a, b: float((a * np.log(a / b)).sum()); Kx = k(p, q)
        if Kx < 1e-8: continue
        I = [Kx - k(p.sum(j), q.sum(j)) for j in range(P)]; nb = (p[None] * J / q[None]).reshape(H, -1).sum(1); D = k(nb, nu); s = sum(I) + D
        lo.append(Kx / s); hi.append(s / ((P + 1) * Kx)); viol += (Kx > s * (1 + 1e-8)) + (s > (P + 1) * Kx * (1 + 1e-8))
    print('pool ', len(lo), 'violations', viol, 'max KL/(sum I + D)', round(max(lo), 6), 'max (sum I + D)/((P+1)KL)', round(max(hi), 6))
