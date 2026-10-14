"""Numerical checks of every inequality used in the proofs (about 20 s).
 1. e^t - 1 - t >= t^2 / (2 + 2|t|)
 2. Theorem 1 for random non-Gaussian laws on a finite grid and random experts, in a context T
 3. Theorem 2: the identity R_S = R_T + I - I' and max_S R_S <= J, for random laws P, Q on {0,1,2}^(P+1)
 4. Theorem 3: Gaussian law, a joint density matched on P + 1 patterns, recovered exactly; and the counterexample
 5. Theorem 4: evidence gate = conditional of the pool; J(pool) <= J(member) + log 1/w
"""
import itertools, math
import numpy as np
rng = np.random.default_rng(0)
t = np.linspace(-60, 12, 2_000_001)
print('1. min of e^t - 1 - t - t^2/(2+2|t|):', (np.exp(t) - 1 - t - t * t / (2 + 2 * np.abs(t))).min())

# 2 ------------------------------------------------------------- context t, sensors j, k; y on 5 values, readings on 4 values each
worst = np.inf
for trial in range(300):
    p = rng.gamma(rng.uniform(.1, 2), size=(5, 4, 4, 4)); p /= p.sum()                 # p(y, xt, xj, xk)
    M = {S: p.sum(tuple(i for i in (2, 3) if i not in S), keepdims=True) for S in ((), (2,), (3,), (2, 3))}
    c = {S: m / m.sum(0, keepdims=True) for S, m in M.items()}
    l = np.log(c[(2, 3)] * c[()] / (c[(2,)] * c[(3,)]))
    pc = c[(2, 3)]
    o = l.argsort(0); cw = np.take_along_axis(pc, o, 0).cumsum(0); k = (cw < .5).sum(0, keepdims=True).clip(max=4)
    med = np.take_along_axis(np.take_along_axis(l, o, 0), k, 0)
    MAD = (p * np.abs(l - med)).sum(); floor = MAD ** 2 / (8 + 2 * MAD)
    # best product of experts by cyclic multiplicative (iterative-scaling) updates from a random start
    g0, gj, gk = (np.log(rng.gamma(1, size=s)) for s in ((5, 4, 1, 1), (5, 4, 4, 1), (5, 4, 1, 4)))
    def risks():
        A = {(): g0, (2,): g0 + gj, (3,): g0 + gk, (2, 3): g0 + gj + gk}; out = 0; q = {}
        for S, a in A.items():
            a = np.broadcast_to(a, c[S].shape); lq = a - np.log(np.exp(a - a.max(0, keepdims=True)).sum(0, keepdims=True)) - a.max(0, keepdims=True)
            q[S] = np.exp(lq); out += (M[S] * (np.log(c[S]) - lq)).sum()
        return out, q
    for _ in range(60):
        _, q = risks(); px = {S: M[S].sum(0, keepdims=True) for S in M}
        g0 = g0 + .25 * np.log(sum(M[S].sum((2, 3), keepdims=True) for S in M) / sum((px[S] * q[S]).sum((2, 3), keepdims=True) for S in M))
        _, q = risks()
        gj = gj + .5 * np.log((M[(2,)] + M[(2, 3)].sum(3, keepdims=True)) / (px[(2,)] * q[(2,)] + (px[(2, 3)] * q[(2, 3)]).sum(3, keepdims=True)))
        _, q = risks()
        gk = gk + .5 * np.log((M[(3,)] + M[(2, 3)].sum(2, keepdims=True)) / (px[(3,)] * q[(3,)] + (px[(2, 3)] * q[(2, 3)]).sum(2, keepdims=True)))
    worst = min(worst, risks()[0] / floor)
print('2. optimized sum of excess losses / floor, smallest over 300 random laws:', round(worst, 3), '(must be >= 1)')

# 3 ------------------------------------------------------------- P = 4 readings, all on 3 values
P = 4; gap = 0.; slack = np.inf
for trial in range(200):
    p, q = (rng.gamma(rng.uniform(.2, 2), size=(3,) * (P + 1)) for _ in range(2)); p /= p.sum(); q /= q.sum()
    def m(a, keep): return a.sum(tuple(i for i in range(P + 1) if i not in keep), keepdims=True)
    def ckl(a, b):                                                                     # E KL(p(A | B) || q(A | B))
        ab = tuple(sorted(a + b))
        return (m(p, ab) * (np.log(m(p, ab) / m(p, b)) - np.log(m(q, ab) / m(q, b)))).sum()
    J = (p * np.log(p / q)).sum()
    T = tuple(sorted(rng.choice(np.arange(1, P + 1), rng.integers(1, P + 1), replace=False).tolist()))
    S = tuple(sorted(rng.choice(T, rng.integers(0, len(T) + 1), replace=False).tolist())); D = tuple(i for i in T if i not in S)
    RS, RT = ckl((0,), S), ckl((0,), T)
    I, I2 = (ckl(D, S), ckl(D, (0,) + S)) if D else (0., 0.)
    gap = max(gap, abs(RS - (RT + I - I2)))
    slack = min(slack, J - max(ckl((0,), A) for r in range(P + 1) for A in itertools.combinations(range(1, P + 1), r)))
print('3. identity error', gap, ' smallest J - max_S R_S', round(slack, 5))

# 4 ------------------------------------------------------------- Gaussian: conditionals of the readings from the P + 1 patterns
P = 6; err = 0.
for trial in range(200):
    A = rng.normal(size=(P + 1, P + 1)); Sig = A @ A.T + .1 * np.eye(P + 1); mu = rng.normal(size=P + 1)      # order: y, x
    full = np.linalg.solve(Sig[1:, 1:], Sig[1:, 0]); v = Sig[0, 0] - full @ Sig[1:, 0]; al = mu[0] - full @ mu[1:]
    Om, h = np.zeros((P, P)), np.zeros(P)
    for j in range(P):
        r = [i for i in range(P) if i != j]; R = np.array(r) + 1
        b = np.linalg.solve(Sig[np.ix_(R, R)], Sig[R, 0]); vj = Sig[0, 0] - b @ Sig[R, 0]; aj = mu[0] - b @ mu[R]       # what pattern -j teaches
        th = (b - full[r]) / full[j]; ka = (aj - al) / full[j]; ta = (vj - v) / full[j] ** 2
        Om[j, j] = 1 / ta; Om[j, r] = -th / ta; h[j] = ka / ta
    Sx = np.linalg.inv((Om + Om.T) / 2)
    err = max(err, np.abs(Sx - Sig[1:, 1:]).max() / np.abs(Sig).max(), np.abs(Sx @ h - mu[1:]).max())
print('4. law of the readings recovered from P + 1 predictions, worst error', err)
# y = x1 + noise, x2 irrelevant given x1: matched on {1,2}, {1}, {2} yet wrong with no sensor left
s1g2 = .5                                                                              # x1 | x2 ~ N(x2, s1g2) under both
var_p, var_q = 1. + s1g2, 9. + s1g2                                                    # x2 ~ N(0, 1) under P and N(0, 9) under Q
print('   counterexample: Var(y) with no sensor, truth', var_p + .1, 'model', var_q + .1)

# 5 -------------------------------------------------------------
e5, s5 = 0., np.inf
for trial in range(100):
    qs = [rng.gamma(.7, size=(3,) * 5) for _ in range(3)]; qs = [a / a.sum() for a in qs]; w = rng.dirichlet(np.ones(3)); p = rng.gamma(.7, size=(3,) * 5); p /= p.sum()
    Q = sum(a * b for a, b in zip(w, qs)); S = (1, 3); ax = (2, 4)
    direct = Q.sum(ax) / Q.sum(ax).sum(0, keepdims=True)
    ev = [a * b.sum(ax).sum(0, keepdims=True) for a, b in zip(w, qs)]
    e5 = max(e5, np.abs(direct - sum(e / sum(ev) * b.sum(ax) / b.sum(ax).sum(0, keepdims=True) for e, b in zip(ev, qs))).max())
    J = lambda b: (p * np.log(p / b)).sum(); s5 = min(s5, min(J(b) + math.log(1 / a) for a, b in zip(w, qs)) - J(Q))
print('5. evidence gate error', e5, ' smallest slack', round(s5, 4))
