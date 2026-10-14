"""hidden_error against the closed form: one world, Gaussian truth."""
import sys, torch, math; sys.path.insert(0, 'theory'); sys.path.insert(0, '.')
import patterns as T; from joint import Worlds
P = T.P
for t in range(6):
    g = torch.Generator().manual_seed(t); e = [0., .02, .1, .3, .6, 1.][t]; K = 3
    L = torch.randn(1, 1, P, K, generator=g); psi = torch.full((1, 1, P), .3); z = torch.zeros(1, 1); tiny = torch.full((1, 1), 1e-9)
    q = Worlds(z, torch.zeros(1, 1, P), psi, L, z, z + .1, torch.zeros(1, 1, K), tiny, tiny); L2 = L + e * torch.randn(1, 1, P, K, generator=g); m2 = e * torch.randn(1, 1, P, generator=g)
    w = Worlds(z, m2, psi, L2, z, z + .1, torch.zeros(1, 1, K), tiny, tiny); x, _ = T.sample(w, 4000, g)
    Ld, m, S = L[0, 0].double(), m2[0, 0].double(), (L2[0, 0] @ L2[0, 0].T + torch.diag(psi[0, 0])).double(); Ai = torch.linalg.inv(torch.eye(K) + Ld.T @ Ld / psi[0, 0, 0].double()); W = Ai @ Ld.T / psi[0, 0, 0].double()
    C = Ai + W @ S @ W.T; mu = W @ m; exact = .5 * (torch.trace(C) - K + mu @ mu - torch.logdet(C)).item()
    print(f'size {e}: exact {exact:.5f} | returned {T.hidden_error(q, w, x)}')

# several worlds: the estimate for more inner draws, and Theorem 3 itself: KL <= sum of fill-in losses + D <= (P + 1) KL
from joint import predictive
for t in range(4):
    g = torch.Generator().manual_seed(50 + t); e = [.03, .1, .3, 1.][t]; w = T.law(t); q = Worlds(torch.log_softmax(w.logw + e * torch.randn(1, 3, generator=g), -1), w.mu + e * torch.randn(1, 3, P, generator=g), w.psi * torch.exp(e * torch.randn(1, 3, P, generator=g)), w.L + e * torch.randn(1, 3, P, 3, generator=g), w.muy, w.psiy, w.Ly, w.eps, w.tau)
    x, _ = T.sample(w, 4000, g); f = lambda m: (predictive(w, x[None], m)[3] - predictive(q, x[None], m)[3]).mean().item(); o = torch.ones(1, 4000, P); K = f(o); I = 0
    for j in range(P):
        m = o.clone(); m[..., j] = 0; I += K - f(m)
    D = [T.hidden_error(q, w, x, inner=k) for k in (32, 128, 512)]; print(f'size {e}: KL {K:.4f} fill {I:.4f} D {[tuple(round(v, 5) for v in d) for d in D]} KL <= fill + D: {K <= I + D[1][0]}, ratio {K / (I + D[1][0]):.3f}, fill + D <= (P+1) KL: {I + D[1][0] <= (P + 1) * K}')
