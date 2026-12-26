"""Checks the exact computations of the programs in about two minutes, without downloads and without trained networks.

    python selftest.py

What Theorems 2 to 6 say about a joint density holds for every density, also for one that a network with random weights has written. A small network with random weights therefore reads a made-up table
(48 calibration rows, 11 sensors, some readings missing), and what the programs compute from its density is compared with a second way:

1  all sets at once       log Q(x_S) and log Q(y | x_S) for the 2,048 sets of sensors at once (silent.py, certificate.py, groups.py) against one set after the other (joint.py)
2  conditioning           one set after the other (joint.py) against the full covariance matrix of every world (numpy)
3  a lost reading         the answer without a sensor against the mean of the answers over all values that the sensor could have reported
4  silent failures        the filters over the sets of failed sensors (silent.py, stream.py) against the sum over all histories
5  changing conditions    the chain of hidden states (groups.py) against the sum over all histories
6  certificate            the interval of a set of sensors does not depend on the other readings, whatever they are; the union of these intervals contains the target as often as Theorem 6 guarantees,
                          although one sensor reports false readings and the network has random weights
7  theorems               every inequality of the proofs on random laws (theory/check_proofs.py), the price of an unknown history (theory/stream.py), and that every rule which holds against false sensors
                          contains such a union (theory/necessity.py) and is, in the worst case, as long as with twice as many announced failures (theory/double.py)

Every line gives the largest difference that was found and the limit. The program ends with an error if a limit is exceeded.
"""
import itertools, math, re, subprocess, sys, time
from pathlib import Path
import numpy as np
import torch
import certificate, groups, lattice, silent, stream
from certify import family
from joint import ESCAPE, LOG2PI, SIZES, JointNet, escape, mix_logpdf, predictive
from theory import groups as hidden, stream as price

NS, P = 48, 11; HERE = Path(__file__).resolve().parent; failed = []; start = time.time()


def check(name, value, limit, least=False):
    ok = value >= limit if least else value <= limit; failed.extend([] if ok else [name]); print(f"{'ok    ' if ok else 'FAILED'} {name}: {value:.2g} ({'at least' if least else 'at most'} {limit:g})   {time.time() - start:.0f}s", flush=True)


def table(rng, n=2 * NS, lost=.05, shuffled=False):
    """A made-up window: eleven sensors and a target that follow three common factors, rounded, some readings missing"""
    t = np.linspace(0, 6, n); f = np.stack((np.sin(t), np.cos(2.3 * t), rng.normal(size=n)), 1); Z = f @ rng.normal(size=(P + 1, 3)).T + .3 * rng.normal(size=(n, P + 1)); X, Y = np.round(10 + 3 * Z[:, :P], 1), np.round(5 + 2 * Z[:, P], 1)
    X[rng.random(X.shape) < lost] = np.nan; o = rng.permutation(n) if shuffled else np.arange(n); return X[o], Y[o]


def network(seed, **more):
    torch.manual_seed(seed); J = JointNet(d=32, layers=2, ff=64, slide=3, sizes=True, pair=True, use_repeat=False, **more).eval()
    for p in J.parameters():
        if p.dim() > 1:
            torch.nn.init.normal_(p, std=.05)
    return J


def written(J, X, Y):
    b = stream.window(X, Y, np.isfinite(X[:NS]), NS); return J.write(b).to(torch.float64), b['qx'].double(), b['qnat'].double(), b['qy'].double()


def normal(d, K):
    return -.5 * (d @ np.linalg.solve(K, d) + np.linalg.slogdet(K)[1] + len(d) * LOG2PI)


def matrices(w, x, y, S):
    """log Q(x_S) and log Q(y | x_S) from the full covariance matrix of the readings and the target in every world and size"""
    mu, psi, L = (torch.cat(t, 1)[0].numpy() for t in ((w.mu.transpose(1, 2), w.muy[:, None]), (w.psi.transpose(1, 2), w.psiy[:, None]), (w.L.transpose(1, 2), w.Ly[:, None]))); one, two = [], []; i = [*S, P]; z = np.r_[x[S], y]
    for c in range(mu.shape[1]):
        for s, size in enumerate(SIZES):
            K = size ** 2 * (L[:, c] @ L[:, c].T + np.diag(psi[:, c]))[np.ix_(i, i)]; d = z - mu[i, c]; g = float(w.logw[0, c] + w.ls[0, c, s]); T = K.copy(); T[-1, -1] += float(w.tau[0, c]); e = float(w.eps[0, c]); one.append(g + (normal(d[:-1], K[:-1, :-1]) if len(S) else 0.)); two += [g + math.log1p(-e) + normal(d, K), g + math.log(e) + normal(d, T)]
    x = np.logaddexp.reduce(one); y = [math.log1p(-sum(a for a, _ in ESCAPE)) + np.logaddexp.reduce(two) - x] + [math.log(a) + normal(np.array([y]), np.array([[b * b]])) for a, b in ESCAPE]; return x, np.logaddexp.reduce(y)


def histories(P, T, start, fail, mend):
    """All histories of the sets of failed sensors, (H, T) numbers of sets, and their log probabilities"""
    H = np.array(list(itertools.product(range(2 ** P), repeat=T))); bad = (H[..., None] >> np.arange(P)) & 1; a, b = bad[:, :-1], bad[:, 1:]
    return H, np.log(np.where(bad[:, 0], start, 1 - start)).sum(1) + np.log(np.where(a, np.where(b, 1 - mend, mend), np.where(b, fail, 1 - fail))).sum((1, 2))


@torch.no_grad()
def main():
    torch.set_num_threads(1); rng = np.random.default_rng(0); V = silent.patterns(P).double(); J = network(0, mosaic=32); X, Y = table(rng); w, z, there, y = written(J, X, Y); Q = 3; z, there, y = z[:, :Q], there[:, :Q], y[:, :Q]; w32 = w.to(torch.float32)

    # 1 all sets at once, in single precision as in the programs; the number of a set counts the missing sensors in silent.py and certificate.py and the members in groups.py
    H = silent.Health(); e = H.evidence(w32, z.float(), there.float()); parts, lz = certificate.answers(w32, z.float()); a, ay, _ = groups.tables(w32, z.float(), there.float(), y.float()); worst = np.zeros(5); full = 2 ** P - 1
    for k in rng.choice(2 ** P, 40, replace=False):
        m = there * V[k]; law = predictive(w, z, m); one = law[3][0] + (H.false(z) * there * (1 - V[k])).sum(-1)[0]; have = (there[0] > 0).all(1); target = mix_logpdf(*escape(*law[:3]), y)[0]; members = full - int(k)
        both = torch.logsumexp(torch.cat([(l - .5 * (LOG2PI + v.log() + (y.float()[:, :, None, None] - c) ** 2 / v))[0][:, int(k) if l.shape[2] > 1 else 0].expand(Q, -1) for l, c, v in ([t.expand(1, Q, -1, -1) if t.shape[1] == 1 else t for t in p] for p in parts)], -1), -1)
        worst = np.maximum(worst, [float(t.abs().max()) for t in (e[0, :, k] - one, (lz[0, :, k] - predictive(w, z, V[k].expand_as(z))[3][0])[have], (both - target)[have], a[:, members] - law[3][0], (ay - a)[:, members] - mix_logpdf(*law[:3], y)[0])])
    for name, v, limit in zip(('1 silent.py, evidence of a report under 40 of the 2,048 sets', '1 certificate.py, log Q(x_S)', '1 certificate.py, log Q(y | x_S)', '1 groups.py, log Q(x_S)', '1 groups.py, log Q(y | x_S)'), worst, (2e-3, 2e-3, 2e-3, 2e-3, 2e-3)):
        check(name, v, limit)

    # 2 conditioning
    w2, z2, there2, y2 = written(network(1), X, Y); worst = [0., 0.]
    for q in range(8):
        S = np.flatnonzero(there2[0, q].numpy() * (rng.random(P) > .4)); m = torch.zeros(1, 1, P, dtype=torch.float64); m[0, 0, S] = 1; law = predictive(w2, z2[:, [q]], m); x, t = matrices(w2, z2[0, q].numpy(), float(y2[0, q]), S)
        worst = [max(worst[0], abs(float(law[3]) - x)), max(worst[1], abs(float(mix_logpdf(*escape(*law[:3]), y2[:, [q]])) - t))]
    check('2 log Q(x_S) against covariance matrices', worst[0], 1e-6); check('2 log Q(y | x_S) against covariance matrices', worst[1], 1e-6)

    # 3 a lost reading: the integral of Q(y | x_S, x_j) Q(x_j | x_S) over x_j
    grid = torch.arange(-60, 60, .004, dtype=torch.float64); j = int(torch.nonzero(there[0, 0])[2]); m = there[:, :1].clone(); without = m.clone(); without[..., j] = 0; targets = torch.tensor([-.7, 0., .4], dtype=torch.float64); mass, mean = 0., 0.
    for g in grid.split(5000):
        x = z[:, :1].expand(1, len(g), P).clone(); x[0, :, j] = g; law = predictive(w, x, m.expand_as(x)); mass = mass + law[3].exp().sum(); mean = mean + torch.stack([(mix_logpdf(*escape(*law[:3]), t.expand(1, len(g))) + law[3]).exp().sum() for t in targets])
    law = predictive(w, z[:, :1], without); direct = torch.stack([mix_logpdf(*escape(*law[:3]), t.expand(1, 1))[0, 0].exp() for t in targets])
    check('3 log Q(x_S) against the integral over the lost reading', abs(float((mass * .004).log() - law[3])), 1e-6); check('3 answer without the sensor against the mean over its readings, relative', float((mean / mass / direct - 1).abs().max()), 1e-6)

    # 4 silent failures: three sensors, four rows
    worst = [0., 0.]
    for _ in range(3):
        h = silent.Health(start=.1, fail=.07, mend=.2); e = rng.normal(0, 2, (4, 8)); G, lp = histories(3, 4, h.start, h.fail, h.mend); f = h.filter(torch.tensor(e)[None])[0].double().exp().numpy()
        for t in range(4):
            g = lp + e[np.arange(t + 1), G[:, :t + 1]].sum(1); g = np.exp(g - np.logaddexp.reduce(g)); worst[0] = max(worst[0], np.abs(np.bincount(G[:, t], g, 8) - f[t]).max())
        c = rng.normal(0, 2, (2, 3)); r = e[:2]; G, lp = histories(3, 4, stream.START, stream.FAIL / 2, stream.MEND / 2); f = stream.history(torch.tensor(r), c, [0., 2.], [1., 3.])[0].double().exp().numpy(); good = 1 - ((np.arange(8)[:, None] >> np.arange(3)) & 1); own = [(good @ c[0])[G[:, 0]], r[0][G[:, 1]], (good @ c[1])[G[:, 2]], r[1][G[:, 3]]]
        for i, use in ((0, (0, 1, 2)), (1, (0, 1, 2, 3))):                                                  # all calibration rows and the reports up to this one
            g = lp + sum(own[t] for t in use); g = np.exp(g - np.logaddexp.reduce(g)); worst[1] = max(worst[1], np.abs(np.bincount(G[:, (1, 3)[i]], g, 8) - f[i]).max())
    check('4 silent.py, probabilities of the sets against all 4,096 histories', worst[0], 1e-6); check('4 stream.py, the same with calibration rows between the reports', worst[1], 1e-6)

    # 5 changing conditions
    check('5 groups.py, two sensors and four rows, against all 104,976 histories', max(hidden.exact(rng) for _ in range(2)), 1e-6)

    # 6 certificate: the table of every window is in random order, so that calibration rows and reports are exchangeable; one sensor reports false readings
    K = family(1); differ, inside, cover, alpha, n = 0., True, [], .1, 12
    for i in range(8):
        X, Y = (a[:NS + n] for a in table(rng, lost=0, shuffled=True)); D = certificate.LeaveOneOut(J, X[:NS], Y[:NS]); t, law = D.silent(K, torch.Generator().manual_seed(i)); s = rng.integers(P, size=n); r = np.arange(n); false = X[NS:].copy(); false[r, s] = X[:NS].mean(0)[s] + X[:NS].std(0)[s] * rng.choice([-1, 1], n) * rng.choice([.5, 2, 8, 1e4], n)
        (L, U), (A, B) = (D.intervals(D.readings(x), K, t, (alpha,), law)[alpha] for x in (X[NS:], false)); s = torch.as_tensor(s); r = torch.as_tensor(r); same = lambda a, b: float(torch.where(a == b, 0., (a - b).abs()).max()); differ = max(differ, same(L[r, s], A[r, s]), same(U[r, s], B[r, s]))
        lo, hi, _ = certificate.union(A, B); e = L[r, s] <= U[r, s]; inside &= bool(((lo <= L[r, s]) & (U[r, s] <= hi))[e].all()); y = torch.as_tensor(Y[NS:]).float(); cover.append(float(((lo <= y) & (y <= hi)).double().mean()))
    check('6 interval of ten sensors, change by the reading of the eleventh', differ, 0.); check('6 the union contains the interval of the ten true sensors (1 = always)', float(inside), 1., True); check('6 share of covered targets with a false reading in every report, guarantee', float(np.mean(cover)), 1 - 2 * alpha, True)

    # all subsets of the working sensors have a say: P 2^(P - 1) comparisons against the search through all subsets (a bit of the index is a missing sensor)
    L = torch.randn(9, 64, generator=torch.Generator().manual_seed(4)); U = L + 1.5 + torch.rand(9, 64, generator=torch.Generator().manual_seed(5)); I = np.arange(64); more = [torch.as_tensor(I[(I & i) == i]) for i in I]; lo, hi = (torch.stack([f(E[:, m], 1) for m in more], 1) for f, E in ((torch.amax, L), (torch.amin, U))); none = lo > hi; a, b = lattice.inside(L, U, 6)
    check('6 intersections over all subsets of the working sensors (0 = the same)', float(torch.maximum((a - torch.where(none, L, lo)).abs().max(), (b - torch.where(none, U, hi)).abs().max())), 0.)

    # 7 theorems
    gap, slack = map(np.array, zip(*(price.random(s) for s in range(20)))); check('7 streams: filter against the sum over all histories', gap.max(), 1e-9); check('7 streams: price allowed minus price paid, smallest', slack.min(), 0., True); k = np.array([price.kraft(s) for s in range(400)])
    check('7 streams: sum of exp(-price) over all histories, largest', k[:, 0].max(), 1.); check('7 streams: the same sum for a mixture minus one', k[:, 1].max(), 1e-9)
    run = lambda f, *a: subprocess.run([sys.executable, f, *a], cwd=HERE, capture_output=True, text=True); o = run('theory/check_proofs.py'); T = o.stdout; f = lambda s: float(re.search(s + r'\s*(-?[\d.]+(?:e[-+]?\d+)?)', T)[1])
    for name, s, limit, least in (('1 inequality of Theorem 1, smallest difference', r'2\|t\|\):', -1e-12, True), ('Theorem 1: excess losses / floor, smallest', 'random laws:', 1., True), ('Theorem 2: identity', 'identity error', 1e-9, False), ('Theorem 2: J minus the worst excess loss, smallest', r'max_S R_S', 0., True), ('Theorem 3: law of the readings from P + 1 answers', 'worst error', 1e-4, False), ('weights of a pool', 'gate error', 1e-9, False), ('price of a pool, smallest slack', 'smallest slack', 0., True)):
        check('7 ' + name.lstrip('1 '), f(s), limit, least)
    check('7 rules against false sensors contain a union (0 = true for all rules and laws)', run('theory/necessity.py', '--laws', '10').returncode, 0)
    check('7 k silent failures cost as much as 2k announced ones (0 = true for all rules and laws)', run('theory/double.py', '--laws', '10').returncode, 0)
    print(f"\n{'all checks passed' if not failed else 'FAILED: ' + '; '.join(failed)}, {time.time() - start:.0f} seconds"); sys.exit(bool(failed))


if __name__ == '__main__':
    main()
