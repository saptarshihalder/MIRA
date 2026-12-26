"""One silent failure costs as much as two announced ones: exact checks of the theorem in the Supplementary Information.

A rule gives a set of target values for every report z and holds with probability 1 - b although up to k of the P readings are false, whatever they are.
  upper bound   The rule C0(z) = union over the sets S of P - k sensors of the intersection of the intervals of all R in S with at least P - 2k sensors lies, whatever the false sensors report,
                in the union of the intervals of the sets T of P - 2k sensors with true readings: the intervals for 2k announced failures.
  lower bound   For every rule and every set T of P - 2k sensors, let L(x_T) be the largest length of the set over all reports with the readings x_T, and c(L) the highest level of a central
                interval of the target given x_T that is not longer than L. The mean of c(L(X_T)) is at least 1 - 2b.
1. Discrete laws: the guarantee of a rule is computed exactly by trying every false report. Both sides of the lower bound are computed for many rules, among them the shortest ones that exist.
2. Normal laws: coverage, length and inclusion of C0 under false readings of several kinds, among them the report that two different targets explain equally well (the one of the proof).

    python theory/double.py --out results/theory/double.json
"""
import argparse, itertools, json, sys
from pathlib import Path
from statistics import NormalDist
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from necessity import attacked


def level(p, length):
    """Highest level V of a central interval [F^-1((1 - V) / 2), F^-1((1 + V) / 2)] of the law p over 0, 1, 2, ... that is not longer than `length`; both arrays over the first axis."""
    F = np.cumsum(p, 1); out = np.zeros(len(p))
    for i, (f, l) in enumerate(zip(F, length)):
        v = np.unique(np.r_[0., np.abs(1 - 2 * f[:-1]), 1.]); u = (1 - .5 * (v[1:] + v[:-1])) / 2; g = np.searchsorted(f, 1 - u - 1e-15) - np.searchsorted(f, u - 1e-15); ok = g <= l + 1e-9          # the length is constant between the levels v
        out[i] = v[1:][ok].max() if ok.any() else 0.
    return out


def discrete(laws, rng):
    """-> smallest difference between the two sides over all laws, rules and sets T, and for the shortest rules the share of the largest possible gap that remains"""
    out = {}
    for P, k, m in ((3, 1, 4), (4, 1, 5), (4, 2, 4), (5, 2, 4)):
        X = np.array(list(itertools.product((0, 1), repeat=P))); n = len(X); worst, tried, tight = np.inf, 0, []
        for _ in range(laws):
            p = rng.dirichlet(np.full(m * n, rng.choice([.1, .3, 1.]))).reshape(m, n) if rng.random() < .3 else None
            if p is None:                                                      # sensors that are flipped copies of a threshold of the target
                q = rng.dirichlet(np.full(m, 2.)); a = rng.uniform(.6, .99, P); c = rng.integers(1, m, P); on = np.arange(m)[:, None] >= c; like = np.where(on, a, 1 - a); p = q[:, None] * np.prod(np.where(X[None] == 1, like[:, None], 1 - like[:, None]), -1)
            p /= p.sum(); A = []
            for _ in range(60):                                                # unions of highest-probability sets of every S, with random thresholds, and random rules
                kind = rng.random()
                if kind < .8:
                    r = np.zeros((m, n), bool); size = P - k
                    for S in itertools.combinations(range(P), size):
                        code = X[:, list(S)] @ 2 ** np.arange(size); q = np.stack([np.bincount(code, p[y], 2 ** size) for y in range(m)]); q = q / np.maximum(q.sum(0), 1e-300); t = rng.uniform(.0, .6); r |= (q >= t * q.max(0))[:, code]
                    A.append(r if kind < .6 else r | (rng.random((m, n)) < .1))
                else:
                    A.append(rng.random((m, n)) < rng.uniform(.5, 1))
            for r in A:
                b = 1 - float((p * attacked(r, X, k)).sum()); low = np.where(r.any(0), r.argmax(0), 0); high = np.where(r.any(0), m - 1 - r[::-1].argmax(0), 0); length = high - low
                for T in itertools.combinations(range(P), max(P - 2 * k, 0)):
                    code = X[:, list(T)] @ 2 ** np.arange(len(T)) if T else np.zeros(n, int); N = 2 ** len(T); L = np.array([length[code == t].max() for t in range(N)]); q = np.stack([np.bincount(code, p[y], N) for y in range(m)], 1); pt = q.sum(1); c = level(q / np.maximum(pt[:, None], 1e-300), L)
                    d = float((pt * c).sum() - (1 - 2 * b)); worst = min(worst, d); tried += 1; tight.append(d) if b < .4 else None
        out[f'{P} sensors, {k} false'] = dict(laws=laws, rules_and_sets=tried, smallest_difference=worst, median_difference_of_rules_with_a_guarantee_above_60=float(np.median(tight)), within_005=float(np.mean(np.array(tight) < .05))); print(P, k, out[f'{P} sensors, {k} false']); assert worst > -1e-9
    return out


def normal(P, k, seed, n=40000, beta=.1):
    """Sensors = target + common + own errors, everything normal and known. C_R = mean +- t SD given the readings of R; t gives simultaneous coverage 1 - beta over the family of all sets of at least P - 2k."""
    rng = np.random.default_rng(seed); common = rng.uniform(0, .3); own = rng.uniform(.2, 1.2, P); cov = np.ones((P + 1, P + 1)); cov[:P, :P] += common ** 2; cov[range(P), range(P)] += own ** 2
    H = np.linalg.cholesky(cov); draw = lambda m: rng.standard_normal((m, P + 1)) @ H.T; fam = [R for s in range(max(P - 2 * k, 0), P + 1) for R in itertools.combinations(range(P), s)]; W, sd = np.zeros((len(fam), P)), np.zeros(len(fam))
    for i, R in enumerate(fam):
        r = list(R); w = np.linalg.solve(cov[np.ix_(r, r)], cov[r, P]) if r else np.zeros(0); W[i, r] = w; sd[i] = np.sqrt(cov[P, P] - (cov[P, r] @ w if r else 0))
    Z = draw(400000); t = np.quantile(np.abs((Z[:, P:] - Z[:, :P] @ W.T) / sd).max(1), 1 - beta); D = draw(n); X, Y = D[:, :P], D[:, P]; size = np.array([len(R) for R in fam]); inside = np.array([[set(R) <= set(S) for R in fam] for S in itertools.combinations(range(P), P - k)])

    def rule(z, double=True):
        """-> lower and upper ends of the parts of the union, one for each set of P - k sensors; lower > upper: empty"""
        m = z @ W.T; lo, hi = m - t * sd, m + t * sd; use = inside if double else inside & (size == P - k); return np.stack([lo[:, u].max(1) for u in use], 1), np.stack([hi[:, u].min(1) for u in use], 1)

    def facts(z, y, bad):
        lo, hi = rule(z); full = lo <= hi; hit = (full & (lo <= y[:, None]) & (y[:, None] <= hi)).any(1); L = np.where(full.any(1), np.where(full, hi, -np.inf).max(1) - np.where(full, lo, np.inf).min(1), 0.); m = z @ W.T; part = True
        for s, S in enumerate(itertools.combinations(range(P), P - k)):                                        # every part lies in the interval of a set T of P - 2k sensors with true readings
            good = [j for j in S if j not in bad][:max(P - 2 * k, 0)]; i = fam.index(tuple(good)); part &= bool((~full[:, s] | ((lo[:, s] >= m[:, i] - t * sd[i] - 1e-9) & (hi[:, s] <= m[:, i] + t * sd[i] + 1e-9))).all())
        return hit, L, part
    G = [i for i in range(len(fam)) if size[i] == max(P - 2 * k, 0)]; widest = max(G, key=lambda i: sd[i]); T = list(fam[widest]); rest = [j for j in range(P) if j not in T]; a, B = rest[:k], rest[k:]; out = dict(threshold=float(t), sd_all=float(sd[-1]), sd_two_k_lost=float(sd[widest])); R = {}
    m = X @ W.T; union = np.stack([m[:, G] - t * sd[G], m[:, G] + t * sd[G]]); announced = union[1].max(1) - union[0].min(1); q = lambda v: [float(np.mean(v)), float(np.max(v))]
    for name in ('true', 'far', 'random', 'mirror'):
        z = X.copy(); y = Y
        if name == 'far':
            z[:, B] += rng.choice([-1, 1], (n, 1)) * 30.
        if name == 'random':
            z[:, B] = rng.standard_normal((n, len(B))) * 3
        if name == 'mirror':                                                   # the report of the proof: the sensors a speak for y, the sensors B for the mirrored target
            other = 2 * m[:, widest] - Y; r = T + [P]; K = np.linalg.solve(cov[np.ix_(r, r)], cov[np.ix_(r, B)]); C = cov[np.ix_(B, B)] - cov[np.ix_(B, r)] @ K; z[:, B] = np.c_[X[:, T], other] @ K + rng.standard_normal((n, len(B))) @ np.linalg.cholesky(C).T
        hit, L, part = facts(z, y, set() if name == 'true' else set(B)); assert part; lo, hi = rule(z, False); single = hi.max(1) - lo.min(1); R[name] = dict(coverage=float(hit.mean()), length_mean_max=q(L), length_of_the_simple_union_mean_max=q(single), all_parts_inside=part)
        if name == 'mirror':
            other_hit, _, again = facts(z, other, set(a)); assert again; R[name] |= dict(coverage_other=float(other_hit.mean()), coverage_both=float((hit & other_hit).mean()))
    need = 2 * sd[widest] * NormalDist().inv_cdf(1 - beta); out |= dict(false_readings=R, length_of_the_union_for_2k_announced_mean=float(announced.mean()), shortest_possible_worst_length=float(need), worst_length_found=max(v['length_mean_max'][1] for v in R.values()))
    assert all(v['coverage'] > 1 - beta - .006 for v in R.values()) and R['mirror']['coverage_both'] >= 1 - 2 * beta - .01 and out['worst_length_found'] >= need; return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--laws', type=int, default=150); ap.add_argument('--out'); a = ap.parse_args(); rng = np.random.default_rng(0); R = dict(discrete=discrete(a.laws, rng), normal={})
    for P, k in ((5, 1), (5, 2), (7, 2), (7, 3), (4, 2)):
        r = R['normal'][f'{P} sensors, {k} false'] = normal(P, k, P * 10 + k); print(P, k, json.dumps(r))
    if a.out:
        Path(a.out).write_text(json.dumps(R, indent=1))


if __name__ == '__main__':
    main()
