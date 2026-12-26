"""Every rule that holds against k false sensors contains a union over the sets of P - k sensors (converse of Theorem 6, part (b)).

A rule gives a set of target values for every report z. Someone who knows the readings x, the target y and the rule may change up to k readings. Let C_S(u) be the target values that the rule
returns for every report z with z_S = u. The converse says:
  1. the union of the C_S(z_S) over all sets S of P - k sensors is a part of the rule's answer to z,
  2. the rule contains the target under the worst attack with exactly the probability with which all C_S(x_S) contain it at once (Theorem 6 builds sets with this property),
  3. so the union alone has the same guarantee, and the smallest rule with a given guarantee is such a union.
Here everything is counted for random laws of binary sensors and a target with a few values. The attacks are tried one by one, without using the converse.

    python theory/necessity.py --out results/theory/necessity.json
"""
import argparse, itertools, json
from pathlib import Path
import numpy as np


def attacked(A, X, k):
    """A (rules, reports): is this target value in the answer? -> (rules, readings): is it in the answer to every report that differs from the readings in at most k sensors?"""
    P = X.shape[1]; near = (X[:, None] != X[None]).sum(-1) <= k; return np.stack([A[:, near[x]].all(1) for x in range(len(X))], 1)


def parts(A, X, k):
    """-> for every set S of P - k sensors the largest set that looks only at them: (rules, sets, reports)"""
    P = X.shape[1]; out = []
    for S in itertools.combinations(range(P), P - k):
        same = (X[:, None][..., list(S)] == X[None][..., list(S)]).all(-1); out.append(np.stack([A[:, same[z]].all(1) for z in range(len(X))], 1))
    return np.stack(out, 1)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--laws', type=int, default=200); ap.add_argument('--out'); a = ap.parse_args(); rng = np.random.default_rng(0); R = {}
    for P, k, m in ((3, 1, 4), (4, 1, 3), (4, 2, 3)):
        X = np.array(list(itertools.product((0, 1), repeat=P))); n = len(X); every = 2 ** n <= 256; A = np.array(list(itertools.product((False, True), repeat=n))) if every else rng.random((4000, n)) < rng.uniform(.2, 1, (4000, 1))
        hold, C = attacked(A, X, k), parts(A, X, k); U = C.any(1); inside = bool((U <= A).all()); same = bool((hold == C.all(1)).all()); again = bool((attacked(U, X, k) == hold).all()); gap = []
        for _ in range(a.laws if every else 0):                                                            # the smallest rule, found among all rules and among the unions only
            p = rng.dirichlet(np.full(m * n, .3)).reshape(m, n); px = p.sum(0); level = rng.uniform(.5, .95); best = []
            for pool in (A, U):
                H, L = attacked(pool, X, k), pool @ px; front = [(0., 0.)]
                for y in range(m):                                                                          # target values one after the other; only rules that no other one beats in both numbers are kept
                    q = np.unique(np.round(np.stack([(H @ p[y]), L], 1), 12), axis=0); f = np.array(front); s = (f[:, None] + q[None]).reshape(-1, 2); s = s[np.lexsort((s[:, 1], -s[:, 0]))]; low = np.minimum.accumulate(s[:, 1]); keep = np.r_[True, s[1:, 1] < low[:-1] - 1e-12]; front = s[keep]
                f = np.array(front); best.append(f[f[:, 0] >= level - 1e-12, 1].min())
            gap.append(best[1] - best[0])
        R[f'{P} sensors, {k} false'] = r = dict(rules=len(A), all_rules=every, union_is_part=inside, guarantee_is_joint_coverage=same, union_has_same_guarantee=again, laws=len(gap), largest_difference_of_the_smallest_length=float(np.abs(gap).max()) if gap else None); print(P, k, r); assert inside and same and again and (not gap or np.abs(gap).max() < 1e-9)
    if a.out:
        Path(a.out).write_text(json.dumps(R, indent=1))


if __name__ == '__main__':
    main()
