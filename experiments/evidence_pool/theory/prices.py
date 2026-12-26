"""Exact example of the two prices of a silent failure (supplement, section on Theorem 5): the price of ignoring the readings that are known to be false, I(Y; Z_F | Z_S, F), and the price of not
being told which ones are false, I(Y; F | Z).

The target Y is uniform on four values. Three sensors copy it with probability c and show each of the other values with probability (1 - c) / 3. The third one fails with probability q. After that it
shows (noise) any of the four values with equal probability, or (shifted) the next value of the target, Y + 1 modulo 4, in the same way as a working sensor shows Y. The calibration rows are replaced by
what they would tell in the limit, the law itself. All sums are finite.

    python theory/prices.py --out results/theory/prices.json
"""
import argparse, itertools, json, math
from pathlib import Path


def law(c, q, kind):
    """{(target, failed, readings of the working sensors, reading of the third one): probability}"""
    good = lambda v, m: c if v == m else (1 - c) / 3; P = {}
    for y, f, a, b, d in itertools.product(range(4), (0, 1), range(4), range(4), range(4)):
        P[y, f, (a, b), d] = .25 * (q if f else 1 - q) * good(a, y) * good(b, y) * ((.25 if kind == 'noise' else good(d, (y + 1) % 4)) if f else good(d, y))
    return P


def entropy(P, given):
    """Conditional entropy of the target given the function `given` of the rest"""
    J, M = {}, {}
    for (y, *r), p in P.items():
        g = given(*r); J[y, g] = J.get((y, g), 0) + p; M[g] = M.get(g, 0) + p
    return -sum(p * math.log(p / M[g]) for (_, g), p in J.items() if p)


def information(P, x, g):
    """I(Y; x | g), directly from its definition"""
    A, B, C, D = {}, {}, {}, {}
    for (y, *r), p in P.items():
        u, v = x(*r), g(*r)
        for T, k in ((A, (y, u, v)), (B, (y, v)), (C, (u, v)), (D, v)):
            T[k] = T.get(k, 0) + p
    return sum(p * math.log(p * D[v] / (B[y, v] * C[u, v])) for (y, u, v), p in A.items() if p)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--copy', type=float, default=.9); ap.add_argument('--fail', type=float, default=.5); ap.add_argument('--out', default=''); a = ap.parse_args(); out = dict(copy=a.copy, fail=a.fail)
    for kind in ('noise', 'shifted'):
        P = law(a.copy, a.fail, kind); assert abs(sum(P.values()) - 1) < 1e-12; own = lambda f, s, d: (f, s, None if f else d); L = dict(told_uses_all=entropy(P, lambda f, s, d: (f, s, d)), told_ignores=entropy(P, own), not_told=entropy(P, lambda f, s, d: (s, d)))
        ignore, untold = information(P, lambda f, s, d: d if f else None, own), information(P, lambda f, s, d: f, lambda f, s, d: (s, d)); assert abs(ignore - L['told_ignores'] + L['told_uses_all']) < 1e-12 and abs(untold - L['not_told'] + L['told_uses_all']) < 1e-12
        out[kind] = L | dict(price_of_ignoring=ignore, price_of_not_being_told=untold, told_and_ignores_minus_not_told=L['told_ignores'] - L['not_told']); print(kind, {k: round(v, 4) for k, v in out[kind].items()})
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))
