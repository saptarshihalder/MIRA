"""UPT for a table of your own: one CSV file in, one CSV file out. Runs on an ordinary processor.

    python apply.py example/laboratory.csv --target target --out answers.csv

The table has one row per instant, in the order of time, one column per sensor and one column for the target. Rows with a value of the target are the calibration rows; 20 to 48 are used (48 are
drawn at random if there are more), and they should be typical of the conditions in which the sensors will run. Rows with an empty target are the reports that are answered. Empty cells are readings
that did not arrive. Nobody has to say which of the other readings are false. Columns without numbers are ignored; of more than 12 sensors, the 11 with the largest correlation with the target are used.

Output, one row per report:
    median, low, high             UPT's median and central 90% interval (equation 11 of the paper: all sets of failed sensors, weights carried from report to report)
    certified_low, certified_high an interval that contains the target with a probability of at least 90% although up to --false readings are missing or false, whatever they show (Theorem 6),
                                  as long as reports and calibration rows are exchangeable; empty if more readings are missing
    alarm                         1 if no set of sensors is consistent: more readings are false than allowed for, or the conditions have changed
    false_<sensor>                probability that the reading of this sensor is false
"""
import argparse, itertools
import numpy as np
import pandas as pd
import torch
import certificate as C
import data
import silent
from evaluate import load
from score_third import ROWS, SETS, half

NETWORKS = ('runs/g_joint_s1', 'runs/f_plain_s1')                                # writer and reader of the third test


def quantiles(e, q, steps=60):
    """Quantiles q of the mixtures e = (log weight, mean, variance), each (Q, C) -> (Q, len(q))."""
    l, m, v = (t.double() for t in e); p, s = l.exp(), (2 * v).sqrt(); q = torch.as_tensor(q, dtype=torch.float64); a = (m - 12 * v.sqrt()).amin(1)[:, None].expand(-1, len(q)).clone(); b = (m + 12 * v.sqrt()).amax(1)[:, None].expand(-1, len(q)).clone()
    for _ in range(steps):
        x = .5 * (a + b); f = (p[:, None] * .5 * torch.erfc((m[:, None] - x[..., None]) / s[:, None])).sum(-1) < q; a, b = torch.where(f, x, a), torch.where(f, b, x)
    return .5 * (a + b)


@torch.no_grad()
def answer(X, Y, Z, k=1, seed=0, block=64, networks=NETWORKS):
    """X (n, P), Y (n,): calibration rows; Z (Q, P): reports in the order of time; NaN where nothing arrived -> dict of arrays, all in the units of the data"""
    J, F = (load(r)[0].eval() for r in networks); n, P = X.shape; g = torch.Generator().manual_seed(seed); H, V = silent.Health(), silent.patterns(P); b = data.attach_anchor(data.standardize(np.concatenate((X, Z))[None], np.concatenate((Y, np.zeros(len(Z))))[None], np.isfinite(X)[None], n)); w = J.write(b)
    z, there = b['qx'], b['qnat'].float(); cut = [slice(i, i + block) for i in range(0, len(Z), block)]; lw = H.filter(torch.cat([H.evidence(w, z[:, i], there[:, i]) for i in cut], 1)); lk, mk = silent.best(lw, V, SETS); out = []
    for i in cut:
        rows = silent.fill(w, z[:, i], there[:, i], lk[:, i], mk[:, i], ROWS, g)[0]; e = half(silent.answer(w, z[:, i], there[:, i], lk[:, i], mk[:, i]), silent.read([F], b, rows)); out.append(quantiles([t[0] for t in e], (.5, .05, .95)))
    q = torch.cat(out).numpy() * float(b['yscale'][0]) + float(b['yloc'][0]); R = dict(median=q[:, 0], low=q[:, 1], high=q[:, 2]); f = (lw[0].exp() @ (1 - V)).numpy(); R['false'] = np.where(np.isfinite(Z), f, np.nan)
    whole = np.isfinite(X).all(1); R |= {c: np.full(len(Z), np.nan) for c in ('certified_low', 'certified_high', 'alarm')}
    if whole.sum() >= 20 and 0 < k < P:
        D = C.LeaveOneOut(J, X[whole], Y[whole]); S = torch.tensor([[0. if j in c else 1. for j in range(P)] for c in itertools.combinations(range(P), k)]); t, law = D.silent(S, g); seen = np.isfinite(Z); fill = np.where(seen, Z, X[whole].mean(0))
        for i in range(0, len(Z), 8):
            L, U = D.intervals(D.readings(fill[i:i + 8]), S, t, (.05,), law)[.05]; gone = torch.as_tensor((~seen[i:i + 8]).astype('float32')) @ S.T > 0                                  # sets that would need a missing reading
            for r, (lo, hi) in enumerate(zip(torch.where(gone, torch.inf, L), torch.where(gone, -torch.inf, U))):
                if (~seen[i + r]).sum() <= k:
                    lo, hi, _ = C.union(lo[None], hi[None]); ok = bool(lo <= hi); R['alarm'][i + r] = float(not ok)
                    if ok:
                        R['certified_low'][i + r], R['certified_high'][i + r] = float(lo), float(hi)
    return R


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('table'); ap.add_argument('--target', required=True); ap.add_argument('--out', required=True); ap.add_argument('--false', type=int, default=1, help='missing or false readings that the certified interval allows for'); ap.add_argument('--seed', type=int, default=0); a = ap.parse_args(); torch.set_num_threads(1)
    T = pd.read_csv(a.table); y = pd.to_numeric(T[a.target], errors='coerce').to_numpy(float); S = T.drop(columns=a.target).apply(pd.to_numeric, errors='coerce'); S = S[[c for c in S if S[c].notna().any() and not c.lower() in ('time', 'date', 'index')]]; cal, rep = np.flatnonzero(np.isfinite(y)), np.flatnonzero(~np.isfinite(y)); rng = np.random.default_rng(a.seed)
    if len(cal) < 20 or not len(rep):
        raise SystemExit(f'{len(cal)} rows with a value of the target (at least 20 are needed) and {len(rep)} rows without (at least one)')
    cal = np.sort(rng.choice(cal, 48, replace=False)) if len(cal) > 48 else cal
    if S.shape[1] > 12:
        S = S[S.iloc[cal].corrwith(pd.Series(y[cal], S.index[cal])).abs().sort_values(ascending=False).index[:11]]
    X = S.to_numpy(float); R = answer(X[cal], y[cal], X[rep], a.false, a.seed); F = R.pop('false'); O = pd.DataFrame({'row': rep + 2} | R | {f'false_{c}': F[:, j] for j, c in enumerate(S)}); O.to_csv(a.out, index=False, float_format='%.5g')
    print(f"{len(cal)} calibration rows, {S.shape[1]} sensors, {len(rep)} reports -> {a.out}"); print(O.drop(columns=[c for c in O if c.startswith('false_')]).describe().loc[['mean', 'min', 'max']].round(3).to_string()); print('readings with a probability of more than one half of being false:', {c: int((F[:, j] > .5).sum()) for j, c in enumerate(S) if (F[:, j] > .5).any()})


if __name__ == '__main__':
    main()
