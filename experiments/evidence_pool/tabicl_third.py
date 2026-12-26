"""TabICLv2, an openly available foundation model for tables with 28.5 million weights, on the windows of the third test. Added after the primary results had been read (PROTOCOL.md,
third test); the plan was written down before the run, and nothing was chosen from the outcome. TabICLv2 has never seen these networks, and UPT has not either.

Every eighth window, the reports, lost sensors and faults of score_third.py (announced failures and five kinds of silent faults) and of unseen.py (six kinds that no network has
seen). For every set of readings that a report offers, TabICLv2 receives the 48 calibration rows with these sensors only as its context and answers with 999 quantiles (package tabicl 2.2.1, default settings). Missing cells of the
calibration rows are completed once, by one draw from the density of UPT given the other cells and the target of the row, as in readers.py.

    trust      all readings that arrive are taken as true
    detector   the readings that the classical detector of score_third.py drops are left out
    told       the false readings are left out
    imagined   UPT protects it: 16 complete rows per report are drawn from UPT's density and its weights of all sets of failed sensors, TabICLv2 answers them, and the answers are averaged
               (no fault, three faults of the five kinds and five of the six kinds only)
With announced failures (lost sensors are left out), every eighth report of a window is answered, because each of them needs a context of its own.

    for i in 0 1 2 3; do python tabicl_third.py --panels third_panels --out results/third_tabicl --part $i/4 & done; wait
    python tabicl_third.py --out results/third_tabicl --summary results/third_tabicl/analysis.json      (reads results/third and results/third_unseen for UPT on the same reports)
"""
import argparse, json, time, warnings
from pathlib import Path
import numpy as np
import torch
import data
import faults
import readers
import silent
import third
import unseen
from certify import turn
from complete import fill
from evaluate import load, nested_masks
from fetch_third import NETS
from joint import escape, mix_logpdf, predictive
from mosaic import step
from score_third import ROWS, SETS, detector
from train import take

SYSTEMS, SEEN, NEW, IMAGINED, SOME = ('trust', 'detector', 'told', 'imagined'), (0, 1, 2, 3), (1, 3, 5), ('seen|0', 'seen|3', 'new|5'), 8


@torch.no_grad()
def table(w, b, g):
    """The calibration rows with their missing cells completed by one draw from the density w given the other cells and the target (as in readers.py)."""
    if bool(b['sm'].all()):
        return b['sx'][0].double().numpy()
    C = fill(w, b['sx'], b['sm'], 64, g, False)[0]; n = len(C); e = mix_logpdf(*(t[0] for t in escape(*predictive(w, C.reshape(1, -1, data.P), torch.ones(1, n * 64, data.P))[:3])), b['sy'][0].repeat_interleave(64)).reshape(-1, 64)
    return C[torch.arange(n), torch.multinomial(torch.softmax(e.double(), 1), 1, generator=g)[:, 0]].double().numpy()


def answers(X, y, x, q):
    """Quantiles of TabICLv2 for the rows x (N, P) of which only the readings q are used: one context for every set of sensors that occurs."""
    code = q.astype(int) @ (1 << np.arange(q.shape[1])); out = np.zeros((len(x), 999), 'float32')
    for c in np.unique(code):
        i = code == c; s = q[i][0]
        if s.any():
            out[i] = readers.fit('tabicl', X[:, s], y)(x[i][:, s])[0]
        else:                                                                             # no reading at all: the distribution of the calibration targets
            out[i] = np.quantile(y, (np.arange(999) + .5) / 999)
    return out


@torch.no_grad()
def window(J, G, b, lost, seen, new, seeds, systems):
    """-> {condition: CRPS of every system and report}"""
    w, c, H, V = J.write(b), G.write(b), silent.Health(), silent.patterns(data.P); there, x, y = b['qnat'].float(), b['qx'], b['qy'][0].double().numpy(); g = lambda k: torch.Generator().manual_seed(int(np.random.default_rng(seeds[k]).integers(2 ** 31))); X, Y = table(w, b, g('table')), b['sy'][0].double().numpy(); R, ask, every = {}, [], np.arange(len(y))
    for kind, numbers in (('seen', seen), ('new', new)):
        for k in numbers:
            z, true = (faults.inject(b, k, [seeds['seen', k]])[:2] if kind == 'seen' else unseen.inject(b, k, seeds['new', k])[:2]) if k else (x, torch.ones_like(x)); q = there[0].numpy() > 0
            for s, use in (('trust', q), ('detector', detector(c, z * there, there)[0].numpy() > 0), ('told', q & (true[0].numpy() > 0))):
                if s in systems:
                    ask.append((f'{kind}|{k}', s, z[0].double().numpy(), use, 1, every))
            if 'imagined' in systems and f'{kind}|{k}' in IMAGINED:
                lw = H.filter(H.evidence(w, z, there), True); lk, mk = silent.best(lw, V, SETS); Z = silent.fill(w, z, there, lk, mk, ROWS, g('rows'))[0].reshape(-1, data.P).double().numpy(); ask.append((f'{kind}|{k}', 'imagined', Z, np.ones_like(Z, bool), ROWS, every))
            R[f'{kind}|{k}'] = np.full((len(systems), len(y)), np.nan, 'float32')
    for k, q in lost.items():
        if 'told' in systems:
            ask.append((f'lost|{k}', 'told', x[0, ::SOME].double().numpy(), q[0, ::SOME].numpy() > 0, 1, every[::SOME])); R[f'lost|{k}'] = np.full((len(systems), len(y)), np.nan, 'float32')
    A = answers(X, Y, np.concatenate([a[2] for a in ask]), np.concatenate([a[3] for a in ask])); at = 0
    for name, s, Z, _, m, i in ask:
        v = A[at:at + len(Z)]; at += len(Z); v = v if m == 1 else np.sort(v.reshape(len(i), -1), 1).reshape(len(i), 999, m).mean(2); R[name][systems.index(s), i] = readers.points(v, y[i])
    return R


def summary(folder, out):
    """UPT divided by TabICLv2 on the same windows and reports, by the groups of network and period and by the networks."""
    from analyze_second import ratio
    from analyze_third import networks
    folder = Path(folder); J = json.loads((folder / 'systems.json').read_text())['systems']; own = {'lost': (folder.parent / 'third', 'announced', ('upt', 'pair')), 'seen': (folder.parent / 'third', 'silent', ('upt', 'pair_told', 'pair_detector', 'pair_trained')), 'new': (folder.parent / 'third_unseen', 'silent', ('upt', 'pair_told', 'pair_detector', 'pair_trained'))}; M, G, N = {}, [], []
    for n in NETS:
        T = {}
        for f in sorted(folder.glob(f'{n}_[0-9]*.npz')):
            z = np.load(f); [T.setdefault(str(k), {}).update({c: z[c][i] for c in z.files if '|' in c}) for i, k in enumerate(z['keys'])]
        U = {}
        for kind, (g, part, names) in own.items():
            if not (g / 'systems.json').exists():
                continue
            s = json.loads((g / 'systems.json').read_text())[part]
            for f in sorted(g.glob(f'{n}_[0-9]*.npz')):
                z = np.load(f); use = [i for i, k in enumerate(z['keys']) if str(k) in T]; S = {c: z[c] for c in z.files if c.startswith(part + '|')}
                for i in use:
                    for c, v in S.items():
                        U[str(z['keys'][i]), f"{kind}|{c.split('|')[1]}"] = {m: v[i, s.index(m), 0] for m in names}
        for k in sorted(T):
            G.append(f"{n}|{k.split('|')[0]}"); N.append(n)
            for c, v in T[k].items():
                some = np.isfinite(v[J.index('told')])
                for m, x in list(zip([f'tabicl_{j}' for j in J], v)) + list(U.get((k, c), {}).items()):
                    if np.isfinite(x[some]).all():
                        M.setdefault((c, m), []).append(float(np.mean(x[some].astype(float))))
    G, N = np.array(G), np.array(N); M = {k: np.array(v) for k, v in M.items()}; res = dict(windows=len(G), groups=len(set(G)), per_network={n: int((N == n).sum()) for n in dict.fromkeys(N)}, ratio={}); print(res['windows'], 'windows,', res['groups'], 'groups')
    for c in dict.fromkeys(k[0] for k in M):
        for a, b in [('upt', f'tabicl_{j}') for j in J] + [('pair', 'tabicl_told'), ('pair_told', 'tabicl_told'), ('pair_detector', 'tabicl_detector'), ('pair_trained', 'tabicl_detector')] + [('tabicl_imagined', f'tabicl_{j}') for j in J if j != 'imagined' and 'imagined' in J]:
            if (c, a) in M and (c, b) in M:
                r = ratio(M[c, a], M[c, b], G) | dict(networks=networks(M[c, a], M[c, b], G)); res['ratio'][f'{c}|{a}/{b}'] = r; print(f"{c:8s} {a + ' / ' + b:36s} {r['ratio']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}] | networks {r['networks']['ratio']:.3f} [{r['networks']['lo']:.3f}, {r['networks']['hi']:.3f}], better on {r['networks']['better']}")
    Path(out).write_text(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--panels', default='third_panels'); ap.add_argument('--out', required=True); ap.add_argument('--nets', default=','.join(NETS)); ap.add_argument('--every', type=int, default=8); ap.add_argument('--part', default='0/1'); ap.add_argument('--limit', type=int, default=0); ap.add_argument('--systems', default=','.join(SYSTEMS)); ap.add_argument('--seen', default=','.join(map(str, SEEN))); ap.add_argument('--new', default=','.join(map(str, NEW))); ap.add_argument('--summary', default=''); a = ap.parse_args()
    if a.summary:
        return summary(a.out, a.summary)
    warnings.filterwarnings('ignore'); torch.set_num_threads(1); readers.DEVICE = 'cpu'; out = Path(a.out); out.mkdir(parents=True, exist_ok=True); part, parts = map(int, a.part.split('/')); J, G = load('runs/g_joint_s1')[0].eval(), load('closed')[0].eval(); systems = tuple(a.systems.split(',')); seen, new = (tuple(int(v) for v in s.split(',') if v) for s in (a.seen, a.new)); t0 = time.time()
    for n in a.nets.split(','):
        d = torch.load(Path(a.panels) / f'{n}.pt', weights_only=False); p = third.pool(d); masks = nested_masks(p['qnat']); use = turn(d['keys'], a.every)[:a.limit or None][part::parts]; R = {}
        for i in use:
            i = int(i); seeds = {('seen', k): third.seed(n, i, k) for k in range(4)} | {('new', k): third.seed(n, i, 20 + k) for k in NEW} | dict(table=third.seed(n, i, 30), rows=third.seed(n, i, 31))
            for k, v in window(J, G, take(p, slice(i, i + 1)), {k: masks[k][i:i + 1] for k in third.LOST[1:]}, seen, new, seeds, systems).items():
                R.setdefault(k, []).append(v)
            if a.limit:
                print(n, i, f'{time.time() - t0:.0f}s', {k: np.round(np.nanmean(v[-1], 1), 3).tolist() for k, v in R.items()}, flush=True)
        np.savez_compressed(out / f'{n}_{part}.npz', index=use, keys=np.array(d['keys'])[use], digest=d.get('digest', ''), **{k: np.stack(v) for k, v in R.items()}); print(n, len(use), 'windows', f'{time.time() - t0:.0f}s', flush=True)
    (out / 'systems.json').write_text(json.dumps(dict(systems=systems, seen=seen, new=new, lost=third.LOST[1:], some=SOME, imagined=IMAGINED, every=a.every, package='tabicl 2.2.1', checkpoint='tabicl-regressor-v2-20260212'), indent=1))


if __name__ == '__main__':
    main()
