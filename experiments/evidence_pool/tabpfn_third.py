"""TabPFN-3.5 on the twelve networks of the third test (PROTOCOL.md, item 10). Neither TabPFN-3.5, a general model for tables, nor UPT has seen these networks.

Windows, reports, lost sensors and silent faults are those of score_third.py and unseen.py (same random seeds). TabPFN-3.5 is fitted once, in context, to the 48 calibration rows of a
window, with missing cells marked as missing, and answers every report. Settings as in the earlier tests: version 9.1.0, model v3.5, 8 ensemble members, random state 0.

    trust      all readings that arrive are taken as true
    detector   the readings that the classical detector of score_third.py drops are marked as missing
    told       the lost or false readings are marked as missing
    context    a context of its own for the report, from which the lost sensors, or with silent faults the ones that the detector drops, are left out. With announced failures this form was the
               stronger one on development windows, so it is the opponent in the primary comparisons. Every report needs a fit of its own here: two reports of every second window
    imagined   UPT protects it: 16 complete rows per report are drawn from UPT's density, with silent faults also from its weights of all sets of failed sensors; TabPFN-3.5 answers them, and the
               answers are averaged
    tied       half of that and half of UPT's density: UPT with TabPFN-3.5 as its reader
    density    UPT's density alone (with announced failures a check: equal to the stored scores of score_third.py)

    python tabpfn_third.py --panels third_panels --out results/third_tabpfn --part 0/4            (graphics card and licence token TABPFN_TOKEN: modal_tabpfn.py)
    python tabpfn_third.py --out results/third_tabpfn --summary results/third_tabpfn/analysis.json      (reads results/third and results/third_unseen for UPT on the same reports)
    python tabpfn_third.py --silent --out results/third_tabpfn_silent --part 0/12                       (added after the outcome: contexts of their own for six reports with silent faults, evenly spread)
All twelve networks are divided into parts (--part i/12), so that several graphics cards can share the work.
"""
import argparse, json, math, time
from pathlib import Path
import numpy as np
import torch
import data
import faults
import silent
import third
import unseen
from certify import turn
from complete import fill
from evaluate import load, nested_masks
from fetch_third import NETS
from joint import crps, escape, predictive
from mosaic import snap, step
from score_third import ROWS, SETS, detector, top
from train import take

SYSTEMS, SEEN, NEW, SOME = ('trust', 'detector', 'told', 'imagined', 'tied', 'density', 'context'), (0, 3), (5,), 24                      # SOME: every so many reports have a context of their own
PRIMARY = [(c, a + t, b) for a in ('tabpfn_tied', 'upt') for c, t, b in [('lost|0', '', 'tabpfn_told')] + [(c, ' some', 'tabpfn_context') for c in ('lost|3', 'lost|6', 'lost|9', 'seen|3', 'new|5')]]           # some: on the reports that have a context of their own


def bars(reg, Z, chunk=4096):
    """Probabilities of the bars of TabPFN-3.5 for the rows Z (N, P; NaN: missing), and their borders."""
    P = []
    for i in range(0, len(Z), chunk):
        r = reg.predict(Z[i:i + chunk], output_type='full'); P.append(torch.softmax(torch.as_tensor(r['logits']).double(), -1)); B = r['criterion'].borders.double()
    return torch.cat(P), B.to(P[0].device)


def points(e, y):
    """CRPS of every report and the probability below its target for the mixtures e = (log weight, mean, variance), each (Q, C)."""
    l, m, v = e; return torch.stack((crps(l, m, v, y, chunk=16), (l.exp() * .5 * torch.erfc((m - y[:, None]) / (2 * v).sqrt())).sum(-1))).float().cpu().numpy()


@torch.no_grad()
def window(reg, J, G, b, masks, seen, new, seeds, context=True):
    """-> {condition: (systems, 2, reports)}: CRPS and probability below the target"""
    from tabpfn_second import grouped
    w, c, H, V = J.write(b), G.write(b), silent.Health(), silent.patterns(data.P); there, x, y, h = b['qnat'].float(), b['qx'], b['qy'][0], step(b['sx'], b['sm']); g = lambda k: torch.Generator().manual_seed(int(np.random.default_rng(seeds[k]).integers(2 ** 31)))
    gap = lambda z, q: np.where(q.reshape(-1, data.P).numpy() > 0, z.reshape(-1, data.P).double().numpy(), np.nan); X0, y0 = gap(b['sx'][0], b['sm'][0]), b['sy'][0].double().numpy(); ask, dens, R, left = [], {}, {}, {}
    real = lambda X: snap(X.reshape(1, -1, data.P), b, h)                                              # real or imagined, a reading next to a remembered value is this value, as for the reader of UPT
    for k, q in masks.items():
        n = f'lost|{k}'; ask.append((n, 'told', gap(x[0], q[0]), 1)); dens[n] = escape(*predictive(w, x, q)[:3]); m = 1 if bool(q.all()) else ROWS
        ask.append((n, 'imagined', gap(real(fill(w, x, q, m, g('rows')))[0], torch.ones(len(y) * m, data.P)), m))
        if k:
            left[n] = x, q
    for kind, numbers in (('seen', seen), ('new', new)):
        for k in numbers:
            n = f'{kind}|{k}'; z, true = (faults.inject(b, k, [seeds['seen', k]])[:2] if kind == 'seen' else unseen.inject(b, k, seeds['new', k])[:2]) if k else (x, torch.ones_like(x)); lw = H.filter(H.evidence(w, z, there), True); lk, mk = silent.best(lw, V, SETS)
            d = detector(c, z * there, there)
            for s, q in (('trust', there), ('detector', d), ('told', there * true)):
                ask.append((n, s, gap(z[0], q[0]), 1))
            dens[n] = silent.answer(w, z, there, lk, mk); ask.append((n, 'imagined', gap(real(silent.fill(w, z, there, lk, mk, ROWS, g('rows'))[0])[0], torch.ones(len(y) * ROWS, data.P)), ROWS))
            if k:
                left[n] = z, d
    reg.fit(X0, y0); P, B = bars(reg, np.concatenate([a[2] for a in ask])); y = y.double().to(P.device); at = 0
    for n, s, Z, m in ask:
        v = P[at:at + len(Z)].reshape(len(y), m, -1).mean(1); at += len(Z); q, mu, var = grouped(v, B[:-1], B[1:]); e = (q.clamp_min(1e-300).log(), mu, var); R.setdefault(n, np.full((len(SYSTEMS), 2, len(y)), np.nan, 'float32'))[SYSTEMS.index(s)] = points(e, y)
        if s in ('told', 'imagined'):
            d = tuple(t[0].double().to(P.device) for t in top(dens[n], 256))
        if s == 'told':
            R[n][SYSTEMS.index('density')] = points(d, y)
        if s == 'imagined':
            R[n][SYSTEMS.index('tied')] = points((torch.cat((d[0], e[0]), 1) - math.log(2), torch.cat((d[1], mu), 1), torch.cat((d[2], var), 1)), y)
    for n, (z, q) in left.items() if context else ():
        for i in range(0, len(y), SOME):
            u = q[0, i].numpy() > 0; same = {'lost': 'told'}.get(n.split('|')[0], 'detector')
            if u.all() or not u.any():                                                     # nothing or everything is left out: its answer from the common context
                R[n][SYSTEMS.index('context'), :, i] = R[n][SYSTEMS.index(same), :, i]; continue
            reg.fit(X0[:, u], y0); P, B = bars(reg, z[0, i:i + 1].double().numpy()[:, u]); r, mu, var = grouped(P, B[:-1], B[1:]); R[n][SYSTEMS.index('context'), :, i] = points((r.clamp_min(1e-300).log(), mu, var), y[i:i + 1])[:, 0]
    return R


@torch.no_grad()
def contexts(reg, G, b, seen, new, seeds, reports):
    """Silent faults only: the answers of TabPFN-3.5 with a context of its own, without the sensors that the detector drops, to the given reports -> {condition: (2, reports)}"""
    from tabpfn_second import grouped
    c, there, y = G.write(b), b['qnat'].float(), b['qy'][0].double(); X0, y0 = np.where(b['sm'][0].numpy() > 0, b['sx'][0].double().numpy(), np.nan), b['sy'][0].double().numpy(); R = {}
    for kind, k in [('seen', k) for k in seen if k] + [('new', k) for k in new]:
        z = (faults.inject(b, k, [seeds['seen', k]]) if kind == 'seen' else unseen.inject(b, k, seeds['new', k]))[0]; q = detector(c, z * there, there); r = R[f'{kind}|{k}'] = np.full((2, len(y)), np.nan, 'float32')
        for i in reports:
            u = q[0, i].numpy() > 0
            if not u.any():                                                                # no reading is left: its answer to a row of missing values
                reg.fit(X0, y0); P, B = bars(reg, np.full((1, data.P), np.nan))
            else:
                reg.fit(X0[:, u], y0); P, B = bars(reg, z[0, i:i + 1].double().numpy()[:, u])
            g, mu, var = grouped(P, B[:-1], B[1:]); r[:, i] = points((g.clamp_min(1e-300).log(), mu, var), y[i:i + 1].to(P.device))[:, 0]
    return R


def late(folder, out):
    """UPT, the two matched transformers with the detector and TabPFN-3.5 with contexts of their own on the reports of contexts(); repeats the answers that the first run has given as well"""
    from analyze_second import ratio
    from analyze_third import networks
    folder = Path(folder); T = {}
    for g, part, names in ((folder.parent / 'third_tabpfn', '', ('detector', 'imagined', 'tied', 'context')), (folder.parent / 'third', 'silent|', ('upt', 'pair_detector', 'pair_trained')), (folder.parent / 'third_unseen', 'silent|', ('upt', 'pair_detector', 'pair_trained'))):
        s = json.loads((g / 'systems.json').read_text())[part[:-1] or 'systems']
        for f in g.glob('*_[0-9]*.npz'):
            z = np.load(f)
            for kind in ('seen', 'new') if not part else ('new',) if g.name == 'third_unseen' else ('seen',):
                for k in (3, 5):
                    c = f'{part}{k}' if part else f'{kind}|{k}'
                    if c in z.files:
                        v = z[c]; T.update({(f.stem.rsplit('_', 1)[0], str(key), f'{kind}|{k}', ('' if part else 'tabpfn_') + n): v[i, s.index(n)] for i, key in enumerate(z['keys']) for n in names})
    M, G, same = {}, [], []
    for f in sorted(folder.glob('*_[0-9]*.npz')):
        z = np.load(f); n = f.stem.rsplit('_', 1)[0]
        for i, key in enumerate(z['keys']):
            for c in ('seen|3', 'new|5'):
                v = z[c][i]; u = np.isfinite(v[0]); old = T[n, str(key), c, 'tabpfn_context'][0]; b = u & np.isfinite(old); same += np.abs(v[0][b] - old[b]).tolist(); u &= ~b; M.setdefault((c, 'tabpfn_context'), []).append(v[0][u].astype(float).mean())
                [M.setdefault((c, a), []).append(T[n, str(key), c, a][0][u].astype(float).mean()) for a in ('upt', 'pair_detector', 'pair_trained', 'tabpfn_detector', 'tabpfn_imagined', 'tabpfn_tied')]
            G.append(f"{n}|{str(key).split('|')[0]}")
    M, G = {k: np.array(v) for k, v in M.items()}, np.array(G); res = dict(windows=len(G), groups=len(set(G)), repeated=len(same), repeated_difference=max(same, default=None), primary={}, ratio={}); print(res)
    for c in ('seen|3', 'new|5'):
        for a, b in [('upt', 'tabpfn_context')] + [(a, 'tabpfn_context') for a in ('tabpfn_tied', 'tabpfn_imagined', 'tabpfn_detector', 'pair_detector', 'pair_trained')] + [('upt', 'tabpfn_detector')]:
            first = (a, b) == ('upt', 'tabpfn_context'); r = ratio(M[c, a], M[c, b], G, .975 if first else .95) | dict(networks=networks(M[c, a], M[c, b], G)); res['primary' if first else 'ratio'][f'{c}|{a}/{b}'] = r
            print(f"{c:8s} {a + ' / ' + b:36s} {r['ratio']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}] P {r['p']:.1e}, better in {r['better']} of {r['groups']} groups | networks {r['networks']['ratio']:.3f} [{r['networks']['lo']:.3f}, {r['networks']['hi']:.3f}], better on {r['networks']['better']}")
    Path(out).write_text(json.dumps(res, indent=1))


def collect(folder):
    """{(condition, system): mean CRPS of every window}, group and network of every window; the systems of score_third.py and unseen.py on the same reports are put next to those of TabPFN-3.5."""
    folder = Path(folder); own = {'lost': (folder.parent / 'third', 'announced', ('upt', 'pair', 'writer')), 'seen': (folder.parent / 'third', 'silent', ('upt', 'pair_told', 'pair_detector', 'pair_trained', 'upt_told')), 'new': (folder.parent / 'third_unseen', 'silent', ('upt', 'pair_told', 'pair_detector', 'pair_trained', 'upt_told'))}
    M, C, G, N = {}, {}, [], []
    for n in [n for n in NETS if list(folder.glob(f'{n}_[0-9]*.npz'))]:
        T = {}
        for f in sorted(folder.glob(f'{n}_[0-9]*.npz')):
            z = np.load(f); [T.setdefault(str(k), {}).update({(c, f'tabpfn_{s}'): z[c][i, j] for c in z.files if '|' in c for j, s in enumerate(SYSTEMS)}) for i, k in enumerate(z['keys'])]
        for kind, (g, part, names) in own.items():
            if (g / 'systems.json').exists():
                s = json.loads((g / 'systems.json').read_text())[part]
                for f in sorted(g.glob(f'{n}_[0-9]*.npz')):
                    z = np.load(f); A = {c: z[c] for c in z.files if c.startswith(part + '|')}
                    for i, k in enumerate(z['keys']):
                        if str(k) in T:
                            T[str(k)].update({(f"{kind}|{c.split('|')[1]}", m): v[i, s.index(m)] for c, v in A.items() for m in names})
        for k in sorted(T):
            for (c, a), v in T[k].items():
                if (c, 'tabpfn_context') in T[k]:                                          # the same reports for all systems that are compared with the own contexts
                    u = np.isfinite(T[k][c, 'tabpfn_context'][0]); M.setdefault((c, a if a == 'tabpfn_context' else f'{a} some'), {})[len(G)] = float(v[0, u].astype(float).mean()) if u.any() else np.nan
                if a != 'tabpfn_context':
                    M.setdefault((c, a), {})[len(G)] = float(v[0].astype(float).mean())
                v = v[1][np.isfinite(v[1])]; C.setdefault((c, a), {})[len(G)] = float(np.mean((v >= .05) & (v <= .95))) if len(v) else np.nan
            G.append(f"{n}|{k.split('|')[0]}"); N.append(n)
    line = lambda D: {a: np.array([v.get(i, np.nan) for i in range(len(G))]) for a, v in D.items()}; return line(M), line(C), np.array(G), np.array(N)


def summary(folder, out):
    from analyze_second import ratio
    from analyze_third import networks
    M, C, G, N = collect(folder); level = 1 - .05 / len(PRIMARY); res = dict(windows=len(G), groups=len(set(G)), per_network={n: int((N == n).sum()) for n in dict.fromkeys(N)}, level=level, primary={}, ratio={}, coverage={f'{c}|{s}': float(np.nanmean(v)) for (c, s), v in C.items()}); print(res['windows'], 'windows,', res['groups'], 'groups')
    x = [np.nanmax(np.abs(M[c, 'tabpfn_density'] / M[c, 'writer'] - 1)) for c in (f'lost|{k}' for k in third.LOST) if (c, 'writer') in M]; res['check'] = float(max(x)) if x else None; print('density of UPT with announced failures against the stored scores: largest relative difference of a window', res['check'])
    for c, a, b in PRIMARY:
        if (c, a) in M and (c, b) in M:
            r = ratio(M[c, a], M[c, b], G, level) | dict(networks=networks(M[c, a], M[c, b], G)); res['primary'][f'{c}|{a}/{b}'] = r; print(f"{c:8s} {a + ' / ' + b:36s} {r['ratio']:.4f} [{r['lo']:.4f}, {r['hi']:.4f}] P {r['p']:.1e}, better in {r['better']} of {r['groups']} groups | networks {r['networks']['ratio']:.3f} [{r['networks']['lo']:.3f}, {r['networks']['hi']:.3f}], better on {r['networks']['better']}")
    print()
    for c in dict.fromkeys(k[0] for k in M):
        lost = c.startswith('lost'); base = ('tabpfn_told',) if lost else ('tabpfn_trust', 'tabpfn_detector', 'tabpfn_told')
        for a, b in [('upt', s) for s in base] + [(('pair', 'tabpfn_told') if lost else ('pair_told', 'tabpfn_told'))] + ([] if lost else [('pair_detector', 'tabpfn_detector'), ('pair_trained', 'tabpfn_detector')]) + [('tabpfn_imagined', s) for s in base] + [('tabpfn_tied', s) for s in (*base, 'upt')] + [('tabpfn_imagined', 'upt'), ('tabpfn_context', ('tabpfn_told' if lost else 'tabpfn_detector') + ' some')] + [(s + ' some', 'tabpfn_context') for s in ('upt', 'pair' if lost else 'pair_detector', 'tabpfn_imagined', 'tabpfn_tied')]:
            if (c, a) in M and (c, b) in M and (np.isfinite(M[c, a]) & np.isfinite(M[c, b])).any():
                r = ratio(M[c, a], M[c, b], G) | dict(networks=networks(M[c, a], M[c, b], G)); res['ratio'][f'{c}|{a}/{b}'] = r; print(f"{c:8s} {a + ' / ' + b:36s} {r['ratio']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}] | networks {r['networks']['ratio']:.3f} [{r['networks']['lo']:.3f}, {r['networks']['hi']:.3f}], better on {r['networks']['better']}")
    Path(out).write_text(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--panels', default='third_panels'); ap.add_argument('--out', required=True); ap.add_argument('--nets', default=','.join(NETS)); ap.add_argument('--every', type=int, default=2); ap.add_argument('--part', default='0/1'); ap.add_argument('--windows', type=int, default=0, help='this many windows of every network, evenly spread (development windows)'); ap.add_argument('--seen', default=','.join(map(str, SEEN))); ap.add_argument('--new', default=','.join(map(str, NEW))); ap.add_argument('--device', default='cuda'); ap.add_argument('--summary', default=''); ap.add_argument('--silent', action='store_true', help='only contexts of their own for reports with silent faults'); a = ap.parse_args()
    if a.summary:
        return (late if a.silent else summary)(a.out, a.summary)
    from tabpfn_colab import make_regressor
    torch.set_num_threads(1); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); part, parts = map(int, a.part.split('/')); J, G = load('runs/g_joint_s1')[0].eval(), load('closed')[0].eval(); reg = make_regressor(a.device, 'v3.5'); seen, new = (tuple(int(v) for v in s.split(',') if v) for s in (a.seen, a.new)); t0 = time.time()
    for n in a.nets.split(','):
        d = torch.load(Path(a.panels) / f'{n}.pt', weights_only=False); p = third.pool(d); masks = nested_masks(p['qnat']); use = (np.linspace(0, len(d['X']) - 1, a.windows).astype(int) if a.windows else turn(d['keys'], a.every * (1 + a.silent)))[part::parts]; own = set(use if a.windows else turn(d['keys'], 2 * a.every)); R = {}
        for j, i in enumerate(use):
            i = int(i); seeds = {('seen', k): third.seed(n, i, k) for k in range(4)} | {('new', k): third.seed(n, i, 20 + k) for k in unseen.NUMBERS} | dict(rows=third.seed(n, i, 31))
            if a.silent:
                w = contexts(reg, G, take(p, slice(i, i + 1)), seen, new, seeds, [*range(4, 48, 8)] + [24] * (j == 0))
            else:
                w = window(reg, J, G, take(p, slice(i, i + 1)), {k: masks[k][i:i + 1] for k in third.LOST}, seen, new, seeds, i in own)
            for k, v in w.items():
                R.setdefault(k, []).append(v)
            if j % 10 == 0:
                print(n, j + 1, 'of', len(use), f'{time.time() - t0:.0f}s', flush=True)
        np.savez_compressed(out / f'{n}_{part}.npz', index=use, keys=np.array(d['keys'])[use], digest=d.get('digest', ''), **{k: np.stack(v) for k, v in R.items()}); print(n, len(use), 'windows', f'{time.time() - t0:.0f}s', flush=True)
    (out / 'systems.json').write_text(json.dumps(dict(systems=SYSTEMS, seen=seen, new=new, lost=third.LOST, every=a.every, own_contexts=[2 * a.every, SOME], sets=SETS, rows=ROWS, package='tabpfn 9.1.0', model='v3.5', members=8), indent=1))


if __name__ == '__main__':
    main()
