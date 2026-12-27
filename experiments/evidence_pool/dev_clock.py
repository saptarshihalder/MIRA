"""Development comparison of the readers with a clock against TabPFN-3.5 with a time column, on the windows of the twelve networks of the third test, which serve as
development data since 27 December 2026 (no new claim rests on them). Statistic of the tests: per network the ratio of the mean CRPS over all its reports, geometric mean
over the networks; 95% bootstrap over networks and over the windows inside each network.

    python dev_clock.py --experts r1=R1.pt,krige=K_krige.pt,writer=G_writer.pt,bank=bank32 --pfn <folder with pfn_<design>_<net>_<start>_<every>.npz> \
        --pools "two=krige*2+writer;tb=krige*2+writer+bank;r1=r1" --out summary.txt [--device cuda] [--designs mix,later,roll] [--nets ca_flow,...]
Designs: mix (calibration rows between the reports; windows 5, 12, 19 of every 28), later (calibration first; 2, 5, 8, 11 of every 12), roll (each report from the 48 rows
just before it, past data only; 5, 19, 33, 47 of every 56). Lost sensors: nested random masks of evaluate.py (the same as for TabPFN).
"""
import argparse, math, os, time, numpy as np, torch
DES = dict(mix=('third_panels', (5, 12, 19), 28), later=('later_third_panels', (2, 5, 8, 11), 12), roll=('third_panels', (5, 19, 33, 47), 56))
NET = ['ca_flow', 'gb_level', 'de_level', 'us_tide', 'gb_wind', 'at_humid', 'us_speed', 'in_pm25', 'us_ozone', 'se_wind', 'us_dew', 'us_wave']; LOST = (0, 3, 6, 9)


def windows(panels, design, n, start, every):
    import data; from evaluate import nested_masks
    d = torch.load(f'{panels}/{n}.pt', weights_only=False, map_location='cpu'); i = np.arange(len(d['X']))[start::every]; X, Y, T = d['X'][i].astype(float), d['Y'][i].astype(float), d['time'][i] / 3600.
    if design == 'roll':
        o = np.argsort(T, 1, kind='stable'); X, Y, T = np.take_along_axis(X, o[..., None], 1), np.take_along_axis(Y, o, 1), np.take_along_axis(T, o, 1); r = np.stack([np.r_[j:j + 49] for j in range(0, 48, 8)])
        f = lambda a: a[:, r].reshape(len(a) * len(r), 49, *a.shape[2:]); X, Y, T = f(X), f(Y), f(T); ok = np.array([len(np.unique(y[:48])) >= 5 for y in Y]); X, Y, T = X[ok], Y[ok], T[ok]
    T = T - T.min(1, keepdims=True); b = data.standardize(X, Y, np.isfinite(X[:, :48]), 48); b['st'], b['qt'] = T[:, :48], T[:, 48:]; b = data.attach_anchor(b); m = nested_masks(b['qnat'])
    return b, {k: (m[k].float() if k else b['qnat'].float()) for k in LOST}


def expert(p):
    if p == 'bank32':
        from bank import bank32; return lambda b, qx, qm: bank32(b, qx, qm)[:3]
    from clock import ClockNet, adapt; from clockjoint import ClockJoint
    c = torch.load(p, weights_only=False, map_location='cpu'); a = dict(c['arch'])
    if c['kind'].startswith('writer'): m = ClockJoint(d=a['d'], layers=a['layers'], ff=a['ff'], bridge=c['kind'] == 'writer', fade=c['kind'] == 'writer')
    else: m = ClockNet(**a, **({} if 'krige' in a else dict(krige=c['kind'] == 'krige')))
    adapt(m, c['state']); m.eval(); print(os.path.basename(p), c['kind'], 'step', c['step'], flush=True); return lambda b, qx, qm: m(b, qx, qm)[:3]


def take(b, i): return {k: (take(v, i) if isinstance(v, dict) else v[i]) for k, v in b.items()}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--experts', required=True); ap.add_argument('--pfn', required=True); ap.add_argument('--pools', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--device', default='cpu'); ap.add_argument('--designs', default='mix,later,roll'); ap.add_argument('--nets', default=','.join(NET)); ap.add_argument('--batch', type=int, default=12); ap.add_argument('--boot', type=int, default=2000)
    a = ap.parse_args()
    if a.device != 'cpu': torch.set_default_device(a.device)
    from joint import crps
    E = {k: expert(v) for k, v in (s.split('=') for s in a.experts.split(','))}; P = {}
    for s in a.pools.split(';'):
        name, terms = s.split('='); P[name] = [(t.split('*')[0], float(t.split('*')[1]) if '*' in t else 1.) for t in terms.split('+')]
    nets = a.nets.split(','); lines = [time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime()) + ' | experts: ' + a.experts]; t0 = time.time()
    for design in a.designs.split(','):
        panels, starts, every = DES[design]; R = {}
        for n in nets:
            for start in starts:
                f = f'{a.pfn}/pfn_{design}_{n}_{start}_{every}.npz'
                if not os.path.exists(f): continue
                b, Mk = windows(panels, design, n, start, every); v = np.load(f)['v']; y = b['qy'].double()
                for ki, k in enumerate(LOST):
                    q = Mk[k]; mix = {}
                    with torch.no_grad():
                        for e, fn in E.items():
                            out = []
                            for s0 in range(0, len(q), a.batch):
                                i = slice(s0, s0 + a.batch); l, u, w = fn(take(b, i), (b['qx'] * q)[i], q[i]); l, j = l.topk(min(48, l.shape[-1]), -1); out.append((l - torch.logsumexp(l, -1, keepdim=True), u.gather(-1, j), w.gather(-1, j)))
                            mix[e] = tuple(torch.cat(t).double() for t in zip(*out))
                    R.setdefault(('TabPFN', k, n), []).append(v[:, 1, ki])
                    for name, terms in P.items():
                        tot = sum(w for _, w in terms); l = torch.cat([mix[e][0] + math.log(w / tot) for e, w in terms], -1); u = torch.cat([mix[e][1] for e, _ in terms], -1); w2 = torch.cat([mix[e][2] for e, _ in terms], -1); G = l.shape[-1]
                        R.setdefault((name, k, n), []).append(crps(l.reshape(-1, G), u.reshape(-1, G), w2.reshape(-1, G), y.reshape(-1), chunk=512).reshape(y.shape).mean(1).cpu().numpy())
            print(design, n, f'{time.time() - t0:.0f}s', flush=True)
        R = {k: np.concatenate(v) for k, v in R.items()}; have = [n for n in nets if ('TabPFN', 0, n) in R]; rng = np.random.default_rng(0)
        lines.append(f'\n{design}: {sum(len(R["TabPFN", 0, n]) for n in have)} windows of {len(have)} networks; CRPS ratio to TabPFN-3.5 with time, geometric mean over the networks [95%]; lost sensors ' + ', '.join(map(str, LOST)))
        for name in P:
            o = []
            for k in LOST:
                A = [(R[name, k, n], R['TabPFN', k, n]) for n in have]; c = np.mean([np.log(x.mean() / z.mean()) for x, z in A]); B = []
                for _ in range(a.boot):
                    s = []
                    for j in rng.integers(0, len(A), len(A)): x, z = A[j]; i = rng.integers(0, len(x), len(x)); s.append(np.log(x[i].mean() / z[i].mean()))
                    B.append(np.mean(s))
                o.append('%.3f [%.3f, %.3f]' % tuple(np.exp([c, *np.percentile(B, (2.5, 97.5))])))
            lines.append(f'{name:10s} ' + '  '.join(o))
        for name in P:
            for k in LOST: lines.append(f'   {name} {k} lost: ' + ' '.join('%s %.2f' % (n, R[name, k, n].mean() / R['TabPFN', k, n].mean()) for n in have))
    open(a.out, 'w').write('\n'.join(lines) + '\n'); print('\n'.join(lines))


if __name__ == '__main__':
    main()
