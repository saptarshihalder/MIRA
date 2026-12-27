"""Scores of the fourth test (PROTOCOL.md, fourth test): UPT and TabPFN-3.5 with a time column, three designs, 0, 3, 6 and 9 lost sensors; then the statistics of the plan.

    python score_fourth.py tabpfn --design mix --net ie_level --out results/fourth                       TabPFN-3.5 (weights of Prior Labs; outputs used for scoring only)
    python score_fourth.py upt --design mix --net ie_level --out results/fourth --experts a=A.pt,... --pool "a*2+b+..."
    python score_fourth.py stats --out results/fourth
Designs: mix (calibration rows and reports at random instants, every window of fourth_panels), later (calibration first, later_fourth_panels), roll (past data only: the 96
instants of every fourth window of fourth_panels in the order of time, each report predicted from the 48 instants just before it, sliding by 8). Lost sensors: nested masks
of evaluate.py (seed 4242). Groups: network and period of the window. Statistic: per group the logarithm of the ratio of the mean CRPS of UPT and TabPFN over all reports,
mean over the groups, t interval at the level 1 - .05/12.
"""
import argparse, glob, json, math, os, time, numpy as np, torch
LOST = (0, 3, 6, 9); DES = dict(mix=('fourth_panels', 0, 1), later=('later_fourth_panels', 0, 1), roll=('fourth_panels', 0, 4))


def windows(design, net, root='.'):
    import data; from evaluate import nested_masks
    panels, start, every = DES[design]; d = torch.load(f'{root}/{panels}/{net}.pt', weights_only=False, map_location='cpu'); i = np.arange(len(d['X']))[start::every]
    X, Y, T, K = d['X'][i].astype(float), d['Y'][i].astype(float), d['time'][i] / 3600., np.array([d['keys'][j].split('|')[0] for j in i])
    if design == 'roll':
        o = np.argsort(T, 1, kind='stable'); X, Y, T = np.take_along_axis(X, o[..., None], 1), np.take_along_axis(Y, o, 1), np.take_along_axis(T, o, 1); r = np.stack([np.r_[j:j + 49] for j in range(0, 48, 8)])
        f = lambda a: a[:, r].reshape(len(a) * len(r), 49, *a.shape[2:]); X, Y, T, K = f(X), f(Y), f(T), np.repeat(K, len(r)); ok = np.array([len(np.unique(y[:48])) >= 5 for y in Y]); X, Y, T, K = X[ok], Y[ok], T[ok], K[ok]
    T = T - T.min(1, keepdims=True); b = data.standardize(X, Y, np.isfinite(X[:, :48]), 48); b['st'], b['qt'] = T[:, :48], T[:, 48:]; b = data.attach_anchor(b); m = nested_masks(b['qnat'])
    return b, {k: (m[k].float() if k else b['qnat'].float()) for k in LOST}, T, K


def tabpfn(a):
    from joint import crps; from tabpfn_second import grouped; from tabpfn import TabPFNRegressor; from tabpfn.constants import ModelVersion
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '4'))); reg = TabPFNRegressor.create_default_for_version(ModelVersion('v3.5'), device='cpu', n_estimators=8, random_state=0); b, M, T, K = windows(a.design, a.net); R = []; t0 = time.time()
    for i in range(len(T)):
        g = lambda x, m: np.where(m.numpy() > 0, x.double().numpy(), np.nan); A0, y = g(b['sx'][i], b['sm'][i]), b['sy'][i].double().numpy(); Q = b['qy'].shape[1]; t = b['qy'][i].double().repeat(len(LOST)); Z = np.concatenate([g(b['qx'][i], M[k][i]) for k in LOST])
        reg.fit(np.c_[A0, T[i][:48]], y); z = np.c_[Z, np.tile(T[i][48:], len(LOST))]; out = []
        for c in range(0, len(z), 48):
            p = reg.predict(z[c:c + 48], output_type='full'); P = torch.softmax(torch.as_tensor(p['logits']).double(), -1); B = p['criterion'].borders.double(); q, mu, v = grouped(P, B[:-1], B[1:]); out.append(crps(q.clamp_min(1e-300).log(), mu, v, t[c:c + 48], chunk=16))
        R.append(torch.cat(out).reshape(len(LOST), Q).mean(1).numpy())
        if i % 20 == 0: print(a.net, a.design, i, len(T), f'{time.time() - t0:.0f}s', flush=True)
    np.savez_compressed(f'{a.out}/tabpfn_{a.design}_{a.net}.npz', crps=np.stack(R), keys=K); print(a.net, a.design, 'done', len(T), 'windows', f'{time.time() - t0:.0f}s')


def upt(a):
    from joint import crps; from dev_clock import expert, take
    E = {k: expert(v) for k, v in (s.split('=') for s in a.experts.split(','))}; terms = [(t.split('*')[0], float(t.split('*')[1]) if '*' in t else 1.) for t in a.pool.split('+')]; tot = sum(w for _, w in terms)
    b, M, T, K = windows(a.design, a.net); y = b['qy'].double(); R = []
    with torch.no_grad():
        for k in LOST:
            q = M[k]; mix = {}
            for e, fn in E.items():
                out = []
                for s0 in range(0, len(q), 12):
                    i = slice(s0, s0 + 12); l, u, w = fn(take(b, i), (b['qx'] * q)[i], q[i]); l, j = l.topk(min(48, l.shape[-1]), -1); out.append((l - torch.logsumexp(l, -1, keepdim=True), u.gather(-1, j), w.gather(-1, j)))
                mix[e] = tuple(torch.cat(t).double() for t in zip(*out))
            l = torch.cat([mix[e][0] + math.log(w / tot) for e, w in terms], -1); u = torch.cat([mix[e][1] for e, _ in terms], -1); v = torch.cat([mix[e][2] for e, _ in terms], -1); G = l.shape[-1]
            R.append(crps(l.reshape(-1, G), u.reshape(-1, G), v.reshape(-1, G), y.reshape(-1), chunk=512).reshape(y.shape).mean(1).numpy())
    np.savez_compressed(f'{a.out}/upt_{a.design}_{a.net}.npz', crps=np.stack(R, 1), keys=K); print(a.net, a.design, 'done', len(T), 'windows')


def stats(a):
    from scipy import stats as st
    out = {}; lines = []
    for design in DES:
        G = {k: [] for k in LOST}; n = 0
        for f in sorted(glob.glob(f'{a.out}/upt_{design}_*.npz')):
            u = np.load(f); p = np.load(f.replace('/upt_', '/tabpfn_')); assert (u['keys'] == p['keys']).all(); net = f.split(f'upt_{design}_')[1][:-4]; n += len(u['keys'])
            for g in np.unique(u['keys']):
                s = u['keys'] == g
                for c, k in enumerate(LOST): G[k].append((net, g, math.log(u['crps'][s, c].mean() / p['crps'][s, c].mean())))
        if not n: continue
        res = {}
        for k in LOST:
            x = np.array([v for *_, v in G[k]]); h = st.t.ppf(1 - .05 / 12 / 2, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x)); res[k] = dict(ratio=math.exp(x.mean()), low=math.exp(x.mean() - h), high=math.exp(x.mean() + h), groups=len(x), better=int((x < 0).sum()))
            res[k]['verdict'] = 'more accurate' if res[k]['high'] < 1 else ('as good as' if res[k]['high'] <= 1.02 else 'not shown')
        out[design] = dict(windows=n, lost=res); lines.append(f'{design}: {n} windows, ' + '  '.join('%d lost %.3f [%.3f, %.3f] %s' % (k, r['ratio'], r['low'], r['high'], r['verdict']) for k, r in res.items()))
    json.dump(out, open(f'{a.out}/stats.json', 'w'), indent=1); print('\n'.join(lines))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('what', choices=('tabpfn', 'upt', 'stats')); ap.add_argument('--design', choices=DES); ap.add_argument('--net'); ap.add_argument('--out', required=True); ap.add_argument('--experts'); ap.add_argument('--pool')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); dict(tabpfn=tabpfn, upt=upt, stats=stats)[a.what](a)
