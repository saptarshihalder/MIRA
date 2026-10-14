"""Windows in which a network loses most CRPS against TabPFN-3.5: queries sorted by target, with predictions and neighbours."""
import sys, numpy as np, torch, data
from evaluate import load, score_many
torch.set_default_device('cuda'); ms = [load(r)[0].to('cuda') for r in sys.argv[1].split(',')]; np.set_printoptions(precision=2, suppress=True, linewidth=230)
for n in sys.argv[2].split(','):
    d = torch.load(f'dev_panels/dev_{n}.pt', weights_only=False, map_location='cpu')
    with torch.no_grad(): p = data.panel_pool(d); r = score_many(ms, p, {0: torch.as_tensor(d['conds'][0], dtype=torch.float32, device='cuda')}, chunk=128, per_query=True)[0]
    ok = np.isfinite(d['tabpfn']['e0_nll']); s = p['yscale'].cpu().numpy(); U, T = r['crps'].mean(1), d['tabpfn']['e0_crps']; D = np.where(ok, U - T, -1); tot = T[ok].sum(); o = np.argsort(-D)
    print(n, 'share of the total difference from the 2%, 5%, 10%, 25% windows with the largest loss', [round(D[o[:int(len(o) * f)]].sum() / (U[ok].sum() - tot), 2) for f in (.02, .05, .1, .25)])
    sx, sy, sm, qx, qy = (p[k].cpu().numpy() for k in ('sx', 'sy', 'sm', 'qx', 'qy'))
    for w in o[[3, 8, 15]]:
        m, t = (r['mean'][w] - p['yloc'].cpu().numpy()[w]) / s[w], (d['tabpfn_q']['e0_mean'][w] - p['yloc'].cpu().numpy()[w]) / s[w]
        i = np.argsort(qy[w])[::3]; dd = (((qx[w][:, None] - sx[w][None]) ** 2) * sm[w][None]).sum(-1) / sm[w].sum(-1); nn = np.argsort(dd, 1)[:, :3]
        print(f'  window {w} calibration sd {s[w]:.2f}, CRPS new {U[w]:.4f} TabPFN {T[w]:.4f}'); print('    y      ', qy[w][i]); print('    network', m[i]); print('    TabPFN ', t[i])
        print('    y of the nearest row   ', sy[w][nn[i, 0]]); print('    y of the 2nd           ', sy[w][nn[i, 1]]); print('    distance to the nearest', np.sqrt(dd[i, nn[i, 0]]))
        print('    correlation of each sensor with y', np.array([np.corrcoef(sx[w][sm[w][:, j] > 0, j], sy[w][sm[w][:, j] > 0])[0, 1] for j in range(11)]))
