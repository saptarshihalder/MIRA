"""GPU against CPU: same numbers, and seconds per training step."""
import time, torch, data, joint, plain
from evaluate import metrics
torch.set_num_threads(4)
b = data.pool(list(data.NETS), 'train', 12, 3); mv = lambda d, dev: {k: (mv(v, dev) if isinstance(v, dict) else v.to(dev)) for k, v in d.items()}
for name, mk in (('d3', lambda: joint.JointNet()), ('paths', lambda: joint.JointNet(slide=3)), ('plain', lambda: plain.PlainNet())):
    torch.manual_seed(0); torch.set_default_device('cpu'); m = mk(); out = []
    for dev in ('cpu', 'cuda'):
        torch.set_default_device(dev); m = m.to(dev); c = mv(b, dev)
        with torch.no_grad():
            q = m(c, c['qx'], c['qnat'])[:3]; r = metrics(*q, c['qy'])
        out.append({k: v.cpu() for k, v in r.items()})
    print(name, 'largest difference GPU - CPU', {k: float((out[0][k] - out[1][k]).abs().max()) for k in ('nll', 'crps', 'mean')})
    c = {k: (v[:32] if not isinstance(v, dict) else {a: w[:32] for a, w in v.items()}) for k, v in c.items()}; o = torch.optim.AdamW(m.parameters(), 1e-4)
    for i in range(25):
        if i == 5:
            torch.cuda.synchronize(); t0 = time.time()
        q = m(c, c['qx'][:, :16], c['qnat'][:, :16]); l = -joint.mix_logpdf(*q[:3], c['qy'][:, :16]).mean(); o.zero_grad(); l.backward(); o.step()
    torch.cuda.synchronize(); print(name, 'seconds per step', round((time.time() - t0) / 20, 4), 'memory GB', round(torch.cuda.max_memory_allocated() / 1e9, 2), flush=True)
