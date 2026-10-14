"""Seconds per training step of the wide network with full precision, TF32 and bfloat16 attention blocks."""
import time, sys, torch, data, joint, plain
torch.set_default_device('cuda'); torch.manual_seed(0)
b = data.pool(list(data.NETS), 'full', 10, 3); b = {k: (v[:64] if not isinstance(v, dict) else {a: w[:64] for a, w in v.items()}) for k, v in b.items()}; Q = 24
A = dict(d=128, layers=4, ff=256)
def block(m, on):
    for k in m.blocks:
        f = type(k).forward
        k.forward = (lambda *a, k=k, f=f: torch.autocast('cuda', torch.bfloat16).__enter__() or None) if False else (lambda *a, k=k, f=f: amp(k, f, a)) if on else (lambda *a, k=k, f=f: f(k, *a))
def amp(k, f, a):
    with torch.autocast('cuda', torch.bfloat16):
        return f(k, *a).float()
for name, m in (('joint', joint.JointNet(slide=3, sizes=True, pair=True, **A)), ('plain', plain.PlainNet(near=True, pair=True, **A))):
    print(name, sum(p.numel() for p in m.parameters()), 'parameters')
    for mode in ('full', 'tf32', 'bf16'):
        torch.set_float32_matmul_precision('high' if mode != 'full' else 'highest'); block(m, mode == 'bf16'); o = torch.optim.AdamW(m.parameters(), 1e-4)
        for i in range(14):
            if i == 4:
                torch.cuda.synchronize(); t0 = time.time()
            q = m(b, b['qx'][:, :Q], b['qnat'][:, :Q]); l = -joint.mix_logcell(*q[:3], b['qy'][:, :Q], b['qh'][:, :Q]).clamp_max(50).mean(); o.zero_grad(); l.backward(); o.step()
        torch.cuda.synchronize(); print(' ', mode, 'seconds per step', round((time.time() - t0) / 10, 4), 'loss', round(l.item(), 4), 'memory GB', round(torch.cuda.max_memory_allocated() / 1e9, 2), flush=True)
