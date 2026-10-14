"""Seconds per training step with the two forms of the conditioning."""
import sys, time, torch, data, joint
torch.set_num_threads(2); torch.set_default_device('cuda'); torch.manual_seed(0)
b = data.pool(list(data.NETS), 'train', 12, 3); c = {k: (v[:64] if not isinstance(v, dict) else {a: w[:64] for a, w in v.items()}) for k, v in b.items()}
old, new = joint._condition, joint._condition_blocks
for name, f in (('scalar', old), ('blocks', new), ('scalar', old), ('blocks', new)):
    joint._condition_blocks = f; torch.manual_seed(0); m = joint.JointNet(slide=3, sizes=True, pair=True); o = torch.optim.AdamW(m.parameters(), 1e-4)
    for i in range(24):
        if i == 4:
            torch.cuda.synchronize(); t0 = time.time()
        q = m(c, c['qx'][:, :24], c['qnat'][:, :24]); l = -joint.mix_logcell(*q[:3], c['qy'][:, :24], c['qh'][:, :24]).mean(); o.zero_grad(); l.backward(); o.step()
    torch.cuda.synchronize(); print(name, 'seconds per step', round((time.time() - t0) / 20, 4), 'loss', round(l.item(), 5), 'peak GB', round(torch.cuda.max_memory_allocated() / 1e9, 2), flush=True); torch.cuda.reset_peak_memory_stats()
