import torch, time, sys
import data, plain
from joint import JointNet, predictive, mix_logpdf, condition
from train import take
torch.set_num_threads(int(sys.argv[1]) if len(sys.argv) > 1 else 6); torch.manual_seed(0)
p = data.pool(list(data.NETS), 'train', 10, 4); b = take(p, torch.arange(32))
qm = b['qnat'][:, :16] * (torch.rand(32, 16, 11) > .3).float(); qx = b['qx'][:, :16]; qy = b['qy'][:, :16]
net = JointNet(); pn = plain.PlainNet()
def go(f, k=3):
    ts = []
    for _ in range(k):
        t = time.time(); f(); ts.append(time.time() - t)
    return round(min(ts), 3)
print('features', go(lambda: net.features(b)))
print('write', go(lambda: net.write(b)))
def enc():
    w = net.write(b); sum((getattr(w, f) ** 2).mean() for f in w.__dataclass_fields__).backward()
print('write + backward', go(enc))
w = net.write(b); wd = type(w)(*(getattr(w, f).detach().requires_grad_() for f in w.__dataclass_fields__))
def ans():
    lw, m, v, lz = predictive(wd, qx, qm); (-mix_logpdf(lw, m, v, qy)).mean().backward()
print('answer + backward', go(ans))
def pl():
    lw, m, v = pn(b, qx * qm, qm); (-mix_logpdf(lw, m, v, qy)).mean().backward()
print('plain step', go(pl))
