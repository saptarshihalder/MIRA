import numpy as np, torch, data, joint
from scipy.stats import norm
from evaluate import metrics
torch.manual_seed(0); g=torch.Generator().manual_seed(0); D=torch.float64
lw=torch.log_softmax(torch.randn(4000,6,generator=g,dtype=D),-1); m=torch.randn(4000,6,generator=g,dtype=D)*2; v=(10**(torch.rand(4000,6,generator=g,dtype=D)*6-5)); y=torch.randn(4000,generator=g,dtype=D)*2; h=10**(torch.rand(4000,generator=g,dtype=D)*4-5)
sd=v.sqrt().numpy(); z=np.abs((y[:,None]-m).numpy()/sd); hh=h[:,None].numpy()/sd
ref=np.log((lw.exp().numpy()*(norm.sf(z-hh)-norm.sf(z+hh))).sum(-1)/(2*h.numpy())); a=joint.mix_logcell(lw,m,v,y,h).numpy(); ok=np.isfinite(ref)&(ref>-60)
f=joint.mix_logcell(lw.float(),m.float(),v.float(),y.float(),h.float()).numpy(); print('cell likelihood: max |double - reference|',np.abs(a-ref)[ok].max(),' float32',np.abs(f-ref)[ok].max(),'cases',ok.sum())
b=metrics(lw,m,v,y,half=h)['bin'].numpy(); ok2=ok&(ref+np.log(2*h.numpy())>-20); print('score in evaluate.py agrees', np.abs(-b-(ref+np.log(2*h.numpy())))[ok2].max())
x=[t.float().requires_grad_() for t in (lw,m,v)]; joint.mix_logcell(*x,y.float(),h.float()).clamp_min(-200).sum().backward(); print('gradients finite',[bool(torch.isfinite(t.grad).all()) for t in x])
p=data.pool(['usgs_ny_f','dwd_t2m_f'],'train',30,5); print('half steps in calibration sd: river',np.quantile(p['qh'][p['net']==0],[.05,.5,.95]).round(4),'temperature',np.quantile(p['qh'][p['net']==1],[.05,.5,.95]).round(4))
