import torch, sys
from joint import mix_logcell
dev=sys.argv[1] if len(sys.argv)>1 else 'cpu'
z=torch.cat((torch.zeros(1),torch.logspace(-6,8,300))).to(dev); hh=torch.logspace(-7,6,300).to(dev); Z,H=torch.meshgrid(z,hh,indexing='ij'); Z,H=Z.reshape(-1),H.reshape(-1)
for sd in (1e-3,1.,300.):
    m=torch.zeros(len(Z),1,device=dev,requires_grad=True); v=torch.full((len(Z),1),sd*sd,device=dev,requires_grad=True); lw=torch.zeros(len(Z),1,device=dev,requires_grad=True)
    out=mix_logcell(lw,m,v,Z*sd,H*sd); bad=~torch.isfinite(out); print('sd',sd,'non-finite values',int(bad.sum()), [(float(Z[i]),float(H[i]),float(out[i])) for i in torch.nonzero(bad)[:4,0]])
    g=torch.autograd.grad(out.clamp_min(-50).sum(),(m,v)); 
    for n,t in zip(('mean','var'),g):
        b=~torch.isfinite(t[:,0]); print('   gradient',n,'non-finite',int(b.sum()),[(float(Z[i]),float(H[i]),float(out[i])) for i in torch.nonzero(b)[:4,0]],'largest',float(t[~b.unsqueeze(1)].abs().max()))
