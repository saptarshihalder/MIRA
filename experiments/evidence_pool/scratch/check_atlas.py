# the sampler against the density: E_Q of the log ratio, and the entropy identity on one window; realized losses against evaluate.metrics
import numpy as np, torch, data, atlas
from joint import JointNet, escape, predictive, mix_logpdf
from evaluate import metrics
torch.set_num_threads(5); b=data.pool(list(data.NETS),'train',2,3); torch.manual_seed(1); S=JointNet(slide=3,sizes=True,pair=True)
for p in S.parameters():
    if p.dim()>1 and p.shape[0]!=4: torch.nn.init.normal_(p,std=.03)
from train import take
with torch.no_grad():
    c=take(b,slice(3,4)); w=S.write(c); g=torch.Generator().manual_seed(0); x,y=atlas.draw(w,200000,g)
    lw,m,v,_=predictive(w,torch.zeros(1,1,11),torch.zeros(1,1,11)); q=escape(lw,m,v)          # law of y without readings
    for t in (-1.,-.3,0.,.4,1.2): print('P(y<%.1f): samples %.4f density %.4f'%(t,(y<t).float().mean(),(q[0].exp()*.5*(1+torch.erf((t-q[1])/(2*q[2]).sqrt()))).sum()))
    # expected probability-integral transform given readings must be uniform if (x, y) follow the density
    mm=torch.zeros(1,4000,11); mm[...,:4]=1; r=escape(*predictive(w,x[:,:4000],mm)[:3]); u=(r[0].exp()*.5*(1+torch.erf((y[:,:4000,None]-r[1])/(2*r[2]).sqrt()))).sum(-1)[0]; print('integral transform given four sensors, deciles',np.quantile(u.numpy(),np.arange(.1,1,.1)).round(3))
    h=torch.full((1,48),.01); k=torch.ones(1,11); l=atlas.losses(w,c['qx'],c['qnat'],c['qy'],h,k,1); q=escape(*predictive(w,c['qx'],c['qnat'])[:3]); print('loss agrees with evaluate.metrics',float(l[0]),float(metrics(*(t.double() for t in q),c['qy'].double(),half=h.double())['bin'].mean()))
