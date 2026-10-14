# How good can a closed-form pool of local worlds be on rivers? Grid over bandwidth and path scale, and leave-one-out choice per window
import numpy as np, torch, itertools, sys, time
import data
from joint import Worlds, predictive, JointNet
torch.set_num_threads(6)
def build(b, al, be, k, temp, fx=.01, fy=.001, gshare=.02):
    sx,sy,sm,a=b['sx'],b['sy'],b['sm'],b['anc']; B,n,P=sx.shape
    f=NET.features(b); Lx,psi,xhat,vbar=f[4],f[5],f[6],f[7]
    c0=torch.where(sm>0,sx,xhat); w,d2=JointNet.neighbours(c0,sy,sm); w=torch.softmax(-.5*d2*temp,-1)
    vx,vy=JointNet.scatter(w,c0,sy); wt,j=w.topk(k,-1); ar=torch.arange(B)[:,None,None]; amp=(wt+1e-12).sqrt()*be
    L=((c0[ar,j]-c0[:,:,None])*amp[...,None]).transpose(2,3); Ly=(sy[ar[...,0],j.reshape(B,-1)].reshape(B,n,-1)-sy[:,:,None])*amp
    ps=al*vx+fx**2; ps=torch.where(sm>0,ps,psi[:,None]+ps); py=al*vy+fy**2
    # one global world for escape
    G=1; Lg=torch.cat((Lx,torch.zeros(B,P,max(0,k-3))),-1)[:,None]; R=max(k,3); pad=lambda t:torch.nn.functional.pad(t,(0,R-t.shape[-1]))
    lyg=torch.zeros(B,1,R); lyg[...,0]=a['vy'].sqrt()[:,None]
    lw=torch.cat((torch.full((B,n),np.log((1-gshare)/n)),torch.full((B,1),np.log(gshare))),1)
    z=torch.full((B,n+1),1e-6)
    return Worlds(lw,torch.cat((c0,a['mx'][:,None]),1),torch.cat((ps,psi[:,None]),1),torch.cat((pad(L),Lg),1),torch.cat((sy,a['my'][:,None]),1),torch.cat((py,.02*vbar[:,None]+1e-6),1),torch.cat((pad(Ly),lyg),1),z,z)
def loo(w,b):
    """leave-one-out predictive mean and log loss of the calibration rows; the world anchored at the row (and exact copies) is left out"""
    sx,sy,sm=b['sx'],b['sy'],b['sm']; from joint import condition
    ev,m,v=condition(w,sx,sm); n=sy.shape[1]; a=w.logw[:,None]+ev
    a[:,torch.arange(n),torch.arange(n)]=-1e9
    lw=torch.log_softmax(a,-1); return (lw.exp()*m).sum(-1), -torch.logsumexp(lw-.5*(np.log(2*np.pi)+v.log()+(sy[...,None]-m)**2/v),-1)
NET=JointNet(slide=3)
for name in ('usgs_ny','usgs_wa'):
    d=torch.load(f'dev_panels/dev_{name}.pt',weights_only=False); s=torch.arange(0,d['pool']['n'],6); b=data.panel_pool(d,s); y=d['pool']['qy'][s].double().numpy()
    ok=np.isfinite(d['tabpfn']['e0_nll'][s.numpy()]); T=np.abs(d['tabpfn_q']['e0_mean'][s.numpy()].astype(float)-y); sc=b['yscale'].numpy()[:,None]; T=(T/sc)[ok]
    dn=(torch.tensor(d['pool']['qx'][s].numpy())); NN=None
    print(name,'TabPFN MAE (calibration sd)',T.mean().round(4)); res={}
    for al,be,k,temp in itertools.product((.003,.01,.03,.1,.3),(.5,1.,1.5),(3,),(1.,3.)):
        with torch.no_grad():
            w=build(b,al,be,k,temp); lw,m,v,_=predictive(w,b['qx'],b['qnat']); mean=(lw.exp()*m).sum(-1).double().numpy(); yy=b['qy'].double().numpy(); lm,ln=loo(w,b)
        res[al,be,k,temp]=(np.abs(mean-yy),np.abs(lm.numpy()-b['sy'].numpy()).mean(1),ln.clamp_max(10).mean(1).numpy(),mean)
    best=sorted(res.items(),key=lambda t:t[1][0][ok].mean())[:4]; print('  best fixed settings',[(k_,round(v_[0][ok].mean(),4)) for k_,v_ in best])
    keys=list(res); E=np.stack([res[q][0].mean(1) for q in keys]); LA=np.stack([res[q][1] for q in keys]); LN=np.stack([res[q][2] for q in keys]); M=np.stack([res[q][3] for q in keys])
    for nm,L in (('leave-one-out absolute error',LA),('leave-one-out log loss',LN)):
        c=L.argmin(0); print('  chosen per window by',nm,E[c,np.arange(E.shape[1])][ok].mean().round(4)); 
        W=np.exp(-(L-L.min(0))*48*(1. if nm.endswith('loss') else 3)); W/=W.sum(0); mm=(W[...,None]*M).sum(0); print('    averaged with weights',np.abs(mm-b['qy'].double().numpy())[ok].mean().round(4))
    print('  oracle per window',E.min(0)[ok].mean().round(4))
