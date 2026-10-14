# closed-form pool of path worlds, with and without scale copies of every world (a finite scale mixture shares one conditioning)
import numpy as np, torch, itertools, time, math
import data
from joint import JointNet, mix_logcell, crps, escape
torch.set_num_threads(6)
def cond(mu,psi,L,muy,psiy,Ly,qx,qm):
    ip=1/psi; M=torch.einsum('bqp,bcpr,bcps->bqcrs',qm,L*ip[...,None],L)+torch.eye(L.shape[-1]); r=(qx[:,:,None]-mu[:,None])*qm[:,:,None]; rp=r*ip[:,None]
    n=torch.einsum('bqcp,bcpr->bqcr',rp,L); C=torch.linalg.cholesky(M); sn=torch.linalg.solve_triangular(C,n[...,None],upper=False)[...,0]; ly=Ly[:,None,:,:,None].expand(M.shape[:-1]+(1,)); sl=torch.linalg.solve_triangular(C,ly,upper=False)[...,0]
    delta=(r*rp).sum(-1)-(sn*sn).sum(-1); ld=2*torch.diagonal(C,dim1=-2,dim2=-1).log().sum(-1)+qm@psi.log().transpose(1,2)
    return delta,ld,muy[:,None]+(sn*sl).sum(-1),psiy[:,None]+(sl*sl).sum(-1)
def build(b,al,be,k,ay=None,fx=.01,fy=.001,fac=0.):
    ay=al if ay is None else ay; sx,sy,sm,a=b['sx'],b['sy'],b['sm'],b['anc']; B,n,P=sx.shape
    f=NET.features(b); Lx,psi,xhat,vbar=f[4],f[5],f[6],f[7]; c0=torch.where(sm>0,sx,xhat); w,d2=JointNet.neighbours(c0,sy,sm); vx,vy=JointNet.scatter(w,c0,sy); wt,j=w.topk(k,-1); ar=torch.arange(B)[:,None,None]; amp=(wt+1e-12).sqrt()*be
    L=((c0[ar,j]-c0[:,:,None])*amp[...,None]).transpose(2,3); Ly=(sy[ar[...,0],j.reshape(B,-1)].reshape(B,n,-1)-sy[:,:,None])*amp
    lyf=torch.zeros(B,1,3); lyf[...,0]=a['vy'].sqrt()[:,None]
    if fac: L=torch.cat((L,fac*Lx[:,None].expand(B,n,P,3)),-1); Ly=torch.cat((Ly,fac*lyf.expand(B,n,3)),-1)
    ps=al*vx+fx**2; ps=torch.where(sm>0,ps,psi[:,None]+ps)
    return c0,ps,L,sy,ay*vy+fy**2,Ly
NET=JointNet(slide=3); D={}
for name in ('usgs_ny','usgs_wa','dwd_p','aurn_pm25'):
    d=torch.load(f'dev_panels/dev_{name}.pt',weights_only=False); s=torch.arange(0,d['pool']['n'],12); s=s[torch.tensor(np.isfinite(d['tabpfn']['e0_nll'][s.numpy()]))]; b=data.panel_pool(d,s); y=d['pool']['qy'][s].double().numpy(); sc=b['yscale'].numpy()[:,None]
    D[name]=(b,torch.tensor(data.step(name,y)/2/sc),(np.abs(d['tabpfn_q']['e0_mean'][s.numpy()].astype(float)-y)/sc).mean(),(d['tabpfn']['e0_crps'][s.numpy()]/sc[:,0]).mean(),np.maximum(d['tabpfn_q']['e0_nll'][s.numpy()].astype(float)-np.log(data.step(name,y)),0).mean(), {e:torch.tensor(d['conds'][e][s.numpy()]).float() for e in (0,6)})
def run(sc,pi,g=.02,glob=True,**kw):
    out=[]
    for name,(b,h,tm,tc,tb,conds) in D.items():
        with torch.no_grad():
            qx,qm,yy=b['qx'],conds[0],b['qy']; B,n=b['sy'].shape; w=build(b,**kw); dl,ld,m,v=cond(*w,qx,qm); nS=qm.sum(-1)[...,None]
            comps=[(math.log((1-g)*p/n)-.5*(dl/s**2+ld+nS*(2*math.log(s)+math.log(2*math.pi))),m,s*s*v) for s,p in zip(sc,pi)]
            a=b['anc']; f=NET.features(b); lyg=torch.zeros(B,1,3); lyg[...,0]=a['vy'].sqrt()[:,None]
            dg,lg,mg,vg=cond(a['mx'][:,None],f[5][:,None],f[4][:,None],a['my'][:,None],.02*f[7][:,None]+1e-6,lyg,qx,qm); comps.append((math.log(g)-.5*(dg+lg+nS*math.log(2*math.pi)),mg,vg))
            lw=torch.cat([c[0] for c in comps],-1); lw=torch.log_softmax(lw,-1); m=torch.cat([c[1] for c in comps],-1); v=torch.cat([c[2] for c in comps],-1); mean=(lw.exp()*m).sum(-1); lw,m,v=escape(lw,m,v)
            l,i=lw.topk(48,-1); l=l-torch.logsumexp(l,-1,keepdim=True); F=lambda t:t.reshape(-1,t.shape[-1]); c=crps(F(l),F(m.gather(-1,i)),F(v.gather(-1,i)),yy.reshape(-1)).mean().item(); bl=(-mix_logcell(lw.double(),m.double(),v.double(),yy.double(),h)-torch.log(2*h)).clamp_min(0).mean().item()
        out.append((float((mean-yy).abs().mean())/tm,c/tc,tb-bl))
    return out
def show(tag,o): print(f'{tag:58s}',' | '.join(f'{a:.3f} {b_:.3f} {c:+.2f}' for a,b_,c in o),f' mean crps ratio {np.exp(np.mean([np.log(x[1]) for x in o])):.3f} bin {np.mean([x[2] for x in o]):+.3f}',flush=True)
print('columns: usgs_ny | usgs_wa | dwd_p | aurn_pm25; mae ratio, crps ratio, gain at the reporting step (no training at all)')
for al in (.03,.1,.3): show(f'one scale, noise {al}',run((1,),(1,),al=al,be=.5,k=3))
for sc,pi in (((1,2,4),(.6,.3,.1)),((1,3,9),(.6,.3,.1)),((.5,1,2,4),(.25,.4,.25,.1)),((.3,1,3,9),(.25,.4,.25,.1))):
    for al in (.03,.1,.3): show(f'scales {sc} noise {al}',run(sc,pi,al=al,be=.5,k=3))
