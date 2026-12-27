"""The calculator inside the reader: exact kriging over the surviving sensors, time and the hour of the day. For every report and every one of the 22 kernels, y is a Gaussian process
   K = l x'x/|S| + r exp(-|x-x'|^2/2|S|) + c M(dt) + d exp(-2 sin^2(pi dt/24) - dt/500) + noise
whose scale is integrated out; the kernels are weighted by the evidence of the calibration rows under the sensors S of the report, so that every one of the 2,048 patterns gets its own
exact answer. Nothing is fitted by descent."""
import math, torch
KERNELS=((1,0,0,1,.03,6.,0,0,.003),(1,0,0,1,1,60.,1,.3,.0003),(1,.3,0,1,.3,30.,0,.3,.2),(1,.3,0,1,.1,30.,1,0,.0003),(30,0,0,1,.03,6.,1,0,.2),(1,0,0,1,0,1,0,.3,1e-5),(1000,0,1,48.,1,12.,1,.3,.03),(0,0,0,1,1,300.,1,.3,.003),(30,0,0,1,1,12.,1,0,1e-5),(0,0,0,1,1,300.,1,.3,.2),(1,0,0,1,.3,30.,0,0,.2),
 (1,0,0,1,.3,30.,0,.3,.03),(1,.3,0,1,0,1,0,.3,.2),(1,0,0,1,.03,6.,1,0,.03),(30,0,0,1,1,60.,1,.3,.003),(1,.3,0,1,0,1,0,0,.0003),(1,.3,0,1,0,1,0,0,1e-5),(30,0,0,1,1,300.,1,.3,.2),(1000,0,0,1,1,300.,1,0,1e-5),(1000,0,0,1,1,12.,1,.3,.03),(1,.3,0,1,1,12.,1,0,.2),(0,0,0,1,1,300.,1,0,.0003))
S3=math.sqrt(3); E=torch.float64
def full(b):
    """Calibration readings; missing ones take the closed-form estimate from the other sensors of the row"""
    a=b['anc']; r=(b['sx']-a['mx'][:,None])*b['sm']; D=torch.cat(((a['A']*a['vy'].sqrt()[:,None])[...,None],a['D']),-1); psi=a['psi'].clamp_min(1e-4); M=torch.einsum('bnp,bpr,bps->bnrs',b['sm'],D/psi[...,None],D)+torch.eye(D.shape[-1]); f=torch.linalg.solve(M,torch.einsum('bnp,bpr->bnr',r/psi[:,None],D)[...,None])[...,0]; return torch.where(b['sm']>0,b['sx'],a['mx'][:,None]+f@D.transpose(1,2))
@torch.no_grad()
def kriging(b,qx,qm,chunk=192):
    """-> log weights, means, variances (B,Q,G) and the evidence per calibration row (B,Q)"""
    B,Q,P=qx.shape; n=b['sy'].shape[1]; sx,sy,st,qt=(v.to(E) for v in (full(b),b['sy'],b['st'],b['qt'])); mu=sy.mean(1); z=sy-mu[:,None]; tt=(st[:,:,None]-st[:,None]).abs(); tq=(st[:,None]-qt[:,:,None]).abs(); I=torch.eye(n,dtype=E)
    time={}
    for l,r,lt,la,c,ta,s,d,e in KERNELS:                                       # parts that do not depend on the pattern
        k=(c,ta,s,d)
        if k not in time:
            f=lambda x: (c*((1+S3*x/ta)*torch.exp(-S3*x/ta) if s else torch.exp(-x/ta)) if c else 0)+(d*torch.exp(-2*torch.sin(math.pi*x/24)**2-x/500) if d else 0)+x.new_zeros(x.shape)+.01; time[k]=f(tt),f(tq),c+d+.01
    q=qm.to(E); x=qx.to(E)*q; out=[]; ib=torch.arange(B)[:,None].expand(B,Q).flatten(); iq=torch.arange(Q)[None].expand(B,Q).flatten()
    for a in range(0,B*Q,chunk):
        i,j=ib[a:a+chunk],iq[a:a+chunk]; w=q[i,j]; m=w.sum(-1).clamp_min(1); X=torch.cat((sx[i]*w[:,None],x[i,j][:,None]),1); L=X@X.transpose(1,2)/m[:,None,None]; g=L.diagonal(dim1=1,dim2=2); R=torch.exp(-(g[:,:,None]+g[:,None]-2*L).clamp_min(0)/2); Ks,ks,ss=[],[],[]
        for l,r,lt,la,c,ta,s,d,e in KERNELS:
            f,fq,f0=time[c,ta,s,d]; K=l*L[:,:n,:n]+f[i]; k=l*L[:,:n,n]+fq[i,j]; o=l*L[:,n,n]+f0+r+e
            if r: K=K+r*R[:,:n,:n]; k=k+r*R[:,:n,n]
            if lt: K=K+lt*L[:,:n,:n]*torch.exp(-tt[i]/la); k=k+lt*L[:,:n,n]*torch.exp(-tq[i,j]/la); o=o+lt*L[:,n,n]
            Ks.append(K+(e+1e-8)*I); ks.append(k); ss.append(o)
        K,k,o=torch.stack(Ks,1),torch.stack(ks,1),torch.stack(ss,1); U,bad=torch.linalg.cholesky_ex(K); al=torch.cholesky_solve(torch.stack((z[i][:,None].expand_as(k),k),-1),U); quad=(z[i][:,None]*al[...,0]).sum(-1).clamp_min(1e-12)+1e-6
        W=-n/2*torch.log(quad)-U.diagonal(dim1=2,dim2=3).log().sum(-1); W=torch.where((bad==0)&torch.isfinite(W),W,-1e9); M=mu[i][:,None]+(k*al[...,0]).sum(-1); V=quad/(n-2)*(o-(k*al[...,1]).sum(-1)).clamp_min(1e-9); out.append((W,torch.nan_to_num(M),torch.nan_to_num(V,nan=1.)))
    W,M,V=(torch.cat(v).reshape(B,Q,-1) for v in zip(*out)); ev=torch.logsumexp(W,-1)/n; return torch.log_softmax(W,-1).float(),M.clamp(-50,50).float(),V.clamp(1e-8,1e4).float(),ev.float()
