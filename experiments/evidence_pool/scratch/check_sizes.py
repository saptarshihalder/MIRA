import sys, numpy as np, torch, importlib.util, data, joint, time
from scipy.stats import multivariate_normal as mvn
from scipy.special import logsumexp
torch.set_num_threads(5); D=torch.float64
sp=importlib.util.spec_from_file_location('old','scratch/joint_before_scales.py'); old=importlib.util.module_from_spec(sp); sys.modules['old']=old; sp.loader.exec_module(old)
b=data.pool(list(data.NETS),'train',4,3); c=torch.load('runs/d3_joint/model.pt',weights_only=False)
A=old.JointNet(); A.load_state_dict(c['state']); B=joint.JointNet(); B.load_state_dict(c['state'])
with torch.no_grad(): print('defaults unchanged:',max(float((x-y).abs().max()) for x,y in zip(A(b,b['qx'],b['qnat']),B(b,b['qx'],b['qnat']))))
torch.manual_seed(0); S=joint.JointNet(slide=3,sizes=True,pair=True); print('parameters',sum(p.numel() for p in S.parameters()))
for p in S.parameters():
    if p.dim()>1 and p.shape[0]!=4: torch.nn.init.normal_(p,std=.05)
rng=np.random.default_rng(0); worst=0.
with torch.no_grad(): w=S.write(b).to(D)
W=w.logw.exp()
print('worlds',w.logw.shape,'shares sum',float((w.ls.exp().sum(-1)-1).abs().max()))
# the full predictive against brute force: every (world, size, tail) component of the joint density
for _ in range(10):
    e,q=rng.integers(len(b['sx'])),rng.integers(48); qm=b['qnat'][e,q].numpy()*(rng.random(11)>.4); I=np.flatnonzero(qm); x=b['qx'][e,q].double().numpy(); y=float(b['qy'][e,q])
    num,den=[],[]
    for k in range(w.logw.shape[1]):
        L=torch.cat((w.L[e,k],w.Ly[e,k][None])).numpy(); V0=L@L.T+np.diag(np.r_[w.psi[e,k].numpy(),w.psiy[e,k].item()]); mu=np.r_[w.mu[e,k].numpy(),w.muy[e,k].item()]; J=np.r_[I,11]; z=np.r_[x,y]
        for i,s in enumerate(joint.SIZES):
            lw=float(w.logw[e,k]+w.ls[e,k,i]); den.append(lw+(mvn.logpdf(x[I],mu[I],s*s*V0[np.ix_(I,I)]) if len(I) else 0.))
            for t,p in ((0.,1-float(w.eps[e,k])),(float(w.tau[e,k]),float(w.eps[e,k]))):
                V=s*s*V0; V=V+np.diag(np.r_[np.zeros(11),t]); num.append(lw+np.log(p)+mvn.logpdf(z[J],mu[J],V[np.ix_(J,J)]))
    ref=logsumexp(num)-logsumexp(den); lw_,m_,v_,lz=joint.predictive(w[[e]],torch.tensor(x)[None,None],torch.tensor(qm)[None,None].double()); got=float(joint.mix_logpdf(lw_,m_,v_,torch.tensor([[y]],dtype=D)))
    worst=max(worst,abs(got-ref),abs(float(lz)-logsumexp(den)))
print('predictive and evidence against brute force, worst error',worst)
for kw in ({},dict(slide=3),dict(slide=3,sizes=True),dict(slide=3,pair=True),dict(slide=3,sizes=True,pair=True)):
    torch.manual_seed(0); m=joint.JointNet(**kw); t=time.time(); lw,mu,v,lz=m(b,b['qx'],b['qnat']); l=-joint.mix_logcell(lw,mu,v,b['qy'],b['qh']).mean()-.01*lz.mean(); l.backward(); print(kw,'loss',round(l.item(),3),'finite gradients',all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None),'without gradient',[n for n,p in m.named_parameters() if p.grad is None],round(time.time()-t,2),'s')
