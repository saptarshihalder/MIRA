import sys, time, numpy as np, torch, importlib.util, data, joint
from scipy.stats import multivariate_normal as mvn
from evaluate import pool_worlds
torch.set_num_threads(4); sp=importlib.util.spec_from_file_location('joint_d3','scratch/joint_d3.py'); old=importlib.util.module_from_spec(sp); sys.modules['joint_d3']=old; sp.loader.exec_module(old)
b=data.pool(list(data.NETS),'train',5,3); D=torch.float64; c=torch.load('runs/d3_joint/model.pt',weights_only=False)
A=old.JointNet(); A.load_state_dict(c['state']); B=joint.JointNet(); B.load_state_dict(c['state'])
with torch.no_grad():
    a=old.condition(A.write(b).to(D),b['qx'].double(),b['qnat'].double()); w=B.write(b).to(D); n=joint.condition(w,b['qx'].double(),b['qnat'].double()); print('same as before, trained d3 network:',max(float(((x-y).abs()/(1+x.abs())).max()) for x,y in zip(a,n)), 'ranks',w.ranks)
torch.manual_seed(0); S=joint.JointNet(slide=3)
for p in S.parameters():
    if p.dim()>1: torch.nn.init.normal_(p,std=.05)
rng=np.random.default_rng(0); worst=0.
with torch.no_grad(): w=pool_worlds([S.write(b),B.write(b)] if False else [S.write(b),S.write(b)]).to(D)
print('ranks of a pool of two',w.ranks, 'worlds',w.logw.shape[1])
for _ in range(80):
    e,q=rng.integers(len(b['sx'])),rng.integers(48); c=int(rng.choice([0,1,5,60,97,98,110,145,146,243,250,291])); qm=b['qnat'][e,q].numpy()*(rng.random(11)>.4); I=np.flatnonzero(qm)
    L=torch.cat((w.L[e,c],w.Ly[e,c][None])).numpy(); V=L@L.T+np.diag(np.r_[w.psi[e,c].numpy(),w.psiy[e,c].item()]); mu=np.r_[w.mu[e,c].numpy(),w.muy[e,c].item()]; x=b['qx'][e,q].double().numpy()
    ev,m,v=joint.condition(w[[e]],torch.tensor(x)[None,None],torch.tensor(qm)[None,None].double())
    if len(I): G=np.linalg.solve(V[np.ix_(I,I)],V[I,11]); ref=(mvn.logpdf(x[I],mu[I],V[np.ix_(I,I)]),mu[11]+G@(x[I]-mu[I]),V[11,11]-G@V[I,11])
    else: ref=(0.,mu[11],V[11,11])
    worst=max(worst,*(abs(float(t[0,0,c])-r)/(1+abs(r)) for t,r in zip((ev,m,v),ref)))
print('path worlds against brute force, worst relative error',worst)
