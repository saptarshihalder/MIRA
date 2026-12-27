"""Training windows from the atlas: a random network, target, set of eleven inputs, length of the window and order of calibration and reports."""
import glob, os, numpy as np, pandas as pd, data
DIR=os.environ.get('ATLAS','../../data_snapshots/atlas'); _N={}; SHARE=dict(iem=.45,usgs=.3,airnow=.13,noaa=.06,smhi=.06)
def names(): return sorted(os.path.basename(f)[:-4] for f in glob.glob(DIR+'/*.npz'))
def net(n):
    if n not in _N:
        if len(_N)>=int(os.environ.get('ATLAS_CACHE','60')): _N.pop(next(iter(_N)))
        d=np.load(f'{DIR}/{n}.npz'); V=d['V'].astype('float32'); ok=np.isfinite(V); D=pd.DataFrame(V); C=D.corr(min_periods=len(V)//4).abs().to_numpy(copy=True); np.fill_diagonal(C,np.nan)
        # the same instrument under another name: equal in more than half of the instants
        near=np.argsort(-np.where(np.isfinite(C),C,-1),1)[:,:40]; O=[]; st=[]
        for t in range(V.shape[1]):
            j=near[t]; j=j[np.isfinite(C[t,j])]; b=ok[:,t]; same=(V[b][:,j]==V[b,t][:,None]).mean(0)>.5; O.append(j[~same]); u=np.unique(V[b,t]); u=np.diff(u); u=u[u>1e-6]; st.append(np.quantile(u,.1) if len(u) else 1e-3)
        _N[n]=dict(V=V,h=(d['ts']-d['ts'][0]).astype('timedelta64[s]').astype(float)/3600,near=O,step=np.array(st),log=str(d['transform'])=='log1p')
    return _N[n]
def draw(names_,n,rng,ns):
    X,Y,M,H,Q,A=[],[],[],[],[],[]; fam={}; [fam.setdefault(x.split('_')[0],[]).append(x) for x in names_]; F=sorted(fam); w=np.array([SHARE.get(f,.05) for f in F]); w=w/w.sum()
    while len(X)<n:
        f=fam[F[rng.choice(len(F),p=w)]]; a=net(f[rng.integers(len(f))]); V,h=a['V'],a['h']; t=int(rng.integers(V.shape[1])); o=a['near'][t]
        if len(o)<11: continue
        k=min(len(o),11 if rng.random()<.5 else int(rng.integers(11,41))); use=rng.permutation(np.sort(rng.choice(k,11,replace=False))); use=o[use]; days=float(np.exp(rng.uniform(np.log(2.),np.log(14.)))) if h[1]<.75 else float(np.exp(rng.uniform(np.log(4.5),np.log(20.)))); L=int(days*24/h[1]); s=int(rng.integers(max(1,len(V)-L))); r=np.arange(s,min(len(V),s+L)); r=r[np.isfinite(V[r,t])]
        if len(r)<ns+48: continue
        p=rng.choice(r,ns+48,replace=False); u=rng.random()
        if u<.55: p=np.sort(p)                                             # calibration first; below .25 every report stands alone, soon after the calibration
        elif u<.65: p=np.sort(p); i=int(rng.integers(0,49)); c=np.arange(i,i+ns); p=np.r_[p[c],np.delete(p,c)]          # calibration in one block, reports on both sides
        y=V[p,t]
        if len(np.unique(y[:ns]))<5: continue
        x=V[np.ix_(p,use)]; X.append(x); Y.append(y); M.append(np.isfinite(x[:ns])&(rng.random((ns,11))>rng.choice([0,0,.2]))); H.append(h[p]-h[s]); Q.append(np.full(48,max(a['step'][t],1e-4)/2)); A.append(float(u<.25))
    return [np.stack(v) for v in (X,Y,M,H,Q,A)]
def pool(names_,n,rng,ns):
    X,Y,M,H,Q,A=draw(names_,n,rng,ns); d=data.standardize(X,Y,M,ns); d['qh']=np.minimum(Q/d['yscale'][:,None],.05); d['st'],d['qt'],d['alone']=H[:,:ns],H[:,ns:],A; return data.attach_anchor(d)
if __name__=='__main__':
    import time; rng=np.random.default_rng(0); N=names(); t=time.time(); d=pool(N,200,rng,48); print(len(N),'networks',time.time()-t,'s'); print({k:(tuple(v.shape),float(v.abs().max())) for k,v in d.items() if k!='anc'})
