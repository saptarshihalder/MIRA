import numpy as np, torch, data, joint
from joint import JointNet, predictive, escape, mix_logpdf
torch.set_num_threads(3)
P={}
for n in ('usgs_ny','usgs_wa','dwd_p','aurn_pm25'):
    d=torch.load(f'dev_panels/dev_{n}.pt',weights_only=False); s=np.arange(0,d['pool']['n'],14); p=data.panel_pool(d,torch.as_tensor(s)); T=d['tabpfn']; Q=d['tabpfn_q']; ok=np.isfinite(T['e0_nll'][s])
    ys=p['yscale'].numpy()[:,None]; yl=p['yloc'].numpy()[:,None]; y=p['qy'].double().numpy(); sy=p['sy'].double().numpy(); rep=(np.abs(y[:,:,None]-sy[:,None])<1e-6).any(-1)
    P[n]=(p,y,rep,ok); tm=(Q['e0_mean'][s]-yl)/ys; tn=Q['e0_nll'][s]-np.log(ys)
    print(f"{n:10s} TabPFN-3.5      |err| {np.abs(tm-y)[ok].mean():.3f}  nll repeat {tn[ok][rep[ok]].mean():.2f} new {tn[ok][~rep[ok]].mean():.2f}")
def show(name,**kw):
    torch.manual_seed(1); m=JointNet(**kw).eval(); out=[]
    for n,(p,y,rep,ok) in P.items():
        with torch.no_grad(): lw,mm,v,_=m(p,p['qx'],p['qnat']); nll=-mix_logpdf(lw,mm,v,p['qy']).double().numpy(); mean=(lw.exp()*mm).sum(-1).double().numpy()
        out.append(f"{n[:7]} |err| {np.abs(mean-y)[ok].mean():.3f} rep {nll[ok][rep[ok]].mean():.2f} new {nll[ok][~rep[ok]].mean():.2f}")
    print(f'{name:28s}',' | '.join(out))
only=dict(use_global=False,use_repeat=False,use_value=False)
show('d3 all'); show('paths all',slide=3); show('d3 local only',**only)
for k in (1,2,3,4): show(f'paths local only k={k}',slide=k,**only)
