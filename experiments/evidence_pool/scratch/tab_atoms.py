# how does TabPFN-3.5 treat river queries: calm windows, rising water, repeated values
import numpy as np, torch, data
for n in ('usgs_ny','usgs_wa'):
    d=torch.load(f'dev_panels/dev_{n}.pt',weights_only=False); q=d['pool']; T=d['tabpfn']; Q=d['tabpfn_q']; ok=np.isfinite(T['e0_nll'])
    y=q['qy'].double().numpy()[ok]; sy=q['sy'].double().numpy()[ok]; m=Q['e0_mean'][ok].astype(float); nl=Q['e0_nll'][ok].astype(float); w=data.step(n,y); s=np.maximum(sy.std(1),1e-4*(1+np.abs(sy.mean(1))))[:,None]
    nu=np.array([len(np.unique(np.round(a,6))) for a in sy]); cell=np.maximum(nl-np.log(w),0); ae=np.abs(m-y)/s; dens=np.exp(-nl)*w
    print(n,'distinct calibration values per window: quartiles',np.quantile(nu,[.1,.25,.5,.75,.9]))
    for lo,hi in ((1,4),(4,8),(8,16),(16,49)):
        k=(nu>=lo)&(nu<hi); print(f'   {lo}-{hi-1} distinct values: share {k.mean():.2f}  step/sd {np.median((w/s)[k]):.3f}  TabPFN: loss at the step {cell[k].mean():.3f}, |err|/sd {ae[k].mean():.3f}, density*step > 1 in {(dens[k]>1).mean():.2f} of the queries')
