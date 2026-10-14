import numpy as np, torch, data, sys
from evaluate import load, score_many
torch.set_num_threads(3)
m=load('runs/d3_joint')[0]
for n in ('usgs_ny','usgs_wa','dwd_p'):
    d=torch.load(f'dev_panels/dev_{n}.pt',weights_only=False); s=np.arange(0,d['pool']['n'],8); p=data.panel_pool(d,torch.as_tensor(s)); T=d['tabpfn']; Q=d['tabpfn_q']
    ys=p['yscale'].numpy()[:,None]; yl=p['yloc'].numpy()[:,None]; y=p['qy'].double().numpy(); tm=(Q['e0_mean'][s]-yl)/ys; ok=np.isfinite(T['e0_nll'][s])
    sx,sm,sy,qx,qn=(p[k].double().numpy() for k in ('sx','sm','sy','qx','qnat'))
    # distance on commonly observed sensors
    D=(((qx[:,:,None]-sx[:,None])**2)*qn[:,:,None]*sm[:,None]).sum(-1)/np.maximum((qn[:,:,None]*sm[:,None]).sum(-1),1)
    def ker(h):
        w=np.exp(-.5*(D-D.min(-1,keepdims=True))/h**2); return (w*sy[:,None]).sum(-1)/w.sum(-1)
    nn1=np.take_along_axis(sy,D.argmin(-1),1)
    r=score_many([m],p,{0:p['qnat']},per_query=True)[0]; um=(r['mean']-yl)/ys
    se=lambda a:(a-y)[ok]**2
    msg={'tabpfn':se(tm),'upt800':se(um),'1nn':se(nn1),**{f'kernel{h}':se(ker(h)) for h in (.03,.1,.2)}}
    print(n,'RMSE',{k:round(float(np.sqrt(v.mean())),4) for k,v in msg.items()},'| median |err|',{k:round(float(np.median(np.sqrt(v))),4) for k,v in msg.items()},'| mean |err|',{k:round(float(np.sqrt(v).mean()),4) for k,v in msg.items()})
    # is y an exact repeat; log loss split
    rep=(np.abs(y[:,:,None]-sy[:,None])<1e-6).any(-1)[ok]; tn=(Q['e0_nll'][s]-np.log(ys))[ok]; un=(r['nll']-np.log(ys))[ok]
    print('   repeats',round(rep.mean(),3),'log loss on repeats: tabpfn',round(tn[rep].mean(),3),'upt',round(un[rep].mean(),3),'| on new values: tabpfn',round(tn[~rep].mean(),3),'upt',round(un[~rep].mean(),3))
