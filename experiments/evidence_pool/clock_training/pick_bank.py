"""Choice of the 32 kernels of bank.py (SPECS32), the two steps as they were run, joined in one file (paths of the scratch folder replaced).

    ATLAS=../../data_snapshots/atlas python clock_training/pick_bank.py score 1   (and 2, 3): evidence and predictive density of every kernel of ALL on training windows of the atlas,
                                                                                   for three jobs: a report right after the calibration, between calibration rows, later
    python clock_training/pick_bank.py choose                                     : greedy choice of 32 kernels by the mean log score of their evidence-weighted mixture"""
import sys, math, os, numpy as np, torch; sys.path[:0]=['.']
from bank import ALL
if sys.argv[1]=='score':
    import atlas_windows as atlas; from bank import bank
    seed=int(sys.argv[2]); torch.set_num_threads(1); torch.manual_seed(seed); rng=np.random.default_rng(500+seed); W,Pd=[],[]
    for it in range(2):
        b=atlas.pool(atlas.names(),120,rng,48); B=len(b['sx']); order=b['qt']-b['st'].amax(1,keepdim=True); after=(order>0)
        for job in ('next','between','later'):
            if job=='next': j=torch.where(after,order,torch.full_like(order,1e9)).argmin(1); ok=after.any(1)
            elif job=='between': j=torch.where(order<0,torch.rand(order.shape),-1.).argmax(1); ok=(order<0).any(1)
            else: j=torch.where(after,torch.rand(order.shape),-1.).argmax(1); ok=after.sum(1)>3
            i=torch.arange(B)[ok]; j=j[ok]; sub={k:(v[i] if torch.is_tensor(v) and v.shape[0]==B else v) for k,v in b.items() if k!='anc'}; sub['anc']={k:v[i] for k,v in b['anc'].items()}; sub['qt']=b['qt'][i,j][:,None]
            for k in (0,3,7):
                q=b['qnat'][i,j].clone(); rk=(torch.rand(q.shape)+10*(1-q)).argsort(-1).argsort(-1); q=(q*(rk>=k)).double()[:,None]; lw,m,v,_=bank(sub,b['qx'][i,j][:,None].double()*q,q,raw=True); y=b['qy'][i,j].double()[:,None,None]
                W.append(lw[:,0]); Pd.append((-.5*(torch.log(2*math.pi*v)+(y-m)**2/v))[:,0].clamp_min(-60)); print(seed,it,job,k,len(i),flush=True)
    torch.save((ALL,torch.cat(W),torch.cat(Pd)),f'pick2_{seed}.pt')
if sys.argv[1]=='choose':
    Z=[torch.load(f'pick2_{i}.pt') for i in (1,2,3)]; A=Z[0][0]; W=torch.cat([z[1] for z in Z]); P=torch.cat([z[2] for z in Z]); N=len(W); print(N,len(A))
    wide=-.5*(math.log(2*math.pi*9)+1.)
    def val(idx): w=torch.log_softmax(W[:,idx],1); m=torch.logsumexp(w+P[:,idx],1); return torch.logaddexp(m+math.log(.97),torch.tensor(wide+math.log(.03))).mean().item()
    print('all kernels',round(val(list(range(len(A)))),4))
    S_=[]; best_single=max((val([j]),j) for j in range(len(A))); print('best single',best_single,A[best_single[1]])
    for k in range(32):
        sc,j=max((val(S_+[j]),j) for j in range(len(A)) if j not in S_); S_.append(j); print(k+1,round(sc,4),A[j],flush=True)
    torch.save([A[j] for j in S_],'bank32.pt'); print([A[j] for j in S_])
