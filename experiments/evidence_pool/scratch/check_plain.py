import sys, torch, importlib.util, data, plain, time
torch.set_num_threads(5); sys.modules.setdefault('plain_old',None)
sp=importlib.util.spec_from_file_location('plain_old','scratch/plain_before_pair.py'); old=importlib.util.module_from_spec(sp); sys.modules['plain_old']=old; sp.loader.exec_module(old)
b=data.pool(list(data.NETS),'train',4,3); c=torch.load('runs/d3_plain/model.pt',weights_only=False)
A=old.PlainNet(); A.load_state_dict(c['state']); B=plain.PlainNet(); B.load_state_dict(c['state'])
with torch.no_grad(): print('defaults unchanged',max(float((x-y).abs().max()) for x,y in zip(A(b,b['qx'],b['qnat']),B(b,b['qx'],b['qnat']))))
torch.manual_seed(0); M=plain.PlainNet(near=True,pair=True); print('parameters',sum(p.numel() for p in M.parameters()))
for p in M.parameters():
    if p.dim()>1 and p.shape[0]!=4: torch.nn.init.normal_(p,std=.1)
with torch.no_grad():
    q=b['qnat']*(torch.rand_like(b['qnat'])>.3); r=M(b,b['qx']*q,q)
    i=torch.randperm(48); s=M(b,(b['qx']*q)[:,i],q[:,i]); print('queries do not see each other: permuted',max(float((x[:,i]-y).abs().max()) for x,y in zip(r,s)),' one query alone',max(float((x[:,[7]]-y).abs().max()) for x,y in zip(r,M(b,(b['qx']*q)[:,[7]],q[:,[7]]))))
    z=torch.where(q>0,b['qx'],torch.randn_like(b['qx'])*9); print('lost readings are not used',max(float((x-y).abs().max()) for x,y in zip(r,M(b,z*q,q))))
torch.manual_seed(0); m=plain.PlainNet(near=True,pair=True); t=time.time(); lw,mu,v=m(b,b['qx'],b['qnat']); l=-plain.torch.logsumexp(lw-.5*(v.log()+(b['qy'][...,None]-mu)**2/v),-1).mean(); l.backward(); print('loss',l.item(),'finite',all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None),'unused',[n for n,p in m.named_parameters() if p.grad is None],round(time.time()-t,2),'s')
