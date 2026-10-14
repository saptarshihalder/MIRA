import torch, data, joint
torch.set_num_threads(5); b=data.pool(list(data.NETS),'train',4,3); torch.manual_seed(0); S=joint.JointNet(slide=3,sizes=True,pair=True)
for p in S.parameters():
    if p.dim()>1 and p.shape[0]!=4: torch.nn.init.normal_(p,std=.05)
with torch.no_grad(): w=S.write(b)
qx,qm=b['qx'],b['qnat']*(torch.rand_like(b['qnat'])>.2)
for dt in (torch.float64,torch.float32):
    v=w.to(dt); e=[0.]*4; g=[0.]*2
    for c,R,i in ((98,5,slice(0,98)),(48,8,slice(98,146))):
        z=[t.detach().clone().requires_grad_() for t in (v.mu[:,i],v.psi[:,i],v.L[:,i,:,:R],v.muy[:,i],v.psiy[:,i],v.Ly[:,i,:R])]
        a,q=(f(*z,qx.to(dt),qm.to(dt)) for f in (joint._condition,joint._condition_blocks)); e=[max(x,float(((s-t).abs()/(1+s.abs())).max())) for x,s,t in zip(e,a,q)]
        f=lambda o: torch.autograd.grad((-.5*(o[0]+o[1])).clamp_min(-50).mean()+o[2].mean()+o[3].log().mean(),z)
        g=[max(g[0],max(float((s-t).abs().max()/(1e-6+s.abs().max())) for s,t in zip(f(joint._condition(*z,qx.to(dt),qm.to(dt))),f(joint._condition_blocks(*z,qx.to(dt),qm.to(dt)))))),0]
    print(dt,'worst relative difference: distance, logdet, mean, variance',e,'gradients',g[0])
