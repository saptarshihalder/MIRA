import importlib.util, sys, torch, data
sys.path.insert(0,'.')
from joint import JointNet
sp=importlib.util.spec_from_file_location('old','scratch/joint_before_vote.py'); old=importlib.util.module_from_spec(sp); sp.loader.exec_module(old)
arch=dict(d=128,layers=4,ff=256,slide=3,sizes=True,pair=True); torch.manual_seed(0); a=JointNet(**arch); b=old.JointNet(**arch); b.load_state_dict(a.state_dict())
for t in a.parameters(): t.data+=.02*torch.randn_like(t)
b.load_state_dict(a.state_dict()); p=data.pool(['usgs_ny_f','dwd_t2m_f'],'val',3,3)
with torch.no_grad(): print('largest difference to the version before the patch',max((x-y).abs().max().item() for x,y in zip(a(p,p['qx'],p['qnat']),b(p,p['qx'],p['qnat']))))
