import hashlib
p='joint.py'; s=open(p,encoding='utf-8').read()
def r(a,b):
    global s
    assert s.count(a)==1,(s.count(a),a); s=s.replace(a,b)
r("use_local=True, use_repeat=True, use_global=True, use_value=True, knn=0, slide=0, sizes=False, pair=False):",
  "use_local=True, use_repeat=True, use_global=True, use_value=True, knn=0, slide=0, sizes=False, pair=False, vote=False):")
r("        self.use = (use_global, use_local, use_repeat, use_value)\n",
  "        self.use = (use_global, use_local, use_repeat, use_value)\n        self.vote = vote                                  # ablation: no shared factors, one Gaussian vote per sensor about the target\n")
r("            ps = psi[:, None] * torch.exp(bounded(col[:, :P, :G, 1].transpose(1, 2) + torch.linspace(0, .7, G)[None, :, None], 4.)) + fl2x\n",
  "            own = psi + (a['D'][..., :self.K] ** 2).sum(-1) if self.vote else psi\n            ps = own[:, None] * torch.exp(bounded(col[:, :P, :G, 1].transpose(1, 2) + torch.linspace(0, .7, G)[None, :, None], 4.)) + fl2x\n")
r("            parts.append((g[:, 0] + math.log(.5 / G), mu, ps, Lg[:, :, :G].transpose(1, 2), muy, py, Lyg[:, :G],\n",
  "            Lw, Lyw = Lg[:, :, :G].transpose(1, 2), Lyg[:, :G]\n            if self.vote:\n                one = (torch.arange(self.R) == 0).float(); Lw, Lyw, py = Lw * one, Lyw * one, torch.full_like(py, fl2y)\n            parts.append((g[:, 0] + math.log(.5 / G), mu, ps, Lw, muy, py, Lyw,\n")
open(p,'w',encoding='utf-8',newline='\n').write(s); print(hashlib.md5(s.encode()).hexdigest())
p='colab/remote_final.py'; s=open(p,encoding='utf-8').read()
r("('a_nopair', 'joint', A, dict(pair=False)),","('a_global', 'joint', A, dict(use_local=False, use_repeat=False, use_value=False)), ('a_vote', 'joint', A, dict(use_local=False, use_repeat=False, use_value=False, G=1, slide=0, sizes=False, vote=True)),\n         ('a_nopair', 'joint', A, dict(pair=False)),")
open(p,'w',encoding='utf-8',newline='\n').write(s); print(hashlib.md5(s.encode()).hexdigest())
