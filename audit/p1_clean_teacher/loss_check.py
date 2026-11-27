"""Independent value and gradient check for P1 with partial partner validity."""
from experiment import d,root
from src2.reference_loss import super_perm
from src2.modules import objective
from src2.loss import ColocatedCorrelationLoss
from src2.utils import load_config
from types import SimpleNamespace
import torch,json
from torch.nn import functional as F
torch.manual_seed(14)
cfg=SimpleNamespace(**load_config(root/'src2/configs/train_config.yaml')['training'])
cfg.feature_samples=4
B=3
x=torch.randn(B,12,5,6,dtype=torch.float32).requires_grad_()
xp=(x.detach()+.12*torch.randn_like(x)).requires_grad_()
z=torch.randn(B,7,5,6,dtype=torch.float32).requires_grad_()
zp=(z.detach()+.35*torch.randn_like(z)).requires_grad_()
valid=torch.tensor([True,False,True])
crit=ColocatedCorrelationLoss(cfg,valid)
torch.manual_seed(92);total,parts=objective(crit,cfg,x,xp,z,zp)
g=torch.autograd.grad(total,[z,zp,x,xp],allow_unused=True)
assert g[2:] == (None,None)
torch.manual_seed(92)
p,q=(torch.rand(B,4,4,2)*2-1 for _ in range(2))
# The project sampler uses float32 coordinates. Match its float32 production API.
def at(a,p):
 return F.grid_sample(a,p.transpose(1,2),align_corners=True,padding_mode='border').flatten(2).transpose(1,2)
def pair(a,b,u,v,shift,diag=False):
 with torch.no_grad():
  target=F.normalize(a,dim=-1)@F.normalize(b,dim=-1).transpose(-2,-1)
  # Per anchor row: remove the target-patch average, restore the original overall mean.
  target=target-target.mean(-1,keepdim=True)+target.mean()
 student=F.normalize(u,dim=-1)@F.normalize(v,dim=-1).transpose(-2,-1)
 loss=-(target-shift)*student.clamp_min(0)
 return (loss.diagonal(dim1=-2,dim2=-1) if diag else loss).mean()
a=at(x,p);u=at(z,p);v=at(zp,p);b=at(xp,p)
i=pair(a,a,u,u,cfg.pos_intra_shift)
j=pair(a[valid],b[valid],u[valid],v[valid],cfg.pos_inter_shift,True)
n=[]
for _ in range(cfg.neg_samples):
 perm=super_perm(B,x.device);assert (perm!=torch.arange(B)).all()
 n.append(pair(a,at(x[perm],q),u,at(z[perm],q),cfg.neg_inter_shift))
n=torch.stack(n).mean()
expected=cfg.correspondence_weight*(cfg.pos_intra_weight*i+cfg.pos_inter_weight*j+cfg.neg_inter_weight*n)
ref=torch.autograd.grad(expected,[z,zp])
err=max(float((v.detach()-parts[k].detach()).abs()) for k,v in zip(['pos_intra','pos_inter','neg_inter'],[i,j,n]))
grad=max(float((b-a).abs().max()) for a,b in zip(g[:2],ref))
assert err<1e-6 and grad<1e-6 and float(g[1][~valid].abs().max())==0
assert all(v.abs().max()>0 for v in ref)
(d/'loss_check.json').write_text(json.dumps(dict(passed=True,max_term_error=err,max_gradient_error=grad,production_total=float(total.detach()),reference_total=float(expected.detach()),teacher_gradients_absent=True,invalid_partner_gradient_zero=True),indent=2))
print((d/'loss_check.json').read_text())
