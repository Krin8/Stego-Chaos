"""One actual correspondence/Adam update and signal/RNG assertions, no patient files."""
from pathlib import Path
import sys,torch,json
from types import SimpleNamespace
out=Path(__file__).resolve().parent;root=out.parents[1];sys.path.insert(0,str(root))
from src2.modules import StegoHead,objective
from src2.loss import ColocatedCorrelationLoss
from src2.utils import load_config,setup
cfg=load_config(root/'src2/configs/train_config.yaml');setup(cfg);c=SimpleNamespace(**cfg['training'])
old=StegoHead().train();new=StegoHead(clean_teacher=True).train();new.load_state_dict(old.state_dict())
x,y=torch.randn(2,768,5,5),torch.randn(2,768,5,5)
def draw(m):
 torch.manual_seed(578);a,z=m(x);b,v=m(y);return a,b,z,v,torch.get_rng_state()
af,bf,zf,vf,rf=draw(old);ac,bc,zc,vc,rc=draw(new)
assert not torch.equal(af,x) and torch.equal(ac,x) and torch.equal(bc,y)
assert torch.equal(zc,zf) and torch.equal(vc,vf) and torch.equal(rf,rc)
criterion=ColocatedCorrelationLoss(c,torch.ones(2,dtype=torch.bool))
torch.manual_seed(7);fixed,_=objective(criterion,c,ac,bc,zc,vc);torch.manual_seed(7);reference,_=objective(criterion,c,x,y,zc,vc)
assert torch.equal(fixed,reference)
opt=torch.optim.Adam(new.parameters(),lr=c.lr);w=new.cluster2[-1].weight.detach().clone();fixed.backward();opt.step();assert torch.isfinite(fixed) and not torch.equal(w,new.cluster2[-1].weight)
print(json.dumps(dict(teacher_max_abs_difference=float((ac-x).abs().max()),code_max_abs_difference=float((zc-zf).abs().max().detach()),rng_identical=True,clean_target_loss=float(fixed.detach()),direct_reference_loss=float(reference.detach()),optimizer_step_changed_weight=True),indent=2))
