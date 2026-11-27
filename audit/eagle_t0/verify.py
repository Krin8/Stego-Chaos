"""Synthetic isolation/gradient checks; no labels or optimization."""
from common import *
from src_eagle.utils import load_config
from src_eagle.modules import EagleHead
from src_eagle.loss import EagleObjective,eigen_cues
from ablation import masked_lookup,masked_nce,restricted_eigen,AblationObjective
import ablation
cfg=load_config(track('src_eagle/configs/ct_seed0_full.json'));torch.manual_seed(4)
model=EagleHead(cfg).eval();obj=EagleObjective(cfg)
b,h,w=2,4,4;allbody=torch.ones(b,h,w,dtype=torch.bool)
ev=torch.randn(b,3,h,w,requires_grad=True)
l,p=model.eigen_cluster(ev,1,log_probs=True);m,mp=masked_lookup(model.eigen_cluster,ev,allbody)
assert torch.equal(l,m) and torch.equal(p.argmax(1),mp)
mask=allbody.clone();mask[:,:,0]=False
ml,assign=masked_lookup(model.eigen_cluster,ev,mask);grad=torch.autograd.grad(ml,ev)[0]
assert not grad.permute(0,2,3,1)[~mask].any() and (assign[~mask]==32).all()
z1=torch.randn(b*h*w,512,requires_grad=True);z2=torch.randn_like(z1,requires_grad=True);keys=torch.randn(b,2304,h,w)
k=keys.flatten(2);weights=F.normalize(k.transpose(1,2)@k,dim=1)
a=obj.obj(z1,z2,p.argmax(1),weights);c=masked_nce(obj.obj,z1,z2,p.argmax(1),keys,allbody)
assert torch.equal(a,c)
v=masked_nce(obj.obj,z1,z2,assign,keys,mask);gg=torch.autograd.grad(v,(z1,z2))
assert all(not g[~mask.flatten()].any() for g in gg)
im=torch.randn(b,3,64,64);code=torch.randn(b,512,h,w)
assert torch.equal(eigen_cues(im,code,4),restricted_eigen(im,code,allbody,4))
e=restricted_eigen(im,code,mask,4);assert not e.permute(0,2,3,1)[~mask].any()
# Complete objective equivalence under all-body mask, with identical sampler RNG.
ablation.body_mask=lambda images,cfg:allbody
features=[torch.randn(b,2304,h,w) for _ in range(3)]
codes=[torch.randn(b,512,h,w,requires_grad=True) for _ in range(3)]
images=[im]*3;control=AblationObjective(cfg,'T-B');body=AblationObjective(cfg,'T-C');disabled=AblationObjective(cfg,'T-A')
torch.manual_seed(55);lc,pc=control(model,images,features,codes,300)
torch.manual_seed(55);lb,pb=body(model,images,features,codes,300)
assert torch.allclose(lc,lb,atol=1e-6,rtol=1e-6)
gc=torch.autograd.grad(lc,codes,retain_graph=True);gb=torch.autograd.grad(lb,codes,retain_graph=True)
delta=max(float((x-y).abs().max()) for x,y in zip(gc,gb));assert delta<1e-6
torch.manual_seed(55);la,pa=disabled(model,images,features,codes,300)
assert torch.allclose(lc-la,.9*pc['object_nce'],atol=1e-6,rtol=1e-6)
assert pa['mix']==pc['mix']==.9 and pa['object_nce']==0
dump('verification.json',dict(allbody_loss_equal=True,allbody_gradient_max_difference=delta,air_eigen_gradient_zero=True,air_ObjNCE_gradient_zero=True,air_assignment=32,disabled_nce_only=True,labels_read=0,optimizer_steps=0))
print('T0 VERIFICATION PASSED',flush=True)
