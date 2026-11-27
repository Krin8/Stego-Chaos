from pathlib import Path
import os,sys,json
root=Path(__file__).resolve().parents[2];sys.path.insert(0,str(root))
from src2.utils import load_config,setup,labels_closed
from src2.modules import load_head,objective
from src2.loss import ColocatedCorrelationLoss
from src2.data import FeatureStore, train_geometry
from src2.correspondence import prepare_correspondence
from types import SimpleNamespace
import numpy as np,torch
cfg=load_config(root/'src2/configs/train_config.yaml');setup(cfg)
with labels_closed():
 st=FeatureStore(cfg);ids=st.indices('train');tr=SimpleNamespace(**cfg['training'])
 m,_=load_head(cfg);m.requires_grad_(True)
 crit,partners,_,_=prepare_correspondence(cfg,st,tr)
 idx=np.random.default_rng(104729).choice(len(ids),16,replace=False)
 pos,ok=partners(idx,np.random.default_rng(0));crit.valid=ok
 x=st.batch([ids[j] for j in idx]);y=st.batch([ids[j] for j in pos])
 f,z=m(x);fp,zp=m(y);deployed=m.embed(x);torch.manual_seed(0)
 loss,_=objective(crit,tr,f,fp,z,zp);loss.backward()
 def gn(block):return sum(float(p.grad.detach().square().sum()) for p in block.parameters() if p.grad is not None)**.5
 grad1=gn(m.cluster1);grad2=gn(m.cluster2)
 with torch.no_grad():
  cos=float(torch.nn.functional.cosine_similarity(z,deployed,dim=1).mean());maxdiff=float((z-deployed).abs().max())
  norms=deployed.norm(dim=1);m.train();torch.manual_seed(0)
  teacher,_=m(x);altered=float((teacher!=x).float().mean())
 print(json.dumps(dict(full_vs_deployed_patch_cosine=cos,max_abs=maxdiff,linear_branch_loss_gradient_norm=grad1,nonlinear_branch_loss_gradient_norm=grad2,deployed_norm_mean=float(norms.mean()),deployed_norm_sd=float(norms.std()),teacher_entries_changed_by_dropout_fraction=altered),indent=2))
