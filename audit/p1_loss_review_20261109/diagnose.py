"""Read-only training-loss audit: existing head/helpers, no labels or optimizer steps."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
import torch
from types import SimpleNamespace
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT));OUT=Path(__file__).resolve().parent
from src2.utils import load_config,setup,labels_closed,sha256
from src2.data import FeatureStore,train_geometry
from src2.loss import ColocatedCorrelationLoss,adjacent_partners
from src2.modules import load_head,objective
from src2.reference_loss import ContrastiveCorrelationLoss
cfg=load_config(ROOT/'src2/configs/train_config.yaml');setup(cfg);torch.set_num_threads(2)
c=SimpleNamespace(**cfg['training'])
class Trace(ColocatedCorrelationLoss):
 def __init__(self,c,valid):super().__init__(c,valid);self.stats=[]
 def helper(self,a,b,u,v,shift):
  loss,cd=super().helper(a,b,u,v,shift)
  with torch.no_grad():
   # Recover the exact imported centered feature affinity using constant code.
   onea=torch.ones_like(u);oneb=torch.ones_like(v)
   negfd,_=ContrastiveCorrelationLoss.helper(self,a,b,onea,oneb,0.)
   fd=-negfd
   if len(self.stats)==1:
    fd=fd.flatten(1,2).flatten(2,3).diagonal(dim1=1,dim2=2)
    cc=cd.flatten(1,2).flatten(2,3).diagonal(dim1=1,dim2=2)
   else:cc=cd
   self.stats.append(dict(affinity_mean=float(fd.mean()),attraction=float((fd>shift).float().mean()),inactive_code_fraction=float((cc<0).float().mean()),attractive_but_inactive_fraction=float(((fd>shift)&(cc<0)).float().mean()),shift=shift))
  return loss,cd
out={'description':'No optimizer step, no labels. Shipped P1 checkpoint; 3 fixed batches of 16 historical train patients.', 'batches':[]}
with labels_closed():
 store=FeatureStore(cfg);ids=store.indices('train');geo=train_geometry(cfg,store)
 model,h=load_head(cfg);model.requires_grad_(True)
 out['checkpoint_sha256']=h
 for rep in range(3):
  rng=np.random.default_rng(20261109+rep)
  patients=sorted({store.records[i]['patient'] for i in ids},key=int)
  sel=[int(rng.choice([j for j,i in enumerate(ids) if store.records[i]['patient']==p])) for p in patients]
  pos,valid,off=adjacent_partners(geo,sel,rng)
  x=store.batch([ids[j] for j in sel]);xp=store.batch([ids[j] for j in pos])
  record={'sample_ids':[store.records[ids[j]]['sample_id'] for j in sel],'offsets':off,'valid_partners':sum(valid),'input_sha256':hashlib.sha256(x.numpy().tobytes()+xp.numpy().tobytes()).hexdigest(),'modes':{}}
  for clean in (False,True):
   model.clean_teacher=clean;model.train();torch.manual_seed(90210+rep)
   f,z=model(x);fp,zp=model(xp);crit=Trace(c,torch.tensor(valid))
   total,parts=objective(crit,c,f,fp,z,zp)
   weights=[c.pos_intra_weight,c.pos_inter_weight,c.neg_inter_weight]
   params=list(model.parameters());grads=[]
   for weight,term in zip(weights,parts.values()):
    g=torch.autograd.grad(weight*term,params,retain_graph=True)
    grads.append(torch.cat([a.flatten() for a in g]))
   gnorm=[float(g.norm()) for g in grads]
   gc=[[float(F.cosine_similarity(a[None],b[None])) for b in grads] for a in grads]
   record['modes']['clean' if clean else 'dropped']={'total':float(total.detach()),'terms':{k:float(v.detach()) for k,v in parts.items()},'weighted_gradient_norms':gnorm,'gradient_cosines':gc,'intra':crit.stats[0],'partner':crit.stats[1], 'random':{k:float(np.mean([s[k] for s in crit.stats[2:]])) for k in crit.stats[2]}}
  model.eval()
  with torch.no_grad():
   _,full=model(x);infer=model.embed(x)
   record['inference_vs_training_code_cosine']=float(F.cosine_similarity(full,infer,dim=1).mean())
   lens=infer.norm(dim=1);record['inference_norm_quantiles']=torch.quantile(lens.flatten(),torch.tensor([0.,.05,.5,.95,1.])).tolist()
   u=full[:2,:,:4,:4];v=full[2:4,:,:4,:4];a=x[:2,:,:4,:4];b=x[2:4,:,:4,:4]
   helper=ContrastiveCorrelationLoss(c)
   base,_=helper.helper(a,b,u,v,c.pos_inter_shift)
   scale=torch.linspace(.1,4,16).reshape(1,1,4,4)
   scaled,_=helper.helper(a,b,u*scale,v/scale,c.pos_inter_shift)
   record['helper_positive_rescaling_loss_max_difference']=float((base-scaled).abs().max())
  out['batches'].append(record)
 out['source_hashes']={str(p.relative_to(ROOT)):sha256(p) for p in [ROOT/'src2/modules.py',ROOT/'src2/loss.py',ROOT/'src2/reference_loss.py',ROOT/'src2/train_segmentation.py',ROOT/'src2/configs/train_config.yaml',Path(__file__)]}
 out['labels_opened']=0;out['optimizer_steps']=0
(OUT/'diagnostics.json').write_text(json.dumps(out,indent=2)+'\n')
for mode in ['dropped','clean']:
 print(mode)
 for term in ['intra','partner','random']:
  print(term, {k:float(np.mean([r['modes'][mode][term][k] for r in out['batches']])) for k in ['affinity_mean','attraction','inactive_code_fraction','attractive_but_inactive_fraction']})
 print('weighted_grad_norms',np.mean([r['modes'][mode]['weighted_gradient_norms'] for r in out['batches']],axis=0).tolist())
 print('gradient_cosines',np.mean([r['modes'][mode]['gradient_cosines'] for r in out['batches']],axis=0).tolist())
print('full vs infer cosine',np.mean([r['inference_vs_training_code_cosine'] for r in out['batches']]))
print('norm quantiles',out['batches'][0]['inference_norm_quantiles'])
print('rescale loss maxdiff',max(r['helper_positive_rescaling_loss_max_difference'] for r in out['batches']))
