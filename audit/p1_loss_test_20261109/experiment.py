from pathlib import Path
import sys,os,json,hashlib
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'audit/p1_training_alignment'))
os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
import numpy as np,torch
from types import SimpleNamespace
from torch.nn import functional as F
from unittest.mock import patch
from src2 import train_segmentation as runner
from src2.modules import StegoHead,objective as base_objective
from src2.data import FeatureStore
from src2.utils import load_config,write_json,sha256,labels_closed
from src2.correspondence import prepare_correspondence
from src2.reference_loss import sample
from run_heads import FitStore,root

# Gram matching regularizer on paired samples from each image.
def keep_term(features,codes,seed=None):
 b=features.shape[0];shape=[b,11,11,2]
 coords=torch.rand(shape,device=features.device)*2-1
 ft=sample(features,coords).flatten(2).transpose(1,2)
 zt=sample(codes,coords).flatten(2).transpose(1,2)
 ft=F.normalize(ft,dim=-1);zt=F.normalize(zt,dim=-1)
 target=ft@ft.transpose(1,2);student=zt@zt.transpose(1,2)
 return (student-target.detach()).square().mean()

def trainer_objective(lam, log_holder):
 def obj(criterion,cfg,features,partner_features,code,partner_code):
  total,parts=base_objective(criterion,cfg,features,partner_features,code,partner_code)
  lk=keep_term(features,code)
  log_holder['last_keep']=float(lk.detach())
  return total+lam*lk,{**parts,'feature_keep':lk}
 return obj

def calibrate():
 cfg=load_config(ROOT/'src2/configs/train_config.yaml');cfg['training']['clean_teacher']=True
 torch.manual_seed(0);torch.set_num_threads(2);store=FitStore(cfg);ids=store.indices('train')
 batch=ids[:16]; geo=None
 criterion,partners,_,_=prepare_correspondence(cfg,store,SimpleNamespace(**cfg['training']))
 rng=np.random.default_rng(20261109);p,valid=partners(batch,rng)
 x=store.batch(batch);xp=store.batch(p);model=StegoHead(clean_teacher=True).train()
 torch.manual_seed(441);f,z=model(x);fp,zp=model(xp)
 total,_=base_objective(criterion,SimpleNamespace(**cfg['training']),f,fp,z,zp)
 lk=keep_term(f,z)
 params=list(model.cluster2.parameters())
 g1=torch.autograd.grad(total,params,retain_graph=True);g2=torch.autograd.grad(lk,params)
 n1=torch.cat([g.flatten() for g in g1]).norm();n2=torch.cat([g.flatten() for g in g2]).norm()
 lam=float((.10*n1/n2).detach())
 return dict(seed=0,fit_sample_ids=[store.records[i]['sample_id'] for i in batch],valid_partner_count=int(sum(valid)),gradient_norm_stego=float(n1),gradient_norm_keep_unweighted=float(n2),target_gradient_fraction=.10,lambda_keep=lam,optimizer_steps=0,labels_opened=0)

if __name__=='__main__':
 cal=calibrate();write_json(HERE/'calibration.json',cal);print(json.dumps(cal,indent=2),flush=True)
 # Train only after calibration is fixed and persisted.
 cfg=load_config(ROOT/'src2/configs/train_config.yaml');cfg['training']['clean_teacher']=True;cfg['diagnostic_arm']='clean_teacher_plus_feature_keep';cfg['training']['feature_keep_weight']=cal['lambda_keep']
 logs={};runner.objective=trainer_objective(cal['lambda_keep'],logs)
 with patch.object(runner,'FeatureStore',FitStore): runner.train(cfg,HERE/'preserve')
 print('TRAINING_DONE',flush=True)
