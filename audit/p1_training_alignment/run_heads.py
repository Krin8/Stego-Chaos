"""Paired experimental training through the src2 trainer. No production changes."""
from pathlib import Path
import sys,json,os,hashlib
out=Path(__file__).resolve().parent;root=out.parents[1];sys.path.insert(0,str(root))
os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
import torch
from src2 import train_segmentation as runner
from src2.data import FeatureStore
from src2.utils import load_config
from src2.modules import StegoHead
from unittest.mock import patch
class FitStore(FeatureStore):
 def indices(self,split):
  assert split=='train'
  ii=super().indices('train');p=sorted({self.records[i]['patient'] for i in ii},key=int)
  h={p[k] for k in (1,5,9,13)}
  return [i for i in ii if self.records[i]['patient'] not in h]
class AlignedHead(StegoHead):
 def forward(self,features):
  # Consume the control's linear-branch mask to pair all subsequent random draws.
  self.dropout(features)
  z=self.cluster2(self.dropout(features))
  return self.dropout(features),z
def test():
 torch.manual_seed(0);c=StegoHead();a=AlignedHead();a.load_state_dict(c.state_dict());x=torch.randn(3,768,5,5)
 a.eval();assert torch.equal(a(x)[1],a.embed(x))
 c.train();a.train();torch.manual_seed(18);f,_=c(x);state=torch.get_rng_state()
 torch.manual_seed(18);g,z=a(x);assert torch.equal(g,f) and torch.equal(state,torch.get_rng_state())
 z.square().mean().backward();assert all(p.grad is None for p in a.cluster1.parameters()) and all(p.grad is not None for p in a.cluster2.parameters())
if __name__=='__main__':
 test()
 for arm,cls in [('control',StegoHead),('aligned',AlignedHead)]:
  cfg=load_config(root/'src2/configs/train_config.yaml');cfg['diagnostic_arm']=arm
  with patch.object(runner,'FeatureStore',FitStore),patch.object(runner,'StegoHead',cls):
   runner.train(cfg,out/arm)
