"""Image-only audit of the teacher's attraction decisions. No optimizer, masks or model selection."""
from run_heads import FitStore,root,out
from src2.utils import load_config,setup,labels_closed,write_json
from src2.correspondence import prepare_correspondence
from src2.loss import ColocatedCorrelationLoss
from types import SimpleNamespace
import numpy as np,torch
cfg=load_config(root/'src2/configs/train_config.yaml');setup(cfg);tr=SimpleNamespace(**cfg['training'])
class Capture(ColocatedCorrelationLoss):
 def helper(self,f1,f2,c1,c2,shift):
  loss,cd=super().helper(f1,f2,c1,c2,shift)
  key={tr.pos_intra_shift:'self',tr.pos_inter_shift:'adjacent',tr.neg_inter_shift:'random'}[shift]
  a=loss.detach()
  if key=='adjacent':a=a.flatten(1,2).flatten(2,3).diagonal(dim1=1,dim2=2)
  total=seen[key];total[0]+=int((a<0).sum());total[1]+=a.numel()
  return loss,cd
with torch.no_grad(),labels_closed():
 st=FitStore(cfg);ids=st.indices('train');_,partners,_,_=prepare_correspondence(cfg,st,tr)
 rng=np.random.default_rng(20261003)
 sample=rng.choice(len(ids),160,replace=False);result={key:{term:[0,0] for term in ['self','adjacent','random']} for key in ['clean_calibration','training_dropout']}
 for i,ii in enumerate(sample.reshape(-1,16)):
  jj,valid=partners(ii,rng);a=st.batch([ids[t] for t in ii]);b=st.batch([ids[t] for t in jj])
  c=Capture(tr,valid);torch.manual_seed(1729+i)
  da=torch.nn.functional.dropout2d(a,.1,True);db=torch.nn.functional.dropout2d(b,.1,True)
  ones=torch.ones_like(a[:,:1])
  for key,fa,fb in [('clean_calibration',a,b),('training_dropout',da,db)]:
   seen=result[key];torch.manual_seed(20261003+i);c(fa,fb,None,None,ones,ones)
 rates={key:{k:a/b for k,(a,b) in data.items()} for key,data in result.items()}
 write_json(out/'teacher_check.json',dict(anchors=160,fit_patients=12,fractions=rates,counts=result,labels_read=False));print(rates)
