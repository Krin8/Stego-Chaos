"""Reproduce the soft-score runner's exact four-row image-only forward chunk."""
from pathlib import Path
import hashlib,json,sys
import numpy as np,torch
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from audit.round24 import train as base
from audit.round24 import cluster_map_readout as maps
CASE='amos_0206';FOLD=0;ARM='W';SNAP=0;K=32;SCR=Path.home()/'stego_scratch/round24';AUD=ROOT/'audit/round24'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha(AUD/'DECLARED_ADDENDUM_5.md')=='29eba6f796b448c6cbf22510d3b4685e9fcd182fd6963c0f8fc61194a6498059'
device='mps' if torch.backends.mps.is_available() else 'cpu';torch.set_num_threads(2);torch.set_grad_enabled(False)
seal=json.loads((AUD/'RUN24_TRAINING_SEAL.json').read_text())
heads,hh=maps.load_heads(ARM,FOLD,seal,device)
centers,cm=maps.load_centers(ARM,FOLD);c=centers[(SNAP,K)]
meta,x=base.load_case(ARM,CASE)
mapp=SCR/f'candidate_cluster_maps/fold_{FOLD}/{ARM}/{CASE}/batch{SNAP:04d}_K{K}.npy';saved_all=np.load(mapp,allow_pickle=False)
all_mis=[];chunk_details=[]
for r0 in range(0,len(x),4):
 r1=min(len(x),r0+4)
 toks=[np.asarray(x[row],dtype=np.float32).reshape(28,28,768).transpose(2,0,1).copy() for row in range(r0,r1)]
 t=torch.from_numpy(np.stack(toks)).to(device)
 with torch.inference_mode():code_by=F.normalize(t,dim=1).detach().cpu().numpy()
 code=code_by.transpose(0,2,3,1).reshape(-1,768).astype(np.float32,copy=False)
 xx=np.sum(code*code,axis=1,keepdims=True,dtype=np.float32);cc=np.sum(c*c,axis=1,dtype=np.float32)[None,:]
 dist=np.maximum(0.,xx+cc-2.*(code@c.T)).astype(np.float32,copy=False);pred=np.argmin(dist,axis=1)
 saved=saved_all[r0:r1].reshape(-1);mis=np.flatnonzero(pred!=saved)
 if len(mis):
  chunk_details.append({'chunk_start_row':r0,'mismatch_count':int(len(mis)),'first_mismatch_row':r0+int(mis[0])//784,'patch':int(mis[0])%784,'pred':int(pred[mis[0]]),'saved':int(saved[mis[0]])})
  all_mis.extend((r0+int(i)//784,int(i)%784) for i in mis)
 del t,code_by,code,dist,pred,saved,mis
print(json.dumps({'device':device,'rows':len(x),'first_mismatch':chunk_details[0] if chunk_details else None,'mismatch_count':len(all_mis),'mismatch_chunks':chunk_details,'feature_sha256':sha(base.B/f'{CASE}.npy'),'map_sha256':sha(mapp),'centers_sha256':cm[(SNAP,K)]['centers_sha256'],'labels_opened':0,'test_features_opened':0,'mri_opened':0},indent=2))
