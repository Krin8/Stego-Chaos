"""Image-only diagnosis of the first Round 24 soft/hard argmin discrepancy."""
from pathlib import Path
import hashlib,json
import numpy as np
import torch
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parents[2]
import sys
sys.path.insert(0,str(ROOT))
from audit.round24 import train as base
from audit.round24 import cluster_map_readout as maps

CASE='amos_0206';ROW0=8;ROW1=12;FOLD=0;ARM='W';SNAP=0;K=32
SCR=Path.home()/'stego_scratch/round24';AUD=ROOT/'audit/round24'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha(AUD/'DECLARED_ADDENDUM_5.md')=='29eba6f796b448c6cbf22510d3b4685e9fcd182fd6963c0f8fc61194a6498059'
meta,x=base.load_case(ARM,CASE)
t=torch.from_numpy(np.asarray(x[ROW0:ROW1],dtype=np.float32).reshape(ROW1-ROW0,28,28,768).transpose(0,3,1,2).copy())
code=F.normalize(t,dim=1).detach().cpu().numpy().transpose(0,2,3,1).reshape(-1,768).astype(np.float32,copy=False)
centerp=SCR/f'candidate_fits/fold_{FOLD}/{ARM}/batch{SNAP:04d}/K{K}_centers.npy'
centers=np.load(centerp,allow_pickle=False)
mapp=SCR/f'candidate_cluster_maps/fold_{FOLD}/{ARM}/{CASE}/batch{SNAP:04d}_K{K}.npy'
saved=np.load(mapp,allow_pickle=False)[ROW0:ROW1].reshape(-1)
assigned=maps.kmeans_assign(code,centers)
xx=np.sum(code*code,axis=1,keepdims=True)
cc=np.sum(centers*centers,axis=1)[None,:]
dist_frozen=np.maximum(0.0,xx+cc-2.0*(code@centers.T))
assigned_frozen=np.argmin(dist_frozen,axis=1)
xx32=np.sum(code*code,axis=1,keepdims=True,dtype=np.float32)
cc32=np.sum(centers*centers,axis=1,dtype=np.float32)[None,:]
dist_local=np.maximum(0.,xx32+cc32-2.*(code@centers.T)).astype(np.float32,copy=False)
assigned_local=np.argmin(dist_local,axis=1)
mis=np.flatnonzero(assigned!=saved)
if not len(mis):
 print(json.dumps({'frozen_function_matches_saved':True,'local_formula_matches_saved':bool(np.array_equal(assigned_local,saved)),'mismatch_count':0,'feature_sha256':sha((base.B/ f'{CASE}.npy')),'centers_sha256':sha(centerp),'map_sha256':sha(mapp),'labels_opened':0},indent=2));raise SystemExit(0)
i=int(mis[0]);d=dist_frozen[i];order=np.argsort(d,kind='stable')[:4]
row={'case':CASE,'feature_row':ROW0+i//784,'patch_flat_index':i%784,'patch_yx':[(i%784)//28,i%28],
 'frozen_kmeans_assign_matches_saved':bool(np.array_equal(assigned,saved)),
 'frozen_distance_argmin_matches_saved':bool(np.array_equal(assigned_frozen,saved)),
 'local_formula_matches_saved':bool(np.array_equal(assigned_local,saved)),
 'frozen_vs_local_mismatch_count':int(np.count_nonzero(assigned_frozen!=assigned_local)),
 'saved_cluster':int(saved[i]),'frozen_cluster':int(assigned_frozen[i]),'local_cluster':int(assigned_local[i]),
 'nearest_distances':[(int(j),float(d[j])) for j in order],
 'top_margin':float(d[order[1]]-d[order[0]]),
 'feature_sha256':sha(base.B/f'{CASE}.npy'),'centers_sha256':sha(centerp),'map_sha256':sha(mapp),
 'labels_opened':0,'test_features_opened':0,'mri_opened':0}
print(json.dumps(row,indent=2))
