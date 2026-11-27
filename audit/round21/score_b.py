import json,hashlib,zipfile,gzip,datetime,shutil,os
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
A=Path(__file__).resolve().parent;R=A.parents[1];S=Path.home()/'stego_scratch/round21';C=Path(os.environ.get('ROUND21_CANDIDATES',str(S/'b_candidates')));DEV=sorted((R/'audit/round15/DEVELOPMENT.txt').read_text().split());TH=[.5,.4,.3,.25,.2,.15,.1];ORGS=['liver','spleen'];IDS=[6,1]
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def to_canonical(a,rule):
 n=a.ndim-3;a=a.transpose(list(range(n))+[n+i for i in rule['perm']])
 for j,f in enumerate(rule['flip']):
  if f:a=np.flip(a,n+j)
 return np.ascontiguousarray(a)
rows={r['case_id']:r for r in json.loads((R/'audit/round13/HEADER_CENSUS.json').read_text())['records'] if r['case_id'] in DEV};FOLDS=json.loads((Path.home()/'stego_scratch/round16_v2/fold_membership.json').read_text())['folds']
def gt(c):
 r=rows[c];member=r['source_zip_member'].replace('/imagesTr/','/labelsTr/').replace('/imagesVa/','/labelsVa/')
 with zipfile.ZipFile(R/'external_data/amos22/amos22.zip') as q:blob=q.read(member)
 import nibabel as nib
 x=nib.Nifti1Image.from_bytes(gzip.decompress(blob));arr=to_canonical(np.asarray(x.dataobj),r['rule'])
 with (A/'LABEL_ACCESS.jsonl').open('a') as f:f.write(json.dumps({'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'case':c,'member':member,'purpose':'Round21 B scoring','scope':'all DEV slices','TEST':0,'MRI':0})+'\n')
 return arr
def met(p,g):
 tp=int(np.count_nonzero(p&g));fp=int(np.count_nonzero(p&~g));fn=int(np.count_nonzero(~p&g));return dict(tp=tp,fp=fp,fn=fn,iou=tp/(tp+fp+fn) if tp+fp+fn else 0.,dice=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.)
def up(p):
 return F.interpolate(torch.from_numpy(p.astype(np.float32))[:,None],size=(512,512),mode='nearest')[:,0].numpy().astype(bool)
def run():
 allrows=[];sels=[];gts={c:gt(c) for c in DEV};cache={}
 for c in DEV:
  cache[c]={};g=gts[c];z=np.load(C/(c+'.npz'))
  for arm in ['S0','S1_1','S1_2','S2_0','S3_0']:
   for org,oid in zip(ORGS,IDS):
    cache[c][arm,org]={}
    for t in TH:
     p=up(np.unpackbits(z[f'{arm}_{t:.2f}_{org}'],axis=-1).astype(bool));cache[c][arm,org][t]=met(p,g==oid)
 for fid in range(5):
  held=set(FOLDS[str(fid)]);train=sorted(set(DEV)-held)
  for arm in ['S0','S1_1','S1_2','S2_0','S3_0']:
   for oi,org in enumerate(ORGS):
    vals={}
    for t in TH:
     scores=[]
     for c in train:
      scores.append(cache[c][arm,org][t]['iou'])
     vals[t]=float(np.mean(scores))
    best=max(TH,key=lambda t:(vals[t],-abs(t-.3),t));sels.append(dict(fold=fid,arm=arm,organ=org,threshold=best,training_mean=vals[best],edge=best in [min(TH),max(TH)]))
    for c in sorted(held):
     m=cache[c][arm,org][best];allrows.append(dict(case=c,fold=fid,arm=arm,organ=org,threshold=best,**m))
 outtag='V2' if 'v2' in str(C) else ''
 (A/f'B_SELECTIONS{outtag}.json').write_text(json.dumps(sels,indent=2)+'\n');(A/f'B_PER_CASE{outtag}.json').write_text(json.dumps(allrows,indent=2)+'\n');print('SCORED',len(allrows))
if __name__=='__main__':run()
