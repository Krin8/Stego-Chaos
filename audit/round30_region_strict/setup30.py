from pathlib import Path
import json,shutil,hashlib,time,sys,os
out=Path(__file__).resolve().parent;root=out.parents[1];home=Path.home()/'stego_scratch';scratch=home/'round30'
sys.path[:0]=[str(root),str(root/'audit/round24/stageb_v3')]
from infer_heldout import base,maps,sel,checked
import numpy as np,torch
from torch.nn import functional as F
ks=(32,48,64,96);cases=sorted(sel.DEV);fold={c:int(f) for f,cs in sel.FOLDS.items() for c in cs}
def read(p):return json.loads(p.read_text())
def sha(p):
 if p.stat().st_flags&0x40000000:raise RuntimeError('online-only '+str(p))
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def check(p,h):assert sha(p)==h,p
def gate(unit):
 free=shutil.disk_usage(scratch).free/2**30
 with (out/'SPACE.jsonl').open('a') as fp:print(json.dumps([time.time(),free,unit]),file=fp)
 if free<15 or time.time()-(out/'DECLARED.md').stat().st_mtime>=43200:raise RuntimeError('resource stop '+unit)
def save(n,obj):
 p=out/n;t=p.with_suffix('.tmp');t.write_text(json.dumps(obj,indent=2));t.replace(p)
for n in ('DECLARED','CALIBRATION_ADDENDUM'):check(out/(n+'.md'),(out/(n+'.sha256')).read_text().split()[0])
def centre(a,k,f,new=False):
 d=(scratch/'fits' if new else (home/'round26/fits' if k>=64 else maps.FIT_ROOT))/f'fold_{f}'/a/'batch0000'
 p=d/f'K{k}_centers.npy';check(p,read(d/f'K{k}_fit.json')['centers_sha256']);return np.load(p)
def mapped(t,cs):
 result={j:[] for j in cs}
 for i in range(0,len(t),8):
  z=torch.from_numpy(np.stack([np.asarray(row,np.float32).reshape(28,28,768).transpose(2,0,1).copy() for row in t[i:i+8]]))
  flat=F.normalize(z,dim=1).permute(0,2,3,1).contiguous().numpy().reshape(-1,768)
  for j,v in cs.items():result[j].append(maps.kmeans_assign(flat,v).reshape(-1,28,28))
 return {j:np.concatenate(v) for j,v in result.items()}
def setup():
 gate('metadata split');groups=read(root/'audit/round15/SPLIT_MANIFEST.json')['groups'];cal=[]
 for f in range(5):
  cs={c for c in cases if fold[c]==f};gs=[sorted(r['case_id'] for r in group) for group in groups.values() if group[0]['case_id'] in cs];assert {c for g in gs for c in g}==cs
  gs.sort(key=lambda g:hashlib.sha256(('20261112|'+','.join(g)).encode()).digest());prefix=[sum(gs[:j],[]) for j in range(1,len(gs))];cal+=min(prefix,key=lambda g:(abs(len(g)-len(cs)/5),len(g)))
 save('SPLIT.json',dict(cal=sorted(cal),evaluation=sorted(set(cases)-set(cal)),fold=fold))
 r17=root/'audit/round17';check(r17/'MANIFEST.json',(r17/'MANIFEST.sha256').read_text().split()[0]);mp=r17/'ROI_EXTRACTION_MANIFEST.json';check(mp,read(r17/'MANIFEST.json')['files'][mp.name])
 for c in cases:
  gate('verify ROI '+c);p=base.R/(c+'.json');check(p,read(mp)['receipts'][p.name])
  for n,h in read(p)['hashes'].items():check(base.R/n,h)
 seal=checked(root/'audit/round26/PREDICTION_SEAL_W.json');trip=sorted((f,c,k) for c,f in fold.items() for k in ks);sample=[trip[i] for i in np.random.default_rng(20261112).choice(len(trip),20,replace=False)];save('PARITY_SAMPLE.json',sample);evidence=[]
 for f,c,k in sample:
  gate('W parity '+c);_,t=base.load_case('W',c);pred=mapped(t,{k:centre('W',k,f)})[k];d=home/'round26/predictions/W'/c;rc=d/'receipt.json';check(rc,seal[c]);p=d/f'K{k}.npz';check(p,read(rc)['files'][str(p)])
  with np.load(p) as z:gold=z['cluster_ids'][::3].reshape(pred.shape)
  misses=int(np.count_nonzero(gold!=pred));evidence.append(dict(f=f,c=c,k=k,patches=pred.size,misses=misses));save('W_PARITY.json',evidence);assert misses==0
 from audit.round24 import candidate_fit as fit
 fit.SNAPS=(0,);fit.SCR_OUT=scratch/'fits';fit.AUD_OUT=out/'fit_indexes';fit.AUD_OUT.mkdir(exist_ok=True);fit.gate=gate;fit.base.gate=gate;fit.base.ensure_windowed=lambda c,meta:np.load(fit.base.IMAGE_CACHE/(c+'.npy'),mmap_mode='r')
 parity=[]
 for f in range(5):
  gate('R K48 fit');fit.KS=(48,);fit.fit_unit('R',f);x=centre('R',48,f,True);y=centre('R',48,f)
  misses=int(np.count_nonzero(x.view(np.uint32)!=y.view(np.uint32)));parity.append(dict(fold=f,differences=misses,words=x.size));save('R_PARITY.json',parity);assert not misses
 for f in range(5):
  gate('W K64/96 fits');fit.KS=(64,96);fit.fit_unit('W',f)
 ctr={(a,f,k):centre(a,k,f,a=='W' and k>=64) for a in ('W','R') for f in range(5) for k in ks};receipts={}
 for c in cases:
  gate('maps '+c);arr={}
  for a in ('W','R'):
   _,t=base.load_case(a,c);arr.update(mapped(t,{f'{a}_{f}_{k}':ctr[a,f,k] for f in range(5) for k in ks}))
  p=scratch/(c+'.npz');np.savez_compressed(p,**arr);receipts[c]=sha(p)
 save('MAP_SEAL.json',receipts)
if __name__=='__main__':setup()
