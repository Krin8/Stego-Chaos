"""Round20 image-only cleanup candidates, resumable per case."""
import os,sys,json,time,hashlib,shutil,datetime
from pathlib import Path
sys.dont_write_bytecode=True
import numpy as np
from scipy import ndimage as ndi
A=Path(__file__).resolve().parent;ROOT=A.parents[1];S=Path.home()/'stego_scratch/round20';SOURCE=Path.home()/'stego_scratch/round19/teachers'
S.mkdir(parents=True,exist_ok=True);OUT=S/'cleanup';OUT.mkdir(exist_ok=True)
def sha(p):
 p=Path(p)
 if p.stat().st_flags&0x40000000:raise RuntimeError('ONLINE_ONLY '+str(p))
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def gate(unit):
 free=shutil.disk_usage(S).free/2**30
 with (A/'FREE_SPACE.jsonl').open('a') as f:f.write(json.dumps(dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),unit=unit,free_GiB=free))+'\n')
 if free<15:raise RuntimeError('STOP free <15 GiB')
 return free
def guard(event,args):
 if event=='socket.connect':raise PermissionError('Network prohibited')
 if event=='open' and not isinstance(args[0],int):
  p=Path(os.fsdecode(args[0])).resolve();mode=args[1];flags=args[2]
  wr=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or (isinstance(flags,int) and flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC))
  if wr and not(p.is_relative_to(A) or p.is_relative_to(S)):raise PermissionError('Write outside round20')
  if not wr and any(x in str(p).lower() for x in ['/labelstr/','/labelsva/','scoring_masks','amos22.zip']):raise PermissionError('Labels forbidden')
sys.addaudithook(guard)
def dump(p,obj):
 gate(str(p));tmp=p.with_name(p.name+'.partial');tmp.write_text(json.dumps(obj,sort_keys=True,indent=2)+'\n');os.replace(tmp,p);return sha(p)
def largest(x):
 lab,n=ndi.label(x,structure=np.ones((3,3,3),bool))
 if not n:return np.zeros_like(x)
 sizes=np.bincount(lab.ravel());sizes[0]=0;return lab==sizes.argmax()
def save(p,a):
 gate(str(p));tmp=p.with_name(p.name+'.partial')
 with tmp.open('wb') as f:np.savez_compressed(f,bits=np.packbits(a,axis=-1),shape=np.array(a.shape))
 os.replace(tmp,p);return sha(p)
manifest=ROOT/'audit/round19/TEACHER_MANIFEST.json';assert sha(manifest)=='0133a13c210dc8e8c4834fd7cd196f23a78fc8f7f8df6d0ef2013cd61411ad58'
m=json.loads(manifest.read_text());dev=set((ROOT/'audit/round15/DEVELOPMENT.txt').read_text().split());assert set(m['units'])==dev
decl=sha(A/'DECLARED.md');assert decl==(A/'DECLARED.sha256').read_text().split()[0]
units={};start=time.monotonic()
# Conservative output provision: 8 GiB compressed, verified with observed bytes per slice after each case.
gate('capacity');assert shutil.disk_usage(S).free/2**30>=23,'Need provision 8 GiB + floor15'
for ix,c in enumerate(sorted(dev),1):
 gate(c);d=OUT/c;d.mkdir(exist_ok=True);receipt=d/'UNIT_SEAL.json'
 if receipt.exists():
  old=json.loads(receipt.read_text());assert old['script_sha256']==sha(Path(__file__)) and old['declaration_sha256']==decl
  for n,h in old['files'].items():assert sha(d/n)==h
  units[c]=sha(receipt);print('SKIP',c,flush=True);continue
 sp=SOURCE/c/'UNIT_SEAL.json';assert sha(sp)==m['units'][c];u=json.loads(sp.read_text())
 for n,h in u['files'].items():assert sha(sp.parent/n)==h
 with np.load(sp.parent/'teacher_masks.npz') as ar:pred=np.unpackbits(ar['bits'],axis=-1)[...,:512].astype(bool)
 soft=np.load(sp.parent/'soft_scores.npy',mmap_mode='r');files={};beg=time.monotonic()
 for oi,organ in enumerate(['liver','spleen']):
  gate(c+' '+organ);p=pred[oi];files[organ+'_B1.npz']=save(d/(organ+'_B1.npz'),largest(p))
  for kind in ['soft','area']:
   evidence=soft[...,oi].max((1,2)) if kind=='soft' else p.sum((1,2));maxe=float(evidence.max())
   for r in [.5,.6,.7,.8,.9]:
    gate(c+' '+organ+' '+kind+' '+str(r));q=largest(p&(evidence>=r*maxe)[:,None,None]) if maxe>0 else np.zeros_like(p)
    key=f'{organ}_B2_{kind}_{r:.1f}';files[key+'.npz']=save(d/(key+'.npz'),q)
    for radius in [0,1,2]:
     name=f'{organ}_B3_{kind}_{r:.1f}_{radius}.npz'
     if radius:
      z,y,x=np.mgrid[-radius:radius+1,-radius:radius+1,-radius:radius+1];ball=z*z+y*y+x*x<=radius*radius
      qq=ndi.binary_closing(np.pad(q,radius),structure=ball)[radius:-radius,radius:-radius,radius:-radius]
     else:qq=q
     files[name]=save(d/name,qq)
 units[c]=dump(receipt,dict(case=c,slices=pred.shape[1],files=files,input_receipt_sha256=m['units'][c],declaration_sha256=decl,script_sha256=sha(Path(__file__)),seconds=time.monotonic()-beg,label_opens=0))
 print('CLEANUP',ix,128,c,'seconds',round(time.monotonic()-beg,2),flush=True)
 elapsed=time.monotonic()-start
 if elapsed>6*3600:raise RuntimeError('STOP elapsed cleanup exceeds6h')
h=dump(A/'CLEANUP_MANIFEST.json',dict(units=units,labels_opened=0,TEST=0,MRI=0,declaration_sha256=decl,source_manifest_sha256=sha(manifest),script_sha256=sha(Path(__file__)),seconds=time.monotonic()-start))
(A/'CLEANUP_MANIFEST.sha256').write_text(h+'\n');print('SEALED',h,flush=True)
