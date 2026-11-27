import os,sys,json,hashlib,datetime,shutil,zipfile,gzip,ast
from pathlib import Path
sys.dont_write_bytecode=True
import numpy as np,nibabel as nib
from scipy import ndimage as ndi
A=Path(__file__).resolve().parent;R=A.parents[1];S=Path.home()/'stego_scratch/round22';S.mkdir(exist_ok=True)
def sha(p):
 p=Path(p);assert not p.stat().st_flags&0x40000000,'ONLINE_ONLY '+str(p);h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def gate(u):
 free=shutil.disk_usage(S).free/2**30
 with (A/'FREE_SPACE.jsonl').open('a') as f:f.write(json.dumps(dict(unit=u,free_GiB=free,utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))+'\n')
 assert free>=15,'STOP below15GiB'
def guard(ev,args):
 if ev=='socket.connect':raise PermissionError('No network')
 if ev=='open' and not isinstance(args[0],int):
  p=Path(os.fsdecode(args[0])).resolve();mode=args[1];fl=args[2];write=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or isinstance(fl,int) and fl&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC)
  if write and not(p.is_relative_to(A) or p.is_relative_to(S)):raise PermissionError(str(p))
  if not write and p.exists() and p.stat().st_flags&0x40000000:raise PermissionError('ONLINE_ONLY '+str(p))
sys.addaudithook(guard)
assert sha(A/'DECLARED.md')==(A/'DECLARED.sha256').read_text().split()[0]
dev=set((R/'audit/round15/DEVELOPMENT.txt').read_text().split());test=set((R/'audit/round15/TEST.txt').read_text().split());assert not dev&test
recs={r['case_id']:r for r in json.loads((R/'audit/round13/HEADER_CENSUS.json').read_text())['records'] if r['case_id'] in dev}
inputs={};man={}
for rnd,name,h in [('round19','TEACHER_MANIFEST.json','0133a13c210dc8e8c4834fd7cd196f23a78fc8f7f8df6d0ef2013cd61411ad58'),('round20','CLEANUP_MANIFEST.json','974d274a42d3b2e69039ac72d6c76131101ac9a48af91d893d2f9f7ba250ef72')]:
 p=R/'audit'/rnd/name;assert sha(p)==h;inputs[str(p)]=h;man[rnd]=json.loads(p.read_text())
src=R/'audit/round13/geometry.py';inputs[str(src)]=sha(src)
for node in ast.parse(src.read_text()).body:
 if isinstance(node,ast.FunctionDef) and node.name=='to_canonical':exec(compile(ast.Module(body=[node],type_ignores=[]),str(src),'exec'))
allowed={recs[c]['source_zip_member'] for c in dev};allowed|={p.replace('/imagesTr/','/labelsTr/').replace('/imagesVa/','/labelsVa/') for p in allowed};orig=zipfile.ZipFile.open
def zopen(self,name,*args,**kw):
 member=name.filename if isinstance(name,zipfile.ZipInfo) else name
 if str(self.filename).endswith('amos22.zip'):assert member in allowed
 return orig(self,name,*args,**kw)
zipfile.ZipFile.open=zopen
def histogram(a):
 v,n=np.unique(a,return_counts=True);return [v.astype(float).tolist(),n.tolist()]
out=A/'part_a_cases';out.mkdir(exist_ok=True)
with zipfile.ZipFile(R/'external_data/amos22/amos22.zip') as z:
 for i,c in enumerate(sorted(dev)):
  gate(c);p=out/(c+'.json')
  if p.exists():continue
  pred=[];b1=[]
  for rnd,folder in [('round19','teachers'),('round20','cleanup')]:
   d=Path.home()/'stego_scratch'/rnd/folder/c;u=d/'UNIT_SEAL.json';assert sha(u)==man[rnd]['units'][c];receipt=json.loads(u.read_text());inputs[str(u)]=sha(u)
   names=['teacher_masks.npz'] if rnd=='round19' else ['liver_B1.npz','spleen_B1.npz']
   for n in names:
    q=d/n;assert sha(q)==receipt['files'][n];inputs[str(q)]=sha(q)
    with np.load(q) as ar:v=np.unpackbits(ar['bits'],axis=-1)[...,:512].astype(bool)
    if rnd=='round19':pred=v
    else:b1.append(v)
  r=recs[c];im=r['source_zip_member'];lm=im.replace('/imagesTr/','/labelsTr/').replace('/imagesVa/','/labelsVa/')
  with (A/'LABEL_ACCESS.jsonl').open('a') as f:f.write(json.dumps(dict(case=c,member=lm,purpose='PartA all-slice DEV diagnostics only',TEST=0,MRI=0,utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))+'\n')
  blobs=[z.read(im),z.read(lm)];image,label=[to_canonical(np.asarray(nib.Nifti1Image.from_bytes(gzip.decompress(b)).dataobj),r['rule']) for b in blobs];spacing=np.linalg.norm(np.asarray(r['rule']['canonical_affine_lps'])[:3,:3],axis=0);result=dict(case=c,scope='all native slices',image_sha256=hashlib.sha256(blobs[0]).hexdigest(),label_sha256=hashlib.sha256(blobs[1]).hexdigest(),organs={})
  for oi,(org,oid) in enumerate([('liver',6),('spleen',1)]):
   g=label==oid;p0=b1[oi];fp=p0&~g;tp=p0&g;cl,n=ndi.label(pred[oi],np.ones((3,3,3),bool));sz=np.bincount(cl.ravel(),minlength=n+1);inter=np.bincount(cl[g].ravel(),minlength=n+1);union=sz+g.sum()-inter;ious=np.divide(inter,union,out=np.zeros(len(sz)),where=union>0);ious[0]=0;best=int(np.argmax(ious)) if n else 0;ref=float(tp.sum()/(g.sum()+fp.sum())) if g.sum()+fp.sum() else 0.
   gv=np.argwhere(g);fv=np.argwhere(fp);bins=None
   if len(gv):
    lo,hi=gv.min(0),gv.max(0);dist=np.linalg.norm(np.maximum(np.maximum(lo-fv,fv-hi),0)*spacing,axis=1);bins=dict(inside=int((dist==0).sum()),outside_le10=int(((dist>0)&(dist<=10)).sum()),gt10_le30=int(((dist>10)&(dist<=30)).sum()),gt30=int((dist>30).sum()))
   result['organs'][org]=dict(TP_HU=histogram(image[tp]),FP_HU=histogram(image[fp]),B1_iou=ref,oracle_iou=float(ious[best]),component_count=n,best_component=best,B1_nonbest=bool(ious[best]>ref+1e-12),FP_bbox=bins,GT_absent=not bool(g.any()),FP=int(fp.sum()))
  p.write_text(json.dumps(result)+'\n');print('PART_A',i+1,c,flush=True)
(A/'PART_A_INPUT_HASHES.json').write_text(json.dumps(inputs,indent=2)+'\n');print('PART_A_CASES_COMPLETE',flush=True)
