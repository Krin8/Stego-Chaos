"""Image-only mandatory parity; stop at the first mismatch."""
import importlib.util,time
from pathlib import Path
prefix=(Path(__file__).with_name('part_a.py')).read_text().split('allowed={')[0]
exec(compile(prefix,str(Path(__file__).with_name('part_a.py')),'exec'))
import torch
torch.set_num_threads(2)
spec=importlib.util.spec_from_file_location('frozen_rendering',R/'audit/round19/rendering.py')
render=importlib.util.module_from_spec(spec);spec.loader.exec_module(render)
CT_WINDOW=(-150,250)
src=R/'src/chaos_preprocessing.py'
for node in ast.parse(src.read_text()).body:
 if isinstance(node,ast.FunctionDef) and node.name=='normalize_pixels':exec(compile(ast.Module(body=[node],type_ignores=[]),str(src),'exec'))
allowed={recs[c]['source_zip_member'] for c in dev};orig=zipfile.ZipFile.open
def zopen(self,name,*args,**kw):
 member=name.filename if isinstance(name,zipfile.ZipInfo) else name
 if str(self.filename).endswith('amos22.zip'):assert member in allowed,'Forbidden archive member '+str(member)
 return orig(self,name,*args,**kw)
zipfile.ZipFile.open=zopen
out=A/'parity_cases';out.mkdir(exist_ok=True)
inputs[str(src)]=sha(src)
for p in [R/'audit/round19/rendering.py',R/'audit/round9/v31.py',R/'audit/final_pipeline_n3/segment_ct.py',R/'audit/round16/stageA_support/stageA_run.py']:inputs[str(p)]=sha(p)
def pipeline(soft,images,boxes,thresholds,sigma_z=0,component_rule='size'):
 assert component_rule=='size'
 if sigma_z:soft=ndi.gaussian_filter1d(soft,sigma_z,axis=0,mode='reflect',truncate=4)
 masks=np.zeros((2,len(images),512,512),bool)
 for zi,hu in enumerate(images):
  im=np.rint(normalize_pixels(hu,'CT',1,0,(-150,250))*65535).astype(np.uint16).astype(np.float32)/65535.
  for oi,org in enumerate(['liver','spleen']):masks[oi,zi]=render.post_guided(render.field(soft[zi,...,oi],im,boxes[zi],'whole',True),thresholds[org]['threshold'])
 return np.stack([render.largest(m,np.ones((3,3,3),bool)) for m in masks])
with zipfile.ZipFile(R/'external_data/amos22/amos22.zip') as z:
 for c in sorted(dev):
  gate('parity '+c);op=out/(c+'.json')
  if op.exists():
   assert json.loads(op.read_text())['match'];continue
  start=time.monotonic();dirs={rnd:Path.home()/'stego_scratch'/rnd/folder/c for rnd,folder in [('round19','teachers'),('round20','cleanup')]};receipts={}
  for rnd,d in dirs.items():
   u=d/'UNIT_SEAL.json';assert sha(u)==man[rnd]['units'][c];receipts[rnd]=json.loads(u.read_text());inputs[str(u)]=sha(u)
  u=receipts['round19'];p=dirs['round19']/'soft_scores.npy';assert sha(p)==u['files'][p.name];inputs[str(p)]=sha(p);soft=np.load(p,mmap_mode='r')
  blob=z.read(recs[c]['source_zip_member']);assert hashlib.sha256(blob).hexdigest()==u['image_sha256']
  images=to_canonical(np.asarray(nib.Nifti1Image.from_bytes(gzip.decompress(blob)).dataobj),recs[c]['rule'])
  masks=pipeline(soft,images,u['geometry'],u['configuration']['configuration']['organs']);diff={}
  for oi,org in enumerate(['liver','spleen']):
   p=dirs['round20']/(org+'_B1.npz');assert sha(p)==receipts['round20']['files'][p.name];inputs[str(p)]=sha(p)
   with np.load(p) as ar:ref=np.unpackbits(ar['bits'],axis=-1)[...,:512].astype(bool)
   ix=np.argwhere(masks[oi]!=ref);diff[org]=dict(differing_voxels=len(ix),first_difference=ix[0].tolist() if len(ix) else None)
  result=dict(case=c,match=all(v['differing_voxels']==0 for v in diff.values()),organs=diff,seconds=time.monotonic()-start,label_opens=0)
  op.write_text(json.dumps(result,indent=2)+'\n');(A/'PARITY_INPUT_HASHES.json').write_text(json.dumps(inputs,indent=2)+'\n');print('PARITY',c,result,flush=True)
  if not result['match']:
   (A/'PARITY_STOP.json').write_text(json.dumps(result,indent=2)+'\n');raise SystemExit('STOP: mandatory null parity failed; no arms permitted')
(A/'PARITY_SUMMARY.json').write_text(json.dumps(dict(matching_cases=128,total_cases=128,label_opens=0))+'\n')
