"""Native all-slice candidates; no label access; benchmark before full run."""
import time,importlib.util
from pathlib import Path
prefix=Path(__file__).with_name('part_a.py').read_text().split('allowed={')[0]
exec(compile(prefix,str(Path(__file__).with_name('part_a.py')),'exec'))
import torch
torch.set_num_threads(2)
import core
assert json.loads((A/'CORE_PARITY_SUMMARY.json').read_text())['matching_cases']==128
allowed={recs[c]['source_zip_member'] for c in dev};orig=zipfile.ZipFile.open
def zopen(self,name,*args,**kw):
 member=name.filename if isinstance(name,zipfile.ZipInfo) else name
 if str(self.filename).endswith('amos22.zip'):assert member in allowed
 return orig(self,name,*args,**kw)
zipfile.ZipFile.open=zopen
out=S/'b_candidates';out.mkdir(exist_ok=True);units={}
total_slices=sum(json.loads((Path.home()/'stego_scratch/round19/teachers'/c/'UNIT_SEAL.json').read_text())['slices'] for c in dev)
def save(p,b):
 gate('write '+str(p));tmp=p.with_suffix('.partial')
 with tmp.open('wb') as f:np.savez_compressed(f,bits=np.packbits(b,axis=-1))
 tmp.replace(p);return sha(p)
with zipfile.ZipFile(R/'external_data/amos22/amos22.zip') as zf:
 for c in sorted(dev):
  gate('arms '+c);d=out/c;d.mkdir(exist_ok=True);rp=d/'UNIT_SEAL.json'
  if rp.exists():
   u=json.loads(rp.read_text())
   for n,h in u['files'].items():assert sha(d/n)==h
   units[c]=sha(rp);continue
  start=time.monotonic();src=Path.home()/'stego_scratch/round19/teachers'/c;u=src/'UNIT_SEAL.json';assert sha(u)==man['round19']['units'][c];u=json.loads(u.read_text());p=src/'soft_scores.npy';assert sha(p)==u['files'][p.name];inputs[str(p)]=sha(p);soft=np.load(p,mmap_mode='r')
  blob=zf.read(recs[c]['source_zip_member']);assert hashlib.sha256(blob).hexdigest()==u['image_sha256'];images=to_canonical(np.asarray(nib.Nifti1Image.from_bytes(gzip.decompress(blob)).dataobj),recs[c]['rule']);boxes=u['geometry'];files={};null={}
  for oi,org in enumerate(['liver','spleen']):
   field=core.fields(soft,images,boxes,oi,0)
   b=core.finish(field,u['configuration']['configuration']['organs'][org]['threshold'])
   p=Path.home()/'stego_scratch/round20/cleanup'/c/(org+'_B1.npz');ur=p.parent/'UNIT_SEAL.json';assert sha(ur)==man['round20']['units'][c];assert sha(p)==json.loads(ur.read_text())['files'][p.name]
   with np.load(p) as ar:ref=np.unpackbits(ar['bits'],axis=-1)[...,:512].astype(bool)
   null[org]=int(np.count_nonzero(b!=ref));assert null[org]==0,('STOP shared path null mismatch',c,org)
   files['S0_'+org+'.npz']=save(d/('S0_'+org+'.npz'),b)
   mass,prior=core.evidence_and_prior(soft,images,boxes,oi)
   for t in core.TH:
    for arm,rule in [('S2','mass'),('S3','prior')]:
     gate(c+' '+arm+' '+org);name=f'{arm}_{t:.2f}_{org}.npz';files[name]=save(d/name,core.finish(field,t,rule,mass,prior))
   del mass,prior,field
   for sig in [1,2]:
    field=core.fields(soft,images,boxes,oi,sig)
    for t in core.TH:
     gate(c+' S1 '+org);name=f'S1_{sig}_{t:.2f}_{org}.npz';files[name]=save(d/name,core.finish(field,t))
    del field
  elapsed=time.monotonic()-start;receipt=dict(case=c,slices=len(images),files=files,seconds=elapsed,null_differing_voxels=null,labels_opened=0,core_sha256=sha(A/'core.py'),scope='all native slices')
  rp.write_text(json.dumps(receipt,indent=2)+'\n');units[c]=sha(rp);print('ARMS',len(units),c,elapsed,flush=True)
  if not (A/'PART_B_TIMING.json').exists():
   projection=elapsed/len(images)*total_slices;timing=dict(case=c,slices=len(images),seconds=elapsed,total_slices=total_slices,projected_hours=projection/3600,limit_hours=6)
   (A/'PART_B_TIMING.json').write_text(json.dumps(timing,indent=2)+'\n');print('PROJECTION',timing,flush=True)
   if projection>6*3600:raise SystemExit('STOP: projection exceeds six hours; approval required')
  (A/'B_INPUT_HASHES.json').write_text(json.dumps(inputs,indent=2)+'\n')
m=dict(units=units,core_sha256=sha(A/'core.py'),script_sha256=sha(Path(__file__)),labels_opened=0,scope='all native slices')
(A/'B_MANIFEST.json').write_text(json.dumps(m,indent=2)+'\n');(A/'B_MANIFEST.sha256').write_text(sha(A/'B_MANIFEST.json')+'\n');print('B_SEALED',flush=True)
