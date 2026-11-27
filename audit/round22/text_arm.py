"""Declared tissue vocabulary; frozen ensemble, projection and F1."""
from text_runtime import *
import core
assert sha(AUDIT/'PROMPTS.json')=='b48588d38b39d6339aea65810936907fec25f3a006871652b84540da4b9c8009'
assert (AUDIT/'B_PER_CASE.json').exists(), 'Step order: Part B first'
CACHE=Path.home()/'stego_scratch/round18/v12_features';CM=json.loads((CACHE/'MANIFEST.json').read_text())
prior_inputs=json.loads((ROOT/'audit/round21/INPUT_VERIFICATION.json').read_text())['inputs']
r19p=ROOT/'audit/round19/TEACHER_MANIFEST.json';r20p=ROOT/'audit/round20/CLEANUP_MANIFEST.json'
assert sha(r19p)=='0133a13c210dc8e8c4834fd7cd196f23a78fc8f7f8df6d0ef2013cd61411ad58'
assert sha(r20p)=='974d274a42d3b2e69039ac72d6c76131101ac9a48af91d893d2f9f7ba250ef72'
r19=json.loads(r19p.read_text());r20=json.loads(r20p.read_text());input_hashes={str(r19p):sha(r19p),str(r20p):sha(r20p),str(CACHE/'MANIFEST.json'):sha(CACHE/'MANIFEST.json')}
OUT=SCR/'c_candidates';OUT.mkdir(exist_ok=True)
SC=[.25,.35,.5];model=make_model();model.text('CT');units={};times=[];count=0
total_slices=sum((json.loads((Path.home()/'stego_scratch/round19/teachers'/c/'UNIT_SEAL.json').read_text())['slices']+2)//3 for c in dev)
def save(p,b):
 gate('write '+str(p));tmp=p.with_suffix('.partial')
 with tmp.open('wb') as f:np.savez_compressed(f,bits=np.packbits(b,axis=-1))
 tmp.replace(p);return sha(p)
with zipfile.ZipFile(ROOT/'external_data/amos22/amos22.zip') as zf:
 for r in rows:
  c=r['case_id'];gate(c);d=OUT/c;d.mkdir(exist_ok=True);rp=d/'UNIT_SEAL.json'
  if rp.exists():
   u=json.loads(rp.read_text())
   for n,h in u['files'].items():assert sha(d/n)==h
   units[c]=sha(rp);continue
  p=CACHE/'whole'/(c+'.npy');assert sha(p)==CM['files']['whole/'+c+'.npy']==prior_inputs[str(p)];input_hashes[str(p)]=sha(p);base=np.load(p,mmap_mode='r')
  v,ih=load_archive_vol(zf,r);up=Path.home()/'stego_scratch/round19/teachers'/c/'UNIT_SEAL.json';assert sha(up)==r19['units'][c];u=json.loads(up.read_text());input_hashes[str(up)]=sha(up);assert ih==u['image_sha256'];indices=list(range(0,len(v),3));images=v[::3];boxes=u['geometry'][::3];assert len(base)==len(images)
  probs=np.empty((3,len(images),56,56,2),np.float32);start=time.monotonic()
  for zi,(hu,box) in enumerate(zip(images,boxes)):
   gate(c+' V12 '+str(zi));t0=time.monotonic();im=core.window(hu);inp=image_tensor(crop_image(im,box),448)[None];pad=F.pad(inp,(0,8,0,8),mode='reflect')
   for dy,dx in [(0,0),(0,8),(8,0),(8,8)]:
    f=np.array(base[zi:zi+1],copy=True) if dy==dx==0 else model.extract(pad[:,:,dy:dy+448,dx:dx+448])
    for si,sc in enumerate(SC):probs[si,zi,dy//8::2,dx//8::2]=model.probability(f,'CT',scale_factor=sc)[0,:,:2].reshape(28,28,2)
   times.append(time.monotonic()-t0);count+=1
   if count==20:
    projected=sum(times)/20*total_slices/3600;timing=dict(timed_slices=20,seconds=sum(times),sampled_slices=total_slices,projected_extraction_hours=projected,limit_hours=6,cached_unshifted_tokens=True,missing_three_shift_caches=True)
    write_json(AUDIT/'PART_C_TIMING.json',timing);print('C_EXTRACTION_PROJECTION',timing,flush=True)
    if projected>6:
     np.save(d/'partial_probabilities_20_slices.npy',probs[:,:zi+1],allow_pickle=False)
     write_json(d/'PARTIAL.json',dict(incomplete=True,excluded_from_seal=True,completed_slices=zi+1))
     raise SystemExit('STOP: extraction projection exceeds six hours; approval required')
  files={}
  for oi,org in enumerate(['liver','spleen']):
   p=Path.home()/'stego_scratch/round20/cleanup'/c/(org+'_B1.npz');assert sha(p.parent/'UNIT_SEAL.json')==r20['units'][c];receipt=json.loads((p.parent/'UNIT_SEAL.json').read_text());assert sha(p)==receipt['files'][p.name];input_hashes[str(p)]=sha(p)
   with np.load(p) as ar:b=np.unpackbits(ar['bits'],axis=-1)[...,:512].astype(bool)[::3]
   name='S0_'+org+'.npz';files[name]=save(d/name,b)
   for si,sc in enumerate(SC):
    field=core.fields(probs[si],images,boxes,oi)
    for t in core.TH:
     name=f'C_{sc:.2f}_{t:.2f}_{org}.npz';files[name]=save(d/name,core.finish(field,t))
  receipt=dict(case=c,files=files,scope='every third native slice; sampled-volume 26-connectivity',z_indices=indices,image_sha256=ih,seconds=time.monotonic()-start,labels_opened=0)
  units[c]=write_json(rp,receipt);write_json(AUDIT/'C_INPUT_HASHES.json',input_hashes);write_json(AUDIT/'C_RUNTIME_ACCESS.json',audit_receipt());print('C_CANDIDATES',len(units),c,flush=True)
write_json(AUDIT/'C_MANIFEST.json',dict(units=units,script_sha256=sha(Path(__file__)),core_sha256=sha(AUDIT/'core.py'),runtime_sha256=sha(AUDIT/'text_runtime.py'),labels_opened=0,scope='every third native slice'))
(AUDIT/'C_MANIFEST.sha256').write_text(sha(AUDIT/'C_MANIFEST.json')+'\n');print('C_SEALED',flush=True)
