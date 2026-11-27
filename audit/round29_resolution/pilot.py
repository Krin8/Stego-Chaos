from shared import *
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits
from types import SimpleNamespace
from audit.round19 import rendering
def imported(path,name,env,channels=False):
 node=next(n for n in ast.walk(ast.parse(path.read_text())) if isinstance(n,ast.FunctionDef) and n.name==name)
 if channels:
  for n in ast.walk(node):
   if isinstance(n,ast.Constant) and n.value==15:n.value=768
 exec(compile(ast.Module([node],[]),str(path),'exec'),env);return env[name]
env=dict(np=np,torch=torch,F=F)
source=root/'audit/round9/v31.py';shift=imported(source,'shifted',env,True)
def pack(p,**arrays):
 temp=p.with_suffix('.partial')
 with temp.open('wb') as f:np.savez_compressed(f,**arrays)
 os.replace(temp,p)
def body_masks(c,ar):
 p=scratch/(c+'_body.npz')
 if p.exists():return
 gate('body '+c);assert c in sel.DEV and c not in sel.TEST;meta=read(cache/(c+'.json'));m=sel.IMAGE_MEMBER[c];b=ar.read(m);assert hashlib.sha256(b).hexdigest()==meta['image_member_sha256']
 with (out/'IMAGE_OPENS.jsonl').open('a') as fp:print(json.dumps(dict(case=c,member=m,purpose='sample eligibility')),file=fp)
 v=base.to_canonical(sel.nib.Nifti1Image.from_bytes(sel.gzip.decompress(b)).get_fdata(dtype=np.float32),sel.HEADER[c]['rule'])
 yy,xx=np.ogrid[-5:6,-5:6];eligible={a:[] for a in ['A1','A2']}
 for idx,(z,(y,x,s)) in enumerate(zip(meta['z_indices'],meta['boxes'])):
  body=ndi.binary_fill_holes(rendering.largest(ndi.binary_opening(v[z]>-500,structure=yy*yy+xx*xx<=25),np.ones((3,3),int)))
  for a,g in [('A1',56),('A2',42)]:
   coord=(np.arange(g)+(1 if a=='A1' else .5))*s/g
   iy=np.floor(y+coord).astype(int);ix=np.floor(x+coord).astype(int)
   eligible[a].append(body[iy.clip(0,511)[:,None],ix.clip(0,511)] & ((iy>=0)&(iy<512))[:,None] & ((ix>=0)&(ix<512)))
 pack(p,**{a:np.stack(v) for a,v in eligible.items()})
def extract(c,a,tr):
 meta=read(cache/(c+'.json'));windows=np.load(base.IMAGE_CACHE/(c+'.npy'),mmap_mode='r')
 g={'A1':56,'A2':42}[a];p=scratch/'case_shard.npy'
 shard=np.lib.format.open_memmap(p,mode='w+',shape=(len(windows),g*g,768),dtype=np.float16)
 def embed(x):return token(tr,x).permute(0,2,3,1).contiguous().half().cpu().numpy()
 adapter=SimpleNamespace(extract=embed,probability=lambda f,_:f)
 for i,window in enumerate(windows):
  gate(a+' '+c+' '+str(i));im=window.astype(np.float32)/65535.;crop=base.crop(im,meta['boxes'][i])
  if a=='A1':
   x=base.img_tensor(crop)[None].to('mps');val=shift(adapter,x,embed(x),None)
  else:
   x=TF.normalize(TF.resize(torch.from_numpy(crop)[None].repeat(3,1,1),[672,672],interpolation=InterpolationMode.BILINEAR,antialias=True),(.48145466,.4578275,.40821073),(.26862954,.26130258,.27577711));val=embed(x[None].to('mps'))
  shard[i]=val.reshape(-1,768)
 shard.flush();return shard
def run(a,tr):
 dest=scratch/a;dest.mkdir(exist_ok=True);g=56 if a=='A1' else 42
 if a!='A0':
  ids={};offsets={};samples={}
  reuse=(out/(a+'_FEATURE_HASHES.json')).exists() and all((dest/f'sample{f}.npy').exists() for f in range(5))
  for f in range(5):
   gate('sample '+a+str(f));parts=[];off=0
   for c in cases:
    if fold[c]==f:continue
    with np.load(scratch/(c+'_body.npz')) as z:b=z[a].ravel()
    parts.append(np.flatnonzero(b)+off);offsets[f,c]=(off,len(b));off+=len(b)
   ids[f]=np.sort(np.random.default_rng(20261111+1000*f).choice(np.concatenate(parts),1000000,replace=False));np.save(dest/f'ids{f}.npy',ids[f])
   samples[f]=np.lib.format.open_memmap(dest/f'sample{f}.npy',mode='r+' if reuse else 'w+',dtype=np.float16,shape=(1000000,768))
  hashes=read(out/(a+'_FEATURE_HASHES.json')) if reuse else {}
  for c in ([] if reuse else cases):
   t=extract(c,a,tr);hashes[c]=sha(scratch/'case_shard.npy')
   for f in range(5):
    if fold[c]==f:continue
    off,n=offsets[f,c];lo,hi=np.searchsorted(ids[f],[off,off+n]);samples[f][lo:hi]=t.reshape(-1,768)[ids[f][lo:hi]-off]
   del t
  save(a+'_FEATURE_HASHES.json',hashes)
  for f,t in samples.items():
   t.flush();seed=20261111+1000*f
   q=np.empty(t.shape,np.float32)
   for i in range(0,len(q),4096):q[i:i+4096]=F.normalize(torch.from_numpy(t[i:i+4096].astype(np.float32)).T.contiguous()[None],dim=1)[0].T.numpy()
   for k in ks:
    gate(f'fit {a} fold {f} K{k}')
    with threadpool_limits(limits=2):fit=KMeans(n_clusters=k,n_init=3,max_iter=100,tol=1e-4,algorithm='lloyd',init='k-means++',random_state=seed,copy_x=False).fit(q.copy())
    np.save(dest/f'ctr{f}_{k}.npy',fit.cluster_centers_)
   del q
  samples.clear()
  for f in range(5):(dest/f'sample{f}.npy').unlink()
 ctr={(f,k):(centers(f,k) if a=='A0' else np.load(dest/f'ctr{f}_{k}.npy')) for f in range(5) for k in ks}
 manifest={}
 for c in cases:
  gate('maps '+a+' '+c);t=np.load(cache/(c+'.npy'),mmap_mode='r') if a=='A0' else extract(c,a,tr)
  if a!='A0':check(scratch/'case_shard.npy',hashes[c])
  maps_for_case={f'{f}_{k}':np.empty(t.shape[:2],np.uint8) for f,k in ctr}
  for i in range(0,len(t),8):
   flat=gridcode(t[i:i+8])
   for (f,k),cent in ctr.items():maps_for_case[f'{f}_{k}'][i:i+8]=maps.kmeans_assign(flat,cent).reshape(-1,t.shape[1])
  p=dest/(c+'.npz');pack(p,**maps_for_case);manifest[c]=sha(p)
 save(a+'_MAP_SEAL.json',manifest)
if __name__=='__main__':
 parity=read(out/'PARITY.json');assert len(parity)==20 and all(r['hard_id_differences']==r['feature_word_differences']==0 for r in parity)
 gate('start production');tr=model().to('mps')
 with zipfile.ZipFile(sel.ARCH) as ar:
  for c in cases:body_masks(c,ar)
 with torch.inference_mode():
  for a in ('A0','A1','A2'):
   if not (out/(a+'_MAP_SEAL.json')).exists():run(a,tr)
