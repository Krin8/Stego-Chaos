from common import *
import numpy as np,torch,zipfile
from torch.nn import functional as F
from threadpoolctl import threadpool_limits
from sklearn.cluster import KMeans
from infer_heldout import sel,base,maps,checked
from src2.modules import StegoHead
from audit.round24 import candidate_fit as fit
torch.set_num_threads(2);torch.set_grad_enabled(False)
def extractor():
 cfg=read(root/'src_eagle/configs/ct_seed0_full.json');cfg['_root']=str(root);cfg['paths']['backbone_folder']=str(scratch.parent/'round16/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224')
 assert torch.backends.mps.is_available()
 return base.KeyExtractor(cfg,'mps')
def capture(ext):
 taps={};tr=ext.model.visual.trunk
 def block(i):
  def hook(mod,inp,y):taps[i]=y
  return hook
 def value(mod,inp,y):taps['V12raw']=y.chunk(3,dim=-1)[2]
 hh=[tr.blocks[10].register_forward_hook(block('B11')),tr.blocks[11].register_forward_hook(block('B12')),tr.blocks[11].attn.qkv.register_forward_hook(value)]
 def forward(t):
  ext.captured.clear();taps.clear();tr.forward_features(t);taps['V12']=tr.blocks[11].attn.proj(taps['V12raw'])
  codes={k:F.normalize(tr.norm(taps[k])[:,1:],dim=-1).to(torch.float16).transpose(1,2).reshape(-1,768,28,28).contiguous() for k in ['V12','B11','B12']}
  key=torch.cat([ext.captured[i] for i in (9,10,11)],dim=-1).transpose(1,2).reshape(-1,2304,28,28).contiguous()
  return codes,key
 return forward,hh
def images(windows,boxes,indices):
 return torch.stack([base.img_tensor(base.crop(windows[i].astype(np.float32)/65535.,boxes[i])) for i in indices]).to('mps')
def load_taps(c):
 meta,t=base.load_case('W',c,verify_hash=False)
 return meta,{k:(t if k=='B12' else np.load(scratch/'third_taps'/f'{c}_{k}.npy',mmap_mode='r')) for k in ('B12','B11','V12')}
def sample_taps():
 ext=extractor();run,hooks=capture(ext);loc=scratch/'third_taps';loc.mkdir(exist_ok=True)
 try:
  for c in cases:
   gate('shared sampled tap extraction '+c)
   receipt=loc/f'{c}.json'
   if receipt.exists():
    for p,h in read(receipt).items():check(p,h)
    continue
   meta,t=base.load_case('W',c);win=np.load(base.IMAGE_CACHE/f'{c}.npy',mmap_mode='r')
   arrays={k:np.lib.format.open_memmap(loc/f'{c}_{k}.npy',mode='w+',dtype=np.float16,shape=t.shape) for k in ('B11','V12')}
   for i in range(0,len(t),8):
    ix=list(range(i,min(len(t),i+8)));z,key=run(images(win,meta['boxes'],ix))
    for k,a in arrays.items():a[ix]=z[k].permute(0,2,3,1).reshape(-1,784,768).cpu().numpy()
   for a in arrays.values():a.flush()
   save(receipt,{str(loc/f'{c}_{k}.npy'):sha(loc/f'{c}_{k}.npy') for k in arrays})
 finally:
  for h in hooks:h.remove()
  ext.close()
def heads(f):
 u=read(out.parent/'CHECKPOINT_PROVENANCE.json')[f];check(u['checkpoint'],u['checkpoint_sha256'])
 h=base.ResidualHead().eval().to('mps');h.load_state_dict(torch.load(u['checkpoint'],map_location='cpu',weights_only=False)['model'])
 q=scratch/'P1'/f'fold{f}';check(q/'final.pt',read(q/'receipt.json')['sha256']);p=StegoHead().eval().to('mps')
 state=torch.load(q/'final.pt',map_location='cpu',weights_only=False)
 p.load_state_dict(state['state_dict'])
 return h,p
def batch_taps(arrays,ix):
 return {k:torch.from_numpy(np.asarray(t[ix],dtype=np.float32)).reshape(-1,28,28,768).permute(0,3,1,2).contiguous().to('mps') for k,t in arrays.items()}
def code(z,key,models):
 h,p=models;return {k:h(v.float(),key) for k,v in z.items()} | {'P1':p.embed(F.normalize(z['B12'].float(),dim=1))}
def fits():
 fit.gate=gate;fit.SCR_OUT=scratch/'fit_samples';ext=extractor()
 try:
  for f in range(5):
   gate('Kmeans training-only fold '+str(f));work=scratch/'new_centres'/f'fold{f}';work.mkdir(exist_ok=True,parents=True)
   if (work/'receipt.json').exists():
    for p,h in read(work/'receipt.json').items():check(p,h)
    continue
   train,sizes,ids,seed,d=fit.unit_samples('W',f);assert set(train)==set(cases)-set(folds[str(f)])
   models=heads(f)
   arrays={k:np.lib.format.open_memmap(d/(k+'.npy'),mode='w+',dtype=np.float32,shape=(len(ids),70 if k=='P1' else 768)) for k in ('B11','V12','P1')}
   for c,n,off in sizes:
    gate('fit sample '+c);meta,t=load_taps(c);win=np.load(base.IMAGE_CACHE/f'{c}.npy',mmap_mode='r')
    for i in range(0,len(win),8):
     ix=list(range(i,min(i+8,len(win))));key=ext(images(win,meta['boxes'],ix));output=code(batch_taps(t,ix),key,models)
     start=off+i*784;lo,hi=np.searchsorted(ids,[start,start+len(ix)*784])
     for k,a in arrays.items():
      v=output[k].permute(0,2,3,1).contiguous().cpu().numpy().reshape(-1,a.shape[-1]);a[lo:hi]=v[ids[lo:hi]-start]
   for k,a in arrays.items():
    a.flush()
    for K in ks:
     gate(f'Lloyd {f}/{k}/{K}');q=np.array(a,copy=True)
     with threadpool_limits(limits=2):m=KMeans(n_clusters=K,n_init=3,max_iter=100,tol=1e-4,algorithm='lloyd',init='k-means++',random_state=seed,copy_x=False).fit(q)
     np.save(work/f'{k}_{K}.npy',m.cluster_centers_.astype(np.float32));del q,m
    (d/(k+'.npy')).unlink()
   save(work/'receipt.json',{str(p):sha(p) for p in work.glob('*.npy')})
 finally:ext.close()
def all_maps():
 ext=extractor();run,hh=capture(ext);models={f:heads(f) for f in range(5)}
 centers={}
 for f in models:
  for feat in features:
   for k in ks:
    if feat=='B12':
     folder=fit.SCR/'candidate_fits'/f'fold_{f}/W/batch1000';p=folder/f'K{k}_centers.npy';check(p,read(folder/f'K{k}_fit.json')['centers_sha256'])
    else:
     folder=scratch/'new_centres'/f'fold{f}';p=folder/f'{feat}_{k}.npy';check(p,read(folder/'receipt.json')[str(p)])
    centers[f,feat,k]=np.load(p)
 receipts={}
 try:
  with zipfile.ZipFile(sel.ARCH) as ar:
   for c in cases:
    gate('predict raw cluster IDs '+c);folder=scratch/'ids';folder.mkdir(exist_ok=True);dst=folder/(c+'.npz');rc=folder/(c+'.json')
    if rc.exists():check(dst,read(rc)['sha']);receipts[c]=sha(rc);continue
    geo=checked(sel.AUD/'stageb_v3/all_slice_cases'/f'{c}.json');box=geo['boxes']['W']
    blob=ar.read(sel.IMAGE_MEMBER[c]);assert hashlib.sha256(blob).hexdigest()==geo['image_sha256']
    vol=base.to_canonical(sel.nib.Nifti1Image.from_bytes(sel.gzip.decompress(blob)).get_fdata(dtype=np.float32),sel.HEADER[c]['rule'])
    win=np.rint(np.clip((vol+150)/400,0,1)*65535).astype(np.uint16);del vol,blob
    meta,third=load_taps(c);assert list(range(0,len(win),3))==meta['z_indices']
    result={k:np.empty((len(win),28,28),np.uint8) for k in centers}
    for sampled in (True,False):
     indices=[j for j in range(len(win)) if (j%3==0)==sampled]
     for i in range(0,len(indices),8):
      ix=indices[i:i+8];ims=images(win,box,ix)
      if sampled:
       key=ext(ims);z=batch_taps(third,[v//3 for v in ix])
      else:z,key=run(ims)
      for f,m in models.items():
       codes=code(z,key,m)
       for feat,t in codes.items():
        v=t.permute(0,2,3,1).contiguous().cpu().numpy().reshape(-1,t.shape[1])
        for K in ks:result[f,feat,K][ix]=maps.kmeans_assign(v,centers[f,feat,K]).reshape(-1,28,28)
    np.savez_compressed(dst,**{f'{f}_{feat}_{k}':v for (f,feat,k),v in result.items()})
    save(rc,dict(sha=sha(dst),case=c,slices=len(win)));receipts[c]=sha(rc)
 finally:
  for h in hh:h.remove()
  ext.close()
 save(out/'ALL_IDS_SEAL.json',receipts)
if __name__=='__main__':
 validated()
 with torch.inference_mode():
  sample_taps();fits();all_maps()
