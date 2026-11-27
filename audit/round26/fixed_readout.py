"""Head-off ROI extension with training-only cluster naming and readout selection."""
import os, sys, json, hashlib, shutil, time, zipfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
out=Path(__file__).resolve().parent
root=out.parents[1]
scratch=Path.home()/'stego_scratch/round26'
sys.path.insert(0,str(root))
B=root/'audit/round24/stageb_v3'
sys.path.insert(0,str(B))
from audit.round24 import candidate_fit as fit, cluster_map_readout as maps
from audit.round24.stagea_rerun_v3 import build_ndense_choices_amend4 as naming
from infer_heldout import sel, checked, features_and_keys
from score_heldout import heldout_label,counts
import numpy as np, torch
from torch.nn import functional as F
from scipy import ndimage as ndi
def read(p):return json.loads(Path(p).read_text())
def sha(p):
 p=Path(p)
 if p.stat().st_flags & 0x40000000:raise RuntimeError('online-only '+str(p))
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def check(p,h):
 if sha(p)!=h:raise RuntimeError('hash mismatch '+str(p))
def gate(unit):
 free=shutil.disk_usage(scratch).free/2**30
 with (out/'SPACE.jsonl').open('a') as f:print(json.dumps(dict(unit=unit,free_GiB=free,epoch=time.time())),file=f)
 if free<15 or time.time()-(out/'DECLARED.md').stat().st_mtime>=86400:raise RuntimeError('resource gate '+str(unit))
def save(p,data):
 p=Path(p);gate('write '+str(p));p.parent.mkdir(exist_ok=True,parents=True)
 t=p.with_suffix('.partial');t.write_text(json.dumps(data,sort_keys=True)+'\n');t.replace(p)
 p.with_suffix('.json.sha256').write_text(sha(p)+'  '+p.name+'\n')
def logged(p,j):
 with (out/p).open('a') as f: print(json.dumps(j),file=f)
def fold_cases(f,train):
 held=set(sel.FOLDS[str(f)])
 return sorted(sel.DEV-held if train else held)
grid=(32,48,64,96)
newks=(64,96)
check(out/'DECLARED.md',(out/'DECLARED.sha256').read_text().split()[0])
arm=sys.argv[1]
assert arm in ('W','R')
organ='liver' if arm=='W' else 'spleen'
ch=0 if arm=='W' else 1
fam='whole' if arm=='W' else 'roi'
box_key='boxes' if arm=='W' else 'rectangles'
for receipt in ['PARITY.json','PARITY_W.json']:
 parity=read(out/receipt)
 assert len(parity)==5 and all(p['maps_matched']==128 and p['sample_match'] and p['unequal_float32_words']==0 for p in parity)
sel.OUT=out;sel.gate=gate;fit.base.gate=gate;fit.gate=gate
fit.SCR_OUT=scratch/'fits';fit.AUD_OUT=out/'extension_fit_indexes';fit.SNAPS=(0,);fit.KS=newks
fit.AUD_OUT.mkdir(exist_ok=True)
fit.base.ensure_windowed=lambda case,meta: np.load(fit.base.IMAGE_CACHE/f'{case}.npy',mmap_mode='r')
os.environ['TMPDIR']=str(scratch)
def fit_all():
 for f in range(5):
  gate('extension fits '+str(f))
  ix=fit.AUD_OUT/f'fold_{f}_{arm}_fit_index.json'
  if not ix.exists():fit.fit_unit(arm,f)
  for p,h in read(ix)['fits_sha256'].items():check(p,h)
def centres(f,k):
 folder=(fit.SCR/'candidate_fits' if k in (32,48) else scratch/'fits')/f'fold_{f}/{arm}/batch0000'
 info=read(folder/f'K{k}_fit.json')
 check(folder/f'K{k}_centers.npy',info['centers_sha256'])
 return np.load(folder/f'K{k}_centers.npy'),info['temperature']
def codes(tokens):
 for i in range(0,len(tokens),8):
  t=torch.from_numpy(np.stack([np.asarray(x,np.float32).reshape(28,28,768).transpose(2,0,1).copy() for x in tokens[i:i+8]]))
  yield F.normalize(t,dim=1).permute(0,2,3,1).contiguous().numpy().reshape(-1,768)
def membership(dist,temp,name):
 v=-dist/temp;v-=v.max(axis=1,keepdims=True);v=np.exp(v,dtype=np.float32)
 return (v[:,name]/v.sum(axis=1,dtype=np.float32)).reshape(-1,28,28).astype(np.float16)
def named(f):return checked(out/f'naming_{arm}_{f}.json')
def naming_all():
 r19=read(naming.R19_MAN);r18=read(naming.R18_MAN)
 for f in range(5):
  gate('naming fold '+str(f))
  if (out/f'naming_{arm}_{f}.json').exists():named(f);continue
  s=read(root/f'audit/round19/selections/fold_{f}.json')['selected']['D1-shift']
  assert s['scale']==.35
  centers={k:centres(f,k)[0] for k in grid}
  sums={k:np.zeros(k) for k in grid};nums={k:np.zeros(k,int) for k in grid}
  for c in fold_cases(f,True):
   gate('naming '+c)
   rp=naming.R19_SCR/f'{c}.json';check(rp,r19['units'][c]);rr=read(rp)
   geom=naming.R18_SCR/f'{c}.json';check(geom,r18['receipts'][geom.name])
   meta,x=fit.base.load_case(arm,c,verify_hash=True)
   assert rr['z_indices']==meta['z_indices']
   probpath=naming.R19_SCR/f'{c}.npy';check(probpath,rr['sha256'])
   probs=np.load(probpath,mmap_mode='r')[1]
   if arm=='W':
    assert rr['boxes']==meta['boxes'];target=naming.whole_pool(probs)[:,:,ch]
   else:
    assert meta['rectangles']==read(geom)['roi_rectangles']
    target=np.stack([naming.roi_pool(naming.rendering.inverse_shift(p[:,:,ch].copy(),{'shape':[512,512],'box':bb},448)[:,:,None],rect)[:,0] for p,bb,rect in zip(probs,rr['boxes'],meta['rectangles'],strict=True)])
   body=np.load((fit.base.R if arm=='R' else fit.base.B)/f'{c}_body.npy').reshape(-1,784).astype(bool)
   for i,a in enumerate(codes(x)):
    bb=body[8*i:8*i+8].ravel(); vals=target[8*i:8*i+8].ravel()[bb]
    for k in grid:
     ids=maps.kmeans_assign(a,centers[k])[bb]
     nums[k]+=np.bincount(ids,minlength=k);sums[k]+=np.bincount(ids,weights=vals,minlength=k)
  winners={k:int(np.argmax(np.divide(sums[k],nums[k],out=np.full(k,-np.inf),where=nums[k]>0))) for k in grid}
  assert all(winners[k]==sel.NAMING_LOOKUP[f,arm,0,k]['N_dense'][organ] for k in (32,48))
  save(out/f'naming_{arm}_{f}.json',dict(winners=winners,counts={k:v.tolist() for k,v in nums.items()},sums={k:v.tolist() for k,v in sums.items()},fold=f,training_cases=fold_cases(f,True)))
def get_sample(c,f,ks):
 meta,x=fit.base.load_case(arm,c)
 center={k:centres(f,k) for k in ks};names=named(f)['winners']
 hard={k:[] for k in ks};soft={k:[] for k in ks}
 for code in codes(x):
  for k in ks:
   ct,t=center[k];ids,d=maps.kmeans_assign(code,ct,return_distances=True)
   hard[k].append(ids.reshape(-1,28,28));soft[k].append(membership(d,t,names[str(k)]))
 return meta,{k:np.concatenate(hard[k]) for k in ks},{k:np.concatenate(soft[k]) for k in ks}
def train_unit(f,c,zf):
 dest=scratch/'selection_counts'/arm/f'fold{f}'/(c+'.json')
 if dest.exists():return checked(dest)
 gate('training scores '+c)
 meta,hard,soft=get_sample(c,f,newks)
 lab,_=sel.read_training_label(zf,c,f)
 truth=(lab[meta['z_indices']]==sel.IDS[organ]);del lab
 gt=int(truth.sum());windows=np.load(fit.base.IMAGE_CACHE/f'{c}.npy',mmap_mode='r');rows={}
 for k in newks:
  gate(f'thresholds {c} K{k}'); tp=np.zeros(k,np.int64);fp=tp.copy()
  fields=[]
  for ids,s,g,box,w in zip(hard[k],soft[k],truth,meta[box_key],windows,strict=True):
   a,b=sel.confusion_by_clusters(ids,g,box,k);tp+=a;fp+=b
   fields.append(sel.rendering.field(s.astype(np.float32),w.astype(np.float32)/65535.,box,family=fam))
  def score(t):
   preds=sel.lcc3(np.stack([sel.rendering.post_guided(v,t) for v in fields]))
   return sel.iou_counts(np.count_nonzero(preds&truth),np.count_nonzero(preds&~truth),gt)
  with ThreadPoolExecutor(max_workers=3) as pool:thr=dict(zip(sel.THRS,pool.map(score,sel.THRS)))
  rows[str(k)]=dict(tp=tp.tolist(),fp=fp.tolist(),gt=gt,thr=thr)
 save(dest,rows);return rows
def select():
 with zipfile.ZipFile(sel.ARCH) as zf:
  for f in range(5):
   path=out/f'procedure_{arm}_{f}.json'
   if path.exists():checked(path);continue
   orig=checked(B/'selections'/f'fold_{f}.json')['configs']
   choices={k:orig[f'{arm}_b0_K{k}']['L1'][organ] for k in (32,48)}
   rows=[train_unit(f,c,zf) for c in fold_cases(f,True)]
   for k in newks:
    vals=[r[str(k)] for r in rows];gt=sum(v['gt'] for v in vals)
    subset,pool=sel.choose_subset(np.sum([v['tp'] for v in vals],axis=0),np.sum([v['fp'] for v in vals],axis=0),gt)
    score=np.mean([sel.iou_counts(sum(v['tp'][i] for i in subset),sum(v['fp'][i] for i in subset),v['gt']) for v in vals])
    th={t:np.mean([v['thr'].get(t,v['thr'].get(str(t))) for v in vals]) for t in sel.THRS}
    t=min(th,key=lambda t:(-th[t],abs(t-.3),-t))
    choices[k]=dict(best_subset=subset,training_pooled_iou=pool,training_patient_mean_iou=score,threshold_selected=t,threshold_patient_mean_iou_grid=th)
   save(path,dict(fold=f,arm=arm,organ=organ,choices=choices,training_cases=fold_cases(f,True)))
 save(out/f'PROCEDURE_SEAL_{arm}.json',{f:sha(out/f'procedure_{arm}_{f}.json') for f in range(5)})
def make_predictions():
 for f,h in checked(out/f'PROCEDURE_SEAL_{arm}.json').items():check(out/f'procedure_{arm}_{f}.json',h)
 cfg=read(root/'src_eagle/configs/ct_seed0_full.json');cfg['_root']=str(root)
 cfg['paths']['backbone_folder']=str(Path.home()/'stego_scratch/round16/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224')
 ext=fit.base.KeyExtractor(cfg,'mps')
 receipts={}
 try:
  with zipfile.ZipFile(sel.ARCH) as zf, torch.inference_mode():
   for f in range(5):
    choices=checked(out/f'procedure_{arm}_{f}.json')['choices']
    nc=named(f)['winners'];cts={k:centres(f,k) for k in grid}
    for c in fold_cases(f,False):
     gate('all slices '+c)
     ix=scratch/'predictions'/arm/c/'receipt.json'
     if ix.exists():
      for p,h in checked(ix)['files'].items():check(p,h)
      receipts[c]=sha(ix);continue
     ix.parent.mkdir(parents=True,exist_ok=True)
     hist=checked(B/'all_slice_cases'/f'{c}.json')
     files={};historical={}
     for k in (32,48):
      old=next(r for r in hist['outputs'] if (r['arm'],r['batch'],r['K'])==(arm,0,k))
      check(old['path'],old['sha256']);historical[k]=old['path']
     member=sel.IMAGE_MEMBER[c];blob=zf.read(member);assert hashlib.sha256(blob).hexdigest()==hist['image_sha256']
     nii=sel.nib.Nifti1Image.from_bytes(sel.gzip.decompress(blob))
     vol=fit.base.to_canonical(nii.get_fdata(dtype=np.float32),sel.HEADER[c]['rule'])
     win=np.rint(np.clip((vol+150.)/400.,0,1)*65535.).astype(np.uint16)
     del blob,vol,nii
     n=len(win);boxes=hist['boxes'][arm];meta,hs,ss=get_sample(c,f,grid)
     assert [boxes[i] for i in meta['z_indices']]==meta[box_key] and meta['z_indices']==list(range(0,n,3))
     hard={k:np.empty((n,28,28),np.uint8) for k in grid}
     soft={k:np.empty((n,28,28),np.float16) for k in grid}
     for k in grid:hard[k][::3]=hs[k];soft[k][::3]=ss[k]
     zz=[i for i in range(n) if i%3]
     for start in range(0,len(zz),8):
      gate('stream '+c);batch=zz[start:start+8];imgs=[]
      for i in batch:
       image=win[i].astype(np.float32)/65535.
       if arm=='W':crop=fit.base.crop(image,boxes[i])
       else:
        y,x,b,r=boxes[i];crop=image[y:b,x:r]
       imgs.append(fit.base.img_tensor(crop))
      toks,_=features_and_keys(ext,torch.stack(imgs).to('mps'));code=F.normalize(toks,dim=1).permute(0,2,3,1).contiguous().cpu().numpy().reshape(-1,768)
      for k in grid:
       ct,t=cts[k];ids,d=maps.kmeans_assign(code,ct,return_distances=True)
       hard[k][batch]=ids.reshape(-1,28,28);soft[k][batch]=membership(d,t,nc[str(k)])
     for k in grid:
      gate(f'heldout render {c} K{k}');thr=choices[str(k)]['threshold_selected']
      def render(i):
       field=sel.rendering.field(soft[k][i].astype(np.float32),win[i].astype(np.float32)/65535.,boxes[i],family=fam)
       return sel.rendering.post_guided(field,thr)
      if k in historical:
       with np.load(historical[k]) as z:
        assert np.array_equal(z['cluster_ids'].reshape(-1,28,28),hard[k]); packed=z[organ]
      else:
       with ThreadPoolExecutor(max_workers=4) as pool:packed=np.packbits(sel.lcc3(np.stack(list(pool.map(render,range(n))))),axis=-1)
      p=ix.parent/f'K{k}.npz'
      np.savez_compressed(p,cluster_ids=hard[k],mask=packed,soft=soft[k]);files[str(p)]=sha(p)
     save(ix,dict(case=c,fold=f,files=files,historical=historical,selections=sha(out/f'PROCEDURE_SEAL_{arm}.json')))
     receipts[c]=sha(ix)
 finally:ext.close()
 assert set(receipts)==sel.DEV;save(out/f'PREDICTION_SEAL_{arm}.json',receipts)
def bands(gt,pred,spacing):
 contour=gt&~ndi.binary_erosion(gt,ndi.generate_binary_structure(3,1))
 fn=gt&~pred;fp=pred&~gt
 # Only distances <=6 mm enter the two bands. Crop to the GT plus a 6-mm physical halo.
 pos=ndi.find_objects(gt,max_label=1)[0] if gt.any() else None
 result={};dist=None
 if pos:
  widths=np.ceil(6/spacing).astype(int)+1
  roi=tuple(slice(max(0,s.start-d),min(size,s.stop+d)) for s,d,size in zip(pos,widths,gt.shape))
  dist=ndi.distance_transform_edt(~contour[roi],sampling=spacing)
 for key,err in [('FN',fn),('FP',fp)]:
  total=int(err.sum());a=b=0
  if pos:a=int(np.count_nonzero(err[roi]&(dist<=3)));b=int(np.count_nonzero(err[roi]&(dist<=6)))
  result[key]={'0_to_3mm':a,'over3_to_6mm':b-a,'over6mm':total-b,'total':total}
 return result
if __name__=='__main__':
 for stage in (fit_all,naming_all,select,make_predictions):
  gate(arm+' '+stage.__name__);print('Starting',arm,stage.__name__,flush=True);stage()
