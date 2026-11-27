from pathlib import Path
import sys,json,hashlib,zipfile,csv,statistics
from concurrent.futures import ThreadPoolExecutor
import numpy as np,torch
import torch.nn.functional as F
out=Path(__file__).resolve().parent;root=out.parents[1];old=root/'audit/round24/stageb_v3'
sys.path.insert(0,str(old))
from infer_heldout import sel,maps,base,checked,features_and_keys
from score_heldout import counts,heldout_label
def digest(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
 manifest=checked(old/'REPORT_MANIFEST.json');tab=old/'PER_CASE_ALL_SLICES.csv';assert digest(tab)==manifest['sha256'][tab.name]
 rows=[r for r in csv.DictReader(tab.open()) if r['K']=='48' and r['arm']=='W' and r['batch']=='0']
 reused={}
 fold_by_case={case:int(f) for f,cases in sel.FOLDS.items() for case in cases}
 missing=sorted(sel.DEV)
 assert set(missing)==set(fold_by_case)
 cfg=json.loads((root/'src_eagle/configs/ct_seed0_full.json').read_text());cfg['_root']=str(root);cfg['paths']['backbone_folder']=str(Path.home()/'stego_scratch/round16/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224')
 assert torch.backends.mps.is_available()
 ext=base.KeyExtractor(cfg,device='mps')
 centers,infos=maps.load_centers('W',1);ct=centers[0,48];temp=infos[0,48]['temperature'];name=sel.NAMING_LOOKUP[1,'W',0,48]['N_dense']['spleen']
 original={f:checked(old/'selections'/f'fold_{f}.json')['configs']['W_b0_K48']['L1']['spleen']['threshold_selected'] for f in range(5)}
 seal={};bound=checked(old/'HELDOUT_GLOBAL_SEAL.json')
 with torch.inference_mode(),zipfile.ZipFile(sel.ARCH) as zf:
  for c in missing:
   geo=checked(old/'all_slice_cases'/f'{c}.json');assert digest(old/'all_slice_cases'/f'{c}.json')==bound['cases'][c]
   fold=fold_by_case[c];orig=original[fold]
   path=out/(c+'.npz')
   if path.exists() and path.with_suffix('.sha256').exists():
    assert digest(path)==path.with_suffix('.sha256').read_text();seal[c]=digest(path);continue
   r=next(r for r in geo['outputs'] if (r['arm'],r['batch'],r['K'])==('W',0,48));assert digest(r['path'])==r['sha256']
   with np.load(r['path']) as z:hard=z['cluster_ids'].reshape(-1,28,28);gold=z['spleen'];saved=z['spleen_soft'] if 'spleen_soft' in z.files else None
   blob=zf.read(sel.IMAGE_MEMBER[c]);assert hashlib.sha256(blob).hexdigest()==geo['image_sha256']
   nii=sel.nib.Nifti1Image.from_bytes(sel.gzip.decompress(blob));vol=base.to_canonical(nii.get_fdata(dtype=np.float32),sel.HEADER[c]['rule'])
   win=np.rint(np.clip((vol+150.)/400.,0,1)*65535.).astype(np.uint16);del vol,nii,blob
   boxes=geo['boxes']['W'];n=len(win);soft=np.empty((n,28,28),np.float16)
   if saved is not None:
    soft=saved.reshape(n,28,28)
   else:
    assert fold==1
    h,s,_=sel.get_config(c,1,'W',0,48);assert np.array_equal(h.reshape(-1,28,28),hard[::3]);soft[::3]=s[:,:,:,1]
    rem=[i for i in range(n) if i%3]
    for j in range(0,len(rem),8):
     zz=rem[j:j+8];imgs=[base.img_tensor(base.crop(win[i].astype(np.float32)/65535.,boxes[i])) for i in zz]
     t,_=features_and_keys(ext,torch.stack(imgs).to('mps'));code=F.normalize(t,dim=1).permute(0,2,3,1).contiguous().cpu().numpy().reshape(-1,768)
     ids,d=maps.kmeans_assign(code,ct,return_distances=True);assert np.array_equal(ids.reshape(-1,28,28),hard[zz])
     v=-d/float(temp);v-=v.max(axis=1,keepdims=True);v=np.exp(v,dtype=np.float32);v/=v.sum(axis=1,keepdims=True,dtype=np.float32)
     soft[zz]=v[:,name].reshape(-1,28,28)
   def render(i):
    field=sel.rendering.field(soft[i].astype(np.float32),win[i].astype(np.float32)/65535.,boxes[i],family='whole')
    return tuple(sel.rendering.post_guided(field,t) for t in (orig,.44))
   with ThreadPoolExecutor(4) as pool:pair=list(pool.map(render,range(n)))
   oldmask,newmask=[np.packbits(sel.lcc3(np.stack(a)),axis=-1) for a in zip(*pair)]
   assert np.array_equal(oldmask,gold),c
   np.savez_compressed(path,mask=newmask);seal[c]=digest(path);path.with_suffix('.sha256').write_text(seal[c]);print('mask',c,flush=True)
 ext.close()
 p=out/'PREDICTION_SEAL.json';p.write_text(json.dumps({'new':seal,'reused_score_table':digest(tab)},sort_keys=True))
 sel.OUT=out;sel.HELDOUT_SEAL=digest(p)
 with zipfile.ZipFile(sel.ARCH) as zf:
  for c in missing:
   assert digest(out/(c+'.npz'))==seal[c]
   gt=heldout_label(zf,c,fold_by_case[c])==sel.IDS['spleen']
   with np.load(out/(c+'.npz')) as z:mask=np.unpackbits(z['mask'],axis=-1,count=512).astype(bool)
   reused[c]=counts(mask,gt,gt.sum(axis=(1,2)))
 origscores={r['case']:r for r in rows if r['organ']=='spleen' and r['method']=='L3'}
 cases=sorted(reused);assert len(cases)==128
 with (out/'PER_CASE.csv').open('w') as fl:
  w=csv.writer(fl);w.writerow(['case','fixed044_iou','fixed044_dice','previous_iou']);w.writerows([c,reused[c]['iou'],reused[c]['dice'],origscores[c]['iou']] for c in cases)
 mean=lambda org,m:statistics.mean(float(r[m]) for r in rows if r['organ']==org and r['method']=='L3')*100
 result=dict(spleen_iou=statistics.mean(float(r['iou']) for r in reused.values())*100,spleen_dice=statistics.mean(float(r['dice']) for r in reused.values())*100,old_spleen_iou=mean('spleen','iou'),liver_iou=mean('liver','iou'),reused=128-len(missing),rerendered=len(missing),cases=128)
 (out/'RESULT.json').write_text(json.dumps(result,indent=2));print(result,flush=True)
if __name__=='__main__':main()
