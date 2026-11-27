"""Score fold-calibrated procedures, choose shared K, then calibrate the global operating point."""
from fixed_readout import *
from score_heldout import metrics
import pandas as pd

def enter(stage):
 sel.OUT=out/stage;sel.OUT.mkdir(exist_ok=True)
 sel.HELDOUT_SEAL=sha(out/'ALL_PREDICTIONS.json')
def artifacts(case,arm,k):
 return scratch/'predictions'/arm/case/f'K{k}.npz'
def verify():
 bound={}
 for a in ('R','W'):
  ss=checked(out/f'PREDICTION_SEAL_{a}.json');assert set(ss)==sel.DEV
  for c,h in ss.items():
   gate('verify sealed predictions '+c)
   p=scratch/'predictions'/a/c/'receipt.json';check(p,h)
   for file,d in checked(p)['files'].items():check(file,d)
  bound[a]=sha(out/f'PREDICTION_SEAL_{a}.json')
 save(out/'ALL_PREDICTIONS.json',bound)
def procedures():
 enter('procedure_scoring')
 with zipfile.ZipFile(sel.ARCH) as zf:
  for f in range(5):
   for c in fold_cases(f,False):
    gate('procedure scoring '+c)
    dest=sel.OUT/(c+'.json')
    if dest.exists():checked(dest);continue
    lab=heldout_label(zf,c,f);results=[]
    hist=checked(B/'all_slice_cases'/f'{c}.json')
    for a,o in [('W','liver'),('R','spleen')]:
     gt=lab==sel.IDS[o];gz=gt.sum(axis=(1,2))
     proc=checked(out/f'procedure_{a}_{f}.json')['choices'];names=checked(out/f'naming_{a}_{f}.json')['winners']
     for k in grid:
      with np.load(artifacts(c,a,k)) as z:
       pred=np.unpackbits(z['mask'],axis=-1,count=512).astype(bool);hard=z['cluster_ids']
      results.append(dict(case=c,fold=f,organ=o,K=k,method='procedure L3',threshold=proc[str(k)]['threshold_selected'],**counts(pred,gt,gz)))
      if o=='spleen':
       t=np.zeros(k,np.int64);p=t.copy()
       for g,ids,box in zip(gt,hard,hist['boxes'][a],strict=True):
        ti,pi=sel.confusion_by_clusters(ids,g,box,k);t+=ti;p+=pi
       for method,subset in [('hard L1',proc[str(k)]['best_subset']),('hard N-dense',[names[str(k)]])]:
        tp=t[subset].sum();fp=p[subset].sum()
        results.append(dict(case=c,fold=f,organ=o,K=k,method=method,**{kk:v for kk,v in metrics(tp,fp,gz.sum(),0,0).items() if not kk.startswith('empty')}))
    save(dest,results)
 rows=pd.DataFrame([r for c in sorted(sel.DEV) for r in checked(sel.OUT/(c+'.json'))])
 rows.to_csv(out/'PROCEDURES.csv',index=False)
 vals=rows[rows.method=='procedure L3'].groupby(['K','organ']).iou.mean().unstack()
 assert vals.shape==(4,2)
 obj=vals.mean(axis=1);k=int(min(grid,key=lambda kk:(-obj.loc[kk],kk)))
 save(out/'K_STAR.json',dict(K=k,joint_IoU=obj.to_dict(),source=sha(out/'PROCEDURES.csv')))
def final_thresholds():
 enter('fixed_scoring')
 k=checked(out/'K_STAR.json')['K']
 with zipfile.ZipFile(sel.ARCH) as zf:
  for f in range(5):
   for c in fold_cases(f,False):
    gate('fixed-threshold scores '+c);dest=sel.OUT/(c+'.json')
    if dest.exists():checked(dest);continue
    hist=checked(B/'all_slice_cases'/f'{c}.json')
    blob=zf.read(sel.IMAGE_MEMBER[c]);assert hashlib.sha256(blob).hexdigest()==hist['image_sha256']
    nii=sel.nib.Nifti1Image.from_bytes(sel.gzip.decompress(blob));vol=fit.base.to_canonical(nii.get_fdata(dtype=np.float32),sel.HEADER[c]['rule'])
    win=np.rint(np.clip((vol+150.)/400.,0,1)*65535.).astype(np.uint16)
    del vol,blob,nii
    lab=heldout_label(zf,c,f);result=[]
    for a,o,family in [('W','liver','whole'),('R','spleen','roi')]:
     gt=lab==sel.IDS[o];gz=gt.sum(axis=(1,2))
     with np.load(artifacts(c,a,k)) as z:soft=z['soft'];baseline=z['mask']
     boxes=hist['boxes'][a];proc=checked(out/f'procedure_{a}_{f}.json')['choices'][str(k)]['threshold_selected']
     fields=[sel.rendering.field(g.astype(np.float32),w.astype(np.float32)/65535.,box,family=family) for g,w,box in zip(soft,win,boxes,strict=True)]
     for t in sel.THRS:
      gate(f'fixed K{k} {c} {o} threshold {t}')
      if t==proc:pred=np.unpackbits(baseline,axis=-1,count=512).astype(bool)
      else:
       with ThreadPoolExecutor(max_workers=4) as pool:pred=sel.lcc3(np.stack(list(pool.map(lambda x:sel.rendering.post_guided(x,t),fields))))
      result.append(dict(case=c,fold=f,organ=o,K=k,threshold=t,**counts(pred,gt,gz)))
      if o=='spleen':
       p=scratch/'fixed_masks'/c;p.mkdir(exist_ok=True,parents=True)
       np.savez_compressed(p/f'{t}.npz',mask=np.packbits(pred,axis=-1))
     del fields
    save(dest,result)
 rows=pd.DataFrame([r for c in sorted(sel.DEV) for r in checked(sel.OUT/(c+'.json'))]);rows.to_csv(out/'THRESHOLD_GRID.csv',index=False)
 selected={}
 for o,v in rows.groupby('organ'):
  values=v.groupby('threshold').iou.mean()
  selected[o]=min(sel.THRS,key=lambda t:(-values.loc[t],abs(t-.30),-t))
 save(out/'FROZEN_CONFIGURATION.json',dict(K=k,thresholds=selected,K_edge=k in (32,96),threshold_edges={o:t in (.1,.5) for o,t in selected.items()},fitted_on_all_128=False,OOF_threshold_grid_sha256=sha(out/'THRESHOLD_GRID.csv')))
def anatomy():
 enter('anatomy');dec=checked(out/'FROZEN_CONFIGURATION.json')
 with zipfile.ZipFile(sel.ARCH) as zf:
  for f in range(5):
   for c in fold_cases(f,False):
    gate('error anatomy '+c);dest=sel.OUT/(c+'.json')
    if dest.exists():checked(dest);continue
    with np.load(scratch/'fixed_masks'/c/(str(dec['thresholds']['spleen'])+'.npz')) as z:pred=np.unpackbits(z['mask'],axis=-1,count=512).astype(bool)
    gt=heldout_label(zf,c,f)==sel.IDS['spleen']
    geom=checked(B/'all_slice_cases'/f'{c}.json')
    v=bands(gt,pred,np.linalg.norm(np.asarray(sel.HEADER[c]['rule']['canonical_affine_lps'])[:3,:3],axis=0))
    v['gt_voxels']=int(gt.sum());v['outside_roi']=v['gt_voxels']-sum(int(g[y:b,x:r].sum()) for g,(y,x,b,r) in zip(gt,geom['boxes']['R'],strict=True))
    save(dest,v)
if __name__=='__main__':
 verify();procedures();final_thresholds();anatomy()
