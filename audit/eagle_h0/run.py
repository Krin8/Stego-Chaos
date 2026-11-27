from common import *
import time,warnings,gc
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score,average_precision_score
from src2.preprocessing import load_image,crop_image,read_hu,inverse_grid,resize224
from src2.metrics import counts,scores
import common as env
import pydicom

START=time.monotonic();SEED=20261031
records=read('audit/naming/image_records.json');ids=[i for i,r in enumerate(records) if r['split']=='train'];assert ids==list(range(1869))
patients=sorted({records[i]['patient'] for i in ids},key=int)
cfg=read('src_eagle/configs/ct_seed0_full.json');cfg['_root']=str(ROOT)
for p in ['run.py','common.py','PROTOCOL.md']:track(OUT/p)
for p in ['src2/preprocessing.py','src2/metrics.py','audit/eagle_fix/common.py']:track(p)
geo=read('audit/scratch/crosspatient/train_records.json');byid={r['sample_id']:r for r in geo}
tokens=array('audit/improve/B2_448_features.npy');assert tokens.shape==(2341,784,768)
gate=read('audit/eagle_gate1h/train_seal.json')
def local(path):
 p=Path(path);return p.exists() and not(getattr(p.stat(),'st_flags',0)&0x40000000)
groups={};geometry_errors=[];header_checks=0;header_unavailable=0
for i in ids:
 r=records[i];g=byid.get(r['sample_id'])
 if g is None:geometry_errors.append([i,'missing geometry']);continue
 normal=np.cross(g['orientation'][:3],g['orientation'][3:]);position=float(np.dot(g['position'],normal))
 if abs(position-r['physical_position'])>1e-4 or g['patient_id']!=r['patient']:geometry_errors.append([i,'position/patient mismatch'])
 groups.setdefault((r['patient'],g['series_uid']),[]).append(i)
 if local(r['dicom']):
  track(r['dicom']);ds=pydicom.dcmread(r['dicom'],stop_before_pixels=True)
  pos=float(np.dot(np.asarray(ds.ImagePositionPatient,float),np.cross(np.asarray(ds.ImageOrientationPatient,float)[:3],np.asarray(ds.ImageOrientationPatient,float)[3:])))
  if abs(pos-position)>1e-4 or str(ds.SeriesInstanceUID)!=g['series_uid'] or str(ds.SOPInstanceUID)!=g['sop_uid']:geometry_errors.append([i,'DICOM/header mismatch'])
  header_checks+=1
 else:header_unavailable+=1
for key,ii in groups.items():
 ii.sort(key=lambda i:records[i]['physical_position'])
 if len({records[i]['physical_position'] for i in ii})!=len(ii):geometry_errors.append([str(key),'duplicate position'])
ordered=not geometry_errors
neighbor={1:{},2:{}};zrank={}
if ordered:
 for ii in groups.values():
  for j,i in enumerate(ii):
   zrank[i]=min(2,int(3*j/len(ii)))
   for offset in [1,2]:neighbor[offset][i]=[ii[k] for k in [j-offset,j+offset] if 0<=k<len(ii)] or [i]
dump('geometry.json',dict(verified_saved_order=ordered,errors=geometry_errors,local_DICOM_headers_checked=header_checks,unavailable_headers=header_unavailable,groups=[dict(patient=k[0],series=k[1],indices=v,positions=[records[i]['physical_position'] for i in v]) for k,v in groups.items()],alignment='same normalized patch coordinate of separate saved body crop; no registration'))
hu_available=all(local(records[i]['dicom']) for i in ids)
available=['F0','pos','ctx','eigV2','eigV5','rand']+(['hu'] if hu_available else [])+(['nbr1','nbr2'] if ordered else [])
widths=dict(pos=2,hu=3,ctx=768,nbr1=768,nbr2=768,eigV2=8,eigV5=8,rand=768)
extra={n:np.lib.format.open_memmap(OUT/(n+'.npy'),mode='w+',dtype='float32',shape=(1869,784,widths[n])) for n in available if n!='F0'}
yy,xx=np.mgrid[:28,:28];fallback=[]
for j,i in enumerate(ids):
 r=records[i];im=load_image(track(r['image']),cfg);lab,n=ndi.label(im>.05,structure=np.ones((3,3)))
 if n:
  cc=np.bincount(lab.ravel());cc[0]=0;b=ndi.binary_fill_holes(lab==cc.argmax());by,bx=np.where(b);y0,x0=by.min(),bx.min();height,width=by.max()-y0+1,bx.max()-x0+1
 else:y0=x0=0;height=width=512;fallback.append(i)
 cy,cx,side=r['box'];extra['pos'][i]=np.stack([((xx+.5)*side/28+cx-x0)/width,((yy+.5)*side/28+cy-y0)/height],-1).reshape(784,2)
 t=np.array(tokens[i],np.float32).reshape(28,28,768)
 extra['ctx'][i]=ndi.uniform_filter(t,size=(3,3,1),mode='nearest').reshape(784,768)
 extra['rand'][i]=np.random.default_rng(SEED+i).standard_normal((784,768),dtype=np.float32)
 for offset in [1,2]:
  if ordered:extra['nbr'+str(offset)][i]=np.mean(np.stack([np.asarray(tokens[k],np.float32) for k in neighbor[offset][i]]),axis=0)
 path=ROOT/'audit/eagle_gate1h/train_predictions'/f'{i:04d}.npz'
 assert sha(path)==gate['prediction_hashes'][path.name]
 with np.load(path,allow_pickle=False) as a:
  for name,v in [('eigV2','V2_8'),('eigV5','V5_4')]:extra[name][i]=(a[v].reshape(784,1)==np.arange(8)).astype(np.float32)
 if hu_available:
  hu=read_hu(track(r['dicom']));grad=np.hypot(ndi.sobel(hu,0)/8,ndi.sobel(hu,1)/8)
  crop=crop_image(hu+1000,r['box'])-1000;gcrop=crop_image(grad,r['box']);a,b=np.mgrid[:side,:side];cell=(a*28//side)*28+b*28//side;count=np.bincount(cell.ravel(),minlength=784)
  mean=np.bincount(cell.ravel(),weights=crop.ravel(),minlength=784)/count;var=np.bincount(cell.ravel(),weights=(crop*crop).ravel(),minlength=784)/count-mean**2
  gm=np.bincount(cell.ravel(),weights=gcrop.ravel(),minlength=784)/count;extra['hu'][i]=np.stack([mean,np.sqrt(np.maximum(var,0)),gm],1)
 if (j+1)%100==0:print('prepared',j+1,len(ids),'seconds',round(time.monotonic()-START),flush=True)
for a in extra.values():a.flush()
dump('features.json',dict(available=available,HU_available=hu_available,skipped={} if hu_available else {'hu':'UNVERIFIED: at least one raw HU DICOM not local; no clipped-PNG substitution'},body_fallback=fallback,feature_hashes={n:sha(OUT/(n+'.npy')) for n in extra},labels_opened=0))

class Targets:
 def __init__(self,size):
  self.size=size;p=ROOT/f'audit/improve/scoring_masks_{"native" if size==512 else 224}.npy';env.ALLOW_TRAIN_CONTAINER=True
  try:self.f=p.open('rb',buffering=0)
  finally:env.ALLOW_TRAIN_CONTAINER=False
  assert np.lib.format.read_magic(self.f)==(1,0)
  shape,order,dtype=np.lib.format.read_array_header_1_0(self.f);assert shape==(2341,size,size) and not order and dtype==np.dtype('uint8')
  self.offset=self.f.tell();self.f.seek(0);header=self.f.read(self.offset)
  self.info=dict(header_sha256=hashlib.sha256(header).hexdigest(),rows={},scope='train only; explicit byte ranges');INPUTS[str(p.relative_to(ROOT))]=self.info
 def __getitem__(self,i):
  assert 0<=i<1869 and records[i]['split']=='train';self.f.seek(self.offset+i*self.size*self.size);raw=self.f.read(self.size*self.size);assert len(raw)==self.size*self.size
  self.info['rows'][str(i)]=dict(patient=records[i]['patient'],offset=self.offset+i*self.size*self.size,sha256=hashlib.sha256(raw).hexdigest())
  return np.frombuffer(raw,dtype=np.uint8).reshape(self.size,self.size).astype(bool)

native=Targets(512);small=Targets(224);patches=np.zeros((1869,784),bool);ys=np.empty((1869,224,224),bool)
anatomy=[]
for i in ids:
 y=native[i];c=crop_image(y.astype(np.float32),records[i]['box']);resized=F.interpolate(torch.from_numpy(c)[None,None],(448,448),mode='nearest');patches[i]=(F.avg_pool2d(resized,16)[0,0].numpy()>.5).ravel();ys[i]=small[i]
np.save(OUT/'patch_labels_train.npy',patches,allow_pickle=False)
areas=ys.sum((1,2));q=np.quantile(areas,[1/3,2/3]);strata=np.where(areas<=q[0],0,np.where(areas<=q[1],1,2))
for i in ids:
 y=ys[i];contour=y&~ndi.binary_erosion(y,structure=np.ones((3,3)));band=ndi.distance_transform_edt(~contour)<=8 if contour.any() else np.zeros_like(y)
 path=ROOT/'audit/eagle_gate1h/train_predictions'/f'{i:04d}.npz'
 with np.load(path,allow_pickle=False) as a:
  for method in ['hard','F1']:
   pred=resize224(a[method]).astype(bool);fp=pred&~y;fn=~pred&y
   anatomy.append(dict(index=i,patient=records[i]['patient'],method=method,area=int(areas[i]),area_tertile=int(strata[i]),z_tertile=zrank.get(i),fp_band=int((fp&band).sum()),fp_interior=int((fp&~band).sum()),fn_band=int((fn&band).sum()),fn_interior=int((fn&~band).sum()),counts=counts(pred,y).tolist()))
dump('error_anatomy_slices.json',dict(area_cutpoints=q,rows=anatomy))
dump('label_ledger.json',dict(inputs={k:v for k,v in INPUTS.items() if 'scoring_masks' in k},validation_label_reads=0,uses='training folds fit probe; heldout patient labels scoring only; masks also error anatomy'))

flatpatients=np.repeat([r['patient'] for r in records[:1869]],784);flatlabels=patches.ravel();all_indices=np.arange(len(flatlabels));folds=[]
for patient in patients:
 train=flatpatients!=patient;rng=np.random.default_rng(SEED+int(patient));bg=all_indices[train&~flatlabels];fit=np.sort(np.concatenate([all_indices[train&flatlabels],rng.choice(bg,len(bg)//4,replace=False)]));test=all_indices[~train]
 folds.append((patient,fit,test));np.save(OUT/f'fit_indices_patient{patient}.npy',fit,allow_pickle=False)

def fetch(indices,feature):
 ii=indices//784;pp=indices%784
 base=np.asarray(tokens[ii,pp],dtype=np.float64)
 if feature=='F0':return base
 return np.concatenate([base,np.asarray(extra[feature][ii,pp],dtype=np.float64)],axis=1)

results=[]
for feature in ['F0','pos','hu','ctx','nbr1','nbr2','eigV2','eigV5','rand']:
 if feature not in available:continue
 for patient,fit,test in folds:
  start=time.monotonic();print('FIT',feature,patient,'n',len(fit),flush=True)
  X=fetch(fit,feature);scaler=StandardScaler(copy=False);scaler.fit(X)
  # StandardScaler substitutes scale1 for exact constants; floor tiny nonzero scales.
  tiny=(scaler.scale_<1e-6);scaler.scale_[tiny]=1e-6
  X=scaler.transform(X)
  model=LogisticRegression(C=1.,solver='lbfgs',max_iter=200,tol=1e-4,random_state=SEED)
  with warnings.catch_warnings(record=True) as caught:
   warnings.simplefilter('always');model.fit(X,flatlabels[fit])
  del X;gc.collect();prob=np.empty(len(test),np.float64)
  for st in range(0,len(test),4096):prob[st:st+4096]=model.predict_proba(scaler.transform(fetch(test[st:st+4096],feature)))[:,1]
  patids=[i for i in ids if records[i]['patient']==patient];conf=np.zeros(4,np.int64)
  for j,i in enumerate(patids):
   hard=prob[j*784:(j+1)*784].reshape(28,28)>=.5;pred=resize224(inverse_grid(hard,records[i],mode='nearest',outside=0)).astype(bool);conf+=counts(pred,ys[i])
  y=flatlabels[test];row=dict(feature=feature,patient=patient,**scores(conf),auc=float(roc_auc_score(y,prob)) if len(np.unique(y))==2 else None,ap=float(average_precision_score(y,prob)) if y.any() else None,fit_patches=len(fit),fit_liver=int(flatlabels[fit].sum()),test_patches=len(test),iterations=int(model.n_iter_[0]),warnings=[str(w.message) for w in caught],seconds=time.monotonic()-start,tiny_scales=int(tiny.sum()))
  np.savez_compressed(OUT/f'{feature}_patient{patient}.npz',probabilities=prob,indices=test,coef=model.coef_,intercept=model.intercept_,scaler_mean=scaler.mean_,scaler_scale=scaler.scale_)
  results.append(row);dump('fold_results.json',results);print('DONE',feature,patient,'IoU',round(100*row['liver_iou'],3),'seconds',round(row['seconds'],1),flush=True)
  del model,scaler;gc.collect()

dump('completed.json',dict(seconds=time.monotonic()-START,fold_count=len(results),validation_labels_opened=0))
print('ALL PROBES COMPLETE',flush=True)
