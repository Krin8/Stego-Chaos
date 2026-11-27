import os,sys
from pathlib import Path
sys.dont_write_bytecode=True
R=Path('/Users/navneetbavineni/Library/CloudStorage/GoogleDrive-navneetbavineni@gmail.com/My Drive/STEGO');A=R/'audit/round17';S=Path.home()/'stego_scratch/round17';V=Path.home()/'stego_scratch/round16_v2';BASE=V/'features_third';ROI=S/'roi_features';Y=S/'targets';Y.mkdir(exist_ok=True)
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4',PYTHONDONTWRITEBYTECODE='1',TMPDIR=str(S))
import json,hashlib,shutil,datetime,time,ast,zipfile,gzip,warnings
import numpy as np,torch,nibabel as nib
import torch.nn.functional as F
from nibabel.orientations import io_orientation,ornt_transform,apply_orientation
from sklearn.linear_model import LogisticRegression
from sklearn.cluster import KMeans
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import pairwise_distances_argmin
from threadpoolctl import threadpool_limits
threadpool_limits(4);torch.set_num_threads(4);torch.set_grad_enabled(False)
CANONICAL_ORIENTATION=np.array([[2,1],[1,-1],[0,-1]],float)
THRS=[.50,.40,.30,.25,.20,.15,.10];SEED=20261112
DEV=set((R/'audit/round15/DEVELOPMENT.txt').read_text().split());TEST=set((R/'audit/round15/TEST.txt').read_text().split());assert len(DEV)==128 and not DEV&TEST
FOLDS=json.loads((V/'fold_membership.json').read_text())['folds'];RECS={r['case_id']:r for r in json.loads((R/'audit/round13/HEADER_CENSUS.json').read_text())['records'] if r['case_id'] in DEV}
ARCH=R/'external_data/amos22/amos22.zip';ACTIVE=None;INPUTS={};SOURCES={}
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def gate(unit):
 free=shutil.disk_usage(S).free/2**30
 with (A/'FREE_SPACE.jsonl').open('a') as f:f.write(json.dumps(dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),unit=unit,free_GiB=free))+'\n')
 if free<15:raise RuntimeError('STOP below15GiB')
def dump(p,d):
 gate('save '+str(p));p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.partial');t.write_text(json.dumps(d,indent=2)+'\n');os.replace(t,p)
def ledger(**kw):
 with (A/'LABEL_ACCESS.jsonl').open('a') as f:f.write(json.dumps(dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),**kw))+'\n')
def guard(event,args):
 if event=='socket.connect':raise PermissionError('network forbidden')
 if event=='open' and not isinstance(args[0],int):
  p=Path(os.fsdecode(args[0])).resolve();mode=args[1];fl=args[2];wr=(isinstance(mode,str) and any(x in mode for x in 'wax+')) or (isinstance(fl,int) and fl&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC))
  if wr:
   if not(p.is_relative_to(A) or p.is_relative_to(S) or str(p)=='/dev/null'):raise PermissionError('outside outputs '+str(p))
  else:
   if p.exists() and p.stat().st_flags&0x40000000:raise PermissionError('ONLINE_ONLY '+str(p))
   if any(t in str(p).lower() for t in ['/labelstr/','/labelsva/','scoring_masks','/ground/']):raise PermissionError('direct labels forbidden')
sys.addaudithook(guard)
oldopen=zipfile.ZipFile.open
def zipopen(self,name,mode='r',*args,**kw):
 member=name.filename if isinstance(name,zipfile.ZipInfo) else str(name)
 if Path(self.filename)==ARCH and member!=ACTIVE:raise PermissionError('non-DEV/unauthorized archive member '+member)
 return oldopen(self,name,mode,*args,**kw)
zipfile.ZipFile.open=zipopen
def reuse(path,names):
 text=path.read_text();SOURCES[str(path)]=sha(path)
 for n in ast.parse(text).body:
  if isinstance(n,ast.FunctionDef) and n.name in names:exec(compile(ast.Module(body=[n],type_ignores=[]),str(path),'exec'),globals())
reuse(R/'audit/round13/geometry.py',['to_canonical']);reuse(R/'audit/final_pipeline_n3/segment_ct.py',['inverse_grid'])
assert sha(A/'DECLARED.md')=='83e5eccc7995cd1aacfd0e667c1d3864b1902438ba762b3582e2e2e01e9a5293'
MAN=json.loads((V/'stageA/stageA_manifest.json').read_text());assert sha(V/'stageA/stageA_manifest.json')=='9b58ddcd913f6bfc4ee42b6d5799568eef909b9e6cbf94f86009d847a5866b69'
def meta(c,kind):return json.loads(((BASE if kind=='base' else ROI)/(c+'.json')).read_text())
def verify(c,kind):
 if kind=='base':
  for suffix in ['.json','_body.npy']:
   q=BASE/(c+suffix);h=sha(q);assert h==MAN['feature_outputs_sha256'][str(q)];INPUTS[str(q)]=h
 else:
  q=ROI/(c+'_body.npy');h=sha(q);assert h==meta(c,kind)['hashes'][q.name];INPUTS[str(q)]=h
 p=(BASE if kind=='base' else ROI)/(c+'.npy');h=sha(p);expected=MAN['feature_outputs_sha256'][str(p)] if kind=='base' else meta(c,kind)['hashes'][p.name];assert h==expected;INPUTS[str(p)]=h
 return p

def crop(g,box,kind):
 if kind=='roi':y,x,b,r=box;return g[y:b,x:r]
 y,x,s=box;out=np.zeros((s,s),np.float32);ya,xa,yb,xb=max(y,0),max(x,0),min(y+s,512),min(x+s,512);out[ya-y:yb-y,xa-x:xb-x]=g[ya:yb,xa:xb];return out

def inv(grid,box,kind,mode='bilinear',outside=0):
 if kind=='base':return inverse_grid(grid,{'box':box,'shape':[512,512]},mode=mode,outside=outside)
 y,x,b,r=box;kw={'align_corners':False} if mode=='bilinear' else {};out=np.full((512,512),outside,np.float32);out[y:b,x:r]=F.interpolate(torch.from_numpy(np.array(grid,dtype=np.float32))[None,None],size=(b-y,r-x),mode=mode,**kw)[0,0].numpy();return out

def count(pred,gt):
 tp=int(np.count_nonzero(pred&gt));return np.array([tp,int(pred.sum())-tp,int(gt.sum())-tp],np.int64)
def metric(cnt):
 tp,fp,fn=map(int,cnt);return (tp/(tp+fp+fn) if tp+fp+fn else 1.,2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 1.)
def prepare():
 global ACTIVE
 with zipfile.ZipFile(ARCH) as z:
  for ni,c in enumerate(sorted(DEV)):
   gate('prepare '+c);receipt=Y/(c+'.json')
   if receipt.exists():
    d=json.loads(receipt.read_text());assert sha(Y/(c+'.npz'))==d['sha256'];continue
   for k in ['base','roi']:verify(c,k)
   bmeta=meta(c,'base');rmeta=meta(c,'roi');assert bmeta['z_indices']==rmeta['z_indices'];zs=bmeta['z_indices'];r=RECS[c]
   member=r['source_zip_member'].replace('/imagesTr/','/labelsTr/').replace('/imagesVa/','/labelsVa/');assert c in DEV and c not in TEST
   ACTIVE=member;ledger(action='label_member_open',case=c,member=member,purpose='DEV diagnostic patch targets and sampled native scoring',slice_rows=zs,physical_scope='compressed DEV volume decoded; only every-third slices used',TEST=False,MRI=False)
   blob=z.read(member);ACTIVE=None;nii=nib.Nifti1Image.from_bytes(gzip.decompress(blob));assert np.allclose(nii.affine,r['rule']['affine_ras'],rtol=0,atol=1e-4)
   labels=to_canonical(np.asarray(nii.dataobj),r['rule']);assert tuple(labels.shape)==tuple(r['canonical_shape']);gt=labels[zs]==1
   ledger(action='label_decoded',case=c,member=member,sha256=hashlib.sha256(blob).hexdigest(),slice_rows=zs,purpose='DEV diagnostics',TEST=False,MRI=False)
   vals={};gran={}
   for kind,mm in [('base',bmeta),('roi',rmeta)]:
    boxes=mm['boxes'] if kind=='base' else mm['rectangles'];frac=np.stack([F.adaptive_avg_pool2d(torch.from_numpy(crop(g.astype(np.float32),box,kind))[None,None],(28,28))[0,0].numpy() for g,box in zip(gt,boxes)]);patch=frac>=.5;vals[kind+'_patch']=patch.reshape(len(zs),784)
    body=np.load((BASE if kind=='base' else ROI)/(c+'_body.npy'));pos=patch.reshape(len(zs),784)
    gran[kind]=[dict(z=z,bearing=bool(g.any()),positive_patches=int(p.sum()),fractional_patches=int((f>0).sum()),body_patches=int(b.sum()),spleen_body_patches=int((p&b).sum()),lost_at_grid=bool(g.any() and not p.any())) for z,g,p,f,b in zip(zs,gt,pos,frac,body)]
   predroot=Path.home()/'stego_scratch/round16/stageB_v2/all_slices'/c;seal=json.loads((predroot/'UNIT_SEAL.json').read_text());pp=predroot/'teacher_masks.npz';assert sha(pp)==seal['output_sha256'][pp.name];INPUTS[str(pp)]=sha(pp)
   with np.load(pp) as ar:teacher=np.unpackbits(ar['bits'],axis=-1)[...,:512].astype(bool);orgs=list(ar['organs'])
   bc={org:np.sum([count(p,labels[z]==oid) for p,z in zip(teacher[orgs.index(org),zs],zs)],axis=0).tolist() for org,oid in [('liver',6),('spleen',1)]}
   path=Y/(c+'.npz');tmp=path.with_suffix('.npz.partial')
   with tmp.open('wb') as f:np.savez_compressed(f,truth=np.packbits(gt,axis=-1),**vals)
   os.replace(tmp,path);dump(receipt,dict(case=c,z_indices=zs,sha256=sha(path),baseline_counts=bc,granularity=gran,label_sha256=hashlib.sha256(blob).hexdigest(),baseline_N3=seal['naming'][str(seal['configuration']['K'])]['N3']))
   print('PREPARED',ni+1,c,flush=True)
 dump(A/'DIAGNOSTIC_INPUT_HASHES.json',dict(inputs=INPUTS,sources=SOURCES))

def target(c,kind,role,fold):
 ledger(action='derived_label_open',case=c,role=role,fold=fold,purpose=kind+' probe or clustering readout',path=str(Y/(c+'.npz')),slice_rows=meta(c,kind)['z_indices'])
 with np.load(Y/(c+'.npz')) as ar:return ar[kind+'_patch'],np.unpackbits(ar['truth'],axis=-1)[...,:512].astype(bool)

def features(c,kind):return np.load((BASE if kind=='base' else ROI)/(c+'.npy'),mmap_mode='r')
def evaluate(grids,c,kind,ths,role,fid):
 _,truth=target(c,kind,role,fid);mm=meta(c,kind);boxes=mm['boxes'] if kind=='base' else mm['rectangles'];counts=np.zeros((len(ths),3),np.int64);efp=np.zeros(len(ths),np.int64);efps=np.zeros(len(ths),np.int64);empty=np.zeros(len(ths),np.int64)
 for grid,box,gt in zip(grids,boxes,truth):
  field=inv(grid.reshape(28,28),box,kind)
  for j,t in enumerate(ths):
   pred=field>=t;counts[j]+=count(pred,gt);empty[j]+=not pred.any()
   if not gt.any():efp[j]+=int(pred.sum());efps[j]+=pred.any()
 return [dict(counts=co.tolist(),iou=metric(co)[0],dice=metric(co)[1],empty_gt_fp_pixels=int(fp),empty_gt_fp_slices=int(fs),empty_prediction_slices=int(ep),empty_gt_slices=int(sum(not g.any() for g in truth))) for co,fp,fs,ep in zip(counts,efp,efps,empty)]

def probes():
 for kind in ['base','roi']:
  arm='S0b' if kind=='base' else 'S0c'
  for fid in range(5):
   gate('probe '+arm+str(fid));out=A/'readouts'/f'{arm}_fold{fid}.json'
   if out.exists():continue
   held=sorted(FOLDS[str(fid)]);train=sorted(DEV-set(held));xs=[];ys=[]
   for c in train:
    y,_=target(c,kind,'fit',fid);y=y.ravel();pos=np.flatnonzero(y);neg=np.flatnonzero(~y);rng=np.random.RandomState(SEED+int(c.split('_')[1]));ix=np.concatenate([pos,rng.choice(neg,len(neg)//4,replace=False)]);xs.append(np.asarray(features(c,kind)).reshape(-1,768)[ix].astype(np.float32));ys.append(y[ix])
   X=np.concatenate(xs);y=np.concatenate(ys);del xs,ys;started=time.monotonic();model=LogisticRegression(C=1.,solver='lbfgs',max_iter=1000,tol=1e-5,random_state=SEED+fid)
   with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter('always',ConvergenceWarning);model.fit(X,y)
   del X,y
   if any(issubclass(w.category,ConvergenceWarning) for w in caught):
    dump(out,dict(arm=arm,fold=fid,status='FAILED convergence',n_iter=model.n_iter_.tolist()));break
   traincounts=[]
   for c in train:
    f=features(c,kind);grids=model.predict_proba(np.asarray(f).reshape(-1,768).astype(np.float32))[:,1].reshape(len(f),784);traincounts.append(evaluate(grids,c,kind,THRS,'threshold_selection',fid))
   scores=np.mean([[x['iou'] for x in cr] for cr in traincounts],axis=0);best=min(range(len(THRS)),key=lambda j:(-scores[j],abs(THRS[j]-.3),-THRS[j]));sel=A/'selections'/f'{arm}_fold{fid}.json';dump(sel,dict(threshold=THRS[best],training_cases=train,heldout_cases=held,training_iou_by_threshold=scores.tolist(),grid=THRS));sh=sha(sel);sel.with_suffix('.sha256').write_text(sh+'\n')
   output={}
   for c in held:
    gate('score '+arm+c);f=features(c,kind);grids=model.predict_proba(np.asarray(f).reshape(-1,768).astype(np.float32))[:,1].reshape(len(f),784);output[c]=evaluate(grids,c,kind,[THRS[best]],'heldout_scoring',fid)[0]
   dump(out,dict(arm=arm,fold=fid,status='complete',selection_sha256=sh,threshold=THRS[best],patients=output,n_iter=model.n_iter_.tolist(),seconds=time.monotonic()-started));print('PROBE_DONE',arm,fid,flush=True)

def conf_for(ids,c,role,fid,k):
 _,gt=target(c,'roi',role,fid);boxes=meta(c,'roi')['rectangles'];conf=np.zeros((k,2),np.int64);total=0
 for cl,box,g in zip(ids,boxes,gt):
  field=inv(cl.reshape(28,28),box,'roi','nearest',outside=k).astype(int);hist=np.bincount((field*2+g).ravel(),minlength=(k+1)*2).reshape(k+1,2);conf+=hist[:k];total+=int(g.sum())
 return conf,total

def clusters():
 for fid in range(5):
  held=sorted(FOLDS[str(fid)]);train=sorted(DEV-set(held));indices=[];offsets=[0]
  for c in train:
   b=np.load(ROI/(c+'_body.npy')).ravel();ix=np.flatnonzero(b);indices.append(ix);offsets.append(offsets[-1]+len(ix))
  rng=np.random.RandomState(20261111+1000*fid);sample=np.sort(rng.choice(offsets[-1],min(1000000,offsets[-1]),replace=False));parts=[]
  for i,c in enumerate(train):
   loc=sample[(sample>=offsets[i])&(sample<offsets[i+1])]-offsets[i];parts.append(np.asarray(features(c,'roi')).reshape(-1,768)[indices[i][loc]].astype(np.float32))
  X=np.concatenate(parts);del parts
  for k in [8,16,24,32]:
   gate('Kmeans '+str(fid)+' '+str(k));out=A/'readouts'/f'S0d_K{k}_fold{fid}.json'
   if out.exists():continue
   started=time.monotonic();model=KMeans(n_clusters=k,n_init=3,max_iter=100,tol=1e-4,algorithm='lloyd',random_state=20261111+1000*fid).fit(X)
   center=S/f'roi_fold{fid}_K{k}_centers.npy';np.save(center,model.cluster_centers_);cf=np.zeros((k,2),np.int64);total=0
   for c in train:
    f=features(c,'roi');ids=model.predict(np.asarray(f).reshape(-1,768).astype(np.float32)).reshape(len(f),784);cc,tt=conf_for(ids,c,'mapping_selection',fid,k);cf+=cc;total+=tt
   ratio=np.divide(cf[:,1],cf[:,0],out=np.full(k,np.inf),where=cf[:,0]!=0);order=sorted(range(k),key=lambda i:(-ratio[i],i));best=[];bestv=0.
   for j in range(1,k+1):
    sub=order[:j];v=cf[sub,1].sum()/(total+cf[sub,0].sum()) if total+cf[sub,0].sum() else 1.
    if v>bestv:bestv=float(v);best=sub.copy()
   sel=A/'selections'/f'S0d_K{k}_fold{fid}.json';dump(sel,dict(subset=best,train=train,heldout=held,training_pooled_iou=bestv,confusion=cf.tolist(),centers_sha256=sha(center),sample_seed=20261111+1000*fid,sample_size=len(X)));sh=sha(sel);sel.with_suffix('.sha256').write_text(sh+'\n');output={}
   for c in held:
    f=features(c,'roi');ids=model.predict(np.asarray(f).reshape(-1,768).astype(np.float32)).reshape(len(f),784);_,truth=target(c,'roi','heldout_scoring',fid);cnt=np.zeros(3,np.int64);fp=fs=ep=0
    for cl,box,gt in zip(ids,meta(c,'roi')['rectangles'],truth):
     pred=np.isin(inv(cl.reshape(28,28),box,'roi','nearest',outside=k).astype(int),best);cnt+=count(pred,gt);ep+=not pred.any()
     if not gt.any():fp+=int(pred.sum());fs+=pred.any()
    output[c]=dict(counts=cnt.tolist(),iou=metric(cnt)[0],dice=metric(cnt)[1],empty_gt_fp_pixels=fp,empty_gt_fp_slices=int(fs),empty_prediction_slices=int(ep))
   dump(out,dict(arm=f'S0d_K{k}',fold=fid,status='complete',patients=output,selection_sha256=sh,subset=best,seconds=time.monotonic()-started));print('KMEANS_DONE',fid,k,flush=True)
  del X

if __name__=='__main__':
 mode=sys.argv[1]
 if mode=='prepare':prepare()
 elif mode=='probes':probes()
 elif mode=='clusters':clusters()
