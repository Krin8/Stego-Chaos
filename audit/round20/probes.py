from common import *
import torch,warnings
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits
threadpool_limits(4);torch.set_num_threads(4)
BASE=V/'features_third';ROI=Path.home()/'stego_scratch/round17/roi_features'
reuse(R/'audit/final_pipeline_n3/segment_ct.py',['inverse_grid'],globals())
# Verbatim crop/inverse adapters from the frozen diagnostic; no module side effects.
reuse(R/'audit/round17/diagnostics.py',['crop','inv'],globals())
def root(kind):return BASE if kind=='base' else ROI
def meta(c,kind):return json.loads((root(kind)/(c+'.json')).read_text())
def features(c,kind):return np.load(root(kind)/(c+'.npy'),mmap_mode='r')
def prepare():
 manifest=json.loads((V/'stageA/stageA_manifest.json').read_text());assert sha(V/'stageA/stageA_manifest.json')=='9b58ddcd913f6bfc4ee42b6d5799568eef909b9e6cbf94f86009d847a5866b69'
 roi_manifest=json.loads((R/'audit/round17/ROI_EXTRACTION_MANIFEST.json').read_text());inputs={};start=time.monotonic()
 for i,c in enumerate(sorted(DEV)):
  gate('teacher target '+c)
  for kind in ['base','roi']:
   mm=meta(c,kind)
   for suffix in ['.npy','.json']:
    p=root(kind)/(c+suffix);h=sha(p)
    expected=manifest['feature_outputs_sha256'][str(p)] if kind=='base' else (roi_manifest['receipts'][p.name] if suffix=='.json' else mm['hashes'][p.name])
    assert h==expected,(c,kind,suffix);inputs[str(p)]=h
  out=S/'teacher_targets'/(c+'.npz')
  if not out.exists():
   pred=masks(c);values={}
   for kind in ['base','roi']:
    mm=meta(c,kind);zs=mm['z_indices'];boxes=mm['boxes'] if kind=='base' else mm['rectangles']
    values[kind]=np.stack([np.stack([F.adaptive_avg_pool2d(torch.from_numpy(crop(g.astype(np.float32),box,kind))[None,None],(28,28))[0,0].numpy()>=.5 for g,box in zip(pred[oi,zs],boxes)]) for oi in range(2)]).reshape(2,len(zs),784)
   out.parent.mkdir(exist_ok=True)
   with out.with_suffix('.partial').open('wb') as f:np.savez_compressed(f,**values)
   os.replace(out.with_suffix('.partial'),out)
  inputs[str(out)]=sha(out);print('TARGET',i+1,c,flush=True)
 dump(A/'PROBE_INPUT_HASHES.json',dict(inputs=inputs,seconds=time.monotonic()-start,label_opens=0))
def fit(kind,fold,oi):
 gate('fit '+kind+str(fold)+ORGS[oi]);p=S/'probe_models'/f'{kind}_{fold}_{ORGS[oi]}.npz';p.parent.mkdir(exist_ok=True)
 if p.exists():return
 train=sorted(DEV-set(FOLDS[str(fold)]));xs=[];ys=[];start=time.monotonic()
 for c in train:
  gate('load teacher features '+c)
  with np.load(S/'teacher_targets'/(c+'.npz')) as z:y=z[kind][oi].ravel()
  pos=np.flatnonzero(y);neg=np.flatnonzero(~y);rng=np.random.RandomState(SEED+int(c.split('_')[1]));ix=np.concatenate([pos,rng.choice(neg,len(neg)//4,replace=False)])
  xs.append(np.asarray(features(c,kind)).reshape(-1,768)[ix].astype(np.float32));ys.append(y[ix])
 X=np.concatenate(xs);y=np.concatenate(ys);del xs,ys;loaded=time.monotonic();m=LogisticRegression(C=1.,solver='lbfgs',max_iter=1000,tol=1e-5,random_state=SEED+fold)
 with warnings.catch_warnings(record=True) as caught:
  warnings.simplefilter('always',ConvergenceWarning);m.fit(X,y)
 converged=not any(issubclass(w.category,ConvergenceWarning) for w in caught)
 rec=dict(kind=kind,fold=fold,organ=ORGS[oi],n=len(y),fit_seconds=time.monotonic()-loaded,seconds=time.monotonic()-start,n_iter=m.n_iter_.tolist(),converged=converged,training_cases=train,label_opens=0)
 dump(p.with_suffix('.json'),rec)
 if not converged:raise RuntimeError('STOP arm: convergence failed '+str(p))
 np.savez(p,coef=m.coef_,intercept=m.intercept_,classes=m.classes_);dump(p.with_suffix('.seal.json'),dict(sha256=sha(p),metadata_sha256=sha(p.with_suffix('.json'))));print('FIT',rec,flush=True)
def benchmark():
 prepare();fit('base',0,0)
 rec=json.loads((S/'probe_models/base_0_liver.json').read_text());projected=rec['seconds']*20
 dump(A/'PROBE_TIMING.json',dict(first_full_fold=rec,projected_fit_hours=projected/3600,scoring_and_threshold_time_UNVERIFIED=True))
 if projected>21600:raise RuntimeError('STOP: projected probe fits exceed 6 hours; approval required')
if __name__=='__main__':benchmark()
