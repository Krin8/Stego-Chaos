from probes import *
from scipy.special import expit
def evaluate_teacher(grids,c,kind,oi):
 mm=meta(c,kind);boxes=mm['boxes'] if kind=='base' else mm['rectangles'];gt=masks(c)[oi,mm['z_indices']];co=np.zeros((len(THRS),3),np.int64)
 for grid,box,g in zip(grids,boxes,gt):
  field=inv(grid.reshape(28,28),box,kind)
  for j,t in enumerate(THRS):co[j]+=counts(field>=t,g)
 return [dict(counts=x.tolist(),**met(x)) for x in co]
def unit(kind,fold,oi):
 out=A/'probe_selections'/f'{kind}_{fold}_{ORGS[oi]}.json'
 if out.exists():return
 fit(kind,fold,oi);mp=S/'probe_models'/f'{kind}_{fold}_{ORGS[oi]}.npz'
 with np.load(mp) as z:coef=z['coef'][0];intercept=z['intercept'][0]
 train=sorted(DEV-set(FOLDS[str(fold)]));held=sorted(FOLDS[str(fold)]);scores=[];files={};start=time.monotonic();timed=False
 for i,c in enumerate(train+held):
  gate('probe readout '+kind+ORGS[oi]+c);t=time.monotonic();f=features(c,kind);grids=expit(np.asarray(f).reshape(-1,768).astype(np.float32)@coef+intercept).reshape(len(f),784)
  if c in train:scores.append(evaluate_teacher(grids,c,kind,oi))
  else:
   p=S/'probe_predictions'/kind/ORGS[oi]/(c+'.npy');p.parent.mkdir(parents=True,exist_ok=True);np.save(p,grids.astype(np.float32));files[str(p)]=sha(p)
  if not timed:
   seconds=time.monotonic()-t;projection=seconds*128*20
   dump(A/'PROBE_READOUT_TIMING.json',dict(case=c,seconds=seconds,projected_readout_hours=projection/3600,fit_hours=json.loads((A/'PROBE_TIMING.json').read_text())['projected_fit_hours']))
   if projection+json.loads((A/'PROBE_TIMING.json').read_text())['projected_fit_hours']*3600>21600:raise RuntimeError('STOP full probe projection exceeds6h')
   timed=True
 means=np.mean([[x['iou'] for x in rows] for rows in scores],axis=0);best=min(range(len(THRS)),key=lambda j:(-means[j],abs(THRS[j]-.3),-THRS[j]))
 dump(out,dict(kind=kind,fold=fold,organ=ORGS[oi],threshold=THRS[best],training_cases=train,heldout_cases=held,teacher_agreement_by_threshold=means.tolist(),threshold_grid=THRS,edge=best in [0,len(THRS)-1],model_sha256=sha(mp),predictions=files,seconds=time.monotonic()-start,GT_label_opens=0));out.with_suffix('.sha256').write_text(sha(out)+'\n');print('PROBE_UNIT',kind,fold,ORGS[oi],THRS[best],flush=True)
def run():
 start=time.monotonic()
 for kind in ['base','roi']:
  for fold in range(5):
   for oi in range(2):
    unit(kind,fold,oi)
    if time.monotonic()-start>21600:raise RuntimeError('STOP probe elapsed exceeds6h')
 sels={str(p):sha(p) for p in sorted((A/'probe_selections').glob('*.json'))};assert len(sels)==20
 dump(A/'PROBE_MANIFEST.json',dict(selections=sels,GT_labels_used_for_fit_or_selection=0,declaration_sha256=sha(A/'DECLARED.md')));(A/'PROBE_MANIFEST.sha256').write_text(sha(A/'PROBE_MANIFEST.json')+'\n');print('PROBES_SEALED',flush=True)
if __name__=='__main__':run()
