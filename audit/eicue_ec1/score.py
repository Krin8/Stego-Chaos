"""After global cue seal only: exact train200 oracle scores and Gate0 boundaries."""
from common import *
import common as environment
from types import SimpleNamespace
seal=read(OUT/'stage_a_seal.json');assert seal['labels_opened']==0
for n,h in seal['outputs'].items():assert sha(OUT/n)==h,n
ids=read('audit/eagle_diag/feature_plan.json')['anchors'];assert ids==seal['anchors'];records=read('audit/naming/image_records.json');meta=read('audit/improve/metadata.json')['records'];assert len(ids)==200 and len({records[i]['patient'] for i in ids})==16
for i in ids:assert records[i]['split']=='train' and i<1869 and '/train/labels/' in meta[i]['mask'] and records[i]['sample_id']==meta[i]['sample_id']
cues=dict(np.load(OUT/'cues.npz'));groups=dict(np.load(OUT/'groups.npz'));controls=dict(np.load(OUT/'reproduction.npz'));ns=dict(np=np,torch=torch,F=F,hashlib=hashlib,ROOT=ROOT,INPUTS=INPUTS,audit_environment=environment)
reuse('audit/eagle_fix/readout.py',['TrainTargets'],ns);reuse('src2/preprocessing.py',['inverse_grid'],ns);inverse=ns['inverse_grid'];reuse('src2/metrics.py',['scores','aggregate'],ns)
refscore=reuse('audit/scratch/forensics/common.py',['scores'],dict(np=np))['scores'];reuse('audit/eagle_diag/train_representations.py',['score_grids'],ns)
resident(ROOT/'audit/improve/scoring_masks_native.npy');targets=ns['TrainTargets'](records,meta);labels={};label_start=datetime.datetime.now(datetime.timezone.utc).isoformat()
try:
 for i in ids:labels[i]=targets[i]
finally:
 targets.stream.close();save('train_label_ledger.json',dict(started_utc=label_start,finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),seal_sha256_before_open=sha(OUT/'stage_a_seal.json'),distinct_train_rows=len(targets.identity['rows']),validation_label_rows_opened=0,purpose='Sealed cue readout and boundary scoring only; no fit/selection input',**targets.identity))
ns.update(ids=ids,records=records,target=labels,refscore=refscore);scoregrids=ns['score_grids'];shared={}
for name,g in dict(frozen_ref=controls['frozen_ref'],pilot_dense=controls['dense_groups'],**groups).items():shared[name]=scoregrids(g)
best={}
for name,g in dict(frozen_ref=controls['frozen_ref'],pilot_dense=controls['dense'],**cues).items():
 slices=[]
 for j,i in enumerate(ids):
  raw=inverse(g[j],records[i],mode='nearest',outside=8).astype(int);y=labels[i].astype(bool);counts=np.bincount(raw.ravel()*2+y.ravel(),minlength=18).reshape(9,2);s=max((refscore(counts,[c]) for c in range(8)),key=lambda x:x['iou']);pred=raw==s['clusters'][0];pb=pred&~ndi.binary_erosion(pred);yb=y&~ndi.binary_erosion(y);tol=2*records[i]['box'][2]/28
  if pb.any() and yb.any():bp=float((ndi.distance_transform_edt(~yb)[pb]<=tol).mean());br=float((ndi.distance_transform_edt(~pb)[yb]<=tol).mean());bf=2*bp*br/max(bp+br,1e-12)
  else:bf=0.
  slices.append(dict(index=i,patient=records[i]['patient'],region=s['clusters'][0],iou=s['iou'],precision=s['tp']/max(1,s['tp']+s['fp']),recall=s['tp']/max(1,s['tp']+s['fn']),boundary_f1=bf))
 patients={p:{m:float(np.mean([r[m] for r in slices if r['patient']==p])) for m in ['iou','precision','recall','boundary_f1']} for p in sorted({r['patient'] for r in slices})}
 best[name]=dict(slices=slices,patients=patients,mean={m:float(np.mean([v[m] for v in patients.values()])) for m in ['iou','precision','recall','boundary_f1']})
expected=read('audit/eicue_repair_ct/scores.json')['arms'];reproduction={}
for a,b in [('frozen_ref','frozen_ref'),('pilot_dense','dense')]:
 actual=[best[a]['mean']['iou'],shared[a]['per_patient']['optimal']['patient_summary']['pooled']['liver_iou']['mean']];wanted=[expected[b]['best_region_iou'],expected[b]['subset_iou']];errors=np.abs(np.array(actual)-wanted)*100;reproduction[a]=dict(actual=actual,expected=wanted,error_pp=errors)
 if np.max(errors)>1e-6:save('SCORE_REPRODUCTION_FAILED.json',reproduction);raise RuntimeError('Control scoring mismatch: STOP')
stab={r['arm']:r for r in read(OUT/'stability.json')};patients=sorted(shared['frozen_ref']['per_patient']['optimal']['patients']);indices=np.random.default_rng(20261106).integers(0,16,(10000,16));rows=[]
for name in groups:
 graph,identity=name.split('_');sc=shared[name];values=sc['per_patient']['optimal']['patients'];reference=shared['frozen_ref']['per_patient']['optimal']['patients'];delta=np.array([values[p]['pooled']['liver_iou']-reference[p]['pooled']['liver_iou'] for p in patients]);s=stab[name];e0=stab['E0_'+identity];iou=sc['per_patient']['optimal']['patient_summary']['pooled']['liver_iou']['mean'];checks=dict(shared_iou=iou*100>=67.42,sign_ari=s['sign_mean']>=.99,augmentation=s['augmentation_mean']>=e0['augmentation_mean'])
 rows.append(dict(arm=name,shared_group_iou=iou,best_region=best[graph]['mean'],global_subset=sc['optimal']['clusters'],paired_delta_pp=float(delta.mean()*100),paired_ci99_pp=np.quantile(delta[indices].mean(1)*100,[.005,.995]),patients_improved=int((delta>0).sum()),patient_deltas_pp={p:float(d*100) for p,d in zip(patients,delta)},sign_ari=s['sign_mean'],augmentation_ari=s['augmentation_mean'],E0_augmentation_ari=e0['augmentation_mean'],advances=all(checks.values()),checks=checks))
save('scores.json',dict(rows=rows,reproduction=reproduction,reference=dict(best=best['frozen_ref']['mean'],shared_iou=shared['frozen_ref']['per_patient']['optimal']['patient_summary']['pooled']['liver_iou']['mean']),bootstrap_seed=20261106,resamples=10000,patients=patients,labels='Only train200, same-sample oracle diagnostic; validation closed'))
save('shared_scores.json',shared);save('region_scores.json',best)
print('SCORING COMPLETE',[(r['arm'],r['shared_group_iou'],r['advances']) for r in rows],flush=True)
