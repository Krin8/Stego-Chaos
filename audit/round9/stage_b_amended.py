from v31_amended import *
from collections import defaultdict
RUN=OUT/'amended';R=guard(True);started=now();seal=read(OUT/'STAGE_A_SEAL_AMENDED.json')
assert all(sha(OUT/n)==h for n,h in seal['files'].items());assert all(sha(n)==h for n,h in seal['reused'].items())
from data import CHAOS
masks={r['sample_id']:r['mask'] for r in read(MRI/'phase0_label_records.json')};masks.update({r['sample_id']:r['mask'] for r in read(ROOT/'audit/improve/metadata.json')['records']})
rows=[];slices=[]
def metric(c,empty=0):
 tp,fp,fn=map(int,c);return [tp/(tp+fp+fn) if tp+fp+fn else empty,2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else empty]

def stat(v):
 v=np.asarray(v)*100;return dict(mean=float(v.mean()),sd=float(v.std(ddof=1)),min=float(v.min()),max=float(v.max()))

def score_group(seq,res,rr,arrays,size,group):
 counts={};means={}
 for i,r in enumerate(rr):
  pid=str(r.get('patient',r.get('patient_id')));y=np.array(CHAOS._load_mask(masks[r['sample_id']],'CT')) if seq=='CT' else np.array(Image.open(masks[r['sample_id']]))
  h,w=r['shape'];assert y.shape==(h,w);codes=[1] if seq=='CT' else [63,126,189,252]
  truth=[y==c for c in codes];small=[resize224(t).astype(bool) for t in truth]
  for arm,arr in arrays.items():
   bits=np.stack([a[i] for a in arr]) if isinstance(arr,list) else arr[i];pred=np.unpackbits(bits,axis=-1).reshape(2,4,size,size)[:,:,:h,:w].astype(bool)
   for k,kind in enumerate(['hard','F1']):
    for oi,o in enumerate(['liver'] if seq=='CT' else ORGANS):
     for scale in ['native','224']:
      p=pred[k,oi] if scale=='native' else resize224(pred[k,oi]).astype(bool);gt=truth[oi] if scale=='native' else small[oi];c=np.array([(p&gt).sum(),(p&~gt).sum(),(~p&gt).sum()],np.int64);key=(arm,kind,scale,o,pid);counts.setdefault(key,np.zeros(3,np.int64));counts[key]+=c;m=metric(c,empty=1);means.setdefault(key,[]).append(m)

 for (arm,kind,scale,o,pid),c in counts.items():
  m=metric(c);ms=np.mean(means[arm,kind,scale,o,pid],axis=0);rrp=[r for r in rr if str(r.get('patient',r.get('patient_id')))==pid]
  rows.append(dict(group=group,sequence=seq,input=res,arm=arm,kind=kind,scale=scale,organ=o,patient=pid,split=rrp[0]['split'],slices=len(rrp),tp=int(c[0]),fp=int(c[1]),fn=int(c[2]),iou=m[0],dice=m[1],mean_slice_iou=float(ms[0]),mean_slice_dice=float(ms[1])))
refs=read(RUN/'REFERENCES.json');groups=read(RUN/'GROUPS.json')
for group,meta in groups.items():
 dest=RUN/group;rr=read(dest/'records.json');arrays={a:np.load(d['path'],mmap_mode='r') for a,d in read(dest/'index.json').items()}
 for a,d in refs[group].items():arrays[a]=np.load(d['path'],mmap_mode='r') if d['kind']=='packed' else [np.load(d[k],mmap_mode='r') for k in ['hard','soft_f1']]
 score_group(meta['sequence'],meta['resolution'],rr,arrays,meta['size'],group);print('SCORED',group,flush=True)
dump(RUN/'PATIENT_RESULTS.json',rows)
fields=['iou','dice','mean_slice_iou','mean_slice_dice'];summary=[]
for key in sorted({(r['group'],r['arm'],r['kind'],r['scale'],r['organ']) for r in rows}):
 sub=[r for r in rows if (r['group'],r['arm'],r['kind'],r['scale'],r['organ'])==key]
 summary.append(dict(group=key[0],arm=key[1],kind=key[2],scale=key[3],organ=key[4],metrics={f:stat([r[f] for r in sub]) for f in fields}))
dump(RUN/'GRID_SUMMARY.json',summary)

def bootstrap_difference(a,b):
 d=100*(np.array(a)-np.array(b));rng=np.random.default_rng(20261015);v=d[rng.integers(0,len(d),(10000,len(d)))].mean(1);lo,hi=np.percentile(v,[.5,99.5]);return dict(gain_points=float(d.mean()),ci99=[float(lo),float(hi)],includes_zero=bool(lo<=0<=hi))
def cell(s,t,mode='base'):return f'{mode}_s{s:g}_t{t:g}'
def tie_key(c):
 s,t=c;return (abs([.5,1,2].index(s)-1)+abs([.4,.5,.6].index(t)-1),-s,-t)
cells=sorted([(s,t) for s in [.5,1.,2.] for t in [.4,.5,.6]],key=tie_key);folds=read(RUN/'FOLDS.json');cv={};frozen={}
for seq in ['CT','T1DUAL','T2SPIR']:
 group=seq+'_448';organs=['liver'] if seq=='CT' else ORGANS
 sub=[r for r in rows if r['group']==group and r['kind']=='F1' and r['scale']=='native']
 by={(r['arm'],r['patient'],r['organ']):r for r in sub};patients=sorted({r['patient'] for r in sub},key=int)
 objective=lambda c,p:float(np.mean([by[cell(*c),p,o]['iou'] for o in organs]))
 choose=lambda pp:max(cells,key=lambda c:float(np.mean([objective(c,p) for p in pp])))
 allsetting=choose(patients);foldchoices=[];patientchoices={}
 for fold in folds[seq]:
  setting=choose(fold['train']);foldchoices.append(dict(**fold,scale_multiplier=setting[0],threshold=setting[1],train_objective=float(np.mean([objective(setting,p) for p in fold['train']]))))
  for p in fold['test']:patientchoices[p]=setting
 tuned=[objective(patientchoices[p],p) for p in patients];default=[objective((1.,.5),p) for p in patients];gain=bootstrap_difference(tuned,default);different=sum((f['scale_multiplier'],f['threshold'])!=allsetting for f in foldchoices)
 passes=gain['gain_points']>=2.0 and gain['ci99'][0]>0 and different<3;setting=allsetting if passes else (1.,.5)
 frozen[seq]=dict(scale_multiplier=setting[0],threshold=setting[1],input=448,mode='base',adopted_tuning=bool(passes))
 oof=[]
 for p in patients:
  for o in organs:
   a=by[cell(*patientchoices[p]),p,o];b=by[cell(1.,.5),p,o];oof.append(dict(patient=p,organ=o,selected_scale=patientchoices[p][0],selected_threshold=patientchoices[p][1],tuned={f:a[f] for f in fields},default={f:b[f] for f in fields}))
 cv[seq]=dict(all20_selected=dict(scale_multiplier=allsetting[0],threshold=allsetting[1]),frozen=frozen[seq],folds=foldchoices,folds_differing_from_all20=different,instability=different>=3,any_fold_variation=len({(f['scale_multiplier'],f['threshold']) for f in foldchoices})>1,gate=gain,gate_pass=bool(passes),oof_patient_objective=dict(patient_ids=patients,tuned=tuned,default=default),oof_organ_rows=oof,outer_objective=stat(tuned),default_objective=stat(default),in_sample_selected_objective=stat([objective(allsetting,p) for p in patients]),in_sample_frozen_objective=stat([objective(setting,p) for p in patients]))
dump(RUN/'NESTED_CV.json',cv)
# Settings chosen solely by the declared StageB objective/gate; PartE has not executed.
dump(OUT/'FROZEN_V31.json',dict(wording='label-free inference with label-assisted development choices',settings=frozen,grid_size=9,selection_seed=20261015,stageA_seal_sha256=sha(OUT/'STAGE_A_SEAL_AMENDED.json'),amendment_sha256=sha(OUT/'DECLARED_AMENDMENT.md'),words=WORDS,prompts={seq:{v:prompts(seq,v) for v in ['base','P1','P2','P3']} for seq in frozen},logit_scale=read(RUN/'stageA_checks.json')['logit_scale'],weights_sha256='52cc993c5c5ff962bd0c60931874bc001e7e9b41666a385530f4a036294576be',inference_source_sha256=sha(OUT/'v31_amended.py'),common_source_sha256=sha(OUT/'common.py')))
comparisons=[];reported=[]
for group,meta in groups.items():
 seq=meta['sequence'];allc=cv[seq]['all20_selected'];fc=frozen[seq]
 labels={'V3-base':'V3-base','V3-shift':'V3-shift','V3.1-base default':cell(1,.5),'V3.1-base tuned':cell(allc['scale_multiplier'],allc['threshold']),'V3.1-base frozen':cell(fc['scale_multiplier'],fc['threshold']),'V3.1-shift default':cell(1,.5,'shift'),'V3.1-shift frozen':cell(fc['scale_multiplier'],fc['threshold'],'shift')}
 for kind in ['hard','F1']:
  for scale in ['native','224']:
   for o in (['liver'] if seq=='CT' else ORGANS):
    sub=[r for r in rows if r['group']==group and r['kind']==kind and r['scale']==scale and r['organ']==o];pids=sorted({r['patient'] for r in sub},key=int);by={(r['arm'],r['patient']):r for r in sub}
    for name,arm in labels.items():
     reported.append(dict(group=group,kind=kind,scale=scale,organ=o,name=name,cell=arm,metrics={f:stat([by[arm,p][f] for p in pids]) for f in fields}))
     if name.startswith('V3.1'):comparisons.append(dict(group=group,kind=kind,scale=scale,organ=o,name=name,reference='V3-base',metrics={f:bootstrap_difference([by[arm,p][f] for p in pids],[by['V3-base',p][f] for p in pids]) for f in fields}))
dump(RUN/'COMPARISONS.json',dict(reported=reported,contrasts=comparisons));dump(RUN/'stageB_scoring_ledger.json',dict(started=started,finished=now(),reads=R,usage='declared nested selection, freeze gate and scoring only; PartE not yetrun',seal_sha256=sha(OUT/'STAGE_A_SEAL_AMENDED.json')))
print('STAGE_B_COMPLETE',flush=True)
