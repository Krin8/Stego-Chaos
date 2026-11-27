from common import *
R=guard(labels=True);start=now();seal=read(OUT/'STAGE_A_SEAL.json')
for p,h in seal['files'].items():assert sha(OUT/p)==h,p
# The first label metadata access happens only after successful seal verification.
labels={r['sample_id']:r for r in read(MRI/'phase0_label_records.json')};organs=['liver','right_kidney','left_kidney','spleen'];codes=[63,126,189,252];rows=[]
for seq,mode in [('T1DUAL','original'),('T2SPIR','repaired')]:
 d=OUT/seq;rr=read(d/'records.json');old=ROOT/'audit/round5/phaseB/mri'/seq/mode;arrays={}
 for a in ['M1','M2','M3']:
  for v in ['V12','B12']:
   for k in ['hard','soft_f1']:arrays[a+'-'+v,k]=np.load(d/(a+'-'+v)/(k+'.npy'),mmap_mode='r')
 for ref,v in [('R0a','B12'),('R0b','V12')]:
  for k in ['hard','soft_f1']:arrays[ref,k]=np.load(old/v/('N1_'+k+'.npy'),mmap_mode='r')
 counts={};slices={}
 for i,r in enumerate(rr):
  h,w=r['shape'];y=np.array(Image.open(labels[r['sample_id']]['mask']));assert y.shape==(h,w);gt=np.stack([y==c for c in codes])
  for (arm,kind),arr in arrays.items():
   pred=np.unpackbits(arr[i],axis=1).reshape(4,320,320)[:,:h,:w].astype(bool);tp=(pred&gt).sum((1,2));fp=(pred&~gt).sum((1,2));fn=(~pred&gt).sum((1,2));c=np.stack([tp,fp,fn],1)
   for oi,o in enumerate(organs):
    key=(arm,kind,r['patient_id'],o);counts.setdefault(key,np.zeros(3,np.int64));counts[key]+=c[oi];t,p,n=map(int,c[oi]);slices.setdefault(key,[]).append([t/(t+p+n) if t+p+n else 1,2*t/(2*t+p+n) if 2*t+p+n else 1])
 for (a,k,p,o),(tp,fp,fn) in counts.items():
  sl=np.array(slices[a,k,p,o]);rows.append(dict(sequence=seq,arm=a,kind=k,patient=p,organ=o,slices=len(sl),tp=int(tp),fp=int(fp),fn=int(fn),iou=float(tp/max(1,tp+fp+fn)),dice=float(2*tp/max(1,2*tp+fp+fn)),mean_slice_iou=float(sl[:,0].mean()),mean_slice_dice=float(sl[:,1].mean())))
 print('SCORED',seq,flush=True)
summ=[];contrasts=[];source_diffs=[]
def bootstrap(a,b):
 delta=np.array(a)-np.array(b);rng=np.random.default_rng(20261012);boot=delta[rng.integers(0,len(delta),size=(10000,len(delta)))].mean(1)*100
 return dict(mean_points=float(delta.mean()*100),ci99=np.percentile(boot,[.5,99.5]).tolist())
for seq in ['T1DUAL','T2SPIR']:
 for scope in ['all20','val4']:
  for kind in ['soft_f1','hard']:
   for o in organs:
    part=[r for r in rows if r['sequence']==seq and r['organ']==o and r['kind']==kind and (scope=='all20' or r['patient'] in ['5','8','38','39'])];by={a:sorted([r for r in part if r['arm']==a],key=lambda r:int(r['patient'])) for a in sorted({r['arm'] for r in part})}
    for a,rr in by.items():
     s=dict(sequence=seq,scope=scope,kind=kind,organ=o,arm=a,n=len(rr),abstention=False if a.startswith('M') else None)
     for metric in ['iou','dice','mean_slice_iou','mean_slice_dice']:
      v=np.array([r[metric] for r in rr])*100;s[metric]=dict(mean=float(v.mean()),sd=float(v.std(ddof=1)),min=float(v.min()),max=float(v.max()))
     s['worst3']=[dict(patient=r['patient'],iou=r['iou']*100) for r in sorted(rr,key=lambda r:(r['iou'],int(r['patient'])))[:3]];summ.append(s)
     if a.startswith('M'):
      for ref in ['R0a','R0b']:
       assert [r['patient'] for r in rr]==[r['patient'] for r in by[ref]]
       contrasts.append(dict(sequence=seq,scope=scope,kind=kind,organ=o,arm=a,reference=ref,**{metric:bootstrap([r[metric] for r in rr],[r[metric] for r in by[ref]]) for metric in ['iou','dice']}))
    for a in ['M1','M2','M3']:source_diffs.append(dict(sequence=seq,scope=scope,kind=kind,organ=o,arm=a,contrast='V12 minus B12',**{metric:bootstrap([r[metric] for r in by[a+'-V12']],[r[metric] for r in by[a+'-B12']]) for metric in ['iou','dice']}))
dump(OUT/'RESULTS.json',dict(rows=rows,summary=summ,reference_contrasts=contrasts,source_contrasts=source_diffs,bootstrap_seed=20261012,resamples=10000,status='exploratory'))
dump(OUT/'stageB_label_ledger.json',dict(start=start,finish=now(),seal_sha256=sha(OUT/'STAGE_A_SEAL.json'),reads=R,usage='Patient-pooled and mean-slice scoring only; no fitting, naming or choices'))
