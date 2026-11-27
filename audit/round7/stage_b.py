from common import *
from scipy.optimize import linear_sum_assignment
R=guard(labels=True);started=now();seal=read(OUT/'STAGE_A_SEAL.json');assert all(sha(OUT/p)==h for p,h in seal['files'].items());assert all(sha(p)==h for p,h in read(OUT/'MRI_INPUT_HASHES.json').items())
# Labels are opened only after verification of the shared StageA seal.
from data import CHAOS
rr=read(OUT/'records.json');meta=read(ROOT/'audit/improve/metadata.json');labels={r['sample_id']:r['mask'] for r in meta['records']};rows=[];slicerows=[]
def metrics(tp,fp,fn,empty=0):return [tp/(tp+fp+fn) if tp+fp+fn else empty,2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else empty]
def stat(a):
 a=np.asarray(a)*100
 return dict(mean=float(a.mean()),sd=float(a.std(ddof=1)),min=float(a.min()),max=float(a.max()))
def boot(a,b):
 delta=(np.array(a)-np.array(b))*100;rng=np.random.default_rng(20261013);v=delta[rng.integers(0,len(delta),size=(10000,len(delta)))].mean(1);lo,hi=np.percentile(v,[.5,99.5]);return dict(delta=float(delta.mean()),ci99=[float(lo),float(hi)],status='not distinguishable' if lo<=0<=hi else 'distinguishable')
for res in [224,448]:
 d=OUT/f'CT_{res}';ids=read(d/'metadata.json')['test_indices'];arrays={'M1-V12':np.load(d/'M1_V12.npy',mmap_mode='r')};fits={}
 for s in range(3):arrays[f'K8-V12-s{s}']=np.load(d/f'k8_s{s}/predictions.npy',mmap_mode='r');fits[f'K8-V12-s{s}']=read(d/f'k8_s{s}/fit.json')
 counts={};sl={}
 for j,i in enumerate(ids):
  r=rr[i];y=np.array(CHAOS._load_mask(labels[r['sample_id']],'CT'));assert np.isin(y,[0,1]).all();y=y.astype(bool)
  for arm,arr in arrays.items():
   ps=np.unpackbits(arr[j],axis=1).reshape(2,512,512).astype(bool)
   for ki,kind in enumerate(['hard','F1']):
    for scoring in ['512','224']:
     p=ps[ki] if scoring=='512' else resize224(ps[ki]).astype(bool);gt=y if scoring=='512' else resize224(y).astype(bool);c=np.array([(p&gt).sum(),(p&~gt).sum(),(~p&gt).sum()],np.int64);key=(arm,kind,scoring,str(r['patient']));counts.setdefault(key,np.zeros(3,np.int64));counts[key]+=c;m=metrics(*map(int,c),empty=1);sl.setdefault(key,[]).append(m);slicerows.append(dict(input=res,arm=arm,kind=kind,scoring=scoring,sample_id=r['sample_id'],patient=str(r['patient']),iou=m[0],dice=m[1],tp=int(c[0]),fp=int(c[1]),fn=int(c[2])))
 for (arm,kind,scoring,pid),c in counts.items():
  m=metrics(*map(int,c));a=np.array(sl[arm,kind,scoring,pid]);rows.append(dict(input=res,arm=arm,kind=kind,scoring=scoring,patient=pid,slices=len(a),tp=int(c[0]),fp=int(c[1]),fn=int(c[2]),pooled_iou=m[0],pooled_dice=m[1],mean_slice_iou=float(a[:,0].mean()),mean_slice_dice=float(a[:,1].mean()),abstained= fits[arm]['N3'] is None if arm in fits else False))
print('CT_SCORED',flush=True)
cts=[];contr=[];fields=['pooled_iou','pooled_dice','mean_slice_iou','mean_slice_dice']
for res in [224,448]:
 for kind in ['hard','F1']:
  for scoring in ['512','224']:
   subset=[r for r in rows if (r['input'],r['kind'],r['scoring'])==(res,kind,scoring)];pids=sorted({r['patient'] for r in subset},key=int);by={a:[next(r for r in subset if r['arm']==a and r['patient']==p) for p in pids] for a in sorted({r['arm'] for r in subset})};by['K8-V12-seedmean']=[dict(patient=p,**{f:float(np.mean([by[f'K8-V12-s{s}'][j][f] for s in range(3)])) for f in fields}) for j,p in enumerate(pids)]
   for arm,rs in by.items():
    cts.append(dict(input=res,kind=kind,scoring=scoring,arm=arm,patients=rs,**{f:stat([r[f] for r in rs]) for f in fields}))
    if arm!='M1-V12':contr.append(dict(input=res,kind=kind,scoring=scoring,reference=arm,patients=pids,**{f:boot([r[f] for r in by['M1-V12']],[r[f] for r in rs]) for f in fields}))
dump(OUT/'CT_RESULTS.json',dict(rows=rows,summary=cts,contrasts=contr,slices=slicerows,bootstrap_seed=20261013,resamples=10000))
# MRI confusion of sealed Round6 masks, with user-approved scoring-only overlap resolution.
r6=ROOT/'audit/round6_mri';labelmeta={r['sample_id']:r for r in read(MRI/'phase0_label_records.json')};mris=[]
for seq in ['T1DUAL','T2SPIR']:
 d=r6/seq;records=read(d/'records.json');arr={k:np.load(d/'M1-V12'/(k+'.npy'),mmap_mode='r') for k in ['hard','soft_f1']};prob=np.load(d/'M1-V12/organ_probabilities.npy',mmap_mode='r');confs={k:np.zeros((5,5),np.int64) for k in arr};diag={k:dict(overlap_pixels=0,tied_overlap_pixels=0,RK_truth=0,RK_in_liver=0) for k in arr};per={}
 for i,r in enumerate(records):
  h,w=r['shape'];y=np.array(Image.open(labelmeta[r['sample_id']]['mask']));truth=np.full((h,w),4,np.int64)
  for j,c in enumerate([63,126,189,252]):truth[y==c]=j
  pp=np.stack([inverse_grid(prob[i,:,:,j],r,'bilinear',0) for j in [0,2,2,1]])
  for kind,a in arr.items():
   pred=np.unpackbits(a[i],axis=1).reshape(4,320,320)[:,:h,:w].astype(bool);num=pred.sum(0);weighted=np.where(pred,pp,-np.inf);resolved=weighted.argmax(0);resolved[num==0]=4;cm=np.bincount((truth*5+resolved).ravel(),minlength=25).reshape(5,5);confs[kind]+=cm;key=(kind,r['patient_id']);per.setdefault(key,np.zeros((5,5),np.int64));per[key]+=cm
   diag[kind]['overlap_pixels']+=int((num>1).sum());diag[kind]['tied_overlap_pixels']+=int(((num>1)&((weighted==weighted.max(0)).sum(0)>1)).sum());diag[kind]['RK_truth']+=int((truth==1).sum());diag[kind]['RK_in_liver']+=int(((truth==1)&pred[0]).sum())
 for kind,cm in confs.items():
  info=diag[kind];mris.append(dict(sequence=seq,kind=kind,classes=['liver','right_kidney','left_kidney','spleen','other'],confusion=cm.tolist(),row_percent=(100*cm/np.maximum(cm.sum(1,keepdims=True),1)).tolist(),right_kidney_to_liver=float(cm[1,0]/max(1,cm[1].sum())),direct_RK_liver_overlap=float(info['RK_in_liver']/max(1,info['RK_truth'])),**info,patient_confusions={p:c.tolist() for (k,p),c in per.items() if k==kind}))
print('MRI_CONFUSION_SCORED',flush=True);dump(OUT/'MRI_CONFUSION.json',mris)
# All Round6 rows: new patient bootstrap versus R0b; invalid B12 text controls descriptive only.
r6manifest=read(r6/'FINAL_MANIFEST.json');assert sha(r6/'RESULTS.json')==r6manifest['files']['RESULTS.json'];prior=read(r6/'RESULTS.json');stats=[]
for summary in prior['summary']:
 seq,arm,organ,kind,scope=[summary[k] for k in ['sequence','arm','organ','kind','scope']];rs=sorted([r for r in prior['rows'] if all(r[k]==summary[k] for k in ['sequence','arm','organ','kind']) and (scope=='all20' or r['patient'] in ['5','8','38','39'])],key=lambda r:int(r['patient']));bs=sorted([r for r in prior['rows'] if r['arm']=='R0b' and all(r[k]==summary[k] for k in ['sequence','organ','kind']) and (scope=='all20' or r['patient'] in ['5','8','38','39'])],key=lambda r:int(r['patient']));assert [r['patient'] for r in rs]==[r['patient'] for r in bs];invalid=arm in ['M1-B12','M2-B12','M3-B12'];out=dict(sequence=seq,arm=arm,organ=organ,kind=kind,scope=scope,role='invalid-baseline descriptive control' if invalid else 'primary reference' if arm=='R0b' else 'comparison vs R0b',patients=rs,metrics={})
 for metric in ['iou','dice','mean_slice_iou','mean_slice_dice']:
  out['metrics'][metric]=dict(summary=stat([r[metric] for r in rs]),contrast=None if invalid or arm=='R0b' else boot([r[metric] for r in rs],[r[metric] for r in bs]))
 stats.append(out)
dump(OUT/'ROUND6_STATS.json',stats)
# T1 baseline provenance: existing artifacts only, no new fitting or prediction arm.
old_scores=read(MRI/'scores.json');historical=[]
for scope in ['transductive','inductive']:
 row=next(r for r in old_scores if r['sequence']=='T1DUAL' and r['scope']==scope and r['k']==8 and r['seed']==0 and r['method']=='soft_f1' and r['scale']=='native' and r['organ']=='liver');folder=MRI/'T1DUAL'/f'{scope}_k8_s0';historical.append(dict(scope=scope,score=row,fit=read(folder/'fit.json'),naming=read(folder/'naming.json')))
a=np.load(MRI/'T1DUAL/features.npy',mmap_mode='r');b=np.load(ROOT/'audit/round5/phaseB/mri/T1DUAL/original/B12_features.npy',mmap_mode='r');maximum=0.;sq=0.;n=0;rounded=True
for i in range(len(a)):
 x=np.asarray(a[i],np.float32);y=np.asarray(b[i],np.float32);maximum=max(maximum,float(np.max(np.abs(x-y))));sq+=float(np.square(x-y,dtype=np.float64).sum());n+=x.size;rounded &= np.array_equal(x.astype(np.float16),b[i])
oldfit=read(MRI/'T1DUAL/transductive_k8_s0/fit.json');newfit=read(ROOT/'audit/round5/phaseB/mri/T1DUAL/original/B12/fit.json');oldcent=np.load(MRI/'T1DUAL/transductive_k8_s0/centers.npy');newcent=np.load(ROOT/'audit/round5/phaseB/mri/T1DUAL/original/B12/centers.npy');dd=((oldcent[:,None]-newcent[None])**2).sum(2);li,ri=linear_sum_assignment(dd);oldgrid=np.load(MRI/'T1DUAL/transductive_k8_s0/raw_clusters.npy',mmap_mode='r');newgrid=np.load(ROOT/'audit/round5/phaseB/mri/T1DUAL/original/B12/raw_clusters.npy',mmap_mode='r');table=np.bincount((oldgrid.astype(np.int64)*8+newgrid).ravel(),minlength=64).reshape(8,8);ii,jj=linear_sum_assignment(-table)
from sklearn.metrics import adjusted_rand_score
recold=read(MRI/'T1DUAL/records.json');recnew=read(ROOT/'audit/round5/phaseB/mri/T1DUAL/original/records.json');prov=dict(historical=historical,round5_fit=newfit,records_identical=recold==recnew,old_features_dtype=str(a.dtype),round5_features_dtype=str(b.dtype),max_abs_feature_difference=maximum,rms_feature_difference=(sq/n)**.5,round5_exact_fp16_rounding_of_old=bool(rounded),old_feature_sha256=sha(MRI/'T1DUAL/features.npy'),round5_feature_sha256=sha(ROOT/'audit/round5/phaseB/mri/T1DUAL/original/B12_features.npy'),centroid_matching_old_to_new=dict(zip(li.tolist(),ri.tolist())),centroid_matched_l2=np.sqrt(dd[li,ri]).tolist(),cluster_contingency=table.tolist(),maximum_overlap_mapping=dict(zip(ii.tolist(),jj.tolist())),matched_assignment_fraction=float(table[ii,jj].sum()/table.sum()),ARI=float(adjusted_rand_score(oldgrid.ravel(),newgrid.ravel())),note='Read-only comparison of existing fits. Numerical precision/copy setting differences do not establish a causal decomposition without a controlled rerun; none performed.')
dump(OUT/'T1_BASELINE_PROVENANCE.json',prov)
dump(OUT/'stageB_ledger.json',dict(started=started,finished=now(),seal_sha256=sha(OUT/'STAGE_A_SEAL.json'),reads=R,usage='CT validation scoring; MRI confusion scoring; existing score/fit provenance only; no label-guided choices'))
print('STAGE_B_COMPLETE',flush=True)
