from v3 import *
from collections import defaultdict
R=guard(labels=True);started=now();seal=read(OUT/'STAGE_A_SEAL.json')
assert all(sha(OUT/n)==h for n,h in seal['files'].items());assert all(sha(n)==h for n,h in seal['reused'].items())
from data import CHAOS
masks={r['sample_id']:r['mask'] for r in read(MRI/'phase0_label_records.json')};masks.update({r['sample_id']:r['mask'] for r in read(ROOT/'audit/improve/metadata.json')['records']})
def metric(c,empty=0):
 tp,fp,fn=map(int,c);return [tp/(tp+fp+fn) if tp+fp+fn else empty,2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else empty]
def stat(v):
 v=np.asarray(v)*100;return dict(mean=float(v.mean()),sd=float(v.std(ddof=1)),min=float(v.min()),max=float(v.max()))
def boot(a,b):
 d=(np.asarray(a)-np.asarray(b))*100;rng=np.random.default_rng(20261014);v=d[rng.integers(0,len(d),(10000,len(d)))].mean(1);lo,hi=np.percentile(v,[.5,99.5]);return dict(delta=float(d.mean()),ci99=[float(lo),float(hi)],status='not distinguishable' if lo<=0<=hi else 'distinguishable')
def load_index(path):
 index=read(path);out={}
 for arm,d in index.items():out[arm]=np.load(d['path'],mmap_mode='r') if d['kind']=='packed' else [np.load(d[k],mmap_mode='r') for k in ['hard','soft_f1']]
 return out
rows=[];slices=[];fields=['iou','dice','mean_slice_iou','mean_slice_dice']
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
      slices.append(dict(group=group,sequence=seq,input=res,arm=arm,kind=kind,scale=scale,organ=o,patient=pid,sample_id=r['sample_id'],iou=m[0],dice=m[1]))
 for (arm,kind,scale,o,pid),c in counts.items():
  m=metric(c);ms=np.mean(means[arm,kind,scale,o,pid],axis=0);rrp=[r for r in rr if str(r.get('patient',r.get('patient_id')))==pid]
  rows.append(dict(group=group,sequence=seq,input=res,arm=arm,kind=kind,scale=scale,organ=o,patient=pid,split=rrp[0]['split'],slices=len(rrp),tp=int(c[0]),fp=int(c[1]),fn=int(c[2]),iou=m[0],dice=m[1],mean_slice_iou=float(ms[0]),mean_slice_dice=float(ms[1])))
for seq in ['T1DUAL','T2SPIR']:
 score_group(seq,448,read(OUT/seq/'records.json'),load_index(OUT/seq/'index_final.json'),320,'MRI');print('SCORED',seq,flush=True)
for res in [224,448]:
 score_group('CT',res,read(OUT/'CT/records.json'),load_index(OUT/'CT'/str(res)/'index.json'),512,'CT');print('SCORED_CT',res,flush=True)
score_group('T1DUAL',448,read(OUT/'numerics/records.json'),load_index(OUT/'numerics/index.json'),320,'numerics')
summary=[];contrasts=[]
groups=sorted({(r['group'],r['sequence'],r['input'],r['kind'],r['scale'],r['organ']) for r in rows})
for group,seq,res,kind,scale,o in groups:
 selected=[r for r in rows if (r['group'],r['sequence'],r['input'],r['kind'],r['scale'],r['organ'])==(group,seq,res,kind,scale,o)]
 for scope in (['all20','train16','val4'] if group=='CT' else ['all20']):
  sub=[r for r in selected if scope=='all20' or r['split']==('train' if scope=='train16' else 'val')];pids=sorted({r['patient'] for r in sub},key=int);arms=sorted({r['arm'] for r in sub});by={a:[next(r for r in sub if r['arm']==a and r['patient']==pid) for pid in pids] for a in arms}
  if group=='CT':by['K8-seedmean']=[dict(patient=pid,**{f:float(np.mean([by[f'K8-s{s}'][i][f] for s in range(3)])) for f in fields}) for i,pid in enumerate(pids)]
  meta=dict(group=group,sequence=seq,input=res,kind=kind,scale=scale,organ=o,scope=scope)
  for a,rs in by.items():summary.append(dict(**meta,arm=a,patient_ids=pids,metrics={f:stat([r[f] for r in rs]) for f in fields}))
  pairs=[(a,'V3-base') for a in arms if a!='V3-base'] if group=='MRI' else [(a,b) for a in ['V3-base','V3-shift'] for b in ['K8-s0','K8-s1','K8-s2','K8-seedmean']] if group=='CT' else [('fp32','fp16-cache')]
  for a,b in pairs:contrasts.append(dict(**meta,arm=a,reference=b,patient_ids=pids,metrics={f:boot([r[f] for r in by[a]],[r[f] for r in by[b]]) for f in fields}))
dump(OUT/'RESULTS.json',dict(rows=rows,summary=summary,contrasts=contrasts));dump(OUT/'SLICE_RESULTS.json',slices)
# Label-using diagnostics on frozen base probabilities, without any arm changes.
winners=[];asymmetry=[];patient15=[];montage=[]
for seq in ['T1DUAL','T2SPIR']:
 rr=read(OUT/seq/'records.json');probs=np.load(OUT/seq/'base_all15_probabilities.npy',mmap_mode='r');hist=np.zeros((2,15),np.int64);outside=np.zeros(2,np.int64);per={}
 central=sorted([i for i,r in enumerate(rr) if r['patient_id']=='15'],key=lambda i:rr[i]['physical_position']);central=central[max(0,len(central)//2-2):len(central)//2+3]
 refs=load_index(OUT/seq/'index_final.json')['V3-base']
 for i,r in enumerate(rr):
  y=np.array(Image.open(masks[r['sample_id']]));p=np.stack([inverse_grid(probs[i,:,:,k],r,'bilinear',0) for k in range(15)]);win=p.argmax(0);outframe=p.sum(0)==0
  for side,code in enumerate([126,189]):
   h=np.bincount(win[y==code],minlength=15);hist[side]+=h;outside[side]+=int((outframe&(y==code)).sum());key=(r['patient_id'],side);per.setdefault(key,np.zeros(15,np.int64));per[key]+=h
  if seq=='T2SPIR' and i in central:
   im,body,_,_=normalize_repaired(r['dicom']);metrics=dict(sample_id=r['sample_id'],physical_position=r['physical_position'],body_mean_probabilities=p[:,body].mean(1).tolist() if body.any() else [0.]*15,organ_mean_probabilities={o:p[:,y==c].mean(1).tolist() if (y==c).any() else None for o,c in zip(ORGANS,[63,126,189,252])});patient15.append(metrics)
   pred=np.unpackbits(refs[1][i],axis=-1).reshape(4,320,320)[:,:im.shape[0],:im.shape[1]];montage.append((im,y,pred,p,r))
 for side in [0,1]:winners.append(dict(sequence=seq,organ=ORGANS[side+1],words=WORDS,counts=hist[side].tolist(),percent=(100*hist[side]/max(1,hist[side].sum())).tolist(),outside_frame_pixels=int(outside[side]),patients={pid:h.tolist() for (pid,s),h in per.items() if s==side}))
for kind in ['hard','F1']:
 sub=[r for r in rows if r['group']=='MRI' and r['sequence']=='T1DUAL' and r['arm']=='V3-base' and r['kind']==kind and r['scale']=='native'];pids=sorted({r['patient'] for r in sub},key=int)
 by={o:[next(r for r in sub if r['patient']==pid and r['organ']==o) for pid in pids] for o in ['left_kidney','right_kidney']}
 asymmetry.append(dict(kind=kind,contrast='left minus right',metrics={f:boot([r[f] for r in by['left_kidney']],[r[f] for r in by['right_kidney']]) for f in fields}))
dump(OUT/'FAILURE_ANALYSIS.json',dict(kidney_prompt_winners=winners,T1_asymmetry=asymmetry,T2_patient15_prompt_scores=patient15,words=WORDS,probabilities='savedfp16; inversebilinear; outsideframe0; argmaxtieswordorder'))
import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
fig,axes=plt.subplots(len(montage),5,figsize=(16,3.3*len(montage)),squeeze=False)
colors=ListedColormap(['black','red','cyan','lime','yellow'])
for row,(im,y,pred,p,r) in zip(axes,montage):
 truth=np.zeros_like(y);predmap=np.zeros_like(y)
 for j,c in enumerate([63,126,189,252]):truth[y==c]=j+1;predmap[pred[j]>0]=j+1
 for ax in row:ax.axis('off')
 row[0].imshow(im,cmap='gray',vmin=0,vmax=1);row[0].set_title('T2 p15 z='+str(round(r['physical_position'],2)))
 for ax,mask,title in [(row[1],truth,'Ground truth'),(row[2],predmap,'V3-base F1 overlay')]:ax.imshow(im,cmap='gray',vmin=0,vmax=1);ax.imshow(np.ma.masked_where(mask==0,mask),cmap=colors,vmin=0,vmax=4,alpha=.55);ax.set_title(title)
 row[3].imshow(p[0],vmin=0,vmax=1,cmap='magma');row[3].set_title('Liver probability');row[4].imshow(p[2],vmin=0,vmax=1,cmap='magma');row[4].set_title('Kidney probability')
from matplotlib.patches import Patch
fig.legend(handles=[Patch(color=c,label=o) for c,o in zip(['red','cyan','lime','yellow'],ORGANS)],loc='lower center',ncol=4)
fig.tight_layout(rect=[0,.02,1,1]);fig.savefig(OUT/'T2_patient15.png',dpi=160);fig.savefig(OUT/'T2_patient15.pdf');plt.close(fig)
dump(OUT/'stageB_ledger.json',dict(started=started,finished=now(),reads=R,usage='scoring/promptconfusion/figuresonly; no tuning',stageA_seal_sha256=sha(OUT/'STAGE_A_SEAL.json')));print('STAGE_B_COMPLETE',flush=True)
