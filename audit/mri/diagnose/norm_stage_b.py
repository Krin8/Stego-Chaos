"""Score only after ALL Stage-A arms are sealed; no model/parameter selection."""
from helpers import *
DIAG=OUT;OUT=DIAG/'normalization'
OUT.joinpath('overlays').mkdir(exist_ok=True)
from helpers import guard as diagnostic_guard
def guard(stage):return diagnostic_guard('diagnostic'),[]
ORGANS=p.ORGANS;CODES=p.CODES;inverse_grid=p.inverse_grid;resize224=p.resize224
bounds=read(OUT/'patient_bounds.json');path_records={v['dicom']:v for v in read(OUT/'image_records.json')}
def normalize(path):
 _,body,box,flags=p.normalize(path);r=path_records[str(path)];v=bounds[r['modality']+'_'+r['patient_id']];a=p.pydicom.dcmread(path).pixel_array.astype(np.float32);lo,hi=v['low'],v['high'];constant=hi<=lo or a.max()==a.min()
 im=np.zeros_like(a) if constant or flags['empty_body'] else np.clip((a-lo)/(hi-lo),0,1).astype(np.float32)
 return im,body,box,dict(flags,low=lo,high=hi,constant=bool(constant))
from scipy.optimize import linear_sum_assignment
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
READS,BLOCKED=guard('B');seal=read(OUT/'stageA_manifest.json')
for name,h in seal['outputs'].items():assert sha(OUT/name)==h,('Seal mismatch',name)
assert all(sha(DIAG/name)==h for name,h in seal['scripts'].items())
from src2.metrics import counts,scores
label_records={r['sample_id']:r for r in read(BASE/'phase0_label_records.json')}
results=[];diagnostics=[];naming_rows=[]
def summarize(rows):
 vals={key:np.array([r[key] for r in rows]) for key in ('iou','dice')}
 return {key:dict(mean=float(v.mean()),std=float(v.std(ddof=1)) if len(v)>1 else 0.,min=float(v.min()),max=float(v.max())) for key,v in vals.items()}
def add_scores(key,method,scale,organ,conf):
 per=[]
 for patient,c in sorted(conf.items(),key=lambda x:int(x[0])):
  s=scores(c);per.append(dict(patient=patient,iou=s['liver_iou'],dice=s['liver_dice'],counts=list(map(int,c))))
 results.append(dict(**key,method=method,scale=scale,organ=organ,patients=per,summary=summarize(per)))
for seq in ('T1DUAL','T2SPIR'):
 dest=OUT/seq;records=read(dest/'records.json');labels=[np.array(Image.open(label_records[r['sample_id']]['mask'])) for r in records];fixed=read(OUT/'fixed_slices.json')[seq]
 for scope in ('transductive',):
  indices=list(range(len(records))) if scope=='transductive' else [i for i,r in enumerate(records) if r['split']=='val']
  for k in (8,):
   for seed in (0,1,2):
    key=dict(sequence=seq,scope=scope,k=k,seed=seed);folder=dest/f'{scope}_k{k}_s{seed}';raw=np.load(folder/'raw_clusters.npy',mmap_mode='r')
    if k==5:
     # Diagnostic mapping uses labels of the scoring set only; reported separately.
     confusion=np.zeros((5,5),np.int64);pairs=[]
     for i in indices:
      native=inverse_grid(raw[i],records[i],'nearest',5).astype(int);y=np.zeros_like(labels[i],int)
      for cl,code in enumerate(CODES,1):y[labels[i]==code]=cl
      valid=native<5;confusion+=np.bincount((native[valid]*5+y[valid]).ravel(),minlength=25).reshape(5,5);pairs.append((i,native,y))
     row,col=linear_sum_assignment(confusion,maximize=True);mapping=np.zeros(6,int);mapping[row]=col;mapping[5]=0
     for scale in ('native','224'):
      conf=[{} for _ in ORGANS]
      for i,native,y in pairs:
       prediction=mapping[native]
       if scale=='224':prediction,y=resize224(prediction),resize224(y)
       for j in range(4):
        patient=records[i]['patient_id'];conf[j].setdefault(patient,np.zeros(4,np.int64));conf[j][patient]+=counts(prediction==j+1,y==j+1)
      for j,organ in enumerate(ORGANS):add_scores(key,'hungarian_hard_label_diagnostic',scale,organ,conf[j])
     diagnostics.append(dict(**key,type='K5 Hungarian',mapping=mapping[:5].tolist(),confusion=confusion.tolist(),labels_use='scoring-set labels select one-to-one mapping and score; not label-free'))
     continue
    naming=read(folder/'naming.json');manifest=read(folder/'predictions.json');assert manifest['indices']==indices
    naming_rows.append(dict(**key,N1=naming['N1'],N2=naming['N2'],N3=naming['N3'],abstention_fraction=sum(v is None for v in naming['N3'].values())/3))
    # Cluster purity/ranking is a label-using diagnostic, never changes N3.
    confusion=np.zeros((k,5),np.int64)
    for i in indices:
     native=inverse_grid(raw[i],records[i],'nearest',k).astype(int);y=np.zeros_like(labels[i],int)
     for cl,code in enumerate(CODES,1):y[labels[i]==code]=cl
     valid=native<k;confusion+=np.bincount((native[valid]*5+y[valid]).ravel(),minlength=k*5).reshape(k,5)
    for j,organ in enumerate(ORGANS,1):
     selected=naming['N3']['kidney' if 'kidney' in organ else organ];total=sum(int((labels[i]==CODES[j-1]).sum()) for i in indices)
     ranked=[dict(cluster=c,pixels=int(confusion[c].sum()),organ_pixels=int(confusion[c,j]),precision=float(confusion[c,j]/max(1,confusion[c].sum())),recall=float(confusion[c,j]/max(1,total))) for c in range(k)]
     majority=[v['cluster'] for v in ranked if v['precision']>.5]
     diagnostics.append(dict(**key,type='label-assisted cluster comparison',organ=organ,N3=selected,majority_clusters=majority,N3_in_majority=selected in majority if selected is not None else False,ranking=sorted(ranked,key=lambda v:(-v['precision'],-v['recall'],v['cluster'])),note='strict organ-vs-rest majority may select zero or multiple clusters; kidney comparison is before side split'))
    for method in ('hard','soft_f1','hard_f1'):
     packed=np.load(folder/f'{method}_packed.npy',mmap_mode='r');confs={scale:[{} for _ in ORGANS] for scale in ('native','224')};fixed_preds={}
     for row,i in enumerate(indices):
      h,w=records[i]['shape'];pred=np.unpackbits(packed[row],axis=1).reshape(4,320,320)[:,:h,:w]
      if records[i]['sample_id'] in fixed:fixed_preds[records[i]['sample_id']]=pred.copy()
      for scale in ('native','224'):
       for j,code in enumerate(CODES):
        pp=pred[j];yy=labels[i]==code
        if scale=='224':pp,yy=resize224(pp),resize224(yy)
        patient=records[i]['patient_id'];confs[scale][j].setdefault(patient,np.zeros(4,np.int64));confs[scale][j][patient]+=counts(pp,yy)
     for scale in confs:
      for j,organ in enumerate(ORGANS):add_scores(key,method,scale,organ,confs[scale][j])
     if k==8 and seed==0 and scope=='transductive' and method=='soft_f1':
      fig,axes=plt.subplots(8,3,figsize=(10,24));index_by_id={r['sample_id']:i for i,r in enumerate(records)}
      for row,sid in enumerate(fixed):
       i=index_by_id[sid];im=normalize(records[i]['dicom'])[0];pr=fixed_preds[sid]
       for col in range(3):axes[row,col].imshow(im,cmap='gray',vmin=0,vmax=1);axes[row,col].axis('off')
       for j,(code,color) in enumerate(zip(CODES,['red','lime','cyan','yellow'])):
        if (labels[i]==code).any():axes[row,1].contour(labels[i]==code,levels=[.5],colors=[color],linewidths=.65)
        if pr[j].any():axes[row,2].contour(pr[j],levels=[.5],colors=[color],linewidths=.65)
       axes[row,0].set_title(f'Patient {records[i]["patient_id"]} | physical {records[i]["physical_position"]:.1f}')
      axes[0,1].set_title('Ground truth');axes[0,2].set_title('N3 soft F1 predictions')
      fig.suptitle(f'{seq} K8 seed0 transductive | 8 pre-fixed validation slices\nliver red; right kidney green; left kidney cyan; spleen yellow');fig.tight_layout(rect=[0,0,1,.97]);fig.savefig(OUT/'overlays'/f'{seq}_fixed8.png',dpi=170);fig.savefig(OUT/'overlays'/f'{seq}_fixed8.pdf');plt.close(fig)
    print('SCORED',seq,scope,k,seed,flush=True)
dump(OUT/'scores.json',results);dump(OUT/'label_diagnostics.json',diagnostics);dump(OUT/'naming_summary.json',naming_rows);dump(OUT/'stageB_ledger.json',dict(timestamp=stamp(),stageA_manifest_sha256=sha(OUT/'stageA_manifest.json'),reads=sorted(READS),blocked=BLOCKED,labels_use='scoring, cluster-purity diagnostic and explicitly label-assisted K5 Hungarian reference only; no fit/naming/refinement changes'))
