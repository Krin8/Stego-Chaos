from common import *
seal=read(OUT/'image_only_seal.json')
assert all(sha(OUT/n)==h for n,h in seal['outputs'].items())
assert (OUT/'IMAGE_ONLY_INSPECTION.md').exists()
R=guard(labels=True);start=now()
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
rr=read(MRI/'T2SPIR/records.json');newrr=read(MRI/'round3/T2SPIR/repair_full_body/data/records.json');assert [r['sample_id'] for r in rr]==[r['sample_id'] for r in newrr]
labs={r['sample_id']:r for r in read(MRI/'phase0_label_records.json')};qa={r['patient']:r for r in read(OUT/'mask_qa_image_only.json')};sel=read(OUT/'montage_selection.json');chosen={s for v in sel.values() for s in v}
old=np.load(MRI/'T2SPIR/transductive_k8_s0/soft_f1_packed.npy',mmap_mode='r');new=np.load(MRI/'round3/T2SPIR/repair_full_body/k8_s0/N3_soft_f1_packed.npy',mmap_mode='r')
organs=['liver','right_kidney','left_kidney','spleen'];codes=[63,126,189,252];patients={};rows=[];images={}
for i,r in enumerate(rr):
 pid=r['patient_id'];sid=r['sample_id'];h,w=r['shape'];y=np.array(Image.open(labs[sid]['mask']));assert y.shape==(h,w)
 im,ob,box,flags=normalize(r['dicom']);nim,nb,nbox,nflags=normalize_repaired(r['dicom'])
 oldpred=np.unpackbits(old[i],axis=1).reshape(4,320,320)[:,:h,:w].astype(bool);newpred=np.unpackbits(new[i],axis=1).reshape(4,320,320)[:,:h,:w].astype(bool)
 p=patients.setdefault(pid,dict(patient=pid,slices=0,organs={o:dict(total=0,old_crop=0,repair_crop=0,old_body=0,repair_body=0) for o in organs},old_liver=[0,0,0],repair_liver=[0,0,0]));p['slices']+=1
 for code,o in zip(codes,organs):
  yy=y==code;d=p['organs'][o];d['total']+=int(yy.sum())
  for name,b,bod in [('old',box,ob),('repair',nbox,nb)]:
   sy,sx,size=b;cm=np.zeros_like(yy);cm[max(0,sy):min(h,sy+size),max(0,sx):min(w,sx+size)]=True;d[name+'_crop']+=int((yy&cm).sum());d[name+'_body']+=int((yy&bod).sum())
 row=dict(sample_id=sid,patient=pid,instance=r['instance'],physical_position=r['physical_position'],liver_pixels=int((y==63).sum()))
 for name,pr in [('old',oldpred[0]),('repair',newpred[0])]:
  yy=y==63;tp=int((pr&yy).sum());fp=int((pr&~yy).sum());fn=int((~pr&yy).sum());row[name]=dict(tp=tp,fp=fp,fn=fn,iou=tp/(tp+fp+fn) if tp+fp+fn else 1.,dice=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 1.);p[name+'_liver']=[a+b for a,b in zip(p[name+'_liver'],[tp,fp,fn])]
 rows.append(row)
 if sid in chosen:images[sid]=(nim,y==63,oldpred[0],newpred[0],row)
for p in patients.values():
 for d in p['organs'].values():
  for key in ['old_crop','repair_crop','old_body','repair_body']:d[key+'_fraction']=d[key]/d['total'] if d['total'] else None
 for name in ['old','repair']:
  tp,fp,fn=p[name+'_liver'];p[name+'_liver_iou']=tp/(tp+fp+fn);p[name+'_liver_dice']=2*tp/(2*tp+fp+fn)
corr=[]
for name in ['old','repair']:
 for o in organs:
  for target in ['crop','body']:
   xx=[qa[pid][name+'_outside_fraction'] for pid in patients];yy=[p['organs'][o][name+'_'+target+'_fraction'] for p in patients.values()]
   constant=np.ptp(xx)==0 or np.ptp(yy)==0;res=spearmanr(xx,yy) if not constant else None
   corr.append(dict(mask=name,organ=o,target=target,n=len(xx),rho=float(res.statistic) if res is not None else None,p_value=float(res.pvalue) if res is not None else None,reason='UNVERIFIED: correlation undefined for constant values' if constant else None))
dump(OUT/'mri_labeled_patient_diagnostics.json',list(patients.values()));dump(OUT/'mri_labeled_slice_diagnostics.json',rows);dump(OUT/'mask_qa_correlations.json',corr)
for pid in ['15','1','2']:
 fig,axes=plt.subplots(8,3,figsize=(12,24))
 for j,sid in enumerate(sel[pid]):
  im,gt,a,b,row=images[sid]
  for c,(mask,title) in enumerate([(gt,'Ground truth'),(a,f"Original F1 IoU {row['old']['iou']*100:.3f}%"),(b,f"Repaired F1 IoU {row['repair']['iou']*100:.3f}%")]):
   ax=axes[j,c];ax.imshow(im,cmap='gray',vmin=0,vmax=1)
   if gt.any():ax.contour(gt,levels=[.5],colors=['lime'],linewidths=.7)
   rgba=np.zeros((*mask.shape,4));rgba[mask]=[1,.15,.05,.4];ax.imshow(rgba);ax.set_title(f"P{pid} slice {row['instance']}: {title}",fontsize=9);ax.axis('off')
 fig.suptitle('A7 label diagnostic: existing K8 seed0 N3 predictions; green = liver truth');fig.tight_layout();fig.savefig(OUT/f'figures/labeled_P{pid}.png',dpi=130);plt.close(fig)
dump(OUT/'mri_label_ledger.json',dict(start=start,image_only_seal_sha256=sha(OUT/'image_only_seal.json'),inspection_sha256=sha(OUT/'IMAGE_ONLY_INSPECTION.md'),reads=R,metadata_preview='After IMAGE_ONLY_INSPECTION.md was written, phase0_label_records.json first record was previewed for pairing schema. No PNG mask opened in that preview; all mask PNG reads are logged here.',source_sha256=sha(__file__)))
print(json.dumps(dict(patient15=patients['15'],correlations=corr),indent=2))
