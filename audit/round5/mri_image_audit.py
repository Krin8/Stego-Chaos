from common import *
R=guard(labels=False)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
records=read(MRI/'image_records.json');groups={};headers=[]
for r in records:
 ds=pydicom.dcmread(r['dicom'],stop_before_pixels=True);o=np.asarray(getattr(ds,'ImageOrientationPatient',[]),float);pos=np.asarray(getattr(ds,'ImagePositionPatient',[]),float)
 valid=o.shape==(6,) and pos.shape==(3,);row=dict(sample_id=r['sample_id'],patient=r['patient_id'],sequence=r['modality'],series_uid=str(getattr(ds,'SeriesInstanceUID','')),file=r['dicom'],orientation=o.tolist(),position=pos.tolist(),metadata_valid=valid,projected=float(pos@np.cross(o[:3],o[3:])) if valid else None,echo_time=str(getattr(ds,'EchoTime','UNVERIFIED')),repetition_time=str(getattr(ds,'RepetitionTime','UNVERIFIED')))
 headers.append(row);groups.setdefault((row['sequence'],row['patient'],row['series_uid']),[]).append(row)
from collections import Counter
counter=Counter(tuple(np.round(h['orientation'],6)) for h in headers if h['metadata_valid']);dominant=list(counter.most_common(1)[0][0]);orient=[]
for (seq,pid,uid),hh in groups.items():
 valid=all(h['metadata_valid'] for h in hh);first=np.array(hh[0]['orientation']);same=valid and all(np.allclose(h['orientation'],first,atol=1e-4,rtol=0) for h in hh);positions=[h['projected'] for h in hh if h['projected'] is not None]
 orient.append(dict(sequence=seq,patient=pid,series_uid=uid,slices=len(hh),orientation=first.tolist(),dominant_match=valid and all(np.allclose(h['orientation'],dominant,atol=1e-4,rtol=0) for h in hh),axis_assumption=valid and all(np.allclose(h['orientation'],[1,0,0,0,1,0],atol=1e-4,rtol=0) for h in hh),orientation_consistent=bool(same),unit_orthogonal=bool(valid and all(abs(np.linalg.norm(h['orientation'][:3])-1)<1e-4 and abs(np.linalg.norm(h['orientation'][3:])-1)<1e-4 and abs(np.dot(h['orientation'][:3],h['orientation'][3:]))<1e-4 for h in hh)),duplicate_positions=len(positions)-len(set(round(v,4) for v in positions)),record_order_ascending=bool(np.all(np.diff(positions)>0)),physical_order=[h['sample_id'] for h in sorted(hh,key=lambda a:a['projected'] if a['projected'] is not None else float('inf'))]))
dump(OUT/'mri_headers.json',headers);dump(OUT/'orientation.json',dict(dominant=dominant,series=orient))
t2=[r for r in records if r['modality']=='T2SPIR'];per={};slice_stats=[];selected={};planes={};O=OUT/'figures';O.mkdir(exist_ok=True)
for pid in ['15','1','2']:
 rr=sorted([r for r in t2 if r['patient_id']==pid],key=lambda r:r['physical_position']);indices=np.floor(np.linspace(0,len(rr)-1,8)).astype(int);selected[pid]=[rr[i]['sample_id'] for i in indices]
for r in t2:
 ds=pydicom.dcmread(r['dicom']);a=ds.pixel_array.astype(np.float32);old,ob,oc,of=normalize(r['dicom']);new,nb,nc,nf=normalize_repaired(r['dicom']);above=a>of['otsu'];pid=r['patient_id'];z=per.setdefault(pid,dict(patient=pid,slices=0,tissue=0,old_outside=0,repair_outside=0,hist=np.zeros(64,np.int64)))
 z['slices']+=1;z['tissue']+=int(above.sum());z['old_outside']+=int((above&~ob).sum());z['repair_outside']+=int((above&~nb).sum());z['hist']+=np.histogram(new[nb],bins=np.linspace(0,1,65))[0]
 st=dict(sample_id=r['sample_id'],patient=pid,instance=r['instance'],old_box=oc,repair_box=nc,old_flags=of,repair_flags=nf,raw_percentiles=np.percentile(a,[0,1,50,95,99,99.9,100]).tolist(),body_old_fraction=float(ob.mean()),body_repair_fraction=float(nb.mean()),above_otsu=int(above.sum()),old_outside=int((above&~ob).sum()),repair_outside=int((above&~nb).sum()))
 slice_stats.append(st)
 if pid in selected and r['sample_id'] in selected[pid]:planes[r['sample_id']]=(a,ob,nb,st)
qa=[]
for pid,z in per.items():
 z['hist']=z['hist'].tolist();z['old_outside_fraction']=z['old_outside']/z['tissue'] if z['tissue'] else None;z['repair_outside_fraction']=z['repair_outside']/z['tissue'] if z['tissue'] else None;qa.append(z)
dump(OUT/'mask_qa_image_only.json',qa);dump(OUT/'t2_image_stats.json',slice_stats);dump(OUT/'montage_selection.json',selected)
fig,axes=plt.subplots(3,8,figsize=(22,9))
for row,pid in enumerate(['15','1','2']):
 for col,sid in enumerate(selected[pid]):
  a,ob,nb,s=planes[sid];lo,hi=np.percentile(a,[1,99.9]);im=np.clip((a-lo)/max(hi-lo,1e-12),0,1);ax=axes[row,col];ax.imshow(im,cmap='gray',vmin=0,vmax=1);ax.contour(ob,levels=[.5],colors=['orange'],linewidths=.65);ax.contour(nb,levels=[.5],colors=['cyan'],linewidths=.65);ax.set_title(f"P{pid}, instance{s['instance']}",fontsize=8);ax.axis('off')
fig.suptitle('IMAGE ONLY: P15 and fixed references P1/P2; 8 evenly spaced physical-order slices\nOrange: sealed Otsu body; cyan: fixed round3 repaired body. No organ labels.');fig.tight_layout();fig.savefig(O/'image_only_montage.png',dpi=120);plt.close(fig)
fig,axes=plt.subplots(3,2,figsize=(12,10))
for row,pid in enumerate(['15','1','2']):
 for sid in selected[pid]:
  a,ob,nb,s=planes[sid];h,b=np.histogram(a,bins=64);axes[row,0].plot((b[:-1]+b[1:])/2,h/max(1,h.sum()),alpha=.6,label=str(s['instance']))
 z=next(r for r in qa if r['patient']==pid);hist=np.array(z['hist']);axes[row,1].plot((np.arange(64)+.5)/64,hist/max(1,hist.sum()));axes[row,0].set_title(f'P{pid}: selected raw slice intensities');axes[row,1].set_title(f'P{pid}: all repaired-body normalized pixels');axes[row,0].set_xlabel('Stored MRI intensity (not HU)');axes[row,1].set_xlabel('Unchanged 1–99.9 body-percentile scaled intensity');axes[row,0].set_ylabel('Pixel fraction/bin');axes[row,1].set_ylabel('Pixel fraction/bin')
fig.tight_layout();fig.savefig(O/'image_only_histograms.png',dpi=140);plt.close(fig)
files=['mri_headers.json','orientation.json','mask_qa_image_only.json','t2_image_stats.json','montage_selection.json','figures/image_only_montage.png','figures/image_only_histograms.png'];dump(OUT/'image_only_seal.json',dict(timestamp=now(),labels_read=False,outputs={n:sha(OUT/n) for n in files},scripts={n:sha(OUT/n) for n in ['common.py','mri_image_audit.py']},declaration_sha256=sha(OUT/'DECLARED.md')));dump(OUT/'mri_image_ledger.json',R);print('IMAGE_ONLY_SEALED',len(orient),'series',len(t2),'T2 slices')
