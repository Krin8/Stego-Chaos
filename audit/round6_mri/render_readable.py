from common import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=guard(labels=False);records=[];facts=[]
for seq in ['T1DUAL','T2SPIR']:
 d=OUT/seq;rr=read(d/'records.json');normalizer=normalize if seq=='T1DUAL' else normalize_repaired
 fits=[read(d/f'part2_V12_s{s}/fit.json') for s in range(3)];agree=[s for s,f in enumerate(fits) if f['N1']['liver']==f['N2']['liver']];disagree=[s for s,f in enumerate(fits) if f['N1']['liver']!=f['N2']['liver']];pids=sorted({r['patient_id'] for r in rr},key=int);chosen=[]
 for cat,seeds,patients in [('agreement',agree,pids[:3]),('disagreement',disagree,pids[3:6])]:
  if not seeds:continue
  for pid in patients:
   ids=[i for i,r in enumerate(rr) if r['patient_id']==pid];ids.sort(key=lambda i:rr[i]['physical_position']);chosen.append((cat,seeds[0],ids[len(ids)//2]))
 facts.append(dict(sequence=seq,agreeing_seeds=agree,disagreeing_seeds=disagree,unavailable_categories=[n for n,a in [('agreement',agree),('disagreement',disagree)] if not a],chosen=[dict(category=c,seed=s,sample_id=rr[i]['sample_id']) for c,s,i in chosen]))
 fig,ax=plt.subplots(len(chosen),3,figsize=(12,4*len(chosen)),squeeze=False)
 for row,(cat,s,i) in enumerate(chosen):
  r=rr[i];im=normalizer(r['dicom'])[0];f=fits[s];g=np.load(d/f'part2_V12_s{s}/raw_clusters.npy',mmap_mode='r')[i];native=inverse_grid(g,r,'nearest',8)
  ax[row,0].imshow(im,cmap='gray',vmin=0,vmax=1);ax[row,1].imshow(native,cmap='tab10',vmin=0,vmax=9);ax[row,2].imshow(im,cmap='gray',vmin=0,vmax=1)
  for rule,color in [('N1','cyan'),('N2','magenta')]:
   c=f[rule]['liver']
   if c is not None and (native==c).any():ax[row,2].contour(native==c,levels=[.5],colors=[color],linewidths=1)
  ax[row,0].set_title(f"P{r['patient_id']} instance {r['instance']}\nseed{s}: {cat}",fontsize=8);ax[row,1].set_title('V12 cluster partition');ax[row,2].set_title(f"N1 cyan C{f['N1']['liver']}; N2 magenta C{f['N2']['liver']}")
  for a in ax[row]:a.axis('off')
 fig.tight_layout();fig.savefig(d/'part2_agreement_readable.png',dpi=140);plt.close(fig)
 # Image-only per-patient header/contrast context, no labels.
 for pid in pids:
  ids=[i for i,r in enumerate(rr) if r['patient_id']==pid];ids.sort(key=lambda i:rr[i]['physical_position']);i=ids[len(ids)//2];r=rr[i];im,body,_,flags=normalizer(r['dicom']);ds=pydicom.dcmread(r['dicom']);raw=ds.pixel_array
  records.append(dict(sequence=seq,patient=pid,sample_id=r['sample_id'],shape=r['shape'],body_fraction=float(body.mean()),raw_percentiles=np.percentile(raw[body],[1,50,99,99.9]).tolist() if body.any() else None,normalized_percentiles=np.percentile(im[body],[1,50,99,99.9]).tolist() if body.any() else None,pixel_spacing=[float(x) for x in ds.PixelSpacing],FOV_mm=[float(x)*n for x,n in zip(ds.PixelSpacing,r['shape'])],SeriesDescription=str(getattr(ds,'SeriesDescription','')),SequenceName=str(getattr(ds,'SequenceName','')),ImageType=list(getattr(ds,'ImageType',[])),flags=flags))
 if seq=='T2SPIR':
  ids=[i for i,r in enumerate(rr) if r['patient_id']=='15'];ids.sort(key=lambda i:rr[i]['physical_position']);ids=ids[len(ids)//2-2:len(ids)//2+3];g=np.load(d/'part2_V12_s0/raw_clusters.npy',mmap_mode='r');prob=np.load(d/'M1-V12/organ_probabilities.npy',mmap_mode='r');f=fits[0];details=[];fig,ax=plt.subplots(5,4,figsize=(15,17))
  for row,i in enumerate(ids):
   r=rr[i];im,body,_,flags=normalizer(r['dicom']);raw=pydicom.dcmread(r['dicom']).pixel_array;native=inverse_grid(g[i],r,'nearest',8);pr=inverse_grid(prob[i,:,:,0],r,'bilinear',0)
   details.append(dict(sample_id=r['sample_id'],physical_position=r['physical_position'],shape=r['shape'],body_bbox=r['body_bbox'],raw_percentiles=np.percentile(raw[body],[1,50,99,99.9]).tolist(),normalized_percentiles=np.percentile(im[body],[1,50,99,99.9]).tolist(),N1=f['N1'],N2=f['N2']))
   ax[row,0].imshow(im,cmap='gray',vmin=0,vmax=1);ax[row,1].imshow(native,cmap='tab10',vmin=0,vmax=9);ax[row,2].imshow(pr,cmap='magma',vmin=0,vmax=1);ax[row,3].imshow(im,cmap='gray',vmin=0,vmax=1)
   for rule,col in [('N1','cyan'),('N2','magenta')]:
    c=f[rule]['liver']
    if c is not None and (native==c).any():ax[row,3].contour(native==c,[.5],colors=[col],linewidths=1)
   for j,title in enumerate([f"P15 instance {r['instance']}",'V12 clusters','M1-V12 liver probability',f"N1 C{f['N1']['liver']} cyan / N2 C{f['N2']['liver']} magenta"]):ax[row,j].set_title(title,fontsize=8);ax[row,j].axis('off')
  fig.tight_layout();fig.savefig(d/'patient15_readable.png',dpi=140);plt.close(fig);dump(d/'patient15_render2.json',details)
dump(OUT/'part2_montage_selection_render2.json',facts);dump(OUT/'image_only_patient_context_render2.json',records);dump(OUT/'inspection_ledger_render2.json',dict(timestamp=now(),labels_read=False,reads=R))
