from helpers import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
R=guard();label_index={r['sample_id']:r['mask'] for r in read(BASE/'phase0_label_records.json')};gridrows=[];retention=[]
for seq in ('T1DUAL','T2SPIR'):
 rr=read(BASE/seq/'records.json');acc={(frame,g,o):{} for frame in ('original_crop','full_frame') for g in (14,28,56) for o in ORGANS};cover={}
 for r in rr:
  y=np.array(Image.open(label_index[r['sample_id']]));im,body,_,_=p.normalize(r['dicom']);h,w=r['shape'];assert h==w
  full=dict(r,box=[0,0,h]);geom,xy,bbox=p.geometry(body,full['box']);eligible=p.inverse_grid((geom[:,0]>0).reshape(28,28),full,'nearest',0)>0;inside=p.inverse_grid(np.ones((28,28)),r,'nearest',0)>0
  for organ in ORGANS:
   yy=target(y,organ);v=cover.setdefault((r['patient_id'],organ),np.zeros(4,np.int64));v+=np.array([(yy&inside).sum(),yy.sum(),(yy&eligible).sum(),yy.sum()])
   for frame,record in (('original_crop',r),('full_frame',full)):
    cropped=p.crop_image(yy.astype(np.float32),record['box'])
    for g in (14,28,56):
     fractions=torch.nn.functional.interpolate(torch.from_numpy(cropped)[None,None],(g,g),mode='area')[0,0].numpy();reconstruction=p.inverse_grid((fractions>.5).astype(np.float32),record,'nearest',0)>0;d=acc[(frame,g,organ)];d.setdefault(r['patient_id'],np.zeros(4,np.int64));d[r['patient_id']]+=counts(reconstruction,yy)
 for (frame,g,o),v in acc.items():gridrows.append(dict(sequence=seq,frame=frame,grid=g,organ=o,**finalize(v)))
 for (patient,o),(hit,total,bodyhit,fullhit) in cover.items():retention.append(dict(sequence=seq,patient=patient,organ=o,original_inside=int(hit),full_inside=int(fullhit),total=int(total),body_eligible_inside=int(bodyhit),original_retention=float(hit/max(1,total)),full_retention=float(fullhit/max(1,total)),body_token_retention=float(bodyhit/max(1,total))))
 patient='15' if seq=='T2SPIR' else '8';rows=[r for r in rr if r['patient_id']==patient];chosen=[rows[int(np.floor((len(rows)-1)*f))] for f in (.25,.5,.75)];fig,axes=plt.subplots(3,2,figsize=(10,15))
 for row,r in enumerate(chosen):
  im,body,box,flags=p.normalize(r['dicom']);y=np.array(Image.open(label_index[r['sample_id']]));yy,xx,side=box
  for col in (0,1):
   ax=axes[row,col];ax.imshow(im,cmap='gray',vmin=0,vmax=1);ax.add_patch(Rectangle((xx,yy),side,side,fill=False,color='orange',linewidth=2));ax.axis('off')
   for code,color in zip(CODES,['red','lime','cyan','yellow']):
    if (y==code).any():ax.contour(y==code,levels=[.5],colors=[color],linewidths=.8)
  axes[row,1].imshow(np.ma.masked_where(~body,body),cmap='Blues',alpha=.25,vmin=0,vmax=1)
  axes[row,0].set_title(f'{seq} P{patient} physical {r["physical_position"]:.1f}');axes[row,1].set_title('Blue body mask; orange original crop')
 fig.suptitle('Liver red; right kidney green; left kidney cyan; spleen yellow');fig.tight_layout(rect=[0,0,1,.97]);(OUT/'figures').mkdir(exist_ok=True);fig.savefig(OUT/'figures'/f'crop_{seq}_P{patient}.png',dpi=170);fig.savefig(OUT/'figures'/f'crop_{seq}_P{patient}.pdf');plt.close(fig)
 print('GRID_CROP',seq,flush=True)
dump(OUT/'grid_ceilings.json',gridrows);dump(OUT/'crop_retention.json',retention);dump(OUT/'grid_crop_ledger.json',dict(timestamp=stamp(),reads=sorted(R),labels_use='oracle grid reconstruction, organ retention and geometry overlays only'))
