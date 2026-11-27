"""Existing CT images/predictions only; image-first panels, then labeled diagnostics."""
import os
from pathlib import Path
os.environ['MPLCONFIGDIR']=str(Path(__file__).resolve().parent/'mplconfig')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import nibabel as nib
import gzip,json,io,sys,zipfile
from common import *
sys.path.insert(0,str(R13));from geometry import to_canonical
phase=sys.argv[1];assert phase in ('images','labels')
ids,records=start(phase);seal=json.loads((PRED/'STAGE_A_SEAL.json').read_text())

def load(archive,c,kind):
 r=records[c];member=r['image_receipt']['member'];expected=r['image_receipt']['member_sha256']
 if kind=='label':
  receipt=json.loads((B/'label_receipts'/f'{c}.json').read_text());member=receipt['member'];expected=receipt['sha256']
 data=archive.read(member);assert hashlib.sha256(data).hexdigest()==expected
 im=nib.Nifti1Image.from_bytes(gzip.decompress(data));assert list(im.shape)==r['geometry']['shape'];assert np.allclose(im.affine,r['geometry']['affine_ras'],rtol=0,atol=1e-4)
 a=im.get_fdata(dtype=np.float32) if kind=='image' else np.asanyarray(im.dataobj)
 event(dict(phase=phase,action='decoded',case=c,kind=kind,member=member,sha256=expected))
 return to_canonical(a,r['geometry'])

def slices(c):
 v=json.loads((B/'cases'/f'{c}.json').read_text());lo,hi=v['arms']['A1']['secondary_z_range'];return sorted(set(lo+int((hi-lo-1)*f) for f in [.4,.5,.6]))

def picture(ax,im,lo=-150,hi=250):
 ax.imshow(im,cmap='gray',vmin=lo,vmax=hi,interpolation='nearest');ax.axis('off')

def prediction(c,z,a):
 name=f"{records[c]['attempt']}/{z:04d}_{a}.npz";raw=(PRED/name).read_bytes();assert hashlib.sha256(raw).hexdigest()==seal['files'][name]
 with np.load(io.BytesIO(raw),allow_pickle=False) as v:mask=np.unpackbits(v['bits'],axis=-1,count=512)[0].astype(bool)
 event(dict(phase=phase,action='prediction_read',path=name,sha256=seal['files'][name]))
 return mask

if phase=='images':
 manifest={}
 with zipfile.ZipFile(ARCHIVE) as archive:
  for c in FAILURES:
   im=load(archive,c,'image');zs=slices(c);fig,axes=plt.subplots(len(zs),2,figsize=(10,4.7*len(zs)),squeeze=False)
   for row,z in enumerate(zs):
    for col,(low,high) in enumerate([(-1000,1000),(-150,250)]):
     picture(axes[row,col],im[z],low,high);axes[row,col].set_title(f'{c} | z={z} | HU [{low},{high}]',fontsize=11)
   fig.suptitle('EXPLORATORY / POST-HOC — IMAGE ONLY\nFull native frame; slices selected from saved label-derived liver range',fontsize=13)
   fig.tight_layout(rect=(0,0,1,.955));path=OUT/'figures'/f'{c}_image_only.png';path.parent.mkdir(exist_ok=True);fig.savefig(path,dpi=170);plt.close(fig);manifest[str(path.relative_to(OUT))]=sha(path)
   del im
   print('Image-only panel',c,flush=True)
 save('IMAGE_ONLY_SEAL.json',dict(timestamp=dt.datetime.now(dt.timezone.utc).isoformat(),files=manifest,CT_label_opens_this_round=0,MRI_label_opens=0,slice_selection='label-derived saved range, not label-free'))
else:
 assert (OUT/'IMAGE_ONLY_REVIEW.md').exists(),'Human-readable image-only review required before label overlays'
 for n,h in json.loads((OUT/'IMAGE_ONLY_SEAL.json').read_text())['files'].items():assert sha(OUT/n)==h
 if (OUT/'hu_by_case.json').exists():raise RuntimeError('Do not rerun completed label diagnostic')
 rows=[]
 with zipfile.ZipFile(ARCHIVE) as archive:
  for i,c in enumerate(ids):
   im=load(archive,c,'image');lab=load(archive,c,'label');gt=lab==6;v=json.loads((B/'cases'/f'{c}.json').read_text());assert int(gt.sum())==v['liver_pixels']
   bearing=np.count_nonzero(gt,axis=(1,2))>0
   vals=im[gt];row=dict(case=c,total_slices=len(im),liver_bearing_slices=int(bearing.sum()),liver_bearing_span=v['arms']['A1']['secondary_z_range'][1]-v['arms']['A1']['secondary_z_range'][0],mean_liver_HU=float(vals.mean(dtype=np.float64)) if len(vals) else None,liver_HU_SD=float(vals.std(dtype=np.float64)) if len(vals) else None,liver_voxels=len(vals),label_derived=['liver_bearing_slices','liver_bearing_span','mean_liver_HU','liver_HU_SD','liver_voxels']);rows.append(row)
   save(f'hu_cases/{c}.json',row)
   if c in FAILURES:
    zs=slices(c);fig,axes=plt.subplots(len(zs),4,figsize=(18,4.6*len(zs)),squeeze=False)
    for ri,z in enumerate(zs):
     picture(axes[ri,0],im[z]);green=np.zeros((512,512,4));green[gt[z]]=[0,1,0,.30];axes[ri,0].imshow(green);axes[ri,0].set_title(f'{c} z={z}\nGT liver (green)')
     for col,a in enumerate(['A1','A4','A5'],1):
      pred=prediction(c,z,a);picture(axes[ri,col],im[z]);rgba=np.zeros((512,512,4));rgba[gt[z]&~pred]=[0,1,0,.45];rgba[pred&~gt[z]]=[1,0,1,.45];rgba[pred&gt[z]]=[1,1,0,.45];axes[ri,col].imshow(rgba)
      count=np.array(v['arms'][a]['counts'][z]);tp,fp,fn,_=count;assert int((pred&gt[z]).sum())==tp and int((pred&~gt[z]).sum())==fp
      iou=tp/(tp+fp+fn) if tp+fp+fn else 1;axes[ri,col].set_title(f'{a} | slice IoU {100*iou:.2f}%')
    fig.suptitle('EXPLORATORY / POST-HOC — sealed predictions, no rerun\nYellow: overlap | Magenta: prediction-only FP | Green: missed GT FN',fontsize=14)
    fig.tight_layout(rect=(0,0,1,.95));fig.savefig(OUT/'figures'/f'{c}_overlays.png',dpi=150);plt.close(fig)
   del im,lab,gt,vals
   print(f'HU/overlay diagnostics {i+1}/40: {c}',flush=True)
 save('hu_by_case.json',rows)
