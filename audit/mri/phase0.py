"""Authorized Phase 0 only: pair by explicit ID, check geometry, inspect labels."""
import os,sys,json,hashlib,datetime,collections
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
os.environ.update(PYTHONDONTWRITEBYTECODE='1',MPLCONFIGDIR=str(OUT/'mpl'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
sys.path.insert(0,str(ROOT/'src'))
import numpy as np,pydicom
from PIL import Image
from chaos_preprocessing import plan_dataset
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
RAW=ROOT/'src/pytorch_data_dir/archive/CHAOS_Train_Sets/Train_Sets'
READS=set()
def guard(event,args):
 if event=='socket.connect':raise PermissionError('Network forbidden')
 if event=='open' and not isinstance(args[0],int):
  p=os.fsdecode(args[0]);mode=args[1];flags=args[2]
  writing=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or (isinstance(flags,int) and flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC))
  if not writing and '/Ground/' in p:READS.add(p)
sys.addaudithook(guard)
rr=plan_dataset(RAW,('T1DUAL','T2SPIR'));summary={};phase_rows=[];image_records=[];fixed={}
for seq in ('T1DUAL','T2SPIR'):
 records=[r for r in rr if r['modality']==seq];patients=sorted({r['patient_id'] for r in records},key=int)
 counts=collections.Counter();shapes=collections.Counter();patient_rows=[];orientation=[]
 # Before looking at predictions: two physical-position quartiles per validation patient.
 fixed[seq]=[]
 for patient in patients:
  group=[r for r in records if r['patient_id']==patient]
  if group[0]['split']=='val':fixed[seq]+=[group[int(np.floor((len(group)-1)*q))]['sample_id'] for q in (.25,.75)]
  patient_rows.append(dict(patient=patient,split=group[0]['split'],slices=len(group)))
 for r in records:
  ds=pydicom.dcmread(RAW/r['dicom']);im=ds.pixel_array.astype(np.float32);mask=np.array(Image.open(RAW/r['mask']))
  assert im.shape==mask.shape and set(np.unique(mask))<={0,63,126,189,252}
  assert Path(r['dicom']).stem==Path(r['mask']).stem
  vals,n=np.unique(mask,return_counts=True);counts.update(dict(zip(map(int,vals),map(int,n))));shapes[str(list(im.shape))]+=1
  iop=np.asarray(r['orientation']);right=bool(iop[0]>.9);anterior=bool(iop[4]>.9)
  orientation.append(dict(sample_id=r['sample_id'],image_left_patient_right=right,image_top_anterior=anterior,iop=iop.tolist()))
  per=dict(sample_id=r['sample_id'],sequence=seq,patient=r['patient_id'],split=r['split'],mask=str(RAW/r['mask']),image=str(RAW/r['dicom']),counts=dict(zip(map(int,vals),map(int,n))),shape=list(im.shape))
  phase_rows.append(per)
  image_records.append({**{k:v for k,v in r.items() if k!='mask'},'dicom':str(RAW/r['dicom'])})
  if r['patient_id'] in patients[:3]:
   group=[x for x in records if x['patient_id']==r['patient_id']]
   if r['sample_id']==group[len(group)//2]['sample_id']:
    lo,hi=np.percentile(im,[1,99.9]);v=np.clip((im-lo)/max(hi-lo,1),0,1)
    fig,axes=plt.subplots(1,2,figsize=(7,3.5));axes[0].imshow(v,cmap='gray');axes[1].imshow(v,cmap='gray')
    for code,color in [(63,'red'),(126,'lime'),(189,'cyan'),(252,'yellow')]:
     if (mask==code).any():axes[1].contour(mask==code,levels=[.5],colors=[color],linewidths=.8)
    for ax in axes:ax.axis('off')
    fig.suptitle(f'{seq} patient {r["patient_id"]} | native orientation\nliver red; right kidney green; left kidney cyan; spleen yellow')
    fig.tight_layout();fig.savefig(OUT/'overlays'/f'phase0_{seq}_{r["patient_id"]}.png',dpi=150);plt.close(fig)
 summary[seq]=dict(patients=patient_rows,split_counts=dict(collections.Counter(r['split'] for r in records)),image_shapes=dict(shapes),mask_pixel_counts=dict(counts),same_stem_pairing=True,physical_position_order=True,all_image_left_patient_right=all(x['image_left_patient_right'] for x in orientation),all_image_top_anterior=all(x['image_top_anterior'] for x in orientation),orientation=orientation)
for name,data in [('phase0_summary.json',summary),('phase0_label_records.json',phase_rows),('image_records.json',image_records),('fixed_slices.json',fixed),('phase0_ledger.json',dict(stage='Phase 0 geometry and data check',timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(),mask_reads=sorted(READS),script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))]:
 with (OUT/name).open('x') as f:json.dump(data,f,indent=2)
print(json.dumps({seq:{k:v for k,v in result.items() if k!='orientation'} for seq,result in summary.items()},indent=2))
