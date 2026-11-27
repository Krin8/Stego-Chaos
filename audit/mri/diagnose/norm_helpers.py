from helpers import *
DIAG=OUT;OUT=DIAG/'normalization';OUT.mkdir(exist_ok=True)
from helpers import guard as diagnostic_guard
READS=diagnostic_guard('A')
def guard(stage):return READS,[]
def source_hashes():return {str(f.relative_to(DIAG)):sha(f) for f in [DIAG/'helpers.py',DIAG/'norm_helpers.py',DIAG/'norm_stage_a.py']}
for name in ('image_records.json','fixed_slices.json'):
 if not (OUT/name).exists():dump(OUT/name,read(BASE/name))
if not (OUT/'PROTOCOL.json').exists():
 spec=read(BASE/'PROTOCOL.json');spec['exploratory']='20 MRI patients already scored; per-patient normalization, K8 transductive only';spec['preprocessing']['normalization']='body voxels pooled across patient/sequence, percentiles1,99.9';spec['clustering']['K']=[8];spec['clustering']['scopes']=['transductive'];dump(OUT/'PROTOCOL.json',spec)
ORIGINAL=p.normalize
bounds={}
if (OUT/'patient_bounds.json').exists():bounds=read(OUT/'patient_bounds.json')
else:
 records=read(OUT/'image_records.json');groups={}
 for r in records:groups.setdefault(r['modality']+'_'+r['patient_id'],[]).append(r)
 for key,rr in groups.items():
  values=[]
  for r in rr:
   im,body,box,flags=ORIGINAL(r['dicom']);a=p.pydicom.dcmread(r['dicom']).pixel_array.astype(np.float32);values.append(a[body])
  voxels=np.concatenate(values);lo,hi=np.percentile(voxels,[1,99.9]) if len(voxels) else (0,0);bounds[key]=dict(low=float(lo),high=float(hi),voxels=len(voxels))
 dump(OUT/'patient_bounds.json',bounds)
paths={r['dicom']:r for r in read(OUT/'image_records.json')}
def normalize(path):
 _,body,box,flags=ORIGINAL(path);r=paths[str(path)];v=bounds[r['modality']+'_'+r['patient_id']];lo,hi=v['low'],v['high'];a=p.pydicom.dcmread(path).pixel_array.astype(np.float32)
 constant=bool(hi<=lo or a.max()==a.min());im=np.zeros_like(a) if constant or flags['empty_body'] else np.clip((a-lo)/(hi-lo),0,1).astype(np.float32)
 flags=dict(flags,constant=constant,low=lo,high=hi);return im,body,box,flags
# Reuse all frozen extraction, geometry, naming, prediction and spatial helpers.
geometry=p.geometry;image_tensor=p.image_tensor;crop_image=p.crop_image;distances=p.distances;select_n2=p.select_n2;predict=p.predict;OBJECTS=p.OBJECTS;ORGANS=p.ORGANS
