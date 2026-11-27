import json, gzip, zipfile, hashlib, datetime, sys
from pathlib import Path
import numpy as np, nibabel as nib
ROOT=Path(__file__).resolve().parents[2]; A=ROOT/'audit/round19'; SCR=Path.home()/'stego_scratch/round19'
DEV=set((ROOT/'audit/round15/DEVELOPMENT.txt').read_text().split())
rows={r['case_id']:r for r in json.loads((ROOT/'audit/round13/HEADER_CENSUS.json').read_text())['records'] if r['case_id'] in DEV}
folds=json.loads((A/'CANDIDATE_MANIFEST_V2.json').read_text())['folds']
def sha(p):
 h=hashlib.sha256();
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def counts(p,g):
 tp=int(np.count_nonzero(p&g)); fp=int(np.count_nonzero(p&~g)); fn=int(np.count_nonzero(~p&g)); return tp,fp,fn
def met(c):
 tp,fp,fn=c; u=tp+fp+fn; d=2*tp+fp+fn; return (tp/u if u else 0.,2*tp/d if d else 0.)
access=A/'STAGE_B_LABEL_ACCESS.jsonl'; results=[]
with zipfile.ZipFile(ROOT/'external_data/amos22/amos22.zip') as z:
 for c in sorted(DEV):
  rec=rows[c]; member=rec['source_zip_member'].replace('/imagesTr/','/labelsTr/').replace('/imagesVa/','/labelsVa/')
  blob=z.read(member)
  with access.open('a') as f:f.write(json.dumps({'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'action':'label_member_open_round19_all_slice','member':member,'case':c,'purpose':'all-slice teacher scoring','TEST':False,'MRI':False})+'\n')
  nii=nib.Nifti1Image.from_bytes(gzip.decompress(blob)); arr=np.asarray(nii.dataobj)
  # AMOS labels are canonicalized by the frozen geometry helper used in prior rounds.
  from importlib.util import spec_from_file_location,module_from_spec
  sys.path.insert(0,str(ROOT/'audit/round13'))
  sp=spec_from_file_location('geo',ROOT/'audit/round13/geometry.py');m=module_from_spec(sp);sp.loader.exec_module(m)
  lab=m.to_canonical(arr,rec['rule']); zidx=list(range(lab.shape[0]))
  u=json.loads((SCR/'teachers'/c/'UNIT_SEAL.json').read_text());
  with np.load(SCR/'teachers'/c/'teacher_masks.npz') as q: bits=q['bits']; pred=np.unpackbits(bits,axis=-1)[...,:512].astype(bool)
  for oi,org in enumerate(['liver','spleen']):
   gt=lab==[6,1][oi]; p=pred[oi]; cts=counts(p,gt); iou,dice=met(cts); present=np.flatnonzero(gt.reshape(gt.shape[0],-1).any(1)); empty=~gt.reshape(gt.shape[0],-1).any(1); outside=int(p[(np.arange(p.shape[0])<present[0]) | (np.arange(p.shape[0])>present[-1])].sum()) if len(present) else int(p.sum()); results.append(dict(case=c,organ=org,iou=iou,dice=dice,tp=cts[0],fp=cts[1],fn=cts[2],empty_gt_slices=int(empty.sum()),empty_gt_fp_pixels=int(p[empty].sum()),outside_range_fp=outside,fold=next(int(f) for f,v in folds.items() if c in v)))
(A/'ALL_SLICE_RESULTS.json').write_text(json.dumps(results,indent=2)+'\n')
