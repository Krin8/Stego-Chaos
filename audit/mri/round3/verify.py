from pathlib import Path
import json,hashlib,datetime
import numpy as np
O=Path(__file__).resolve().parent;B=O.parent
read=lambda p:json.loads(p.read_text())
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for chunk in iter(lambda:f.read(8<<20),b''):h.update(chunk)
 return h.hexdigest()
checked={};records=[]
for base in [B,B/'round2',O]:
 path=base/'stageA_manifest.json';v=read(path);bad=[];n=0
 for field in ['outputs','scripts','dependencies']:
  for name,h in v.get(field,{}).items():
   p=Path(name) if field=='dependencies' else base/name
   if p not in checked:checked[p]=sha(p)
   if checked[p]!=h:bad.append(str(p))
   n+=1
 assert not bad,bad;records.append(dict(manifest=str(path),sha256=sha(path),verified_files=n,mismatches=bad))
reused=[]
for seq in ['T1DUAL','T2SPIR']:
 for arm,base in [('original_crop_all',B),('full_frame_body',B/'round2')]:
  for k in [8,16]:
   for seed in [0,1,2]:
    for method in ['hard','soft_f1']:
     old=base/seq/f'transductive_k{k}_s{seed}'/f'{method}_packed.npy';new=O/seq/arm/f'k{k}_s{seed}'/f'N3_{method}_packed.npy';assert np.array_equal(np.load(old,mmap_mode='r'),np.load(new,mmap_mode='r')),(old,new);reused.append(str(new.relative_to(O)))
for seq in ['T1DUAL','T2SPIR']:
 for arm in ['original_crop_all','original_crop_body','full_frame_all','full_frame_body']+(['repair_full_body'] if seq=='T2SPIR' else []):
  l=read(O/seq/arm/'stageA_ledger.json');bad=[p for p in l['reads'] if any(s in p for s in ['/Ground/','/labels/','/masks/','phase0_label','scores.json','naming_diagnostics.json','retention.json','grid_ceilings.json'])];assert not bad,bad
  records.append(dict(sequence=seq,arm=arm,forbidden_label_reads=bad))
assert read(O/'MASK_DECISION.json')['timestamp']<read(O/'T2SPIR/repair_full_body/stageA_ledger.json')['timestamp']<read(O/'stageA_manifest.json')['timestamp']<read(O/'stageB_ledger.json')['timestamp']
scores=read(O/'scores.json');assert len(scores)==3240
for r in scores:
 assert len(r['patients'])==20
 for p in r['patients']:
  tp,fp,fn,tn=p['counts'];assert abs(p['iou']-tp/max(1,tp+fp+fn))<1e-12;assert abs(p['dice']-2*tp/max(1,2*tp+fp+fn))<1e-12
  if r['abstained']:assert tp+fp==0
 for m in ['iou','dice']:assert abs(np.mean([p[m] for p in r['patients']])-r['summary'][m]['mean'])<1e-12
# New grid diagnostic must exactly reproduce the same inherited round2 grids.
old=read(B/'round2/grid_ceilings.json')
for r in read(O/'grid_ceilings.json'):
 v=next(v for v in old if v['grid']==28 and all(v[k]==r[k] for k in ['sequence','frame','organ']));assert v['patients']==r['patients']
out=dict(timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(),checks=records,exact_reused_prediction_files=len(reused),score_rows=len(scores),counts_and_abstentions_verified=True,grid_reproduction_verified=True)
(O/'verification.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
