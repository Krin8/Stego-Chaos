"""No ground truth: compare new CHAOS predictions against sealed Round12 masks."""
from runtime import OUT,ROOT,install,sha,stamp
install('saved_regression_completed')
import json,numpy as np
old=ROOT/'audit/round12/prototype_rerun';seal=json.loads((old/'DENSE_STAGE_A_SEAL.json').read_text());groups=json.loads((old/'predictions/groups.json').read_text());rows=[];blocked=[]
for seq in ['CT','T1DUAL','T2SPIR']:
 timing=OUT/'timing'/seq/'TIMING.json'
 if not timing.exists():blocked.append(seq+': timing not completed');continue
 rr=json.loads(__import__('pathlib').Path(groups[seq]['records']).read_text());lookup={r['sample_id']:i for i,r in enumerate(rr)}
 t=json.loads(timing.read_text());cells=groups[seq]['cells']
 pairs=[('A2','base_s1_t0.4'),('A3','shift_s1_t0.4'),('A5','shift_s1_t0.3'),('A4','B12_s1_t0.3')] if seq=='CT' else [('B1','base_s0.5_t0.3' if seq=='T1DUAL' else 'base_s0.5_t0.4'),('B3','base_s1_t0.5')]
 for p in t['patients']:
  r=p['records'][len(p['records'])//2];i=lookup[r['sample_id']];ref=old/'predictions'/seq/f'{i:04d}.npz'
  if ref.stat().st_flags&0x40000000:blocked.append(str(ref)+' online-only');continue
  assert sha(ref)==seal['files'][str(ref.relative_to(old))]
  with np.load(ref,allow_pickle=False) as f:saved=np.unpackbits(f['bits'],axis=-1)
  for arm,cell in pairs:
   n=next(j for j,c in enumerate(cells) if c[0]==cell);new=OUT/'timing'/seq/p['patient']/f"{r['index']:04d}_{arm}.npz"
   with np.load(new,allow_pickle=False) as f:shape=tuple(f['shape']);a=np.unpackbits(f['bits'],axis=-1)[...,:shape[-1]].reshape(shape)
   b=saved[n,...,:shape[-1]];err=int(np.count_nonzero(a!=b))
   rows.append(dict(sequence=seq,patient=p['patient'],sample_id=r['sample_id'],arm=arm,reference=cell,differing_pixels=err,compared_pixels=int(a.size),bitwise_equal=err==0,new_sha256=sha(new),reference_sha256=sha(ref)))
result={'timestamp':stamp(),'producer':'regression_saved.py','rows':rows,'blocked':blocked,'ground_truth_opened':0,'all_compared_masks_bitwise_equal':all(r['bitwise_equal'] for r in rows),'complete':not blocked}
(OUT/'SAVED_REGRESSION.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
