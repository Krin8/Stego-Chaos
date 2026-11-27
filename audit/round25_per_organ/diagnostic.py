from verify import *
import sys,zipfile,numpy as np
sys.path.insert(0,str(B))
from score_heldout import heldout_label,sel
sel.OUT=out
sel.HELDOUT_SEAL=h(B/'HELDOUT_GLOBAL_SEAL.json')
sel.gate=lambda unit:gate()
check(out/'SELECTION.json',(out/'SELECTION.sha256').read_text().split()[0])
choices={(r['fold'],r['arm']):r['K'] for r in read(out/'SELECTION.json')}
previous={r['case_id']:r['sha256'] for r in map(json.loads,(B/'LABEL_ACCESS_STAGEB.jsonl').read_text().splitlines()) if r['role']=='heldout_scoring'}
assert set(previous)==sel.DEV and sel.DEV.isdisjoint(sel.TEST)
local(sel.ARCH)
with zipfile.ZipFile(sel.ARCH) as z:
 for c in sorted(sel.DEV):
  gate();rec=read(B/'all_slice_cases'/f'{c}.json');fold=rec['fold']
  masks={}
  for arm,o in [('W','liver'),('R','spleen')]:
   row=next(v for v in rec['outputs'] if (v['arm'],v['batch'],v['K'])==(arm,0,choices[fold,arm]))
   with np.load(local(row['path']),allow_pickle=False) as arr:masks[o]=arr[o]
  overlap=int(np.bitwise_count(masks['liver']&masks['spleen']).sum())
  lab=heldout_label(z,c,fold)
  access=json.loads((out/'LABEL_ACCESS_STAGEB.jsonl').read_text().splitlines()[-1])
  assert access['sha256']==previous[c]
  spleen=lab==sel.IDS['spleen'];total=int(spleen.sum())
  inside=sum(int(sl[y:b,x:r].sum()) for sl,(y,x,b,r) in zip(spleen,rec['boxes']['R'],strict=True))
  with (out/'roi_overlap.jsonl').open('a') as f:print(json.dumps(dict(case=c,fold=fold,all_slices=len(lab),spleen_voxels=total,outside_voxels=total-inside,outside_fraction=(total-inside)/total if total else None,overlap_voxels=overlap)),file=f)
