from pathlib import Path
import hashlib,json
import numpy as np
p=Path(__file__).resolve().parent;a=p.parents[1]
def sha(path):
 with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(q):return json.loads(q.read_text())
seals={}
for name,folder,file in [('E0',p,'e0_seal'),('D2',a/'eagle_r4','grid_seal')]:
 q=folder/(file+'.json');assert sha(q)==(folder/(file+'.sha256')).read_text().split()[0];seals[name]=read(q)['rows']
records=read(a/'naming/image_records.json');keys=sorted({'0.30',read(p/'e0_decision.json')['selected']})
counts={}
for index,h in seals['E0'].items():
 i=int(index);r=records[i];assert r['split']=='train'
 n=f'{i:04d}.npz';student=p/'e0_masks'/n;teacher=a/'eagle_r4/grid'/n
 assert sha(student)==h and sha(teacher)==seals['D2'][index]['sha256']
 with np.load(teacher) as z:y=z['T1_0.30']
 with np.load(student) as z:
  for k in keys:
   u=int(np.unpackbits(y|z[k]).sum());t=int(np.unpackbits(y&z[k]).sum())
   counts.setdefault(k,{}).setdefault(r['patient'],np.zeros(2,int))[:]+=[t,u]
out={}
for k,by in counts.items():
 vals={pt:100*t/max(1,u) for pt,(t,u) in by.items()};out[k]=dict(patients=vals,mean=np.mean(list(vals.values())),sd=np.std(list(vals.values()),ddof=1))
(p/'e0_teacher_agreement.json').write_text(json.dumps(out,indent=1))
