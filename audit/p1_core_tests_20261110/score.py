from common import *
import hashlib,io,stat,csv
from PIL import Image
record_command();verify_protocol()
seal=json.loads((HERE/'STAGE_A_SEAL.json').read_text());assert sha256(HERE/'STAGE_A_SEAL.json')==(HERE/'STAGE_A_SEAL.sha256').read_text().strip()
for p,h in seal['files'].items():assert sha256(Path(p))==h,p
names=seal['readouts'];dirs={n:HERE/('retry_C1_raw' if n=='C1_raw' else 'predict_'+n) for n in names};seals={n:json.loads((dirs[n]/'seal.json').read_text()) for n in names};rows=seals[names[0]]['rows']
for s in seals.values():assert [(r['i'],r['patient'],r['fit']) for r in s['rows']]==[(r['i'],r['patient'],r['fit']) for r in rows]
reg=ROOT/'audit/round12/prototype_rerun/mask_integrity_opens.jsonl';integrity=json.loads((reg.parent/'STAGE_B_INTEGRITY_PASS.json').read_text());assert sha256(reg)==integrity['events_sha256']
paths={e['sample']:e for e in map(json.loads,reg.read_text().splitlines()) if e['sequence']=='CT' and e['patient'] not in EXCLUDED}
pending=[]
for r in rows:
 e=paths[r['sample']];assert e['patient']==r['patient'] and r['patient'] not in EXCLUDED
 if Path(e['path']).stat().st_flags&0x40000000:pending.append(e['path'])
if pending:
 (HERE/'MASKS_PENDING.txt').write_text('\n'.join(pending)+'\n');raise RuntimeError(f'{len(pending)} scoring masks online-only; no masks opened')
# 19 maps: hard; six soft thresholds; six soft+morph; six guided+F1.
selected={};allcounts={};csvrows=[];ix=(np.arange(224)*512//224).astype(int)
def mass(a):return np.bitwise_count(a).sum(axis=(-2,-1),dtype=np.int64)
def metric(c):
 tp,fp,fn=np.moveaxis(c,-1,0);return np.stack([100*tp/np.maximum(tp+fp+fn,1),200*tp/np.maximum(2*tp+fp+fn,1)],-1)
with (HERE/'label_reads.jsonl').open('x') as ledger:
 for fitflag,scope in [(True,'fit12'),(False,'holdout4')]:
  pats=sorted({r['patient'] for r in rows if r['fit']==fitflag},key=int)
  counts={n:np.zeros((len(pats),2,19,3),np.int64) for n in names}
  for r in rows:
   if r['fit']!=fitflag:continue
   e=paths[r['sample']];ledger.write(json.dumps(dict(patient=r['patient'],sample=r['sample'],path=e['path'],purpose='fit threshold selection and diagnostics' if fitflag else 'heldout scoring only'))+'\n');ledger.flush()
   with open(e['path'],'rb') as f:b=f.read()
   assert hashlib.sha256(b).hexdigest()==e['expected_sha256'],e['path']
   y=np.asarray(Image.open(io.BytesIO(b)).convert('L'));assert np.all(np.isin(y,[0,255]));y=y==255
   truth=[np.packbits(y,axis=-1),np.packbits(y[ix[:,None],ix],axis=-1)]
   for n in names:
    with np.load(dirs[n]/'predictions'/f"{r['i']}.npz") as z:bits=z['bits']
    bits224=np.packbits(np.unpackbits(bits[:,ix,:],axis=-1)[:,:,ix],axis=-1)
    for sc,(pr,tr) in enumerate(zip((bits,bits224),truth)):
     tp=mass(pr&tr);counts[n][pats.index(r['patient']),sc]+=np.stack([tp,mass(pr)-tp,mass(tr)-tp],-1)
  allcounts[scope]=dict(patients=pats,counts={n:c.tolist() for n,c in counts.items()})
  for n in names:
   v=metric(counts[n])
   if fitflag:selected[n]=int(v[:,0,13:19,0].mean(0).argmax())
   for j,p in enumerate(pats):
    for sc,frame in enumerate(('native512','224')):
     for stage,k in [('hard',0),('soft_only',1+selected[n]),('soft_morph',7+selected[n]),('F1_selected',13+selected[n]),('F1_030',15)]:
      csvrows.append([scope,p,n,frame,stage,TAUS[selected[n]],*v[j,sc,k]])
  if fitflag:
   write_json(HERE/'THRESHOLDS_BEFORE_HOLDOUT.json',{n:dict(index=k,threshold=TAUS[k],edge=k in (0,5)) for n,k in selected.items()})
   (HERE/'THRESHOLDS_BEFORE_HOLDOUT.sha256').write_text(sha256(HERE/'THRESHOLDS_BEFORE_HOLDOUT.json')+'\n')
write_json(HERE/'counts.json',allcounts)
with (HERE/'patients.csv').open('x') as f:
 w=csv.writer(f);w.writerow(['scope','patient','readout','frame','stage','tau','IoU','Dice']);w.writerows(csvrows)
print('SCORING_DONE',flush=True)
