from run_heads import out,root
from src2.utils import sha256,write_json
from PIL import Image
import numpy as np,json,hashlib,io,sys,csv
arms=['frozen','control','aligned'];dirs={a:out/('predict_'+a) for a in arms}
seals={a:json.loads((dirs[a]/'seal.json').read_text()) for a in arms}
for a,s in seals.items():
 assert s['labels_opened']==0 and s['protocol']==sha256(out/'PROTOCOL.md')
 for r in s['rows']:
  assert sha256(dirs[a]/'predictions'/f"{r['i']}.npz")==r['sha']
rows=seals['control']['rows'];assert len(rows)==1869
for s in seals.values():assert [(r['sample'],r['fit']) for r in s['rows']]==[(r['sample'],r['fit']) for r in rows]
rd=root/'audit/round12/prototype_rerun';registry=rd/'mask_integrity_opens.jsonl'
assert sha256(registry)==json.loads((rd/'STAGE_B_INTEGRITY_PASS.json').read_text())['events_sha256']
paths={e['sample']:e for e in map(json.loads,registry.read_text().splitlines()) if e['sequence']=='CT' and e['patient'] not in {'5','6','8','30'}}
fit=sorted({r['patient'] for r in rows if r['fit']},key=int);hold=sorted({r['patient'] for r in rows if not r['fit']},key=int);assert len(fit)==12 and hold==['2','18','23','27']
taus=seals['frozen']['taus'];selected={};output={};patientrows=[]
def metrics(c):
 tp,fp,fn=np.moveaxis(c,-1,0)
 return np.stack([100.*tp/(tp+fp+fn),200.*tp/(2*tp+fp+fn)],axis=-1)
with (out/'score_reads.jsonl').open('x') as log:
 for isfit,pats in [(True,fit),(False,hold)]:
  counts={a:np.zeros((len(pats),len(taus) if isfit else 2,3),np.int64) for a in arms}
  for r in rows:
   if r['fit']!=isfit:continue
   p=r['patient'];e=paths[r['sample']];assert e['patient']==p and '/train/labels/' in e['path']
   with open(e['path'],'rb') as f:
    log.write(json.dumps(dict(sample=r['sample'],patient=p,path=e['path'],purpose='fit12 threshold' if isfit else 'heldout4 score'))+'\n')
    b=f.read()
   assert hashlib.sha256(b).hexdigest()==e['expected_sha256']
   y=np.asarray(Image.open(io.BytesIO(b)).convert('L'));assert np.all(np.isin(y,[0,255]))
   tr=np.packbits(y==255,axis=-1)
   def mass(m):return np.bitwise_count(m).sum(axis=(-2,-1),dtype=np.int64)
   for a in arms:
    with np.load(dirs[a]/'predictions'/f"{r['i']}.npz") as z:pred=z['bits']
    if not isfit:pred=pred[[selected[a],taus.index(.30)]]
    tp=mass(pred&tr);counts[a][pats.index(p)]+=np.stack([tp,mass(pred)-tp,mass(tr)-tp],axis=-1)
  key='fit12' if isfit else 'heldout4';output[key]={}
  for a in arms:
   v=metrics(counts[a])
   if isfit:selected[a]=int(v[:,:,0].mean(0).argmax())
   ix=selected[a] if isfit else 0;fix=taus.index(.30) if isfit else 1
   output[key][a]=dict(tau=taus[selected[a]],N2=seals[a]['naming']['selected_cluster'],mean=v[:,ix].mean(0).tolist(),sd=v[:,ix].std(0,ddof=1).tolist(),fixed_030=v[:,fix].mean(0).tolist())
   for j,p in enumerate(pats):patientrows.append([key,p,a,taus[selected[a]],*v[j,ix],*v[j,fix]])
  if isfit:write_json(out/'thresholds_before_holdout.json',{a:taus[k] for a,k in selected.items()})
write_json(out/'scores.json',output)
with (out/'patients.csv').open('x') as f:
 w=csv.writer(f);w.writerow(['scope','patient','arm','tau','IoU','Dice','IoU_at_030','Dice_at_030']);w.writerows(patientrows)
before=json.loads((out/'before.json').read_text())
lines=['# CT P1 correspondence training alignment','', 'Training sums the linear and nonlinear projections, while the optimized P1 K8 input is the unnormalized nonlinear projection alone. In the shipped checkpoint the cosine between those two embeddings is '+f"{before['full_vs_deployed_patch_cosine']:.3f}"+' on a fixed train batch. With dropout disabled both branches received gradients under the control loss. See before.json. The frozen teacher is also channel-dropped during training; the upstream-derived dropout and cosine objective were preserved for both arms. This test isolates which branch receives the loss, not cosine versus Euclidean geometry.','',
'One change: replace the code inside all three correspondence terms from linear + nonlinear to nonlinear only. Same teacher, random draws, dropout, weights, shifts and optimizer. The aligned head receives no gradient on the unused linear branch. Two freshly initialized seed-0 arms trained 500 batches each on fit12. Frozen B12 underwent no head training. All three received fit12-only K8, N2, size-25 guided filtering, identical threshold selection and native CT evaluation. Original four validation patients excluded.','',
'| Scope | Arm | Selected threshold | N2 | Liver IoU ± SD | Liver Dice ± SD | IoU at .30 |','|---|---|---:|---:|---:|---:|---:|']
for key,sc in output.items():
 for a,r in sc.items():
  lines.append(f"| {key} | {a} | {r['tau']} | {r['N2']} | {r['mean'][0]:.3f} ± {r['sd'][0]:.3f} | {r['mean'][1]:.3f} ± {r['sd'][1]:.3f} | {r['fixed_030'][0]:.3f} |")
h=output['heldout4'];diff=h['aligned']['mean'][0]-h['control']['mean'][0];df=h['aligned']['mean'][0]-h['frozen']['mean'][0]
lines+=['',f'Held-out difference, aligned minus control {diff:+.3f} points; aligned minus frozen {df:+.3f} points.','',
'Each patient contributes equally, with native pixel counts pooled across slices. Per-patient results are in patients.csv. This is one development split and one seed. All 16 historical training patients informed earlier work. Earlier Round 12 native transductive all-20 scores have different fits, naming and refinement and cannot be compared directly with these numbers. The tested threshold grid ends at 0.15. No threshold extrapolation or val-set selection. No change to shipped weights.']
(out/'REPORT.md').write_text('\n'.join(lines)+'\n')
write_json(out/'manifest.json',{p.name:sha256(p) for p in [out/n for n in ['PROTOCOL.md','before.json','run_heads.py','predict_arms.py','score.py','scores.json','patients.csv','score_reads.jsonl','REPORT.md','thresholds_before_holdout.json']]}|{a+'_prediction_seal':sha256(d/'seal.json') for a,d in dirs.items()})
print('\n'.join(lines[-13:]),flush=True)
