from experiment import d as out, prior, root
from src2.utils import sha256,write_json
from PIL import Image
import numpy as np,json,hashlib,io,sys,csv
arms=['frozen','control','clean'];dirs={a:(out if a=='clean' else prior)/('predict_'+a) for a in arms}
seals={a:json.loads((dirs[a]/'seal.json').read_text()) for a in arms}
for a,s in seals.items():
 assert s['labels_opened']==0 and s['protocol']==sha256((out if a=='clean' else prior)/'PROTOCOL.md')
 if a!='clean': assert sha256(dirs[a]/'seal.json')==json.loads((prior/'manifest.json').read_text())[a+'_prediction_seal']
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
old=json.loads((prior/'scores.json').read_text())
for scope in ['fit12','heldout4']:
 for a in ['control','frozen']:assert output[scope][a]==old[scope][a]
checks=json.loads((out/'loss_check.json').read_text())
assert checks['passed']
lines=['# Does a clean frozen teacher improve CT STEGO P1?','',
'One seed, two-branch P1 training, 500 updates, historical train patients only. Fit12 and four internal development holdouts. The single change is to use clean frozen features in each target affinity. No label enters the training loss, K8 fit or N2 naming. The six thresholds and decision procedure were fixed before training.','',
'| Cohort | Arm | Threshold | N2 | Liver IoU ± SD | Liver Dice ± SD | IoU at fixed .30 |','|---|---|---:|---:|---:|---:|---:|']
for scope in ['fit12','heldout4']:
 for a,r in output[scope].items():
  lines.append(f"| {scope} | {a} | {r['tau']:.2f} | {r['N2']} | {r['mean'][0]:.3f} ± {r['sd'][0]:.3f} | {r['mean'][1]:.3f} ± {r['sd'][1]:.3f} | {r['fixed_030'][0]:.3f} |")
lines+=['','| Internal holdout | Clean IoU | Original P1 IoU | Frozen IoU | Δ vs original | Δ vs frozen |','|---|---:|---:|---:|---:|---:|']
delta=[]
for p in hold:
 v={r[2]:r[4] for r in patientrows if r[0]=='heldout4' and r[1]==p}
 dc=v['clean']-v['control'];df=v['clean']-v['frozen'];delta.append([dc,df])
 lines.append(f"| {p} | {v['clean']:.3f} | {v['control']:.3f} | {v['frozen']:.3f} | {dc:+.3f} | {df:+.3f} |")
diff=np.array(delta)
lines+=['',f"Clean minus original on held-out IoU: {diff[:,0].mean():+.3f} points, {sum(diff[:,0]>0)}/4 improved. Clean minus frozen: {diff[:,1].mean():+.3f} points, {sum(diff[:,1]>0)}/4 improved.",'',
'## Training checks','',f"An independent numerical implementation agreed with the three production loss terms and the code gradients within tolerance. Largest term error {checks['max_term_error']:.3g}, largest code-gradient error {checks['max_gradient_error']:.3g}. Initialization and control/frozen score parity were checked. See loss_check.json, inputs.json, and the two complete.json files for monitors."]
for a,path in [('control',prior/'control/complete.json'),('clean',out/'clean/complete.json')]:
 h=json.loads(path.read_text());m=h['monitors'][-1]
 lines.append(f"- {a}: {h['batches']} batches, code std {m['code_std']:.5f}, cross-image cosine {m['cross_image_cosine']:.5f}, active clusters ≥1%: {sum(v>=.01 for v in m['cluster_usage'])}/8, collapse flag at any check: {any(s['collapse_detected'] for s in h['monitors'])}.")
lines+=['','All predictions were sealed before mask scoring. Each of 1,869 historical training masks opened once and logged with purpose. Thresholds were recorded before internal holdout scoring. Original validation patients 5, 6, 8 and 30 were excluded. The case count, single seed, and prior development use preclude an independent generalization claim. No deployed checkpoint or default setting was replaced.','',
'The teacher correction is exposed by --clean-teacher. This experiment tests only the effect of the teacher target on this downstream pipeline. It does not prove that the original objective is optimal or that other changes will improve segmentation.']
(out/'REPORT.md').write_text('\n'.join(lines)+'\n')
write_json(out/'manifest.json',{p.name:sha256(p) for p in [out/n for n in ['PROTOCOL.md','inputs.json','experiment.py','loss_check.py','loss_check.json','score.py','scores.json','patients.csv','score_reads.jsonl','REPORT.md','thresholds_before_holdout.json']]}|{a+'_prediction_seal':sha256(d/'seal.json') for a,d in dirs.items()})
print('\n'.join(lines),flush=True)
