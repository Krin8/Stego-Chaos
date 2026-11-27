from common import *
from data import CHAOS
import io,csv
rd=ROOT/'audit/round12/prototype_rerun'
sys.path.append(str(rd))
from calibration import analyze,bootstrap
guard(True)
seal=read(OUT/'STAGE_A_SEAL.json')
for name,h in seal['files'].items():assert sha(OUT/name)==h,name
fm=read(rd/'FINAL_MANIFEST.json')
assert sha(rd/'FINAL_MANIFEST.json')=='8ee600cccc53230ab32d930618aa0aa3203475f8c326b177e9b8e45938f6a623'
for name in ['cv_results.json','mask_integrity_opens.jsonl','calibration.py','stage_b_counts.npz','../../round9/AMENDED_FOLDS.json']:
 assert sha(rd/name)==fm['files'][name],name
events=[r for r in map(json.loads,(rd/'mask_integrity_opens.jsonl').read_text().splitlines()) if r['sequence']=='CT']
assert seal['samples']==[e['sample'] for e in events] and len(events)==2341
assert all(not Path(e['path']).stat().st_flags & 0x40000000 for e in events)
pats=sorted({r['patient'] for r in events},key=int)
grid=[(1.,v) for v in seal['thresholds']];counts=np.zeros((6,20,1,3),np.int64)
with (OUT/'score_reads.jsonl').open('x') as ledger:
 for i,e in enumerate(events):
  with Path(e['path']).open('rb') as f:
   ledger.write(json.dumps(dict(sample=e['sample'],path=e['path'],patient=e['patient'],utc=now(),purpose='fold calibration and scoring'))+'\n')
   raw=f.read()
  assert hashlib.sha256(raw).hexdigest()==e['expected_sha256']
  truth=np.packbits(np.asarray(CHAOS._load_mask(io.BytesIO(raw),'CT'))==1,axis=-1)
  with np.load(OUT/'predictions'/f'{i:04}.npz') as f:bits=f['bits']
  assert bits.shape==(6,512,64)
  def mass(v):return np.bitwise_count(v).sum(axis=(-2,-1),dtype=np.int64)
  tp=mass(bits&truth);counts[:,pats.index(e['patient']),0]+=np.stack([tp,mass(bits)-tp,mass(truth)-tp],-1)
def metric(c):
 tp,fp,fn=np.moveaxis(c,-1,0)
 return np.stack([100.*tp/(tp+fp+fn),200.*tp/(2*tp+fp+fn)],-1)
g=read(rd/'predictions/groups.json')['CT'];assert g['patients']==pats
with np.load(rd/'stage_b_counts.npz') as z: baseline=z['CT'][[i for i,c in enumerate(g['cells']) if c[1]=='B12']]
assert np.array_equal(counts[...,0]+counts[...,2],baseline[...,0]+baseline[...,2])
fi=[[pats.index(p) for p in f['test']] for f in read(ROOT/'audit/round9/AMENDED_FOLDS.json')['CT']]
v=metric(counts);b=metric(baseline)
s=analyze(grid,v,fi,(1.,.4));ref=analyze(grid,b,fi,(1.,.4))
assert ref['oof']==read(rd/'cv_results.json')['CT']['B12']['oof']
q=grid.index((1.,.30))
diff=np.asarray(s['oof'])[:,0]-np.asarray(ref['oof'])[:,0]
fixed=(v[q]-b[q])[:,0];fit=read(OUT/'fit.json')
summary=dict(p1=s,frozen=ref,temper=fit['temperature'],n1=fit['N1'],n2=fit['N2'],n3=fit['N3'],folds=fi,patients=pats,delta=diff.mean(0).tolist(),ci=[bootstrap(diff[:,j]) for j in range(2)],fixed_delta=fixed.mean(0).tolist(),fixed_ci=[bootstrap(fixed[:,j]) for j in range(2)],fixed_p1=v[q].mean(0).tolist(),fixed_b12=b[q].mean(0).tolist())
dump(OUT/'results.json',summary)
np.savez(OUT/'counts.npz',p1=counts,baseline=baseline)
with (OUT/'patients.csv').open('x') as f:
 w=csv.writer(f);w.writerow(['patient','fold','P1_tau','B12_tau','P1_IoU','P1_Dice','B12_IoU','B12_Dice','delta_IoU','delta_Dice'])
 for n,ids in enumerate(fi):
  for i in ids:w.writerow([pats[i],n+1,s['selected'][n][1],ref['selected'][n][1],*s['oof'][i][0],*ref['oof'][i][0],*diff[i]])
lines=['# CT P1 head versus frozen BiomedCLIP with matched K-means evaluation','', 'All 20 patients, 2,341 native slices. Patient-pooled percentages, equal patient weights, sample SD. Paired percentile bootstrap uses 10,000 draws and seed 20261015.', '',
'| Representation | OOF liver IoU ± SD | OOF liver Dice ± SD | Thresholds, folds 1–5 |','|---|---:|---:|---|']
for arm,x in [('Trained optimized P1 seed 0',s),('Frozen B12',ref)]:
 lines.append('| '+arm+' | '+' | '.join(f"{x['mean'][0][j]:.3f} ± {x['sample_sd'][0][j]:.3f}" for j in [0,1])+' | '+', '.join(str(p[1]) for p in x['selected'])+' |')
lines+=['',f"P1 minus frozen B12: {diff[:,0].mean():+.3f} IoU points, paired 99% CI {summary['ci'][0]}. At fixed 0.30: P1 {v[q,...,0].mean():.3f}% vs frozen {b[q,...,0].mean():.3f}% (difference {fixed[:,0].mean():+.3f}).",
'',f"Naming: P1 N1 {fit['N1']}, N2 {fit['N2']}, N3 {fit['N3']}. Frozen N3 {g['N3']['B12']['cluster']}. Abstentions score empty. All threshold cells:",'','| Threshold | P1 IoU | Frozen IoU |','|---:|---:|---:|']
for j,(_,t) in enumerate(grid):lines.append(f'| {t:.2f} | {v[j,...,0].mean():.3f} | {b[j,...,0].mean():.3f} |')
lines+=['','Same patients, B12 patch features, all-20 transductive K8 fit scope, N3 rule, native guided filter/radius 8, morphology, six thresholds, cross-validation folds and scoring. The existing optimized head alone transforms frozen patch vectors into unnormalized 70-D embeddings; clustering, temperature and naming are recomputed on each representation. No training or outcome-dependent choice. The stored P1 head was trained on 16 of these patients. All patients informed development.','',f"Stage A seal {sha(OUT/'STAGE_A_SEAL.json')}, zero mask opens. Stage B verified all {len(events)} CT masks against the Round 12 registry and reproduced the frozen comparator from its pooled counts. External generalization is unverified."]
(OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
dump(OUT/'manifest.json',dict(utc=now(),files={n:sha(OUT/n) for n in ['REPORT.md','patients.csv','counts.npz','results.json','score_reads.jsonl','score.py','STAGE_A_SEAL.json','PROTOCOL.md']},reference=sha(rd/'FINAL_MANIFEST.json')))
print('\n'.join(lines[:11]),flush=True)
