from helpers import *
R=guard();seal=read(OUT/'stageA_manifest.json');n=0
for field in ['scripts','outputs','dependencies']:
 for path,h in seal[field].items():assert sha(Path(path) if field=='dependencies' else OUT/path)==h,path;n+=1
assert sha(OUT/'score.py')==read(OUT/'scoring_script_seal.json')['sha256']
assert seal['timestamp']<read(OUT/'stageB_started.json')['timestamp']
reads=read(OUT/'stageA_ledger.json')['reads'];assert not any(any(t in r for t in ['/Ground/','phase0_label','scores.json','diagnostics.json']) for r in reads)
new=read(OUT/'scores.json');old=read(BASE/'round3/scores.json');checked=0
for r in new:
 for p0 in r['patients']:
  expected=scores(p0['counts']);assert abs(p0['iou']-expected['liver_iou'])<1e-12;assert abs(p0['dice']-expected['liver_dice'])<1e-12
 if r['rule'] not in ['N1','baseline_N2','baseline_N3']:continue
 rule=r['rule'].replace('baseline_','');z=[q for q in old if q['sequence']=='T2SPIR' and q['arm']=='repair_full_body' and q['rule']==rule and all(q[k]==r[k] for k in ['k','seed','organ','scale','method'])];assert len(z)==1;assert r['patients']==z[0]['patients'];checked+=1
for k in [8,16]:
 for seed in [0,1,2]:
  f=OUT/f'k{k}_s{seed}';names=read(f/'naming.json')['names'];paths=read(f/'predictions.json')
  for rule,names0 in names.items():
   for kind,source in paths[rule].items():
    a=np.load(source,mmap_mode='r')
    for o,ix in [('liver',[0]),('kidney',[1,2]),('spleen',[3])]:
     if names0[o] is None:assert not np.any(a[:,ix])
dump(OUT/'verification.json',dict(timestamp=stamp(),hashes_verified=n,baseline_score_rows_identical=checked,score_rows=len(new),arithmetic_verified=True,empty_abstentions_verified=True,stageA_labels_closed=True,seal_precedes_scoring=True,scoring_script_hash_verified=True));print('VERIFIED',n,'hashes;',checked,'baseline rows;',len(new),'score rows')
