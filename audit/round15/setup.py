from pathlib import Path
import json,csv,hashlib,random,math,collections
P=Path('audit/round15'); inputs={}
def read(p):
 p=Path(p)
 assert not p.stat().st_flags&0x40000000, str(p)+' online-only; no downloads'
 b=p.read_bytes();inputs[str(p)]=hashlib.sha256(b).hexdigest();return b.decode()
def save(n,o): (P/n).write_text(json.dumps(o,indent=2)+'\n')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
# Execution details declared before constructing census or split.
a=P/'SPLIT_ALGORITHM.md'
a.write_text('Seed 20261111. Exact metadata matches define groups. Strata are Site and Manufacturer model, with missing values explicit. Shuffle groups deterministically within sorted strata. Dynamic programming chooses a whole-group subset of exactly 80 never-opened cases, minimizing summed squared differences from proportional stratum quotas. Ties retain the first seeded solution. No labels are read. Geometry and spacing come from saved Round 13 header metadata because the CSV lacks them. Candidate hyperparameter grids remain deferred until a hashed pre-inference declaration; no development optimization in this round.\n')
a.with_suffix('.sha256').write_text(sha(a)+'\n')
meta={int(r['amos_id']):r for r in csv.DictReader(read('external_data/amos22/labeled_data_meta_0000_0599.csv').splitlines())}
headers=json.loads(read('audit/round13/HEADER_CENSUS.json'))['records']
doc=json.loads(read('external_data/amos22/extracted/amos22/dataset.json'));save('LABEL_DICTIONARY.json',doc['labels'])
opened=collections.defaultdict(set)
for e in map(json.loads,read('audit/round13/stage_b_ct/label_access.jsonl').splitlines()):
 if e['action']=='label_member_open':opened[e['case_id']].add('Round13 StageB CT')
for e in json.loads(read('audit/round14/LABEL_USE_LEDGER.json'))['opens']:
 if e['kind']=='label':opened[e['case']].add('Round14')
assert len(opened)==40
rows=[];groups=collections.defaultdict(list)
for h in headers:
 if h['modality_from_readme']!='CT':continue
 m=meta[h['numeric_id']];shape=h['shape'];sp=h['rule']['spacing']
 r={'case_id':h['case_id'],'public_split':h['split'],'dimensions':shape,'spacing_mm':sp,'site':m.get('Site') or 'MISSING','scanner':m.get("Manufacturer's Model Name") or 'MISSING','manufacturer':m.get('Manufacturer') or 'MISSING','age':m.get("Patient's Age") or 'MISSING','sex':m.get("Patient's Sex") or 'MISSING','label_open_tasks':sorted(opened[h['case_id']]),'pool':h['canonical_shape'][1:]==[512,512],'slices':h['canonical_shape'][0]}
 key=json.dumps([r[x] for x in ['site','scanner','manufacturer','age','sex','spacing_mm','dimensions']],sort_keys=True)
 r['group']=hashlib.sha256(key.encode()).hexdigest()[:16];rows.append(r)
 if r['pool']:groups[r['group']].append(r)
pool=[r for r in rows if r['pool']];locked=[r for r in rows if not r['pool']]
assert all(any(r['case_id']==c for r in pool) for c in opened if opened[c])
strata=collections.defaultdict(list)
for g,rs in sorted(groups.items()):
 if not any(r['label_open_tasks'] for r in rs):strata[(rs[0]['site'],rs[0]['scanner'])].append((g,rs))
elig=sum(len(rs) for gs in strata.values() for g,rs in gs);assert elig>=80
rng=random.Random(20261111);dp={0:(0,[])}
for s,gs in sorted(strata.items()):
 rng.shuffle(gs);local={0:[]}
 for g,rs in gs:
  for n,chosen in list(local.items())[::-1]:
   nn=n+len(rs)
   if nn<=80 and nn not in local:local[nn]=chosen+[g]
 target=80*sum(len(rs) for g,rs in gs)/elig;new={}
 for n,(cost,chosen) in dp.items():
  for k,gg in sorted(local.items()):
   if n+k>80:continue
   v=cost+(k-target)**2
   if n+k not in new or v<new[n+k][0]:new[n+k]=(v,chosen+gg)
 dp=new
assert 80 in dp,'No exact group-safe 80-case split'
testgroups=set(dp[80][1])
for r in rows:r['assignment']='locked-size-shift' if not r['pool'] else ('TEST' if r['group'] in testgroups else 'DEVELOPMENT')
for name in ['TEST','DEVELOPMENT','locked-size-shift']:
 ids=sorted(r['case_id'] for r in rows if r['assignment']==name);(P/(name+'.txt')).write_text('\n'.join(ids)+'\n')
save('CENSUS.json',rows);save('OPENED_LABEL_LEDGER.json',{'scope':'Recorded Round13/14 access; true never-opened outside recorded tasks UNVERIFIED','cases':[{k:r[k] for k in ['case_id','label_open_tasks','assignment']} for r in rows]})
splitcounts=collections.Counter((r['site'],r['scanner'],r['assignment']) for r in pool)
save('SPLIT_MANIFEST.json',{'seed':20261111,'test_cases':80,'development_cases':len(pool)-80,'eligible_never_opened_cases':elig,'groups':dict(groups),'strata':[{'site':s,'scanner':c,'split':a,'count':n} for (s,c,a),n in sorted(splitcounts.items())],'case_list_hashes':{n:sha(P/(n+'.txt')) for n in ['TEST','DEVELOPMENT','locked-size-shift']},'locked_test_labels':'Do not open until later frozen pipeline declaration'})
transfer=json.loads(read('audit/round13/stage_b_ct/SUMMARY.json'))
features=[]
for subset in ['DEVELOPMENT','TEST']:
 rs=[r for r in rows if r['assignment']==subset]
 for mode,n in [('all slices',sum(r['slices'] for r in rs)),('every third whole-volume slice',sum((r['slices']+2)//3 for r in rs))]:features.append({'split':subset,'sampling':mode,'slices':n,'bytes':n*28*28*768*2,'GiB':n*28*28*768*2/2**30})
save('FEATURE_PLAN.json',features)
scorer='audit/round13/stage_b_ct/scorers.py';read(scorer)
save('SCORER_PLAN.json',{'unchanged_source':scorer,'sha256':inputs[scorer],'planned_tests':['Perfect overlap','Disjoint masks','Empty truth/prediction','Absent liver','Pooling unequal slice areas','Two independent implementations agree'],'executed':False})
save('INPUT_HASHES.json',inputs)
save('LABEL_USE_LEDGER_SETUP.json',{'label_opens':0,'MRI_label_opens':0,'MRI_prediction_opens':0,'inference':0,'training':0,'downloads':0,'documentation_and_prior_logs_only':True})
lines=['# Round 15 setup','',f'CT cases: {len(rows)}. 512x512 pool: {len(pool)}. Locked size-shift: {len(locked)}. DEVELOPMENT: {len(pool)-80}; TEST: 80. The 40 previously opened cases are development-only.','', 'True patient identity is UNVERIFIED. Exact metadata groups remain in one split. Missing metadata cannot establish independent patients. Previously opened means documented opens; absence from logs is not proof against unrecorded access.','', '## Split counts by site/scanner','', '| Site | Scanner | Split | Cases |','|---|---|---|---:|']
lines += [f'| {s} | {c} | {a} | {n} |' for (s,c,a),n in sorted(splitcounts.items())]
lines += ['', '## B12 cache plan','', '| Split | Sampling | Slices | GiB payload |','|---|---|---:|---:|']
lines += [f"| {r['split']} | {r['sampling']} | {r['slices']} | {r['GiB']:.2f} |" for r in features]
lines += ['', 'Recommend every third slice over the whole DEVELOPMENT volume for the initial feature-cache plan (offset zero); full-volume inference/scoring must later cover the declared scoring scope. Organ-bearing range is unavailable without label use; no margin or organ-based slice selection is applied. Payload estimates exclude images, intermediate arrays, copies and k-means working memory. No features generated. Test remains locked.','', '## CHAOS-to-AMOS transfer, development history','', '| Arm | Mean liver IoU % | Mean Dice % |','|---|---:|---:|']
for a,v in transfer['arms'].items():lines.append(f"| {a} | {100*v['primary']['iou']['mean']:.3f} | {100*v['primary']['dice']['mean']:.3f} |")
lines += ['', '## Declared future design','', 'Liver only. Reselect K, CT window, thresholds and naming rules on DEVELOPMENT only. Five outer group folds, four inner group folds, seed 20261111; all learned components fitted inside training folds. Exact candidate grids require a hashed amendment before future inference. No CV executed. CHAOS transfer baseline preserved.','', '## Disk and access','', 'User approved reclaimable important-use capacity for setup; measured previously 368.77 GB (74.41 GB immediately free). Recheck before extraction. Only small metadata outputs created; no large scratch files or copy needed. Zero label opens; zero MRI prediction opens.','', '## UNVERIFIED','', 'True patient identity; unrecorded historical label access; complete all-round access-log inventory beyond documented Round13/14; future exact candidate grids; synthetic scorer regression (planned only); local availability of future volume inputs; feature working-memory overhead. Metadata CSV has no dimensions or spacing: those fields reuse saved Round13 headers. No external pixels or labels read.','', 'Setup artifacts are written. Ask user before any inference.']
(P/'SETUP_REPORT.md').write_text('\n'.join(lines)+'\n')
save('SETUP_MANIFEST.json',{'files':{str(f.name):sha(f) for f in P.iterdir() if f.is_file() and f.name not in ['SETUP_MANIFEST.json','SETUP_MANIFEST.sha256']},'label_opens':0})
(P/'SETUP_MANIFEST.sha256').write_text(sha(P/'SETUP_MANIFEST.json')+'\n')
print('COMPLETE',len(rows),len(pool),len(locked),len(pool)-80,80);print(features)
