from common import *
import csv
record_command();verify_protocol()
rows=list(csv.DictReader((HERE/'patients.csv').open()))
for r in rows:r['IoU']=float(r['IoU']);r['Dice']=float(r['Dice'])
thresholds=json.loads((HERE/'THRESHOLDS_BEFORE_HOLDOUT.json').read_text());names=list(thresholds)
def group(name,stage='F1_selected',scope='holdout4',frame='native512'):
 rr=[r for r in rows if r['readout']==name and r['stage']==stage and r['scope']==scope and r['frame']==frame]
 return {r['patient']:np.array([r['IoU'],r['Dice']]) for r in rr}
def avg(g):
 a=np.array(list(g.values()));return a.mean(0),a.std(0,ddof=1)
def delta(a,b):
 return {p:(a[p]-b[p]).tolist() for p in a}
results={};rule={}
for n in names:
 results[n]={sc:{fr:{st:dict(mean=avg(group(n,st,sc,fr))[0].tolist(),sd=avg(group(n,st,sc,fr))[1].tolist(),patients={p:v.tolist() for p,v in group(n,st,sc,fr).items()}) for st in ('hard','soft_only','soft_morph','F1_selected','F1_030')} for fr in ('native512','224')} for sc in ('fit12','holdout4')}
for mode in ('C_nl_L2','C_full_L2','A_nl_L2'):
 each=[]
 for seed in (0,1):
  n=mode[0]+str(seed)+mode[1:];control=f'C{seed}_raw';a=group(n);b=group(control);f=group('frozen');d=delta(a,b);df=delta(a,f)
  dd=np.array(list(d.values()))[:,0];fd=np.array(list(df.values()))[:,0];harddiff=float(avg(group(n,'hard'))[0][0]-avg(group(control,'hard'))[0][0])
  each.append(dict(seed=seed,delta_vs_control=float(dd.mean()),delta_vs_frozen=float(fd.mean()),improved_control=int((dd>0).sum()),hard_delta=harddiff,per_patient_vs_control=d,per_patient_vs_frozen=df,passes=bool(dd.mean()>0 and fd.mean()>0 and (dd>0).sum()>=3 and harddiff>=0)))
 rule[mode]=dict(seeds=each,passes_both=all(e['passes'] for e in each))
lines=['# Clean-teacher P1 core-training tests','', 'Exploratory internal holdout: fit12 / heldout patients 2,18,23,27; original validation 5,6,8,30 excluded. These development patients have informed previous choices. All training label-free, fit masks select thresholds, heldout masks score only after selection. This is not a five-fold OOF or external result.','', '## Matched native512 results','', '| Readout | Fit IoU | Holdout hard IoU | Holdout F1 IoU ± SD | Holdout Dice ± SD | Threshold | Edge |','|---|---:|---:|---:|---:|---:|---|']
for n in names:
 a=results[n]['holdout4']['native512'];b=results[n]['fit12']['native512'];t=thresholds[n];m=a['F1_selected'];lines.append(f"| {n} | {b['F1_selected']['mean'][0]:.3f} | {a['hard']['mean'][0]:.3f} | {m['mean'][0]:.3f} ± {m['sd'][0]:.3f} | {m['mean'][1]:.3f} ± {m['sd'][1]:.3f} | {t['threshold']} | {t['edge']} |")
lines+=['','C_raw: combined-head clean-teacher training, historical nonlinear/raw readout. C_nl_L2: same checkpoint, normalize nonlinear codes only. C_full_L2: same checkpoint, full summed normalized codes. A_nl_L2: nonlinear-only clean-teacher loss, normalized nonlinear readout. Frozen: original normalized B12; identical verified prior fit12 centers reused. Normalized-vector Lloyd Kmeans is not spherical Kmeans because centers are not renormalized.','', '## Calibration/refinement decomposition','', '| Readout | Hard | Soft threshold only | Soft + morphology | Guided F1 selected | Guided F1 fixed .30 |','|---|---:|---:|---:|---:|---:|']
for n in names:
 a=results[n]['holdout4']['native512'];lines.append('| '+n+' | '+' | '.join(f"{a[k]['mean'][0]:.3f}" for k in ('hard','soft_only','soft_morph','F1_selected','F1_030'))+' |')
lines+=['','Intermediate soft/morphology scores use the threshold selected for guided F1 on fit12; they are diagnostic, not independently tuned methods. Hard uses nearest native inverse; probability uses bilinear inverse.','', '## Predeclared improvement screen','', '| Candidate | Seed | Δ vs control | Δ vs frozen | Patients improved/4 | Hard Δ vs control | Pass |','|---|---:|---:|---:|---:|---:|---|']
for n,r in rule.items():
 for e in r['seeds']:lines.append(f"| {n} | {e['seed']} | {e['delta_vs_control']:+.3f} | {e['delta_vs_frozen']:+.3f} | {e['improved_control']} | {e['hard_delta']:+.3f} | {e['passes']} |")
passed=[n for n,r in rule.items() if r['passes_both']];lines+=['', 'Candidates satisfying the predeclared screen on both seeds: '+(', '.join(passed) if passed else 'none; retain clean-teacher control')+'. No candidate is automatically deployed.','', '## Training and reliability','', '| Run | Batches | Deployed std | Cross-image cosine | Active clusters >=1% | Collapse stop |','|---|---:|---:|---:|---:|---|']
for n in ('C0','A0','C1','A1'):
 d=HERE/n;complete=json.loads((d/'complete.json').read_text());mon=[json.loads(l) for l in (d/'train.jsonl').read_text().splitlines() if 'deployed' in l][-1];v=mon['deployed'];lines.append(f"| {n} | {complete['batches']} | {v['code_std']:.6f} | {v['cross_image_cosine']:.6f} | {sum(x>=.01 for x in v['usage'])} | {complete['stopped']} |")
# Seed0 replication is an additional no-label consistency check, not selection.
a=torch.load(HERE/'C0/final.pt',weights_only=True,map_location='cpu')['state_dict'];b=torch.load(ROOT/'audit/p1_clean_teacher/clean/final.pt',weights_only=True,map_location='cpu')['state_dict'];mx=max(float((a[k]-b[k]).abs().max()) for k in a)
lines+=['',f'Seed0 control versus earlier clean-teacher checkpoint: maximum parameter difference {mx:.12g}. Reliability checks: CHECKS.json (deterministic same seed, distinct seeds, clean teacher, correct branch gradients, RNG/optimizer serialization, monitor RNG isolation, 3-check stop/reset logic). Actual production source remains untouched; improvements to seed and stopping behavior exist only in audit runner.','', '## Label and artifact ledger','', 'Stage A: zero label opens. 44 existing online-only training PNG images were materialized with explicit user approval; hydration.jsonl records filesystem availability. All nine readouts sealed before scoring. Stage B logs each historical train mask once, fit12 before holdout4; no patient 5,6,8,30 mask reads.','',f"Stage A seal SHA256: `{sha256(HERE/'STAGE_A_SEAL.json')}`.",f"Threshold selection SHA256: `{sha256(HERE/'THRESHOLDS_BEFORE_HOLDOUT.json')}`.",'', '## Limits / UNVERIFIED','', '- Two training seeds, one repeatedly used internal patient split; no untouched or external claim, no CI at n4.','- One Kmeans seed per readout (three initializations); clustering seed variance unmeasured.','- Normalized deployment aligns direction-based geometry but bilinear sampling before loss normalization still differs from normalizing full-grid features before clustering.','- Fixed grid edge settings are flagged; no grid extension.','- F1 parameters and earlier pipeline choices were label-assisted. Any improvement needs full patient-wise training OOF with matched calibration before leaderboard claims.','- No new losses, weights, shifts or production checkpoints adopted.']
write_json(HERE/'summary.json',dict(results=results,rule=rule,seed0_prior_max_parameter_difference=mx))
(HERE/'REPORT.md').write_text('\n'.join(lines)+'\n')
# Verify original inputs/source still match pre-run identities.
original=json.loads((HERE/'INPUTS.json').read_text());changed=[]
for p,h in original['hashes'].items():
 if '/src2/' in p and p.endswith('.py') and sha256(Path(p))!=h:changed.append(p)
assert not changed,changed
artifacts={str(p.relative_to(HERE)):sha256(p) for p in HERE.rglob('*') if p.is_file() and '__pycache__' not in str(p) and p.name not in ('MANIFEST.json','MANIFEST.sha256','training.lock','commands.txt') and '/predictions/' not in str(p)}
write_json(HERE/'MANIFEST.json',dict(artifacts=artifacts,predictions_bound_by='STAGE_A_SEAL.json',original_source_unchanged=True))
(HERE/'MANIFEST.sha256').write_text(sha256(HERE/'MANIFEST.json')+'\n')
print('\n'.join(lines[:22]),flush=True)
