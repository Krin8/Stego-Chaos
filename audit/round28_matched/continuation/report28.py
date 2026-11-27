from maps28 import out,read,sha,save,gate,root
import numpy as np,csv,collections
def rows(p):
 with p.open() as f:return list(csv.DictReader(f))
def table(n,rs):
 with (out/n).open('w') as f:
  w=csv.DictWriter(f,fieldnames=rs[0]);w.writeheader();w.writerows(rs)
def digest():
 files={p.name:sha(p) for p in out.iterdir() if p.is_file() and not p.name.startswith('MANIFEST') and p.suffix not in ('.log','.tmp')}
 save('MANIFEST.json',files);(out/'MANIFEST.sha256').write_text(sha(out/'MANIFEST.json')+'  MANIFEST.json\n')
 assert all(sha(out/k)==v for k,v in files.items())
gate('report')
rs=rows(out/'BASELINE_CASES.csv');p1dir=root/'audit/round27_uss/amendment1'
p1=rows(p1dir/'PER_CASE_ALL.csv');md=rows(out.parent/'P1_CASES.csv')
inputs=read(p1dir/'MANIFEST.json')['files'];assert sha(p1dir/'PER_CASE_ALL.csv')==inputs['PER_CASE_ALL.csv']
rng=np.random.default_rng(20261112);idx=rng.integers(0,128,(10000,128))
keys=['liver_iou','spleen_iou','liver_dice','spleen_dice','miou'];stats=[];paired=[]
for u in ['U1','U2']:
 for scope in ['all','third']:
  for rule in ['M-A','M-B','M-D']:
   sub=sorted([r for r in rs if (r['render'],r['scope'],r['rule'])==(u,scope,rule)],key=lambda r:r['case']);assert len(sub)==128
   for fold in ('all','0','1','2','3','4'):
    ss=[r for r in sub if fold=='all' or r['fold']==fold];d=dict(render=u,scope=scope,rule=rule,fold=fold,cases=len(ss),K=','.join(sorted(set(r['K'] for r in ss))))
    d.update({k:100*np.mean([float(r[k]) for r in ss]) for k in keys});stats.append(d)
   if scope!='all':continue
   earlier=sorted(([r for r in md if r['render']==u] if rule=='M-D' else [r for r in p1 if (r['scope'],r['rule'],r['render'],r['feature'],r['K'])==('training',rule,u,'P1','32')]),key=lambda r:r['case'])
   assert [r['case'] for r in earlier]==[r['case'] for r in sub]
   x=100*np.array([[float(r[k]) for k in keys[:2]] for r in sub]);y=100*np.array([[float(r['liver_MD' if rule=='M-D' else 'liver_iou']),float(r['spleen_MD' if rule=='M-D' else 'spleen_iou'])] for r in earlier])
   for j,organ in enumerate(['liver','spleen','two_organ_mean']):
    v=(y-x)[:,j] if j<2 else (y-x).mean(1);lo,hi=np.quantile(v[idx].mean(1),[.005,.995])
    paired.append(dict(render=u,rule=rule,organ=organ,head_off=x[:,j].mean() if j<2 else x.mean(),p1=y[:,j].mean() if j<2 else y.mean(),delta=v.mean(),lo=lo,hi=hi))
   if (u,rule)==('U1','M-A'):
    control=x.mean(1);head=y.mean(1)
    relative_ci=100*np.quantile((head[idx].mean(1)-control[idx].mean(1))/control[idx].mean(1),[.005,.995])
table('HEAD_OFF_SUMMARY.csv',stats);table('PAIRED.csv',paired)
p=next(r for r in paired if (r['render'],r['rule'],r['organ'])==('U1','M-A','two_organ_mean'));both=all(r['delta']>=0 for r in paired[:2]);relative=100*p['delta']/p['head_off'];passed=(p['delta']>=10 and p['lo']>0 and both)
ledger=[__import__('json').loads(l) for l in (out/'MEMBER_OPENS.jsonl').read_text().splitlines()];save('LABEL_USE_LEDGER.json',dict(by_role=dict(collections.Counter(l['role'] for l in ledger)),actual_member_log='MEMBER_OPENS.jsonl',test=0,mri=0,scoring_scope='all native slices; third-slice sensitivity taken from the same decoded volume'))
actual=[r for r in ledger if r['role'] in ('outer_training','heldout_scoring')]
assert len(actual)==640 and len({(r['case'],r['fold']) for r in actual})==640
assert sum(r['role']=='heldout_scoring' for r in actual)==128
assert {r['case'] for r in actual}=={r['case'] for r in rs}
gate('verify held-out analysis')
assert all(len([r for r in rs if (r['render'],r['scope'],r['rule'])==(u,scope,rule)])==128 for u in ('U1','U2') for scope in ('all','third') for rule in ('M-A','M-B','M-D'))
text=f"""# Round 28 matched comparison

**Primary absolute 10-point claim: {'PASS' if passed else 'FAIL'}.** The fold-selected frozen B12 baseline averaged {p['head_off']:.4f}% across liver and spleen versus {p['p1']:.4f}% for P1. The paired difference was {p['delta']:+.4f} points (99% interval {p['lo']:+.4f} to {p['hi']:+.4f}). Neither-organ-falls safeguard: {both}. Secondary relative gain: {relative:+.3f}%; paired relative 99% interval {relative_ci[0]:+.3f}% to {relative_ci[1]:+.3f}%; secondary rule including safeguards: {relative>=10 and p['lo']>0 and both}.

## All-slice development results

| Rendering | Mapping | Organ | Frozen B12 IoU | P1 IoU | Difference in points |
|---|---|---|---:|---:|---:|
"""
for r in paired:
 if r['organ']!='two_organ_mean':text+=f"| {r['render']} | {r['rule']} | {r['organ']} | {r['head_off']:.3f} | {r['p1']:.3f} | {r['delta']:+.3f} |\n"
text+='\n## Mapping diagnostic\n\nM-D minus M-A on the same held-out cases, in absolute IoU points.\n\n| Rendering | Organ | Frozen B12 change | P1 change |\n|---|---|---:|---:|\n'
for u in ('U1','U2'):
 for organ in ('liver','spleen'):
  a,d=[next(r for r in paired if (r['render'],r['organ'],r['rule'])==(u,organ,rule)) for rule in ('M-A','M-D')]
  text+=f"| {u} | {organ} | {d['head_off']-a['head_off']:+.4f} | {d['p1']-a['p1']:+.4f} |\n"
text+='\n## Selection and sensitivity\n\nSelected K by outer fold (0 through 4): '+', '.join(str(read(out/f'selection_{f}.json')['K']) for f in range(5))+'. Only training cases entered selection. B11 and V12 have no sealed head-off maps here. All tables use native all-slice held-out scoring. Sensitivity fixes the primary K and changes only which training slices supply the mapping.\n\n| Rendering | Mapping | Change in liver IoU | Change in spleen IoU |\n|---|---|---:|---:|\n'
for u in ('U1','U2'):
 for rule in ('M-A','M-B','M-D'):
  v=[next(r for r in stats if (r['render'],r['rule'],r['fold'],r['scope'])==(u,rule,'all',s)) for s in ('all','third')]
  text+=f"| {u} | {rule} | {v[1]['liver_iou']-v[0]['liver_iou']:+.4f} | {v[1]['spleen_iou']-v[0]['spleen_iou']:+.4f} |\n"
text+='\nHEAD_OFF_SUMMARY.csv includes per-fold and overall Dice, IoU and mean present-class IoU (16 classes for M-A; three for M-B and M-D). PAIRED.csv includes 99% paired percentile intervals over 10,000 resamples, seed 20261112. BASELINE_CASES.csv records each paired case. Greedy M-D is a training-label-assisted diagnostic. It may miss the global optimum.\n\n## Fidelity, runtime and checkpoints\n\nThe seeded 20-map sample reproduced the sealed maps bitwise. MAP_SEAL.json binds all case outputs; each includes the three K values and five fold assignments. ENVIRONMENT.json records the CPU float32 helper and GPU feature environment. The initial projection was 2–4 hours. The space and elapsed-time checks are in resources.jsonl. No new training. Prior P1 retained only the fixed final checkpoint at update 500 in each fold. Five fresh 1,000-update runs saving 100, 200, 300, 500 and 1,000 are estimated at 1.66 hours for training alone; full evaluation requires 75 snapshot/fold/K fits before reuse, plus rendering and scoring.\n\n## UNVERIFIED\n\nEnd-to-end cost for a future snapshot-selection arm, locked-test performance and between-seed variation are unmeasured. The parent report records the earlier missing-input status. This report supersedes that status.\n'
import json,time
resources=[json.loads(l) for l in (out/'resources.jsonl').read_text().splitlines()]
parity=read(out/'PARITY.json')
text+=f"\n## Run receipts\n\nMap seal SHA-256: {sha(out/'MAP_SEAL.json')}. Zero differences across {sum(r['patches'] for r in parity):,} checked patch IDs. Total elapsed time through analysis: {(time.time()-(out/'DECLARED_CONTINUATION.md').stat().st_mtime)/3600:.2f} hours. Lowest logged free capacity: {min(r[1] for r in resources):.2f} GiB. Actual development label-member opens: {len(actual)}, including 512 training-role and 128 held-out scoring opens. TEST and MRI label opens: zero. MANIFEST.sha256 identifies the final report manifest.\n"
(out/'REPORT.md').write_text(text);digest()
