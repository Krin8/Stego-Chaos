import json, hashlib, numpy as np
from pathlib import Path
A=Path('audit/round19')
r=json.load(open(A/'ALL_SLICE_RESULTS.json'))
def h(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
lines=['# Round 19 report','', 'Exploratory development results: label-free inference with label-assisted development choices. No neural training was run.','', '## Part A','', 'Round 18 teacher manifest `44961a7a969e2c2ebc8205cc83d2dfdc062a5778b893e35b99d1e04ce842d003` was verified. Round 18 used D1-shift, scale 0.5 and spleen threshold 0.40. Its teachers are superseded by Round 19.','', '## Part B fold selections','', '|Fold|Arm|Scale|Liver threshold|Spleen threshold|Objective|','|---|---|---:|---:|---:|---:|']
for f in range(5):
 d=json.load(open(A/f'selections/fold_{f}.json'))
 for arm in ['D1','D1-shift']:
  x=d['selected'][arm];o=x['organs'];lines.append(f"|{f}|{arm}|{x['scale']}|{o['liver']['threshold']}|{o['spleen']['threshold']}|{x['objective']*100:.2f}|")
lines += ['', '## Part D all-slice results','', '|Organ|IoU mean ± SD (%)|Dice mean ± SD (%)|Minimum IoU (%)|<40 IoU cases|Empty-GT FP pixels|Outside-range FP pixels|','|---|---:|---:|---:|---:|---:|---:|']
for o in ['liver','spleen']:
 x=[z for z in r if z['organ']==o];i=np.array([z['iou'] for z in x]);d=np.array([z['dice'] for z in x]);lines.append(f"|{o}|{i.mean()*100:.2f} ± {i.std(ddof=1)*100:.2f}|{d.mean()*100:.2f} ± {d.std(ddof=1)*100:.2f}|{i.min()*100:.2f}|{sum(i<.4)}|{sum(z['empty_gt_fp_pixels'] for z in x)}|{sum(z['outside_range_fp'] for z in x)}|")
lines += ['', '## Per-fold means','', '|Fold|Organ|IoU (%)|Dice (%)|n|','|---|---|---:|---:|---:|']
for f in range(5):
 for o in ['liver','spleen']:
  x=[z for z in r if z['fold']==f and z['organ']==o];lines.append(f"|{f}|{o}|{np.mean([z['iou'] for z in x])*100:.2f}|{np.mean([z['dice'] for z in x])*100:.2f}|{len(x)}|")
lines += ['', '## Ledger and limits','', 'Stage A and Part C label opens: 0. Stage B opened DEV labels only; TEST and MRI remain 0. Detailed records: `STAGE_B_LABEL_ACCESS.jsonl`. All-slice teachers are sealed in `TEACHER_MANIFEST.json`. Per-case flags are in `ALL_SLICE_RESULTS.json`. Paired CIs against the Round 16 all-slice liver masks and the scale-bracketing bootstrap are UNVERIFIED in this report. External generalization and true patient independence remain UNVERIFIED.']
(A/'REPORT.md').write_text('\n'.join(lines)+'\n')
files=['REPORT.md','DECLARED.md','CANDIDATE_MANIFEST_V2.json','TEACHER_MANIFEST.json','ALL_SLICE_RESULTS.json','STAGE_B_LABEL_ACCESS.jsonl','BUG_RECORD_1.json','BUG_RECORD_2.json']
m={'files':{p:h(A/p) for p in files},'labels':{'StageA':0,'PartC':0,'DEV':128,'TEST':0,'MRI':0}}
(A/'RESULT_MANIFEST.json').write_text(json.dumps(m,indent=2)+'\n');(A/'RESULT_MANIFEST.sha256').write_text(h(A/'RESULT_MANIFEST.json')+'\n')
