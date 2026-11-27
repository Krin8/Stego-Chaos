from pathlib import Path
import json,hashlib
O=Path(__file__).resolve().parent
def load(name):return json.loads((O/name).read_text())
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
r=load('results.json')
labels={'direct':'Direct shifted prompts + F1','frozen_hard':'Frozen features + K32 + cluster prompt names','trained_hard':'Trained STEGO + K32 + cluster prompt names','frozen_blend':'Frozen clusters + 80/20 prompt blend + F1','trained_blend':'STEGO clusters + 80/20 prompt blend + F1','direct_3d':'Direct shifted prompts + F1 + 3D cleanup','frozen_blend_3d':'Frozen blend + F1 + 3D cleanup','trained_blend_3d':'STEGO blend + F1 + 3D cleanup'}
o=['liver','spleen']
def ci(z):return f'{z[0]:+.2f} [{z[1]:+.2f}, {z[2]:+.2f}]'
lines=['# STEGO clustering with patch prompt naming on AMOS CT','','128 development cases across five held-out folds. Each case contributes one IoU per organ, pooled over native 512 × 512 pixels on every third axial slice. Baseline scores and all 256 organ/case TP, FP and FN triplets reproduce Round 18 exactly.','','| Pipeline | Liver IoU (%) | Spleen IoU (%) | Liver difference vs direct, pp [99% CI] | Spleen difference vs direct, pp [99% CI] |','|---|---:|---:|---:|---:|']
for key,label in labels.items():
    vals=[r[key][org] for org in o]
    lines.append(f'| {label} | '+ ' | '.join([f"{v['mean_iou']:.4f}" for v in vals]+[ci(v['vs_direct']) for v in vals])+' |')
lines+=['','## Effect of the trained head','','Each row compares trained and frozen cluster assignments at the same K with identical naming and processing. Bootstrap intervals use 10,000 paired case resamples, seed 20261124.','','| Matched pair | Liver difference (pp) [99% CI] | Spleen difference (pp) [99% CI] |','|---|---:|---:|']
for key in ['trained_hard','trained_blend','trained_blend_3d']:
    lines.append('| '+labels[key]+' | '+' | '.join(ci(r[key][org]['vs_frozen']) for org in o)+' |')
lines+=['','## Evaluation scope','','The experiment uses the Round 24 seed-0 whole-image final (1000-batch) head and its fold-specific K32 maps from the Amendment 4 CPU assignment path. Source maps were verified against their receipts. The Round 24 selection sidecar incident affected that round’s later scoring. This experiment uses independent prediction and scoring code and takes no configuration from those selection files.','',
'Each occupied cluster receives its highest-scoring word separately on each image, averaging the 15 frozen prompt probabilities across patches. Hard naming therefore allows several clusters per organ. In the secondary blend, each organ retains 80% of its original shifted patch probability plus 20% of the named cluster confidence. F1 uses the original fold-specific thresholds. Three-dimensional cleanup retains the largest 26-connected component in the stack of sampled slices. The experiment was exploratory, and the target was known before evaluation. All 128 prediction files for each processing stage were sealed before accessing the derived DEV masks. TEST and MRI accesses were zero.','',
'DECLARED.md records the choices made before scoring. results.json gives aggregate figures and paired differences, per_case.json gives case-level counts, and label_reads.jsonl records each derived target read.']
(O/'REPORT.md').write_text('\n'.join(lines)+'\n')
files=['DECLARED.md','evaluate.py','predictions_seal.json','cleanup_seal.json','per_case.json','results.json','label_reads.jsonl','REPORT.md','report.py']
(O/'MANIFEST.json').write_text(json.dumps({n:digest(O/n) for n in files},indent=2)+'\n')
