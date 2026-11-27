from pathlib import Path
import json, hashlib
import numpy as np

folder=Path(__file__).resolve().parent
def load(path):return json.loads(path.read_text())
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
seal=load(folder/'seal.json')
names=load(folder/'naming.json')
scores=load(folder/'results.json')
rows=load(folder/'per_case.json')
refs=load(folder.parent/'p1_cosine_comparison/cosine/results.json')['fixed']
folds=load(Path.home()/'stego_scratch/round16_v2/fold_membership.json')['folds']
fold_of={c:int(f) for f,cs in folds.items() for c in cs}
assert len(rows)==128*2*3*2 and len(seal['cases'])==128
assert len({(r['case'],r['k'],r['arm'],r['organ']) for r in rows})==len(rows)
assert set(fold_of)==set(seal['cases'])
ledger=[json.loads(i)['case'] for i in (folder/'label_reads.jsonl').read_text().splitlines()]
assert set(ledger)==set(seal['cases']) and len(ledger)==128
assert all(sha(folder/'predictions'/f'{c}.npz')==r['sha256'] for c,r in seal['cases'].items())
assert seal['code']==sha(folder/'run.py') and seal['naming']==sha(folder/'naming.json')
prior=json.loads((folder.parent/'p1_cosine_comparison/cosine/per_case.json').read_text())
lookup={(r['case'],r['k'],r['organ']):r['iou'] for r in prior}
boot=np.random.default_rng(20261124).integers(0,128,(10000,128))
lines=['# N1 naming with P1 cosine cluster scores','','Every third slice on the 128 AMOS CT development cases. The primary comparison uses the two prespecified K values, the original optimized P1 head and the sealed spherical K-means centres. For each held-out case, its fold named exactly one cluster per organ using crops from the other four folds. Each cluster used the 200 highest-cosine eligible body patches. The N1 crop encoder, crop and resize routines, and CT liver and spleen text vectors were reused from the frozen pipeline. The ranking used population z-scores per prompt.','',
'Hard assigns each patch to the centre with the highest cosine similarity. Soft converts cosine scores to memberships with the label-free CHAOS-fit margin temperature, then uses the named cluster’s membership and the P1 F1 chain at 0.30. The 3D row adds the largest 26-connected component across the sampled slices. Scores are mean case IoU in percent from native pixels.','',
'| K | Readout | Liver IoU (%) | Spleen IoU (%) |','|---:|---|---:|---:|']
for k in [8,32]:
    for a in ['hard','F1','F1+3D']:
        r=scores[f'{k} {a}'];lines.append(f"| {k} | N1 {a} | {r['liver']:.4f} | {r['spleen']:.4f} |")
    liver,spleen=refs[str(k)]
    lines.append(f'| {k} | Prior prompt-mask majority + 3D | {liver:.4f} | {spleen:.4f} |')
lines+=['| — | Direct prompts + F1 + 3D | %.4f | %.4f |'%tuple(refs['0']),'','## N1 winners (IDs indexed from zero)','','| Fold | K=8 liver | K=8 spleen | K=32 liver | K=32 spleen |','|---|---:|---:|---:|---:|']
for f in range(5):
    ids=names[f'f{f}_K8']+names[f'f{f}_K32']
    lines.append(f'| {f} | '+' | '.join(map(str,ids))+' |')
lines+=['','## Comparisons on the same sampled slices','','N1 soft + F1 + 3D versus prior cosine cluster voting with cleanup. This compares whole readouts; it changes the naming and the mask construction. The 99% paired intervals use 10,000 case resamples, seed 20261124.']
for k in [8,32]:
    for org in ['liver','spleen']:
        dr=np.array([r['iou']-lookup[r['case'],k,org] for r in sorted(rows,key=lambda r:r['case']) if r['k']==k and r['arm']=='F1+3D' and r['organ']==org])
        lo,hi=np.quantile(dr[boot].mean(1),[.005,.995])
        lines.append(f'- K={k} {org}: {dr.mean():+.3f} points [{lo:+.3f}, {hi:+.3f}].')
lines+=['','All predictions were sealed before derived DEV targets were opened. Target reads are logged by case. This is an exploratory development comparison; results for other K values, other thresholds, all axial slices and the locked test set are unmeasured here.','']
(folder/'REPORT.md').write_text('\n'.join(lines))
paths=['DECLARED.md','DECLARED.sha256','WINDOWED_INPUT_CHECK.json','run.py','report.py','nearest.npz','crop_vectors.npz','naming.json','seal.json','per_case.json','results.json','label_reads.jsonl','REPORT.md']
paths+=sorted(p.name for p in folder.glob('N1_z_*.npy'))
(folder/'MANIFEST.json').write_text(json.dumps({path:sha(folder/path) for path in paths},indent=2)+'\n')
