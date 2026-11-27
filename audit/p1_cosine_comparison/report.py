from pathlib import Path
import json
import hashlib
import numpy as np

folder=Path(__file__).resolve().parent
metrics=('euclidean','cosine')
def read(path): return json.loads(path.read_text())
def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()
seals=read(folder/'predictions_seal.json')
summary={}
cases={}
for met in metrics:
    root=folder/met
    assert sha(root/'seal.json')==seals[met]
    seal=read(root/'seal.json')
    assert seal['declaration']==sha(folder/'DECLARED.md') and seal['code']==sha(folder/'run.py')
    assert len(seal['cases'])==128 and all(sha(root/'predictions'/f'{c}.npz')==h for c,h in seal['cases'].items())
    assert all(sha(root/f'centres_{k}.npy')==h for k,h in seal['centres'].items())
    ledger=[json.loads(line)['case'] for line in (root/'label_reads.jsonl').read_text().splitlines()]
    assert len(ledger)==128 and set(ledger)==set(seal['cases'])
    summary[met]=read(root/'results.json')
    cases[met]={(r['case'],r['organ'],r['k']):r for r in read(root/'per_case.json')}
assert cases['euclidean'].keys()==cases['cosine'].keys()
order=sorted({key[0] for key in cases['cosine']})
organs=['liver','spleen']
boot=np.random.default_rng(20261124).integers(0,128,(10000,128))
prior=read(folder.parent/'p1_majority_k/results.json')
def paired(which,organ):
    scores=[]
    for met in metrics:
        rows=[]
        for c in order:
            fold=str(cases[met][c,organ,0]['fold'])
            selection=summary[met]['selected'][fold]
            if which=='shared': k=selection['shared']
            elif which=='organ_specific': k=selection['organ_specific'][organs.index(organ)]
            else: k=int(which)
            rows.append(cases[met][c,organ,k]['iou'])
        scores.append(np.array(rows))
    delta=scores[1]-scores[0]
    return {'delta':delta.mean(),'ci':np.quantile(delta[boot].mean(axis=1),[.005,.995]).tolist(),'improved':int((delta>0).sum())}
comparisons={s:{o:paired(s,o) for o in organs} for s in [*summary['cosine']['fixed'],'shared','organ_specific']}
(folder/'comparisons.json').write_text(json.dumps(comparisons,indent=2)+'\n')
lines=['# Cosine versus Euclidean P1 cluster voting','','Every third axial slice, 6,768 slices from 128 AMOS CT development cases. Both organs use the original optimized P1 seed-0 head, strict per-slice cluster majority votes from the same direct-prompt F1 masks, native 512-pixel scoring and identical largest-3D-component cleanup. Cases are weighted equally after pooling pixels per case. The direct baseline reproduced exactly in both evaluations.','','| K | Matched Euclidean liver | Matched Euclidean spleen | Cosine liver | Cosine spleen | Historical Euclidean liver | Historical Euclidean spleen |','|---|---:|---:|---:|---:|---:|---:|']
for k in summary['cosine']['fixed']:
    row=[*summary['euclidean']['fixed'][k],*summary['cosine']['fixed'][k],*prior['fixed'][k]]
    lines.append('| '+('Direct control' if k=='0' else k)+' | '+' | '.join(f'{x:.4f}%' for x in row)+' |')
lines+=['','## Out-of-fold comparison','','K was selected on the other four folds. Shared K maximizes the weaker gain across organs. Separate K maximizes each organ independently. Paired bootstrap intervals compare cosine minus matched Euclidean, with 10,000 patient resamples and seed 20261124.','']
for key in ['shared','organ_specific']:
    for i,org in enumerate(organs):
        v=comparisons[key][org];lo,hi=v['ci']
        lines.append(f"- {key}, {org}. Cosine {summary['cosine'][key]['iou'][i]:.4f}%, Euclidean {summary['euclidean'][key]['iou'][i]:.4f}%. Difference {v['delta']:+.4f} points, 99% CI [{lo:+.4f}, {hi:+.4f}], improved on {v['improved']}/128 cases.")
lines+=['','Fold choices in fold order 0–4:']
for m in metrics:
    lines.append(f"- {m}: shared "+str([v['shared'] for v in summary[m]['selected'].values()])+'; per-organ [liver, spleen] '+str([v['organ_specific'] for v in summary[m]['selected'].values()])+'.')
lines+=['','Both fits use identical CHAOS train16 patch indices, starting patch indices, minibatch orders and update budget. The Euclidean control was refitted because the historical K=8 centres used a different sample and the other historical fits used a different optimizer. Only the geometry changes in the matched comparison. Cosine uses direction-only patch codes and unit centres after every update. Patch vectors, centre norms and seals were checked. No head retraining. This experiment identifies performance for this clustering and voting readout, not for other naming rules or external datasets. DEV labels informed prior prompt thresholds and current K selection on other folds. Locked TEST and MRI were excluded. Each geometry logged 128 derived DEV target accesses after the joint prediction seal.','']
(folder/'REPORT.md').write_text('\n'.join(lines))
files=['DECLARED.md','run.py','report.py','execution.log','predictions_seal.json','comparisons.json','REPORT.md']+[m+'/'+f for m in metrics for f in ['seal.json','results.json','per_case.json','label_reads.jsonl']]
(folder/'MANIFEST.json').write_text(json.dumps({f:sha(folder/f) for f in files},indent=2)+'\n')
