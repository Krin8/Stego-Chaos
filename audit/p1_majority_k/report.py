from pathlib import Path
import json
import hashlib

out=Path(__file__).resolve().parent
def load(path):
    return json.loads(path.read_text())
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
r=load(out/'results.json')
cases=load(out/'seal.json')['cases']
assert len(set(cases))==128
assert all(sha(out/'predictions'/f'{case}.npz')==h for case,h in cases.items())
ledger=[json.loads(line)['case'] for line in (out/'label_reads.jsonl').read_text().splitlines()]
assert len(ledger)==128 and set(ledger)==set(cases)
control=r['fixed']['0']
targets=[max(x,y) for x,y in zip(control,[80.17,59.04])]
def pass_both(row):return all(a>b for a,b in zip(row,targets))
q=load(out.parent/'p1_spleen_majority/results.json')
lines=['# P1 majority voting for liver and spleen','',
       'AMOS CT development, 128 cases and 6,768 sampled slices (every third axial slice). Means weight cases equally after pooling native pixel counts within each case. Direct shifted prompt + F1 masks supplied the binary votes. Each visible patch and then each P1 cluster required a strict foreground majority, independently for each organ and slice. Final masks retained the largest 26-connected component across the sampled stack.',
       '', 'The P1 seed-0 checkpoint and K=8 centres came from CHAOS. Additional codebooks used minibatch K-means on 119,616 sampled patches from the original 1,869 CHAOS training slices. All segmentation settings and head weights were fixed. No AMOS cases supplied training patches for these centres. Earlier threshold selection for the prompt baseline used development labels. All candidate predictions were sealed before opening any development target for the sweep. Both direct controls reproduced the original per-case IoU. K=8 spleen masks also reproduced the first vote run bitwise in all cases.',
       '', '| Fixed K, all followed by 3D cleanup | Liver IoU (%) | Spleen IoU (%) | Both targets exceeded |','|---|---:|---:|---|']
for key,row in r['fixed'].items():
    label=key if key!='0' else 'Direct control'
    lines.append(f"| {label} | {row[0]:.4f} | {row[1]:.4f} | {('yes' if pass_both(row) else 'no') if key!='0' else 'reference'} |")
lines+=['','## Out-of-fold selection','', 'Each fold selected K on its other four folds. Shared K maximized the smaller of the two gains over the direct controls. The separate-K comparison selected K independently per organ. Ties favored smaller K. Results use held-out cases only.', '']
for kind in ['shared','organ_specific']:
    v=r[kind]
    lines.append(f"**{kind.replace('_',' ')}**. Liver {v['iou'][0]:.4f}% and spleen {v['iou'][1]:.4f}%.")
    for i,name in enumerate(['Liver','Spleen']):
        lo,hi=v['ci'][i]
        lines.append(f"- {name} paired difference {v['delta'][i]:+.4f} points (99% bootstrap interval {lo:+.4f} to {hi:+.4f}). {v['improved'][i]}/128 cases improved.")
    lines.append('')
lines+=['| Held-out fold | Shared K | Liver-specific K | Spleen-specific K |','|---|---:|---:|---:|']
for fold,v in r['selected'].items():
    lines.append(f"| {fold} | {v['shared']} | {v['organ_specific'][0]} | {v['organ_specific'][1]} |")
lines+=['','## Original K=8 vote','',
        f"Before 3D cleanup, the spleen vote scored {q['vote']:.4f}% and direct prompts scored {q['direct']:.4f}%. After cleanup these were {q['vote_3d']:.4f}% and {q['direct_3d']:.4f}%. The vote retained foreground on {q['voted_positive_slices']} of {q['input_positive_slices']} slices with any direct spleen prediction. This measures loss of predicted foreground independently of ground truth.",
        '', 'Exploratory development comparison. Results apply to the specified majority rule, sampled scope and tested K values. Locked TEST and MRI were excluded. Each of 128 derived development targets was accessed for integrity verification and scoring; the case ledger lists each target path.','']
(out/'REPORT.md').write_text('\n'.join(lines))
files=['DECLARED.md','DECLARED.sha256','run.py','report.py','seal.json','per_case.json','label_reads.jsonl','results.json','REPORT.md']
(out/'MANIFEST.json').write_text(json.dumps({name:sha(out/name) for name in files},indent=2)+'\n')
