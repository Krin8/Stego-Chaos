import hashlib
import json
from pathlib import Path

folder = Path(__file__).resolve().parent
def load(path):
    return json.loads(path.read_text())

scores = load(folder/'results.json')
cases = load(folder/'seal.json')['cases']
rows = load(folder/'per_case.json')
ledger = [json.loads(line)['case'] for line in (folder/'label_reads.jsonl').read_text().splitlines()]
assert len(ledger) == len(set(ledger)) == len(cases) == 128
assert set(ledger)==set(cases) and len(rows)==128*len(scores)
choices = [ids for rec in cases.values() for ids in rec['spleen_cluster_ids']]
named = sum(bool(ids) for ids in choices)
previous = folder.parent/'round26_prompt_clusters'
ref = load(previous/'results.json')
lines = [
    '# Patch-prompt spleen naming on the original optimized P1',
    '',
    f'Applied the CHAOS seed-0 optimized head and its saved train16 K=8 centres to {len(choices):,} sampled CT slices from 128 AMOS development cases. Inference used the nonlinear branch without output normalization. The 768-dimensional AMOS B12 tokens came from the every-third-slice fp16 cache and were promoted to float32 for P1. Checkpoint and centre digests were verified. No refit or new training took place.',
    '',
    'For each slice, the 15-word BiomedCLIP prompt readout scored each patch. Within each occupied P1 cluster, the word with the highest mean patch probability supplied its name. Multiple clusters could receive the spleen name. Naming used only the CT data and frozen prompt embeddings. The previous liver output was outside this evaluation.',
    '',
    f'Spleen won in at least one cluster on {named:,} of {len(choices):,} slices and in no cluster on {len(choices)-named:,} slices. This is a count across all sampled slices, including slices without a spleen annotation.',
    '',
    '| Spleen readout | Patient-mean spleen IoU (%) |',
    '|---|---:|',
]
for key, label in [('hard','Hard union of P1 clusters named spleen'),('p1_refined','P1 membership in the named clusters + original P1 refinement at 0.30'),('blend','80% direct shifted prompt + 20% P1 cluster score + F1'),('blend_3d','Same blend + largest 3D component on the sampled stack')]:
    lines.append(f'| {label} | {scores[key]:.4f} |')
for key,label in [('direct','Direct prompt + F1 (matched Round 26 control)'),('direct_3d','Direct prompt + F1 + same 3D cleanup (matched Round 26 control)')]:
    lines.append(f"| {label} | {ref[key]['spleen']['mean_iou']:.4f} |")
lines += ['', 'The hybrid uses the pre-existing Round 18 fold thresholds and fixed 80/20 weighting. Those thresholds reflect earlier label-assisted development. Scores pool native pixels within each case and weight cases equally. Each case contributes every third axial slice. Predictions and per-slice naming decisions were sealed before scoring against derived development targets. Locked TEST and MRI opens were zero. No independent external performance or all-slice result is inferred.','']
(folder/'REPORT.md').write_text('\n'.join(lines))
files=['DECLARED.md','DECLARED.sha256','run.py','report.py','seal.json','per_case.json','results.json','label_reads.jsonl','REPORT.md']
(folder/'MANIFEST.json').write_text(json.dumps({name:hashlib.sha256((folder/name).read_bytes()).hexdigest() for name in files},indent=2)+'\n')
