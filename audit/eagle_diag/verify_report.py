"""Final consistency checks for the diagnosis, without fitting or updating models."""
from common import *
import csv
import re

c=read(OUT/'control_results.json');assert c['passed'] and not any(c['differences'].values())
h=read(OUT/'h2_completed.json');assert h['batches_each']==300 and h['labels_opened']==0 and h['source_unchanged']
r=read(OUT/'h2_readout.json');assert all(v==0 for v in r['control_vs_original_first300_max_error'].values())
assert r['train_patient_mean_iou_delta_points']<0
v=read(OUT/'saved_artifact_verification.json');assert v['all_source_files_unchanged'] and v['train200_cluster_agreement']==1
assert not any(v['eight_val_cpu_vs_saved_cluster_differing_tokens'].values())
text=(OUT/'DIAGNOSIS.md').read_text();assert 'PENDING' not in text
links=re.findall(r'\]\(([^)]+)\)',text)
for link in links:assert (OUT/link).is_file(),link
for arm in ('color1','color0'):
    done=read(OUT/arm/'complete.json');assert done['batches']==300
    assert sha(OUT/arm/'final.pt')==done['checkpoint_sha256']
    rows=[json.loads(s) for s in (OUT/arm/'train.jsonl').read_text().splitlines()]
    assert [r['batch'] for r in rows]==list(range(1,301))
    assert len([r for r in rows if 'code_std' in r])==6
with (OUT/'slice_scores.csv').open() as f:
    rows=list(csv.DictReader(f))
for method in ('reference','eagle'):
    selected=[r for r in rows if r['method']==method and r['split']=='val' and r['scale']=='512' and r['mapping']=='N2']
    assert len(selected)==472 and len({r['index'] for r in selected})==472
dump('report_verification.json',dict(producer='verify_report.py',passed=True,
    controls_reproduce=True,color_runs_300_each=True,control_replay_exact=True,
    checkpoint_digests_match=True,all_472_val_slice_rows_present=True,linked_figures_exist=True,
    original_source_consistency_verified=True,report_status_complete=True))
print('Final consistency checks passed.')
