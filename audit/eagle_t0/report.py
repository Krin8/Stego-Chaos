"""Aggregate sealed train-only T0 evidence; never opens label arrays."""
from common import *
import collections
rows=[]
for arm in ['T-B','T-A','T-C']:
    for seed in [0,1]:
        for batch in [0,50,100,200,250,300,500]:
            p=OUT/f'{arm}_seed{seed}/batch{batch:04d}_readout.json'
            if not p.exists():continue
            r=read(p);m=r['code_metrics']
            rows.append(dict(arm=arm,seed=seed,batch=batch,iou=100*r['per_patient']['optimal']['patient_summary']['pooled']['liver_iou']['mean'],random_auc=m['random'],intra_auc=m['intra'],code_std=m['code_std'],cosine=m['cross_image_cosine'],active=r['active_clusters_ge_1pct'],usage=r['usage'],source=str(p.relative_to(OUT))))
lookup={(r['arm'],r['seed'],r['batch']):r for r in rows}
complete=len(rows)==42
decisions={};attribution={}
if complete:
    for arm in ['T-B','T-A','T-C']:
        checks=[dict(seed=s,batch=b,iou_pass=lookup[arm,s,b]['iou']>=68.60,auc_pass=lookup[arm,s,b]['random_auc']>=lookup[arm,s,0]['random_auc']-.005) for s in [0,1] for b in [300,500]]
        decisions[arm]=dict(advances=all(c['iou_pass'] and c['auc_pass'] for c in checks),checks=checks)
    early={a:[lookup[a,s,200]['iou']-lookup[a,s,0]['iou'] for s in [0,1]] for a in ['T-B','T-A','T-C']}
    post={a:{str(b):[lookup[a,s,b]['iou']-lookup[a,s,200]['iou'] for s in [0,1]] for b in [250,300,500]} for a in ['T-B','T-A']}
    early_control=all(v<=-.5 for v in early['T-B'])
    late=[b for b in [250,300,500] if not early_control and all(v<=-.5 for v in post['T-B'][str(b)]) and all(v>-.5 for v in post['T-A'][str(b)])]
    cue=[lookup['T-C',s,500]['iou']-lookup['T-B',s,500]['iou'] for s in [0,1]]
    attribution=dict(early_deltas_pp=early,correspondence_phase_degrades={a:all(v<=-.5 for v in ds) for a,ds in early.items()},post200_deltas_pp=post,ObjNCE_degrades_criterion=bool(late),earliest_late_snapshot=min(late) if late else None,cue_delta_pp=cue,cue_matters=all(abs(v)>=.5 for v in cue))
dump('snapshot_table.json',rows);dump('decisions.json',dict(complete=complete,arms=decisions,attribution=attribution,validation_labels_opened=0))
ledger=[]
for path in sorted(OUT.rglob('*_provenance.json')):
    if path.name=='report_provenance.json':continue
    d=json.loads(path.read_text())
    for name,v in d.get('inputs',{}).items():
        if 'scoring_masks' not in name:continue
        ids=list(map(int,v.get('rows',{})));assert all(i<1869 for i in ids)
        ledger.append(dict(process=str(path.relative_to(OUT)),container=name,row_reads=len(ids),indices=ids,patients=sorted({r['patient'] for r in v['rows'].values()},key=int),source_row_hashes=str(path.relative_to(OUT))))
dump('label_ledger.json',dict(events=ledger,total_training_row_reads=sum(r['row_reads'] for r in ledger),validation_rows=0,training_process_label_reads=0,uses='Part1 oracle cue scoring; separate snapshot oracle/AUC readouts only'))
lines=['# Gate T0 — train-only loss/cue ablation','',f'Status: {len(rows)}/42 snapshot readouts. No validation scoring. Supervised oracle/AUC labels are diagnostics only. Earlier development used these patients.','', '## Part1: exact untrained online32-class cues','', '|Cue|Seed|Best-segment IoU %|Recall %|Precision %|Boundary F1 %|Below frozen K8?|','|---|---:|---:|---:|---:|---:|---|']
if (OUT/'part1_results.json').exists():
    rr=read(OUT/'part1_results.json')['rows'];ref=next(r['iou'] for r in rr if r['cue']=='frozen_K8_reference')
    for r in rr:lines.append(f"|{r['cue']}|{r['seed']}|{100*r['iou']:.4f}|{100*r['recall']:.4f}|{100*r['precision']:.4f}|{100*r['boundary_f1']:.4f}|{r['iou']<ref}|")
lines+=['','Part1 producer: part1.py (image-only generation, head training-mode dropout and initial online probe); part1_score.py (copied Gate0 best-segment metrics, train labels). All view/seed patient and slice tables are in part1_seed*/<cue>_scores.json. Air ID32 is excluded, not treated as a candidate liver segment.','', '## All snapshot trajectories','', '|Arm|Seed|Batch|Oracle IoU %|Random AUC|Intra AUC|Code std|Cross-image cosine|K8 active >=1%|','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
for r in rows:lines.append(f"|{r['arm']}|{r['seed']}|{r['batch']}|{r['iou']:.4f}|{r['random_auc']:.6f}|{r['intra_auc']:.6f}|{r['code_std']:.6f}|{r['cosine']:.6f}|{r['active']}|")
lines+=['','All snapshot numbers: snapshot_readout.py and readout.py, <arm>_seed*/batch*_readout.json, plus snapshot_table.json. Same200-image oracle mapping and AUC producer as bounded repair; no validation selection. Online16-image monitors/probe usage are separate in train.jsonl.','', '## Decisions and attribution']
if complete:
    for a,d in decisions.items():lines.append(f"- {a}: {'ADVANCES' if d['advances'] else 'DOES NOT ADVANCE'}; both seeds at300 and500 tested. Detailed Boolean checks: decisions.json.")
    for a,ds in attribution['early_deltas_pp'].items():lines.append(f"- {a}, batch200 minus0 (seed0/1): {ds[0]:+.4f}/{ds[1]:+.4f}pp. Correspondence-phase degradation criterion: {attribution['correspondence_phase_degrades'][a]}.")
    lines.append('- Post200 matched T-B/T-A deltas and ObjNCE criterion: '+json.dumps(attribution['post200_deltas_pp'])+f"; criterion={attribution['ObjNCE_degrades_criterion']}, earliest={attribution['earliest_late_snapshot']}.")
    lines.append(f"- Cue matters criterion: {attribution['cue_matters']}; T-C minus T-B at500 (seed0/1): {attribution['cue_delta_pp']}. A negative difference is harm, not improvement.")
    passed=[a for a,d in decisions.items() if d['advances']]
    lines.append('Stop and ask the user before any next step: '+', '.join(passed) if passed else 'No arm advances. Stop: no longer run and no validation scoring.')
else:lines.append('UNVERIFIED until all42 readouts are complete; no gate decision or attribution inferred from partial runs.')
lines+=['','## Timing, provenance and label ledger']
if (OUT/'timing_projection.json').exists():lines.append(json.dumps(read(OUT/'timing_projection.json')))
lines+=['Protocol SHA256: '+read(OUT/'declaration_seal.json')['protocol_sha256'],f"Actual training-mask row reads in completed scoring processes: {sum(r['row_reads'] for r in ledger)}. Validation row reads:0. Training process label reads:0. Exact per-process indices/patients and row hashes: label_ledger.json and *_provenance.json.",'Input/source hashes: implementation_seal.json and per-process provenance. Part1 outputs were hashed before label scoring: part1_seal.json. Checkpoint hashes: batch*_checkpoint.json. Final report/output manifest: final_manifest.json, digest in MANIFEST.sha256 when completed.','', '## UNVERIFIED / limits','- No validation/external effectiveness or superiority established; oracle readouts use train labels and are optimistic.','- Two seeds and500 batches do not establish long-run behavior.','- Early-phase degradation is temporal attribution within a phase that also includes eigen/probe terms, not a proof that correspondence alone causes it.','- T-A retains the post200 correspondence reduction; no compensating weight change.','- T-C combines body graph restriction and required air exclusion; this cannot separate their individual effects.','- GPU/CPU numerical nondeterminism and arbitrary eigenbasis/prototype labels may affect trajectories.','- Any uncompleted timing/run/score remains UNVERIFIED; see status.json and command_outputs.txt.']
(OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')

