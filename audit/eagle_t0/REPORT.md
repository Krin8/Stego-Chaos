# Gate T0 — train-only loss/cue ablation

Status: 42/42 snapshot readouts. No validation scoring. Supervised oracle/AUC labels are diagnostics only. Earlier development used these patients.

## Part1: exact untrained online32-class cues

|Cue|Seed|Best-segment IoU %|Recall %|Precision %|Boundary F1 %|Below frozen K8?|
|---|---:|---:|---:|---:|---:|---|
|control|0|36.2618|60.1294|52.1492|64.5265|True|
|control_aug|0|36.5210|58.0807|57.1317|66.5757|True|
|body|0|41.3182|52.7953|72.5766|75.6948|True|
|body_aug|0|43.5470|54.6089|74.5696|77.1907|True|
|control|1|35.2667|53.7981|58.5461|66.5377|True|
|control_aug|1|40.2708|57.1830|61.1735|69.3521|True|
|body|1|41.0607|49.8690|76.8647|76.8261|True|
|body_aug|1|42.2546|53.1847|74.8031|75.5808|True|
|frozen_K8_reference|0|58.4901|74.5471|77.2555|81.0852|False|

Part1 producer: part1.py (image-only generation, head training-mode dropout and initial online probe); part1_score.py (copied Gate0 best-segment metrics, train labels). All view/seed patient and slice tables are in part1_seed*/<cue>_scores.json. Air ID32 is excluded, not treated as a candidate liver segment.

## All snapshot trajectories

|Arm|Seed|Batch|Oracle IoU %|Random AUC|Intra AUC|Code std|Cross-image cosine|K8 active >=1%|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|T-B|0|0|50.9742|0.957588|0.967506|0.029887|0.970592|8|
|T-B|0|50|67.3913|0.970735|0.972328|0.040221|0.179696|8|
|T-B|0|100|64.5676|0.965429|0.975124|0.040503|0.179965|8|
|T-B|0|200|67.3978|0.938209|0.965137|0.041180|0.254950|8|
|T-B|0|250|68.0634|0.950833|0.972271|0.040433|0.437648|8|
|T-B|0|300|68.4619|0.941796|0.970619|0.040693|0.260759|8|
|T-B|0|500|67.9849|0.929005|0.968038|0.040167|0.310444|8|
|T-B|1|0|68.0898|0.957950|0.966261|0.029182|0.972241|8|
|T-B|1|50|66.7293|0.970620|0.972003|0.040171|0.237184|8|
|T-B|1|100|66.0998|0.965798|0.974624|0.040743|0.193321|8|
|T-B|1|200|67.8724|0.937628|0.965216|0.040921|0.241002|8|
|T-B|1|250|68.6230|0.948063|0.969235|0.040503|0.410729|8|
|T-B|1|300|68.5686|0.947001|0.970284|0.040615|0.262185|8|
|T-B|1|500|68.4040|0.937133|0.968015|0.040017|0.319363|8|
|T-A|0|0|50.9742|0.957588|0.967506|0.029887|0.970592|8|
|T-A|0|50|67.3913|0.970735|0.972328|0.040221|0.179695|8|
|T-A|0|100|64.5676|0.965430|0.975124|0.040503|0.179947|8|
|T-A|0|200|67.9502|0.938219|0.965140|0.041180|0.254934|8|
|T-A|0|250|67.6521|0.937672|0.967100|0.041385|0.074133|8|
|T-A|0|300|68.0496|0.931811|0.964979|0.041401|0.062415|8|
|T-A|0|500|68.2409|0.916219|0.958764|0.041476|0.071176|8|
|T-A|1|0|68.0898|0.957950|0.966261|0.029182|0.972241|8|
|T-A|1|50|66.7364|0.970620|0.972004|0.040171|0.237191|8|
|T-A|1|100|66.0998|0.965798|0.974624|0.040743|0.193310|8|
|T-A|1|200|67.8724|0.937629|0.965218|0.040921|0.241008|8|
|T-A|1|250|68.2478|0.934214|0.964251|0.041154|0.085888|8|
|T-A|1|300|68.1309|0.932242|0.963582|0.041170|0.077626|8|
|T-A|1|500|68.4078|0.925260|0.960959|0.041287|0.071759|8|
|T-C|0|0|50.9742|0.957588|0.967506|0.029887|0.970592|8|
|T-C|0|50|67.3913|0.970735|0.972328|0.040221|0.179696|8|
|T-C|0|100|64.5676|0.965429|0.975124|0.040503|0.179965|8|
|T-C|0|200|67.3978|0.938209|0.965137|0.041180|0.254950|8|
|T-C|0|250|68.6924|0.953508|0.968289|0.041524|0.082176|8|
|T-C|0|300|43.0692|0.930968|0.967756|0.041371|0.061275|8|
|T-C|0|500|68.2616|0.908073|0.962137|0.041225|0.117376|8|
|T-C|1|0|68.0898|0.957950|0.966261|0.029182|0.972241|8|
|T-C|1|50|66.7293|0.970620|0.972003|0.040171|0.237184|8|
|T-C|1|100|66.0998|0.965798|0.974624|0.040743|0.193321|8|
|T-C|1|200|67.8724|0.937628|0.965216|0.040921|0.241002|8|
|T-C|1|250|68.2974|0.953404|0.965492|0.041295|0.130513|8|
|T-C|1|300|68.4790|0.933626|0.965610|0.041190|0.057344|8|
|T-C|1|500|32.9271|0.917088|0.962110|0.041093|0.109949|8|

All snapshot numbers: snapshot_readout.py and readout.py, <arm>_seed*/batch*_readout.json, plus snapshot_table.json. Same200-image oracle mapping and AUC producer as bounded repair; no validation selection. Online16-image monitors/probe usage are separate in train.jsonl.

## Decisions and attribution
- T-B: DOES NOT ADVANCE; both seeds at300 and500 tested. Detailed Boolean checks: decisions.json.
- T-A: DOES NOT ADVANCE; both seeds at300 and500 tested. Detailed Boolean checks: decisions.json.
- T-C: DOES NOT ADVANCE; both seeds at300 and500 tested. Detailed Boolean checks: decisions.json.
- T-B, batch200 minus0 (seed0/1): +16.4236/-0.2174pp. Correspondence-phase degradation criterion: False.
- T-A, batch200 minus0 (seed0/1): +16.9760/-0.2174pp. Correspondence-phase degradation criterion: False.
- T-C, batch200 minus0 (seed0/1): +16.4236/-0.2174pp. Correspondence-phase degradation criterion: False.
- Post200 matched T-B/T-A deltas and ObjNCE criterion: {"T-B": {"250": [0.665590849520683, 0.7505851938171304], "300": [1.0641047413213585, 0.6961888665815508], "500": [0.5871643397517659, 0.5315809253167743]}, "T-A": {"250": [-0.29813915537162927, 0.37536040616208766], "300": [0.09938379910845185, 0.25850159078912327], "500": [0.2907315984533625, 0.5354000338379166]}}; criterion=False, earliest=None.
- Cue matters criterion: False; T-C minus T-B at500 (seed0/1): [0.27668059166060743, -35.47693417306969]. A negative difference is harm, not improvement.
No arm advances. Stop: no longer run and no validation scoring.

## Timing, provenance and label ledger
{"utc": "2026-11-01T13:02:42.161579+00:00", "arms": {"T-B": {"batch": 20, "seconds": 136.55767316697165, "initialization_seconds": 6.821239457989577, "labels_read_by_trainer": false, "benchmark": true}, "T-A": {"batch": 20, "seconds": 75.01862212503329, "initialization_seconds": 6.329819959006272, "labels_read_by_trainer": false, "benchmark": true}, "T-C": {"batch": 20, "seconds": 128.96960100001888, "initialization_seconds": 6.115167999989353, "labels_read_by_trainer": false, "benchmark": true}}, "readout_seconds": 8.118894416023977, "projected_training_hours": 4.729804115166997, "projected_readout_hours": 0.09472043485361306, "projected_initialization_hours": 0.010703459676102891, "total_hours": 4.8352280096967135, "limit_hours": 12}
Protocol SHA256: 4e3c9b9821efdcbab3c7326977222d71eec1bab6b952bdbd9c2a5c015e14f465
Actual training-mask row reads in completed scoring processes: 16024. Validation row reads:0. Training process label reads:0. Exact per-process indices/patients and row hashes: label_ledger.json and *_provenance.json.
Input/source hashes: implementation_seal.json and per-process provenance. Part1 outputs were hashed before label scoring: part1_seal.json. Checkpoint hashes: batch*_checkpoint.json. Final report/output manifest: final_manifest.json, digest in MANIFEST.sha256 when completed.

## UNVERIFIED / limits
- No validation/external effectiveness or superiority established; oracle readouts use train labels and are optimistic.
- Two seeds and500 batches do not establish long-run behavior.
- Early-phase degradation is temporal attribution within a phase that also includes eigen/probe terms, not a proof that correspondence alone causes it.
- T-A retains the post200 correspondence reduction; no compensating weight change.
- T-C combines body graph restriction and required air exclusion; this cannot separate their individual effects.
- GPU/CPU numerical nondeterminism and arbitrary eigenbasis/prototype labels may affect trajectories.
- Any uncompleted timing/run/score remains UNVERIFIED; see status.json and command_outputs.txt.
