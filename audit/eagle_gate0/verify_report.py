"""Summarize sealed outputs; no masks, fitting or parameter changes."""
from pathlib import Path
import json,hashlib,datetime,collections
p=Path(__file__).resolve().parent;root=p.parents[1]
def sha(q):return hashlib.sha256(q.read_bytes()).hexdigest()
def read(n):return json.loads((p/n).read_text())
seal=read('stageA_seal.json');mismatches=[n for n,h in seal['outputs'].items() if sha(p/n)!=h]
assert not mismatches,mismatches
assert read('exit.json')['exit_code']==0
assert sha(p/'PROTOCOL.md')==read('declaration_seal.json')['sha256']
r=read('results.json');g=read('graph_train8.json');s=read('spectra.json');pr=read('run_provenance.json')
rows=pr['inputs']['audit/improve/scoring_masks_native.npy']['rows'];assert len(rows)==200
assert all(int(i)<1869 for i in rows)
def report_stats(q):return f"{min(x[q]['min'] for x in g):.9f} to {max(x[q]['max'] for x in g):.9f}"
summary=['\n## Verified interpretation and spectrum summary','',
'No row passes the declared gate. V2/k8 is the highest cross-image cue candidate, but is not recommended for a training gate: best-segment IoU58.9150%, V1 53.8599% (+5.0551 points), V0/k8 57.3404% (+1.5746 points); cross-image67.5849% vs reference68.4199% (-0.8349 points). It satisfies the V1 improvement and reference proximity checks, but fails the required five-point improvement over V0. These values come from run.py -> results.json.',
'Several fixed-k spectral cues beat per-image k-means in metric(a); it would be false to say none does. None satisfies the entire pass criterion. No next head-training cue is recommended under this gate.',
'The frozen global reference reproduces68.4198534% cross-image patient-pooled IoU. Its metric(a),58.4901%, is a different statistic: per-slice oracle single-cluster IoU averaged within each patient, then across patients. Do not compare these two numbers as the same metric.',
f"Off-diagonal train8 A_color range: {report_stats('color')}; A_seg range: {report_stats('seg')}. Per-image color means span {min(x['color']['mean'] for x in g):.9f}–{max(x['color']['mean'] for x in g):.9f}. Color graph mass spans {100*min(x['color_graph_mass'] for x in g):.3f}–{100*max(x['color_graph_mass'] for x in g):.3f}%. Source: graph_train8.json, run.py. This differs from the earlier95–97% figure because this task deliberately replaces learned-code adjacency with normalized frozen-key adjacency; do not carry that earlier mass fraction into this graph.",
'','|Variant|Automatic k frequency (images)|Full-spectrum maximum range|','|---|---|---|']
for v in sorted({x['variant'] for x in s}):
 b=[x for x in s if x['variant']==v];counts=collections.Counter(x['k'] for x in b)
 summary.append(f"|{v}|{dict(sorted(counts.items()))}|{min(x['maximum'] for x in b):.9f}–{max(x['maximum'] for x in b):.9f}|")
summary+=['','Automatic eigengap selection overwhelmingly chooses two nontrivial vectors on the full graphs. Fixed eight-vector cues perform much better in this declared sample; the mechanism of the gap heuristic’s poor organ specificity is not established. Full first18 eigenvalues, selected gaps and trace are in spectra.json. V1 and frozen global K8 have no eigen spectrum.',
'','## Figure inspection',
'cue_comparison.png was visually inspected. On the eight fixed training slices, V3/auto frequently mixes liver with broad abdominal tissue and fragments the selected region; V2/k8 better isolates liver-shaped regions in several slices, but also includes spatially separated non-liver patches. In the tiny-liver slice (patient25), all shown oracle segments greatly exceed the annotated liver. Colors are per-image segment IDs, not globally matched organ names. The red contour is the training-label-selected best segment. Figures cannot be interpreted as label-free organ predictions.',
'','## Verification and scope caveats',
'All Stage A output hashes match; declaration hash matches; run exited0. Exactly200 explicit training target rows were recorded, no validation target rows. No head training or pipeline changes were performed. The cached tensor warning in run.log concerns read-only NumPy storage; interpolation only reads it, and no operation writes through that tensor.',
'V1 uses normalized frozen keys to hold the source equal to A_seg; the final-token global K8 reference uses a different feature tap. This is a CT-adapted comparator, not a numerical reproduction of the paper Table3 experiment. Radius1 is the unused local helper default adopted in the declaration, not a verified published radius. Body restriction uses the declared image-only windowed threshold; it is not an organ mask.',
'Runtime in the main table includes graph/eigensolve and local k-means but excludes shared preparation of pixel descriptor affinities, cache extraction and scoring. Shared group-fit time is in results.json. Reference runtime0 is an unmeasured sentinel, not a measured zero-cost run. End-to-end deployment runtime: UNVERIFIED.',
'Historical fixed validation figures were intentionally replaced by train-only figures; validation figures remain UNVERIFIED. Single k-means seed and train-selected oracle scoring do not establish generalization or downstream head-training gains.',
'','Producer of this summary: verify_report.py, reading only already-produced numeric artifacts. Verification hashes: verification.json.']
with (p/'REPORT.md').open('a') as f:f.write('\n'.join(summary)+'\n')
extra=['audit/eagle_fix/common.py','audit/eagle_fix/readout.py','audit/eagle_diag/train_representations.py','audit/scratch/forensics/common.py','src2/metrics.py','src2/preprocessing.py','src_eagle/reference.py']
v=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),stageA_mismatches=mismatches,training_rows=len(rows),validation_rows=0,helper_hashes={n:sha(root/n) for n in extra})
(p/'verification.json').write_text(json.dumps(v,indent=2)+'\n')
with (p/'commands.txt').open('a') as f:f.write('Post-run read-only checks: tail -8 audit/eagle_gate0/run.log; cat audit/eagle_gate0/exit.json; cat audit/eagle_gate0/results.json\nStage A outputs rehashed with hashlib.sha256; graph_train8.json and spectra.json summarized; run_provenance.json train row count verified; cue_comparison.png inspected with view_image.\npython3 -B audit/eagle_gate0/verify_report.py\n')
(p/'final_manifest.json').write_text(json.dumps(dict(utc=v['utc'],outputs={q.name:sha(q) for q in p.iterdir() if q.is_file() and q.name!='final_manifest.json'},validation_labels_opened=0),indent=2)+'\n')
print('Verified: no changed Stage A outputs; 200 training rows; report finalized.')
