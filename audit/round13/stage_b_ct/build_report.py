"""Report completed CT counts only. Never opens external image/label volumes."""
from pathlib import Path
import datetime as dt
import hashlib
import json
import numpy as np

OUT=Path(__file__).resolve().parent
ROUND=OUT.parent
PRED=ROUND/'external_single_run'

def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()

def newjson(name,data):
 with (OUT/name).open('x') as f:json.dump(data,f,indent=2,allow_nan=False);f.write('\n')

def number(x):return f'{100*x:.3f}'
def cell(s):return f"{number(s['mean'])} ± {number(s['sd'])} [{number(s['minimum'])}–{number(s['maximum'])}]"
def ci(s):return f"{number(s['mean'])} [{number(s['ci95'][0])}, {number(s['ci95'][1])}]"

summary=json.loads((OUT/'SUMMARY.json').read_text())
complete=json.loads((OUT/'SCORING_COMPLETE.json').read_text())
auth=json.loads((OUT/'AUTHORIZATION.json').read_text())
pre=json.loads((OUT/'PREFLIGHT.json').read_text())
ledger=json.loads((OUT/'LABEL_USE_LEDGER.json').read_text())
source=json.loads((OUT/'SCORER_SOURCE_SEAL.json').read_text())
for name,h in source['files'].items():assert sha(OUT/name)==h,name
assert sha(ROUND/'geometry.py')==source['geometry_sha256']
assert complete['CT_label_opens']==40 and complete['MRI_label_opens']==0
assert sha(PRED/'STAGE_A_SEAL.json')==auth['stage_a_seal_sha256']
assert sha(ROUND/'DECLARED_EXTERNAL.md')==auth['declaration_sha256']
assert sha(ROUND/'FROZEN_EXTERNAL.md')==auth['freeze_sha256']
events=[json.loads(l) for l in (OUT/'label_access.jsonl').read_text().splitlines()]
opens=[e for e in events if e['action']=='label_member_open'];decodes=[e for e in events if e['action']=='label_decoded']
assert len(opens)==len(decodes)==40
assert {e['case_id'] for e in opens}==set(auth['ct_cases'])
assert len({e['member'] for e in opens})==40 and all(int(e['case_id'].split('_')[1])<500 for e in opens)
cases={c:json.loads((OUT/'cases'/f'{c}.json').read_text()) for c in auth['ct_cases']}
assert len(cases)==40
for case in cases.values():
 for arm,a in case['arms'].items():assert a['independent_scorer_max_count_difference']==0
assets=ROUND/'chaos_all20';aseal=json.loads((assets/'ASSET_SEAL.json').read_text())
assert sha(assets/'prototype_fit.json')==aseal['files']['prototype_fit.json']
fit=json.loads((assets/'prototype_fit.json').read_text())
abstention=fit['N3'] is None
naming=dict(asset_seal_sha256=sha(assets/'ASSET_SEAL.json'),prototype_fit_sha256=sha(assets/'prototype_fit.json'),
 N1=fit['N1'],N2=fit['N2'],N3=fit['N3'],liver_prototype_index=fit['liver_index'],
 external_fit_or_naming=False,naming_abstentions_cases_A4=40 if abstention else 0,
 naming_abstentions_cases_A1=40 if abstention or fit['liver_index'] is None else 0,
 note='Frozen CHAOS all20 fit; empty prediction is not necessarily a naming abstention.')
newjson('NAMING_VERIFICATION.json',naming)
labels_by_split={s:sum('/'+s+'/' in e['member'] for e in opens) for s in ['labelsTr','labelsVa']}
arm_names={'A1':'P-B12 prototypes, threshold 0.20','A2':'V3.2 dense base, scale 1 / threshold 0.40',
 'A3':'V3.1 ensemble shift, scale 1 / threshold 0.40','A4':'B12 K8 + N3 + F1, threshold 0.30',
 'A5':'V3.1 ensemble shift, scale 1 / threshold 0.30'}
lines=['# Round 13 — external CT results; MRI deferred','',
'**Label-free inference with label-assisted development choices. External, single run.** No trained STEGO/EAGLE head is used in any arm. All five arms were frozen before external inference, and all are reported; no external result selected a parameter or arm.','',
f"Forty locked AMOS CT cases, {summary['slices']:,} axial slices, native 512×512 scoring. Primary includes every slice. Secondary uses the label-defined first-to-last liver-bearing slice range, inclusive with zero-mm margin. Values below are percentage points. TP/FP/FN are pooled within each patient before equal-patient averaging; SD is sample SD (ddof=1).",'',
'## Primary: all axial slices','',
'| Arm | Frozen method | Liver IoU mean ± SD [min–max] | Liver Dice mean ± SD [min–max] | IoU mean 95% CI | Dice mean 95% CI |',
'|---|---|---|---|---|---|']
for arm,e in summary['arms'].items():
 i=e['primary']['iou'];d=e['primary']['dice']
 lines.append(f"| {arm} | {arm_names[arm]} | {cell(i)} | {cell(d)} | [{number(i['ci95'][0])}, {number(i['ci95'][1])}] | [{number(d['ci95'][0])}, {number(d['ci95'][1])}] |")
lines+=['','Producer for all scores: `run_ct.py`; machine-readable values: `SUMMARY.json`, `per_patient.csv`, `per_slice.csv`, and `cases/<case>.json`. Labels are used only for scoring and the separately reported secondary z-range.','',
'## Paired differences','',
'Patient-level joint percentile bootstrap, 10,000 resamples, fixed seed 20261104. No multiplicity correction. Intervals concern these case IDs; independent-patient identity is not verified.','',
'| Contrast | Primary ΔIoU [95% CI] | Primary ΔDice [95% CI] | Secondary ΔIoU [95% CI] | Secondary ΔDice [95% CI] |',
'|---|---|---|---|---|']
for name,p in summary['paired'].items():
 lines.append(f"| {name} | {ci(p['primary']['iou'])} | {ci(p['primary']['dice'])} | {ci(p['secondary']['iou']) if p['secondary'] else 'NA'} | {ci(p['secondary']['dice']) if p['secondary'] else 'NA'} |")
lines+=['','## Secondary: label-defined liver-bearing z-range','',
'Includes empty slices between the first and last liver-bearing slices. This removes predictions outside that range, so it is not the primary deployment estimate.','',
'| Arm | Cases | Liver IoU mean ± SD [min–max] | Liver Dice mean ± SD [min–max] |','|---|---:|---|---|']
for arm,e in summary['arms'].items():
 p=e['secondary']
 lines.append(f"| {arm} | {p['iou']['n'] if p else 0} | {cell(p['iou']) if p else 'NA'} | {cell(p['dice']) if p else 'NA'} |")
lines+=['','## Empty-organ slices and abstentions','',
f"{summary['empty_gt_slices']:,} slices have no labeled liver. Cases with absent liver: {summary['absent_liver_cases'] or 'none'}. Absent annotated organ plus empty prediction scores 1; absent organ plus any prediction scores 0. Missing/unannotated organs would be NA, not background.",'',
'| Arm | FP pixels on empty-GT slices | Mean FP pixels / empty-GT slice | Empty-GT slices with any FP | Empty-prediction volumes |','|---|---:|---:|---:|---:|']
for arm,e in summary['arms'].items():
 lines.append(f"| {arm} | {e['empty_gt_fp_pixels']:,} | {e['mean_fp_pixels_per_empty_gt_slice']:.3f} | {e['empty_gt_slices_with_fp']:,} | {len(e['empty_predicted_cases'])} |")
lines += ['',f"Frozen CHAOS naming: N1={fit['N1']}, N2={fit['N2']}, N3={fit['N3']}. Liver prototype index={fit['liver_index']}. Naming abstentions: A1 {naming['naming_abstentions_cases_A1']}/40; A4 {naming['naming_abstentions_cases_A4']}/40. No external relabeling or matching was performed. Evidence: `NAMING_VERIFICATION.json` and hash-bound `../chaos_all20/prototype_fit.json`.",'',
'## Per-patient primary scores','',
'Each cell is liver IoU / Dice (%), pooled across all native pixels of that patient.','',
'| Case | Slices | A1 | A2 | A3 | A4 | A5 |','|---|---:|---|---|---|---|---|']
for cid in auth['ct_cases']:
 c=cases[cid];values=[f"{number(c['arms'][a]['primary']['iou'])} / {number(c['arms'][a]['primary']['dice'])}" for a in arm_names]
 lines.append(f"| {cid} | {c['slices']} | "+' | '.join(values)+' |')
lines+=['','## Per-patient secondary scores','',
'Each cell is liver IoU / Dice (%) within the label-defined range only. Canonical slice ranges and mean-slice diagnostic metrics are in `cases/` and `per_patient.csv`.','',
'| Case | A1 | A2 | A3 | A4 | A5 |','|---|---|---|---|---|---|']
for cid in auth['ct_cases']:
 c=cases[cid];values=[]
 for a in arm_names:
  v=c['arms'][a]['secondary'];values.append('NA' if v is None else f"{number(v['iou'])} / {number(v['dice'])}")
 lines.append(f"| {cid} | "+' | '.join(values)+' |')
lines+=['','## Verification and label-use ledger','',
f"- All {pre['files_verified']:,} Stage A output hashes and the frozen declarations/source hashes verified before external labels (`PREFLIGHT.json`). Prediction hash was rechecked on each CT prediction load.",
'- 63 synthetic metric/orientation tests passed, plus synthetic packed-prediction/ZIP roundtrip and guards blocking a second label open and any MRI label member (`SYNTHETIC_TESTS.json`, `synthetic_io/RESULT.json`).',
f"- Two independent count implementations agreed exactly on all {complete['scored_slice_arm_pairs']:,} slice/arm pairs: canonical boolean operations versus native-axis integer confusion histograms with independent nibabel orientation conversion. No count or pooled-metric discrepancy.",
'- Dataset documentation maps liver to ID 6. All labels were checked for integer IDs, geometry, scaling and affine compatibility. Known other IDs are liver-negative. Evidence: `DATASET_DOCUMENTATION.json`, `label_receipts/`.',
f"- Stage A external label opens: 0. Stage B CT: exactly 40 unique label members opened, hashed from those same bytes and decoded once each; {labels_by_split['labelsTr']} public train and {labels_by_split['labelsVa']} public validation cases. In-memory labels were shared by the two scorers.",
'- **MRI Stage B deferred by the user. MRI external label opens, decodes, hashes and scores: 0.** All sealed MRI predictions remain unmodified and unscored.',
'- No new predictions, training, fitting, parameter changes, arm selection, network access or external data downloads in Stage B. No bug or scorer disagreement encountered.',
'- Every member/patient/purpose/timestamp appears in `label_access.jsonl`; each member digest and geometry in `label_receipts/`; summary in `LABEL_USE_LEDGER.json`.',
'',f"Stage A global seal SHA-256: `{auth['stage_a_seal_sha256']}`.",
f"Frozen declaration SHA-256: `{auth['declaration_sha256']}`.",
f"Frozen contract SHA-256: `{auth['freeze_sha256']}`.",
f"CT-only amendment SHA-256: `{auth['amendment_sha256']}`.",
'Final Stage B manifest: `MANIFEST.json`; digest in `MANIFEST.sha256` (written after this report).','',
'## UNVERIFIED and limitations','',
'- AMOS case IDs are treated as patient units; independent patient identities are not established by the available metadata. Bootstrap interpretation depends on patient independence.',
'- This fixed random sample covers 40 eligible, labeled native-512 AMOS CT volumes, not all AMOS CT geometry, unlabeled cases, or another cohort. Completeness of organ annotation is assumed from public documentation; patient-level missing-organ annotation is not independently established.',
'- All CHAOS development patients informed earlier choices, including thresholds and morphology. No external-derived tuning was performed here. Differences from CHAOS metrics are not a matched-cohort comparison.',
'- Clinical usefulness and reliability on other acquisition protocols/cohorts remain unverified. No pass/fail threshold or pipeline adoption decision was declared.',
'- MRI performance is unmeasured here because the user deferred Stage B. Prior planned sequence-unknown stress-test inference remains sealed.',
'- Licence statements conflict; the previously declared restrictive attribution/non-commercial/share-alike assumption remains, with no redistribution of data or masks planned. Resolved licence status remains unverified.','']
with (OUT/'CT_RESULTS.md').open('x') as f:f.write('\n'.join(lines))
newjson('REPORT_VERIFICATION.json',dict(timestamp=dt.datetime.now(dt.timezone.utc).isoformat(),
 source_seal_unchanged=True,prior_declaration_hashes_unchanged=True,stage_a_seal_unchanged=True,
 unique_CT_label_opens=40,CT_decodes=40,MRI_label_opens=0,case_count=40,counts_crosscheck_exact=True,
 results_producer='run_ct.py',report_producer='build_report.py'))
print('CT_RESULTS.md written; all 5 arms reported; MRI label opens 0')
