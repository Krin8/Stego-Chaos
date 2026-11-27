import hashlib, json
from collections import Counter
from pathlib import Path
r=Path(__file__).resolve().parent
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,v):p.write_text(json.dumps(v,indent=2)+'\n')
m=json.loads((r/'partial_b12_manifest.json').read_text())
assert len(m['outputs'])+len(m['missing'])==2341
assert len({v['index'] for v in m['outputs']})==len(m['outputs'])
assert all(sha(r/'stage_a_partial_b12'/v['path'])==v['sha256'] for v in m['outputs'])
cases=len(m['outputs']);remaining=len(m['missing']);parity=len(m['threshold_05_parity_patients'])
label=dict(historical_review='reports, filenames, ledgers, and digest comparison of locally resident historical artifacts. Includes label-derived artifacts; distinct from prediction.',stage_a='B12 partial predictions only, frozen naming configuration and image features; output and image digests in partial_b12_manifest.json',stage_a_ground_truth_reads=0,stage_b_started=False,stage_b_ground_truth_reads=0,external_accesses=0,no_full_stage_a_seal=True)
save(r/'LABEL_USE_LEDGER.json',label)
excluded={'ROUND12.md','MANIFEST.json','MANIFEST.sha256','REPORT.sha256'}
files={p.name:sha(p) for p in sorted(r.iterdir()) if p.is_file() and p.name not in excluded}
summary=json.loads((r/'tree_summary_offline.json').read_text())
scope='Round 12 offline checkpoint. The partial mask file digests are transitively bound by partial_b12_manifest.json; this is not a full prediction seal.'
save(r/'MANIFEST.json',dict(status='blocked_before_Stage_B',scope=scope,files=files))
h=sha(r/'MANIFEST.json')
(r/'MANIFEST.sha256').write_text(h+'  MANIFEST.json\n')
(r/'ROUND12.md').write_text(f'''# Round 12 · exploratory development comparison

**Scoring is blocked before Stage B.** All patients informed earlier choices. Round 12 provides no new out-of-fold IoU or Dice and no evidence for changing the frozen deployment settings. External data remained locked. Label-free inference with label-assisted development choices.

## A. EAGLE closure

The original evaluator control reproduced frozen K8 at 70.8970% versus EAGLE at 26.9223% native hard liver IoU. Later calibrated guided filtering on train16 gave 85.5669% versus 85.353% for W3. Frozen E0 and E1 compare a different prototype readout; none of the three trained arms cleared that gate. The six-study table, including cohorts, metric definitions, evidence and label use, is in EAGLE_SUMMARY.md.

Across {sum(v['regular'] for v in summary.values()):,} regular files in the six directories, {sum(v['hashed'] for v in summary.values()):,} had locally readable bytes and {sum(v['placeholders'] for v in summary.values())} were online-only. Zero observed path/content differences. The Mac project path resolves to the Drive path. Two independent backup copies and content hashes of the online-only files remain UNVERIFIED. See tree_hashes_offline.jsonl, tree_summary_offline.json.

The historical CT ledger is CT_VALIDATION_LEDGER.md. For example, R2b has patient-specific records of 95, 82, 98 and 197 validation row reads for patients 5, 6, 8 and 30. Other studies document cohort-level use; historical mask-open times and exact run-level attribution are incomplete. Round 8's pre-seal label-derived metadata read is recorded separately.

## B. Matched CT calibration, native 448-input comparison

| Arm | Image-only prediction status, all six thresholds | OOF IoU/Dice | Fold thresholds, edges and paired CIs |
|---|---|---|---|
| K8 B12 + N3 + F1 | {cases:,}/2,341 slices, six native 512 masks per available slice; {remaining} missing. Centre, temperature and N3 naming fixed. | UNVERIFIED | UNVERIFIED |
| K8 V12 + N3 + F1 | Original seed-0 centre and fit metadata are online-only. | UNVERIFIED | UNVERIFIED |
| V3.1-base | Frozen V12 cache and sealed baseline records are online-only; incomplete native image set. | UNVERIFIED | UNVERIFIED |
| V3.1-shift | Incomplete native image set; earlier thresholded masks do not provide the continuous shifted map for new thresholds. | UNVERIFIED | UNVERIFIED |

B12 used N3 cluster {m['naming']} and the training-only frozen fit. At threshold 0.50 its output was bitwise identical to the frozen B12 helper on one available image from each of {parity} patients. This is implementation parity only. All {cases*6:,} partial masks are recorded in partial_b12_manifest.json. The no-download inventory identified {remaining} CT validation records for which both the exact derivative and its linked raw DICOM are online-only. Each missing ID and canonical path is in input_availability.json. Other similarly named image families are not established substitutes.

## C. V3.1 bracketed re-tuning and freeze

| Sequence | Existing frozen scale / threshold | Declared cells | OOF gain, CI, fold stability, edge and adoption |
|---|---|---:|---|
| CT | 1 / 0.4 | 6 | UNVERIFIED |
| T1 in-phase | 1 / 0.5 | 16 | UNVERIFIED |
| T2-SPIR | 0.5 / 0.4 | 16 | UNVERIFIED |

Both required Round 5 MRI V12 feature files and their Round 6 record lists were online-only at inventory time. Prior aggregate scores cannot supply predictions for the expanded grid. The offline checkpoint cannot support a partial-grid or reduced-patient comparison. The nested-CV arithmetic passed synthetic checks for held-out exclusion, tie-breaking and gain gating. No patient scores entered those checks. No Round 12 setting was adopted. The existing V3.1 contract remains in force.

## Label-use ledger and outstanding evidence

- Historical analysis used existing reports, access ledgers and artifact hashes. LABEL_USE_LEDGER.json separates this from inference.
- Stage A B12 inference had zero ground-truth reads. The individual output digests are verified; the complete multi-arm Stage A has not been sealed.
- Stage B has not started. Zero CT or MRI masks were opened for Round 12 scoring. Zero external data accesses.
- UNVERIFIED: complete file-content comparison, independent remote backup, exact access history for unlogged rounds, all new OOF scores, pairwise intervals, grid edges and freeze decisions.
- To resume, make the existing canonical project inputs available locally, or authorize retrieving these existing Drive project files. Then complete every arm, seal all predictions, and only then open development labels.

Hashed pre-registration: DECLARED.sha256. Offline evidence manifest SHA-256: `{h}`. MANIFEST.json binds the evidence files and the per-mask index; REPORT.sha256 separately binds this report to avoid a self-referential digest.
''')
(r/'REPORT.sha256').write_text(sha(r/'ROUND12.md')+'  ROUND12.md\n')
print(cases,remaining,parity,h)
