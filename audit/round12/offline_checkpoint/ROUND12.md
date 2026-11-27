# Round 12 · exploratory development comparison

**Scoring is blocked before Stage B.** All patients informed earlier choices. Round 12 provides no new out-of-fold IoU or Dice and no evidence for changing the frozen deployment settings. External data remained locked. Label-free inference with label-assisted development choices.

## A. EAGLE closure

The original evaluator control reproduced frozen K8 at 70.8970% versus EAGLE at 26.9223% native hard liver IoU. Later calibrated guided filtering on train16 gave 85.5669% versus 85.353% for W3. Frozen E0 and E1 compare a different prototype readout; none of the three trained arms cleared that gate. The six-study table, including cohorts, metric definitions, evidence and label use, is in EAGLE_SUMMARY.md.

Across 8,269 regular files in the six directories, 8,053 had locally readable bytes and 216 were online-only. Zero observed path/content differences. The Mac project path resolves to the Drive path. Two independent backup copies and content hashes of the online-only files remain UNVERIFIED. See tree_hashes_offline.jsonl, tree_summary_offline.json.

The historical CT ledger is CT_VALIDATION_LEDGER.md. For example, R2b has patient-specific records of 95, 82, 98 and 197 validation row reads for patients 5, 6, 8 and 30. Other studies document cohort-level use; historical mask-open times and exact run-level attribution are incomplete. Round 8's pre-seal label-derived metadata read is recorded separately.

## B. Matched CT calibration, native 448-input comparison

| Arm | Image-only prediction status, all six thresholds | OOF IoU/Dice | Fold thresholds, edges and paired CIs |
|---|---|---|---|
| K8 B12 + N3 + F1 | 2,327/2,341 slices, six native 512 masks per available slice; 14 missing. Centre, temperature and N3 naming fixed. | UNVERIFIED | UNVERIFIED |
| K8 V12 + N3 + F1 | Original seed-0 centre and fit metadata are online-only. | UNVERIFIED | UNVERIFIED |
| V3.1-base | Frozen V12 cache and sealed baseline records are online-only; incomplete native image set. | UNVERIFIED | UNVERIFIED |
| V3.1-shift | Incomplete native image set; earlier thresholded masks do not provide the continuous shifted map for new thresholds. | UNVERIFIED | UNVERIFIED |

B12 used N3 cluster 2 and the training-only frozen fit. At threshold 0.50 its output was bitwise identical to the frozen B12 helper on one available image from each of 20 patients. This is implementation parity only. All 13,962 partial masks are recorded in partial_b12_manifest.json. The no-download inventory identified 14 CT validation records for which both the exact derivative and its linked raw DICOM are online-only. Each missing ID and canonical path is in input_availability.json. Other similarly named image families are not established substitutes.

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

Hashed pre-registration: DECLARED.sha256. Offline evidence manifest SHA-256: `23796d4542cd069e72576b5eaf2cfdb4f14f6dd7f2d6b5f9ae8e769b435e05ca`. MANIFEST.json binds the evidence files and the per-mask index; REPORT.sha256 separately binds this report to avoid a self-referential digest.
