# Historical CT validation-label use

The four development patients are 5 (95 slices), 6 (82), 8 (98) and 30 (197). “Four” below means those four IDs. “Cohort” means the experiment documents scoring the full 472 slices or all 20 patients; it establishes use of those patients' ground truth but does not establish the number of physical opens (several scorers used arrays of cached masks or confusion matrices). “Events” means saved patient-specific access entries. “Unknown” is not a zero. Sources are relative to audit/. historical_report_index.json supplies original path, line number, content hash and excerpts for the available reports. No historical raw mask files were opened for this review.

| Task | Patients | Documented use | Evidence and limitations |
|---|---|---|---|
| Original audit, DECISIONS, FIXES and FIXES2 | Exact CT subjects UNVERIFIED | Data pairing, overlays, empty masks, dataset and preprocessing diagnostics or synthetic tests. Dry-run counts alone cannot establish a mask read. | AUDIT.md not scanned in full; DECISIONS.md, FIXES.md, FIXES2.md. No comprehensive event ledger established. |
| FIXES3 control, seed validation and full C | Four as validation cohort; separately selected examples | Validation metrics, cluster mapping, checkpoint comparisons and GT overlays. | FIXES3.md; run_records; FORENSICS.md reconstructs full-cohort evaluation. Exact opens by optimization step are UNVERIFIED. |
| DIAG | Four, 25 sampled slices each for feature ceiling; differing samples for collapse tracing | Probe evaluation, cluster evaluation and diagnosis | DIAG.md:18. Not all 472 for this comparison. |
| FORENSICS and BASELINE | Four | Per-checkpoint assignment diagnostics, label-assisted subset scoring and held-out-patient mapping | FORENSICS.md:15 and BASELINE.md. Distinguish old stored counts from newly scored assignments. |
| PAIRS, CROSSPATIENT, SELECTIVITY, stego_ideas | Four | Pair labels and liver-anchor selectivity, also code/probe segmentation evaluation in PAIRS | PAIRS.md, CROSSPATIENT.md, SELECTIVITY.md:23, stego_ideas/IDEAS.md:7. |
| FIXES4 | Four | Matched checkpoint evaluation, minority-cluster mapping, LOPO and GT overlays | FIXES4.md:12. |
| FINAL_BASELINE, IMPROVE, IMPROVE2 | Four within the 20 | LOPO mapping and scoring; grid ceiling, exploratory parent selection and component/surface diagnostics where applicable | FINAL_BASELINE.md, improve/IMPROVE.md and improve2/IMPROVE2.md. |
| FINAL_PIPELINE, FINAL_PIPELINE_N3, NAMING | Four | Inductive scoring; all-20 analyses include same patients. Naming Stage B also reports agreement with assisted choices and organ precision/recall. | final_pipeline/FINAL_PIPELINE.md, naming/{NAMING.md,label_use_ledger.json}, final_pipeline_n3/README.md. A copied historical table is not an independent access event. |
| DINO and DINO2 | Four in selectivity and within all20 LOPO | Cluster mapping, scoring, selectivity | dino/DINO.md:53, dino2/DINO2.md:82. |
| Preflight vs FIXES5 | No CT validation reads in preflight; four in FIXES5 Stage B | Preflight label-free diagnostic; subsequent calibrated-head scores by validation patient | preflight/PREFLIGHT.md and FIXES5.md:190 onward. |
| FIXES6, colocated/verify2, FIXES7, FIXES8, ensemble and VERIFY4 | Four reported in the comparison program; provenance varies by run | Original FIXES6 launch stopped before Stage B. Subsequent verification/ensemble reports contain scores and disclose prior validation-informed parameter choices. | FIXES6.md:227, colocated/verify2/VERIFY2.md, ensemble/ENSEMBLE.md and ensemble/verify4/VERIFY4.md. Exact reads per individual FIXES7/FIXES8 run and historical VERIFY4 order UNVERIFIED. |
| P1 Hungarian, many-to-one and per-image oracle | Four | GT used to fit mapping and score; per-image search uses the scored slice itself | p1_hungarian/{RESULTS,MANY_TO_ONE,PER_IMAGE_ORACLE}.md. |
| P1 all20 | Four within all20 | All20 / split score computation of optimized P1 | p1_all20_20261031/STATUS.md. |
| Round 5 A2, A4 and Phase B | A2 all four; A4 five slices (patients 5 twice, 6, 8, 30); all20 layer scoring includes four | Replay scoring, unchanged runtime check, LOPO scoring | round5/ROUND5.md:54–70. A2 read cached cohort-sized label arrays but scored only validation rows. |
| MRI-only series including MRI rounds 2–4 and Round 6 | Outside CT scope | MRI labels are a separate cohort. A mention of earlier CT numbers does not establish a new CT mask read. | mri/, round6_mri/. Full historical per-open trace UNVERIFIED. |
| Round 7 CT symmetry | Four | CT inductive scoring | round7/CT_ALL_TABLES.md; original stageB ledger online-only. |
| Round 8 and Round 9 | Four within all20 | CT comparisons and Round 9 threshold/scale selection and evaluation. All patients influenced development. | round8/ROUND8.md:413–432; round9/ROUND9.md:558. Round 8 additionally opened label-derived MRI metadata before sealing; its failed CT224 subprocess did not flush its ledger. |
| Round 10 and Round 11 | Round 10 exact opens UNVERIFIED offline; Round 11 zero | External-readiness dry runs | round10/LABEL_USE_LEDGER.json online-only; round11/LABEL_USE_LEDGER.json records zero raw label opens. |
| EAGLE diagnosis | Four | Evaluator control, cluster diagnostics, reference and EAGLE scores/visuals | eagle_diag/{DIAGNOSIS.md,label_ledger.json}. Train diagnostics also used derived patch labels. |
| EAGLE fix, Gate 0, 1H, H0, T0, T0-D, R1 | No new validation scoring reported | Train-only diagnostics, or reuse of historical scores | Each task's REPORT.md. Prior validation figures in these reports do not imply reopening those masks. |
| EAGLE R2 / R2b | R2 stopped before scoring; R2b events for all four | R2b validation after its train gate | eagle_r2b/val_label_reads.jsonl: one header, then 95/82/98/197 row reads respectively; exact ledger digest in r2b_verified_row_reads.json. |
| EAGLE R3, R4, E1 | No new validation scoring reported | Train-only attribution, calibration and student readout | eagle_r3/REPORT.md, eagle_r4/REPORT.md and eagle_e1/REPORT.md:90. |
| Round 12 to date | None | Historical report review separate from Stage A; no new raw CT or MRI masks opened | Stage B has not started. |

This is a task-level accounting for the identifiable experiments. Scores establish use of labels, but only access logs establish exact files and times. A complete per-open access history for every historical process, including older demos, exploratory scratch scripts and interrupted or unlogged runs, is UNVERIFIED. The report index identifies unavailable evidence. There is no claim of an untouched CT validation cohort.

### Amended Round 12 progress

The original Round 12 row describes the offline checkpoint only. The two recovery logs contain byte-read receipts for copies of the listed project artifacts. The subsequent scientific Stage A uses images and frozen artifacts only. The completed Stage B ledger, once issued as stage_b_ledger.json, identifies ground-truth access for scoring and fold-restricted selection. All four CT development patients are included in the declared 20-patient evaluation.

### Previously unavailable access evidence

Recovered original Stage B access logs for Rounds 7, 8 and 9. In **each** round, recorded CT validation mask opens were patient 5: 190 (95 unique), patient 6: 164 (82 unique), patient 8: 196 (98 unique), and patient 30: 394 (197 unique). These counts refer to the named Stage B process, not every program in that round. Round 10's original ledger explicitly records zero label-file opens. This resolves its prior offline uncertainty. File paths and original ledger digests are in offline_recovery/historical_ct_events.json.
