# SD audit — new corrections only

All values below are recomputed from stored patient records; raw masks are not opened. Mean/SD units follow the source. `sd_recomputations.json` gives all observations, patient IDs, means, population SD and corrected sample SD for every recovered group. `sd_report_mentions.json` preserves each report file:line and printed pair. A printed pair without a unique producer and patient-set match remains UNVERIFIED; numerical coincidence does not establish attribution. Algorithmic N1 z-score population SD is unchanged. Across-seed SD is not a patient SD.

| Historical item | Evidence | Old SD (percentage points) | Patient sample SD | Status |
|---|---|---:|---:|---|
| VERIFY4 untrained, seed0 iou | audit/colocated/verify2/untrained_results.json / N3/F1/224; historical_metrics.py | 1.810356 | 2.090419 | Per-patient counts recovered |
| VERIFY4 untrained, seed0 dice | audit/colocated/verify2/untrained_results.json / N3/F1/224; historical_metrics.py | 1.145000 | 1.322132 | Per-patient counts recovered |
| VERIFY4 frozen, seed0 iou | audit/colocated/verify2/frozen_results.json / N3/F1/224; historical_metrics.py | 1.790734 | 2.067761 | Per-patient counts recovered |
| VERIFY4 frozen, seed0 dice | audit/colocated/verify2/frozen_results.json / N3/F1/224; historical_metrics.py | 1.132563 | 1.307771 | Per-patient counts recovered |

## Every located SD call

| File:line | Call | Classification |
|---|---|---|
| experiments/stego_calibrated/stages.py:64 | `sim.std(0,keepdims=True)` | potential default population / receiver UNVERIFIED |
| experiments/stego_calibrated/reference_loss.py:48 | `t1.std()` | potential default population / receiver UNVERIFIED |
| experiments/stego_calibrated/train.py:50 | `z.flatten(2).std(2)` | potential default population / receiver UNVERIFIED |
| experiments/stego_residual/stages.py:64 | `sim.std(0,keepdims=True)` | potential default population / receiver UNVERIFIED |
| experiments/stego_residual/reference_loss.py:48 | `t1.std()` | potential default population / receiver UNVERIFIED |
| experiments/stego_residual/train.py:50 | `z.flatten(2).std(2)` | potential default population / receiver UNVERIFIED |
| experiments/stego_masked/stages.py:64 | `sim.std(0,keepdims=True)` | potential default population / receiver UNVERIFIED |
| experiments/stego_masked/reference_loss.py:48 | `t1.std()` | potential default population / receiver UNVERIFIED |
| experiments/stego_masked/train.py:55 | `z.flatten(2).std(2)` | potential default population / receiver UNVERIFIED |
| experiments/stego_colocated/stages.py:64 | `sim.std(0,keepdims=True)` | potential default population / receiver UNVERIFIED |
| experiments/stego_colocated/reference_loss.py:48 | `t1.std()` | potential default population / receiver UNVERIFIED |
| experiments/stego_colocated/train.py:65 | `z.flatten(2).std(2)` | potential default population / receiver UNVERIFIED |
| experiments/dense_stego_biomedclip/stages.py:66 | `sim.std(0,keepdims=True)` | potential default population / receiver UNVERIFIED |
| experiments/dense_stego_biomedclip/train.py:33 | `za.flatten(2).std(2)` | potential default population / receiver UNVERIFIED |
| experiments/stego_biomedclip/stages.py:63 | `sim.std(0,keepdims=True)` | potential default population / receiver UNVERIFIED |
| experiments/stego_biomedclip/reference_loss.py:48 | `t1.std()` | potential default population / receiver UNVERIFIED |
| experiments/stego_biomedclip/resume_seed1.py:52 | `z.flatten(2).std(2)` | potential default population / receiver UNVERIFIED |
| experiments/stego_biomedclip/train.py:73 | `z.flatten(2).std(2)` | potential default population / receiver UNVERIFIED |
| experiments/stego_biomedclip/evaluate.py:86 | `np.std(v,ddof=1)` | explicit sample |
| experiments/stego_biomedclip/reference/src/modules.py:322 | `t1.std()` | potential default population / receiver UNVERIFIED |
| src2/metrics.py:35 | `a.std(ddof=1)` | explicit sample |
| src2/reference_loss.py:48 | `t1.std()` | potential default population / receiver UNVERIFIED |
| src2/collapse_monitor.py:15 | `z.flatten(2).std(2)` | potential default population / receiver UNVERIFIED |
| optimized_p1_pipeline/06_provenance/original_reference_loss.py:48 | `t1.std()` | potential default population / receiver UNVERIFIED |
| audit/ensemble/run_ensembles.py:253 | `np.std(pat_ious, ddof=0)` | explicit population |
| audit/ensemble/run_ensembles.py:254 | `np.std(pat_dices, ddof=0)` | explicit population |
| audit/ensemble/run_ensembles.py:255 | `np.std(slice_ious, ddof=0)` | explicit population |
| audit/ensemble/run_ensembles.py:256 | `np.std(slice_dices, ddof=0)` | explicit population |
| audit/ensemble/verify4/run.py:162 | `sim.std(0,keepdims=True)` | potential default population / receiver UNVERIFIED |
| audit/ensemble/verify4/run.py:346 | `np.std(a_all_ious)` | potential default population / receiver UNVERIFIED |
| audit/ensemble/verify4/run.py:346 | `np.std(a_all_dices)` | potential default population / receiver UNVERIFIED |
| audit/ensemble/verify4/run.py:347 | `np.std(b_all_ious)` | potential default population / receiver UNVERIFIED |
| audit/ensemble/verify4/run.py:347 | `np.std(b_all_dices)` | potential default population / receiver UNVERIFIED |
| audit/ensemble/verify4/run.py:331 | `np.std(res['iou'])` | potential default population / receiver UNVERIFIED |
| audit/ensemble/verify4/run.py:331 | `np.std(res['dice'])` | potential default population / receiver UNVERIFIED |
| audit/ensemble/verify4/run_optimized2.py:162 | `sim.std(0,keepdims=True)` | potential default population / receiver UNVERIFIED |
| audit/ensemble/verify4/run_optimized2.py:346 | `np.std(a_all_ious)` | potential default population / receiver UNVERIFIED |
| audit/ensemble/verify4/run_optimized2.py:346 | `np.std(a_all_dices)` | potential default population / receiver UNVERIFIED |
| audit/ensemble/verify4/run_optimized2.py:347 | `np.std(b_all_ious)` | potential default population / receiver UNVERIFIED |
| audit/ensemble/verify4/run_optimized2.py:347 | `np.std(b_all_dices)` | potential default population / receiver UNVERIFIED |
| audit/ensemble/verify4/run_optimized2.py:331 | `np.std(res['iou'])` | potential default population / receiver UNVERIFIED |
| audit/ensemble/verify4/run_optimized2.py:331 | `np.std(res['dice'])` | potential default population / receiver UNVERIFIED |
| audit/ensemble/verify4/run_optimized3.py:152 | `sim.std(0,keepdims=True)` | potential default population / receiver UNVERIFIED |
| audit/ensemble/verify4/run_optimized.py:166 | `sim.std(0,keepdims=True)` | potential default population / receiver UNVERIFIED |
| audit/final_pipeline_n3/report.py:7 | `a.std(ddof=1)` | explicit sample |
| audit/final_pipeline/report.py:7 | `a.std(ddof=1)` | explicit sample |
| audit/stego_ideas/batch_shifts.py:31 | `v.std(0,ddof=1)` | explicit sample |
| audit/calibrated/calibrate.py:84 | `flat.std(0)` | potential default population / receiver UNVERIFIED |
| audit/calibrated/calibrate.py:71 | `z.flatten(2).std(2)` | potential default population / receiver UNVERIFIED |
| audit/scratch/diag_collapse.py:25 | `v.permute(1,0,2,3).reshape(v.shape[1],-1).std(dim=1,unbiased=False)` | potential default population / receiver UNVERIFIED |
| audit/scratch/diag_collapse.py:26 | `v.flatten(2).std(dim=2,unbiased=False)` | potential default population / receiver UNVERIFIED |
| audit/scratch/final_baseline/validate.py:35 | `values.std(ddof=1)` | explicit sample |
| audit/scratch/final_baseline/report.py:9 | `v.std(ddof=1)` | explicit sample |
| audit/scratch/final_baseline/score.py:44 | `v.std(ddof=1)` | explicit sample |
| audit/naming/stage_a.py:89 | `sim.std(0,keepdims=True)` | potential default population / receiver UNVERIFIED |
| audit/naming/publication/report_results.py:40 | `np.std(v,ddof=1)` | explicit sample |
| audit/improve/pipeline.py:48 | `v.std(ddof=1)` | explicit sample |
| audit/mri/stage_a.py:92 | `cosine.std(0,keepdims=True)` | potential default population / receiver UNVERIFIED |
| audit/mri/stage_b.py:15 | `v.std(ddof=1)` | explicit sample |
| audit/mri/round4/helpers.py:32 | `a.std(ddof=1)` | explicit sample |
| audit/mri/round4/report.py:16 | `a.std(ddof=1)` | explicit sample |
| audit/mri/round4/report.py:16 | `b.std(ddof=1)` | explicit sample |
| audit/mri/round3/stage_a.py:80 | `cosine.std(0,keepdims=True)` | potential default population / receiver UNVERIFIED |
| audit/mri/round3/helpers.py:32 | `a.std(ddof=1)` | explicit sample |
| audit/mri/round3/report.py:22 | `x.std(ddof=1)` | explicit sample |
| audit/mri/round3/report.py:22 | `v.std(ddof=1)` | explicit sample |
| audit/mri/round2/stage_a.py:93 | `cosine.std(0,keepdims=True)` | potential default population / receiver UNVERIFIED |
| audit/mri/round2/helpers.py:32 | `a.std(ddof=1)` | explicit sample |
| audit/mri/round2/report.py:25 | `a.std(ddof=1)` | explicit sample |
| audit/mri/round2/report.py:25 | `v.std(ddof=1)` | explicit sample |
| audit/mri/diagnose/diagnostics.py:7 | `a[body].std()` | potential default population / receiver UNVERIFIED |
| audit/mri/diagnose/diagnostics.py:7 | `im[body].std()` | potential default population / receiver UNVERIFIED |
| audit/mri/diagnose/norm_stage_a.py:92 | `cosine.std(0,keepdims=True)` | potential default population / receiver UNVERIFIED |
| audit/mri/diagnose/finalize.py:23 | `a.std(ddof=1)` | explicit sample |
| audit/mri/diagnose/norm_stage_b.py:25 | `v.std(ddof=1)` | explicit sample |
| audit/mri/diagnose/helpers.py:32 | `a.std(ddof=1)` | explicit sample |
| audit/colocated/verify2/run_frozen.py:162 | `sim.std(0,keepdims=True)` | potential default population / receiver UNVERIFIED |
| audit/colocated/verify2/builder.py:107 | `np.std([data[s][res]['hard'][k]['mean'] for s in ['0', '1', '2']])` | potential default population / receiver UNVERIFIED |
| audit/colocated/verify2/builder.py:108 | `np.std([data[s][res]['F1'][k]['mean'] for s in ['0', '1', '2']])` | potential default population / receiver UNVERIFIED |
| audit/colocated/verify2/builder.py:74 | `np.std(slice_ious)` | potential default population / receiver UNVERIFIED |
| audit/colocated/verify2/builder.py:75 | `np.std(slice_dices)` | potential default population / receiver UNVERIFIED |
| audit/colocated/verify2/builder.py:76 | `np.std(slice_ious)` | potential default population / receiver UNVERIFIED |
| audit/colocated/verify2/builder.py:77 | `np.std(slice_dices)` | potential default population / receiver UNVERIFIED |
| audit/colocated/verify2/run_untrained.py:162 | `sim.std(0,keepdims=True)` | potential default population / receiver UNVERIFIED |
| audit/preflight/diagnose.py:84 | `flat.std(0)` | potential default population / receiver UNVERIFIED |
| audit/preflight/diagnose.py:71 | `z.flatten(2).std(2)` | potential default population / receiver UNVERIFIED |
| PROJECT_MAP/02_core_source/backbone_heads_and_losses.py:470 | `t1.std()` | potential default population / receiver UNVERIFIED |
| PROJECT_MAP/02_core_source/vis_corr.py:481 | `self_corr_map.std()` | potential default population / receiver UNVERIFIED |
| PROJECT_MAP/02_core_source/vis_corr.py:529 | `knn_corr_map.std()` | potential default population / receiver UNVERIFIED |
| PROJECT_MAP/02_core_source/plot_pr_curves.py:30 | `fd.std([3, 4], keepdim=True)` | potential default population / receiver UNVERIFIED |
| src/modules.py:470 | `t1.std()` | potential default population / receiver UNVERIFIED |
| src/vis_corr.py:481 | `self_corr_map.std()` | potential default population / receiver UNVERIFIED |
| src/vis_corr.py:529 | `knn_corr_map.std()` | potential default population / receiver UNVERIFIED |
| src/plot_pr_curves.py:30 | `fd.std([3, 4], keepdim=True)` | potential default population / receiver UNVERIFIED |
| src/tests/test_modules.py:188 | `actual.std()` | potential default population / receiver UNVERIFIED |

## Coverage and remaining attribution

Scan scope and parse failures: `sd_scope.json`. The full report-occurrence ledger is `sd_report_mentions.json`; the complete corrections table of recoverable per-patient groups is `sd_corrections.tsv`. Reports without stored patient-level observations or without a unique producer link remain UNVERIFIED, not silently repaired. VERIFY4 seed1/seed2 means differ from verify2 stored results; their report SD cannot be corrected using a different run. No historical report has been edited.
