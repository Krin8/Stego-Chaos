# Optimized P1 seed-0 evaluation on all 20 CT patients

Declared 2026-10-31 before this evaluation. User authorization: evaluate the existing optimized P1 trained head, seed 0, N2 plus refinement, on 20 patients.

## Fixed protocol

- Import the existing `src2` data, head, clustering, preprocessing, refinement and metric functions. Do not modify existing project source or artifacts.
- Load `src2/configs/pipeline.yaml` unchanged. Use the pinned `src2/checkpoints/p1_seed0.pt`; verify its configured SHA-256 and strict state loading.
- Reuse `audit/p1_hungarian/p1_fit/` unchanged. Verify centre digest, checkpoint/contract match, ordered sample IDs and feature-cache digest. Do not refit K-means or rename clusters.
- Frozen final-block normalized BiomedCLIP features at 448 / 28x28. The optimized inference head is the nonlinear branch only, without output L2 normalization. The checkpoint was trained using the full two-branch P1 head.
- K=8 train-16 centres, fixed N2 liver cluster C2, existing saved temperature. Raw nearest-centre hard assignments; the unchanged soft-score refinement uses guided size 25, epsilon 0.01, threshold 0.30, largest 8-connected component, hole filling and disk-radius-3 closing.
- All 2,341 ordered CT slices: 1,869 train slices / 16 patients and 472 validation slices / four patients. Preserve original split labels and report train16, val4 and all20 separately.
- CPU only, two Torch threads. Reuse cached features; no backbone forwards, gradient training, feature regeneration, dataset edits, package installs or downloads from model hubs. Google Drive may retrieve existing cloud-only input files.
- Stage A opens no label files. Save raw clusters, native hard masks and native refined masks for every slice, then a timestamped manifest with output hashes and input/source identities. Finish the seal before Stage B.
- Stage B uses the existing scoring-mask array only for scoring. Score native 512 and secondary 224, hard and refined, with the existing project metrics: patient-pooled IoU/Dice then equal-patient mean, sample SD, range; also mean-slice and globally pooled metrics. Retain the existing empty/empty=0 convention.
- Verify validation score/count parity against `audit/p1_hungarian/n2_baseline/metrics.json`. Do not use labels to adjust the model, centres, N2 selection, temperature, threshold or any other parameter.
- New files only in `audit/p1_all20_20261031/`. Existing outputs remain untouched. Each execution requires a fresh output directory.

## Interpretation

All20 includes the 16 patients used to train the head, fit K-means and select N2. Train16 scores are in-sample; val4 excludes those patients from these fitting stages, but those validation patients informed earlier development choices. All20 is a descriptive development-cohort result, not an independent generalization estimate. No comparison against a different method will be inferred from unmatched scopes.

## Outputs

`evaluate.py`, `execution.log`, and a fresh `output/` containing `resolved_config.json`, `raw_clusters.npy`, `N2_hard.npy`, `N2_refined.npy`, `prediction_manifest.json`, Stage-A/Stage-B label-use records, `metrics.json`, `per_patient.csv`, `per_slice.csv`, `verification.json`, `RESULTS.md` and a final output manifest.
