# Clean-teacher P1: five-fold out-of-fold evaluation

## Question
Estimate the clean-teacher P1 head on the same 20-patient CHAOS CT cohort using the same five-fold, per-patient out-of-fold protocol as the saved ordinary-P1 OOF comparison. This is a retrospective development-cohort estimate; previous work used these patients, so this is not an untouched test result.

## Fixed evaluation protocol
- Folds: the five CT patient folds in `audit/round9/AMENDED_FOLDS.json` (seed 20261015), unchanged. Each fold trains on 16 patients and predicts its four held-out patients; each patient is scored once from a model that excluded that patient.
- Backbone/features: reuse the verified frozen BiomedCLIP B12 final-block feature cache at 448 input / 28x28 grid; do not regenerate it or train the backbone.
- Model/training: use the same P1 two-branch head, initialization seed 0, 500 batches, batch 16, Adam at 0.0005, no scheduler, and all correspondence shifts/weights and sampling settings from the saved ordinary-P1 OOF configs. The sole training change is `clean_teacher=True`, which uses clean frozen feature targets for the correspondence terms while retaining the same student/head behavior. No mask or label is used in the training objective.
- Clustering/naming: fit K=8 on each fold's 16 training patients only and apply the existing label-free N2 name fitted on those patients. No Hungarian or label-assisted cluster mapping.
- Postprocessing: existing F1 chain, including native inverse crop, guided filter size 25 / epsilon 0.01, 8-connected largest component, hole filling, and closing disk radius 3.
- Threshold: fixed 0.30, matching the ordinary-P1 true-OOF report. No threshold selection or adjustment in this run.
- Metrics: patient-pooled IoU and Dice after assembling the five held-out folds, patient mean and sample SD, global pooled score, and secondary 224-scale score. Use the same metric implementation as the ordinary-P1 OOF report.

## Label access and sealing
- Stage A (fold training, fold-only K8/N2 fitting, held-out prediction): masks remain closed; expected label opens = 0. Seal each fold and all predictions before scoring.
- Stage B: after the global Stage-A hash verification succeeds, open each of the 2,341 native CT mask rows once, only to score the sealed OOF predictions. Record every row in `score_reads.jsonl`; verify the mask digest against the existing provenance digest before publishing results.

## Comparison and interpretation
Compare directly with `audit/p1_true_oof_20261109/RESULTS.md`, which uses the same folds, fixed threshold 0.30, K8/N2 fitting scope, F1 chain, and metric definitions. Also show the earlier four-patient clean-teacher result (86.492% ± 2.066% IoU) only as context, explicitly marked as a different, smaller internal holdout with a fit-selected threshold and not directly comparable. Report the per-patient OOF result; do not use held-out labels to tune anything.

## Integrity
Do not alter source, datasets, feature caches, or earlier audit artifacts. Keep all new configs, scripts, checkpoints, predictions, seals, logs, and scores in this directory. Run folds sequentially and verify no concurrent STEGO training before each fold. If interrupted, retain partial output but rerun that fold from scratch in a fresh fold directory; do not include partial artifacts. Stop on hash mismatch, unexpected label access, non-finite loss, or failed seal.
