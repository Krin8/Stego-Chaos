# P1 trained-head true five-fold out-of-fold protocol

Declared before fold training, prediction generation, or mask scoring.

## Question and scope
Estimate how the existing optimized P1 method performs when each CHAOS CT patient is predicted by a head that was trained without that patient. This is a retrospective development-cohort estimate; the same 20 labeled patients informed earlier pipeline decisions. No external or untouched-test claim will be made.

## Folds
Use the five fixed CT folds in `audit/round9/AMENDED_FOLDS.json` (seed 20261015), unchanged. Each fold trains on its 16 listed patients and predicts only its four held-out patients. Each of the 20 patients receives exactly one out-of-fold prediction.

## Training (fresh per fold)
- Frozen BiomedCLIP 448/28x28 L2-normalized B12 feature cache; no backbone training or feature regeneration.
- Fresh P1 head initialized with seed 0 independently for each fold; full two-branch training head 768→70 linear plus 768→768→70 nonlinear branch; Dropout2d 0.1.
- Same declared P1 training settings as `src2/configs/train_config.yaml`: Adam, LR 0.0005, batch 16, 500 batches, no scheduler; correspondence weights 0.67/0.25/0.63, shifts 0.794418/0.8869667053222656/0.797651, 11x11 feature samples, five random negative samples, P1 co-located same-patient partner offsets {-2,-1,+1,+2} in physical-position order. No label-dependent training loss.
- No early checkpoint selection: use the final 500-batch checkpoint. Train only on the 16 fold-fit patients.

## Prediction and naming
For each fold, use the optimized P1 inference embedding exactly as in the existing pipeline: nonlinear branch only, unnormalized 70-D codes. Fit K=8 Lloyd K-means on all patches of the 16 training patients only (seed 0, n_init 3, max_iter 100, tol 1e-4). Compute the existing train-fit temperature and N2 name from training-fold images only, with unchanged N2 parameters. Apply the selected liver cluster to the four held-out patients. Use the existing F1 chain and fixed threshold 0.30 (same as the P1 all-20 result): native inverse crop, guided filter size 25, epsilon 0.01, largest 8-connected component, hole fill, and disk closing radius 3. No Hungarian mapping, per-patient subset mapping, threshold tuning, or label-based adjustment.

## Scoring and label use
Stage A (all five fold trainings, K-means/N2 fitting, and all held-out predictions) reads no masks. Seal predictions and input/code hashes before Stage B. Stage B opens each of the 2,341 CT masks once, only to score the already sealed predictions. Primary metric: patient-pooled native 512 liver IoU/Dice, equal-patient mean and sample SD; also report global pooled IoU/Dice and secondary 224 scores. Empty/empty follows the existing P1 convention (IoU/Dice 0). Report per-fold and per-patient results.

## Comparison
Place the result beside the historical P1 all-20 descriptive score (83.9818 ± 2.7652 native IoU) and the previously reported P1 threshold-CV score (84.980 ± 1.832). Those are not true head-training OOF scores and are comparison references only. Do not claim direct matched superiority over another method unless its fold training and fit protocol match.

## Integrity and operations
Do not edit existing project source, data, caches, or checkpoints. New scripts, fold configs, logs, checkpoints, predictions, and reports stay inside this directory. Check for overlapping training before every fold and run folds sequentially. Each fold checkpoint and held-out predictions are hashed. Interrupted fold outputs are retained but excluded; rerun that fold from scratch in a fresh fold output. Stop on missing/mismatched inputs, overlap, non-finite loss, failed prediction seal, or failed label-order verification.
