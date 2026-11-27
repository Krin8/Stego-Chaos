# EAGLE bounded repair protocol

Declared 2026-10-31, before any gradient-training run in this directory. The sealing command records the exact UTC timestamp and SHA-256. Existing source, datasets, caches, checkpoints and earlier audit trees remain read-only; no network. All new outputs stay in `audit/eagle_fix/`.

## Fixed experiment population and measurements

- Training: original train16, all1869 images, same sample order/neighbour cache as the original EAGLE run; validation images/labels are excluded from training and selection.
- Train readout: exactly the200 anchors of `audit/eagle_diag/feature_plan.json`, stratified over16 patients, seed20261031. Its random partners supply cross-image diagnostics. No new sample selection.
- K8 readout: same actual `score_grids` function as `audit/eagle_diag/train_representations.py`, extracted without executing its top-level code. Native nearest inverse-crop, outside-crop background. KMeans on all156800 train200 patches, full-head L2 codes, seed0,n_init3,max_iter100,tol1e-4,Lloyd. Exhaustive256 train-only subsets maximize pooled IoU across train200; report the mean of16 patient-pooled IoUs using this one mapping. Labels are diagnostic only, not inputs to head training or k-means fitting. This oracle readout is optimistic.
- AUC: the prior corrected `affinity_recheck.py` definition: liver-anchor pairs, liver target versus background target, independently sampled11×11 coordinates, same original loss helper with restored-global-mean centering. Report intra and random-cross-image AUC; use train labels only. The actual helper transposes coordinate axes; labels use the same transpose.
- At every snapshot report normalized-code pixel std, cosine between normalized image-mean codes, K8 usage and number of clusters with≥1% patch usage. Readout monitors use the200 anchors. Every50 training batches also retain the original16-image monitor and online probe usage; clearly distinguish the populations/probes.

## Fixed configurations and bounds

Control and all candidates retain original `src_eagle/configs/ct_seed0_full.json` settings, except training seed/budget and the explicit changes below. Frozen last-three-block raw BiomedCLIP keys,448/28×28,2304→512 two-branch head, Dropout2d.1, Adam/batch16, original learning rates, original image-kNN sampling, original blur, spectral cues, weights, m transition at batch201, no main LR schedule. Do not introduce an own-image-positive arm or alter m units in this round.

| Arm | Change relative to control | Cap | Snapshots |
|---|---|---:|---|
|control|None|2000 batches|250,500,750,1000,1500,2000|
|color|Inverse BiomedCLIP normalization for color RBF, unit-window RGB, remove /255; sigma fixed by CALIBRATION_RULES.md|2000|same|
|negative|Only negative shift expression replaced by label-free fixed q90 of A; positive shift and weights unchanged|2000|same|
|combined|Exactly color+negative; eligible only under the gate below|2000|same|

Calibrations (already image-only; no head training): color sigma0.2166289985179901; negative shift0.8011875748634338. The latter attracts10% in the calibration sample. Frozen teacher dropout is disabled for calibration and retained during training. No recalibration after results. The color change repairs inherited near-constant affinities; it is not matching a raw[0,1] upstream loader, because upstream actually sends normalized images through /255 too.

At most3 distinct configurations beyond control. Seed1 replicas do not introduce another configuration. Run sequentially: control seed0; color seed0; negative seed0; then eligible color/negative seed1 replicas in that order; then eligible combined seed0 and, if indicated, seed1. Each starts fresh, same initialization procedure and original online backbone passes. No resume or automatic restart. Record optimizer, Python/NumPy/Torch/MPS RNG states for audit but restart from scratch only after explicit review of an interruption. No additional seeds or candidates.

Before every run save a process-overlap check; stop on another training process (including suspended), never kill it automatically. Time the first10 batches and report the projection. The explicit2000-batch budget supersedes the old5000-batch runtime projection guard; no model change to accelerate it. Stop on nonfinite values or unhandled errors; retain partial results. Collapse counters are reported, not used to select snapshots or silently change the requested cap.

## Gate definitions fixed before training

The user's terms “seed spread” and “each help partially” were unspecified. These conservative operational definitions were stated before training; no validation result determines them:

1. Baseline seed spread `s` = sample SD (ddof1), in IoU percentage points, of frozen final-token K8 train200 oracle patient-mean scores for KMeans seeds0,1,2. Same settings and readout, measured before training. This is readout seed variability, **not** a confidence interval or trained-head seed variability. Pass threshold `T=68.4+s`.
2. A candidate “looks better” for a seed1 replica if at batch1000 its seed0 IoU is strictly above control seed0 at1000, and its random-cross-image AUC is at least control's. No decision uses other snapshots. Every eligible replica has the same2000 cap/snapshots.
3. Color and negative “each help partially” for allowing combined if each seed0 batch1000 IoU exceeds control by more than `s`, with cross-image AUC no lower than control. The combined configuration runs only if **both** satisfy this rule. Seed1 results are reported but do not modify this predeclared combination gate.
4. Pass requires **both seed0 and seed1**, at fixedbatch1000, to have train200 oracle patient-mean IoU≥`T` AND random-cross-image code AUC≥.95. No best-snapshot choice. No passing replica means no validation scoring.
5. If multiple configurations pass, choose greatest minimum-of-two-seeds batch1000 IoU, then greatest minimum AUC, then fixed order color,negative,combined. Use seed0 batch1000 checkpoint for the sole final validation experiment, not whichever seed/snapshot scored best. All other results remain reported.

## Final validation boundary

Only if a candidate passes: freeze its seed0 batch1000 checkpoint, configuration and all scripts; fit final K8 on the full train16 with the original KMeans settings and seed0; name using the existing N2 on train images, never oracle labels. Generate and hash every val4 hard/refined prediction before opening any validation labels. Score that one frozen experiment once, all472 val slices, native per-patient pooled and mean-slice IoU/Dice, mean/sampleSD. No new run or tuning follows.

Keep original EAGLE inference/refinement settings (guided window25,epsilon.01,threshold.30,largest8-connected component,holefill,disk3 closing). Report the method difference from frozen baseline F1 (window17,threshold.5). Hard70.90 native is a matched scoring reference. The historical77.96 F1 headline is224; its already recorded native counterpart is77.943 from the prior control. Do not hide this resolution/refinement caveat or silently change F1 to improve a comparison.

The final result is a development result: these patients informed earlier choices. If no config passes, report failure of this bounded round; do not open validation labels or claim EAGLE cannot improve under every possible setting.

## Fidelity and safety verification

Before training: verify control uses original functions; fixed-negative positive term agrees exactly and negative term matches the original formula with only the substituted shift; color repair changes only inverse normalization/bandwidth in the original eigen routine. A tiny backward check may compute gradients but must not update parameters. Record source/input hashes and output hashes, command logs, label-use ledger and script hashes. Validation label files and arbitrary mixed-array loading are denied by the readout guard. The sole permitted mixed-container access reads its NPY header and explicitly seeks to verified training-row byte ranges (indices<1869); no validation row or full-file hash is read. Hash each used training row and header separately. This preserves the prior exact native targets without waiting for individual Drive mask files; it does not change labels or scoring.

No gradient training had started when this file was written. The first baseline readout attempt failed before scoring because the AST-imported mask loader lacked its module lookup constants; restore those exact constants and rerun, without any method/selection change. Phase A's synthetic scheduler check error is recorded in DEVIATIONS.md. Both are diagnostic tooling errors, not additional experiments.

Pre-training tooling amendment: after restoring the constants, the second baseline readout blocked inside a read of training PNG CT_14_0079.png (process17058, stack in baseline_wait_stack.txt). Only that diagnostic process was terminated. The readout now uses the original cached native-label container with the strict training-byte-range reader above. No completed new segmentation score or gradient-training run existed at this change. Header/used-row hashes replace a full-container hash specifically to avoid reading validation label bytes.
