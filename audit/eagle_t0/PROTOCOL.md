# Gate T0 — predeclared EAGLE CT loss/cue ablation

Written before new numerical computation. The declaration seal records SHA-256 and UTC timestamp before verification, cue generation, timing or training. No network. Existing project source, datasets, caches, checkpoints and earlier audits are read-only. All new outputs reside in audit/eagle_t0. No validation labels or scoring. These are development diagnostics; the patients informed earlier choices.

## Immutable baseline and arms

Copy the bounded-repair helpers/train/readout implementations from audit/eagle_fix and the relevant Gate0 cue/scoring code into this directory; retain upstream imports read-only. Record copied-source hashes and diffs. Use src_eagle/configs/ct_seed0_full.json unchanged except arm, seed, output path and budget. Train1869 slices of train16; batch16, frozen online BiomedCLIP raw keys from blocks10/11/12 at448/28x28; head2304->512, both branches, Dropout2d0.1. Adam main0.0005, cluster0.005, eigen0.00005, no LR schedule, configured CPU2 threads and MPS. Image-kNN cache30, sample among first7, photometric blur unchanged. Correspondence positive0.25, negative0.63, scale1; ObjNCE forward/reverse0.85 each; temperature0.07, global fraction0.7, medoid prototypes. Original adaptive shifts, color scaling (/255 after model normalization), color sigma0.1, all weights unchanged.

Mix m = min(1[batch>200],0.9). Eigen loss and detached online K8 cluster-probe loss remain active throughout. No restored head, optimizer, RNG or checkpoint from an earlier run.

- T-B: exact bounded-repair control, full objective.
- T-A: identical but ObjNCE contribution is exactly zero for every batch; keep m and (1-m)*correspondence weighting unchanged, including its reduction after batch200. Retain all initialized modules/optimizer groups. Skipping the disabled deterministic ObjNCE forward is permitted; no correspondence compensation.
- T-C: same control objective with body-restricted cue graph. Preserve k=4 eigenvectors, drop first ->3 channels,32 online cue classes. No spatial cutoff, color calibration, altered shifts or new affinity terms.

T-C body rule is the existing Gate0 image-only mask: invert model normalization to the448 windowed unit image, average replicated channels; threshold>0.05 (equivalent to HU>-130 inside the[-150,250] window), largest8-connected component, fill holes. A16x16 patch belongs to body if at least50% of pixels are in that mask. Derive from the unaugmented partner and reuse for its photometric-only augmented view. If no component/body patches or fewer than4 body nodes exist, stop and report; no full-frame fallback. This is the Gate0 threshold mask, not N2's separate HU>-500 naming mask.

Construct the same color+head-code affinity on retained nodes only, preserving float32 normalization, normalized Laplacian, CPU torch.linalg.eigh(UPLO=U), first4 vectors and original global sign rule. Scatter retained3-channel vectors into zero-filled grids. Air has a separate stored cue ID32, never one of the32 learned classes. Exclude air from both eigen-prototype losses and ObjNCE source/target rows, medoid construction, and teacher-affinity weighting (both row and column axes; normalize retained columns as in the original formula). Correspondence and detached K8 cluster-probe loss still use all patches. Verify all-body masking equals control loss/gradients, and air rows have zero ObjNCE/eigen-loss gradient.

## Part1 — exact training cue at batch0, before any optimization

Both seeds0/1, same freshly initialized head and online eigen prototypes as the corresponding training run, not a fitted KMeans substitute. Replay the initialization sequence (backbone loading, head/objective initialization and fixed monitor) identically. Use the fixed200 training anchors of audit/eagle_diag/feature_plan.json, seed20261031. Actual online fp32 key extraction and model.train dropout; anchor images stand in for a sampled partner population. Generate unaugmented and photometric-augmented partner cues with their respective32-class online probes. Reuse identical images/features/codes between the full and restricted graph comparisons; no updates. Restore RNG for controlled paired graph calculations. Four eigenvectors from current untrained head codes, discard the first; unlike Gate0, A_seg is not frozen normalized keys. Save assignments and a hash seal before training-label scoring.

Gate0 scoring: per-image oracle best single segment (among cue IDs0..31, air excluded), native nearest inverse-crop with outside=air; IoU, precision, recall; contour tolerance2patch widths in native crop geometry. Average slices within patient, then equally across16 patients. Report unaugmented and augmented views separately for both seeds. Re-score the existing frozen K8 reference grids with the identical producer; historical best-single-segment statistic is58.49%, not the cross-image oracle68.42%. No selection from Part1.

## Timing and run order

First complete implementation checks and Part1; then20-batch fresh timing runs, one per arm, seed0, sequentially. They are timing-only, saved separately, never resumed or selected. They use the same actual loss/backbone path, even though m=0 through20; T-B/T-C still compute ObjNCE as the control does. Benchmark initialization and I/O are recorded separately. Time one seed0 batch0 train200 readout as well to include snapshot overhead. Total estimate = sum(two seeds*500/20*measured20-batch training seconds per arm) +42*measured readout seconds + six measured initialization costs. Display total and stop for user approval if>12hours. No adjustment to method for speed.

If within budget, run fresh T-B seed0, T-B seed1, T-A seed0, T-A seed1, T-C seed0, T-C seed1. Each cap500 batches; snapshots at0,50,100,200,250,300,500. Batch0 is before any optimizer update, with matching seed initialization across arms. Save model, optimizer and Python/NumPy/Torch/MPS RNG, config and input hashes. No resume or automatic restart. Save original16-image monitors every50 batches; do not select or stop by their scores. Check process overlap before each initialization/training run and hold a study lock; stop on any other training job, including suspended jobs. Never kill unrelated processes. Stop on nonfinite loss/gradients, missing or changed inputs, failed masking verification, exceptions, fewer than4 body nodes, or projection over12h. Preserve partial artifacts and report.

## Snapshot readouts and label boundary

Copy the bounded-repair producers. K8 on L2-normalized full-head512-D codes for the same200 anchors; KMeans seed0,n_init3,max_iter100,tol1e-4,Lloyd. Same native nearest inverse-crop, outsidebackground; one exhaustive train200 oracle subset mapping, report patient-mean pooled IoU. Same original helper and transposed-coordinate label sampling for intra/random liver-anchor AUC; same200-image normalized code std, image-mean cross-image cosine and K8 usage>=1%. Report separate original16-image online-probe monitors without confusing them with readout K8.

Training process is label-closed. Only separate Part1/snapshot scoring processes read training labels:200 anchors plus the fixed plan's random training partners needed by the inherited cross-image AUC. Record exact indices/patients, header hashes, byte ranges, row hashes and each actual read. Never hash or mmap the full mixed-label container; only explicit verified training rows<1869. Labels do not affect gradients, sample choice, settings or continuation. Part1 masks used only for cue scoring. Validation remains closed irrespective of outcome.

## Fixed decisions and attribution

Advance only if BOTH seeds at BOTH300 and500 have IoU>=68.60% AND random AUC>=that seed/arm's batch0 AUC-0.005. No best-snapshot selection. If none advances, stop; if any advances, report and ask the user, never score validation or extend training automatically.

Report all three attribution comparisons even when unmet:
1. Per arm, correspondence-phase degradation criterion: batch200 IoU is at least0.5 percentage point below its batch0 on both seeds. Describe as degradation during the correspondence-dominated phase (the eigen/detached-probe objectives also exist).
2. ObjNCE-degradation criterion: T-B does not meet the above early-drop criterion, and at a common post-transition snapshot among250/300/500 both T-B seeds drop>=0.5pp relative to batch200 while neither T-A seed drops>=0.5pp over that same interval. List every delta and the earliest such snapshot. If early degradation already occurs or the pattern is mixed, state attribution is not established. This operationalizes “drop begins after200”; no threshold chosen afterward. The matched T-A schedule controls for the correspondence-weight reduction.
3. Cue matters criterion: absolute T-C minus T-B IoU difference>=0.5pp at500 for each seed. Report signs explicitly; opposite signs do not establish a consistent improvement.

## Deliverables and limits

REPORT.md: Part1 table, all42 snapshot rows, trajectories, exact gate/attribution results, label ledger, manifest hashes, timings and UNVERIFIED list. Numerical producers and source locations accompany claims. An untrained online32-class cue is not the same as Gate0's per-image fitted8-class cue. Oracle readouts are optimistic train-only diagnostics, not label-free liver predictions. No full run, additional arm, validation scoring or main-pipeline edit is authorized here.
