# Round 12 prototype-family amendment and fresh-run declaration

Timestamp UTC: 2026-11-03T22:38:31.996071+00:00

This records the user's approval: **Refit teachers within each fold.** The earlier Round 12 was already scored. Its artifacts remain read-only. Both Stage A and Stage B will be rerun in this directory; no earlier scores are substituted for new measurements. This amendment is written before new inference or scoring. Prior preparation read source and existing reports only; no new labels were opened.

Parent DECLARED.md SHA256: 750a2d55801c5d0e389a8bd422c0e3d494380df5f86a470676390c904ad271e6.
Parent DECLARED_AMENDMENT.md SHA256: ecd167884f10023c53bf93b97c87359886026c878ac7901a44e0ec76b898be47.
Both parent declarations remain binding except for the explicitly added P family below. No training, installs, downloads, external data, edits to prior artifacts or state-changing git commands.

## Fit scope and declared comparisons

Add P-B12 and P-V12, CT native 448-input pipeline, all 20 patients, the exact existing five folds (seed 20261015) reproduced below. Within each outer fold refit K8 and N1/N2/N3 teacher naming using ONLY the 16 training-fold patients; no held-out images, teacher masks or labels contribute to fitting, naming, prototype construction or threshold selection. The prior K-means comparison arms retain their already declared all-20 transductive fitting; dense arms have no fit. Report this scope difference explicitly, rather than claiming identical fitting protocols.

Use each source's sealed fitting procedure: K=8, seed 0, n_init=3, max_iter=100, tol=1e-4, Lloyd; B12 fitting and temperature samples include all fit patches, V12 includes body patches as in Round 7. Final tokens are uncentered, normalized, 28x28 at 448. No cross-fold pooling of fits. Temperature is the fold/source K8 distance-gap median divided by log(4), floor 1e-6, computed on that fit's eligible tokens. It is retained for the prototype softmax, as E1 retains its teacher K8 temperature; do not recalibrate it on held-out images or prototype distances.

N1 and N2 are the existing CT naming rules, with only fit-set images eligible for their statistics and N1 exemplar selection. N1 uses the 200 closest body patches per cluster, 112-native-pixel crops, the original 15 prompts and per-prompt across-cluster z scores. N2 uses largest eligible cluster: x<0.5, y<0.6, mean HU in [40,180]; N3 requires agreement. Existing deterministic tie handling is retained. No label-assisted naming is permitted.

## Teacher and medoid prototype readout

Teacher masks are the fold-local K8+N3 soft probability followed by the sealed inverse crop and F1 chain at threshold 0.30. This threshold was selected using train16 labels historically: it is a label-assisted development choice, not a label-free constant. Only training-fold teacher masks are constructed for prototypes.

Reuse the E1 E0 recipe through read-only source copies: normalize the 768-dimensional frozen tokens, use E1's nearest 448 crop-to-patch conversion and >=128/256 pixel vote (50%) for liver; classes 0..7 are the remaining hard K8 IDs inside the existing image-only body mask, class 8 is teacher liver, class 9 is air and excluded. Preserve the E1 body rule (windowed intensity >0.05, largest 8-connected component, hole fill, patch majority). This cue body rule is distinct from the naming geometry eligibility.

For each present class in each training image, choose the actual token minimizing the sum of Euclidean distances to that class's tokens, float64 distance arithmetic and raster-first tie. Average the per-image medoids equally over images containing the class, normalize the mean, retain float32 prototypes. Absent classes are omitted. Scores are float64 negative squared Euclidean distances divided by the saved fold/source teacher temperature, softmax, then float32. Liver probability is the class-8 probability. This is frozen B12 or V12 readout, no trained head.

If N3 abstains, or teacher liver class 8 is absent, predict empty masks for that fold at all thresholds; do not substitute another organ/cluster. Report both causes separately, with fit/patient/slice denominators. Empty outputs from an accepted fit are not naming abstentions.

Use the unchanged native inverse crop, guided filter radius 8 / eps 0.01, threshold, largest 2D component, hole filling and disk-3 closing. Predict all thresholds {0.50,0.40,0.30,0.25,0.20,0.15} on both training and held-out patients with each fold's prototypes. Seal all predictions for all old and new arms before any Stage B label open. No nearest-neighbour hard prediction substitutes for the requested soft readout.

## Scoring and restrictions

Stage A reads no masks or labels; audit file opens and hash inputs, scripts, outputs and the final combined prediction seal. Stage B verifies that seal before loading labels. For each outer fold select P threshold ONLY by patient-mean pooled liver IoU on its training-fold patients, with the parent tie-break. Apply it unchanged to held-out patients. Report unconditional native per-patient pooled IoU/Dice, sample SD, fold-selected thresholds and edge flags. No extending the grid. Report P minus the corresponding freshly rerun K-means N3 arm with paired patient-level bootstrap 99% CIs, 10000 resamples, seed 20261015. State explicitly if no CI lower bound exceeds zero. No new P adoption rule is inferred.

The old Part B/C grids, outer folds, tie-breaks, bootstrap gate, stability veto and freeze rules remain unchanged. CT frozen V3.1 threshold 0.40 was the low edge of Round 9's {0.4,0.5,0.6}; Round 12 is its first bracketed grid test. Every selected grid edge is flagged. All outcomes are exploratory: all these patients informed previous choices. Wording: label-free inference with label-assisted development choices. External data remain locked.

Fresh input availability must pass before inference: report missing/online-only files and stop if any remain. No automatic hydration or data downloads in this run. Historical closure documents may be referenced read-only with fresh hashes; their old experimental scores do not replace rerun Stage B scores.

## Exact CT folds

- Fold 1: fit = 1, 2, 5, 6, 8, 10, 14, 18, 19, 22, 23, 26, 27, 28, 29, 30; held-out = 16, 21, 24, 25.
- Fold 2: fit = 2, 5, 6, 8, 10, 14, 16, 18, 19, 21, 24, 25, 27, 28, 29, 30; held-out = 1, 22, 23, 26.
- Fold 3: fit = 1, 2, 5, 6, 10, 14, 16, 18, 19, 21, 22, 23, 24, 25, 26, 28; held-out = 8, 27, 29, 30.
- Fold 4: fit = 1, 2, 5, 6, 8, 14, 16, 21, 22, 23, 24, 25, 26, 27, 29, 30; held-out = 10, 18, 19, 28.
- Fold 5: fit = 1, 8, 10, 16, 18, 19, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30; held-out = 2, 5, 6, 14.
