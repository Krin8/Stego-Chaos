# Gate EC1 — EiCue-CT cue repair

**Exploratory train200 diagnostic. No training. Validation labels closed. No main-pipeline change.**

**E0–I1 and E2–I1 pass the declared non-regression gate.** Their shared-group liver IoUs are 67.9852% and 68.0202%, versus frozen K8 68.4199%. Neither establishes an improvement over frozen K8; paired 99% intervals include zero. Spectral region boundaries remain EiCue-derived. The strongest observed change is the common B12 identity dictionary: E0–I1 improves the original pilot shared-group result by 2.8803 points without changing any boundary. E2–I1 adds only 0.0350 point over E0–I1. No training was launched.

## All eight declared combinations

Producer: generate.py → cues.npz, groups.npz, stability.json; score.py → scores.json, shared_scores.json, region_scores.json. IoU/precision/recall/boundary numbers use train200 labels only for scoring. Stability uses no labels. Shared-group readout chooses one global oracle subset using all train200 labels; it is not N2 naming or deployable liver identification.


| Arm | Best-region IoU % | Shared-group IoU % | Boundary F1 % | Sign ARI | Augmentation ARI | Pass |
| --- | --- | --- | --- | --- | --- | --- |
| E0_I1 | 59.0234 | 67.9852 | 79.4791 | 1.000000 | 0.802000 | True |
| E0_I2 | 59.0234 | 35.8160 | 79.4791 | 1.000000 | 0.729417 | False |
| E1_I1 | 51.6274 | 66.7370 | 77.8854 | 1.000000 | 0.802153 | False |
| E1_I2 | 51.6274 | 20.4758 | 77.8854 | 1.000000 | 0.745469 | False |
| E2_I1 | 52.7389 | 68.0202 | 79.1450 | 1.000000 | 0.810071 | True |
| E2_I2 | 52.7389 | 21.2716 | 79.1450 | 1.000000 | 0.755979 | False |
| E3_I1 | 40.6932 | 67.4284 | 71.7424 | 1.000000 | 0.745191 | False |
| E3_I2 | 40.6932 | 19.6300 | 71.7424 | 1.000000 | 0.687508 | False |



| Reference | Best-region IoU % | Shared-group IoU % | Boundary F1 % |
| --- | --- | --- | --- |
| Frozen global K8 | 58.4901 | 68.4199 | 81.0852 |
| Original pilot dense + descriptor regrouping | 59.023411 | 65.104920 | 79.4791 |


Best-region metrics refer to the ORIGINAL individual spectral regions before identity grouping, so I1/I2 have identical best-region scores for the same graph. Shared identities may merge regions conceptually; no identity assignment subdivides or relocates any region. Air is excluded as a liver candidate.

## First-check reproduction

First_check.py regenerated all dense pilot partitions and original descriptor-group assignments bit-identically before new cues were computed. It re-aggregated earlier sealed scoring results without opening labels. After all new cues were sealed, score.py independently reproduced both controls from the same 200 authorized training label rows. Full-precision historical values were used; rounded prompt values are not precision targets.


| Control | Best-region IoU % | Shared-group IoU % | Maximum post-seal error (pp) |
| --- | --- | --- | --- |
| frozen_ref | 58.4901 | 68.4199 | 0 |
| pilot_dense | 59.0234 | 65.1049 | 1.11e-14 |


Files: first_check.json, reproduction.npz, scores.json/reproduction, verification.json. The original K8 centre file was online-only; the already-local earlier centre file audit/eagle_diag/train200_final_tokens_centers.npy was used only after its SHA matched the original baseline record exactly. Local Hugging Face cached BiomedCLIP weights matched the configured SHA; nothing was downloaded.

## Exact implementation and approved clarifications

- A_seg uses the pilot’s frozen normalized **768-D B12 final-block OUTPUT tokens**, not attention keys. This corrects the initial task description with the user’s approval. No STEGO/EAGLE head is used.
- E0 exactly preserves the pilot: dense nonnegative cosine plus calibrated radius-one RGB term, eight nontrivial normalized-Laplacian eigenvectors and per-image Euclidean K8.
- E1 restricts that graph to body nodes. E2 replaces only the color term with an HU-equivalent patch-mean RBF, sigma floor 5 HU, radius-two spatial cutoff. E1/E2 use eigengap dimension k in 2..8. E3 fixes k=8. C remains eight regions for every graph; k is eigenfeature width, not number of segments.
- The auto search is bounded at eight to respect the approved padded I2 width, unlike Gate0’s wider auto search. This is recorded before generation in PROTOCOL.md. No k value is selected using labels.
- I1 gives each spectral region one identity from nearest normalized global K8 centre by cosine of its mean frozen B12 descriptor. Global K8 masks never define spectral boundaries. Its identity dictionary is an explicit part of I1, so passing I1 cannot be attributed to spectral features alone.
- I2 orients each eigenvector by its degree-weighted body mean, with a declared largest-absolute-entry fallback if the mean is near zero; zero-pads to eight; fits common Euclidean K8 centres to body patch coordinates of the fixed train200 sample (16 training patients represented). It assigns each region from its mean canonicalized coordinates. It does not fit every slice of train16.
- Complete formulas, body fallback, tie rules and noise recipe are in PROTOCOL.md; code is graphs.py and generate.py, copied pilot/Gate0 sources are retained. Source/input hashes are in the manifests.

## Eigengap and graph diagnostics


| Graph | k: number of slices | Min nodes | Max nodes | Empty-body fallbacks | Sign fallback axes |
| --- | --- | --- | --- | --- | --- |
| E0 | {8: 200} | 784 | 784 | 0 | 0 |
| E1 | {2: 154, 3: 38, 4: 6, 5: 2} | 300 | 464 | 0 | 0 |
| E2 | {2: 151, 3: 44, 4: 4, 5: 1} | 300 | 464 | 0 | 0 |
| E3 | {8: 200} | 300 | 464 | 0 | 0 |


All original/perturbed per-image eigenvalues, retained-node counts, k values, sigma and fallbacks: spectra.json. For E1/E2, k maximizes lambda[k+1]−lambda[k] over 2..8, first maximum on a tie.

E2 original-image HU sigma: min 16.248581, median 29.743149, max 43.294064 HU-equivalent. These are computed from windowed cached image patch means, not recovered unclipped native HU. Producer: graphs.py; data: spectra.json.

## Stability and scope

No labels are used here. The historical 24 tests (eight saved V0 embeddings, three single-axis flips, per-image K32) all reproduce ARI=1. EC1 uses the same eight image rows and three axes, with its own K8 spectral regions and fixed identity dictionary. For adaptive k=2, the third padded zero axis does not change the embedding; those tests are explicitly flagged in stability.json. Shared centres are not refitted after sign flips or augmentation.


| Arm | Mean sign ARI | Min sign ARI | Padded-axis no-op tests /24 | Mean region augmentation ARI | Mean identity augmentation ARI | E0 identity reference |
| --- | --- | --- | --- | --- | --- | --- |
| E0_I1 | 1.000000 | 1.000000 | 0 | 0.800702 | 0.802000 | 0.802000 |
| E0_I2 | 1.000000 | 1.000000 | 0 | 0.800702 | 0.729417 | 0.729417 |
| E1_I1 | 1.000000 | 1.000000 | 7 | 0.756637 | 0.802153 | 0.802000 |
| E1_I2 | 1.000000 | 1.000000 | 7 | 0.756637 | 0.745469 | 0.729417 |
| E2_I1 | 1.000000 | 1.000000 | 7 | 0.763932 | 0.810071 | 0.802000 |
| E2_I2 | 1.000000 | 1.000000 | 7 | 0.763932 | 0.755979 | 0.729417 |
| E3_I1 | 1.000000 | 1.000000 | 0 | 0.743793 | 0.745191 | 0.802000 |
| E3_I2 | 1.000000 | 1.000000 | 0 | 0.743793 | 0.687508 | 0.729417 |


Augmentation was one fixed random ±10-HU window shift plus independent grayscale Gaussian noise SD=4 HU-equivalent (1% of the 400-HU window) on each existing 448 crop, seed20261106. Values are clipped to [0,1], replicated, normalized once, then passed through the actual frozen src2 backbone. This starts from the already-windowed cached image; information clipped by the original window cannot be recovered. Crop geometry stays fixed; body masks and graph regions are recomputed. Original/perturbed ARI for restricted graphs uses common body nodes; body agreement and zero-common-body count are in stability.json. These choices are fixed in the protocol, not selected after scoring.

Perfect sign ARI demonstrates robustness to these sign changes, not to eigenbasis rotations or a meaningful shared anatomical coordinate system. I2’s poor organ scores despite sign ARI=1 show that this particular canonicalization/shared-centre scheme is insufficient. The exact contribution of eigenspace rotation, scale and cross-image spectral ordering remains UNVERIFIED.

## Paired train-patient comparison with frozen global K8

Single-global-subset oracle protocol matches the historical 68.42 reference: maximize pooled IoU over all 200 slices, then pool by patient and average 16 patients equally. The same scoring labels determine the subset and measure its quality: optimistic diagnostic, not generalization. CI: paired patient bootstrap 99%,10000 resamples,seed20261106; the chosen subset is held fixed in resampling.


| Arm | Global liver subset | Delta IoU pp | 99% CI pp | Patients improved /16 | Best-region precision % | Best-region recall % |
| --- | --- | --- | --- | --- | --- | --- |
| E0_I1 | [2] | -0.4346 | [-2.7189, 1.8939] | 8 | 70.8638 | 79.8228 |
| E0_I2 | [1] | -32.6039 | [-43.6080, -21.5467] | 0 | 70.8638 | 79.8228 |
| E1_I1 | [2] | -1.6828 | [-4.0838, 0.5028] | 6 | 76.6654 | 65.4259 |
| E1_I2 | [1, 4, 5, 7] | -47.9441 | [-53.3997, -41.8836] | 0 | 76.6654 | 65.4259 |
| E2_I1 | [2] | -0.3996 | [-1.8664, 1.2060] | 5 | 79.7361 | 64.8414 |
| E2_I2 | [1, 5, 6, 7] | -47.1482 | [-51.3571, -42.6553] | 0 | 79.7361 | 64.8414 |
| E3_I1 | [2] | -0.9914 | [-2.5760, 0.6672] | 6 | 84.5979 | 51.6902 |
| E3_I2 | [0, 3, 5, 7] | -48.7898 | [-51.4043, -45.6384] | 0 | 84.5979 | 51.6902 |


Boundary F1: best-IoU ORIGINAL region, native frame, Euclidean tolerance 2*crop_side/28 pixels, identical to Gate0’s two-patch convention; average slices within patient, then patients. Region/slice details: region_scores.json. Shared-group confusion matrices, subset and patient pooled counts: shared_scores.json.

### Shared-group patient-pooled IoU (%)


| Patient | Frozen K8 | E0_I1 | E0_I2 | E1_I1 | E1_I2 | E2_I1 | E2_I2 | E3_I1 | E3_I2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 73.3627 | 75.5896 | 30.5238 | 64.9058 | 28.9672 | 68.4741 | 23.5933 | 71.3237 | 23.8614 |
| 10 | 71.3346 | 72.4338 | 62.7224 | 71.4092 | 33.4076 | 72.2353 | 27.0057 | 74.1200 | 33.6079 |
| 14 | 64.1107 | 60.3955 | 39.1221 | 64.8794 | 11.3566 | 65.6813 | 24.1649 | 60.1131 | 13.5192 |
| 16 | 68.5608 | 62.3798 | 28.2258 | 60.4426 | 31.8311 | 64.5044 | 22.6734 | 70.7521 | 21.1054 |
| 18 | 63.0744 | 69.9241 | 37.3925 | 67.3014 | 37.0626 | 68.5090 | 24.9734 | 60.9082 | 22.2170 |
| 19 | 66.5747 | 61.9325 | 60.6655 | 65.0936 | 17.0318 | 66.2632 | 29.3362 | 64.1520 | 18.9319 |
| 2 | 70.6861 | 73.5244 | 10.7489 | 70.0052 | 20.0608 | 70.4120 | 12.9377 | 71.5299 | 20.7013 |
| 21 | 74.0291 | 75.6079 | 58.6086 | 75.3173 | 30.3328 | 73.0737 | 26.7383 | 71.2674 | 25.9738 |
| 22 | 71.5253 | 71.2333 | 31.5330 | 65.7421 | 26.1365 | 70.3676 | 18.9133 | 71.0852 | 21.8496 |
| 23 | 69.0738 | 66.2127 | 64.4600 | 67.9847 | 7.7082 | 67.6671 | 13.3213 | 70.7564 | 14.8239 |
| 24 | 69.9689 | 65.7726 | 46.1964 | 67.3896 | 13.0391 | 69.0866 | 21.4146 | 67.4241 | 16.4764 |
| 25 | 65.4413 | 69.6278 | 12.6376 | 68.4137 | 9.2918 | 67.0539 | 27.6904 | 61.3210 | 19.5951 |
| 26 | 72.4556 | 71.4305 | 24.1241 | 71.0237 | 27.4752 | 72.2615 | 17.6345 | 69.5109 | 19.2388 |
| 27 | 67.6911 | 68.8905 | 34.6875 | 68.7219 | 11.7423 | 68.2492 | 18.9447 | 70.3730 | 14.0673 |
| 28 | 58.4533 | 59.2149 | 20.4656 | 53.9948 | 13.0463 | 58.3901 | 19.0219 | 60.4911 | 12.1832 |
| 29 | 68.3752 | 63.5939 | 10.9415 | 65.1676 | 9.1224 | 66.0946 | 11.9825 | 63.7269 | 15.9278 |


### Paired patient deltas vs frozen K8 (IoU points)


| Patient | E0_I1 | E0_I2 | E1_I1 | E1_I2 | E2_I1 | E2_I2 | E3_I1 | E3_I2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 2.2269 | -42.8389 | -8.4569 | -44.3954 | -4.8885 | -49.7694 | -2.0390 | -49.5013 |
| 10 | 1.0992 | -8.6122 | 0.0746 | -37.9270 | 0.9007 | -44.3289 | 2.7853 | -37.7267 |
| 14 | -3.7152 | -24.9886 | 0.7687 | -52.7541 | 1.5706 | -39.9458 | -3.9976 | -50.5915 |
| 16 | -6.1811 | -40.3350 | -8.1183 | -36.7298 | -4.0564 | -45.8875 | 2.1913 | -47.4554 |
| 18 | 6.8497 | -25.6818 | 4.2271 | -26.0118 | 5.4346 | -38.1010 | -2.1662 | -40.8574 |
| 19 | -4.6422 | -5.9092 | -1.4812 | -49.5429 | -0.3115 | -37.2386 | -2.4227 | -47.6428 |
| 2 | 2.8383 | -59.9372 | -0.6808 | -50.6253 | -0.2741 | -57.7484 | 0.8439 | -49.9847 |
| 21 | 1.5788 | -15.4205 | 1.2881 | -43.6963 | -0.9554 | -47.2909 | -2.7617 | -48.0553 |
| 22 | -0.2920 | -39.9923 | -5.7832 | -45.3888 | -1.1577 | -52.6120 | -0.4401 | -49.6757 |
| 23 | -2.8611 | -4.6138 | -1.0891 | -61.3656 | -1.4067 | -55.7525 | 1.6826 | -54.2499 |
| 24 | -4.1963 | -23.7726 | -2.5794 | -56.9298 | -0.8824 | -48.5543 | -2.5448 | -53.4925 |
| 25 | 4.1865 | -52.8036 | 2.9724 | -56.1495 | 1.6126 | -37.7509 | -4.1202 | -45.8462 |
| 26 | -1.0250 | -48.3315 | -1.4318 | -44.9804 | -0.1941 | -54.8210 | -2.9447 | -53.2168 |
| 27 | 1.1993 | -33.0036 | 1.0308 | -55.9488 | 0.5580 | -48.7464 | 2.6819 | -53.6238 |
| 28 | 0.7616 | -37.9877 | -4.4585 | -45.4070 | -0.0632 | -39.4314 | 2.0378 | -46.2701 |
| 29 | -4.7813 | -57.4337 | -3.2075 | -59.2528 | -2.2805 | -56.3927 | -4.6483 | -52.4474 |


## Declared decision


| Arm | IoU >=67.42 | Sign ARI >=0.99 | Augmentation >= matched E0 | Advances to a future training gate |
| --- | --- | --- | --- | --- |
| E0_I1 | True | True | True | True |
| E0_I2 | False | True | True | False |
| E1_I1 | False | True | True | False |
| E1_I2 | False | True | True | False |
| E2_I1 | True | True | True | True |
| E2_I2 | False | True | True | False |
| E3_I1 | True | True | False | False |
| E3_I2 | False | True | False | False |


E0’s augmentation test compares against itself by definition; it is a non-regression control. E3–I1 narrowly clears the IoU threshold but fails augmentation stability. All I2 variants fail IoU. E1–I1 fails IoU. E0–I1 and E2–I1 qualify for a future gate; no training is authorized or run here.

If a single minimal candidate is needed for the NEXT separately declared gate, E0–I1 is the simplest qualifying path: keep the already reproduced pilot graph and fix cross-image region identity. E2–I1 also qualifies and has higher augmentation ARI, but its shared IoU improvement over E0–I1 is only 0.0350 point and its best-region IoU is lower. This is a train-only development recommendation, not proof of superiority or a production change. EiCue is retained; K8 supplies an identity dictionary only in I1.

The EAGLE paper’s Table5 is described in the task as showing cue improvement during training. EC1 only checks non-regression of frozen cues; it cannot prove subsequent object-centric training will work. No external/paper access was made in this offline task.

## Label-use ledger, reproducibility and corrections

Protocol SHA-256: `5d1d582fe4ab7a2263aad517834e8d7897277e323a8bbe522d9c9fd62e094c56`. Stage A seal SHA-256: `10fd8ee9e09863f19f26d46d03d041552b4ad1be233282a881202d7c41a91e6a`. Stage A seal time: `2026-11-06T14:16:42.861415+00:00`. First new label-container access phase began: `2026-11-06T14:17:08.987868+00:00`. Training labels: exactly 200 authorized rows, 16 patients; validation rows: 0.

Labels were not used for graphs, body masks, sigma, eigengaps, dictionaries, regions or stability. Only the mixed array header and explicit authorized training byte ranges were opened by the existing TrainTargets helper; no full mixed-label hash or validation row read. Every row’s index, patient, byte offset, byte count and SHA is in train_label_ledger.json. All 200 hashes equal the earlier pilot ledger. First-check historical score reuse is disclosed separately from new label access.

No changes outside audit/eicue_ec1/. The first generation attempt stopped on a non-contiguous NumPy view passed to hashlib. Only diagnostic serialization was corrected to C-order bytes; failed script/log retained, Stage A restarted before seal/labels. No parameter changed. See IMPLEMENTATION_NOTES.md. The constructor’s “no pretrained weights” warning precedes the explicit strict local checkpoint load in src2/backbone.py; loaded weight SHA was verified.

Input hashes: first_check_reads.json, generation_summary.json, input_rows.json, score_reads.json and final_manifest.json. Row hashes identify precisely the cached features/images consumed. The output manifest hash is in final_manifest.sha256 (sidecar avoids circular hashing). Producer commands: commands.txt.

## UNVERIFIED

- No head training, deployment N2 score, validation score, external generalization or efficacy of learned cue improvement was measured.
- All oracle subsets/best-region readouts use these same training labels; they are optimistic. Patients already informed earlier choices.
- I2 fits the fixed 200-image/16-patient sample, not all 1869 training slices; full-population shared fitting remains untested.
- Sign fixing cannot resolve arbitrary rotations in repeated/near-degenerate eigenspaces or ensure eigenvectors mean the same anatomy in different images. Such rotations were not tested.
- Augmentation is one fixed realization per slice on windowed cached crops, not raw-HU re-windowing with recovered clipped intensities; other noise/phase/geometric robustness is untested.
- ARI on common body nodes omits changed body-membership nodes; body agreement is reported separately. Adaptive padded-axis flip tests are no-ops when the axis does not exist.
- No broad parameter search or independent seed replication was performed. The two passing I1 CIs include zero versus frozen K8; passing means non-regression under the declared gate, not beating the reference.
