# Round8 — frozen V3 robustness on development data

All results exploratory. All patients informed earlier choices. No training, tuning, candidate selection or external evaluation. V3-base remains the frozen M1-V12 candidate; V3-shift is reported separately.

**Protocol deviation:** an orchestrator preparation command read the first75lines of prior phase0_label_records.json before the shared StageA seal; this includes mask paths and label-derived organ pixel counts. No raw masks were opened then and no parameters changed. Image-only prediction subprocesses blocked label reads, but that does NOT restore a globally label-blind preparation claim. See DEVIATIONS.md and ORCHESTRATOR_LABEL_ACCESS.json.

## A. Frozen contract

FROZEN_V3.md lists CT/T1/T2 preprocessing, verbatim M1 prompts, exact V12 norm/projection, CLIP scale and F1/side rules. CT body crop; T1 original body crop; T2 repaired-mask normalization and full frame to avoid prior crop omission. Hashes: declaration `817a0225d0457f5e99aed629920bf72148f90a517b45fe8bfa0b1953eaa721e9`; frozen contract `632a4294a4bb1b7dc2a21d49e178b090de23d22b6f9dbf333ec669e6c773f7c2`. 448input=28×28; CT224diagnostic=14×14. No KMeans/head/naming in either dense candidate.

User clarification: AMENDMENT_ORGAN_ONLY.md supersedes the initial bare-15 interpretation. The bare-15 predictions remain preserved and unscored; organ-only uses three existing M1 prompts. The CT comparator remains train-16. No Round8 segmentation scores had been seen when the user clarified.

CT replay: the first224 run stopped on a one-pixel seed0 F1 mismatch with Round7. Validation reference predictions are reused from the verified seal; no threshold changed. The cause of that single-pixel numerical difference is not isolated. Completed224 predictions were preserved; CT recovery generated448 and recorded reuse. The failed224 process did not flush its read ledger, so its file-access history is incomplete even though its label-blocking guard was active.

## B. MRI sensitivity — native F1, all20patients

Each sensitivity arm changes one factor: P1/P2/P3 are three complete prompt paraphrases; organ-only restricts the existing M1 wording to liver, spleen and kidney; scale multipliers are 0.5 and 2; thresholds are 0.4 and 0.6. V3-shift is also reported. Paired 99% CIs compare each arm with V3-base using 10,000 patient resamples and seed 20261014. Values are percentages, mean ± sample SD. Intervals including zero are labelled not distinguishable. No multiplicity correction. Produced by mri_stage_a.py and stage_b.py; numeric source: RESULTS.json.

| Sequence | Organ | Arm | IoU% ± SD | Dice% ± SD | ΔIoU vsbase[99%CI],pp | ΔDice vsbase[99%CI],pp |
|---|---|---|---|---|---|---|
| T1DUAL | left_kidney | P1 | 32.98 ± 14.05 | 48.05 ± 15.57 | +7.76 [+3.59, +11.66]; distinguishable | +10.96 [+5.23, +16.56]; distinguishable |
| T1DUAL | left_kidney | P2 | 27.99 ± 18.20 | 40.95 ± 20.84 | +2.78 [-0.06, +5.49]; not distinguishable | +3.86 [+0.35, +7.14]; distinguishable |
| T1DUAL | left_kidney | P3 | 32.45 ± 16.88 | 46.73 ± 18.89 | +7.24 [+4.21, +10.22]; distinguishable | +9.64 [+5.51, +13.99]; distinguishable |
| T1DUAL | left_kidney | V3-base | 25.21 ± 18.44 | 37.09 ± 22.94 | reference | reference |
| T1DUAL | left_kidney | V3-shift | 26.03 ± 19.52 | 37.87 ± 23.69 | +0.82 [-1.41, +3.00]; not distinguishable | +0.78 [-2.05, +3.53]; not distinguishable |
| T1DUAL | left_kidney | organ-only | 3.65 ± 1.48 | 7.00 ± 2.76 | -21.56 [-31.82, -12.04]; distinguishable | -30.08 [-42.48, -18.17]; distinguishable |
| T1DUAL | left_kidney | scale0.5 | 11.61 ± 12.18 | 18.88 ± 18.59 | -13.60 [-18.70, -8.97]; distinguishable | -18.21 [-23.45, -13.17]; distinguishable |
| T1DUAL | left_kidney | scale2 | 21.08 ± 14.77 | 32.49 ± 20.17 | -4.13 [-7.45, -1.41]; distinguishable | -4.59 [-8.01, -1.59]; distinguishable |
| T1DUAL | left_kidney | threshold0.4 | 27.41 ± 15.99 | 40.71 ± 19.56 | +2.20 [-0.75, +4.68]; not distinguishable | +3.62 [-0.10, +6.81]; not distinguishable |
| T1DUAL | left_kidney | threshold0.6 | 17.82 ± 16.34 | 27.30 ± 22.47 | -7.39 [-10.26, -4.88]; distinguishable | -9.78 [-13.18, -6.77]; distinguishable |
| T1DUAL | liver | P1 | 57.68 ± 12.29 | 72.39 ± 10.52 | +5.78 [+3.67, +8.19]; distinguishable | +5.14 [+2.93, +8.10]; distinguishable |
| T1DUAL | liver | P2 | 57.49 ± 11.61 | 72.32 ± 9.85 | +5.58 [+3.42, +7.95]; distinguishable | +5.07 [+2.74, +7.94]; distinguishable |
| T1DUAL | liver | P3 | 57.43 ± 13.48 | 72.01 ± 11.67 | +5.52 [+3.08, +8.03]; distinguishable | +4.76 [+2.30, +7.84]; distinguishable |
| T1DUAL | liver | V3-base | 51.90 ± 13.58 | 67.25 ± 12.84 | reference | reference |
| T1DUAL | liver | V3-shift | 52.42 ± 14.11 | 67.61 ± 13.35 | +0.51 [-0.28, +1.36]; not distinguishable | +0.36 [-0.39, +1.12]; not distinguishable |
| T1DUAL | liver | organ-only | 36.11 ± 9.65 | 52.36 ± 10.44 | -15.79 [-22.89, -6.78]; distinguishable | -14.89 [-21.66, -5.66]; distinguishable |
| T1DUAL | liver | scale0.5 | 41.33 ± 14.04 | 57.05 ± 15.28 | -10.58 [-12.22, -8.98]; distinguishable | -10.20 [-12.52, -8.26]; distinguishable |
| T1DUAL | liver | scale2 | 53.76 ± 12.90 | 68.99 ± 11.79 | +1.86 [+1.10, +2.87]; distinguishable | +1.74 [+0.93, +2.91]; distinguishable |
| T1DUAL | liver | threshold0.4 | 57.31 ± 13.70 | 71.87 ± 12.05 | +5.41 [+3.64, +6.85]; distinguishable | +4.62 [+2.83, +6.40]; distinguishable |
| T1DUAL | liver | threshold0.6 | 44.78 ± 13.13 | 60.69 ± 13.64 | -7.12 [-8.20, -5.99]; distinguishable | -6.56 [-7.80, -5.47]; distinguishable |
| T1DUAL | right_kidney | P1 | 28.80 ± 17.48 | 41.99 ± 21.40 | +16.69 [+10.19, +23.44]; distinguishable | +23.24 [+14.86, +31.45]; distinguishable |
| T1DUAL | right_kidney | P2 | 18.85 ± 17.63 | 28.40 ± 23.80 | +6.74 [+2.08, +11.86]; distinguishable | +9.65 [+3.66, +16.24]; distinguishable |
| T1DUAL | right_kidney | P3 | 27.16 ± 18.71 | 39.41 ± 23.96 | +15.05 [+8.95, +21.31]; distinguishable | +20.66 [+12.40, +28.77]; distinguishable |
| T1DUAL | right_kidney | V3-base | 12.11 ± 15.44 | 18.75 ± 22.01 | reference | reference |
| T1DUAL | right_kidney | V3-shift | 13.87 ± 17.34 | 20.93 ± 23.83 | +1.75 [+0.01, +4.52]; distinguishable | +2.18 [-0.12, +5.39]; not distinguishable |
| T1DUAL | right_kidney | organ-only | 0.21 ± 0.26 | 0.41 ± 0.52 | -11.91 [-21.00, -4.30]; distinguishable | -18.34 [-31.04, -7.15]; distinguishable |
| T1DUAL | right_kidney | scale0.5 | 10.71 ± 13.02 | 17.19 ± 19.29 | -1.41 [-5.11, +1.53]; not distinguishable | -1.56 [-6.24, +2.25]; not distinguishable |
| T1DUAL | right_kidney | scale2 | 0.69 ± 1.29 | 1.33 ± 2.48 | -11.43 [-19.99, -4.31]; distinguishable | -17.42 [-29.11, -7.12]; distinguishable |
| T1DUAL | right_kidney | threshold0.4 | 3.56 ± 6.09 | 6.31 ± 10.26 | -8.55 [-14.33, -3.40]; distinguishable | -12.44 [-20.22, -5.27]; distinguishable |
| T1DUAL | right_kidney | threshold0.6 | 14.91 ± 16.41 | 22.81 ± 23.18 | +2.79 [+0.32, +5.59]; distinguishable | +4.06 [+0.91, +7.49]; distinguishable |
| T1DUAL | spleen | P1 | 24.80 ± 14.49 | 37.57 ± 19.81 | +5.90 [+3.38, +8.89]; distinguishable | +7.93 [+4.68, +11.78]; distinguishable |
| T1DUAL | spleen | P2 | 24.24 ± 12.76 | 37.42 ± 16.49 | +5.34 [+1.26, +9.43]; distinguishable | +7.78 [+2.27, +13.39]; distinguishable |
| T1DUAL | spleen | P3 | 18.59 ± 13.12 | 29.37 ± 18.88 | -0.32 [-3.57, +2.30]; not distinguishable | -0.27 [-4.51, +3.07]; not distinguishable |
| T1DUAL | spleen | V3-base | 18.90 ± 13.70 | 29.64 ± 19.75 | reference | reference |
| T1DUAL | spleen | V3-shift | 18.55 ± 13.30 | 29.24 ± 19.40 | -0.35 [-1.61, +1.00]; not distinguishable | -0.41 [-1.95, +1.40]; not distinguishable |
| T1DUAL | spleen | organ-only | 5.06 ± 2.71 | 9.52 ± 4.65 | -13.84 [-20.88, -6.85]; distinguishable | -20.12 [-30.06, -9.78]; distinguishable |
| T1DUAL | spleen | scale0.5 | 8.31 ± 8.04 | 14.39 ± 13.59 | -10.59 [-14.92, -6.44]; distinguishable | -15.25 [-20.84, -9.63]; distinguishable |
| T1DUAL | spleen | scale2 | 20.62 ± 14.14 | 31.97 ± 19.97 | +1.72 [+0.73, +3.18]; distinguishable | +2.33 [+1.02, +4.39]; distinguishable |
| T1DUAL | spleen | threshold0.4 | 23.33 ± 15.78 | 35.26 ± 21.23 | +4.42 [+2.55, +6.63]; distinguishable | +5.62 [+3.41, +8.40]; distinguishable |
| T1DUAL | spleen | threshold0.6 | 13.08 ± 10.41 | 21.69 ± 16.41 | -5.83 [-8.26, -3.48]; distinguishable | -7.95 [-10.94, -5.02]; distinguishable |
| T2SPIR | left_kidney | P1 | 14.53 ± 13.15 | 23.38 ± 18.39 | +8.14 [+3.77, +13.35]; distinguishable | +12.91 [+6.66, +19.83]; distinguishable |
| T2SPIR | left_kidney | P2 | 24.63 ± 14.76 | 37.45 ± 18.52 | +18.24 [+11.81, +25.04]; distinguishable | +26.98 [+18.30, +35.69]; distinguishable |
| T2SPIR | left_kidney | P3 | 22.43 ± 14.52 | 34.55 ± 18.65 | +16.04 [+9.64, +23.19]; distinguishable | +24.08 [+15.27, +33.28]; distinguishable |
| T2SPIR | left_kidney | V3-base | 6.39 ± 10.65 | 10.47 ± 16.21 | reference | reference |
| T2SPIR | left_kidney | V3-shift | 7.99 ± 11.96 | 12.94 ± 17.71 | +1.60 [+0.24, +3.50]; distinguishable | +2.47 [+0.46, +4.94]; distinguishable |
| T2SPIR | left_kidney | organ-only | 0.60 ± 0.65 | 1.19 ± 1.28 | -5.78 [-12.37, -0.76]; distinguishable | -9.28 [-19.34, -1.41]; distinguishable |
| T2SPIR | left_kidney | scale0.5 | 19.02 ± 17.76 | 28.74 ± 22.93 | +12.63 [+7.05, +19.24]; distinguishable | +18.27 [+10.89, +27.00]; distinguishable |
| T2SPIR | left_kidney | scale2 | 0.98 ± 3.59 | 1.73 ± 6.23 | -5.41 [-10.34, -1.42]; distinguishable | -8.74 [-16.20, -2.60]; distinguishable |
| T2SPIR | left_kidney | threshold0.4 | 1.90 ± 5.81 | 3.22 ± 9.45 | -4.49 [-8.39, -1.33]; distinguishable | -7.25 [-13.19, -2.47]; distinguishable |
| T2SPIR | left_kidney | threshold0.6 | 12.10 ± 15.32 | 18.84 ± 21.23 | +5.71 [+2.52, +9.57]; distinguishable | +8.37 [+4.05, +13.69]; distinguishable |
| T2SPIR | liver | P1 | 61.58 ± 11.12 | 75.54 ± 10.60 | -1.42 [-3.49, +1.14]; not distinguishable | -0.57 [-2.56, +2.50]; not distinguishable |
| T2SPIR | liver | P2 | 63.36 ± 12.45 | 76.71 ± 12.00 | +0.35 [-0.91, +1.94]; not distinguishable | +0.60 [-0.65, +2.69]; not distinguishable |
| T2SPIR | liver | P3 | 60.78 ± 12.11 | 74.75 ± 12.07 | -2.23 [-4.37, +0.10]; not distinguishable | -1.35 [-3.22, +0.88]; not distinguishable |
| T2SPIR | liver | V3-base | 63.01 ± 14.19 | 76.10 ± 14.69 | reference | reference |
| T2SPIR | liver | V3-shift | 64.40 ± 14.36 | 77.15 ± 14.53 | +1.39 [+0.86, +1.97]; distinguishable | +1.05 [+0.65, +1.46]; distinguishable |
| T2SPIR | liver | organ-only | 43.62 ± 5.78 | 60.52 ± 5.81 | -19.39 [-24.19, -12.39]; distinguishable | -15.58 [-20.22, -8.16]; distinguishable |
| T2SPIR | liver | scale0.5 | 59.94 ± 16.71 | 73.21 ± 17.82 | -3.07 [-6.19, -0.32]; distinguishable | -2.89 [-5.66, -0.38]; distinguishable |
| T2SPIR | liver | scale2 | 61.96 ± 13.17 | 75.47 ± 13.64 | -1.04 [-1.97, +0.01]; not distinguishable | -0.63 [-1.41, +0.29]; not distinguishable |
| T2SPIR | liver | threshold0.4 | 63.08 ± 12.47 | 76.47 ± 12.40 | +0.07 [-1.86, +2.28]; not distinguishable | +0.36 [-1.34, +2.41]; not distinguishable |
| T2SPIR | liver | threshold0.6 | 60.04 ± 15.10 | 73.62 ± 15.96 | -2.97 [-4.99, -1.16]; distinguishable | -2.49 [-4.14, -0.97]; distinguishable |
| T2SPIR | right_kidney | P1 | 3.84 ± 6.72 | 6.73 ± 10.93 | +2.95 [+0.65, +6.29]; distinguishable | +5.04 [+1.26, +10.29]; distinguishable |
| T2SPIR | right_kidney | P2 | 9.89 ± 10.21 | 16.60 ± 15.90 | +9.00 [+4.02, +14.71]; distinguishable | +14.91 [+7.02, +23.54]; distinguishable |
| T2SPIR | right_kidney | P3 | 20.60 ± 18.74 | 30.78 ± 23.12 | +19.71 [+10.68, +30.11]; distinguishable | +29.09 [+17.71, +40.95]; distinguishable |
| T2SPIR | right_kidney | V3-base | 0.89 ± 1.98 | 1.69 ± 3.76 | reference | reference |
| T2SPIR | right_kidney | V3-shift | 1.28 ± 2.82 | 2.39 ± 5.23 | +0.39 [-0.09, +1.09]; not distinguishable | +0.70 [-0.17, +1.95]; not distinguishable |
| T2SPIR | right_kidney | organ-only | 0.50 ± 0.23 | 0.99 ± 0.45 | -0.39 [-1.56, +0.42]; not distinguishable | -0.70 [-2.91, +0.83]; not distinguishable |
| T2SPIR | right_kidney | scale0.5 | 20.52 ± 18.48 | 30.64 ± 23.61 | +19.63 [+10.76, +29.78]; distinguishable | +28.94 [+17.50, +41.27]; distinguishable |
| T2SPIR | right_kidney | scale2 | 0.02 ± 0.10 | 0.05 ± 0.21 | -0.86 [-2.08, -0.03]; distinguishable | -1.64 [-3.94, -0.06]; distinguishable |
| T2SPIR | right_kidney | threshold0.4 | 0.06 ± 0.29 | 0.13 ± 0.57 | -0.82 [-1.98, -0.03]; distinguishable | -1.56 [-3.75, -0.06]; distinguishable |
| T2SPIR | right_kidney | threshold0.6 | 7.40 ± 11.06 | 12.15 ± 16.82 | +6.52 [+1.83, +12.49]; distinguishable | +10.46 [+3.37, +19.27]; distinguishable |
| T2SPIR | spleen | P1 | 33.89 ± 16.02 | 48.46 ± 19.14 | -6.17 [-9.97, -3.09]; distinguishable | -6.43 [-10.11, -3.31]; distinguishable |
| T2SPIR | spleen | P2 | 29.66 ± 14.67 | 43.82 ± 18.11 | -10.40 [-14.14, -6.92]; distinguishable | -11.08 [-14.73, -7.67]; distinguishable |
| T2SPIR | spleen | P3 | 39.45 ± 16.15 | 54.53 ± 18.79 | -0.61 [-5.57, +3.25]; not distinguishable | -0.36 [-4.64, +3.27]; not distinguishable |
| T2SPIR | spleen | V3-base | 40.05 ± 17.48 | 54.89 ± 19.67 | reference | reference |
| T2SPIR | spleen | V3-shift | 42.23 ± 18.49 | 56.90 ± 20.35 | +2.18 [+1.23, +3.23]; distinguishable | +2.01 [+1.17, +2.90]; distinguishable |
| T2SPIR | spleen | organ-only | 6.99 ± 3.49 | 12.88 ± 5.97 | -33.06 [-41.13, -24.67]; distinguishable | -42.01 [-49.68, -32.62]; distinguishable |
| T2SPIR | spleen | scale0.5 | 49.59 ± 16.57 | 64.36 ± 18.69 | +9.54 [+3.76, +15.05]; distinguishable | +9.47 [+4.09, +14.81]; distinguishable |
| T2SPIR | spleen | scale2 | 35.67 ± 17.31 | 50.18 ± 19.99 | -4.38 [-6.17, -2.96]; distinguishable | -4.71 [-7.11, -3.07]; distinguishable |
| T2SPIR | spleen | threshold0.4 | 32.70 ± 16.22 | 47.08 ± 19.15 | -7.36 [-9.30, -5.37]; distinguishable | -7.82 [-10.12, -5.61]; distinguishable |
| T2SPIR | spleen | threshold0.6 | 45.36 ± 17.17 | 60.28 ± 19.22 | +5.31 [+3.08, +7.33]; distinguishable | +5.39 [+3.16, +7.60]; distinguishable |

### Sensitivity spread, no selection

| Sequence | Organ | IoU mean range% | IoU spreadpp | Dice mean range% |
|---|---|---|---|---|
| T1DUAL | liver | 36.11–57.68 | 21.57 | 52.36–72.39 |
| T1DUAL | right_kidney | 0.21–28.80 | 28.59 | 0.41–41.99 |
| T1DUAL | left_kidney | 3.65–32.98 | 29.33 | 7.00–48.05 |
| T1DUAL | spleen | 5.06–24.80 | 19.74 | 9.52–37.57 |
| T2SPIR | liver | 43.62–63.36 | 19.74 | 60.52–76.71 |
| T2SPIR | right_kidney | 0.02–20.60 | 20.57 | 0.05–30.78 |
| T2SPIR | left_kidney | 0.60–24.63 | 24.02 | 1.19–37.45 |
| T2SPIR | spleen | 6.99–49.59 | 42.60 | 12.88–64.36 |

## C. CT native F1

The K-means reference keeps the existing train-16 fits and naming for all three seeds. All-20 evaluation includes fitting images. Val-4 is held out from clustering, but not from historical development choices. Train-16, val-4 and all-20 results are separated. V3 fits no images. Mean-slice and 224-scoring results are in ALL_TABLES.md. Produced by ct_stage_a.py and stage_b.py.

| Input | Scope | Arm | IoU% ± SD | Dice% ± SD | ΔIoU vsK8seedmean[99%CI],pp |
|---|---|---|---|---|---|
| 224 | all20 | K8-s0 | 67.23 ± 3.33 | 80.36 ± 2.38 | — |
| 224 | all20 | K8-s1 | 67.23 ± 3.33 | 80.36 ± 2.38 | — |
| 224 | all20 | K8-s2 | 67.23 ± 3.33 | 80.36 ± 2.38 | — |
| 224 | all20 | V3-base | 69.03 ± 3.34 | 81.63 ± 2.35 | +1.79 [+0.95, +2.61]; distinguishable |
| 224 | all20 | V3-shift | 72.38 ± 2.80 | 83.95 ± 1.88 | +5.15 [+4.22, +6.09]; distinguishable |
| 224 | all20 | K8-seedmean | 67.23 ± 3.33 | 80.36 ± 2.38 | — |
| 224 | train16 | K8-s0 | 67.41 ± 3.44 | 80.49 ± 2.46 | — |
| 224 | train16 | K8-s1 | 67.41 ± 3.44 | 80.49 ± 2.46 | — |
| 224 | train16 | K8-s2 | 67.41 ± 3.44 | 80.49 ± 2.46 | — |
| 224 | train16 | V3-base | 69.05 ± 3.52 | 81.64 ± 2.47 | +1.63 [+0.68, +2.62]; distinguishable |
| 224 | train16 | V3-shift | 72.52 ± 3.07 | 84.03 ± 2.07 | +5.10 [+4.07, +6.13]; distinguishable |
| 224 | train16 | K8-seedmean | 67.41 ± 3.44 | 80.49 ± 2.46 | — |
| 224 | val4 | K8-s0 | 66.52 ± 3.16 | 79.86 ± 2.29 | — |
| 224 | val4 | K8-s1 | 66.52 ± 3.16 | 79.86 ± 2.29 | — |
| 224 | val4 | K8-s2 | 66.52 ± 3.16 | 79.86 ± 2.29 | — |
| 224 | val4 | V3-base | 68.95 ± 2.94 | 81.59 ± 2.09 | +2.43 [+1.62, +3.17]; distinguishable |
| 224 | val4 | V3-shift | 71.85 ± 1.35 | 83.61 ± 0.91 | +5.33 [+3.70, +7.41]; distinguishable |
| 224 | val4 | K8-seedmean | 66.52 ± 3.16 | 79.86 ± 2.29 | — |
| 448 | all20 | K8-s0 | 80.82 ± 2.47 | 89.37 ± 1.51 | — |
| 448 | all20 | K8-s1 | 80.82 ± 2.47 | 89.37 ± 1.51 | — |
| 448 | all20 | K8-s2 | 80.82 ± 2.47 | 89.37 ± 1.51 | — |
| 448 | all20 | V3-base | 80.96 ± 2.19 | 89.46 ± 1.34 | +0.14 [-0.22, +0.47]; not distinguishable |
| 448 | all20 | V3-shift | 82.54 ± 2.29 | 90.42 ± 1.37 | +1.72 [+1.30, +2.14]; distinguishable |
| 448 | all20 | K8-seedmean | 80.82 ± 2.47 | 89.37 ± 1.51 | — |
| 448 | train16 | K8-s0 | 81.02 ± 2.62 | 89.49 ± 1.60 | — |
| 448 | train16 | K8-s1 | 81.02 ± 2.62 | 89.49 ± 1.60 | — |
| 448 | train16 | K8-s2 | 81.02 ± 2.62 | 89.49 ± 1.60 | — |
| 448 | train16 | V3-base | 81.06 ± 2.34 | 89.52 ± 1.43 | +0.04 [-0.36, +0.42]; not distinguishable |
| 448 | train16 | V3-shift | 82.67 ± 2.52 | 90.50 ± 1.50 | +1.66 [+1.16, +2.13]; distinguishable |
| 448 | train16 | K8-seedmean | 81.02 ± 2.62 | 89.49 ± 1.60 | — |
| 448 | val4 | K8-s0 | 80.03 ± 1.75 | 88.90 ± 1.08 | — |
| 448 | val4 | K8-s1 | 80.03 ± 1.75 | 88.90 ± 1.08 | — |
| 448 | val4 | K8-s2 | 80.03 ± 1.75 | 88.90 ± 1.08 | — |
| 448 | val4 | V3-base | 80.55 ± 1.62 | 89.22 ± 1.00 | +0.52 [+0.08, +0.98]; distinguishable |
| 448 | val4 | V3-shift | 81.99 ± 1.09 | 90.10 ± 0.66 | +1.96 [+1.40, +2.70]; distinguishable |
| 448 | val4 | K8-seedmean | 80.03 ± 1.75 | 88.90 ± 1.08 | — |

## D. Failure analysis

Both kidneys share one prompt. Each entire 8-connected component is assigned by its mean column relative to the body-box midpoint; image-left is patient-right. F1 keeps the largest component per side. Components crossing the midline are not divided. The following patient table uses V3-base, native F1 and pooled pixels. Every arm and patient is in PER_PATIENT.csv.

| Sequence | Patient | Organ | Slices | IoU% | Dice% |
|---|---|---|---|---|---|
| T1DUAL | 1 | right_kidney | 25 | 1.06 | 2.11 |
| T1DUAL | 1 | left_kidney | 25 | 1.05 | 2.07 |
| T1DUAL | 1 | spleen | 25 | 0.11 | 0.23 |
| T1DUAL | 2 | right_kidney | 21 | 28.09 | 43.86 |
| T1DUAL | 2 | left_kidney | 21 | 47.89 | 64.77 |
| T1DUAL | 2 | spleen | 21 | 18.60 | 31.36 |
| T1DUAL | 3 | right_kidney | 21 | 13.24 | 23.39 |
| T1DUAL | 3 | left_kidney | 21 | 38.74 | 55.85 |
| T1DUAL | 3 | spleen | 21 | 39.28 | 56.40 |
| T1DUAL | 5 | right_kidney | 24 | 10.94 | 19.72 |
| T1DUAL | 5 | left_kidney | 24 | 34.06 | 50.81 |
| T1DUAL | 5 | spleen | 24 | 33.17 | 49.82 |
| T1DUAL | 8 | right_kidney | 36 | 53.14 | 69.40 |
| T1DUAL | 8 | left_kidney | 36 | 44.20 | 61.31 |
| T1DUAL | 8 | spleen | 36 | 19.48 | 32.60 |
| T1DUAL | 10 | right_kidney | 33 | 5.00 | 9.53 |
| T1DUAL | 10 | left_kidney | 33 | 11.38 | 20.44 |
| T1DUAL | 10 | spleen | 33 | 0.00 | 0.00 |
| T1DUAL | 13 | right_kidney | 27 | 27.33 | 42.93 |
| T1DUAL | 13 | left_kidney | 27 | 67.02 | 80.26 |
| T1DUAL | 13 | spleen | 27 | 12.72 | 22.57 |
| T1DUAL | 15 | right_kidney | 25 | 0.00 | 0.00 |
| T1DUAL | 15 | left_kidney | 25 | 9.89 | 18.00 |
| T1DUAL | 15 | spleen | 25 | 0.94 | 1.86 |
| T1DUAL | 19 | right_kidney | 25 | 2.53 | 4.94 |
| T1DUAL | 19 | left_kidney | 25 | 18.01 | 30.52 |
| T1DUAL | 19 | spleen | 25 | 25.29 | 40.37 |
| T1DUAL | 20 | right_kidney | 21 | 0.00 | 0.00 |
| T1DUAL | 20 | left_kidney | 21 | 10.17 | 18.46 |
| T1DUAL | 20 | spleen | 21 | 32.34 | 48.88 |
| T1DUAL | 21 | right_kidney | 21 | 0.00 | 0.00 |
| T1DUAL | 21 | left_kidney | 21 | 12.49 | 22.21 |
| T1DUAL | 21 | spleen | 21 | 6.20 | 11.67 |
| T1DUAL | 22 | right_kidney | 24 | 33.12 | 49.75 |
| T1DUAL | 22 | left_kidney | 24 | 29.57 | 45.64 |
| T1DUAL | 22 | spleen | 24 | 18.15 | 30.72 |
| T1DUAL | 31 | right_kidney | 20 | 1.09 | 2.17 |
| T1DUAL | 31 | left_kidney | 20 | 3.22 | 6.24 |
| T1DUAL | 31 | spleen | 20 | 37.54 | 54.58 |
| T1DUAL | 32 | right_kidney | 29 | 29.66 | 45.75 |
| T1DUAL | 32 | left_kidney | 29 | 29.38 | 45.42 |
| T1DUAL | 32 | spleen | 29 | 30.43 | 46.66 |
| T1DUAL | 33 | right_kidney | 24 | 27.39 | 43.00 |
| T1DUAL | 33 | left_kidney | 24 | 36.67 | 53.66 |
| T1DUAL | 33 | spleen | 24 | 10.76 | 19.44 |
| T1DUAL | 34 | right_kidney | 35 | 3.87 | 7.45 |
| T1DUAL | 34 | left_kidney | 35 | 34.18 | 50.95 |
| T1DUAL | 34 | spleen | 35 | 35.82 | 52.75 |
| T1DUAL | 36 | right_kidney | 21 | 0.00 | 0.00 |
| T1DUAL | 36 | left_kidney | 21 | 6.97 | 13.02 |
| T1DUAL | 36 | spleen | 21 | 2.42 | 4.73 |
| T1DUAL | 37 | right_kidney | 23 | 5.82 | 11.00 |
| T1DUAL | 37 | left_kidney | 23 | 49.24 | 65.99 |
| T1DUAL | 37 | spleen | 23 | 13.87 | 24.36 |
| T1DUAL | 38 | right_kidney | 24 | 0.00 | 0.00 |
| T1DUAL | 38 | left_kidney | 24 | 13.50 | 23.79 |
| T1DUAL | 38 | spleen | 24 | 7.11 | 13.27 |
| T1DUAL | 39 | right_kidney | 21 | 0.00 | 0.00 |
| T1DUAL | 39 | left_kidney | 21 | 6.59 | 12.36 |
| T1DUAL | 39 | spleen | 21 | 33.81 | 50.53 |
| T2SPIR | 1 | right_kidney | 24 | 0.00 | 0.00 |
| T2SPIR | 1 | left_kidney | 24 | 2.72 | 5.29 |
| T2SPIR | 1 | spleen | 24 | 23.44 | 37.98 |
| T2SPIR | 2 | right_kidney | 23 | 0.63 | 1.26 |
| T2SPIR | 2 | left_kidney | 23 | 0.38 | 0.76 |
| T2SPIR | 2 | spleen | 23 | 18.47 | 31.18 |
| T2SPIR | 3 | right_kidney | 21 | 0.00 | 0.00 |
| T2SPIR | 3 | left_kidney | 21 | 0.00 | 0.00 |
| T2SPIR | 3 | spleen | 21 | 69.12 | 81.74 |
| T2SPIR | 5 | right_kidney | 24 | 0.00 | 0.00 |
| T2SPIR | 5 | left_kidney | 24 | 0.00 | 0.00 |
| T2SPIR | 5 | spleen | 24 | 61.74 | 76.35 |
| T2SPIR | 8 | right_kidney | 29 | 4.64 | 8.86 |
| T2SPIR | 8 | left_kidney | 29 | 37.82 | 54.89 |
| T2SPIR | 8 | spleen | 29 | 47.42 | 64.33 |
| T2SPIR | 10 | right_kidney | 25 | 0.00 | 0.00 |
| T2SPIR | 10 | left_kidney | 25 | 0.44 | 0.88 |
| T2SPIR | 10 | spleen | 25 | 56.73 | 72.39 |
| T2SPIR | 13 | right_kidney | 28 | 0.00 | 0.00 |
| T2SPIR | 13 | left_kidney | 28 | 5.40 | 10.24 |
| T2SPIR | 13 | spleen | 28 | 20.46 | 33.97 |
| T2SPIR | 15 | right_kidney | 26 | 0.00 | 0.00 |
| T2SPIR | 15 | left_kidney | 26 | 15.27 | 26.50 |
| T2SPIR | 15 | spleen | 26 | 0.31 | 0.62 |
| T2SPIR | 19 | right_kidney | 25 | 0.00 | 0.00 |
| T2SPIR | 19 | left_kidney | 25 | 0.00 | 0.00 |
| T2SPIR | 19 | spleen | 25 | 39.89 | 57.03 |
| T2SPIR | 20 | right_kidney | 24 | 0.00 | 0.00 |
| T2SPIR | 20 | left_kidney | 24 | 0.00 | 0.00 |
| T2SPIR | 20 | spleen | 24 | 32.16 | 48.66 |
| T2SPIR | 21 | right_kidney | 21 | 0.00 | 0.00 |
| T2SPIR | 21 | left_kidney | 21 | 1.88 | 3.69 |
| T2SPIR | 21 | spleen | 21 | 41.34 | 58.50 |
| T2SPIR | 22 | right_kidney | 27 | 5.94 | 11.22 |
| T2SPIR | 22 | left_kidney | 27 | 20.22 | 33.64 |
| T2SPIR | 22 | spleen | 27 | 52.87 | 69.17 |
| T2SPIR | 31 | right_kidney | 20 | 0.00 | 0.00 |
| T2SPIR | 31 | left_kidney | 20 | 5.87 | 11.09 |
| T2SPIR | 31 | spleen | 20 | 50.27 | 66.91 |
| T2SPIR | 32 | right_kidney | 30 | 0.00 | 0.00 |
| T2SPIR | 32 | left_kidney | 30 | 0.00 | 0.00 |
| T2SPIR | 32 | spleen | 30 | 58.85 | 74.10 |
| T2SPIR | 33 | right_kidney | 27 | 5.71 | 10.79 |
| T2SPIR | 33 | left_kidney | 27 | 27.79 | 43.49 |
| T2SPIR | 33 | spleen | 27 | 29.76 | 45.88 |
| T2SPIR | 34 | right_kidney | 25 | 0.00 | 0.00 |
| T2SPIR | 34 | left_kidney | 25 | 0.00 | 0.00 |
| T2SPIR | 34 | spleen | 25 | 35.99 | 52.93 |
| T2SPIR | 36 | right_kidney | 23 | 0.00 | 0.00 |
| T2SPIR | 36 | left_kidney | 23 | 0.00 | 0.00 |
| T2SPIR | 36 | spleen | 23 | 32.86 | 49.47 |
| T2SPIR | 37 | right_kidney | 24 | 0.85 | 1.68 |
| T2SPIR | 37 | left_kidney | 24 | 5.13 | 9.76 |
| T2SPIR | 37 | spleen | 24 | 57.14 | 72.73 |
| T2SPIR | 38 | right_kidney | 24 | 0.00 | 0.00 |
| T2SPIR | 38 | left_kidney | 24 | 0.00 | 0.00 |
| T2SPIR | 38 | spleen | 24 | 24.49 | 39.34 |
| T2SPIR | 39 | right_kidney | 22 | 0.00 | 0.00 |
| T2SPIR | 39 | left_kidney | 22 | 4.82 | 9.20 |
| T2SPIR | 39 | spleen | 22 | 47.72 | 64.61 |

### Whichpromptwinsattruekidneypixels

This diagnostic uses labels to identify true kidney pixels. All 15 base probabilities are bilinearly returned to the native frame before argmax. This measures prompt decisions before F1. Outside the crop all probabilities are zero, causing a word-order tie assigned to liver; outside-frame counts are disclosed. Stored probabilities are fp16. Source: FAILURE_ANALYSIS.json.

T1DUAL right_kidney:outsideframepixels=0.

| Promptword | Truekidneypixels | Percent |
|---|---|---|
| liver | 18000 | 11.305 |
| spleen | 101 | 0.063 |
| kidney | 86973 | 54.622 |
| stomach | 0 | 0.000 |
| pancreas | 1629 | 1.023 |
| gallbladder | 976 | 0.613 |
| aorta | 2423 | 1.522 |
| vertebra | 2022 | 1.270 |
| muscle | 20798 | 13.062 |
| subcutaneous fat | 0 | 0.000 |
| bowel | 6672 | 4.190 |
| lung | 1200 | 0.754 |
| heart | 394 | 0.247 |
| rib | 16806 | 10.555 |
| air | 1233 | 0.774 |

T1DUAL left_kidney:outsideframepixels=0.

| Promptword | Truekidneypixels | Percent |
|---|---|---|
| liver | 3210 | 1.949 |
| spleen | 26286 | 15.958 |
| kidney | 86782 | 52.685 |
| stomach | 405 | 0.246 |
| pancreas | 5819 | 3.533 |
| gallbladder | 0 | 0.000 |
| aorta | 2587 | 1.571 |
| vertebra | 2281 | 1.385 |
| muscle | 6461 | 3.922 |
| subcutaneous fat | 3 | 0.002 |
| bowel | 4294 | 2.607 |
| lung | 544 | 0.330 |
| heart | 595 | 0.361 |
| rib | 24223 | 14.706 |
| air | 1230 | 0.747 |

T2SPIR right_kidney:outsideframepixels=0.

| Promptword | Truekidneypixels | Percent |
|---|---|---|
| liver | 31156 | 17.011 |
| spleen | 3666 | 2.002 |
| kidney | 105370 | 57.533 |
| stomach | 0 | 0.000 |
| pancreas | 32697 | 17.853 |
| gallbladder | 2846 | 1.554 |
| aorta | 4205 | 2.296 |
| vertebra | 1908 | 1.042 |
| muscle | 381 | 0.208 |
| subcutaneous fat | 28 | 0.015 |
| bowel | 414 | 0.226 |
| lung | 30 | 0.016 |
| heart | 41 | 0.022 |
| rib | 401 | 0.219 |
| air | 5 | 0.003 |

T2SPIR left_kidney:outsideframepixels=0.

| Promptword | Truekidneypixels | Percent |
|---|---|---|
| liver | 49 | 0.027 |
| spleen | 48702 | 26.412 |
| kidney | 88507 | 48.000 |
| stomach | 138 | 0.075 |
| pancreas | 37432 | 20.300 |
| gallbladder | 0 | 0.000 |
| aorta | 8023 | 4.351 |
| vertebra | 865 | 0.469 |
| muscle | 235 | 0.127 |
| subcutaneous fat | 28 | 0.015 |
| bowel | 112 | 0.061 |
| lung | 1 | 0.001 |
| heart | 0 | 0.000 |
| rib | 299 | 0.162 |
| air | 0 | 0.000 |

### T1 left-minus-right asymmetry

| Output | ΔIoUpp[99%CI] | ΔDicepp[99%CI] |
|---|---|---|
| hard | +3.20 [+2.28, +4.20]; distinguishable | +5.83 [+4.21, +7.63]; distinguishable |
| F1 | +13.10 [+5.92, +21.00]; distinguishable | +18.34 [+9.50, +27.60]; distinguishable |

T2 patient 15: five central slices selected by physical position, shown in T2_patient15.png and PDF. All 15 prompt scores per slice are saved in FAILURE_ANALYSIS.json, averaged over the image-only body and over each ground-truth organ. The latter uses labels for diagnosis only. No parameter was adjusted from this figure.

| Physical position | liver | spleen | kidney | stomach | pancreas | gallbladder | aorta | vertebra | muscle | subcutaneous fat | bowel | lung | heart | rib | air |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 16.69 | 6.426 | 3.443 | 9.555 | 0.624 | 7.412 | 1.181 | 16.127 | 9.336 | 6.650 | 12.106 | 2.704 | 7.427 | 5.061 | 10.950 | 0.996 |
| 25.69 | 3.811 | 4.329 | 5.787 | 0.770 | 11.231 | 3.467 | 12.924 | 13.368 | 4.039 | 8.509 | 4.296 | 10.962 | 6.857 | 8.414 | 1.236 |
| 34.69 | 6.206 | 4.815 | 4.765 | 1.320 | 15.306 | 5.525 | 8.239 | 7.982 | 6.041 | 14.637 | 3.281 | 7.675 | 3.015 | 9.965 | 1.227 |
| 43.69 | 7.841 | 9.581 | 2.927 | 3.989 | 6.756 | 3.123 | 6.762 | 7.433 | 4.116 | 10.798 | 1.954 | 17.522 | 4.257 | 11.845 | 1.094 |
| 52.69 | 6.055 | 10.231 | 1.887 | 1.790 | 4.994 | 1.891 | 7.354 | 4.164 | 4.132 | 11.829 | 0.666 | 24.958 | 4.135 | 14.791 | 1.123 |

Values above are mean prompt probabilities (%) over image-only body pixels for the five fixed patient-15 slices. Organ-specific ground-truth means are diagnostic only and remain in FAILURE_ANALYSIS.json.

## E. T1 B12 numerical comparison

Fresh fp32 features and the Round 5 fp16 cache use identical clustering: seed 0, K=8, n_init=3, max_iter=100, tol=1e-4, Lloyd, copy_x=True, all 500 slices and all tokens. Both use the same N1/N2/N3 and F1 implementations. This diagnostic does not change V3. Sources: numerics_stage_a.py, numerics/comparison.json and RESULTS.json.

| Featurearm | Organ | N1 | N2 | N3 | NativeF1IoU%±SD | Dice%±SD |
|---|---|---|---|---|---|---|
| fp16-cache | left_kidney | 5 | 4 | None | 0.00 ± 0.00 | 0.00 ± 0.00 |
| fp32 | left_kidney | 7 | 3 | None | 0.00 ± 0.00 | 0.00 ± 0.00 |
| fp16-cache | liver | 0 | 0 | 0 | 34.84 ± 9.62 | 50.94 ± 10.92 |
| fp32 | liver | 5 | 5 | 5 | 40.21 ± 18.45 | 54.74 ± 21.10 |
| fp16-cache | right_kidney | 5 | 4 | None | 0.00 ± 0.00 | 0.00 ± 0.00 |
| fp32 | right_kidney | 7 | 3 | None | 0.00 ± 0.00 | 0.00 ± 0.00 |
| fp16-cache | spleen | 5 | 3 | None | 0.00 ± 0.00 | 0.00 ± 0.00 |
| fp32 | spleen | 7 | 1 | None | 0.00 ± 0.00 | 0.00 ± 0.00 |

PartitionARI=0.63742847; maximum-overlapagreement=70.2457%; featuremaxabs=0.000244140625; RMS=7.533095758e-06; cacheexactlyequalsfreshfp32roundedtofp16=True.

The fp16 cache is exactly the fresh fp32 array rounded to fp16. With identical fit settings, this isolates feature-storage quantization as sufficient to change the K-means partition in this controlled replay; no extraction-direction difference is needed to explain that partition change. It does not imply that every fp16 fit is unstable or that the dense V3 pipeline has the same sensitivity.

Round 7 established that R0a 34.84% and the sealed 40.21% use the same 20 T1 patients, normalization and frame, but different partitions. The 41.59% result uses a four-patient inductive evaluation. This controlled refit holds fit settings constant. If the exact-rounding check fails, fresh-versus-cache still combines storage and extraction/runtime differences; the score difference cannot be attributed solely to fp16. No additional numerical arms were run.

## F. External preparation only

EXTERNAL_PLAN.md contains licence, label and orientation checklists and the exact single-run command. external_eval.py separates image-only prediction/sealing from scoring. The dry run opens only the empty template index: no model, image pixels or labels. Evidence: external_dry_run/DRY_RUN.json. No external cohort was identified, accessed or evaluated.

## Label-use ledger

| Stage/file | Trackedopens | Flaggedlabel/scoreopens | Rawmaskopens | Uniquemasks |
|---|---|---|---|---|
| T1DUAL/ledger.json | 541 | 0 | 0 | 0 |
| T2SPIR/ledger.json | 533 | 0 | 0 | 0 |
| CT/ledger.json | 2388 | 0 | 0 | 0 |
| numerics/ledger.json | 2070 | 0 | 0 | 0 |
| organ3_ledger.json | 1020 | 0 | 0 | 0 |
| ct224_recovery_ledger.json | 23 | 0 | 0 | 0 |
| stageB_ledger.json | 7532 | 7167 | 7166 | 3333 |

Additional orchestrator access before sealing: one label-derived metadata file (first 75 lines), zero raw masks. This is not included in subprocess counts. Global pre-seal label blindness failed as disclosed. Prediction subprocesses read no labels. Stage B uses labels for scoring, prompt confusion, asymmetry and ground-truth figures only. No choices changed after either access. The external dry run opens zero labels. Exact paths and timestamps are in the listed ledgers and ORCHESTRATOR_LABEL_ACCESS.json.

SharedStageAseal timestamp 2026-10-13T02:32:34.022667+00:00; SHA256 `34960ae9014fcd3f9ced7bd2b44801b69eae782cc171db2280ab4e86310b726e`. Finalmanifesthashisinfinal_manifest.sha256 (avoidsacircularself-hash).

## UNVERIFIED

- Untouched/external generalization, external licence, sequence/geometry/label compatibility, and end-to-end external evaluation (no external data used).
- Global label-blind preparation: violated by the metadata read, despite image-only prediction guards. The failed CT224 process also lacks a flushed read ledger; its exact file-access history is unavailable.
- Historical runtime details beyond this controlled precision test; cause of the one-pixel CT replay difference. The exact-rounding check above determines whether quantization is isolated in the new comparison.
- Correct anatomical side for cross-midline kidney components; the frozen rule can misassign an entire component.
- fp16 prompt probabilities versus original float32 argmax ties; sealed masks remain unchanged.
- Bootstrap intervals are not adjusted for multiple comparisons or repeated development selection.
