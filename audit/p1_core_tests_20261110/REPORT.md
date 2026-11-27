# Clean-teacher P1 core-training tests

Exploratory internal holdout: fit12 / heldout patients 2,18,23,27; original validation 5,6,8,30 excluded. These development patients have informed previous choices. All training label-free, fit masks select thresholds, heldout masks score only after selection. This is not a five-fold OOF or external result.

## Matched native512 results

| Readout | Fit IoU | Holdout hard IoU | Holdout F1 IoU ± SD | Holdout Dice ± SD | Threshold | Edge |
|---|---:|---:|---:|---:|---:|---|
| frozen | 85.939 | 70.400 | 86.085 ± 2.043 | 92.512 ± 1.168 | 0.3 | False |
| C0_raw | 85.976 | 69.552 | 86.492 ± 2.066 | 92.747 ± 1.180 | 0.25 | False |
| C0_nl_L2 | 85.871 | 70.909 | 86.425 ± 2.387 | 92.705 ± 1.357 | 0.25 | False |
| C0_full_L2 | 86.027 | 70.692 | 86.392 ± 2.532 | 92.685 ± 1.441 | 0.25 | False |
| C1_raw | 85.951 | 69.355 | 86.444 ± 2.083 | 92.719 ± 1.191 | 0.25 | False |
| C1_nl_L2 | 85.864 | 70.720 | 86.220 ± 2.661 | 92.584 ± 1.516 | 0.25 | False |
| C1_full_L2 | 86.007 | 70.826 | 86.207 ± 2.742 | 92.575 ± 1.565 | 0.25 | False |
| A0_nl_L2 | 85.946 | 70.562 | 86.152 ± 2.855 | 92.542 ± 1.630 | 0.25 | False |
| A1_nl_L2 | 86.347 | 71.139 | 86.689 ± 2.280 | 92.858 ± 1.293 | 0.25 | False |

C_raw: combined-head clean-teacher training, historical nonlinear/raw readout. C_nl_L2: same checkpoint, normalize nonlinear codes only. C_full_L2: same checkpoint, full summed normalized codes. A_nl_L2: nonlinear-only clean-teacher loss, normalized nonlinear readout. Frozen: original normalized B12; identical verified prior fit12 centers reused. Normalized-vector Lloyd Kmeans is not spherical Kmeans because centers are not renormalized.

## Calibration/refinement decomposition

| Readout | Hard | Soft threshold only | Soft + morphology | Guided F1 selected | Guided F1 fixed .30 |
|---|---:|---:|---:|---:|---:|
| frozen | 70.400 | 74.941 | 83.520 | 86.085 | 86.085 |
| C0_raw | 69.552 | 75.687 | 81.993 | 86.492 | 85.836 |
| C0_nl_L2 | 70.909 | 75.257 | 82.688 | 86.425 | 84.800 |
| C0_full_L2 | 70.692 | 75.123 | 83.151 | 86.392 | 85.774 |
| C1_raw | 69.355 | 75.444 | 81.968 | 86.444 | 85.834 |
| C1_nl_L2 | 70.720 | 75.100 | 82.652 | 86.220 | 84.695 |
| C1_full_L2 | 70.826 | 75.038 | 83.046 | 86.207 | 85.888 |
| A0_nl_L2 | 70.562 | 75.030 | 82.807 | 86.152 | 85.960 |
| A1_nl_L2 | 71.139 | 75.368 | 83.356 | 86.689 | 85.656 |

Intermediate soft/morphology scores use the threshold selected for guided F1 on fit12; they are diagnostic, not independently tuned methods. Hard uses nearest native inverse; probability uses bilinear inverse.

## Predeclared improvement screen

| Candidate | Seed | Δ vs control | Δ vs frozen | Patients improved/4 | Hard Δ vs control | Pass |
|---|---:|---:|---:|---:|---:|---|
| C_nl_L2 | 0 | -0.067 | +0.340 | 2 | +1.358 | False |
| C_nl_L2 | 1 | -0.224 | +0.136 | 2 | +1.366 | False |
| C_full_L2 | 0 | -0.100 | +0.307 | 2 | +1.140 | False |
| C_full_L2 | 1 | -0.237 | +0.122 | 2 | +1.471 | False |
| A_nl_L2 | 0 | -0.340 | +0.067 | 2 | +1.010 | False |
| A_nl_L2 | 1 | +0.245 | +0.604 | 2 | +1.784 | False |

Candidates satisfying the predeclared screen on both seeds: none; retain clean-teacher control. No candidate is automatically deployed.

## Training and reliability

| Run | Batches | Deployed std | Cross-image cosine | Active clusters >=1% | Collapse stop |
|---|---:|---:|---:|---:|---|
| C0 | 500 | 0.107196 | 0.131868 | 8 | False |
| A0 | 500 | 0.114082 | 0.040621 | 8 | False |
| C1 | 500 | 0.107691 | 0.128262 | 8 | False |
| A1 | 500 | 0.113532 | 0.038536 | 8 | False |

Seed0 control versus earlier clean-teacher checkpoint: maximum parameter difference 0. Reliability checks: CHECKS.json (deterministic same seed, distinct seeds, clean teacher, correct branch gradients, RNG/optimizer serialization, monitor RNG isolation, 3-check stop/reset logic). Actual production source remains untouched; improvements to seed and stopping behavior exist only in audit runner.

## Label and artifact ledger

Stage A: zero label opens. 44 existing online-only training PNG images were materialized with explicit user approval; hydration.jsonl records filesystem availability. All nine readouts sealed before scoring. Stage B logs each historical train mask once, fit12 before holdout4; no patient 5,6,8,30 mask reads.

Stage A seal SHA256: `b5205a845f8f2f22ef752c1155eece4a51a72bfb9366cf6e3e0cb370fd771f12`.
Threshold selection SHA256: `e1829b1c92352b7bcc33fca866e60cdbf8f8d477dadf8b0adf012a4610b513e8`.

## Limits / UNVERIFIED

- Two training seeds, one repeatedly used internal patient split; no untouched or external claim, no CI at n4.
- One Kmeans seed per readout (three initializations); clustering seed variance unmeasured.
- Normalized deployment aligns direction-based geometry but bilinear sampling before loss normalization still differs from normalizing full-grid features before clustering.
- Fixed grid edge settings are flagged; no grid extension.
- F1 parameters and earlier pipeline choices were label-assisted. Any improvement needs full patient-wise training OOF with matched calibration before leaderboard claims.
- No new losses, weights, shifts or production checkpoints adopted.
