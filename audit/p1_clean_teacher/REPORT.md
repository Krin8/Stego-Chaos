# Does a clean frozen teacher improve CT STEGO P1?

One seed, two-branch P1 training, 500 updates, historical train patients only. Fit12 and four internal development holdouts. The single change is to use clean frozen features in each target affinity. No label enters the training loss, K8 fit or N2 naming. The six thresholds and decision procedure were fixed before training.

| Cohort | Arm | Threshold | N2 | Liver IoU ± SD | Liver Dice ± SD | IoU at fixed .30 |
|---|---|---:|---:|---:|---:|---:|
| fit12 | frozen | 0.30 | 6 | 85.939 ± 1.868 | 92.428 ± 1.079 | 85.939 |
| fit12 | control | 0.20 | 2 | 85.330 ± 2.244 | 92.070 ± 1.310 | 82.861 |
| fit12 | clean | 0.25 | 1 | 85.976 ± 1.812 | 92.450 ± 1.045 | 85.084 |
| heldout4 | frozen | 0.30 | 6 | 86.085 ± 2.043 | 92.512 ± 1.168 | 86.085 |
| heldout4 | control | 0.20 | 2 | 85.975 ± 1.730 | 92.452 ± 0.998 | 84.166 |
| heldout4 | clean | 0.25 | 1 | 86.492 ± 2.066 | 92.747 ± 1.180 | 85.836 |

| Internal holdout | Clean IoU | Original P1 IoU | Frozen IoU | Δ vs original | Δ vs frozen |
|---|---:|---:|---:|---:|---:|
| 2 | 89.380 | 88.259 | 89.097 | +1.121 | +0.283 |
| 18 | 84.590 | 84.053 | 85.610 | +0.537 | -1.020 |
| 23 | 86.424 | 85.784 | 84.781 | +0.640 | +1.643 |
| 27 | 85.576 | 85.805 | 84.851 | -0.230 | +0.725 |

Clean minus original on held-out IoU: +0.517 points, 3/4 improved. Clean minus frozen: +0.408 points, 3/4 improved.

## Training checks

An independent numerical implementation agreed with the three production loss terms and the code gradients within tolerance. Largest term error 0, largest code-gradient error 1.16e-10. Initialization and control/frozen score parity were checked. See loss_check.json, inputs.json, and the two complete.json files for monitors.
- control: 500 batches, code std 0.11364, cross-image cosine 0.02464, active clusters ≥1%: 8/8, collapse flag at any check: False.
- clean: 500 batches, code std 0.11358, cross-image cosine 0.03617, active clusters ≥1%: 8/8, collapse flag at any check: False.

All predictions were sealed before mask scoring. Each of 1,869 historical training masks opened once and logged with purpose. Thresholds were recorded before internal holdout scoring. Original validation patients 5, 6, 8 and 30 were excluded. The case count, single seed, and prior development use preclude an independent generalization claim. No deployed checkpoint or default setting was replaced.

The teacher correction is exposed by --clean-teacher. This experiment tests only the effect of the teacher target on this downstream pipeline. It does not prove that the original objective is optimal or that other changes will improve segmentation.
