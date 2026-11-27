# P1 CT training findings

The tested model is the STEGO-style P1 head on BiomedCLIP. All 1,869 real mask opens were for scoring or selecting thresholds in the historical train16 cohort. The four historical validation patients had zero mask opens.

The discarded linear branch received gradient norm 0.04784 and the deployed nonlinear branch received 0.03983 on the fixed batch (before.json). Training the deployed branch directly reduced held-out IoU by 0.352 points. The corresponding holdout scores were 86.085% frozen B12, 85.975% original two-branch training, and 85.624% nonlinear-only training (REPORT.md). This mismatch does not explain the observed deficit on this split.

There is a separate calibration discrepancy. In audit/colocated/amended_calibration.py the shift is computed on the original feature batch. In src2/modules.py the historical forward independently drops teacher channels. Using the same pair coordinates and assignments for 160 fit12 slices, clean vs dropped teacher attraction was 19.72% vs 19.57% for self, 88.68% vs 37.34% for co-located adjacent pairs, and 9.40% vs 2.17% for random pairs (teacher_check.json). These values measure target changes; they do not establish a causal IoU effect.

The opt-in --clean-teacher switch feeds raw frozen features into all three target affinities. In the synthetic optimizer test the max difference from the intended target was exactly zero, student codes and RNG were identical to the legacy run, and the optimizer updated the head. See clean_teacher_verification.json. There is no held-out IoU measurement for this switch. Legacy training and deployed checkpoint stay the defaults. The branch-only alternative is kept in the experimental runner, with no promotion.
