# Gate E2 — incomplete: local-input availability stop

No efficacy verdict is available. The pass criterion is UNEVALUATED, not failed.

## Completed

- Protocol remains unchanged: f6a73da60ee4b14ab7d1d4ba5bda0d2508f1da1c242af6ec24770d49c92126e8.
- Frozen E0 seeds0 and1 predictions completed and sealed.
- E1b seed0 completed 500 updates; checkpoints0,300,500 retained.
- Final seed0 fixed-panel code std: 0.03353577479720116; cross-image cosine: 0.10222326964139938. These are stability monitors, not segmentation quality.
- Seed0 code extraction completed. Seed0 readout stopped when a required image became online-only.
- Seed1 has not started.

## Current block

Stat-only recheck at 2026-11-03T16:16:23.831073+00:00 found 22 required files online-only. No active experiment job; all launch source hashes still match. No file was downloaded, no training restarted, and no previous scientific artifact changed.

Required unavailable files:
- `/Users/navneetbavineni/STEGO/src/pytorch_data_dir/preprocessed_v2/train/images/CT_1_0062.png` — online-only
- `/Users/navneetbavineni/STEGO/src/pytorch_data_dir/preprocessed_v2/train/images/CT_2_0012.png` — online-only
- `/Users/navneetbavineni/STEGO/src/pytorch_data_dir/preprocessed_v2/train/images/CT_16_0042.png` — online-only
- `/Users/navneetbavineni/STEGO/src/pytorch_data_dir/preprocessed_v2/train/images/CT_16_0036.png` — online-only
- `/Users/navneetbavineni/STEGO/src/pytorch_data_dir/preprocessed_v2/train/images/CT_18_0056.png` — online-only
- `/Users/navneetbavineni/STEGO/src/pytorch_data_dir/preprocessed_v2/train/images/CT_22_0040.png` — online-only
- `/Users/navneetbavineni/STEGO/src/pytorch_data_dir/preprocessed_v2/train/images/CT_22_0026.png` — online-only
- `/Users/navneetbavineni/STEGO/src/pytorch_data_dir/preprocessed_v2/train/images/CT_23_0078.png` — online-only
- `/Users/navneetbavineni/STEGO/src/pytorch_data_dir/preprocessed_v2/train/images/CT_25_0088.png` — online-only
- `/Users/navneetbavineni/STEGO/src/pytorch_data_dir/preprocessed_v2/train/images/CT_25_0055.png` — online-only
- `/Users/navneetbavineni/STEGO/src/pytorch_data_dir/preprocessed_v2/train/images/CT_28_0077.png` — online-only
- `/Users/navneetbavineni/STEGO/src/pytorch_data_dir/preprocessed_v2/train/images/CT_28_0068.png` — online-only
- `/Users/navneetbavineni/STEGO/src/pytorch_data_dir/preprocessed_v2/train/images/CT_29_0110.png` — online-only
- `/Users/navneetbavineni/STEGO/src/pytorch_data_dir/preprocessed_v2/train/images/CT_29_0087.png` — online-only
- `audit/eagle_r4/grid/0030.npz` — online-only
- `audit/eagle_r4/grid/0382.npz` — online-only
- `audit/eagle_r4/grid/0659.npz` — online-only
- `audit/eagle_r4/grid/0673.npz` — online-only
- `audit/eagle_r4/grid/0852.npz` — online-only
- `audit/eagle_r4/grid/1247.npz` — online-only
- `audit/eagle_r4/grid/1252.npz` — online-only
- `audit/eagle_r4/grid/1863.npz` — online-only

Availability evidence: `preflight/resume_availability_20261103T161623Z.json`. Failure details: `coordinator_retry.log`, `status.json`, `STOPPED.md`. Resume evidence: `resume_status.json`.

## Label-use ledger

Ground-truth labels opened in E2: 0. Original validation patients5,6,8,30 remain excluded. Fit12 labels and internal-heldout4 labels remain unopened. Heldout D2 teacher masks are not used. Training uses predicted fit12 D2 cues; their original threshold was a prior label-assisted development choice.

## UNVERIFIED

- E1b seed1 training and all requested held-out efficacy comparisons.
- Remaining secondary K8/N2/N3 readouts and threshold selection.
- Generalization and the pass criterion: no IoU/Dice scoring performed.
- External-cohort transfer; n4 internal holdout remains low power and historically influenced development.

The no-network constraint prevents automatic hydration. Make the listed training images and R4 teacher prediction files available offline before resuming. Preserve completed seed0 training; resume unfinished inference rather than retraining.
