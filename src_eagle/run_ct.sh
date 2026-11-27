#!/bin/zsh
# Sequential, final-state-only workflow. Stops at the first failure; never retries.
set -euo pipefail
cd "${0:A:h:h}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
python3 -m src_eagle.train_segmentation
python3 -m src_eagle.fit_clusters \
  --checkpoint src_eagle/runs/ct_seed0_training/final.pt \
  --output src_eagle/runs/ct_seed0_fit
python3 -m src_eagle.eval_segmentation \
  --checkpoint src_eagle/runs/ct_seed0_training/final.pt \
  --fit-dir src_eagle/runs/ct_seed0_fit \
  --output src_eagle/runs/ct_seed0_evaluation
python3 -m src_eagle.visualize_segmentation \
  --evaluation-dir src_eagle/runs/ct_seed0_evaluation \
  --output src_eagle/runs/ct_seed0_visualizations
