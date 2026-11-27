# EAGLE + BiomedCLIP CT trial

Independent experiment package; original `src/` and `src2/` are not modified.
Uses official EAGLE losses at the pinned MIT-licensed commit in
`vendor/PROVENANCE.json`, with explicit BiomedCLIP/CT adaptations documented in
`DECLARED.md`. This is not an exact natural-image paper reproduction.

## Pipeline

CT HU/window/body crop → frozen BiomedCLIP448 → concatenate raw last-three-block
attention keys (2304×28×28) → fresh EAGLE512-D two-branch head → learned
eigen-cue clustering + object-contrastive/correspondence objective → final state
at5,000 batches → full-head L2 codes → train-onlyK8 → train-onlyN2 naming →
inherited guided/morphological refinement. Seal predictions before scoring.

The STEGO70-D checkpoint and normalized final-token cache are NOT EAGLE
features/weights. The cache is read only for existing image-kNN selection.
MPS accelerates the available Mac; detached eigendecomposition runs on CPU.
The ten-batch benchmark has throwaway weights; the full run starts fresh.

The measured benchmark was71.09s/10batches, projecting9.87hours. The recorded
`RUNTIME_AMENDMENT.json` raises only the runtime guard to12hours in
`configs/ct_seed0_full.json`, preserving the authorized5,000batches/seed0.
The complete sequential workflow uses this full-run config consistently:

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 caffeinate -i python3 -m src_eagle.workflow
```

Inspect `runs/ct_seed0_workflow/status.json` and `workflow.log`. It stops on
any error and does not restart or change method parameters. Do not start a
second workflow while it is active. The individual commands below use the
initial6-hour guard; use `--config src_eagle/configs/ct_seed0_full.json` for
the approved long-run configuration when running phases manually.

## Commands (project root; existing Python environment)

```sh
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest src_eagle.tests.test_eagle -v
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 python3 -m src_eagle.tests.real_smoke
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 caffeinate -i python3 -m src_eagle.train_segmentation --benchmark
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 caffeinate -i python3 -m src_eagle.train_segmentation
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 caffeinate -i python3 -m src_eagle.fit_clusters --checkpoint src_eagle/runs/ct_seed0_training/final.pt --output src_eagle/runs/ct_seed0_fit
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 caffeinate -i python3 -m src_eagle.eval_segmentation --checkpoint src_eagle/runs/ct_seed0_training/final.pt --fit-dir src_eagle/runs/ct_seed0_fit --output src_eagle/runs/ct_seed0_evaluation
PYTHONDONTWRITEBYTECODE=1 python3 -m src_eagle.visualize_segmentation --evaluation-dir src_eagle/runs/ct_seed0_evaluation --output src_eagle/runs/ct_seed0_visualizations
```

Output directories must be new. Check no other training is active; never overlap.
When the projection exceeds6hours, stop and review instead of silently changing
the backbone, head, batch or grid. No packages or model weights are downloaded.

## Files

- `backbone.py`: local frozen model and attention-key extraction.
- `data.py`: ordered CT records, split, image preprocessing and blur view.
- `modules.py`: semantic head, projection and learned probes.
- `reference.py`: verified upstream loss imports and exact chunked medoids.
- `loss.py`: detached spectral cues and complete EAGLE objective.
- `train_segmentation.py`: fresh seed0 optimization, monitors, timing, state.
- `fit_clusters.py`: train-onlyK8 and anatomical N2 fit.
- `eval_segmentation.py`: seal predictions then score all472 validation slices.
- `visualize_segmentation.py`: actual cluster arrays and filled binary masks.
- `utils.py`, `configs/`: isolated contracts and fixed parameters.
- `tests/`: reference parity, gradient isolation, metric and real-image checks.
- `vendor/`: upstream source, MIT license and pinned digests.

These are development data with label-assisted historical choices. Report both
hard and refined patient means; do not compare a global IoU to a patient mean.
