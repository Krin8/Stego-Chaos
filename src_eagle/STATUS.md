# EAGLE/BiomedCLIP CT trial — running

Full seed-0 run started at 2026-10-31 01:46:44 Asia/Kolkata.
Budget: 5,000 batches, final checkpoint only. No full-run result exists yet.

- Source package: `src_eagle/`; original `src/` and `src2/` unchanged.
- Workflow PID at launch:48617; training PID:48620; verify before using them.
- Six CPU checks passed (`UNIT_TESTS_FINAL.log`).
- Real CT strict-backbone check passed (`REAL_SMOKE_FINAL.json`):
  input2×3×448×448, keys2×2304×28×28, codes2×512×28×28; deterministic;
  frozen/eval backbone with matching SHA256.
- Both tiny loss phases backpropagated on MPS (`MPS_SMOKE.json`), without labels.
- Timing: ten throwaway batches71.091s; projection9.874hours before fitting,
  scoring and figures. Only the projection guard changed6→12hours, recorded
  in `RUNTIME_AMENDMENT.json`; no method/training parameter changed.
- The open_clip construction warning about no pretrained weights precedes the
  explicit strict local checkpoint load; the checked digest/strict load is the
  authoritative loading test. No network model download is used.

## Live status and outputs

Read `runs/ct_seed0_workflow/status.json` for current phase/state.
Read `runs/ct_seed0_workflow/workflow.log` and
`runs/ct_seed0_training/train.jsonl` for progress. Training precedes train-only
K8 fitting and N2 naming; validation predictions are sealed before scoring.
The workflow never restarts or tunes itself and stops at the first error.
Do not launch another training or edit sources while it is active.

Expected final artifacts (not present until each phase completes):

- `runs/ct_seed0_training/final.pt`
- `runs/ct_seed0_fit/fit.json` and `centers.npy`
- `runs/ct_seed0_evaluation/prediction_manifest.json` and `metrics.json`
- `runs/ct_seed0_visualizations/fixed_slices.png` and `.pdf`
- `runs/ct_seed0_workflow/RESULTS.json`

This is a BiomedCLIP/CT adaptation of the pinned EAGLE implementation, not an
exact reproduction of its DINO/natural-image protocol. See `DECLARED.md` for all
differences. Development data and inherited preprocessing/N2/refinement choices
have been used in earlier label-assisted analyses; report results accordingly.
