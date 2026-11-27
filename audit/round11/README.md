# Round11 tooling

All commands are from the STEGO root; no installs or network are needed. Existing outputs are preserved; re-running needs fresh output/access-log names. Do not run external inference in this round.

Header survey: `PYTHONDONTWRITEBYTECODE=1 python3 audit/round11/survey_headers.py` (already completed; fixed result paths).

Metadata feasibility: `PYTHONDONTWRITEBYTECODE=1 python3 audit/round11/feasibility.py src/pytorch_data_dir/archive/CHAOS_Train_Sets/Train_Sets --rules audit/round11/CHAOS_DRY_RUN_IMAGES.json --output audit/round11/FEASIBILITY_NEW.json --audit-name feasibility_new`.

Inference already completed: `PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 python3 audit/round11/external_eval_v31.py --images audit/round11/CHAOS_CONVERTED_IMAGES.json --output audit/round11/dry_run_001 --development-check`.

The NIfTI manifest route processes each canonical slice, applies frozen preprocessing and predictions, then restores every mask to native voxel indexing and affine. Source records, geometry and seals are saved with predictions. The only permitted fixture is local CHAOS; the external lock is intentional.

See ROUND11.md for outcomes and limits; EXTERNAL_PREREG.md for USER fields; PREREG_DIFF.patch for changes. Source-label files are blocked by runtime.py. No scoring labels are needed to verify geometry.
