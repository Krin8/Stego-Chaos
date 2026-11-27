# STEGO project: operations, recovery and handoff

Updated: 28 October 2026, Asia/Kolkata. Read this first when taking over the project.

## 1. Where the project lives

Authoritative working directory on this Mac:

```text
/Users/navneetbavineni/Library/CloudStorage/GoogleDrive-navneetbavineni@gmail.com/My Drive/STEGO
```

The old location `/Users/navneetbavineni/STEGO` is a symbolic link to that directory, not another project copy. Keep it: older scripts and stored records contain this absolute path.

There are TWO checkpoint locations:

- Inside the project: `STEGO/checkpoints/`.
- Beside the project: `/Users/navneetbavineni/Library/CloudStorage/GoogleDrive-navneetbavineni@gmail.com/My Drive/checkpoints/`.

The old `/Users/navneetbavineni/checkpoints` is a symbolic link to the second location. Keep that link too.

All relative paths below are relative to the authoritative STEGO directory. A new collaborator needs permission to the Google Drive project AND the separate checkpoint folder. Local symbolic links do not grant cloud access. Dataset sharing remains subject to its licence and access conditions.

## 2. What has been done: relocation and storage ledger

This ledger combines the recorded maintenance history in the conversation with read-only verification on 28 October. Historical file counts and integrity tests below were recorded when those operations occurred; they were not all rerun for this handoff.

### Relocation

- The project was moved from `/Users/navneetbavineni/STEGO` into the Drive location above, retaining the old path as a symbolic link. The relocation record reported 116,190 files at that time. This is not a current inventory count.
- The separate `/Users/navneetbavineni/checkpoints` directory was also moved into My Drive and its old path retained as a symbolic link.
- The move did not itself free substantial disk space: Drive initially retained local copies.
- On 28 October, the inspected Drive log reported zero active uploads and an empty operation queue. This was a sync-status observation, not a file-by-file cloud checksum comparison. Newly created files still need time to sync.

### Git temporary-file cleanup, 27 October

- The earlier operation removed 15 verified Git garbage entries, totalling 12.18 GiB: 13 temporary pack/object entries and two orphan index files.
- Files were first moved into a temporary quarantine. Recorded Git connectivity checks passed before and after; HEAD stayed `7e3ad25df1bbc93638ea7cf0b0edcadd9f3fc637`. The quarantine was then permanently deleted.
- Valid Git objects, project code, datasets and experiment checkpoints were preserved according to that operation's record.
- Some garbage entries subsequently reappeared. The cause was not established. In particular, `tmp_pack_ust4Im` was later present with logical size 7,850,366,149 bytes but zero allocated local blocks. Do not count its displayed logical size as occupied disk space. No further garbage deletion was performed in the online-only operations below.

### First online-only release, 28 October

Finder's **Remove Download** action was used on:

- `audit/`: previously about 136 GiB allocated locally.
- `experiments/`: about 45 GiB.
- `checkpoints/` inside STEGO: about 46 GiB.
- `logs/`: about 2.7 GiB.

The cloud copies were retained. Local usage reduced to small placeholders or residual files. Available disk space increased from about 151 GiB to 381 GiB. No source-file edits were made by this operation.

### Second online-only release, 28 October

Finder's **Remove Download** action was requested on these uploaded folders:

- The separate My Drive `checkpoints/`: previously 5.2 GiB locally; verified down to 44 KiB.
- `src/pytorch_data_dir/`: 4.3 GiB; verified down to 180 KiB.
- `Dataset/`: 4.2 GiB; verified down to 200 KiB immediately after release.
- `external_data/`: 1.2 GiB; verified down to zero allocated bytes.
- `src/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224/`: 747 MiB; verified down to zero allocated bytes.
- `models/`: 719 MiB; verified down to zero allocated bytes.
- `src2/runs/`: 638 MiB. It initially remained local despite repeated requests, including requests on its three child run folders. During subsequent handoff verification, `src2` as a whole measured about 9 MiB, consistent with later release of most of that content. Individual run contents were not rehashed.

Before these actions, the inspected folder metadata reported uploaded=true, uploading=false and no unresolved conflicts. No matching training process appeared in the process check.

Available disk space subsequently measured about **394 GiB**. This is a rounded filesystem snapshot, not a guaranteed permanent saving: opening cloud files downloads them again, and APFS snapshots/shared blocks affect recovered-space totals.

### State retained locally

Git metadata, source code, configurations and the existing Python environment were not deliberately evicted. At handoff verification `.git` used about 17 GiB and `.venv-crf` about 961 MiB. Some online-only reports were downloaded again to prepare this document; this is expected.

No training, feature extraction, cache generation, dataset transformation, checkpoint modification, package installation, Git push or commit was performed as part of these online-only operations or this handoff.

## 3. How cloud storage works here

**Remove Download** releases the local file content while retaining its Drive entry and cloud content. Opening the file normally downloads it. An internet connection and a working Google Drive login are therefore required for cloud-only files.

To prepare a task:

1. Locate its specific data, weights, caches and results in Finder.
2. Use the available **Download Now**, **Make Available Offline**, or equivalent Drive offline-access command on the required folders.
3. Wait for downloading to finish before launching a large job. Partial availability can cause timeouts or long stalls during hashing and array loading.
4. After the job, wait for new outputs to upload before using **Remove Download** on them.

**Move to Bin/Trash is different: it can delete the Drive copy too.** Do not use it to reclaim the local space occupied by a cloud-backed project.

The Drive project and its old-path symbolic link are the same files. Deleting through either path affects the same project. `PROJECT_MAP` is also largely symbolic links, not duplicate data. Do not delete targets because they appear twice in navigation.

Opening arrays, computing SHA-256, reading reports, `git` content checks, full-text searches and recursive copies can download substantial content. Start with targeted reads. `du -sh PATH` measures allocated space; `ls -lh` displays logical size and can show gigabytes for a file using zero local blocks.

The Drive log is at:

```text
/Users/navneetbavineni/Library/Application Support/Google/DriveFS/Logs/drive_fs.txt
```

It contains multiple account/domain snapshots. Match the relevant account/domain and timestamps; a zero queue for another account does not establish that this project's sync is complete.

## 4. Which files to read for each task

- Project navigation: `README.md`, `PROJECT_MAP/README.md`, `PROJECT_MAP/FILE_GUIDE.md`. The map is a descriptive linked view; execute scripts at their original paths.
- Packaged optimized CT P1, seed 0, N2 only: `src2/README.md`, then `src2/configs/pipeline.yaml` and the relevant stage config.
- Historical extracted optimized evaluator: `optimized_p1_pipeline/README.md`. It explicitly describes path dependencies and result-attribution limitations; it is not a portable replacement for the project.
- Historical method audit: `audit/AUDIT.md` top-level final report. Do not dump its enormous inventory appendix.
- Decisions and fixes: `audit/DECISIONS.md`, `audit/FIXES.md`, `audit/FIXES2.md` through the later numbered fix reports that actually exist.
- Feature/collapse diagnostics: `audit/DIAG.md`, `FORENSICS.md`, `BASELINE.md`, `FINAL_BASELINE.md`, `PAIRS.md`, `SELECTIVITY.md` and `preflight/`.
- Frozen-feature CT work and naming: `audit/improve/`, `audit/improve2/`, `audit/final_pipeline/`, `audit/final_pipeline_n3/`, `audit/naming/`.
- P1 experiments: `experiments/stego_colocated/` and `audit/colocated/`; use the run's own config, completion record and hashes.
- MRI investigations: `audit/mri/`, followed by the relevant declared round. These are distinct from the CT-only `src2` package.
- Dense text-map V3/V3.1 and external readiness: `audit/round6_mri/`, `round7/`, `round8/`, `round9/`, `round10/`, `round11/`. Read each declaration/freeze/report before executing anything. Their scientific completion and external readiness were not re-audited for this handoff.
- Original/adapted research source: `src/`. Its historical defaults are not interchangeable with `src2` or a sealed experiment configuration.
- Windows guidance: `SETUP_WINDOWS_DELL_G15.md`, `WINDOWS_COMMANDS.md`, `environment-windows.yml`, `requirements-windows.txt`. These are existing documents, not newly tested instructions.

No single directory represents every experiment. P1 adjacent-slice training, feature-kNN comparison, frozen-feature K-means, MRI naming and V3 dense text maps are different pipelines. Never transfer a metric, checkpoint or configuration between them without verifying provenance.

## 5. Verified CT `src2` contract

The following was read from the current `src2/README.md`, configs and source; no model was executed for this handoff.

- CT only, seed 0; HU window [-150,250]; native 512x512; original orientation, no new flips or slice-spacing resampling.
- Intensity-based square body crop with 5% margin each side; input 448; BiomedCLIP normalization once; frozen final-block normalized patch tokens with CLS removed; direct 28x28x768 grid.
- Training uses the full 768-to-70 linear branch plus 768-to-768-to-70 nonlinear branch with dropout. Optimized inference uses only the nonlinear branch without output L2 normalization. These are explicitly different computations.
- K=8, train-only K-means, n_init=3, max_iter=100, Lloyd, tol=0.0001.
- N2 only: HU>-500 body mask, opening radius 5, largest component and hole fill. Candidate cluster centroid x<0.5, y<0.6; mean HU in [40,180]. Select largest body-patch area. No candidate means empty prediction.
- Refinement: soft assignment, inverse crop, guided filter size 25 and epsilon 0.01, threshold 0.30, largest 8-connected component, hole filling, disk-radius-3 closing.
- Default P1 training: 500 batches, batch size 16, Adam LR 0.0005, no scheduler. Weights self/partner/random=0.67/0.25/0.63. Shifts=0.794418/0.8869667053222656/0.797651. Default partners are adjacent slices; the separate kNN config switches pairing.
- `src2/configs/*.yaml` are JSON-formatted YAML read with `json.loads`. Keep valid JSON syntax. Stage configuration overrides replace whole top-level sections.
- Training and fitting close labels; evaluation writes and hashes predictions before opening the scoring-mask array. Parameters were informed by development work; this does not make development metrics independent test estimates.

Do not confuse these threshold/filter parameters with historical F1 or V3 parameters in other rounds.

## 6. Prepare a task on this Mac

Start in the authoritative folder:

```bash
cd '/Users/navneetbavineni/Library/CloudStorage/GoogleDrive-navneetbavineni@gmail.com/My Drive/STEGO'
pwd
git branch --show-current
git rev-parse HEAD
git status --short --untracked-files=no
df -h .
```

Git identity read on 28 October:

- Branch: `final-pipeline-n3`.
- HEAD: `7e3ad25df1bbc93638ea7cf0b0edcadd9f3fc637`.
- `origin`: `https://github.com/Krin8/Stego-Chaos.git`.
- Other configured remotes: `samvk` = `https://github.com/samvk12/Stego_work`; `stego` = `https://github.com/Krin8/stego.git`.

Remote configuration is not proof that the current working tree, untracked reports or bulky artifacts are on GitHub. No network comparison or push was performed. A full `git status --short` scan was slow during verification; prefer the restricted status above for an initial check, then inspect only needed untracked directories. Do not discard existing changes.

Choose an existing Python environment only after checking its imports. `.venv-crf/bin/python` points through Python 3.11 to Homebrew; `src2/requirements-tested.txt` records a different historical Python 3.14 environment. The environment was not validated by this handoff. Do not assume they are identical.

```bash
python3 --version
python3 -c 'import torch, numpy, scipy, sklearn, pydicom, open_clip; print("Imports OK")'
```

If those imports fail, resolve the environment before running; do not blindly install or upgrade into an existing research environment. On another computer, check absolute paths embedded in image records and metadata as well as config paths. Preserve sample order and geometry.

## 7. `src2` inputs to download before running

The shared config identifies:

- Checkpoint: `src2/checkpoints/p1_seed0.pt`.
- Image records: `audit/naming/image_records.json`.
- Frozen features: `audit/improve/B2_448_features.npy`.
- Metadata: `audit/improve/metadata.json` and `audit/improve/B2_448_extract.json`.
- Train geometry: `audit/scratch/crosspatient/train_records.json`.
- Split: `src2/configs/chaos_splits_v2.json`.
- Backbone: `src/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224/`.
- Scoring only: `audit/improve/scoring_masks_native.npy`.

Download the image/DICOM files referenced by those records for the task. Cached-feature training does not automatically rebuild features. New-image inference does require the backbone. Evaluation needs scoring masks only after prediction sealing. Keep original datasets, caches and checkpoints intact.

## 8. Commands for the CT package

These are existing entry points checked against the current documentation/source. They were NOT executed for this handoff. Confirm input availability and environment first. Existing output directories are protected; use NEW output names.

Read-only help:

```bash
python3 -m src2.fit_clusters --help
python3 -m src2.eval_segmentation --help
python3 -m src2.visualize_segmentation --help
python3 -m src2.demo_segmentation --help
```

### Existing P1 checkpoint: fit and evaluate

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 \
python3 -m src2.fit_clusters --output src2/runs/p1_seed0_fit_HANDOFF_NEW

HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 \
python3 -m src2.eval_segmentation \
  --fit-dir src2/runs/p1_seed0_fit_HANDOFF_NEW \
  --output src2/runs/p1_seed0_eval_HANDOFF_NEW
```

The fit can be substantial CPU work. Evaluation saves `raw_clusters.npy`, `N2_hard.npy`, `N2_refined.npy`, `prediction_manifest.json`, then `metrics.json`. Metric JSON values are fractions; multiply by 100 for percentages. Distinguish pooled pixels, mean slice scores and patient means. Read `src2/metrics.py` for denominator and empty-mask conventions.

For visualization, create a NEW copy of `plot_config.yaml` with `evaluation_dir` pointing to that new evaluation and a new `output`; then run `python3 -m src2.visualize_segmentation --config /path/to/new_plot_config.yaml`. Do not leave it pointing to a different experiment.

### New CT inference

Use a NEW demo-config copy whose `fit_dir` identifies the intended saved fit:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 \
python3 -m src2.demo_segmentation --config /path/to/new_demo_config.yaml \
  --input /path/to/flat_CT_folder --output src2/runs/new_CT_predictions_HANDOFF_NEW
```

The documented input is a flat folder of DICOM or compatible windowed uint16 PNG slices; arbitrary 8-bit/RGB PNGs are rejected. Native outputs include clusters, hard/refined mask PNGs, filled overlays and a manifest. No annotations are required for inference.

### Fresh training, only when explicitly requested

Check for other training processes first. Do not terminate an unfamiliar process without verifying it and receiving authorization. The trainer also checks overlap and holds a lock.

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 \
caffeinate -i python3 -m src2.train_segmentation \
  --config src2/configs/train_config.yaml \
  --output src2/runs/p1_seed0_training_HANDOFF_NEW
```

For the feature-kNN comparison, use `train_knn_config.yaml` instead and a distinct output name. It remains a separate experiment. These are 500-batch runs. Training monitors every 50 batches; it records collapse detection but does not implement a new automatic early-stop policy. At ten batches, a projected runtime above 90 minutes raises an error.

A new checkpoint does NOT replace the inference checkpoint. Create a new shared config with that checkpoint's path and digest from the new completion record, then new fit/evaluation/visualization configs using it. Refit clustering and N2 for that checkpoint. Never mix a new checkpoint with an old fit.

Training output includes `resolved_config.json`, `train.jsonl`, monitoring/completion records, `final.pt` and correspondence metadata. The checkpoint serializes optimizer/RNG state; the documented interrupted-run policy is to restart in a fresh output directory.

## 9. Verification and scientific claim boundaries

- This document records maintenance and points to workflows. It does not establish a new IoU, Dice, external result, checkpoint equivalence or full-run reproducibility.
- `src2/README.md` explicitly says the previously discussed 83.92% optimized score was not newly established by packaging. Attribute any result using its own config, checkpoint digest, fit, prediction seal, split and metric aggregation.
- N2 naming uses image anatomy/intensity. Hungarian, majority/subset oracle mappings and N1/N3 are different routes. Do not describe a label-assisted evaluation as label-free naming.
- Guided filtering and morphology change predictions; they are post-processing, not the metric definition.
- Development labels informed previous choices. Preserve the phrase used in later freezes: **label-free inference with label-assisted development choices**.
- Preserve sealed predictions/manifests. A change requires new output directories and the appropriate declared/sealed procedure, not editing an old experiment.
- This handoff did not access external cohort pixels or score any data. Availability/completeness of external cohorts is UNVERIFIED here.

## 10. Safe maintenance and common problems

- **File seems missing or hangs:** check Drive login, sync/download status and the original target of any symbolic link. Restore only the inputs needed for the task. Do not regenerate caches as a first response.
- **Output already exists:** choose a new directory/config. Do not delete previous results to satisfy an output guard.
- **Digest/identity mismatch:** stop and verify checkpoint, centres, preprocessing, ordering and metadata as one matched set. Do not bypass guards.
- **Wrong results:** verify pipeline variant and metric aggregation before comparing scores. Raw clusters, named binary masks and refined masks are different outputs.
- **Space grows again:** accessing cloud files rematerializes them. After sync completes, use Finder Remove Download on completed artifacts again.
- **Git temporary packs reappear:** inspect active Git processes and allocation first. Never delete valid packs or run destructive Git reset/clean commands for storage cleanup.
- **Copying to another machine:** a Git clone alone does not contain the complete data/artifact collection. Obtain Drive access, restore necessary artifacts and explicitly resolve embedded absolute paths. A copied Python virtual environment is not guaranteed portable.
- **Finder automation:** it initially lacked Accessibility permission. Once permitted, AppleScript/System Events could use Finder's Action > Remove Download. Folder selection needed checking; transient selection/menu failures caused safe stops. No Move to Bin action was used. macOS `fileproviderctl evict` did not work on this system; do not assume that command released files.

## 11. What the next person should record

For every task, save the objective, date/time, branch/commit and dirty state, exact commands, resolved config, environment versions, input identities, output paths and hashes, verification result and limitations. Include whether labels were read and for what purpose. Record errors rather than silently substituting another checkpoint, split, prompt, parameter or method.

Current documentation task: created this file only. Existing project source and experiment artifacts were not edited. This file has not been committed or pushed as part of this task; let Drive finish uploading it before relying on remote recovery.
