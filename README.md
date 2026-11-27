# STEGO: label-free CHAOS CT liver segmentation

This repository contains the STEGO-based research code for label-free liver
segmentation on the CHAOS CT dataset. The main route uses a frozen BiomedCLIP
image encoder, a trained STEGO head, train-only clustering, anatomical cluster
naming, and mask refinement. It also contains the original STEGO route, the
optimized `src2` route, the independent `src_eagle` experiment, diagnostics,
and reports.

The new home for this project is:

<https://github.com/Krin8/STEGO_1>

This README is the setup guide for a fresh laptop. It assumes a clean clone and
that large research assets are stored separately from Git.

## 1. What is in the repository?

Start with the route that matches your goal:

| Path | Purpose |
| --- | --- |
| `src/` | Original STEGO/CHAOS implementation, dataset utilities, model downloaders, and legacy scripts. |
| `src2/` | Selected optimized P1 implementation. This is the recommended route for reproducing the packaged CT pipeline. |
| `src_eagle/` | Separate EAGLE + BiomedCLIP experiment. It is not the same method as `src2`. |
| `PROJECT_MAP/` | Role-based map of the historical source, experiments, diagnostics, reports, and artifacts. |
| `audit/` | Research provenance and evaluation material. Some large run outputs are intentionally external. |
| `experiments/` | Locked experiment configurations and supporting code. |
| `environment-windows.yml` | Conda environment for Windows/NVIDIA. |
| `requirements-windows.txt` | Pip requirements for Windows/NVIDIA or a general Python virtual environment. |
| `setup_windows.ps1` / `setup_windows.bat` | Automated Windows setup helpers. |
| `verify_windows_setup.py` | Dependency and GPU diagnostic script. |
| `SETUP_WINDOWS_DELL_G15.md` | Detailed Windows/Dell G15 notes. |
| `WINDOWS_COMMANDS.md` | Short Windows command reference. |
| `PROJECT_HANDOFF.md` | Current project handoff and state notes, when present. |

The three segmentation routes must be kept separate when reporting results:
the saved P1 experiment, the branch-only optimized P1 evaluator, and EAGLE use
different heads, losses, or features. A result from one route must not be
described as a result from another.

## 2. Hardware and software requirements

The code runs on CPU, but training and BiomedCLIP extraction are much faster
with a GPU.

Recommended baseline:

- 64-bit Python 3.11 (Python 3.10 also works for most scripts).
- Git.
- 16 GB RAM minimum; 32 GB or more is preferable.
- An NVIDIA GPU with 8 GB or more VRAM for Windows/Linux CUDA work, or an Apple
  Silicon Mac for the MPS-compatible EAGLE experiment.
- At least 100 GB free disk space for the code, CHAOS data, BiomedCLIP weights,
  feature caches, and experiment outputs. The full local working directory can
  be much larger because feature caches are several gigabytes.

Do not install Python 3.13 unless you have checked that the required PyTorch
and scientific-package wheels are available for your platform.

## 3. Clone the new repository

Open a terminal in the folder where you keep projects:

```bash
git clone https://github.com/Krin8/STEGO_1.git
cd STEGO_1
git status
```

The expected result of `git status` is a clean working tree. If GitHub asks for
authentication, sign in with your normal GitHub account or configure an SSH
remote of your choice.

## 4. Create the Python environment

Use one of the following methods. Do not mix a Conda environment and a venv in
the same terminal session.

### Option A: Windows with NVIDIA GPU (recommended)

Install the current NVIDIA driver first. Then use Miniconda or Anaconda:

```powershell
conda env create -f environment-windows.yml
conda activate stego
python verify_windows_setup.py
```

If the environment already exists:

```powershell
conda env update -f environment-windows.yml --prune
conda activate stego
```

The convenience script performs the same setup:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\setup_windows.ps1
```

The batch version is available from Command Prompt:

```bat
setup_windows.bat
```

### Option B: Windows/Linux/macOS with Python venv

Create the environment from the repository root:

```bash
python3.11 -m venv .venv
```

Activate it:

```bash
# macOS/Linux
source .venv/bin/activate

# Windows PowerShell
.\.venv\Scripts\Activate.ps1

# Windows Command Prompt
.venv\Scripts\activate.bat
```

Upgrade packaging tools:

```bash
python -m pip install --upgrade pip setuptools wheel
```

Install PyTorch for your hardware before the remaining requirements. For an
NVIDIA CUDA 12.1 installation:

```bash
python -m pip install torch torchvision torchaudio \
  --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements-windows.txt
```

For a CPU-only or Apple Silicon environment, install the PyTorch build listed
by the official PyTorch selector for that operating system, then run:

```bash
python -m pip install -r requirements-windows.txt
```

`opencv-contrib-python` is required. If both OpenCV variants are installed,
remove the regular package before reinstalling the contrib package:

```bash
python -m pip uninstall -y opencv-python opencv-python-headless
python -m pip install --upgrade opencv-contrib-python
```

## 5. Verify the installation

Run the platform diagnostic:

```bash
python verify_windows_setup.py
```

The script checks Python, PyTorch, CUDA when available, OpenCV `ximgproc`,
BiomedCLIP files, and the project dependencies. CUDA being unavailable is
acceptable for a CPU-only machine, but it will make training slow.

Run the lightweight `src2` tests after the dependencies are installed:

```bash
PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s src2/tests -v
```

On Windows PowerShell, the environment variable form is:

```powershell
$env:PYTHONDONTWRITEBYTECODE = "1"
python -m unittest discover -s src2/tests -v
```

The real BiomedCLIP smoke check needs the local model and image inputs, so run
it only after the external assets in the next section are available:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  python -m src2.tests.smoke_backbone
```

## 6. Install the external research assets

Large or machine-specific assets are deliberately not part of the Git clone.
This prevents a fresh checkout from becoming tens of gigabytes and avoids
committing medical images or private local paths.

You need the following before running the full `src2` fit/evaluation route:

1. The CHAOS CT images and annotations.
2. The local BiomedCLIP model directory.
3. The ordered image records and split metadata referenced by the configs.
4. The 448-pixel feature cache and scoring masks, or a fresh feature extraction
   that recreates them.
5. The inference checkpoint. `src2/checkpoints/p1_seed0.pt` is included when
   available in the checkout; newly trained checkpoints belong under an
   ignored `runs/` directory.

### 6.1 CHAOS data

Obtain the CHAOS dataset through its official distribution and keep the local
directory outside Git if possible. The legacy downloader and preprocessing
helpers are in `src/download_datasets.py`, `src/chaos.py`, and
`src/chaos_preprocessing.py`.

The existing configs expect the frozen cohort records to describe the original
image order and native geometry. Do not change patient ordering, orientation,
or crop geometry while copying the data to the new laptop.

### 6.2 BiomedCLIP

The local directory expected by the default configs is:

```text
src/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224/
```

With internet access, download the model files with:

```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download('microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224', local_dir='src/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224')"
```

For an offline laptop, copy that complete directory from the old machine. Do
not rename the files; the code performs strict local loading and records the
expected backbone digest.

### 6.3 Copy or regenerate the frozen records and caches

The default `src2/configs/pipeline.yaml` is the authoritative list of inputs.
Review its `paths` section before starting. In the current package the paths
include:

```text
audit/naming/image_records.json
audit/improve/B2_448_features.npy
audit/improve/metadata.json
audit/improve/B2_448_extract.json
audit/scratch/crosspatient/train_records.json
audit/improve/scoring_masks_native.npy
src2/configs/chaos_splits_v2.json
```

The JSON metadata files are small enough to keep with the project when they are
available. The feature cache and scoring masks are large and should be copied
from a trusted backup or regenerated. If the paths on the new laptop differ,
edit only the path values in a separate local config and keep the original
configs unchanged. Paths may be absolute or relative to the repository root.

To create a new feature cache instead of copying the old one:

```bash
python -m src2.extract_features --output src2/runs/new_feature_cache
```

Then point a copied pipeline config at the new feature and metadata files. Do
not overwrite the existing cache or a previous run directory.

## 7. Run the recommended `src2` pipeline

Run every command from the repository root. Output directories must be new;
the pipeline intentionally refuses to overwrite an existing result.

### 7.1 Use the packaged checkpoint

Fit train-only K=8 clusters and N2 anatomical naming:

```bash
python -m src2.fit_clusters
```

Evaluate the sealed validation predictions:

```bash
python -m src2.eval_segmentation
```

Create plots from the saved arrays:

```bash
python -m src2.visualize_segmentation
```

The default outputs are under `src2/runs/`. They are generated artifacts and
are ignored by Git. Keep a copy of any result that you need for a paper or
handoff, together with its config, checkpoint digest, and manifest.

### 7.2 Segment new CT slices without annotations

Put a flat folder of DICOM or supported PNG inputs on the machine and run:

```bash
python -m src2.demo_segmentation \
  --input /absolute/path/to/flat_CT_folder \
  --output src2/runs/new_CT_predictions
```

The demo needs a completed `fit_clusters` output. It writes native cluster
arrays, hard masks, refined masks, overlays, and a manifest. It does not read
ground-truth annotations.

Inspect preprocessing without writing files:

```bash
python -m src2.preprocess --input /absolute/path/to/flat_CT_folder
```

To explicitly write windowed derivatives into a new directory:

```bash
python -m src2.preprocess \
  --input /absolute/path/to/flat_CT_folder \
  --output src2/runs/new_windowed_CT --write
```

### 7.3 Train a new P1 head (optional)

Training is not required when the packaged checkpoint is available:

```bash
python -m src2.train_segmentation \
  --output src2/runs/p1_seed0_new_training
```

The run is a fresh 500-batch experiment. It does not continue or replace the
packaged checkpoint. For the clean-teacher comparison documented in
`src2/README.md`:

```bash
python -m src2.train_segmentation \
  --clean-teacher \
  --output src2/runs/p1_seed0_clean_teacher
```

After training, create separate fit and evaluation configs that point to the
new checkpoint and use new output directories. Do not edit the packaged
inference config in place.

## 8. Run the independent EAGLE experiment

`src_eagle` is an independent experiment and needs the same external CHAOS and
BiomedCLIP inputs. On Apple Silicon, the approved long-run command is:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 \
PYTHONDONTWRITEBYTECODE=1 caffeinate -i \
  python3 -m src_eagle.workflow
```

Useful checks and individual phases are documented in `src_eagle/README.md`.
The full workflow is long-running and must not overlap with another training
process. Inspect its status file and log before starting another phase.

## 9. Reproducibility rules

- Run from the repository root so relative config paths resolve correctly.
- Keep a separate output directory for every training, fit, evaluation, and
  visualization run.
- Record the Git commit, config file, checkpoint SHA-256, feature-cache digest,
  device, and package versions with every reported result.
- Do not use validation annotations during train-only clustering or naming.
- Do not mix `src`, `src2`, and `src_eagle` checkpoints or feature caches.
- Do not silently change image orientation, patient order, native resolution,
  crop geometry, or normalization.
- Do not commit DICOM files, generated predictions, caches, model weights, or
  local environment folders.

## 10. Common problems

### `ModuleNotFoundError`

Activate the intended environment and install its requirements again:

```bash
python -m pip install -r requirements-windows.txt
python -c "import torch, cv2, open_clip, pydicom; print('imports ok')"
```

### `cv2.ximgproc` is missing

Remove `opencv-python` and install `opencv-contrib-python`, as shown above.

### CUDA is unavailable

Check the NVIDIA driver, confirm that the Python executable belongs to the
environment you installed, and verify the PyTorch build:

```bash
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

The code can run on CPU, but training may take much longer.

### File-not-found errors under `audit/`

The repository does not contain every large cache and run artifact. Check the
`paths` section of the active config and either copy the required artifact from
the old laptop or regenerate it into a new ignored run directory.

### Out-of-memory errors

Lower the batch size in a copied config, reduce DataLoader workers, close other
GPU applications, and use a fresh output directory. Keep the original config
unchanged so the packaged method remains identifiable.

## 11. Moving work between laptops

On the old laptop, save the Git state and the external assets separately:

```bash
git status --short
git log -1 --oneline
sha256sum src2/checkpoints/p1_seed0.pt
```

Copy the CHAOS data, BiomedCLIP directory, feature cache, scoring masks, and
any run directory you need through a secure storage device or private storage.
On the new laptop, clone `STEGO_1`, recreate the environment, copy the assets
into the paths named by the config, and run the verification and smoke tests
before starting training.

If you need to continue a particular experiment, copy its complete run folder
and its resolved config. Never resume a run by changing its output directory or
replacing its checkpoint in place.

## 12. Further documentation

- [Optimized `src2` method and fixed parameters](src2/README.md)
- [EAGLE experiment](src_eagle/README.md)
- [Project map](PROJECT_MAP/README.md)
- [Windows/Dell G15 setup](SETUP_WINDOWS_DELL_G15.md)
- [Windows command reference](WINDOWS_COMMANDS.md)
- [CHAOS data and weights notes](PROJECT_MAP/07_data_and_weights/README.md)

## 13. Data, model, and reporting notes

CHAOS data, BiomedCLIP, and any upstream STEGO/EAGLE code remain subject to
their own licenses and terms. Check those terms before redistributing data,
weights, or generated reports. This repository is research code; historical
validation numbers are not automatically reproduced by a successful install.
Report the exact route, cohort, checkpoint, configuration, and evaluation
manifest with every result.
