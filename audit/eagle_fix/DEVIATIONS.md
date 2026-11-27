# EAGLE fidelity audit — Phase A

Status: Phase A complete; bounded head-training experiments have not started. Existing source and artifacts are unchanged. This is an implementation audit against the locally available source, not a claim to reproduce the paper's reported benchmark.

## Provenance and strongest findings

The local `/Users/navneetbavineni/Downloads/EAGLE-main/` copy has byte-identical `modules.py`, `eigen_modules.py`, `train_segmentation_eigen.py` and the COCO-Stuff configuration to `src_eagle/vendor`. Their four SHA-256 comparisons are recorded by `phase_a.py` in `phase_a_measurements.json` (JSON key `local_upstream_comparison`). Vendor provenance pins commit `5f2976c4fce2f183d94d2ab3c4e12d66fceed61c`. The extra local loader/utils/DINO files are hashed separately in `phase_a_provenance.json`; the download has no independently verified repository history, so their identity to that exact commit is **UNVERIFIED**.

**The color scaling and the factor 3.5 were inherited from upstream, not invented by the CT adapter.** The upstream loader returns ImageNet-normalized tensors and its active color RBF divides those by 255. Our adapter likewise divides BiomedCLIP-normalized tensors by 255. Thus “make the adapter match upstream” would not repair the nearly constant color matrix. The proposed color experiment is an explicit repair of this inherited functional degeneracy, not a fidelity restoration.

**Upstream does not use image-kNN positives.** Its loader assigns the same `pack[0]` to both `img` and `img_pos`. In our adapter a kNN image supplies `img_pos`, but the positive loss still pairs that image with its own photometric augmentation. Neither implementation computes a correspondence term between the anchor and its neighbouring image. Evidence: local upstream `src_EAGLE/data.py:520`, vendor `modules.py:329`, adaptation `train_segmentation.py:111` and `loss.py:37`.

## Ranked deviation table

“Deviation” compares executable behavior, not comments. “Expected effect” is a mechanism hypothesis unless a measurement is cited.

| Rank / classification | Item | Upstream behavior and evidence | CT behavior and evidence | Deviation | Expected effect / limits |
|---|---|---|---|---|---|
| 1 — confirmed inherited scale degeneracy | Active color input | `utils.py:144,169` applies ImageNet normalization after ToTensor; `eigen_modules.py:221` divides by255, sigma0.1, all-pairs RGB RBF | `src2/preprocessing.py:62` applies BiomedCLIP normalization; `src_eagle/loss.py:13` divides by255, sigma0.1 | No additional /255 deviation; normalization constants intentionally differ | On eight train images mean affinities0.993816–0.996140, nearly a constant graph. This does not establish that repairing it improves segmentation. |
| 2 — matches upstream; CT calibration hypothesis | Negative shift | `modules.py:258` uses `b−=3.5*(mean A+mean C−shift_bias)`; configuration57–58 sets3.5/0 | Same selected upstream class, `reference.py:37`, config `eagle.shift_value=3.5` | N | With saved final codes, shift1.873415–2.144553 exceeds every measured A (maximum1.391295), zero attraction. Code-dependent shift remains differentiable. Fixed q90 changes this expression, including removal of its code-dependent derivative. |
| 3 — adaptation choice | Which positive image | Local upstream `data.py:520` sets `img_pos=img`; no neighbour lookup | Uniform among top7 of30 image neighbours, `train_segmentation.py:111` | Y | Changes the image sampling distribution and overlap of positive/negative image sets. It is not an anchor-to-neighbour positive correspondence objective. No new pairing arm is added to the budget. |
| 4 — matches actual objective | Positive correspondence | Positive augmented image versus its own original, `modules.py:329`; independent121 coordinates per view, full121×121 pair matrix | Exact same function | N | No hard positive class/geometry labels; no diagonal-only pair assumption. |
| 5 — matches backbone-tap recipe; backbone adaptation | Keys, blocks, CLS and normalization | DINO last three raw attention-key blocks; CLS excluded, concatenate, `modules.py:94–121`; local `dino/vision_transformer.py:225` returns every block despite unused `n` argument | Frozen BiomedCLIP blocks9/10/11 zero-based, raw keys, CLS excluded,2304 channels, `backbone.py:17–35` | Y backbone, N tap recipe | Default upstream ViT-small yields1152 channels; ViT-base yields2304. No final-token norm/projection should be inserted into this key path to claim fidelity. Affinity L2-normalizes sampled keys, not the head's raw inputs. |
| 6 — adaptation choice | Head dimensions | Conv(D→512)+Conv(D→D)→ReLU→Conv(D→512), `modules.py:65–82` | Same structure, D2304, `modules.py:14–17` | N structure; Y versus default D1152 | Much larger first hidden convolution than upstream small backbone; capacity/cost change follows backbone width. |
| 7 — stochastic implementation difference | Dropout | Independent Dropout2d0.1 for raw-token and key branches, plus returned features, `modules.py:127–141` | Dropout0.1 on both key branches and returned keys only, `modules.py:23` | Y RNG consumption, N marginal key dropout | Unused raw-token branch removed, so not bit-identical upstream RNG draws. Control replay targets the existing CT implementation. |
| 8 — matches affinity/weights | A, C and weights | `modules.py:258–284`: cosine A, row centering then restored global mean; cosine C clamped[0,.8]; `b+=abs(mean A−mean C)`; positive0.25,negative0.63; five negative permutations | Same upstream functions/weights via `reference.py`; `loss.py:38` | N | Mean-restored A may exceed1; measured maximum1.391295 is not a cosine-normalization bug. Positive self/intra weight1 exists in upstream YAML but no separate intra term is executed. |
| 9 — matches graph; numerical safeguards | Eigen construction | `eigen_modules.py:206–219,266–299`: raw-code Gram clamped≥0/max plus color/max; symmetric normalized Laplacian; first4 eigenvectors, dropfirst→3 cue channels | Same graph, direct equivalent normalization, degree/max clamps, CPU `eigh`, `loss.py:16–28` | Numerical/backend Y; graph N | Semantic graph is **not** per-patch-L2 cosine: it is raw-code Gram with global max scaling. CPU solve and nonzero-degree guards avoid MPS limitations. |
| 10 — tiny edge-case deviation | Eigenvector sign convention | Global sign flip only when .5<positive fraction<1, `eigen_modules.py:167` | Global sign flip whenever positive fraction>.5, `loss.py:26` | Y, all-positive edge only | Eigenvector signs/subspaces can differ numerically across backends. Importance on CT remains UNVERIFIED; no extra arm. |
| 11 — consistent image association; inaccurate old comment | Image supplied to spectral cue | Uses anchor image for both original and blurred view, `train_segmentation_eigen.py:214,223`; anchor=positive in upstream loader | Uses actual partner image and actual blurred partner, `loss.py:40–43` | Y for augmented color view | Original anchor is **not unrelated** in upstream; the adaptation's comment claiming otherwise ignores the upstream loader. Our partner association is internally coherent. |
| 12 — matches cue size | Cue labels |4 eigenvectors→3 channels→32 online spectral cue classes, config33–34; training87–88 | Same4/3/32, `modules.py:18–19` | N |32 are pseudo-object cue classes, not the8 final semantic clusters. |
| 13 — adaptation / equivalent medoid selection | Object cue contrast | Prototype mode computes present-object Euclidean medoids, temperature.07, local/global mix.7, `modules.py:470–522` | Chunked medoids, same present-object formula; discarded unused persistent prototype graph, `reference.py:58` | Y implementation; intended N present-medoid objective | Saves memory; tiny floating summation/tie differences possible. Semantic key-Gram weights normalized along dimension1 are inherited. |
| 14 — matches weights | Head objective | Eigen losses averaged + (1−m)correspondence + m*(.85 local+.85 augmented), `train_segmentation_eigen.py:242` | Same, `loss.py:54–62` | N | After transition, correspondence weight is multiplied by.1. No separate reconstruction, alignment or CRF loss is active. |
| 15 — adaptation / timing unverified | m schedule | m=min(step>200,.9), `train_segmentation_eigen.py:63,195`; step is Lightning global_step with multiple optimizer steps | m=0 through batch200, .9 from201, `loss.py:54` | Units Y / historical exact factor UNVERIFIED | Upstream Lightning version is unpinned (`environment.yml`); cannot assert equivalent batch transition. Deliberately unchanged in this bounded round. |
| 16 — mostly matches optimizer | Adam and scheduler | Main/projection.0005, cue.00005, probe.005, linear.001; separate Adam optimizers. StepLR on probe constructed anew every batch, training146/270 | One Adam with equivalent parameter groups, no supervised linear optimizer; no scheduler | Y structure; no evidence of missing effective main LR schedule | Synthetic reconstruction for60 iterations leaves probe LR.005 (`phase_a_measurements.json`). This test is on current Torch, not a reproduction of unpinned historical Lightning. |
| 17 — adaptation choice | Batch/budget/backend | Default batch32,10000 global steps, GPU/DDP, config15–17 | batch16,5000 batches original; MPS+CPU eigensolve | Y | Noise, optimizer-step units and wall time differ. This round fixes batch16 and caps control/candidates at2000; no unannounced rescaling. |
| 18 — adaptation choice | Resolution/crops | Default224/patch8→28×28 train grid; five pre-crops ratio.5, center crop; nearest input resizing (`utils.py:180`); val320→40×40 | Native512 HU-windowed body crop,448/patch16→28×28; bilinear antialias, `src2/preprocessing.py` | Y frames/pixels; N train grid size | The provided upstream config is not80×80. Matching grid does not match field of view. Existing CT geometry remains fixed. |
| 19 — adaptation choice | Image-kNN definition | Local upstream loader has no neighbour cache or kNN selection | Mean of normalized final-block768-D tokens, image-level L2, cosine, self-excluded stable sort,30 neighbours/top7 uniform; `src2/correspondence.py:11–36` | Y | Neighbour descriptors are final output tokens while the loss teacher is concatenated keys. This changes which images populate own-augmentation positives. |
| 20 — adaptation choice | Semantic classes / readout | COCO27 + extra5 =32 online clusters; detached supervised linear27-class probe, Hungarian evaluation, `training.py` equivalent `train_segmentation_eigen.py:90–111,256–267` |8 online clusters, no linear probe/labels; final full-head L2 codes→offline train-onlyK8→N2 | Y | Required CT evaluation change; online probe is detached and does not supervise the head. Oracle train200 mapping is diagnostic, not deployable naming. |
| 21 — adaptation choice | Augmentations | Local `data.py:531` applies photometric Gaussian blur to normalized own image. Supplied geometric augmentation is stored but not applied by `__getitem__`. | Blur3,p.5,sigma[.1,2], no geometry, `data.py:28` | N effective blur family; Y RNG implementation | Do not describe upstream as applying geometric alignment merely from caller arguments. |
| 22 — adaptation choice | Inference/refinement | Online cluster probe / natural-image evaluation and optional CRF; source train validation path | OfflineK8/N2, body inverse, guided/morphological refinement; `fit_clusters.py`, `eval_segmentation.py`, CT config | Y | Hard control previously reproduced native reference70.8970; no new validation access in this round. Refinement must be frozen separately from hard mapping. |

Paths in upstream columns without a prefix refer to `src_eagle/vendor/`, except explicitly local `utils.py`, `data.py`, and `dino/vision_transformer.py`, which live under `/Users/navneetbavineni/Downloads/EAGLE-main/src_EAGLE/`.

## Measured color inputs (eight fixed train anchors)

Producer: `phase_a.py`; complete ranges and quantiles: `phase_a_measurements.json`, key `color_train8`. Input is the actual cached CTImages-normalized448 tensor. Bilinear downsampling to28 precedes channel-last reshape and division255. Across these eight images, tensor extrema are −1.792263 and2.145898; after /255 extrema are approximately−.007029 and.008415. These are not uint8 values, and the code does not undo normalization first.

| Global train row | Mean off-diagonal RGB distance after /255 | Mean color affinity |
|---|---:|---:|
|1206|0.00653924|0.99613959|
|236|0.00756648|0.99478799|
|29|0.00823399|0.99410665|
|1521|0.00841044|0.99405658|
|1255|0.00752000|0.99520475|
|648|0.00792159|0.99381638|
|1491|0.00791137|0.99446803|
|1611|0.00615189|0.99528688|

For comparison, upstream normalized ImageNet inputs from an RGB[0,1] tensor span channel bounds[−2.1179,2.6400] before /255 (algebra from `utils.py:144`, not a measurement on natural images). Neither actual upstream nor CT adapter feeds raw[0,1] directly to this RBF. The color experiment's inverse-normalized unit-window input and measured sigma0.2166289985 are a declared new correction hypothesis.

## Measured random-pair affinity and calibrated shift

Producer: `phase_a.py`; seed20261031,200 train anchors, stored random non-self train partners, batches16 with final8,11×11 independently sampled coordinates, no dropout. The existing upstream helper is executed with only its return expanded to expose A/C/b; its loss agrees exactly (maximum absolute error0).

| Quantile | A |
|---|---:|
|minimum|−0.11536002|
|1%|0.10671543|
|5%|0.23866062|
|25%|0.41404954|
|50%|0.55048466|
|75%|0.69313353|
|90%|0.80118757|
|95%|0.85288912|
|99%|0.93687975|
|maximum|1.39129496|

Mean A=.55075586. With the previous final head, dynamic b−=1.87341464–2.14455271 across batches; every batch has0 attraction. Fixed q90=.8011875748634338 gives exactly10% attraction in this calibration sample. This is not proof the original objective mathematically collapses or that the replacement improves segmentation. Positive shifts and every loss weight remain unchanged in the proposed negative-only arm.

## Boundaries / corrections to earlier interpretation

- No validation labels were opened for Phase A. The existing cached image/features contain mixed splits, but only explicitly asserted train rows supplied these measurements. Hashing image/feature caches does not access masks.
- A prior phrase “wrong color normalization introduced by the adaptation” would be inaccurate: it is inherited. Likewise “upstream kNN anchor-positive training” is false for the local supplied implementation.
- No new confirmed adapter bug warrants replacing the declared color/negative tests. The neighbour substitution and m unit change are real deviations but cannot be assigned causal blame without an additional experiment; none is added beyond the budget.
- The first `phase_a.py` attempt completed image measurements but failed in a synthetic scheduler test because it tried backward inside no_grad. The synthetic test was corrected to supply a dummy gradient; the entire Phase A script reran. No model training, labels or selection occurred. Both attempts are in `command_outputs.txt`.
- Historical upstream runtime behavior, natural-image color statistics, and whether any bounded correction beats the baseline remain **UNVERIFIED**. Training and validation conclusions are not inferred from this fidelity audit.
