# Original STEGO versus our CHAOS CT P1 pipeline

Verified against current source on 2026-10-31. This is a documentation-only
comparison: no training, configuration, checkpoint, cache or dataset is changed.

## Scope and the meaning of “ours”

Primary CT pipeline: the optimized P1 seed 0 checkpoint packaged in `src2`,
trained for 500 batches, followed by offline K=8, N2-only naming and the selected
guided/morphological refinement. The separate `train_knn_config.yaml` comparison
is identified wherever it changes P1. EAGLE in `src_eagle`, frozen-feature-only
baselines, V3/V3.1 dense-text maps, MRI, and per-image label-oracle experiments
are not the primary P1 method.

Original means the STEGO paper `2203.08414v1`, with implementation details from
the reference ledger at [audit/AUDIT.md:257](</Users/navneetbavineni/Library/CloudStorage/GoogleDrive-navneetbavineni@gmail.com/My Drive/STEGO/audit/AUDIT.md:257>). Paper settings and released-code
defaults are distinguished: they are not interchangeable.

**Conclusion:** ours retains STEGO's frozen-feature correspondence-learning
core, but changes more than the backbone and dataset. Positive selection,
inference head, clustering geometry, naming, refinement and scoring all differ.

## 1. Original STEGO: training

```mermaid
flowchart TD
    D["Natural RGB training images<br/>COCO-Stuff / Cityscapes / Potsdam"]
    D --> C["Five half-height/half-width crops<br/>separate crop samples in neighbor population"]
    C --> P["Resize and center crop<br/>train 224; ImageNet normalization"]
    P --> F["Frozen DINO teacher<br/>last spatial activations; CLS excluded"]
    F --> G["Global-average dense features<br/>normalize image vectors; cosine image kNN"]
    G --> N["Precompute image neighbors<br/>sample one of top 7, self excluded"]
    F --> H["Trainable shared head<br/>linear branch + ReLU MLP branch<br/>70-D code; dropout 0.1"]
    F --> FD["Frozen-feature patch cosines<br/>spatial centering and shifts"]
    H --> CD["70-D code patch cosines<br/>clamp negative cosine to zero"]
    N --> K["Cross-image kNN pair<br/>independent sampled positions<br/>all 121×121 spatial pairs"]
    FD --> L["Weighted correspondence objective<br/>self + kNN + random image"]
    CD --> L
    K --> L
    L --> U["Adam updates segmentation head<br/>backbone remains frozen"]
    H --> DET["DETACH codes for independent probes"]
    DET --> CP["Online cosine cluster probe<br/>separate optimizer; no head gradient"]
    DET --> LP["Supervised linear diagnostic<br/>CE on labels; no head gradient"]
```

The three correspondence slots are about image relationships, not three
segmentation classes. A “positive image” does not make every patch pair positive:
the shifted feature affinity still determines attraction versus repulsion.
The linear diagnostic is supervised, but its detached input prevents its labels
from updating the STEGO representation. [E1, E2]

## 2. Our CT P1: preprocessing, feature extraction and training

```mermaid
flowchart TD
    D["CHAOS CT DICOM, native 512×512<br/>patient-level train 16 / validation 4"]
    D --> HU["HU = stored pixel x RescaleSlope<br/>+ RescaleIntercept"]
    HU --> W["Window -150 to 250 HU<br/>clip and linearly scale to 0..1<br/>uint 16-equivalent quantization"]
    W --> BODY["Feature-crop body mask<br/>windowed image greater than 0.05<br/>largest 8-connected component; fill holes"]
    BODY --> C["Square body crop, side × 1.1<br/>zero-pad outside image; save crop geometry"]
    C --> RGB["Repeat grayscale to 3 channels<br/>resize bilinearly to 448<br/>BiomedCLIP mean/std exactly once"]
    RGB --> B["Frozen local BiomedCLIP ViT-B/16<br/>interpolated position embeddings<br/>final block + model final LayerNorm"]
    B --> T["Drop CLS; patch L2 normalize<br/>768 channels, direct 28×28 grid"]
    T --> CACHE["Ordered float32 feature cache<br/>N x784 x768; shared image/geometry identities"]
    CACHE --> H["Training head: both branches<br/>768 to 70 PLUS 768 to 768 toReLU to 70<br/>independent channel-dropout masks, p 0.1"]
    GEO["Image-only patient/series metadata<br/>slices sorted by physical position"] --> P["P1 partner offset drawn uniformly<br/>-2, -1, +1, +2 within same series<br/>invalid boundary draw: skip partner term"]
    CACHE --> P
    P --> PAIR["Use same body-crop relative coordinates<br/>center the full 121×121 affinity matrix<br/>then keep only 121 co-located entries"]
    CACHE --> FD["Frozen-feature cosine fd<br/>reference restored-global-mean centering"]
    H --> CD["Code cosine cd<br/>L 2 normalization inside loss; zero clamp"]
    PAIR --> L["0.67 self + 0.25 P1 partner + 0.63 random<br/>no probe CE, text, reconstruction or CRF loss"]
    FD --> L
    CD --> L
    L --> U["Adam, lr 0.0005, batch 16<br/>500 batches, seed 0, no LR scheduler<br/>only head parameters updated"]
    U --> M["Label-free monitors every 50 batches<br/>code std, cross-image dot statistic<br/>K=8 usage and entropy"]
```

Evidence: preprocessing[E3], backbone/cache[E4], P1 pairs/loss[E5], head and
optimizer[E6]. The stored P1 checkpoint's provenance is in[E13].

Important details:

- The feature-crop threshold 0.05 corresponds to approximately -130 HU under this
  window. It is NOT N2's separate body threshold of -500 HU.
- The square side multiplier 1.1 gives approximately 5% margin on each side of
  the original maximum body extent, subject to pixel rounding.
- CT slice spacing is native: this path performs no 1 mm through-plane resampling.
  Offsets±1/±2 count neighboring slice ranks, not a fixed distance in millimeters.
- Each slice gets its own body frame. Matching crop-relative coordinates is an
  approximate anatomical alignment, not deformable registration.
- The backbone produces 28×28 directly at 448/16. No 14×14-to 28×28 enlargement is
  part of this P1 path. Transformer attention mixes information across tokens.
- The initial patch projection is non-overlapping:16 px kernel/stride 16. This
  does not mean each final token sees only 16×16 pixels; attention is global.
- No text prompt, text encoder output, CLIP pooled image embedding, or visual
  projection into 512-D joint space enters P1 features or its training objective.

## 3. What changes during inference

```mermaid
flowchart TD
    subgraph O["Original STEGO reference inference"]
      OI["New RGB image, evaluation resize/crop<br/>paper evaluation 320"] --> OF["Frozen DINO<br/>full trained linear + nonlinear head"]
      OF --> OA["Reference evaluation:<br/>average original and flipped-back codes"]
      OA --> OC["Learned online cosine cluster probe<br/>K = dataset class count in standard protocol"]
      OC --> OP["Resize class/cluster probabilities<br/>optional Dense CRF refinement"]
      OP --> OR["Predicted cluster IDs"]
      OR --> OH["ONE dataset-level Hungarian alignment<br/>uses evaluation labels; maximizes pixel agreement"]
      OH --> OM["Multiclass mIoU and pixel accuracy<br/>linear-probe scores reported separately"]
    end
    subgraph P["Our optimized CT P1 inference"]
      PI["New CT image: same HU/window/body crop<br/>448 preprocessing and frozen BiomedCLIP"] --> PT["768 x28×28 normalized patch tokens"]
      PT --> PH["NONLINEAR branch only<br/>cluster 2(features), dropout OFF<br/>70-D codes NOT L2-normalized here"]
      PH --> PD["Squared Euclidean distances<br/>to 8 offline training-set centers"]
      PD --> RAW["argmin distance<br/>RAW cluster map C0..C7"]
      RAW --> HARD["N2 hard diagnostic:<br/>selected cluster = liver<br/>other 7 clusters = background<br/>nearest inverse mapping to 512"]
      PD --> SOFT["Soft weights exp(-distance / T)<br/>normalize across 8 clusters"]
      SOFT --> L["Read weight of N2-selected cluster<br/>28×28 liver probability field"]
      L --> F1["Inverse body crop to 512<br/>guided filtering and binary morphology"]
      F1 --> FINAL["Final filled binary liver mask"]
      HARD --> SEAL["Save actual arrays and SHA256 manifest"]
      FINAL --> SEAL
      SEAL --> SCORE["Only now open scoring masks<br/>patient-pooled and mean-slice IoU/Dice<br/>native 512 and secondary 224"]
    end
```

The hard mask and soft/refined mask are **parallel branches**. F1 does not start
from the hard argmin mask in this pipeline. Because a soft probability can be
thresholded after filtering, the final liver mask can include pixels whose raw
argmin cluster was not the N2-selected one. [E7–E10]

## 4. Detailed differences, stage by stage

### 4.1 Task, images and splits

Original: natural RGB multiclass scenes. COCO-Stuff uses 27 semantic classes in
the standard reported setup; K is provided by the dataset class count, not by
the 70-D embedding size. Patient IDs, CT HU and organ-side conventions do not
define the original workflow.

Ours: grayscale axial CT slices; binary liver/background scoring. There are
2,341 slices in 20 patients:1,869 from 16 training patients and 472 from 4 validation
patients. CT validation patients are 5,6,8,30. The loader checks disjoint patient
sets and ordered image/geometry identities. Adjacent-slice metadata is used
only in P1 training; inference is 2D per slice, not a 3D segmentation network.
[E1, E4, E11]

### 4.2 Preprocessing and field of view

Original paper: five crops of half original height/width for the neighbor
population; training short-side resize 224 and center crop; evaluation 320;
ImageNet mean[.485,.456,.406], std [.229,.224,.225]. Paper says bilinear image
resize; the audited reference defaults use nearest image resize, a documented
paper/repository difference. Labels use nearest-neighbor resizing.

Ours: native 512 frame; HU conversion; fixed[-150,250] window; gray replication;
one body-square crop instead of five half-image crops; input 448 for both feature
extraction and inference; zero padding and explicit inverse crop coordinates.
Mean [.48145466,.4578275,.40821073] and std [.26862954,.26130258,.27577711] are
BiomedCLIP's own constants, used once. Secondary 224 means scoring resolution,
not a separate 224 feature extraction in the optimized P1 path. [E1, E3, E4]

### 4.3 Backbone, training history and feature tap

Original: DINO teacher, self-distilled visual pretraining. The paper uses
ViT-Base; the released default YAML usesViT-S/8. Corresponding dense channels
are 768 or 384. Default feature tap is final spatial activations with CLS removed,
not DINOv2, not the optional raw-key path.

Ours: BiomedCLIP ViT-B/16, pretrained by biomedical image–caption contrastive
learning. Whole model is frozen/eval; strict local loading checks missing keys
and weight SHA256. At 448, positional embeddings interpolate from the original
224 configuration. Final-block output passes through the model's final norm,
CLS is excluded, and each 768-D patch vector is L2-normalized before caching.
The head receives these normalized tokens; the original head receives its
backbone's final activations without this extra explicit pre-head L2 step.

The two pretraining objectives differ even though neither downstream head is
trained with liver masks. P1 does not invoke the text tower during inference.
[E1, E4]

### 4.4 Patches, feature maps and receptive fields

For the reference patch 8 example:224 input gives 28×28 training tokens;320 gives
40×40 evaluation tokens. Our patch 16 model at 448 gives 28×28 in both phases. The
same number of training grid cells does not imply equal image coverage or equal
feature statistics. Both use non-overlapping patch projections; both use
attention over the image. No overlapping tiles, half-patch shifts, spectral
decomposition or dense-text maps belong to P1. [E1, E3, E4]

### 4.5 Cache and geometry

Original: image-level neighbor rankings are precomputed from pooled dense
features; normal training forwards the frozen backbone.

Ours: cache float32[N,784,768] dense patches for all records. Reconstruct
B×768×28×28 in raster order. Shape, finite values, patch L2 norms, sample order,
crop box, native shape and split membership are checked. A full cache-file hash
is stored at fitting and checked against the fitted artifact during evaluation;
the basic FeatureStore alone does not hash the full file on every train load.
This is engineering for reproducibility, not a new learning objective. [E4,E7,E10]

### 4.6 Trainable head

Original and our training skeleton both sum two branches:

```text
linear:    Conv1×1(C ->70)
nonlinear: Conv1×1(C ->C) -> ReLU -> Conv1×1(C ->70)
training code = linear(features) + nonlinear(features)
```

For ours,C=768. Dropout2d.1 is independently applied at each branch input and
to the features returned for correspondence. Teacher weights remain frozen,
but this training-time feature dropout makes the loss's feature affinities
stochastic. Dropout is off at evaluation.

**Major custom change:** optimized inference calls only the nonlinear branch,
without L2-normalizing its output before offline k-means. The linear branch was
trained but is discarded here. Original cosine probing uses the combined head
and normalizes codes for its distance calculation. [E2,E6,E7]

`cluster1` and `cluster2` are head-module names, not semantic cluster IDs.
The nonlinear module named`cluster2` is unrelated to the liver cluster ID`C2`.
The 70 channels are embedding dimensions, not 70 organs or 70 clusters.

### 4.7 Positive-pair construction

Original: pool frozen features to image descriptors, cosine-ranking cache,
uniformly sample one of the top 7 other images. Independently sample positions
in anchor and neighbor; compare the full 121×121 matrix. The neighbor can be a
different scene; no same-pixel geometric correspondence is assumed.

P1: same patient and series, sorted by physical position; uniformly draw
offset-2,-1,+1,+2. If the draw is out of bounds, skip that anchor's partner term
rather than resampling another offset. Use identical relative crop coordinates
in both slices. Compute/center the full sampled affinity matrix first; then
take only the 121 diagonal entries for this term. Do not center the diagonal alone.
Only the partner term changes this way; self and random terms keep their full
matrices. This is a nearby-anatomy prior, not original STEGO image-kNN. [E5]

### 4.8 Self and random pairs

Both retain a same-image spatial correspondence term and repeated random
other-image comparisons inside the training minibatch. The packaged path uses
five negative repetitions and excludes self-pairs for batch>1 through the
reference helper. That helper can repeat a target index; it is not necessarily
a one-to-one derangement of the whole minibatch. There is no external negative
dataset in current P1. [E2,E5]

## 5. Exact loss comparison and gradient flow

Let f be frozen-feature vectors, z trainable 70-D codes, p and q sampled positions.

```text
A(p,q) = cosine(f(p), f_partner(q))       # fd, from IMAGE FEATURES
S(p,q) = cosine(z(p), z_partner(q))       # cd, from STEGO CODES
```

Literal paper Eq 3: `A_paper = A - mean_over_q(A)`.

Pinned reference and ours:

```text
A_row = A - mean_over_q(A)
A_ref = A_row - mean_all(A_row) + mean_all(A)
L_pair(beta) = mean_over_pairs[ -(A_ref - beta) * max(S,0) ]
```

The restored global mean is a reference-code variant, not literal Eq 3. Both
current reference and our helper use it. The final clamp is on code cosine;
negative frozen affinity is not simply discarded. There is no InfoNCE
temperature in this correspondence loss. [E1,E2,E5]

Original representation objective, Eq 5:

```text
L = lambda_self * L_self + lambda_knn * L_knn + lambda_rand * L_rand
```

Our P1 representation objective:

```text
L = 0.67 * L_self(beta=0.794418)
  + 0.25 * L_colocated(beta=0.8869667053222656)
  + 0.63 * L_rand(beta=0.797651)
```

For P1, the partner mean uses valid anchors' co-located entries only. Positions
are drawn as 11×11=121 samples with grid_sample, border padding and
align_corners=True. Self/random keep 121²comparisons per sampled image pair.
Loss normalization is by the implemented means, not a direct unnormalized sum
of every image's native pixels. [E5,E6]

The original paper has dataset-specific weights/shifts. Example paper COCO
self/kNN/random weights are approximately.10/1/.15, with shifts.12/.20/1.
The currently released YAML instead activates weights.67/.25/.63 and
shifts.18/.12/.46. Our weights match that active released configuration, but
our thresholds were recalibrated for the CT experiment. The P1 partner shift was selected at a 90% co-located attraction target by the amended, label-free full-loss gate; that is not the old C setting or a generic global-pair attraction percentage. [E16] Do not describe one
set of paper hyperparameters as universally original STEGO. [E1,E14]

Gradient boundary:

```mermaid
flowchart LR
    F["Frozen image features"] --> FD["fd calculation: no_grad"]
    F --> H["Trainable 70-D head"]
    H --> CD["cd calculation: gradients enabled"]
    FD --> L["Three correspondence losses"]
    CD --> L
    L --> U["Update head only"]
    H -. "original STEGO only: detach" .-> P["Cluster/linear diagnostic probes<br/>no gradient back to head"]
```

Our packaged representation loss contains no segmentation-mask CE, learned
cluster-probe loss, linear-probe loss, text alignment, entropy regularization,
reconstruction, augmentation alignment, CRF training term, eigen loss or
object-contrastive loss. Original reference probe losses have separate detached
gradients; they must not be confused with additional head-supervising losses.
[E2,E6]

## 6. Optimizer, duration and monitoring

Both use Adam for the head at.0005, with no LR scheduler in these compared
paths. Our seed 0/batch 16/simple 500-batch loop is explicit. Paper appendix reports
batch 32; upstream default is 16 and max_steps 5000. The ledger does not establish a
publication-era stopping count in equivalent batches. Multiple optimizer steps
and Lightning versions mean “5000 trainer steps” must not automatically be
equated to 5000 batches, nor used to claim an exact 10×duration ratio. [E1,E6]

Original trains the detached cluster and linear probes with separate Adam
optimizers (paper probe LR .005). Our packaged P1 trains neither probe; offline
K=8 is fitted afterward. Current monitors every 50 batches use the full normalized
training head and a fixed train-only patient-spread batch. Monitoring k-means
IDs are not the final fitted semantic IDs.

Code std is measured across spatial positions. The monitor key named
`cross_image_cosine` is specifically the mean off-diagonal dot product of
spatially averaged, pixel-L2-normalized codes; those average vectors are not
re-normalized to unit length in src2. The trainer records bad-check counts and
collapse flags but does not automatically stop on them. [E12]

The package serializes final model/optimizer/RNG state and checks process
overlap/output safety. These are engineering differences, not a new loss.

## 7. Clustering and K

Original's evaluated cluster probe is an online, independently learned cosine
centroid system on detached codes. Standard K equals the dataset semantic
class count (e.g.27 for COCO). Gaussian-initialized centers are trained by the
negative assigned-cosine objective. It does not read the true number of classes
present in a particular input image. One image can use any subset of up to K
cluster IDs, including overfragmentation or mistaken IDs. [E1,E2]

Ours fits ordinary sklearn Lloyd KMeans offline on all 1,869 training slices'
optimized 70-D codes: K=8, seed 0, n_init 3, max_iter 100, tolerance.0001. Distances
are squared Euclidean on unnormalized nonlinear-only codes. There is no online
learned semantic probe in this deployed path. K=8 is larger than the two scoring
classes. A single CT slice is not required to contain all 8 IDs. [E6,E7]

Neither cosine k-means nor Euclidean k-means knows how many disconnected liver
parts are present. One cluster can contain multiple disconnected regions; extra
clusters do not automatically combine into the liver class.

## 8. Naming: Hungarian versus N2

Original evaluation collects predicted cluster IDs and ground-truth labels
across the evaluation corpus, constructs a confusion matrix and finds a single
one-to-one Hungarian permutation maximizing correctly aligned pixels. It then
computes semantic scores. This uses evaluation labels but does not train the
representation or redraw cluster regions. It is not per-image optimal subset
selection, and maximizing pixel agreement does not guarantee maximal liver IoU.
No anatomy or HU rules are involved. [E1,E2]

Our N2 runs once during the TRAIN-set fit. For each of 8 clusters:

1. Read original, unwindowed HU for its training images.
2. Build a separate body mask: HU>-500, disk 5 opening, largest 8-connected
   component, then hole filling.
3. Map each 28×28 patch's center into the native frame; include eligible centers
   inside the body. Estimate each patch's mean raw HU over its body pixels.
4. Aggregate eligible patch count, body-box-normalized center coordinates and
   patch HU means across the complete train population.
5. Candidate requires mean x<.5, mean y<.6 and 40<=meanHU<=180.
6. Choose the candidate with largest eligible body-patch area fraction. If no
   candidate qualifies, abstain and generate an empty foreground field.

Mean x/y/HU here are dataset-level aggregate statistics; the HU interval is
not a per-pixel acceptance test. Background contains all 7 non-selected clusters.
The existing optimized seed 0 fit selectsC 2. The same choice is applied to every
validation slice. N1 text naming and N3 agreement are absent from this path.
[E8,E11]

**N2 does not alter the raw K=8 map.** It assigns foreground meaning to one ID.
The per-image Hungarian/subset audits in other folders do use validation labels
to name clusters and must not be reported as deployed N2 performance.

## 9. Soft assignment and exact refinement

For each optimized code z and fitted center mu_k:

```text
d_k = squared Euclidean distance(z, mu_k)
T = max(median_train(second-smallest d - smallest d) / log(4), 1e-6)
w_k = exp(-(d_k - min(d))/T) / sum_j exp(-(d_j-min(d))/T)
liver field = w_selected_cluster
```

T is derived from training codes without masks; it is distinct from any loss
temperature. The hard map instead uses argmin(d), then the selected-cluster
lookup. These are not identical predictions. [E7]

```mermaid
flowchart TD
    P["Selected-cluster soft field 28×28"] --> I["Bilinear resize to saved crop size<br/>align_corners=False"]
    I --> N["Place crop back in native 512 frame<br/>zero probability outside saved crop"]
    N --> G["Guided filter using windowed CT I in 0..1<br/>window 25×25, epsilon 0.01"]
    G --> TH["Threshold filtered score at 0.30<br/>create binary foreground"]
    TH --> CC["Keep largest 8-connected component<br/>other disconnected regions deleted"]
    CC --> HF["Fill enclosed holes<br/>background connectivity 4"]
    HF --> CL["Binary closing with disk radius 3 pixels<br/>pad/crop to preserve native frame"]
    CL --> OUT["Final binary liver prediction 512×512"]
```

Guided filter details:

```text
a = covariance(I, p) / (variance(I) + 0.01)
b = local_mean(p) - a*local_mean(I)
q = clip(local_mean(a)*I + local_mean(b),0,1)
```

Local statistics use 25×25 reflect-boundary uniform filters. This is a25 pixel
window, not radius 25. The guide is the windowed single-channel CT, not CLIP's
three-channel normalized tensor. No additional 40–180 HU or-500 HU gate is applied
inside this filter. Closing radius 3 is in native pixels, not millimeters. The
optional 3-slice F2 median is not part of P1's configured refinement. [E3,E9]

Original reference instead supports Dense CRF with bilateral/spatial terms;
the paper records 10 mean-field iterations. Unlike our largest-component rule,
CRF does not impose one connected region. Refinement changes predictions in
both methods; it is separate from score computation. Removing a disconnected
liver fragment cannot be repaired merely by renaming clusters. [E1,E9]

## 10. Evaluation and supervision claims

Original: dataset-level label-assisted Hungarian permutation, multiclass mIoU
and pixel accuracy; separate supervised linear-probe diagnostic. Its raw
cluster IDs and aligned semantic class IDs are different representations of
the same spatial assignments, before optional spatial postprocessing.

Ours: freeze N2 and predictions without opening validation masks; hash raw,
hard and refined arrays; then open labels only for scoring. Native 512 is primary
in the recent all 20 report; nearest-resized 224 is secondary. Compute patient
IoU by summing TP/FP/FN across that patient's slices, then average patients
equally with sampleSD. Also report global-pooled and mean-slice summaries.
These aggregate different quantities and need not match. Empty/empty slice
IoU and Dice are 0 in this package. [E10,E11]

```text
patient-pooled IoU = sum_patient(TP) / sum_patient(TP+FP+FN)
patient-pooled Dice = 2*sum_patient(TP) / sum_patient(2*TP+FP+FN)
patient mean = arithmetic mean of patient-pooled scores
mean-slice score = average of slice scores, with the declared empty policy
```

The scored P1 validation result is 68.6928% hard liver IoU versus 83.7386% refined,
averaged across 4 patients at native 512. This compares the complete hard branch
with the complete soft/refinement branch; it does NOT isolate guided filtering
alone. All 20 refined is 83.9818%, but includes 16 training/fitting patients. These
are development results; validation patients informed earlier choices. [E11]

Correct description: **label-free inference with label-assisted development
choices**. Neither original label-assisted Hungarian scoring nor our historical
parameter development should be described as “no labels used anywhere.” The
P1 downstream gradient objective and N2 inference do not read segmentation
labels. BiomedCLIP nevertheless has image–caption pretraining supervision.

## 11. What the newer feature-kNN configuration restores

`train_knn_config.yaml` switches only the positive-pair source/loss path:

```mermaid
flowchart LR
    A["P1: physical offsets±1/±2<br/>same coordinates; diagonal only"] --> S["Switch to feature_knn config"]
    S --> B["Train-only pooled normalized features<br/>cosine top 30, self excluded<br/>uniform top 7 neighbor"]
    B --> C["Independent random positions<br/>full 121×121 cross-image matrix<br/>original reference loss helper"]
```

It still uses BiomedCLIP, body-crop 448 features,500 batches, the same CT
weights/shifts, optimized nonlinear-only inference, offline EuclideanK=8,
N2 and guided/morphological refinement. In particular the P1 partner shift
0.8869667053222656 is inherited; switching the pairing mode does not recalibrate
it. The original P1 checkpoint remains nearby-slice-trained; changing a config
does not retroactively change its training. Thus the kNN arm is closer to the
original positive workflow, but not an original-paper reproduction. [E15]

## 12. What was preserved, changed, and not verified

Preserved: frozen dense backbone; shared 70-D two-branch training head;
feature-correlation/code-correlation objective; nonnegative code cosine clamp;
self/partner/random slots;121 sampled positions; five random repetitions;
Adam headLR .0005; no head-supervising mask loss.

Changed: domain/pretraining/features; crop/resolution/cache; nearby-slice
partner selection and diagonal restriction; thresholds; budget/probes;
nonlinear-only unnormalized inference; offline EuclideanK=8; N2 anatomical
naming; soft-distance probability calibration; inverse native crop; guided
filter plus topology-changing morphology; binary patient-level scoring and
label-assisted development history.

UNVERIFIED: an exact publication-era trainer-step-to-batch equivalence, and
the isolated causal contribution of each historical change. This comparison
does not claim that any one change caused the final IoU. No new experiment
was run to make this document.

## Evidence ledger

- E1: [audit/AUDIT.md:257–315](</Users/navneetbavineni/Library/CloudStorage/GoogleDrive-navneetbavineni@gmail.com/My Drive/STEGO/audit/AUDIT.md:257>): supplied original-paper method/appendix ledger,
  dataset-specific settings, paper/reference deviations. Paper:
  https://arxiv.org/abs/2203.08414 . Reference:
  https://github.com/mhamilton 723/STEGO .
- E2: reference components mapped in [audit/AUDIT.md:281–301](</Users/navneetbavineni/Library/CloudStorage/GoogleDrive-navneetbavineni@gmail.com/My Drive/STEGO/audit/AUDIT.md:281>); preserved loss
  implementation [src2/reference_loss.py:6–124](</Users/navneetbavineni/Library/CloudStorage/GoogleDrive-navneetbavineni@gmail.com/My Drive/STEGO/src2/reference_loss.py:6>).
- E3: [src2/preprocessing.py:11–83](</Users/navneetbavineni/Library/CloudStorage/GoogleDrive-navneetbavineni@gmail.com/My Drive/STEGO/src2/preprocessing.py:11>); [src2/configs/pipeline.yaml:15–42](</Users/navneetbavineni/Library/CloudStorage/GoogleDrive-navneetbavineni@gmail.com/My Drive/STEGO/src2/configs/pipeline.yaml:15>).
- E4: [src2/backbone.py:9–43](</Users/navneetbavineni/Library/CloudStorage/GoogleDrive-navneetbavineni@gmail.com/My Drive/STEGO/src2/backbone.py:9>); [src2/data.py:7–47](</Users/navneetbavineni/Library/CloudStorage/GoogleDrive-navneetbavineni@gmail.com/My Drive/STEGO/src2/data.py:7>);
  `audit/improve/B2_448_extract.json`; `src2/PROVENANCE.json`.
- E5: [src2/loss.py:11–74](</Users/navneetbavineni/Library/CloudStorage/GoogleDrive-navneetbavineni@gmail.com/My Drive/STEGO/src2/loss.py:11>); [src2/reference_loss.py:51–124](</Users/navneetbavineni/Library/CloudStorage/GoogleDrive-navneetbavineni@gmail.com/My Drive/STEGO/src2/reference_loss.py:51>).
- E6: [src2/modules.py:8–50](</Users/navneetbavineni/Library/CloudStorage/GoogleDrive-navneetbavineni@gmail.com/My Drive/STEGO/src2/modules.py:8>); [src2/train_segmentation.py:39–91](</Users/navneetbavineni/Library/CloudStorage/GoogleDrive-navneetbavineni@gmail.com/My Drive/STEGO/src2/train_segmentation.py:39>);
  [src2/configs/train_config.yaml:1–28](</Users/navneetbavineni/Library/CloudStorage/GoogleDrive-navneetbavineni@gmail.com/My Drive/STEGO/src2/configs/train_config.yaml:1>).
- E7: [src2/clustering.py:7–42](</Users/navneetbavineni/Library/CloudStorage/GoogleDrive-navneetbavineni@gmail.com/My Drive/STEGO/src2/clustering.py:7>); [src2/fit_clusters.py:16–49](</Users/navneetbavineni/Library/CloudStorage/GoogleDrive-navneetbavineni@gmail.com/My Drive/STEGO/src2/fit_clusters.py:16>);
  [src2/configs/pipeline.yaml:44–55](</Users/navneetbavineni/Library/CloudStorage/GoogleDrive-navneetbavineni@gmail.com/My Drive/STEGO/src2/configs/pipeline.yaml:44>).
- E8: [src2/naming.py:7–48](</Users/navneetbavineni/Library/CloudStorage/GoogleDrive-navneetbavineni@gmail.com/My Drive/STEGO/src2/naming.py:7>); [src2/configs/pipeline.yaml:57–67](</Users/navneetbavineni/Library/CloudStorage/GoogleDrive-navneetbavineni@gmail.com/My Drive/STEGO/src2/configs/pipeline.yaml:57>).
- E9: [src2/postprocessing.py:7–36](</Users/navneetbavineni/Library/CloudStorage/GoogleDrive-navneetbavineni@gmail.com/My Drive/STEGO/src2/postprocessing.py:7>); [src2/configs/pipeline.yaml:68–75](</Users/navneetbavineni/Library/CloudStorage/GoogleDrive-navneetbavineni@gmail.com/My Drive/STEGO/src2/configs/pipeline.yaml:68>).
- E10: [src2/eval_segmentation.py:17–71](</Users/navneetbavineni/Library/CloudStorage/GoogleDrive-navneetbavineni@gmail.com/My Drive/STEGO/src2/eval_segmentation.py:17>); [src2/metrics.py:5–37](</Users/navneetbavineni/Library/CloudStorage/GoogleDrive-navneetbavineni@gmail.com/My Drive/STEGO/src2/metrics.py:5>).
- E11: [audit/p1_all20_20261031/output_retry1/RESULTS.md:1–55](</Users/navneetbavineni/Library/CloudStorage/GoogleDrive-navneetbavineni@gmail.com/My Drive/STEGO/audit/p1_all20_20261031/output_retry1/RESULTS.md:1>);
  [src2/configs/chaos_splits_v2.json:5–31](</Users/navneetbavineni/Library/CloudStorage/GoogleDrive-navneetbavineni@gmail.com/My Drive/STEGO/src2/configs/chaos_splits_v2.json:5>).
- E12: [src2/collapse_monitor.py:9–22](</Users/navneetbavineni/Library/CloudStorage/GoogleDrive-navneetbavineni@gmail.com/My Drive/STEGO/src2/collapse_monitor.py:9>); [src2/train_segmentation.py:81–91](</Users/navneetbavineni/Library/CloudStorage/GoogleDrive-navneetbavineni@gmail.com/My Drive/STEGO/src2/train_segmentation.py:81>).
- E13: [src2/PROVENANCE.json:1–45](</Users/navneetbavineni/Library/CloudStorage/GoogleDrive-navneetbavineni@gmail.com/My Drive/STEGO/src2/PROVENANCE.json:1>): checkpoint training revision,
  historical source/config hashes, bundled checkpoint identity.
- E14: released YAML active values versus commented dataset examples:
  https://github.com/mhamilton 723/STEGO/blob/master/src/configs/train_config.yml .
- E15: [src2/correspondence.py:11–69](</Users/navneetbavineni/Library/CloudStorage/GoogleDrive-navneetbavineni@gmail.com/My Drive/STEGO/src2/correspondence.py:11>);
  [src2/configs/train_knn_config.yaml:1–31](</Users/navneetbavineni/Library/CloudStorage/GoogleDrive-navneetbavineni@gmail.com/My Drive/STEGO/src2/configs/train_knn_config.yaml:1>).

- E16: [audit/FIXES6.md:138–172](</Users/navneetbavineni/Library/CloudStorage/GoogleDrive-navneetbavineni@gmail.com/My Drive/STEGO/audit/FIXES6.md:138>): amended loss-only gate and selected 90% P1 partner target, with no segmentation scores seen in that round.
