# EAGLE + frozen BiomedCLIP CT trial

Declared 2026-10-31 Asia/Kolkata, before running numerical checks or training.
Request: replace the STEGO learner in an isolated source package and evaluate.
User-approved budget: 5,000 batches, seed 0. No existing STEGO source, config,
dataset, cache, result, or checkpoint is modified. Outputs stay in src_eagle/.

## Data and label use

Use the existing CT split manifest: train patients only for optimization,
neighbor selection, K=8 clustering and N2 naming; validation patients for scoring
only. Reuse src2 CT window [-150,250], native orientation, body crop, input448,
BiomedCLIP normalization exactly once, inverse geometry and N2+refinement
(guided size25/epsilon.01, threshold.30, largest component, holes, closing3).
Training and prediction use the existing labels_closed guard. Seal prediction
arrays before opening validation scoring masks. No score-based selection.
These development patients and these inherited preprocessing/refinement choices
have previously been evaluated using labels; this is an exploratory comparison.

## EAGLE implementation contract

Paper: supplied 2403.01482v4.pdf, Sections3.1–3.4, Eqs1–7.
Reference: MICV-yonsei/EAGLE commit5f2976c4fce2f183d94d2ab3c4e12d66fceed61c.
Pinned source files and digests are in vendor/PROVENANCE.json; upstream MIT
license is preserved. Selected original loss classes are executed from the
vendored AST without their unrelated CUDA/DINO/plotting imports.

Backbone is the existing strictly loaded, frozen local BiomedCLIP ViT-B/16,
not DINO. Input448 gives28x28 patches. Concatenate raw attention keys from
blocks10,11,12, excluding CLS, giving2304 channels. Verify identity k_norm;
no text inputs, CLIP pooling, or projection of keys. The old normalized
final-output-token cache cannot supply these hierarchical keys.

Head: linear2304→512 plus2304→2304→ReLU→512, Dropout2d.1, both branches
summed during training AND inference. Project semantic codes through a trainable
512→512 linear layer and L2-normalize for ObjNCE. No P1-only inference shortcut.
Use4 lowest eigenvectors, discard the constant one; separate learnable
3→32 cosine eigen-cluster lookups for original and photometric views, preserving
the released COCO configuration. These32 object cues are distinct from the
final CT semantic K=8. K8 changes only the final semantic clustering/probe.

Use original CorrespondenceLoss (dynamic shifts, pointwise restored mean,
zero clamp, upper clamp.8, shift_value3.5, shift_bias0,121sampled locations,
5 negative permutations, weights.25/.63). Original ObjNCE temperature.07,
within/cross-view mixture.3/.7, symmetric weights.85/.85. Total objective:

L = mean(eigen-original,eigen-augmented)
  + (1-mix)*(.25*corr-positive + .63*corr-negative)
  + mix*(.85*ObjNCE(original→augmented)+.85*ObjNCE(augmented→original))
  + detached-code online cluster-probe loss.

mix=0 through batch200; .9 thereafter (pinned reference's step scheduler,
expressed in batches, not ambiguous Lightning optimizer-step units).
Adam: head/projection.0005, online cluster probe.005, eigen clusters.00005;
batch16; no learning-rate scheduler. Monitor every50 batches; no validation
labels/checkpoint selection; final checkpoint only. Timing benchmark is ten
throwaway batches, with no saved model. The full run starts fresh at seed0.
Apple MPS runs model operations; unsupported eigendecomposition runs detached
on CPU as it does not propagate to the head in the original implementation.
Stop for non-finite values, overlap, or projected runtime above6hours.

## Explicit adaptations and corrections, not a literal paper reproduction

1. DINO→BiomedCLIP; natural images→CT; input448, K8; inherited CT N2 and
   postprocessing. No claim that color/RGB assumptions are validated for CT.
2. Reference color affinity is global RBF over resized normalized RGB/255,
   not the paper's spatially restricted RBF. Preserve the reference's actual
   color formula for this trial; document the difference, do not retune it.
3. Pass the correct partner/augmented images into each eigen-cue call rather
   than the reference's unrelated anchor image. Graph construction and
   eigendecomposition remain detached, as in the released implementation.
4. Guard normalization of zero matrices/degrees to avoid division by zero.
   Compute symmetric eigendecomposition on CPU for MPS compatibility.
5. Exact chunked medoid selection replaces upstream prototype tensor history.
   The medoid selected for each currently present cue is unchanged; test parity.
6. Omit the supervised linear diagnostic entirely; it does not affect EAGLE's
   semantic-head gradients in the reference, and no training label is opened.
7. Use existing normalized-final-token image kNN (30; sample top7) for the
   anchor/positive selection, matching our CT STEGO comparison. The positive
   is augmented by GaussianBlur3, RandomApply probability.5, sigma[.1,2].
   No geometric augmentation, avoiding undeclared anatomy/geometry changes.
8. Final evaluation fits label-free offline K8 on full-head normalized semantic
   codes from training patients, then N2; online cluster probe is trained and
   monitored separately. This downstream path is a CT adaptation of EAGLE,
   not the natural-image paper's Hungarian protocol.
9. MPS does not implement grid_sample border padding or its backward. Dispatch
   the unchanged reference sampler to CPU and transfer its output back to MPS;
   autograd transfers gradients through the device copies. Verify backward.

Report raw-hard and refined N2 patient-pooled IoU/Dice (patient mean/sampleSD)
and mean-slice/global-pooled metrics at512 and224. Record raw cluster IDs,
selected cluster, actual mask arrays, checkpoint, all hashes and fixed-slice
visualizations. No claim of improvement until the complete trial is scored.
