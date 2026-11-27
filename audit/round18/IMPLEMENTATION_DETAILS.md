# Round 18 implementation details fixed before readouts or labels

Global K-means uses the frozen Round 16 sampling, feature arithmetic, K-means
settings, temperature rule and naming code. Each fold uses the same sorted
one-million-patch sample for all its K values, with seed 20261111+1000*fold.
No feature centering or additional normalization is introduced.

ROI K-means uses Round 17's hash-verified ROI B12 features and >=50% body
membership masks, with the same sampling/fitting rule and seed. Its N2
coordinates are ((column+0.5)/28,(row+0.5)/28) within the rectangular ROI.
HU means use unwindowed native pixels in each ROI patch footprint intersected
with the exact Round 17 body mask (radius-5 disk opening, largest 4-connected
component, hole filling). Native patch centres are used for N1 112-pixel crops;
N1 candidates include ALL eligible ROI body patches, irrespective of assigned
cluster. N1 uses the frozen full distance/image/patch sort and top-200 rule.
If an eligible ROI patch has no native body pixels, stop instead of inventing
an HU statistic. The liver and spleen candidate inequalities/HU bounds and
liver-first exclusion are identical to Round 16, applied in ROI coordinates.

The frozen scalar F1 chain is applied independently to both organ channels.
Unshifted ROI maps are bilinearly resized back to their saved rectangle,
with zero outside. Shifted ROI maps use the frozen half-patch centre alignment
separately along rectangle height and width, with zero outside. Whole-frame
inverse mapping remains the frozen square-crop implementation. Both use the
same native CT guide, threshold, 8-connected largest component, hole fill,
and padded radius-3 disk closing. Empty maps remain empty.

Dense candidates store float32 organ probabilities for all three scales on
the interleaved 56x56 lattice. The base map is the even/even sublattice;
no extra network pass, interpolation, threshold, or prompt choice defines it.
V12 tokens are quantized to fp16 before the frozen visual projection as in
V3.1. Embeddings use the exact four-template normalized CT ensemble and all
15 competing words. Shifted tokens need not be retained after probabilities
are saved. Corrected unshifted ROI tokens are retained as fp16.

These are operational definitions of the requested arms, not changes based
on labels or results. No label has been opened during their preparation.
