# Round24 pre-launch stop

No training or labels. The imported helper is NOT anchor-to-kNN-neighbour positive correspondence.

- src_eagle/train_segmentation.py:99–101 selects a kNN partner and builds [anchor,partner,partner augmentation].
- src_eagle/loss.py:38–39 passes those three feature/code tensors to CorrespondenceLoss unchanged.
- src_eagle/reference.py:29–32 imports the pinned vendor CorrespondenceLoss by AST without changing its body.
- src_eagle/vendor/modules.py:322–329 samples partner and partner augmentation, then uses exactly those two for the positive helper. Anchor is absent from this positive.
- src_eagle/vendor/modules.py:337–343 uses anchors and permuted anchors for random negatives.

kNN chooses which image receives augmentation consistency; it does not create an anchor-neighbour attractive term. This differs from STEGO anchor-to-neighbour positive correspondence. The Round24 declaration describing kNN positives therefore does not accurately characterize the inherited helper's actual pair. Declaration and source remain unchanged pending approval.

As explicitly requested, stop here. Eight-slice affinity quantiles, parity and timing have not been run and are UNVERIFIED. Proposed correction, not applied: pass anchor and selected neighbour into the positive helper; preserve teacher/student sampling, shifts, weights and negatives, and record it in a hashed amendment before any computation.
