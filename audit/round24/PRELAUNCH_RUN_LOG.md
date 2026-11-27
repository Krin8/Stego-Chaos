# Round24 prelaunch execution notes

- Round24 DECLARED.md and DECLARED_AMENDMENT_1.md hashes were verified against their sidecars and left unchanged.
- Parity used the local sealed Round16 Stage A files and feature caches. It regenerated cluster IDs and N3 soft scores bitwise; its naming check compared the 15 saved fit records against their own per-fit naming outputs. This is not a fresh recomputation of N1/N2 candidate rankings; that independent recomputation remains UNVERIFIED.
- The amended positive was measured as anchor vs a different-case kNN neighbour. The neighbour is an existing second view; unlike the original three-view loader, no third augmented-neighbour view is required.
- The MPS sampler used the same vendor grid sampler on CPU for MPS tensors, matching the repository's existing MPS adapter.
- The full OpenCLIP constructor could not build the unused HF text tower offline. The preflight loaded only the visual tower from the already-local checkpoint, with strict visual-state loading, and used the existing KeyExtractor hooks.
- No project source outside audit/round24 was edited. No optimizer step, labels, masks, test features, MRI, network request, download, or install occurred.
