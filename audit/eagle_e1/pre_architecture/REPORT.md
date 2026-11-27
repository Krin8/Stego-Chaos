# Gate E1 · CT object-centric student
**Stopped at the mandatory initialization gate.** Zeroing the nonlinear output convolution worked exactly. The control's other branch still projects 2,304 key channels into 512 learned channels. The frozen pipeline uses a different tensor: 768 final-block output channels per patch. There is no elementwise maximum error between these unequal shapes. The requested identity failed before optimization.

| Seed | Real train slices | Key channels → head channels | Frozen reference channels | Spatial grid | Max absolute nonlinear residual | Max absolute head minus linear branch | Exact reference matches |
|---|---:|---|---:|---|---:|---:|---:|
| 0 | 8 | 2,304 → 512 | 768 | 28 × 28 | 0 | 0 | 0/8 |
| 1 | 8 | 2,304 → 512 | 768 | 28 × 28 | 0 | 0 | 0/8 |

Evidence: identity.py and identity_results.json record each slice, patient, seed, shape and comparison. The source is src_eagle/modules.py lines 11–15 and 20–22. The control extractor concatenates block 10–12 keys in src_eagle/backbone.py. The key and final-token inputs were individually SHA-256 verified against the earlier seals; see input_hashes.json. Even if “frozen features” were interpreted as the original 2,304-channel keys, the 512-channel output also fails that identity.

## Amendment and scope
The original declaration was already hashed when the amendment arrived. Its archived copy is in declaration_v1/. The amended declaration was hashed before the first forward pass. It specifies D2 at 0.30 as the teacher. This threshold was selected using train16 labels. The intended readouts compare fixed 0.30 and train-calibrated thresholds for both student and E0, with area-tertile and teacher-agreement analyses. The teacher itself was never opened in this gate.

| Planned measurement | Outcome |
|---|---|
| 20-batch timing per arm and total projected runtime | Not run; prerequisite failed |
| E0 deployable readout and teacher agreement | Unmeasured |
| E1a, E1b, E1c, seeds 0 and 1; snapshots 0, 100, 200, 300, 500 | No training or snapshot scoring; initialization check only |
| Advancement and comparison to E0 | Unevaluated |

## Label-use ledger
Training ground-truth reads: 0. Validation ground-truth reads: 0. Teacher mask reads: 0. Optimizer steps: 0. See label_ledger.json. All new artifacts are under this gate.

## UNVERIFIED and decision needed
Whether training toward D2 improves liver IoU, whether the student reproduces D2, the calibrated thresholds, and all secondary scores remain unmeasured. To test the intended question with exact initial equality, one possible change is an explicit 768-dimensional identity skip carrying the same frozen final tokens as E0, with a zero-initialized 768-dimensional residual output. This changes the head contract and would require an amended experiment. No such change was made.

Evidence manifest SHA-256: `a88b2e49721a0d3e9bb14618a67662843d9216104cc994c2954cf4d576a2195c`.
