# Round 24 Addendum 5 — authorized parity diagnosis and Stage A rerun

The user authorized: “investigate and correct the parity discrepancy, then rerun the affected Stage.” This addendum is recorded before further computations or code changes. The original `DECLARED.md` and Addenda 1–4 remain unchanged.

## Scope

- Investigate the image-only soft-score argmin mismatch reported for fold 0, W, `amos_0206`, batch 0, K=32, every-third row 8.
- Read only the already declared DEV images/features, training checkpoints, fitted centers, sealed hard cluster maps, and existing image-only Stage A metadata. No label file or label-derived data may be accessed. TEST and MRI remain untouched.
- A correction is allowed only to the soft-score implementation needed to make its hard argmin exactly match the sealed cluster assignment implementation. No architecture, checkpoint, model, feature, K-means fit, temperature, naming, parameter, threshold, or method change is authorized.
- If the cause cannot be isolated to a deterministic implementation mismatch, or if exact parity fails after correction, stop and report.
- Preserve the original partial outputs and stop manifest unchanged. Write corrected outputs under `~/stego_scratch/round24/candidate_ndense_soft_scores_v2/`; do not overwrite partial v1 files. Rerun the full soft-score Stage A unit grid (5 folds × 2 feature arms × 6 snapshots × 3 K values × all DEV cases), checking exact argmin equality against every sealed cluster map. Seal the corrected per-case maps and their manifest. The old v1 partials are excluded.
- After a successful corrected Stage A seal, stop before any label access or Stage B work. Stage B remains separately gated.

## Stop and resource rules

Keep the approved total 48-hour cap from the original run start and the 15-GiB minimum scratch-space rule. Record commands, code hashes, and resource checks. Labels opened in this continuation: 0.
