# Round 24 bug-fix rerun declaration

**Status:** declared after stopping Stage B v2 and before any code fix or rerun. The original `DECLARED.md`, Amendments 1–4, Addendum 5, Stage A v2 seal, and all earlier outputs remain unchanged.

## Trigger and evidence

Stage B v2 stopped because `audit/round24/stageb_v2/select_stageb.py` reuses `side`: line 250 initializes the fold-selection sidecar path, line 269 overwrites it with the per-case arm-cache sidecar, and line 360 writes the fold-selection digest to the overwritten path. Consequently `selections/fold_0.json.sha256` is absent and the sidecar for `selection_counts/fold_0/amos_0356_R.json` contains the wrong digest. The recorded selection JSON SHA-256 is `3793bacdfa772207c7c0a193732a4185749f87271fa4743fd41e2c2306e3302d`; the cache JSON SHA-256 is `3b0600e97e9243a4aea20905d77ffc174229141c08f2fb6e5f8829de27639ad0`.

## Rerun scope

1. Preserve all v2 records and partial files. The v2 incident record is `stageb_v2/BUG_STOP.md` (SHA-256 `5ba4519ddc91ffa4a3b4b8bb0d300fd55700febffb2832033c12847baf220dd9`). Do not use the v2 fold selection or its affected cache sidecar as sealed evidence.
2. Rerun Stage A into new `stagea_rerun_v3` outputs, using the exact existing Stage A declarations, frozen checkpoints, centers, code tensors, prompts, helper, CPU/float32 assignment path, and all existing decision rules. No training, label access, parameter change, or modification of the prior seal. Verify unchanged frozen inputs bitwise and issue a new Stage A seal.
3. Rerun Stage B into `stageb_v3` outputs using the corrected runner. Use a distinct variable for each path (`selection_sidecar_path` and `arm_cache_sidecar_path`); verify each cache digest before reuse and verify the selection JSON against its own sidecar before any held-out label is opened. Resume only from per-case caches whose contents and provenance verify against the rerun Stage A outputs; recompute any invalid or incomplete unit. All selection, all-slice inference, scoring, metrics, and label rules remain unchanged.
4. The worker remains under the existing 120-hour total cap measured from `2026-11-18T00:44:14Z`, with a 15 GiB scratch floor. At declaration time, elapsed time is about 50.3 h and remaining allowance about 69.7 h. The conservative plan is Stage A up to 6.15 h plus approximately 60.62 h for remaining Stage B work (about 66.77 h total), subject to a fresh projection after Stage A. Stop before exceeding the cap or if scratch falls below the floor; do not silently extend either limit.
5. Stage A label opens remain zero. Stage B may open only outer-training DEVELOPMENT labels before each selection record is separately hashed, then held-out DEVELOPMENT labels only after that fold's selection hash is verified. TEST and MRI labels remain unopened.

This is a bookkeeping/integrity correction only; it does not alter the method, training, model, centers, cluster maps, naming choices, thresholds, or scoring contract.
