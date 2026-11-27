# Round 24 Stage B stop: selection-sidecar variable shadowing

**Status:** stopped before any held-out scoring. The Stage A seal and prior records remain unchanged.

## Defect

`select_stageb.py` initializes the selection-record sidecar path at line 250 (`side = selection_path.with_suffix(...)`). Inside the arm loop, line 269 reassigns the same variable to a per-case arm-cache sidecar. At line 360, the selection-record SHA-256 is therefore written to the last arm-cache sidecar rather than to `selections/fold_0.json.sha256`.

## Evidence at stop

- Fold 0 selection JSON SHA-256: `3793bacdfa772207c7c0a193732a4185749f87271fa4743fd41e2c2306e3302d`; the same digest is present in `COMMANDS.txt`.
- The required `selections/fold_0.json.sha256` sidecar is missing.
- `selection_counts/fold_0/amos_0356_R.json` SHA-256 is `3b0600e97e9243a4aea20905d77ffc174229141c08f2fb6e5f8829de27639ad0`, but its sidecar contains the fold-0 selection digest instead. That cache must not be accepted until integrity is restored under a corrected runner.
- Fold 0 completed its 102-case training selection and wrote the selection JSON. The process began fold 1 and was interrupted while processing `amos_0014`; no fold-1 selection record was written.
- The stopped runner was interrupted at 2026-11-20 03:01:23 UTC. Elapsed time was 50.29 hours of the approved 120-hour cap (69.71 hours remained); scratch had about 36 GiB free, above the 15 GiB floor.

## Label-use ledger at stop

`LABEL_ACCESS_STAGEB.jsonl` contains 108 decode events: 107 assigned to fold-0 outer-training cases and one for fold-1 outer-training case `amos_0014`. All are DEVELOPMENT outer-training labels. The log contains duplicate opens from prior retries. No held-out, TEST, or MRI labels were opened. Keep the complete event log as the authoritative per-member record.

## Required disposition

Per the Round 24 bug policy, do not continue selection or scoring from this run. Preserve its partial outputs and rerun Stage A and Stage B with a corrected sidecar writer under new output paths and a newly hashed declaration/addendum. No selection or held-out score is reportable from this stopped run.
