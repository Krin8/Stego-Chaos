# Gate E2 — execution handoff

Gate E2 is in progress; no efficacy score or pass decision is available yet.

Protocol SHA-256: f6a73da60ee4b14ab7d1d4ba5bda0d2508f1da1c242af6ec24770d49c92126e8.
Fit patients: 1,10,14,16,19,21,22,24,25,26,28,29 (1,320 slices).
Internal held-out patients: 2,18,23,27 (549 slices).
Original validation patients 5,6,8,30 are excluded.

Completed: 1,320 teacher reconstructions and cue checks; independent E0/zero-residual prototype fits; both-seed eight-slice init gates; 20-batch optimizer-free timing; synthetic scoring and access-isolation tests. Maximum init token and soft-score differences: 5.960464477539063e-8; final native and224 masks identical. Timing: 86.69871079199947 seconds for20 batches, zero optimizer updates.

Running pipeline: launch_if_ready.py waits for the already-running frozen E0 seed0 full readout. It verifies the seal, records a conservative total estimate, and stops for approval above6h. Otherwise it writes launch.json and starts suite.py. The suite finishes E0 seed1, trains E1b seed0, extracts/scores no labels yet, then seed1; all prediction grids are sealed before score_report.py opens fit labels. Fit-only thresholds are sealed before held-out labels. No original validation scores are produced. Read status.json, coordinator_retry.log and per-run logs for live state. Do not launch another suite or rerun completed preparation.

Evidence: preflight/prepare_seal.json, init_checks.json, resume_verification.json, process_inspection_repair.json, timing.log, isolation_checks.json; commands.txt; access.jsonl. The copied E1 reference files remain in copied/. The sole original online-only input (text embeddings) was replaced by a byte-identical resident Round7 copy; hashes are in text_embedding_recovery.json. No download occurred.

Two bookkeeping issues were repaired before training: the live prepare.log changed when its completion line was printed (all scientific hashes matched), and macOS's truncated process-name column caused a coordinator false alarm (baseline remained running; parser now uses pid,args). Neither affected numerical predictions or used labels. Earlier artifacts and source remain untouched.

Disk policy: retain checkpoints, predictions, metrics and hashes. Remove only newly created E2 temporary code arrays after all corresponding readouts verify; preserve regeneration/sha receipts. No earlier cache is deleted.

Final deliverables will be REPORT.md, summary.json, label_ledger.json and final_manifest.json/.sha256. If any process fails, suite writes STOPPED.md/status.json and does not retry or change parameters. External generalization remains unverified; D2 threshold and other earlier development choices used these sixteen patients historically.

Timing gate passed at 2026-11-03T15:11:02.721306+00:00: projected total 4.051926822543765 hours. Frozen E0 seed0 complete and sealed. Sequential suite launched; use status.json for current phase. No script changes after launch.
