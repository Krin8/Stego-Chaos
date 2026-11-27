# Gate T0 running-study handoff

Authoritative root: /Users/navneetbavineni/Library/CloudStorage/GoogleDrive-navneetbavineni@gmail.com/My Drive/STEGO

The sequential orchestrator is already running via `caffeinate -i python3 -B audit/eagle_t0/orchestrate.py`, redirected to orchestrate.log. Do not launch another copy or resume a checkpoint. The orchestrator refuses an existing status.json and holds suite.lock; each trainer holds training.lock and performs a process-overlap check.

Declaration and implementation were sealed before numerical work. Verification, both-seed Part1 generation/scoring, batch0 seed0 readout and all three20-batch timing runs completed. timing_projection.json is the runtime-gate evidence; it was below12hours, so all six declared runs are authorized. No methodology selection follows Part1 results.

Current/future status: read status.json and the latest train.jsonl. `python3 -B audit/eagle_t0/progress.py` logs its invocation and reads progress only. Existing executor session at launch:71566 (may no longer be addressable in later sessions). Do not assume the process finished just because a chat turn ended.

Run order: T-B seeds0/1, T-A seeds0/1, T-C seeds0/1. Each starts from scratch, saves batches0/50/100/200/250/300/500 and stops at500. After each training run, seven separate readout processes score the saved snapshots; training never receives labels. REPORT.md updates after each readout. Readout K8 differs from the online cluster probe shown in train.jsonl.

If a subprocess fails, the orchestrator stops and records the exact error in status.json/orchestrate.log. Do not restart or edit numerical scripts automatically. Preserve the failure and diagnose it first. If the suite completes, verify all42 rows, both-seed initialization checks, implementation/declaration hashes, label ledger and final_manifest.json/MANIFEST.sha256. Do not modify sealed scripts or earlier files.

No validation labels/scoring are allowed. If any arm advances, report and ask the user; otherwise stop without longer runs. The full decision and attribution are produced by report.py under the fixed PROTOCOL.md rules. Partial results do not justify a gate decision.
