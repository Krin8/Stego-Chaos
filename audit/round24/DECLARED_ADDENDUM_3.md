# Round 24 Addendum 3 — revised runtime cap and resume authorization

This addendum is written before any further code changes or optimizer steps. The user instruction “start” is taken as authorization to resume the full declared seed-0 scope (W and R, five outer folds, 1,000 updates per fold/arm, all declared snapshots and readouts), with the revised hard wall-time cap below. The original `DECLARED.md`, `DECLARED_AMENDMENT_1.md`, and Addendum 2 remain unchanged.

## Runtime cap

Replace the 12-hour stop limit in Addendum 2 with a **24-hour total wall-time cap** for the remaining Round 24 work, including training, snapshot feature inference, K-means, naming, F1/B1 rendering, all-slice selected inference, scoring, sealing, and reporting. The current measured-plus-historical lower-bound projection is 12.364 hours and excludes naming/rendering/I/O overhead. Check cumulative wall time and scratch free space throughout. Stop at 24 hours or if scratch falls below 15 GiB, preserving partial outputs and reporting incomplete units.

## Partial timing updates

The 20-update W and R fold-0 checkpoints from the prior timing gate are retained as timing evidence only. They are **not** declared snapshots and will not initialize any scientific run. Every declared fold/arm run starts from the batch-zero head initialization with seed 0. No change is made to architecture, loss, pairs, shifts, KNN rule, folds, thresholds, naming, selection, metrics, scopes, or label restrictions.

## Existing preflight deviation remains disclosed

The post-normalization initialization gate still failed the original `1e-6` tolerance (W `0.0001540184`; R `0.0001749396`). The user's earlier “start it” authorization allowed the initial timing run despite that failure; this addendum does not call the check a pass or relax its tolerance. The negative-pair preflight had zero attractive pairs; the loss remains unchanged and no additional arm is authorized.

## Label and source restrictions

Training remains label-free. Ground-truth labels may be opened only for the declared training-fold selection and held-out scoring, in the declared order and ledger. TEST features/labels and MRI remain excluded. No project source outside `audit/round24/` may be edited. Seed 1 remains conditional on the declared advancement rule and requires separate user approval.
