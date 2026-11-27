# Round 16 Stage B addendum 2

Recorded UTC: 2026-11-10T22:36:53.623764+00:00

Authorized by the user before any Stage B label open. Original DECLARED.md and DECLARED_AMENDMENT.md remain unchanged; hashes are 92bf761c9657d5bf9aada9cac9fa1b02198aa2217df34e6c7adc9fa0fc133c4c and 5a8539e4232b7b2be56c150c881f395202ffed89d4c9c78525a217625ff7dcd4.

Order: verify Stage A seal and exact regression-mask replay; audit all earlier AMOS label-open ledgers/logs and stop if any locked TEST case appears; per fold select using training labels only, hash selection before held-out scoring; stream all-slice inference under each case's own held-out-fold configuration; seal soft scores, compressed masks/teachers and teacher list before scoring held-out outputs. No TEST labels or images. MRI, EAGLE and EiCue remain paused. No training authorized.

Spleen diagnostic: use only outer-training labels per fold/K. Record whether label-optimal single spleen cluster equals N1, N2 or neither; best-single and best-subset spleen IoU ceilings; spleen-bearing slice count. Diagnostic only: cannot change selection, naming, prompts, grids or any setting.

Storage: local scratch ~/stego_scratch/round16 only for large computation files. Store all-slice masks bit-packed or RLE. Check free space before every unit and stop below 15 GiB, preserving partial outputs. Copy only manifests, reports and compressed teacher masks to Drive; report local space before/after copying.

Reporting: the sealed Stage A records show spleen abstention in 13/15 fits, meeting the declared spleen failure rule from Stage A evidence alone. Report unconditional spleen scores with abstentions empty; conditional only where n>0. Recommend, do not run, a dense-text-map spleen arm. If Stage A is invalidated by a bug, the 13/15 count describes the invalidated run and must be recomputed after correction.

Stage B labels: DEVELOPMENT only, ledger every access; TEST zero. No labels opened when this addendum was written. A bug found after sealing requires both stages rerun; preserve existing sealed outputs and document the bug. No parameter changes after results.
