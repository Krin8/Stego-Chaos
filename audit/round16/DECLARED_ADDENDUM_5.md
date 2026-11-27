# Round16 Stage B — Addendum 5

Recorded UTC: 2026-11-11T00:55:28.341739+00:00

Authorized scientific input: Stage A v2 global seal SHA-256 `9b58ddcd913f6bfc4ee42b6d5799568eef909b9e6cbf94f86009d847a5866b69`. V1 remains superseded and untouched. This addendum is written and hashed before any label open in this resumption. Original declarations/addenda are unchanged.

## (a) Existing tie rule takes precedence

DECLARED.md already specifies: “Ties prefer K8 then smaller K; thresholds prefer nearest .30, then higher threshold.” Therefore no new threshold tie rule is added. Its threshold preference applies equally when abstention makes every threshold score zero. The unchanged consolidated DECLARED_AMENDMENT.md specifies the joint selection tie-break: minimize grid-step distance from K8/.30/.30, then lower K, then higher liver threshold, then higher spleen threshold. This existing joint rule remains unchanged.

## (b) Liver-only sensitivity — report only

Repeat the (window, K) selection with LIVER-ONLY out-of-fold IoU as requested, as a report-only sensitivity. The HU window remains FIXED at [-150,250]; the removed window grid is not reinstated. No teacher masks, all-slice inference, new fitted components or downstream use may come from this sensitivity, and it never changes the primary equal-weight liver/spleen selection.

The consolidated declaration removed inner folds and uses outer-training every-third-slice in-sample selection. The requested “out-of-fold” sensitivity wording therefore needs clarification: retain that selection procedure with liver-only objective and report its held-out every-third-slice OOF result, or require a separately declared inner-OOF design. A clarification has been requested before labels. Record the user's resolution in a separate hash-bound receipt before selection/label access; do not invent an inner-OOF fit or silently call training-scope selection OOF. All no-label verification and historical access auditing can proceed meanwhile.

## (c) Spleen failure rule and unchanged method

The K-means spleen arm met the declared failure rule on Stage A v2 evidence alone: N3 abstained in 13 of15 fits. This is v2 recomputation. Spleen selection and teachers still follow the declared rules unchanged. No spleen naming/configuration changes are allowed in this round. Report unconditional scores with abstentions as empty masks, conditional only where n>0; recommend but do not run dense text maps.

## Execution order and boundaries

1. Verify v2 manifest and DECLARED.md, DECLARED_AMENDMENT.md, DECLARED_ADDENDUM_2.md, _3.md and _4.md hashes; verify every bound output and replay all90 regression masks exactly. Stop on mismatch.
2. Inventory/audit all earlier AMOS label-open ledgers and logs. STOP if any locked TEST case has a documented label open; distinguish mere case mentions and image/header access from label access. Never open labels to perform this audit.
3. Per outer fold, access only its TRAINING labels for declared joint selection and addendum2 spleen diagnostics; hash selection before held-out scoring. Preserve per-fold label exclusion even though a case may train in other outer folds. All-fold training labels may be needed across these distinct selections; log every access and role.
4. Stream all slices for each DEV case using its OWN held-out-fold selected configuration; no full feature cache. Seal soft scores, compressed masks/teachers and teacher list before scoring held-out outputs. Keep baseline as declared.
5. Score DEV held-out outputs; primary all slices, selection-scope sampled slices separate. TEST/MRI label opens zero.

Check immediately free space before every unit and stop below15GiB, preserving partials. New large Stage B outputs: ~/stego_scratch/round16/stageB_v2, outside Drive. Copy only manifests, reports and compressed teacher masks to Drive, verify hashes, record free space before/after. A post-seal bug requires both stages rerun. No training is authorized; ask before any training.
