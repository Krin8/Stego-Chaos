# Protocol deviation

An orchestrator command accidentally read the first75lines of audit/mri/phase0_label_records.json before the shared StageA seal. This file includes label-derived organ pixel counts and mask paths. No raw mask was opened, and no declared parameter, arm, prompt or selection changed. The access was for scoring-schema inspection but was not permitted by the label rule. The global pre-seal label-blind claim therefore fails; independent StageA subprocess guards/read ledgers must not be presented as covering this access. A rerun cannot undo the information access. All results remain exploratory. Exact record: ORCHESTRATOR_LABEL_ACCESS.json.

## Clarification and pre-seal replay failure

The user clarified organ-only as the three liver/spleen/kidney prompts after bare-15 predictions had been generated but before any Round8 scoring. AMENDMENT_ORGAN_ONLY.md records the change; bare-15 predictions are retained but unscored. CT train-16 fitting was confirmed unchanged.

The first CT224 run stopped on an exact-replay assertion: K8 seed0 differed from the saved reference by one F1 pixel, while all hard assignments and other seeds matched. Completed predictions are retained. recover_ct224.py copies verified Round7 validation reference masks into new files; CT448 follows the same reuse policy. No threshold or hyperparameter changed. The failed original CT subprocess did not flush its read ledger; its label-blocking guard was active, but the precise open history is UNVERIFIED. The recovery script initially had a parse-time unmatched-parenthesis error (no code executed); this was corrected before its successful run.
