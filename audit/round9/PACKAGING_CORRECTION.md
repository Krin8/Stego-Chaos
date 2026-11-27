# Packaging-only correction after scoring

The first final-manifest attempt failed with `KeyError: unverified` because the external dry-run metadata retained an old V3 configuration string and omitted that field. It also listed only the image inventory, despite reading the frozen JSON contract. The actual prediction branch already loaded the V3.1 ensemble and frozen per-sequence settings; no external prediction was run.

The original dry-run record, source snapshot, failed verifier log and zero-byte FINAL_MANIFEST.json are retained. The corrected dry run records the actual frozen settings, both metadata files opened and the required UNVERIFIED items. Outputs are written to external_dry_run_corrected/. A new verifier writes FINAL_MANIFEST_COMPLETE.json and its digest, leaving the failed file untouched.

This correction affects packaging and reporting only. No Stage A prediction, Stage B score, CV selection, freeze setting, prompt, threshold or F1 operation changes. Therefore neither experimental stage is rerun for this correction. The first experimental attempt, superseded by the user amendment, did restart both stages; those results remain excluded. All Stage A and reused artifact hashes are rechecked.
