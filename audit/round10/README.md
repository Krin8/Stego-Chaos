# Round10 artifacts

Read EXTERNAL_PREREG.md and ROUND10.md first. No external run is authorized or enabled. Fill USER fields and rehash the completed registration before any later execution.

Executed once, from repository root:

```bash
python3 -B audit/round10/prepare.py
python3 -B audit/round10/test_adapters.py
python3 -B audit/round10/external_eval_v31.py --development-check --images audit/round10/CHAOS_DRY_RUN_IMAGES.json --output audit/round10/dry_run_001
python3 -B audit/round10/verify_parity.py
python3 -B audit/round10/sample_size.py
python3 -B audit/round10/finish.py
```

These are provenance commands, not instructions to overwrite sealed outputs. Existing output directories and audit-log paths are single-attempt artifacts. Preserve them; a later bug replay must use separately versioned scripts/outputs and record both attempts.

Predictions dry_run_001/000_* = CT; 001_* = T1 in-phase; 002_* = T2-SPIR. Each .npy is [hard/F1, liver/right-kidney/left-kidney/spleen, native H, native W]. CT unused organ channels are empty. Native predictions use the original acquisition indexing. Source identities and input geometry are recorded. Stage A seal precedes all parity analysis; no scoring masks opened.

Patient bootstrap and slice-policy specifications are registered in EXTERNAL_PREREG.md; real external scoring was not invoked. External comparison coverage is pending. SOURCE_IDENTITIES.json pins existing CHAOS-fit CT K8+N3 centers and metadata; there is no refitting.
