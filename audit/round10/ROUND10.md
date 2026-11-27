# Round 10 — external pre-registration and real local dry run

**Status: local tooling verification PASS; external run NOT READY and NOT RUN.** Label-free inference with label-assisted development choices. No external images, labels, directories, archives or network were accessed. Earlier artifacts remain unchanged.

## Pre-registration

`EXTERNAL_PREREG.md` SHA256: `4faccb138c8832b8def05acebfadea120b8390a81d9ff74503918ac4198e6122`. Written/hash-recorded at `2026-10-15T03:31:44.370371+00:00` before inference. This is a filled method template with required USER cohort, licence, mapping, case-lock and success-threshold fields. Changing those fields requires a new final hash before external prediction. Margin M=0 is explicitly declared; the label-defined evaluation range is computed only in Stage B after predicting/sealing the complete image-only series.

Frozen source JSON SHA256: `4fbf6d0dfe27c087c9d8facebbe37bf5ed4e3705493936173412f87e1f002edc`. Declaration SHA256: `efc1c9cde6acc46f981ffa49b7cb5e577db7f96072a9c0b8bdc4c00173e013f1`. Source and baseline digests: `SOURCE_IDENTITIES.json`.

## Actual end-to-end local prediction checks

Producer: `external_eval_v31.py`; inputs: `CHAOS_DRY_RUN_IMAGES.json`; reference comparison: `verify_parity.py`; evidence: `PARITY.json`. No model training or annotation access. This runs image preprocessing, fresh frozen V12 extraction, text ensemble, both dense-map arms and native F1. It does not merely validate a schema.

|Sequence|Input native shape|Base hard/F1 masks|Shift hard/F1 masks|Max unit-scale probability error|
|---|---|---|---|---|
|CT|[512, 512]|bitwise identical|bitwise identical|0.0002437830|
|T1DUAL|[256, 256]|bitwise identical|bitwise identical|0.0002416372|
|T2SPIR|[256, 256]|bitwise identical|bitwise identical|0.0002441406|

All six arm/sequence masks have zero differing pixels for both hard and F1 outputs (all four output channels). Probability references are fp16, so fp32 differences of up to 0.000244140625 are expected; declared tolerance 0.005 passed. Binary tolerance 0.001 was not needed. The first pre-existing fixture per sequence was fixed before looking at outputs; these are limited regression cases, not new segmentation scores.

Stage A seal: `dry_run_001/STAGE_A_SEAL.json`, SHA256 `6946cb2a8fc23c544b1b465566f18469f6690ad6983dea20342eb589ca359af0`. No Stage B scoring occurred.

## Synthetic tests

`test_adapters.py`: 5 test methods, 0 failures, 0 errors; PASS. Includes all eight signed in-plane axis permutations, forward/inverse round trips, invalid/oblique/missing orientation rejection, kidney-side identity, ignore handling, unknown/overlapping label IDs, exact metadata routing, unknown/out-phase/ambiguous sequence rejection. Evidence: `UNIT_TESTS.json`.

## Readiness details

The Round9 evaluator only performed a schema check in --dry-run. The new Round10 evaluator adds actual local inference, explicit DICOM orientation conversion, strict metadata routing and a seal. `common.py` and `v31_amended.py` are byte-identical copies of the frozen Round9 files; the output directory derives from their new location. Earlier files were not edited.

The local CT fixture has a misleading ProtocolName of T2SPIR but Modality=CT. Routing correctly prioritizes DICOM Modality, rather than guessing from that field. The MRI fixtures have explicit T1DUAL_InPhase/T2SPIR metadata. Their exact signatures are local test fixtures, not assumed external cohort signatures. Evidence: `CHAOS_METADATA.json`.

Full external execution intentionally remains locked. The executable supports only --development-check on the fixed CHAOS inventory; it does not claim arbitrary external data readiness. Comparator external inference, real label mapping and full-series external scoring remain unverified.

No failed prediction or scoring attempt occurred in this request. No script was changed while it was running. No prompt, threshold, scale or refinement was changed after results. The previous Round10 NEEDS_COHORT.md is retained as historical context; the latest request permits this preparation without an external root.

## Sample size

See `SAMPLE_SIZE.md` (IoU and Dice, CT liver, each MRI organ and correlated four-organ patient mean, n=10/20/30/50/75/100/150/200), `SAMPLE_SIZE.csv`, `SAMPLE_SIZE.json`. Producer: `sample_size.py`, using existing Round9 CSV patient scores only. No mask reopening. USER must freeze a minimum n and success criteria; no thresholds were inferred.

## Label-use ledger

|Step|Real label files opened|Data used|
|---|---|---|
|Contract/declaration/pre-registration|0|Existing frozen documents/configs; no external cohort|
|Input fixture metadata|0|Three CHAOS DICOM headers|
|Synthetic adapter tests|0|In-memory artificial IDs and pixel arrays|
|Stage A inference|0|Three CHAOS DICOMs; existing local backbone/tokenizer|
|Parity comparison|0|Sealed Round9 predictions/probabilities|
|Sample-size planning|0|Existing label-derived patient score CSV|
|Stage B / external evaluation|0|Not executed|

The existing CSV values use development labels historically; this round did not reopen those labels. Zero label-file opens does not mean the precision estimates are independent of labels. Runtime hook records are in `*_access.json`; consolidated evidence in `LABEL_USE_LEDGER.json`.

## UNVERIFIED / USER prerequisites

- USER: external cohort name/version, licence permissions, root and provenance checksums; no external access occurred.
- USER: frozen case list, eligibility/exclusion/tie rules, annotation completeness, distinct patients and no CHAOS duplication.
- USER: organ-ID/background/ignore mapping and documented patient laterality for the external cohort.
- USER: exact external MRI metadata signatures and compatible signal units/rescale semantics. Unknown sequences are rejected; no default fallback.
- USER: minimum patient n, precision target and numeric transfers/partial/fails definitions; template is not a completed registration until filled and rehashed.
- External DICOM compatibility, compressed/multiframe data, real metadata correctness, physical slice ordering and image/annotation registration; tests covered three local single-frame axial DICOMs plus synthetic in-plane transformations.
- Oblique/non-axial/missing orientation is explicitly unsupported; the adapter rejects it. This is not a validated arbitrary-volume reorientation converter.
- CT remains restricted to 512x512. Larger/smaller external CT or MRI intensity conventions are not silently adapted.
- No new Stage B, annotation mapping on real external labels, all-case scoring, external bootstrap or slice-policy application was executed. Only synthetic ID mapping was tested.
- Comparator prediction code on external images was not executed: CT K8+N3 center/fit hashes verified; V3-base definition is registered. End-to-end baseline parity remains unverified in this round.
- Parity is for three pre-existing patient1 fixtures (one per sequence), not all development patients, all scanners, all orientations, or all external data.
- Sample-size widths assume development SD generalizes and independent patients; they are approximate t-CI widths, not guaranteed external percentile-bootstrap precision.
- One future external run is specified, but this script deliberately remains development-only until the USER prerequisites and separate execution instruction exist.
