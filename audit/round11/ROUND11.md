# Round 11 — external pre-run amendments

**Local tooling checks pass; external execution remains locked.** This is label-free inference with label-assisted development choices. The orientation tolerance is proposed from CHAOS metadata, not external performance. No labels, external data, training, installs or downloads were used. Earlier artifacts are unchanged.

## Header-only orientation survey

Producer: `survey_headers.py`; evidence: `HEADER_SURVEY.json`, `ANGLE_TABLE.csv`. Patient IDs are CHAOS directory IDs because anonymized DICOM PatientID can be empty; SOP and SeriesInstanceUID are retained. Increasing-column direction is IOP[0:3], increasing-row direction IOP[3:6], normal is their normalized cross product. Angles are degrees from the nearest cardinal axis: acos(max absolute normalized component). Table shows the maximum over every slice in a series; CSV/JSON also retain minima and UID-level provenance.

| Sequence | Series | DICOM slices | Column max ° | Row max ° | Normal max ° |
| --- | --- | --- | --- | --- | --- |
| CT | 20 | 2341 | 0.000000 | 0.000000 | 0.000000 |
| T1DUAL | 20 | 500 | 2.416754 | 2.414890 | 1.224349 |
| T2SPIR | 20 | 492 | 2.416754 | 2.414890 | 1.224349 |

| Sequence | Patient | Slices | Column max ° | Row max ° | Normal max ° |
| --- | --- | --- | --- | --- | --- |
| CT | 1 | 93 | 0.000000 | 0.000000 | 0.000000 |
| CT | 2 | 81 | 0.000000 | 0.000000 | 0.000000 |
| CT | 5 | 95 | 0.000000 | 0.000000 | 0.000000 |
| CT | 6 | 82 | 0.000000 | 0.000000 | 0.000000 |
| CT | 8 | 98 | 0.000000 | 0.000000 | 0.000000 |
| CT | 10 | 107 | 0.000000 | 0.000000 | 0.000000 |
| CT | 14 | 93 | 0.000000 | 0.000000 | 0.000000 |
| CT | 16 | 89 | 0.000000 | 0.000000 | 0.000000 |
| CT | 18 | 106 | 0.000000 | 0.000000 | 0.000000 |
| CT | 19 | 90 | 0.000000 | 0.000000 | 0.000000 |
| CT | 21 | 170 | 0.000000 | 0.000000 | 0.000000 |
| CT | 22 | 101 | 0.000000 | 0.000000 | 0.000000 |
| CT | 23 | 180 | 0.000000 | 0.000000 | 0.000000 |
| CT | 24 | 96 | 0.000000 | 0.000000 | 0.000000 |
| CT | 25 | 118 | 0.000000 | 0.000000 | 0.000000 |
| CT | 26 | 107 | 0.000000 | 0.000000 | 0.000000 |
| CT | 27 | 182 | 0.000000 | 0.000000 | 0.000000 |
| CT | 28 | 102 | 0.000000 | 0.000000 | 0.000000 |
| CT | 29 | 154 | 0.000000 | 0.000000 | 0.000000 |
| CT | 30 | 197 | 0.000000 | 0.000000 | 0.000000 |
| T1DUAL | 1 | 25 | 0.000000 | 0.000000 | 0.000000 |
| T1DUAL | 2 | 21 | 0.273682 | 0.000000 | 0.273682 |
| T1DUAL | 3 | 21 | 0.000000 | 0.000000 | 0.000000 |
| T1DUAL | 5 | 24 | 0.000000 | 0.000000 | 0.000000 |
| T1DUAL | 8 | 36 | 0.000000 | 0.000000 | 0.000000 |
| T1DUAL | 10 | 33 | 0.000000 | 0.000000 | 0.000000 |
| T1DUAL | 13 | 27 | 0.000000 | 0.000000 | 0.000000 |
| T1DUAL | 15 | 25 | 0.000000 | 0.000000 | 0.000000 |
| T1DUAL | 19 | 25 | 0.000000 | 0.000000 | 0.000000 |
| T1DUAL | 20 | 21 | 0.000000 | 0.000000 | 0.000000 |
| T1DUAL | 21 | 21 | 1.338330 | 0.540530 | 1.224349 |
| T1DUAL | 22 | 24 | 0.444729 | 0.976851 | 0.990835 |
| T1DUAL | 31 | 20 | 0.000000 | 0.371676 | 0.371676 |
| T1DUAL | 32 | 29 | 0.000000 | 0.000000 | 0.000000 |
| T1DUAL | 33 | 24 | 0.099107 | 0.646447 | 0.650516 |
| T1DUAL | 34 | 35 | 0.000000 | 0.000000 | 0.000000 |
| T1DUAL | 36 | 21 | 0.000000 | 0.000000 | 0.000000 |
| T1DUAL | 37 | 23 | 0.000000 | 0.000000 | 0.000000 |
| T1DUAL | 38 | 24 | 0.000000 | 0.000000 | 0.000000 |
| T1DUAL | 39 | 21 | 2.416754 | 2.414890 | 0.094929 |
| T2SPIR | 1 | 24 | 0.000000 | 0.000000 | 0.000000 |
| T2SPIR | 2 | 23 | 0.273682 | 0.000000 | 0.273682 |
| T2SPIR | 3 | 21 | 0.000000 | 0.000000 | 0.000000 |
| T2SPIR | 5 | 24 | 0.000000 | 0.000000 | 0.000000 |
| T2SPIR | 8 | 29 | 0.000000 | 0.000000 | 0.000000 |
| T2SPIR | 10 | 25 | 0.000000 | 0.000000 | 0.000000 |
| T2SPIR | 13 | 28 | 0.000000 | 0.000000 | 0.000000 |
| T2SPIR | 15 | 26 | 0.000000 | 0.000000 | 0.000000 |
| T2SPIR | 19 | 25 | 0.000000 | 0.000000 | 0.000000 |
| T2SPIR | 20 | 24 | 0.000000 | 0.000000 | 0.000000 |
| T2SPIR | 21 | 21 | 1.338330 | 0.540530 | 1.224349 |
| T2SPIR | 22 | 27 | 0.444729 | 0.976851 | 0.990835 |
| T2SPIR | 31 | 20 | 0.000000 | 0.371676 | 0.371676 |
| T2SPIR | 32 | 30 | 0.000000 | 0.000000 | 0.000000 |
| T2SPIR | 33 | 27 | 0.099107 | 0.646447 | 0.650516 |
| T2SPIR | 34 | 25 | 0.000000 | 0.000000 | 0.000000 |
| T2SPIR | 36 | 23 | 0.000000 | 0.000000 | 0.000000 |
| T2SPIR | 37 | 24 | 0.000000 | 0.000000 | 0.000000 |
| T2SPIR | 38 | 24 | 0.000000 | 0.000000 | 0.000000 |
| T2SPIR | 39 | 22 | 2.416754 | 2.414890 | 0.094929 |

All 60 series / 3333 headers pass; no missing/invalid selected headers. Largest angle 2.416753927731°. Proposed tolerance **2.5°**, rounding upward to 0.1°. All 40 MRI and 20 CT series are admitted. `AMENDMENT_ORIENTATION.md` defines the acceptance and rejection rules. The most tilted header is also exercised by `test_geometry.py` (`GEOMETRY_TESTS.json`).

No resampling: signed permutations/flips retain actual residual obliquity; “left/posterior/superior” describes nearest directions. Native geometry is stored and inverted. DICOM physical ordering uses position projected onto normal. NIfTI is permuted in 3D, with RAS-to-LPS conversion, coded affine and mm validation; significant shear, conflicting qform/sform, invalid units and excessive tilt are rejected. Nonuniform slice spacing cannot be represented by a single affine and is rejected by the conversion check. This is not a demonstration of anatomical accuracy after oblique acquisition.

## NIfTI adapter and tests

New CLI: `external_eval_v31.py`; geometry: `geometry.py`. Frozen `common.py` and `v31_amended.py` are byte-identical to Round9 and checked against its hashes. The input manifest carries kind=dicom/nifti, file digest, sequence and documentary intensity/sequence provenance. CT NIfTI values already represent HU after NIfTI storage scaling; the original CT normalization is called with identity slope/intercept, never a second HU conversion. Original MRI normalizer functions are executed unchanged on canonical arrays. Save each native organ prediction as NIfTI with the original affine and index order, and as a multi-organ NPY stack. Output generation refuses existing directories. No label reader is called.

| Test | Producer/evidence | Result |
| --- | --- | --- |
| 48 permutations/flips, asymmetric coordinates, native mask round trips | test_geometry.py / GEOMETRY_TESTS.json | 48/48 PASS |
| Invalid geometry, units, sequence, HU evidence and conflicting affines | test_geometry.py / GEOMETRY_TESTS.json | 9/9 expected rejections |
| NIfTI scaling exactly once | test_geometry.py / GEOMETRY_TESTS.json | PASS |
| Real conversion: patient 1, 3 central adjacent slices per sequence | convert_chaos.py / CONVERSION_CHECKS.json | 3 subvolumes; 9 image slices; exact central intensity parity |
| CPU frozen base + shift inference | external_eval_v31.py / inference.log | 9 NIfTI slices + 3 DICOM central-slice controls |
| Native inverse and actual output NIfTI affine | verify_parity.py / PARITY.json | PASS; all saved organ masks match NPY |
| Earlier Round10 manifest + frozen source identities | finish.py | Every recorded digest unchanged |

| Sequence | Arm | Preprocessed input | Base probability max abs error | Mask pixel differences |
| --- | --- | --- | --- | --- |
| CT | base | bitwise identical | 0.0 | 0 |
| CT | shift | bitwise identical | 0.0 | 0 |
| T1DUAL | base | bitwise identical | 0.0 | 0 |
| T1DUAL | shift | bitwise identical | 0.0 | 0 |
| T2SPIR | base | bitwise identical | 0.0 | 0 |
| T2SPIR | shift | bitwise identical | 0.0 | 0 |

The probability column measures the saved **base** probability array, shared as the base comparison for each sequence; shifted probabilities were not separately saved or numerically compared. Both base and shifted final masks were compared bitwise for hard/F1 and all four output organ channels (CT other-organ channels are empty by design). This distinguishes observed parity from unmeasured intermediate tensors. Tests cover middle slices of the three real subvolumes, not full-cohort prediction equivalence. No IoU/Dice or label-dependent statistics were computed.

## Metadata-only feasibility

`feasibility.py` reads only `pydicom.dcmread(stop_before_pixels=True,specific_tags=TAGS)` or a documentation CSV. `METADATA_TESTS.json` verifies the header-call contract and absence of pixel-array access. `FEASIBILITY.json` records **CT 20, T1DUAL 20, T2SPIR 20**, total 60 eligible series, zero rejected among the selected in-phase/T2/CT scope. Out-phase and annotation directories are excluded before reading. Counts are series eligibility by exact signatures/orientation, not cohort licence, annotation or patient completeness approval. Raw header PatientID can be empty, so patient-level counting is not claimed by the CLI; series UID distinguishes these anonymized series.

The rules file is `CHAOS_DRY_RUN_IMAGES.json` (copied unchanged from Round10). CT is Modality=CT; MR requires every saved exact SeriesDescription/ProtocolName/SequenceName/ImageType field to match uniquely; unknown/case-altered/out-phase signatures fail closed. All scanned CHAOS images match. `DOCUMENTATION_EXAMPLE.csv` is a synthetic example derived from these metadata signatures; its dry run accepts three documented sequences and excludes one unknown. Documentation-only counts explicitly do not verify geometry. External users must replace the example with prospectively documented exact signatures; no external directory was accessed.

## Pre-registration changes

`EXTERNAL_PREREG.md` and `PREREG_DIFF.patch` contain the complete updated template and unified diff. The existing zero margin is **M=0 mm**, measured along the acquisition normal; it preserves the prior zero-slice range. Any later positive margin must be declared before predictions. Label-defined first/last-organ range still belongs solely to a later sealed Stage B; this round did not compute it.

New USER fields cover NIfTI cohort sequence documentation/version, exact metadata/table key, phase/fat-suppression evidence, case-to-sequence table hash, affine units and intensity-scaling provenance. Unknown MRI sequence has no default fallback. Success categories and numeric thresholds remain USER placeholders unchanged. The historical frozen appendix is retained verbatim and explicitly identified as historical; the adapter amendment does not change its learned/fixed method parameters.

| Artifact | SHA-256 |
| --- | --- |
| DECLARED.md | 88cfe82d06a5869cc7eaf3ee33803c067c894b8642c40eccd3123bd1325c8a37 |
| AMENDMENT_ORIENTATION.md | cc28a07c19e7cd9400757ef4f60603fe551ff02b7cb6e1b74e0b22b51d9912ac |
| orientation_contract.json | 6f1e3f42f028a1ee7a4ba64e968418ccfcadcdcc6afc39415736135f3fb927e6 |
| EXTERNAL_PREREG.md | 92fe187c33413c7d2ef1d1e92437b98cc2d0a41e0d06354775b431cee95de3d4 |
| PREREG_DIFF.patch | e9656fb3695840e10b64dc19e8d8513840c3f622c2ed8fa542b6cbcd90b12c23 |
| dry_run_001/STAGE_A_SEAL.json | 8e9da6a2d6e9b514905c6d3b001b56ef3e438da0b4b4c6c369b3310a2acd7c52 |

`FINAL_MANIFEST.json` hashes all new files, including scripts, images, predictions, logs, synthetic fixtures and runtime support files. `FINAL_MANIFEST.sha256` provides the manifest's own hash (self-referential checksum files necessarily excluded). `seal_all.py` verifies every entry after writing. The declaration was hashed before the survey; the pre-registration/amendment was hashed before inference.

## Label-use ledger

| Stage | Real label opens | External image opens | Access log |
| --- | --- | --- | --- |
| amendment_access | 0 | 0 | amendment_access.json |
| conversion_access | 0 | 0 | conversion_access.json |
| feasibility_access | 0 | 0 | feasibility_access.json |
| feasibility_documentation_access | 0 | 0 | feasibility_documentation_access.json |
| geometry_tests_access | 0 | 0 | geometry_tests_access.json |
| header_survey_access | 0 | 0 | header_survey_access.json |
| header_survey_v2_access | 0 | 0 | header_survey_v2_access.json |
| inference_access | 0 | 0 | inference_access.json |
| metadata_tests_access | 0 | 0 | metadata_tests_access.json |
| parity_access | 0 | 0 | parity_access.json |

Report and final verification stages also read no labels; their access logs are included in the final manifest. The first census failed on an empty anonymized PatientID before writing a result. The correction and preserved first ledger are documented in IMPLEMENTATION_NOTES.md; no selection or parameter changed. There was no segmentation scoring stage.

## UNVERIFIED / limits

- External cohort, licence, case list, inclusion/exclusion completeness, exact sequence signatures, HU/signal provenance, annotation laterality and success thresholds remain USER/UNVERIFIED. The CLI deliberately rejects external execution until separately authorized and locked.
- No external compatibility or transfer performance is established. CHAOS-derived conversion is not an independent cohort.
- Actual label alignment/scoring after native inversion remains UNVERIFIED with real external annotations; synthetic indexing and output-affine preservation passed without labels.
- Real prediction parity covers three patient-1 central slices (plus inference on their neighbors), not all 60 series or real rotated/oblique volumes. Highest-angle acquisition was checked by headers only; all 48 stored orientations were checked synthetically.
- Enhanced/multiframe DICOM, sheared/nonuniform NIfTI geometry, 4D time/echo inputs, unknown spatial units and beyond-tolerance obliquity are unsupported, not silently repaired. Metadata tables cannot establish pixel integrity.
- Feasibility tool detects `.dcm` files in directory mode; differently named files require a documented inventory or extension before use. No hidden comprehensive-format claim.
- External Stage B range selection, metric computation and annotation-file mapping are not run here. Frozen comparators remain registered and unchanged; this round's executable check covers V3.1-base/shift only.
