# Round13 external readiness

**READY for the declared single-run CT evaluation and sequence-unknown MRI stress test, pending explicit user authorization.** External predictions and scores have not been produced. Label-free inference with label-assisted development choices. All CHAOS patients informed earlier choices.

## Cohort and fixed case lock

- Official AMOS archive DOI10.5281/zenodo.7262581, https://zenodo.org/records/7262581. The local download request records v2. The archived dataset.json records internal release1.0,01/05/2022. These release strings are preserved explicitly.
- Mixed-modality local root `/Users/navneetbavineni/Library/CloudStorage/GoogleDrive-navneetbavineni@gmail.com/My Drive/STEGO/external_data/amos22/extracted/amos22`. Public imagesTr/labelsTr and imagesVa/labelsVa only. The validated local archive supplies image bytes directly where necessary. Test cases remain excluded.
- README case rule is ID<500 for CT and ID>=500 for MRI. It gives no per-case sequence, phase or plane. README was made local and matched byte-for-byte to the copy inside the verified official archive.
- CT has300 publicly paired cases.208 meet the inherited native512x512 contract.92 larger-frame cases are excluded without resampling. The frozen random ordering uses NumPy default_rng(seed20261104) over sorted eligible IDs.
- CT sample is40 cases,6476 slices. The measured conservative five-arm projection is1.109hours, below24hours. Candidate n30 projects0.884hours and n20 projects0.655hours. Selection used CHAOS timing and external header slice counts only. Case IDs and all header metadata are fixed in EXTERNAL_CASE_LOCK.json.
- MRI has60 publicly paired volumes.58 satisfy the stored-plane/geometry check. Excluded IDs areamos_0508, amos_0538. Exact angles/reasons appear in MRI_EXCLUDED.json. Every included volume receives BOTH frozen T1 and T2 routes, each with B1,B2,B3. This is explicitly a sequence-mismatch stress test. No per-volume route selection or choice between arms is allowed. True sequence-specific primary MRI evaluation remains unavailable.
- Case IDs are the reporting units. Unique-patient independence cannot be independently established from the supplied metadata and remains UNVERIFIED. Counts above describe volumes/cases.

Producers are header_census.py and select_ct_runtime.py. The source-header ledger contains360 reads and zero pixel-array accesses. The case lock precedes CT pixel-statistic inspection.

## Integrity and licence

| File | Current MD5 | Official comparison | Result |
|---|---|---|---|
| labeled_data_meta_0000_0599.csv | 524fdc33d32ca06b37ae4b5ff4ddf5f4 | 524fdc33d32ca06b37ae4b5ff4ddf5f4 | MATCH |
| amos22.zip | 67717b2a483ac0744c89c3016b7aaef7 | 67717b2a483ac0744c89c3016b7aaef7 | MATCH |

Archive SHA256 is `d2fbf2c31abba9824d183f05741ce187b17905b8cca64d1078eabf1ba96775c2`. Current checksums were produced by verify_amos.py and recorded in AMOS_CHECKSUMS.json. The whole archive was hashed as authorized opaque bytes, including compressed label bytes. No label member was decompressed or interpreted. Each subsequently inspected image member passed ZIP CRC and the frozen header hash and has its own SHA256 receipt. Exact equality of every extracted filesystem copy remains unnecessary for this archive-backed loader and UNVERIFIED for copies not inspected.

LICENCE.txt preserves the three user-supplied statements verbatim, Zenodo CC BY4.0, dataset.json CC BY-SA4.0, AMOS paper CC BY-NC-SA. The working restriction is attribution, non-commercial, share-alike. No redistribution of data or derived masks is planned. The paper licence text has not been independently verified here. This working assumption does not resolve the differing licence records.

## Frozen arms

| Arm | Method | Route/settings |
|---|---|---|
| A1 | All20 CHAOS B12 K8 teacher + medoid prototypes | teacher0.30, readout0.20 |
| A2 | V3.2 V12 dense base | CT scale1, threshold0.40 |
| A3 | V3.1 ensemble shifted map | CT scale1, threshold0.40 |
| A4 | All20 CHAOS B12 K8+N3 F1 | threshold0.30 |
| A5 | V3.1 ensemble shifted calibration check | CT scale1, threshold0.30 |
| B1-T1 / B2-T1 | dense base / shifts | T1 template/preprocessing,scale0.5,threshold0.30 |
| B1-T2 / B2-T2 | dense base / shifts | T2 template/preprocessing,scale0.5,threshold0.40 |
| B3-T1 / B3-T2 | V3.1 default dense base | respective template/preprocessing,scale1,threshold0.50 |

All MRI routes run on all58 included scans. Every CT arm runs on the same40 locked cases. Frozen prompts,448input,28x28base grid,shift offsets,F1 morphology and mean/std are in FROZEN_EXTERNAL.md. No method was selected from AMOS pixels. The all20 A1/A4 assets were built from2341 CHAOS slices with the exact Round12 K8 fit/naming and medoid procedure. N1=N2=N3=C6. Prototype temperature is0.127704427528. Asset seal `409455489858db6154e67b3715ac2bcd2d597a25ac9336f29da004a5ec0e106c`. Producer build_chaos_assets.py, using copied prototype_helpers.py and refinement_helpers.py. Neural-network weights remained frozen, and no gradient training ran.

## CHAOS timing through the shared prediction entry

CT patients1,2,5 are the three lowest available IDs. Patient3 in the initial literal plan did not exist. This metadata-only fixture correction was declared and rehashed before inference. MRI uses patients1,2,3 per sequence. CPU torch threads2. Timings include preprocessing, all forward passes and prediction writing. Per-arm seconds below allocate shared base-forward time across arms and shared shift time across shifted arms. They are amortized contributions, not separate standalone process timings. Model load is recorded separately in TIMING_TABLE.csv. The external estimate includes one model load. Archive decoding, later statistical scoring and machine variability remain outside this estimate.

| Patient | Slices | A1 s | A2 s | A3 s | A4 s | A5 s | All arms elapsed s |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 93 | 4.46 | 4.20 | 21.84 | 4.39 | 21.82 | 57.07 |
| 2 | 81 | 3.79 | 3.69 | 19.11 | 3.73 | 19.10 | 49.73 |
| 5 | 95 | 4.55 | 4.30 | 22.34 | 4.48 | 22.34 | 58.39 |

| Sequence | Patient | Slices | B1 s | B2 s | B3 s | All arms elapsed s |
|---|---|---:|---:|---:|---:|---:|
| T1DUAL | 1 | 25 | 1.59 | 10.91 | 1.59 | 14.16 |
| T1DUAL | 2 | 21 | 1.44 | 9.30 | 1.43 | 12.22 |
| T1DUAL | 3 | 21 | 1.45 | 9.41 | 1.45 | 12.37 |
| T2SPIR | 1 | 24 | 1.55 | 10.39 | 1.55 | 13.56 |
| T2SPIR | 2 | 23 | 1.67 | 10.21 | 1.68 | 13.62 |
| T2SPIR | 3 | 21 | 1.58 | 10.28 | 1.59 | 13.51 |

Producer external_eval_v32.py, outputs timing/<sequence>/TIMING.json and STAGE_A_SEAL.json. The same Runner.run_slice is used by the prepared external driver.

## Converter and regression gates

| Check | Outcome |
|---|---|
|48 signed axis permutations | PASS, exact native inverse |
|9 invalid geometry/unit/scaling cases | PASS, fail closed |
|AMOS label-ID mapping on synthetic volume | PASS,48 orientations and3 rejection cases |
|CHAOS DICOM to NIfTI conversion | PASS on9 patient/sequence fixtures,33 arm comparisons, zero pixel differences |
|Saved Round12 prediction regression | PASS,24 fixed-slice arm comparisons, zero pixel differences |
|All20 CHAOS fit and naming | Sealed, C6 accepted by N1/N2/N3 |
|External stage execution | Prepared, requires later explicit approval receipt |

GEOMETRY_TESTS.json, LABEL_MAPPING_TESTS.json, CONVERSION_REGRESSION.json and SAVED_REGRESSION.json contain producing scripts and input/output hashes. Conversion first encountered unequal CT patient5 slice spacing and rejected a single affine for that three-slice stack. The failed attempt is preserved in conversion_attempt1/. The corrected fixture retained that rejection and checked the exact central single slice, with no interpolation. CONVERSION_BUG_RECORD.json documents this pre-external implementation correction. Actual per-slice DICOM timing continued to use every original slice.

## Image-only checks

CT_INTENSITY_CHECKS.json contains all40 locked-volume statistics and input receipts. Stored slope is1 for every checked CT.20 volumes use intercept−1024 and20 use intercept0. NIfTI scaling is applied exactly once before the unchanged[-150,250]window. Every checked volume has air-range support, with fractions between0.3870 and0.6232 in[-1100,−700]. These statistics support HU plausibility. Physical HU calibration cannot be proven from image values alone.

CT_ORIENTATION.png shows the first3 fixed random CT cases. MRI_ORIENTATION.png shows the smallest3 eligible MRI IDs. I inspected both images. Their anterior/posterior display and posterior spine placement are consistent with the affine-derived orientation. Anatomical appearance did not change any frame or route. Left/right names are supplied by header geometry, without label corroboration. MRI sequence was not inferred. Display percentile scaling in the MRI montage is for visualization only.

MRI_EXCLUDED.json records the two exclusions under the inherited2.5degree limit. Affines identify the stored slice plane. Original acquisition plane after any upstream resampling remains UNVERIFIED.

## Evaluation contract and authorization gate

Primary uses all axial slices. Secondary uses the StageB label-defined first-to-last target-organ-bearing range with0mm margin. Patient-pooled IoU/Dice, patient mean/sample SD/min/max, patient bootstrap95% with10000 resamples and seed20261104. Paired CIs are A1−A5,A2−A5,B1−B3 for each MRI route. Report every arm, empty-GT FP pixels and slice counts, absent organs and abstentions. No CT/MRI or route pooling and no pass/fail thresholds. Missing annotation is not background. Detailed denominator and empty-mask rules are in FROZEN_EXTERNAL.md.

The prepared command, to run only after user approval and creation of its hash-bound authorization receipt, is

```bash
python3 audit/round13/external_stage_a.py --authorization audit/round13/EXTERNAL_RUN_AUTHORIZATION.json
```

No authorization receipt was created. The driver uses the tested shared inference entry, accepts only the fixed public-label case list, seals all image-only predictions, and ends before scoring. Whole-cohort external orchestration is unexecuted. The later StageB scorer must verify that global seal before opening masks. It is not run in this readiness task.

## Label-use ledger

- External label files opened or independently hashed,0.
- External label members decoded/interpreted,0.
- CHAOS ground-truth mask files opened,0.
- External image headers read,360.
- External image members decoded for the authorized CT intensity check,40.
- External image members decoded for the authorized MRI orientation montage,3.
- External model predictions/scores,0.
- Archive bytes hashed,24234336519, including compressed label members as specifically authorized opaque content.
- Authorized hydration completed for the README and219 CHAOS CT image files. No external image or label download was performed.

LABEL_USE_LEDGER.json distinguishes direct file opens, archive hashing and decoded image members. Synthetic test volumes contain generated integers only. Earlier project source and result contents were left unchanged. Availability flags changed only through authorized hydration.

## UNVERIFIED and limits

- MRI sequence and true sequence-specific transfer. The declared result is a mismatch stress test over both frozen routes.
- Original acquisition plane where upstream resampling could have changed stored axes.
- Independent patient identities beyond AMOS case IDs. Bootstrap interpretation assumes one independent case per patient.
- Exact physical HU calibration from external documentation. The image-only range/scaling checks passed plausibility assessment.
- Paper licence wording and the legal reconciliation of licence statements, subject to the user's restrictive working assumption.
- External accuracy, full external orchestration, scoring, and actual full-run runtime. The estimate is based on measured CHAOS inference.
- The native512 contract excludes92 of300 labeled CT volumes. Conclusions apply to the locked eligible subset.

**Readiness decision: ready for the frozen40-case CT run and58-case MRI stress test under the disclosed assumptions, awaiting user permission.** Full manifest identity is recorded in MANIFEST.sha256. No external performance claim is available.
