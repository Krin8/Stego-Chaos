from runtime import *
r9=ROOT/'audit/round9'
fixtures=json.loads((r9/'DRY_RUN_IMAGES.json').read_text())['images']
install('prepare',[r['dicom'] for r in fixtures])
import pydicom
from geometry_labels import orientation
frozen=json.loads((r9/'FROZEN_V31.json').read_text());fh=json.loads((r9/'FROZEN_V31_HASH.json').read_text())
assert sha(r9/'FROZEN_V31.md')==fh['markdown_sha256'] and sha(r9/'FROZEN_V31.json')==fh['json_sha256']
sigs=[];metadata=[]
for r in fixtures:
 ds=pydicom.dcmread(r['dicom'],stop_before_pixels=True)
 fields={k:str(getattr(ds,k,'')) for k in ['SeriesDescription','ProtocolName','SequenceName','ImageType']}
 rule=orientation(list(ds.ImageOrientationPatient))
 r.update(series_uid=str(ds.SeriesInstanceUID),physical_position=list(map(float,ds.ImagePositionPatient)),sop_uid=str(ds.SOPInstanceUID))
 if r['sequence']!='CT':sigs.append(dict(sequence=r['sequence'],equals=fields))
 metadata.append(dict(sample_id=r['sample_id'],metadata=fields,orientation=rule))
(OUT/'CHAOS_DRY_RUN_IMAGES.json').write_text(json.dumps(dict(schema=2,scope='CHAOS_DEVELOPMENT_ONLY',images=fixtures,sequence_rules=sigs),indent=2)+'\n')
(OUT/'CHAOS_METADATA.json').write_text(json.dumps(metadata,indent=2)+'\n')
# Verify existing baseline artifacts, with their original final manifest.
r7=ROOT/'audit/round7';m=json.loads((r7/'FINAL_MANIFEST.json').read_text());refs=[]
for seed in range(3):
 folder=r7/f'CT_448/k8_s{seed}';files={}
 for name in ['centers.npy','fit.json']:
  p=folder/name;actual=sha(p);assert actual==m['files'][str(p.relative_to(r7))];files[str(p)]=actual
 fit=json.loads((folder/'fit.json').read_text());refs.append(dict(seed=seed,files=files,N3=fit['N3'],temperature=fit['temperature']))
sourcefiles=[r9/'FROZEN_V31.md',r9/'FROZEN_V31.json',r9/'v31_amended.py',r9/'common.py',ROOT/'src/modules.py',ROOT/'src/chaos_preprocessing.py',ROOT/'audit/mri/common.py',ROOT/'audit/mri/round3/mask_rule.py',ROOT/'audit/final_pipeline_n3/segment_ct.py']
(OUT/'SOURCE_IDENTITIES.json').write_text(json.dumps(dict(timestamp=stamp(),files={str(p):sha(p) for p in sourcefiles},ct_baselines=refs,ct_baseline_seed_distinctness='The center hashes are reported; identical seeds are not independent fits.'),indent=2)+'\n')
text='''# External evaluation pre-registration — frozen V3.1

Status: HASHED TEMPLATE; NOT CLEARED FOR EXTERNAL EXECUTION. Fill every USER field, review and hash the completed version before prediction. No external cohort has been accessed. This is **label-free inference with label-assisted development choices**. The CHAOS development patients informed prior choices; this future evaluation is intended to be independent. No prospective transfer claim is made here.

## 1. Cohort, eligibility and case lock

- Cohort name: **USER**. Version/release and accession: **USER**.
- Official source/documentation: **USER**. Licence identifier/version, local permission record and permitted use/publication: **USER**. No licence assertions have been inferred.
- Archive/checksum and root: **USER**. Existing local availability: **USER**. Do not download without separate authorization.
- Inclusion criteria: **USER** (target acquisition types, contrast phases, anatomical coverage, age/population and annotation completeness). Exclusions: **USER** (document objective image/metadata eligibility reasons). No inclusion or exclusion by prediction quality or measured performance.
- Freeze case list (patient pseudonym, sequence/series UID, image hashes, physical slice order, acquisition metadata, annotation completeness) and its SHA256 **USER** before any prediction. Patient independence and no CHAOS duplicate cases: **USER**.
- One eligible series per patient/sequence unless a metadata-only tie rule is frozen here: **USER**. Never choose the best-looking prediction.
- Minimum evaluable independent patients per sequence: **USER**. Planned n and precision target: **USER**, informed by SAMPLE_SIZE.md. Any shortfall is reported; no data-dependent expansion.

## 2. Organ IDs and geometry

Canonical output order: liver, right kidney, left kidney, spleen; separate binary masks can overlap. Kidney names refer to the patient's own right/left, not viewer coordinates. CT primary endpoint is liver only; MRI is exactly these four organs.

External annotation mapping (explicit ID lists; do not assume CHAOS codes): liver **USER**; right kidney **USER**; left kidney **USER**; spleen **USER**; background **USER**; ignore/unannotated **USER**. Mapping provenance/manual and missing-organ policy: **USER**. Unknown IDs and overlaps between ID lists are hard errors. An unannotated organ is missing, not negative. Ground-truth laterality must be confirmed from documentation before scoring; do not infer it from model scores.

DICOM orientation uses ImageOrientationPatient in LPS. Output columns increase toward patient-left (+L); output rows increase posteriorly (+P), so image-left is patient-right and anterior is at top. Apply exact signed in-plane axis permutations (horizontal/vertical flips and transpose), preserving spacing and image/mask association. Direction tolerance is 0.001 per component. Reject absent, nonorthogonal, non-axial or oblique orientation; no undeclared resampling. Store the transform and its inverse and native geometry, and map predictions back to original acquisition indexing for scoring. Sort axial slices by physical ImagePositionPatient z, within one patient/series; reject missing/duplicate locations. A later converter for oblique scans requires a separate documented pre-run amendment, not image-dependent repair.

## 3. Slice policy — applied after prediction

Stage A predicts every acquired slice of the locked eligible series without reading annotations. Stage B primary range is first to last slice with ANY included labeled organ, plus **M=0 slices** on either side in physical order (clamped to series bounds). This is a **label-defined evaluation range**, not label-free case selection. Compute it only after all predictions for all declared arms have been sealed. For CT the included set is liver; for MRI it is the union of all four organs, shared by every arm. If none is labeled present in an otherwise completely annotated case, score the whole acquired series, report separately and include as declared. Missing annotation coverage is not treated as absence.

Secondary range: all slices with nonempty image-only body mask, recorded in Stage A. Report slice counts and exclusions for both policies and every patient. The label-defined range can omit distant false positives, so both policies must be shown. Full-series images and completeness information are **USER** prerequisites.

## 4. Fixed candidate and sequence routing

Primary: V3.1-base, 448 input, V12, 15-word normalized M1/P1/P2/P3 text ensemble, no head, no k-means. Secondary: V3.1-shift with four offsets (0,0),(0,8),(8,0),(8,8), same frozen sequence settings; no arm selection.

CT: scale 1, threshold 0.4. T1 in-phase: scale 1, threshold 0.5. T2 fat-suppressed: scale 0.5, threshold 0.4. T1 out-phase is excluded. External cohort exact SeriesDescription/ProtocolName/SequenceName/ImageType signatures, and documentary evidence of in-phase or fat suppression: **USER**. At least one declared exact signature must match uniquely. Do not infer sequence from pixel appearance or performance. Unknown/ambiguous/contradictory/unsupported sequences: fail closed, record exclusion; no T1/T2 default substitution.

CT DICOM HU = stored pixels * RescaleSlope + RescaleIntercept. Require trustworthy rescale metadata before external use. Window [-150,250] HU, map linearly to [0,1], then frozen uint16 round-trip round(65535*x)/65535. Native 512x512 contract; other CT geometry rejected pending a pre-run amendment. Body >0.05, largest 8-connected component, holes filled, square crop with 5% margin per side, zero padding. No slice-spacing resampling.

MRI uses stored pixel values as in the frozen pipeline (no CT window); signal-unit/rescale compatibility is **USER/UNVERIFIED**. T1 body: Otsu256, disk3 opening, largest component, fill holes, original square crop with 5% margin. T2 image-only repair: threshold >0.25*Otsu, padded disk5 closing, largest component, hole fill; retain full native frame because development crop excluded anatomy. Per-slice body 1st–99.9th percentiles, clip and scale [0,1]; no per-patient normalization. Constant/empty-body: zero image and empty predictions with flags. No three-slice median.

Grayscale replicated to RGB; bilinear antialiased resize448; CLIP mean [0.48145466,0.4578275,0.40821073], std [0.26862954,0.26130258,0.27577711] exactly once. V12 norm1→qkv value→attention.proj→trunk.norm→drop CLS→L2→fp16→fp32→visual projection768→512→L2. Frozen logit scale 85.2322769165039 multiplied by the sequence scale. F1: bilinear inverse crop, guided radius8/eps0.01/reflect, >= threshold, largest 8-connected component, fill holes, padded disk3 closing. Kidneys: one probability field, split whole components by body-box midpoint, largest per side, then fill/close; no overlap arbitration. Canonical right is image-left. Exact prompts and recipes appended below from the frozen document; hashes in the manifest.

## 5. Comparators — frozen before external run

- V3-base: original M1 15 prompts, no ensemble, V12, no shifts, scale1/threshold0.5, same sequence preprocessing and F1. Frozen Round8 reference identities must be checked; never substitute the P1 STEGO head.
- CT V12 K8+N3+F1: existing CHAOS train16 fit from Round7 CT_448/k8_s0..2, fitted/named on CHAOS only, threshold0.5/radius8/eps0.01; reuse centers, fixed N3 ID and fit temperature. No external refit, renaming, centering or temperature fitting. Report all stored seeds; if fits are identical report that fact, not independent replication. Exact center/fit hashes are in SOURCE_IDENTITIES.json.
- No label-Hungarian or per-image subset selection is a primary comparator. No method is adopted based on this cohort.

## 6. Metrics and uncertainty

Compute TP/FP/FN pooled across the declared slice range separately for each patient/organ. IoU=TP/(TP+FP+FN); Dice=2TP/(2TP+FP+FN). Report native-resolution patient values, arithmetic patient mean, sample SD (ddof1), min/max. Equal patient weights, no pooling patients into one large pixel denominator. If both truth and prediction empty, assign1; if truth empty and prediction nonempty assign0; show absent-organ cases separately. Missing labels are not background. For n<2, SD/CI not estimable; no success conclusion.

MRI four-organ mean: arithmetic mean of four organ scores within each patient, then patient mean/SD; require complete annotation of all four organs. Report each sequence separately. Patient-level percentile bootstrap95 CI with 10000 draws and seed20261015; resample patient vectors jointly across organs and arms. Also report paired mean differences vs each comparator with the same bootstrap patient draws. No slice bootstrap or seed-as-patient replication. These CIs are descriptive; no multiplicity correction is applied. Comparisons do not change the frozen candidate.

Success categories, supplied prospectively by USER (do not infer thresholds from results):
- Transfers: CT liver endpoint/threshold **USER**; MRI four-organ and per-organ floor **USER**; whether using mean or CI lower bound **USER**; required coverage/sequences **USER**.
- Partial: exact lower/upper bounds, per-organ exceptions and sequence conditions **USER**.
- Fails: complementary numeric rule **USER**. Ensure categories are exhaustive and nonoverlapping.
No classification can be produced while these fields are incomplete.

## 7. One-run and stage separation

One pre-registered external run across all locked cases and declared arms; no repeated seed or preprocessing search. Stage A processes image-only inventory, writes masks, image-derived body-presence flags, geometry, input identities and all-arm manifest hashes. Stage B is a separate process and cannot open labels until all arms/cases pass the Stage A seal verification. Annotation-derived ranges are computed only then. No external-derived adjustment of prompts, scale, threshold, intensity, crop, morphology, kidney rule, cohort, or exclusions.

Bug policy: preserve and label the failed run and hash its outputs/logs; document an implementation discrepancy and the correction, with no methodology tuning. Re-run Stage A, reseal, then Stage B for every affected comparison, reporting both attempts and why the original is invalid. A methodology change requires a new registration and is exploratory. No silent overwrite or best-run selection.

## 8. Local-only tooling verification and planning

This round predicts the three pre-existing CHAOS fixtures (one CT, T1, T2) and compares to frozen predictions, without masks or scores. Bitwise target; declared tolerance <=0.001 differing binary pixels per organ and <=0.005 maximum probability error against fp16 stored unit-scale reference. Synthetic orientation/label-ID tests do not read real labels. SAMPLE_SIZE.md uses existing Round9 scored CSV summaries only, not reopened masks. It estimates precision using t*SD/sqrt(n), not transfer power. All development patients were previously scored.

No external execution until USER fields, metadata and licence eligibility, case list, supported geometry, annotation completeness, minimum n and explicit execution authorization are complete. Real external compatibility remains UNVERIFIED even if local tests pass.

## Appendix: exact frozen source, verbatim

'''
text+=(r9/'FROZEN_V31.md').read_text()
(OUT/'EXTERNAL_PREREG.md').write_text(text)
(OUT/'PREREG_HASH.json').write_text(json.dumps(dict(timestamp_utc=stamp(),path='EXTERNAL_PREREG.md',sha256=sha(OUT/'EXTERNAL_PREREG.md'),status='template_USER_fields_incomplete',frozen_hashes=fh),indent=2)+'\n')
print('Prepared and hashed pre-registration; no label files opened.')
