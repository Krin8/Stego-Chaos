from pathlib import Path
import hashlib,json,datetime
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[1]
def sha(p):
 if p.stat().st_flags & 0x40000000: raise RuntimeError(f'Online-only: {p}')
 return hashlib.sha256(p.read_bytes()).hexdigest()
def put(name,s):
 with (OUT/name).open('x') as f:f.write(s)
timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat()
source=ROOT/'audit/round12/prototype_rerun/FROZEN_V32.json'
frozen=json.loads(source.read_text());doc=(source.with_suffix('.md')).read_text()
contract='''# Round 13 frozen external contract

Status: preparation only; external, single run is the eventual evaluation status, NOT a completed run. Label-free inference with label-assisted development choices. No training. All CHAOS patients informed earlier development.

## Fixed arms
CT at input448: A1 P-B12, all20 CHAOS K8 teacher/naming/prototype fit following Round12 prototype fold procedure, generalized to all20, seed0, D2 teacher threshold0.30, prototype readout threshold0.20. A2 V3.2 ensemble V12 dense base scale1/threshold0.40. A3 ensemble V12 half-patch shift scale1/threshold0.40. A4 B12 all20 CHAOS K8+N3 F1 threshold0.30. A5 ensemble V12 shift scale1/threshold0.30 (development cross-validated calibration check). No external fitting/naming/prototype/temperature adaptation. All20 A1 assets must be constructed/verified and hashed on CHAOS before external execution; naming abstention yields empty predictions, never a label fallback.
MRI: B1 ensemble V12 base, T1 in-phase scale0.5/threshold0.30, T2 fat-suppressed scale0.5/threshold0.40. B2 ensemble V12 shift at the same settings. B3 ensemble V12 base default scale1/threshold0.50. No selection between arms. Liver, right kidney, left kidney, spleen reported separately; CT liver only.
The exact frozen extraction, prompts, preprocessing and F1 steps are copied below from FROZEN_V32.md. Round13 arm definitions above supersede its historical export/selection wording. No prompt/window/crop/normalization/F1 change; threshold differences are only those explicitly listed. Native-resolution external scoring. No STEGO or EAGLE trained head.

## Adapter contract, inherited Round11
DICOM CT: slope/intercept applied once to stored values to obtain HU. NIfTI: affine RAS to LPS, coded affine in mm, reject conflicting qform/sform, shear or nonfinite geometry; storage slope/intercept applied once, resulting CT values must be HU. Canonical frame has image-left=patient-right and anterior at top. Nearest signed permutation/flips with all axes within2.5 degrees of cardinal axes; no oblique resampling. Preserve inverse native voxel geometry. Sort DICOM by physical position, not filename. CT512 native frame restriction remains; other geometry blocks readiness rather than changing preprocessing. MRI route from documented sequence only, unknown rejected, T1 out-phase excluded. No route by appearance. MRI stored-signal compatibility must be verified from documentation.

## Evaluation contract
Primary: every axial slice of every locked included volume. Secondary: first-to-last target-organ-bearing z slice, with zero margin (0mm), chosen from labels in Stage B only; disclose label-defined range and report separately. Organ-specific secondary range; MRI four-organ secondary summary also reports the union range for consistent denominators. No-organ volume has no secondary range (NA); remains in primary.
Patient-pooled TP/FP/FN, IoU=TP/(TP+FP+FN), Dice=2TP/(2TP+FP+FN). Fully absent annotated organ + empty prediction scores1; absent annotated organ + any prediction scores0. Missing/unannotated organs are NA, not background. Report absent cases separately and empty-GT slice counts, slices with false positives, total and mean false-positive pixels. Mean, sample SD(ddof1), min,max over patients. MRI four-organ mean averages exactly four organs within patient then patients, requiring complete annotation. No CT/MRI or T1/T2 pooling. Bootstrap patient vectors jointly,95% percentile CI,10000 resamples,seed20261104. Paired mean CIs: A1-A5,A2-A5,B1-B3. No pass/fail thresholds; no multiplicity correction. Report every arm unconditionally including abstentions.

## Execution separation
Readiness is not authorization for evaluation. Stage A image-only predictions for every arm must be hashed/sealed before Stage B label access. This round permits no external label contents, label hashes, or scores. No parameter changes from external statistics, appearance or results. Preserve failed artifacts and document bugs; any method change requires approval. Ask user before the external run.

## Verbatim development freeze (historical context preserved)
'''
put('FROZEN_EXTERNAL.md',contract+'\n'+doc)
put('FROZEN_V32_SOURCE.json',json.dumps(frozen,indent=2)+'\n')
declared='''# Round 13 declaration — external readiness only

Declared UTC: TIMESTAMP
No external read has occurred in Round13 before this declaration. Earlier development-source documentation was inspected only. No earlier artifact may be modified. New files only audit/round13. No training, network, installs or downloads. Existing online-only inputs are reported, not hydrated. No state-changing git commands.

## Cohorts and provenance gate — user amendment accepted before pixels
Use the already downloaded local AMOS CT and MRI. Exact roots are resolved by directory inventory and local download/extraction records after this seal, written to COHORT_PROVENANCE.json. Such resolution changes no method. Record official source URL, exact release/version, archive/file checksums for each modality and whether distribution is an original official copy. Read local documentation and extraction/download logs only first. Do not read archives containing labels to hash or inventory their bytes; use existing archive verification records, otherwise mark checksum verification missing. Verify local image-file hashes only after public-label eligibility is established. If official provenance cannot be established or copy is a preprocessed mirror, STOP and ask the user. Do not infer provenance from an AMOS-looking filename.
Only public-label training and validation cases qualify. Establish pairing by documentation and file path existence/stat only; never open a test/unlabeled image. No external labels opened or hashed in this readiness round. No label-bearing JSON voxel payload allowed. Local dataset documentation label-ID tables may be read.
CT: sort qualifying case IDs numerically then lexically for ties; fixed NumPy default_rng seed20261104 permutation without replacement, chosen before any external image data. Select n as largest in {40,30,20} with projected total five-arm runtime<=24h. Runtime model uses only the3 CHAOS patient measurements; conservative per-slice time is maximum across those CT patients, times all slices from metadata in candidate n (header dimensions only, never intensity statistic). If timing excludes shared model load, add measured load/preparation once. If n20 exceeds24h, STOP and ask. If candidates fewer than20, STOP and ask rather than invent another sample size. No image appearance/performance selection.
MRI: all public-label cases uniquely documented as T1 in-phase or T2 fat-suppressed. Unknown sequence is not inferred. If sequence cannot be determined from metadata/documentation, STOP and ask. If fewer than10 eligible patients for any sequence/organ, STOP and ask. Annotation completeness and patient independence must be documented; case count alone is not verified patient count.
CT HU check only after provenance, public-label qualification and case lock: image statistics without labels, native storage scaling recorded. Report quantiles/min/max and fractions in plausible air/soft-tissue ranges as consistency evidence; statistics cannot prove units. HU units also require authoritative documentation. Apply frozen[-150,250] window unchanged; do not calibrate from external pixels. No external model predictions in this round.

## Work order
0. Write/hash FROZEN_EXTERNAL.md and this declaration before any external reads. Record UTC and source identities. Exact prompts in frozen file are unchanged.
1. Metadata-only local census, official provenance/licence/version/source URLs/checksums, public-label case inventory. No network. Stop on provenance failure.
2. Documentation-only label compatibility (ID mapping/laterality/completeness), MRI routing and minimum counts. Stop on unidentified sequence or count failure. Unknown licence/permission blocks external execution.
3. Copy adapter into this output only. Synthetic geometry/all48 permutation-flip tests, label-ID mapping on synthetic labels, CHAOS regression via same adapter, no actual masks. No imports executing scoring. Exact native inverse must round-trip synthetic labels and image geometry; masks bitwise compared to saved predictions, probabilities tolerance1e-6. New A1 all20 prototypes are CHAOS-only label-free, from frozen all20 teacher procedure, never external-derived.
4. If eligibility gates pass, image-only orientation montage for three predetermined eligible cases per modality (first3 in frozen randomCT order; smallest3 IDs per MRI sequence), central slice by headerdimension, input with axis markers, no labels/predictions. CT intensity check permitted only for those locked public-label images. Metadata geometry rules cannot be changed from appearance.
5. Dry run all applicable arms through the same external entry on three full CHAOS patients per modality: CT IDs1,2,3; T1 IDs1,2,3; T2 IDs1,2,3, physical ordering, labels disabled. This expands '3 CHAOS patients' across modalities to measure every arm. Patients chosen before timing/predictions. Record actual complete-patient runtime per arm plus shared extraction/load; no external timing. Resource CPU torch2, no overlap with training. All20 CHAOS fit setup timed separately from per-patient external inference.
6. READINESS.md includes completed/pending checks, input/output manifest SHA, zero-external-label ledger, UNVERIFIEDs, ready/notready and blockers. Ask before external run. A triggered STOP leaves subsequent steps pending rather than silently relaxing the gate.

## Fixed statistical and method rules
All arms, slice policies, absent-organ handling, FP reporting, confidence intervals and frozen parameters are in FROZEN_EXTERNAL.md and apply unchanged. No success categories. Eventual status external,single run; no external-derived modifications, no tuning. Every output number cites its producing file. All development patients informed earlier choices. Code changes limited to new tooling; earlier artifacts read-only.

## Label-use ledger policy
Record every attempted file open including rejected label opens. External label opens=0. Development label opens=0 (synthetic labels and sealed prediction masks are not ground truth). No external label hashing. Public-label availability checked by stat/path, not contents. If local archive checksum includes labels, consult a prior checksum record only. Synthetic IDs are declared explicitly, never inferred from real masks. No scoring in this round.
'''.replace('TIMESTAMP',timestamp)
put('DECLARED_EXTERNAL.md',declared)
manifest={'timestamp_utc':timestamp,'external_reads_before_declaration':0,'files':{name:sha(OUT/name) for name in ['FROZEN_EXTERNAL.md','DECLARED_EXTERNAL.md','FROZEN_V32_SOURCE.json','declare.py']},'sources':{str(source):sha(source),str(source.with_suffix('.md')):sha(source.with_suffix('.md'))}}
put('DECLARATION_MANIFEST.json',json.dumps(manifest,indent=2)+'\n')
put('DECLARATION_MANIFEST.sha256',sha(OUT/'DECLARATION_MANIFEST.json')+'\n')
print(json.dumps(manifest,indent=2))
