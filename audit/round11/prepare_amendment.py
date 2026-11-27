from runtime import *
install('amendment')
import difflib
s=json.loads((OUT/'HEADER_SURVEY.json').read_text());tol=s['tolerance_deg']
amend=f'''# Pre-run orientation amendment

Timestamp UTC: {stamp()}. Header source: HEADER_SURVEY.json and ANGLE_TABLE.csv; producer survey_headers.py. {s['files']} headers, {s['series']} series; no pixel-value or label access. Maximum angular deviation {s['max_angle_deg']:.12f} degrees. Proposed maximum: **{tol:.1f} degrees**, obtained by rounding up to the next 0.1 degree, with a floor of 0.1 degree. No performance criterion was used.

For every DICOM slice normalize increasing-column and increasing-row direction vectors; normal = normalized cross product. Angle = acos(max absolute Cartesian component). Require distinct nearest axes, normal nearest superior/inferior, unit vectors within 0.001 and dot product <=0.001 in magnitude. All three angles must be <={tol:.1f} degrees. No interpolation or resampling: transpose/flip into nearest +L columns/+P rows. These are dominant directions; residual obliquity remains. Keep IOP, IPP, spacing, native shape and exact inverse. Sort by IPP projected onto the series normal, not filename, InstanceNumber or z alone. Reject duplicates, inconsistent orientations and nonuniform positions for a single-affine NIfTI conversion (a DICOM slice list may preserve irregular spacing).

For NIfTI, convert affine world RAS to LPS by diag(-1,-1,1,1). Require a coded affine, mm units, nonsingular finite 3D geometry, no significant shear (normalized axis Gram matrix within 0.001 of identity); conflicting coded qform/sform (>0.0001 mm absolute coefficient tolerance) is rejected. Apply nearest signed 3D axis permutation to (superior slice, posterior row, left column). Store the original affine and voxel-index transform; inverse-permute predictions to original voxel indexing before scoring. No angle-correction resampling. All 48 stored-axis order/sign combinations are supported; actual substantially oblique anatomical planes are not. No coordinates are inferred from pixel/label appearance.

CT NIfTI is already HU: NIfTI data scaling is applied by the loader once, then the frozen CT window/quantization; no second DICOM rescale. MRI signal compatibility and documentary sequence mapping must be supplied before external execution. This expands input handling only; prompts, frozen settings and F1 remain unchanged. The Round9 appendix is historical and its external-geometry UNVERIFIED wording is superseded only by these local adapter tests, not by external validation.
'''
(OUT/'AMENDMENT_ORIENTATION.md').write_text(amend)
old=(ROOT/'audit/round10/EXTERNAL_PREREG.md').read_text();new=old
start=new.index('DICOM orientation uses');end=new.index('\n\n## 3.',start)
new=new[:start]+amend[amend.index('For every DICOM'):amend.index('\n\nCT NIfTI')]+new[end:]
new=new.replace('**M=0 slices** on either side in physical order','**M=0 mm** on either side measured along the physical slice normal (unchanged from the previous zero-slice margin; do not round by slice count)')
needle='CT DICOM HU = stored pixels * RescaleSlope + RescaleIntercept.'
new=new.replace(needle,'NIfTI cohort sequence documentation: **USER** (document/version, table row or metadata key, exact signature per sequence, acquisition phase/fat-suppression evidence and case-to-sequence table hash). Route uniquely to CT, T1DUAL or T2SPIR; unknown/ambiguous/out-phase sequences are excluded with no fallback. Affine convention/units and intensity scaling provenance: **USER**. CT NIfTI must already contain HU after NIfTI slope/intercept scaling, applied once; MRI must match the frozen signal contract. No guess from filename or appearance.\n\n'+needle)
start=new.index('This round predicts the three pre-existing');end=new.index('\n\nNo external execution',start)
new=new[:start]+'''Round11 surveys all CHAOS series using headers only; tests all 48 signed NIfTI axis permutations on synthetic volumes, and converts three adjacent central slices of patient 1 per sequence to NIfTI. It compares the central slice against DICOM inference, base and shift, with labels disabled: exact voxel/preprocessed-input parity, bitwise masks, probability absolute tolerance 1e-6. Metadata-only feasibility counts series using the frozen exact CHAOS signatures, or prospective USER documentation tables; these counts do not establish licence, completeness or clinical eligibility. Margin is now expressed in mm with M=0, preserving the previous range. Round10 sample-size estimates remain planning-only. All development patients were previously scored.''' +new[end:]
new=new.replace('## Appendix: exact frozen source, verbatim','## Appendix: exact frozen source, verbatim (historical; input-adapter amendments above supersede external input restrictions)')
(OUT/'EXTERNAL_PREREG.md').write_text(new)
(OUT/'PREREG_DIFF.patch').write_text(''.join(difflib.unified_diff(old.splitlines(True),new.splitlines(True),fromfile='audit/round10/EXTERNAL_PREREG.md',tofile='audit/round11/EXTERNAL_PREREG.md')))
(OUT/'PREREG_HASH.json').write_text(json.dumps(dict(timestamp_utc=stamp(),sha256=sha(OUT/'EXTERNAL_PREREG.md'),previous_sha256=sha(ROOT/'audit/round10/EXTERNAL_PREREG.md'),orientation_amendment_sha256=sha(OUT/'AMENDMENT_ORIENTATION.md')),indent=2)+'\n')
