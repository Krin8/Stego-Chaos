# Pending and UNVERIFIED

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
