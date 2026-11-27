# EXPLORATORY / POST-HOC overlay observations

Visual descriptions, not clinical diagnoses or revised ground truth. Producers: images.py, sealed Round13 counts.

## amos_0349

Across the displayed slices, predictions extend laterally/posteriorly beyond the annotated region, with anteromedial annotated portions missed. All three arms show a similar broad discrepancy. Some prediction-only areas look contiguous with liver-like parenchyma in the image. Whether this is incomplete annotation, alignment, or segmentation spill is UNVERIFIED; the official masks and scores are retained.

Source: figures/amos_0349_overlays.png; hu_cases/amos_0349.json.

## amos_0063

All three preselected central-range slices have zero annotated liver pixels and nonempty predictions. The saved GT range contains 63 slices, but only 27 have any annotated liver: 36 internal slices are empty. This is a measured coverage discontinuity, not proof of an annotation error. Liver-like tissue is visible on the panels; incomplete annotation, geometry disagreement, and annotation policy remain UNVERIFIED. These slices were not replaced or excluded.

Source: figures/amos_0063_overlays.png; hu_cases/amos_0063.json.

## amos_0035

Predictions capture much of the posterior/lateral annotated region but miss a substantial separate anterior/medial annotation component. Some annotated areas appear close to the cardiac/lower-thoracic region. Annotation identity or alignment cannot be established from these panels. All arms are scored against the unchanged official label.

Source: figures/amos_0035_overlays.png; hu_cases/amos_0035.json.

## amos_0225

A1/A4 mostly follow the annotated boundary on these central slices; A5 shows more circumferential spill into the adjacent lower-attenuation rim. This is an arm-specific spill example, not evidence for a causal contrast-phase diagnosis.

Source: figures/amos_0225_overlays.png; hu_cases/amos_0225.json.

## amos_0155

All arms miss a separate anteromedial annotated component on the displayed slices. A4 additionally extends into a kidney-like posterior region at z64. The central panels do not establish the cause of the whole-case score.

Source: figures/amos_0155_overlays.png; hu_cases/amos_0155.json.

## amos_0071

All arms cover most of the annotated liver in the selected central slices. Remaining differences are local boundary misses, small medial extensions and patchy prediction-only regions. The whole-case score also includes all other slices.

Source: figures/amos_0071_overlays.png; hu_cases/amos_0071.json.

