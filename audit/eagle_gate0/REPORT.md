# Gate 0 CT cue quality

All scores below are optimistic train200 diagnostics; no validation labels read. No head training.

|Cue / eigen k|Best-segment IoU %|Recall %|Precision %|Boundary F1 %|Cross-image subset IoU %|Seconds/image|Pass|
|---|---:|---:|---:|---:|---:|---:|---|
|V1|53.860|81.366|63.954|74.176|62.607|0.036|False|
|reference|58.490|74.547|77.255|81.085|68.420|0.000|False|
|V0_auto|36.221|74.060|42.020|59.315|43.916|0.054|False|
|V0_4|46.919|77.764|55.568|67.278|55.639|0.054|False|
|V0_8|57.340|80.360|69.243|77.412|65.851|0.054|False|
|V2_auto|26.486|68.146|30.694|53.357|28.343|0.070|False|
|V2_4|47.340|76.400|56.526|67.769|54.827|0.070|False|
|V2_8|58.915|77.666|73.044|79.891|67.585|0.070|False|
|V3_auto|26.233|67.889|30.572|52.981|29.653|0.070|False|
|V3_4|47.076|75.255|56.446|67.926|55.455|0.070|False|
|V3_8|57.775|77.855|72.549|79.169|66.581|0.069|False|
|V4_auto|26.493|68.318|30.779|53.083|30.115|0.069|False|
|V4_4|47.159|75.543|56.480|68.022|54.863|0.069|False|
|V4_8|57.309|78.098|72.120|78.604|66.247|0.069|False|
|V5_auto|50.798|68.800|70.581|76.062|60.950|0.017|False|
|V5_4|57.381|70.537|80.427|83.465|66.308|0.016|False|
|V5_8|56.552|67.596|82.576|83.077|65.234|0.016|False|
|V6_auto|25.917|66.407|30.501|53.384|27.903|0.056|False|
|V6_4|46.948|76.808|55.622|67.660|55.599|0.055|False|
|V6_8|57.525|79.313|69.874|77.814|66.059|0.055|False|

## Decision
No variant passed. No cue recommended for a new head-training gate.
At least one adapted row beats V1 on single-segment IoU.

## Spatial-cutoff audit
src_eagle/vendor/eigen_modules.py:191 defines compute_color_affinity(radius=1) with cutoff at line203; active color_affinity at221–231 has no cutoff, and lalign calls it at273. The active graph uses adj_code at274, replaced by frozen-key A_seg in this diagnostic as declared. Train8 ranges and mass fractions: graph_train8.json. First18 eigenvalues, full spectrum extrema/trace, automatic k and gap for each image: spectra.json.

## Evidence and limits
Producer of every new numeric result: run.py. Calibration: calibration.json; scores: <row>_scores.json; spectrum: spectra.json; runtime excludes cached extraction and separately lists descriptor grouping. Reference graph runtime is unmeasured (0 sentinel; precomputed reference). All per-patient/per-slice numbers are saved in score files.
Figures: cue_comparison.png / cue_comparison.pdf; eigenvectors.png. Historical validation figure slices replaced with fixed training slices to respect the closed-label rule; fixed_slices.json records them.
Graph construction and descriptor clustering sealed before labels: stageA_seal.json. Training labels only for scoring and selection; train row hashes are in run_provenance.json. No deployment naming or held-out performance established. Label-free cue quality does not establish downstream head-training improvement. Eigenvectors have arbitrary sign and may rotate within degenerate eigenspaces. No further seed variability measured. Earlier fixed validation figure reproduction: UNVERIFIED by design.

## Input/output hashes
See stageA_seal.json, run_provenance.json and final_manifest.json.

## Verified interpretation and spectrum summary

No row passes the declared gate. V2/k8 is the highest cross-image cue candidate, but is not recommended for a training gate: best-segment IoU58.9150%, V1 53.8599% (+5.0551 points), V0/k8 57.3404% (+1.5746 points); cross-image67.5849% vs reference68.4199% (-0.8349 points). It satisfies the V1 improvement and reference proximity checks, but fails the required five-point improvement over V0. These values come from run.py -> results.json.
Several fixed-k spectral cues beat per-image k-means in metric(a); it would be false to say none does. None satisfies the entire pass criterion. No next head-training cue is recommended under this gate.
The frozen global reference reproduces68.4198534% cross-image patient-pooled IoU. Its metric(a),58.4901%, is a different statistic: per-slice oracle single-cluster IoU averaged within each patient, then across patients. Do not compare these two numbers as the same metric.
Off-diagonal train8 A_color range: 0.968479574 to 1.000000000; A_seg range: 0.000000000 to 0.999992967. Per-image color means span 0.993816376–0.996139586. Color graph mass spans 64.817–67.824%. Source: graph_train8.json, run.py. This differs from the earlier95–97% figure because this task deliberately replaces learned-code adjacency with normalized frozen-key adjacency; do not carry that earlier mass fraction into this graph.

|Variant|Automatic k frequency (images)|Full-spectrum maximum range|
|---|---|---|
|V0|{2: 135, 3: 47, 4: 18}|1.000000005–1.000225605|
|V2|{2: 194, 3: 6}|1.012382665–1.014963899|
|V3|{2: 194, 3: 6}|1.012275970–1.014963395|
|V4|{2: 194, 3: 6}|1.011972628–1.014598626|
|V5|{2: 120, 3: 67, 4: 13}|1.004818403–1.018026153|
|V6|{2: 194, 3: 6}|1.000000021–1.000839423|

Automatic eigengap selection overwhelmingly chooses two nontrivial vectors on the full graphs. Fixed eight-vector cues perform much better in this declared sample; the mechanism of the gap heuristic’s poor organ specificity is not established. Full first18 eigenvalues, selected gaps and trace are in spectra.json. V1 and frozen global K8 have no eigen spectrum.

## Figure inspection
cue_comparison.png was visually inspected. On the eight fixed training slices, V3/auto frequently mixes liver with broad abdominal tissue and fragments the selected region; V2/k8 better isolates liver-shaped regions in several slices, but also includes spatially separated non-liver patches. In the tiny-liver slice (patient25), all shown oracle segments greatly exceed the annotated liver. Colors are per-image segment IDs, not globally matched organ names. The red contour is the training-label-selected best segment. Figures cannot be interpreted as label-free organ predictions.

## Verification and scope caveats
All Stage A output hashes match; declaration hash matches; run exited0. Exactly200 explicit training target rows were recorded, no validation target rows. No head training or pipeline changes were performed. The cached tensor warning in run.log concerns read-only NumPy storage; interpolation only reads it, and no operation writes through that tensor.
V1 uses normalized frozen keys to hold the source equal to A_seg; the final-token global K8 reference uses a different feature tap. This is a CT-adapted comparator, not a numerical reproduction of the paper Table3 experiment. Radius1 is the unused local helper default adopted in the declaration, not a verified published radius. Body restriction uses the declared image-only windowed threshold; it is not an organ mask.
Runtime in the main table includes graph/eigensolve and local k-means but excludes shared preparation of pixel descriptor affinities, cache extraction and scoring. Shared group-fit time is in results.json. Reference runtime0 is an unmeasured sentinel, not a measured zero-cost run. End-to-end deployment runtime: UNVERIFIED.
Historical fixed validation figures were intentionally replaced by train-only figures; validation figures remain UNVERIFIED. Single k-means seed and train-selected oracle scoring do not establish generalization or downstream head-training gains.

Producer of this summary: verify_report.py, reading only already-produced numeric artifacts. Verification hashes: verification.json.
