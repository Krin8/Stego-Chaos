# Round22 implementation details (no change to grids or decision rules)

The common path is `core.py`: imported frozen inverse-shift/guided-filter/morphology functions; patch-space z smoothing; native 2D F1 rendering; then native 26-connected component choice. `parity_core.py` verifies this exact common path on all 128 cases before `arms.py` can start. The initial `parity.py` harness independently reconstructs the same null and its evidence is retained.

S3 uses the frozen N2 body construction from `audit/naming/stage_a.py`: raw HU > -500, opening disk radius 5, largest 8-connected component, hole filling. Bounding-box normalized pixel coordinates use the frozen endpoints (xmin/xmax and ymin/ymax). The declared liver prior is patient-right half; spleen is patient-left and posterior half. An empty body has no prior support; the declared zero-weight tie falls back to unweighted evidence mass. No label enters this choice.

S1 sigma and thresholds are selected on outer-training cases per organ. The fixed-sigma S1_1 and S1_2 rows are also reported, with thresholds selected in the same folds, so neither declared sigma is hidden. S0 is never reselected. Every Part B null is checked again against the sealed B1 before that case's candidates are saved.

Part C's unshifted V12 tokens exist in the Round18 cache; the three offset-token caches do not exist there. The run therefore reuses verified unshifted tokens and times regeneration of the three shifted views on 20 slices before continuing. The frozen model, ensemble construction, projection and CLIP scale remain unchanged. New vocabulary entries are only those in the hashed Round21 PROMPTS.json. Sampled connectivity operates on every-third slices and is disclosed separately from all-slice B1.

Predictions are sealed before candidate scoring. Scoring produces per-case sufficient counts for all candidates, and calibration explicitly indexes only the outer-training case list. Held-out metrics never enter that selection. The inherited Round19 scale selection is a development choice and is not undone by this round.
