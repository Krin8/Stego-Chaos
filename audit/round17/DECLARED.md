# Round 17 — spleen headroom diagnostic

Declared before new extraction or label reads. No neural training, downloads, installs or network. Earlier artifacts read-only. DEV CT only; TEST features/labels and MRI forbidden. Liver pipeline unchanged. All outcomes exploratory; no method selection or naming changes follow this audit.

## Population, frames, metrics
128 Round15 DEVELOPMENT cases; exact Round16 five group outer folds (seed20261111), copied below and hashed. Every-third whole-volume slices offset0 for ALL new arms. Primary native512 patient-pooled counts across these slices, then patient mean/sample SD. Record matched Round16 selected-mask counts on these same sampled slices, with the published all-slice2.68 IoU/76 abstentions separately; never compare different scopes without marking it. Also retain the recorded liver comparison; no liver probe is fitted. Empty/empty IoU/Dice=1 as Round13. Empty prediction cases and slices reported; probes and diagnostic cluster mappings do not use N3 or abstention. False-positive pixels and slices on empty-GT sampled slices reported. Paired bootstrap99%,10000 resamples, RandomState20261112, per-case paired differences versus matched Round16. All outer heldout decisions use only outer-training labels, though a case may train other folds. No CI-based method selection.

## S0a records only
Copy the 15 Round16 training-fold spleen diagnostics: K8/12/16 optimal single cluster/subset, N1/N2 equality, count of spleen-bearing sampled slices. These are TRAINING oracle ceilings, not heldout scores. Do not recompute or rank/select a method using them.

## S0b and S0c fixed logistic regression
sklearn LogisticRegression L2 C=1.0, lbfgs, max_iter=1000, tol=1e-5, fit_intercept=True, class_weight=None, seed20261112+fold. No feature standardization beyond frozen L2 normalization. Fit every positive patch and a fixed uniformly sampled quarter of background patches (1 in4 backgrounds, not four backgrounds per positive), per case with deterministic seed20261112+numeric caseID. Fit only outer-training patients; score ALL heldout patches, including nonbody. Record any convergence failure; stop that arm rather than tune. Threshold grid {.50,.40,.30,.25,.20,.15,.10}, select using outer-training patient-mean pooled native IoU, tie closest to.30 then higher threshold. Hash selection before using heldout counts. Patch target=area-majority spleen occupancy>=.5 at28x28, using exact crop/padding geometry. Probe probability bilinear inverse crop to512, outside=0, threshold only; no guided filter or morphology. Predictions are diagnostic supervised ceilings, never a deployed method or strict theoretical upper bound.

## S0c anatomical ROI
Fixed image-only HU body mask: HU>-500, opening disk radius5, largest4-connected component and hole filling, matching frozen N2 body. Body bbox edges inclusive/exclusive. x increases image-left to image-right (patient-left); y anterior to posterior. ROI [x=.45..1,y=.30..1] of body bbox: floor lower coordinates, ceil upper, clip native frame. Rectangular ROI resized directly to448x448 (bilinear antialias), not squared; no extra margin. Empty body: full native frame fallback, flagged. HU[-150,250], same uint16 quantization and BiomedCLIP normalization exactly once, final-block B12 normalized tokens, CLS dropped, uncentered,784x768 fp16 cache. Native inverse uses rectangle shape; same bilinear rule as sealed inverse-crop with rectangular dimensions. Time20 deterministic sampled slices, include image decoding in timing; project all6768 ROI slices, stop if>10800sec. No ROI or probe tuning.

## S0d ROI clustering and label-assisted mapping
K={8,16,24,32}, each reported. Each outer fold samples1000000 ROI body patches without replacement from outer-training every-third slices, seed20261111+1000*fold, same sample across K. If fewer available use all and report count. KMeans n_init3,max_iter100,tol1e-4,lloyd,kmeans++,same seed as fold. Assign ALL patches. No N1/N2/N3; label-assisted best-subset mapping optimized on outer-training pixel-pooled confusion by exact fractional ratio maximization (sort by TP/FP, evaluate all prefixes including empty/all). This maximizes pooled training IoU, not an oracle using heldout truth; report patient-mean heldout IoU. Hard cluster nearest inverse to native frame, outside background, no morphology. No search over K using heldout scores.

## Granularity
Per spleen-bearing sampled slice report positive-majority patch counts, quartiles, median and spleen-majority share of body patches for base and ROI; additionally report fractional occupied patches and positive-native/no-positive-grid slice counts. Labels only diagnostic. Retain all declared arms including failed ones.

## Controls, provenance and stopping
Verify Round16 StageA v2 and relevant source/cache/selection hashes. Copy/AST-reuse frozen preprocessing, model and inverse-square implementation; record source hashes. Label dictionary documentation only (spleen1,liver6) checked against archive dataset.json. Log each DEV label decode with case,purpose,fold/slice scope; enforce archive member allowlist excluding TEST/MRI. All large files scratch~/stego_scratch/round17. Check free before every image,fit,output unit,stop<15GiB preserving partials. No full all-slice feature cache. Store hash receipts per completed unit; partial files excluded. Report explicit UNVERIFIED gaps and stop after report; ask user before subsequent work.

UTC 2026-11-11T19:06:46.346685+00:00

## Exact fold membership
```json
{
  "seed": 20261111,
  "algorithm": "sorted group IDs, numpy RandomState permutation, round-robin assignment; groups never split",
  "folds": {
    "0": [
      "amos_0038",
      "amos_0075",
      "amos_0087",
      "amos_0092",
      "amos_0097",
      "amos_0111",
      "amos_0155",
      "amos_0174",
      "amos_0185",
      "amos_0190",
      "amos_0204",
      "amos_0206",
      "amos_0226",
      "amos_0228",
      "amos_0230",
      "amos_0235",
      "amos_0245",
      "amos_0250",
      "amos_0273",
      "amos_0278",
      "amos_0293",
      "amos_0302",
      "amos_0325",
      "amos_0349",
      "amos_0352",
      "amos_0357"
    ],
    "1": [
      "amos_0006",
      "amos_0009",
      "amos_0010",
      "amos_0023",
      "amos_0024",
      "amos_0025",
      "amos_0027",
      "amos_0067",
      "amos_0073",
      "amos_0084",
      "amos_0141",
      "amos_0158",
      "amos_0160",
      "amos_0170",
      "amos_0255",
      "amos_0257",
      "amos_0263",
      "amos_0279",
      "amos_0281",
      "amos_0290",
      "amos_0292",
      "amos_0310",
      "amos_0321",
      "amos_0333",
      "amos_0342",
      "amos_0356"
    ],
    "2": [
      "amos_0018",
      "amos_0035",
      "amos_0043",
      "amos_0083",
      "amos_0085",
      "amos_0098",
      "amos_0123",
      "amos_0132",
      "amos_0152",
      "amos_0157",
      "amos_0181",
      "amos_0184",
      "amos_0188",
      "amos_0197",
      "amos_0214",
      "amos_0223",
      "amos_0233",
      "amos_0237",
      "amos_0238",
      "amos_0242",
      "amos_0288",
      "amos_0304",
      "amos_0316",
      "amos_0336",
      "amos_0353"
    ],
    "3": [
      "amos_0021",
      "amos_0036",
      "amos_0040",
      "amos_0071",
      "amos_0120",
      "amos_0129",
      "amos_0137",
      "amos_0144",
      "amos_0154",
      "amos_0196",
      "amos_0200",
      "amos_0203",
      "amos_0212",
      "amos_0215",
      "amos_0219",
      "amos_0225",
      "amos_0231",
      "amos_0268",
      "amos_0272",
      "amos_0286",
      "amos_0289",
      "amos_0299",
      "amos_0307",
      "amos_0326",
      "amos_0344"
    ],
    "4": [
      "amos_0014",
      "amos_0016",
      "amos_0051",
      "amos_0059",
      "amos_0063",
      "amos_0064",
      "amos_0078",
      "amos_0086",
      "amos_0094",
      "amos_0104",
      "amos_0121",
      "amos_0127",
      "amos_0147",
      "amos_0159",
      "amos_0161",
      "amos_0167",
      "amos_0192",
      "amos_0218",
      "amos_0248",
      "amos_0276",
      "amos_0284",
      "amos_0309",
      "amos_0323",
      "amos_0332",
      "amos_0346",
      "amos_0351"
    ]
  },
  "sha256_source_split": "d73910754bc23529b1ae83b56190cff690e425eff3ec52b5fd2535f9d28919e7"
}

```
