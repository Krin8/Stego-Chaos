# EAGLE-on-CHAOS-CT diagnosis

Status: complete. No existing pipeline source, dataset, cache, checkpoint or earlier audit result was modified. All diagnostic outputs are confined to this directory. Values below are percentages unless identified otherwise; SD is across patients, ddof=1. Every measurement identifies its producer and output. These four validation patients informed earlier development; these are diagnostic development results, not an untouched test.

## 1. Verdict

The demonstrated failure is the learned EAGLE code partition, not scoring, N2 naming, resolution, a failed backbone load, or complete collapse. On the same native-frame validation pixels, frozen-feature K8 scores **70.8970%** patient-mean liver IoU and EAGLE scores **26.9223%**. EAGLE C6 contains **80.3958%** of liver pixels, but only **28.4412%** of its own pixels are liver; the reference cluster has similar recall (**80.2036%**) and **85.9301%** precision. Even exhaustive selection of the best subset of all eight EAGLE clusters, using validation labels, selects C6 alone and cannot improve the score. Matched train-only K8 tests retain about **68.4–68.7%** patient-mean IoU in frozen tokens/keys, versus **50.9742%** through the initial random head and **24.8203%** through the trained head. Training has degraded globally clusterable liver structure. The actual positive correspondence coefficients attract **90.5808%** of sampled pairs, but liver anchors reach liver in only **13.0196%** of attracted targets. The spectral color term is almost uniform and supplies **94.82–97.14%** of graph mass on the fixed eight images. These are measured objective problems; a unique cause among interacting loss terms is not established by observation alone. [controls.py → control_results.json, mapping_results.json; train_representations.py → train_representations.json; actual_correspondence.py → actual_correspondence_results.json; feature_tests.py → spectral_results.json]

The paired 300-batch color ablation changed train200 patient-mean oracle-mapped IoU by **-20.9581 points** (color=0 minus control); its full measurements and limits are in Section 6. This does not establish a 5,000-batch or validation improvement. [h2_readout.py → h2_readout.json]

Crucially, the exact original control at **batch300 already scores68.4619%** on the matched train200 readout, versus **24.8203% at batch5000**. The head is capable of retaining the frozen-feature partition early; the later training trajectory degrades it. Simply removing color is **not a supported repair**: it reduces the300-batch result to47.5038%. The strongest causal conclusion is late objective-driven drift in the global partition, not an inherently incapable head and not a proven color-only cause. The precise batch where it deteriorates is UNVERIFIED. [check_replay.py → control_replay_verification.json; h2_readout.json; train_representations.json]

## 2. Inventory and exact path

| Item | Observed value | Evidence |
| --- | --- | --- |
| Run | seed 0; 5,000/5,000 batches; train16 / val4; 1,869 / 472 slices | inventory.json; log_analysis.json; controls.py, figures_and_logs.py |
| Config / checkpoint / log | src_eagle/configs/ct_seed0_full.json; src_eagle/runs/ct_seed0_training/final.pt; train.jsonl | inventory.json; saved_artifact_verification.json |
| Checkpoint SHA-256 | 104451f341ffda9fd418f1108173687e2d554158e3268153df40cf493fdf1aee | saved_artifact_checks.py |
| Backbone | Frozen local BiomedCLIP ViT-B/16; eval; no gradients; strict loaded weights | src2/backbone.py:9; src_eagle/backbone.py:12; feature_load_checks.json |
| Backbone SHA-256 | 52cc993c5c5ff962bd0c60931874bc001e7e9b41666a385530f4a036294576be | inventory.json; feature_tests_provenance.json |
| EAGLE teacher tap | Concatenated raw attention keys from blocks 10/11/12 (zero-based 9/10/11), CLS removed; 2,304 channels | src_eagle/backbone.py:17–37 |
| Reference tap | Final output tokens through final norm, L2-normalized, uncentered; 768 channels | src2/backbone.py:37–43; feature_load_checks.json |
| Image / grid | Native 512; image-only square body crop with 5% margin per side; 448 input; 28×28 patches, patch16 | src2/preprocessing.py:23–68; inventory.json |
| Intensity | CT HU [-150,250] → [0,1], grayscale replicated; BiomedCLIP mean [0.48145466,0.4578275,0.40821073], std [0.26862954,0.26130258,0.27577711], once | src2/preprocessing.py:23–68; src_eagle/data.py:17–29 |
| Head | Conv 2304→512 + Conv 2304→2304→ReLU→Conv 2304→512; Dropout2d .1; default PyTorch initialization; projection Linear512→512 | src_eagle/modules.py:8–25 |
| Parameter count | 7937984 | feature_tests.py → feature_load_checks.json |
| Inference | Full two-branch head, L2 normalized; offline Euclidean K8, n_init=3, max_iter=100, tol=1e-4, Lloyd, seed0 | src_eagle/modules.py:27; src_eagle/fit_clusters.py:25–51 |
| Probes | 8-way detached online semantic probe; two eigen probes, 3D→32 cues; no supervised linear probe | src_eagle/modules.py:16–18; src_eagle/loss.py:43–60 |
| Optimizer | Adam: main lr=.0005, semantic probe=.005, eigen probes=.00005; batch16; no scheduler | src_eagle/train_segmentation.py:40–65; inventory.json |
| Neighbours | Frozen final-token GAP descriptors, L2 cosine; k=30/self excluded; uniformly sample top7; train split only | src_eagle/train_segmentation.py; src_eagle/runs/ct_seed0_training/neighbors.json; inventory.json |
| Actual positive | Neighbour versus its photometric view, not anchor versus neighbour; Gaussian blur kernel3, p=.5, sigma .1–2 | src_eagle/vendor/modules.py:319–329; src_eagle/data.py:25–28 |
| Correspondence | 11×11 independently sampled coordinates/view; 5 permuted cross-image negatives; restored-global-mean centering; dynamic shifts | src_eagle/vendor/modules.py:258–284,308–356 |
| Spectral graph | Clipped normalized code Gram + color RBF; color built from CLIP-normalized RGB divided by255, sigma=.1; normalized Laplacian; CPU eigh; first4 eigenvectors, discard first→3D | src_eagle/loss.py:9–28 |
| Object loss | Medoid cues; contrastive temperature .07; local/global .3/.7; two directions weighted .85 each | inventory.json; src_eagle/loss.py:43–56; src_eagle/vendor/eigen_modules.py |
| N2 mapping | Train-only anatomy/HU naming selects C6. Candidate x<.5, y<.6, mean HU40–180, largest body area; no label matching | src_eagle/fit_clusters.py:42–51; src2/naming.py; inventory.json |
| N2 C6 measurements | body-patch area .463711; centroid (.496755,.513720); mean HU40.380339; only eligible cluster | inventory.json, produced by controls.py from saved fit.json |
| Refinement mismatch | EAGLE inherited guided window25/eps .01/threshold .30; reference F1 window17/threshold .50; both largest component, hole fill, closing disk3 | inventory.json; src2/postprocessing.py; audit/final_pipeline/segment_ct.py |
| Training patients | 1, 2, 10, 14, 16, 18, 19, 21, 22, 23, 24, 25, 26, 27, 28, 29 | inventory.json |
| Validation patients | 5, 6, 8, 30 | inventory.json |

The refinement settings differ, so their soft-path scores are not a controlled post-processing comparison. The **hard-path control is controlled**, and already establishes the failure. The backbone loader warning about random initialization occurs before loading the local state; it is not evidence of missing weights. Strict loading, frozen/eval checks, deterministic forwards, and an exact live-final-token/cache match pass. The source hashes stored in the checkpoint match current source; CPU regeneration agrees with saved MPS cluster assignments on all 200 sampled train images and all eight fixed validation images. Maximum CPU/MPS code difference is 7.926300168037415e-05. [feature_load_checks.json; saved_artifact_verification.json]

### Exact implemented loss

Let f be normalized teacher keys and c normalized codes at sampled positions. The helper computes A_ij = f_i·f_j − mean_j(f_i·f_j) + global_mean(f·f), and C_ij = c_i·c_j. Lcorr(A,C,b) = mean[−clip(C,0,.8)(A−b)]. Positive b=abs(mean(A)−mean(C)); negative b=3.5(mean(A)+mean(C)); shift_bias=0. The shifts retain gradients through mean(C). Thus “attracted” below means **A>b, the coefficient convention**; it is not the entire gradient, because the shift also depends on codes. [src_eagle/vendor/modules.py:258–284]

L = Leigen + (1−m)[.25 Lpositive + .63 Lnegative] + m[.85 Lobject(partner,aug) + .85 Lobject(aug,partner)] + Lonline-probe. m=0 for batches1–200, then .9. Negative is averaged over five permutations. The eigen graph and semantic online-probe inputs are detached from the head; the object term uses the detached cue assignments but backpropagates through projected codes. There is no additional STEGO self-correspondence loss in this implementation. [src_eagle/loss.py:37–60; src_eagle/vendor/modules.py:308–356]

## 3. Evaluation controls and mappings

Per-patient pooled IoU = sum(TP)/(sum(TP)+sum(FP)+sum(FN)) over that patient’s slices; Dice=2TP/(2TP+FP+FN). Reported mean gives each patient equal weight. Mean-slice metrics are separate. Native hard inversion is nearest-neighbour, with outside-crop forced to background. The historical **70.83** reference is at **224**; compare native against **70.8970**, not 70.83. Producers: controls.py → control_results.json and mapping_results.json; figures_and_logs.py → patient_scores.csv/slice_scores.csv.

| Scoring control | Resolution | IoU mean ± SD | Dice mean ± SD |
| --- | --- | --- | --- |
| Frozen reference through actual EAGLE scoring | 224 | 70.8308 ± 1.9184 | 82.9140 ± 1.3109 |
| Frozen reference through actual EAGLE scoring | 512 | 70.8970 ± 1.8418 | 82.9603 ± 1.2573 |
| EAGLE through independent historical reference scoring | 224 | 26.9196 ± 4.4771 | 42.2710 ± 5.6298 |
| EAGLE through independent historical reference scoring | 512 | 26.9223 ± 4.4817 | 42.2741 ± 5.6335 |

Pixel differences: reference inversion=0; reconstructed vs saved EAGLE hard predictions=0; independently resized vs saved 224 labels=0. All three controls PASS. [control_results.json]

| Method | Mapping / labels used | Train16 native IoU | Val4 native IoU | Val4 native Dice |
| --- | --- | --- | --- | --- |
| reference | N2, no labels | 69.4276 ± 3.1882 | 70.8970 ± 1.8418 | 82.9603 ± 1.2573 |
| reference | strict-majority, train labels | 69.4276 ± 3.1882 | 70.8970 ± 1.8418 | 82.9603 ± 1.2573 |
| reference | optimal subset, train labels | 69.4276 ± 3.1882 | 70.8970 ± 1.8418 | 82.9603 ± 1.2573 |
| reference | subset oracle, scoring-set labels | 69.4276 ± 3.1882 | 70.8970 ± 1.8418 | 82.9603 ± 1.2573 |
| reference | per-patient subset oracle, same patient labels | 69.4276 ± 3.1882 | 70.8970 ± 1.8418 | 82.9603 ± 1.2573 |
| eagle | N2, no labels | 26.8395 ± 2.9604 | 26.9223 ± 4.4817 | 42.2741 ± 5.6335 |
| eagle | strict-majority, train labels | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| eagle | optimal subset, train labels | 26.8395 ± 2.9604 | 26.9223 ± 4.4817 | 42.2741 ± 5.6335 |
| eagle | subset oracle, scoring-set labels | 26.8395 ± 2.9604 | 26.9223 ± 4.4817 | 42.2741 ± 5.6335 |
| eagle | per-patient subset oracle, same patient labels | 26.8395 ± 2.9604 | 26.9223 ± 4.4817 | 42.2741 ± 5.6335 |

Exhaustive search tests all 256 subsets for K8; K=EAGLE n_classes is also8, so it is not a separate setting. Train-optimal and both validation oracles select **C6** for EAGLE; strict-majority selects **no** liver cluster because no cluster is more than half liver. Reference mappings select C2. The oracles are optimistic diagnostics, not label-free inference. They bound this fixed hard partition with whole-cluster decisions, not every possible classifier on the underlying codes. [mapping_results.json]

| Val patient | Slices | Reference hard IoU / Dice | EAGLE hard IoU / Dice | EAGLE mean-slice IoU / Dice | EAGLE refined IoU / Dice |
| --- | --- | --- | --- | --- | --- |
| 5 | 95 | 73.2936 / 84.5889 | 28.0962 / 43.8674 | 21.6761 / 33.1375 | 28.4749 / 44.3275 |
| 6 | 82 | 71.1644 / 83.1533 | 31.8722 / 48.3380 | 28.4770 / 43.1215 | 32.3447 / 48.8795 |
| 8 | 98 | 68.9274 / 81.6060 | 26.6556 / 42.0914 | 18.8845 / 28.6346 | 26.6495 / 42.0838 |
| 30 | 197 | 70.2027 / 82.4930 | 21.0651 / 34.7996 | 10.6797 / 17.2286 | 21.9995 / 36.0650 |

Saved EAGLE refined result: 27.3671 ± 4.2945% IoU, 42.8389 ± 5.3279% Dice. All individual-slice scores and all train-patient rows are in slice_scores.csv and patient_scores.csv, including both native and224 results. Producer figures_and_logs.py; saved original refinement evidence src_eagle/runs/ct_seed0_evaluation/metrics.json.

## 4. Where the liver pixels went

### train — native-frame cluster confusion (rows=cluster; columns=background/liver)

| Method | Cluster | Background pixels | Liver pixels | Usage % | Liver precision % | Liver recall % |
| --- | --- | --- | --- | --- | --- | --- |
| reference | 0 | 85852983 | 2096 | 17.5233 | 0.0024 | 0.0055 |
| reference | 1 | 74150830 | 3611428 | 15.8716 | 4.6442 | 9.5219 |
| reference | 2 | 6329338 | 30684029 | 7.5546 | 82.8999 | 80.9018 |
| reference | 3 | 74386487 | 11684 | 15.1849 | 0.0157 | 0.0308 |
| reference | 4 | 22561548 | 4332 | 4.6058 | 0.0192 | 0.0114 |
| reference | 5 | 36320770 | 2591221 | 7.9421 | 6.6592 | 6.8320 |
| reference | 6 | 36756846 | 0 | 7.5022 | 0.0000 | 0.0000 |
| reference | 7 | 67697971 | 1022695 | 14.0261 | 1.4882 | 2.6964 |
| eagle | 0 | 62335034 | 306 | 12.7229 | 0.0005 | 0.0008 |
| eagle | 1 | 34530635 | 0 | 7.0478 | 0.0000 | 0.0000 |
| eagle | 2 | 22416502 | 2995 | 4.5759 | 0.0134 | 0.0079 |
| eagle | 3 | 44879244 | 3069913 | 9.7866 | 6.4024 | 8.0942 |
| eagle | 4 | 78320776 | 3347640 | 16.6688 | 4.0991 | 8.8264 |
| eagle | 5 | 31601381 | 400 | 6.4500 | 0.0013 | 0.0011 |
| eagle | 6 | 81551056 | 31503695 | 23.0749 | 27.8659 | 83.0630 |
| eagle | 7 | 48422145 | 2536 | 9.8837 | 0.0052 | 0.0067 |

Usage denominator is all native-frame pixels, including outside-crop background; outside-crop is retained as a separate sentinel in confusions.npz, never a liver candidate. Producer controls.py → mapping_results.json. No train label was used for fitting features, k-means or gradients.

### val — native-frame cluster confusion (rows=cluster; columns=background/liver)

| Method | Cluster | Background pixels | Liver pixels | Usage % | Liver precision % | Liver recall % |
| --- | --- | --- | --- | --- | --- | --- |
| reference | 0 | 20048781 | 289 | 16.2036 | 0.0014 | 0.0031 |
| reference | 1 | 17527955 | 871050 | 14.8700 | 4.7342 | 9.2120 |
| reference | 2 | 1241725 | 7583699 | 7.1327 | 85.9301 | 80.2036 |
| reference | 3 | 18374944 | 2031 | 14.8522 | 0.0111 | 0.0215 |
| reference | 4 | 5719185 | 1873 | 4.6238 | 0.0327 | 0.0198 |
| reference | 5 | 8660799 | 736300 | 7.5947 | 7.8354 | 7.7870 |
| reference | 6 | 10548047 | 0 | 8.5249 | 0.0000 | 0.0000 |
| reference | 7 | 27203425 | 260321 | 22.1962 | 0.9479 | 2.7531 |
| eagle | 0 | 24991893 | 0 | 20.1984 | 0.0000 | 0.0000 |
| eagle | 1 | 876117 | 0 | 0.7081 | 0.0000 | 0.0000 |
| eagle | 2 | 5673685 | 1549 | 4.5867 | 0.0273 | 0.0164 |
| eagle | 3 | 12312908 | 826095 | 10.6189 | 6.2873 | 8.7366 |
| eagle | 4 | 30098575 | 1025735 | 25.1546 | 3.2956 | 10.8480 |
| eagle | 5 | 6054050 | 289 | 4.8931 | 0.0048 | 0.0031 |
| eagle | 6 | 19126502 | 7601880 | 21.6018 | 28.4412 | 80.3958 |
| eagle | 7 | 10191131 | 15 | 8.2365 | 0.0001 | 0.0002 |

Usage denominator is all native-frame pixels, including outside-crop background; outside-crop is retained as a separate sentinel in confusions.npz, never a liver candidate. Producer controls.py → mapping_results.json. No train label was used for fitting features, k-means or gradients.

EAGLE’s selected cluster has 19,126,502 false-positive pixels versus 1,241,725 for the reference on validation, while true positives are 7,601,880 versus 7,583,699. This is principally **spill/merging**, not a pure liver fragment with low recall. Adding other clusters cannot remove the background already merged into C6. [mapping_results.json, validation512 cluster rows]

The liver occupies 7.7411% of all native train pixels and 7.6420% of all native validation pixels. These are whole-frame fractions, **not body-only fractions**; the prompt’s “about7% of body pixels” is not established by these numbers. N2 body-patch area is a different denominator. [controls.py → mapping_results.json]

### Matched train-only feature/head experiment

Same 200 train slices, seed20261031, stratified across all16 patients; same K8 seed0/n_init3/max100/Lloyd, 28² patches, no centering, same native inversion. K-means fitting is label-free; mappings and scores use those same train labels and are optimistic diagnostics. Raw keys deliberately retain their original magnitude; the additional normalized-key row tests the affinity representation. Producer train_representations.py → train_representations.json; parameters fixed in TRAIN_DIAGNOSTICS.md before fitting.

| Representation | Channels | Global pooled oracle IoU | Patient-mean oracle IoU ± SD | Patient-mean Dice ± SD |
| --- | --- | --- | --- | --- |
| final_tokens | 768 | 68.2838 | 68.4199 ± 4.1440 | 81.1803 ± 2.9841 |
| raw_keys | 2304 | 68.2838 | 68.4782 ± 4.1699 | 81.2213 ± 2.9731 |
| normalized_keys | 2304 | 68.4536 | 68.6702 ± 4.0424 | 81.3610 ± 2.8701 |
| trained_head | 512 | 24.4463 | 24.8203 ± 3.4791 | 39.6530 ± 4.4648 |
| initial_head | 512 | 50.6479 | 50.9742 ± 5.9163 | 67.3402 ± 5.0902 |

Raw keys are a different tap from the reference, but they retain comparable clusterable liver information before the head. The random head already costs information and training costs substantially more. This localizes the failure to the head/objective plus its resulting partition; it does not prove that all liver information has been erased from codes. No raw-key mapping was selected using validation labels.

The chronological control below qualifies that statement: training initially recovers useful structure, then loses it by5000. This uses the same fixed train sample/readout, not validation-based checkpoint selection. Batch300 was pre-declared for the color test, not chosen by score.

| Original seed0 trajectory | Train200 patient-mean oracle IoU ± SD | Evidence |
| --- | --- | --- |
| Initialization | 50.9742 ± 5.9163 | train_representations.json |
| Batch300 exact replay | 68.4619 ± 3.8078 | h2_readout.json; control_replay_verification.json |
| Batch5000 | 24.8203 ± 3.4791 | train_representations.json |

## 5. Hypothesis tests

| Hypothesis | Measured test and result | Verdict |
| --- | --- | --- |
| H1 evaluation/mapping mismatch | Controls reproduce reference70.8308 at224 /70.8970 native and EAGLE26.9223 native; zero inversion differences; val oracle still26.9223. control_results.json; mapping_results.json | REJECTED as explanation of hard-score loss |
| H2 color/appearance affinity | Color mean .992769–.996254; graph-mass share94.82–97.14%; CLIP-normalized pixels are divided by255 before sigma .1 RBF. spectral_results.json; src_eagle/loss.py:13–20 | CONFIRMED near-flat scaling; removal as repair REJECTED at300: −20.9581 train-IoU points; longer-term cause UNVERIFIED |
| H3 grid mismatch | Both448/28², same body boxes/inversion; feature_load_checks.json; control_results.json | REJECTED |
| H4 feature handling | Different intended teacher tap:2304 raw keys, not768 final tokens. Keys alone train200 IoU68.48 /normalized68.67; CLS absent, deterministic, loaded/frozen. train_representations.json; feature_load_checks.json | CONFIRMED tap difference; REJECTED as sufficient explanation |
| H5 kNN / positive quality | 99% same-patient among sampled200 neighbours. Same-image key AUC .96575 /kNN .96575. Actual positive partner↔augmentation attracts90.5808%; liver-target share13.0196%. affinity_results.json; actual_correspondence_results.json | CONFIRMED low purity at used coefficients; direct anchor↔kNN positive is absent |
| H6 eigen/spectral cues | Color dominates graph; pooled cue liver precision max29.93%, but image-local best-cue mean precision65.74%/recall61.73%; tiny1e-5 relative perturbation leaves cue ARI1 on all8. spectral_results.json; train_cue_purity.json; cue_per_image.json | Inconsistent/fragmentary cues measured; all cues meaningless NOT supported; tested numerical instability REJECTED; causal role UNVERIFIED |
| H7 objective/capacity | Train200 patient mean68.42 frozen; head50.97 initial→68.46 batch300→24.82 batch5000. Fulltrain26.84 vsval26.92. Both correspondence/object gradients reach head; probe/eigen direct gradients0. train_representations.json; h2_readout.json; mapping_results.json; gradient_results.json | CONFIRMED late global-partition degradation; capacity alone insufficient explanation; unique loss-term causal attribution UNVERIFIED |
| H8 class imbalance | K=n_classes8; validation7 clusters ≥1% usage, train8. C6 uses21.60% nativepixels, precision28.44%, recall80.40%. mapping_results.json | CONFIRMED merged background problem; REJECTED wrong-K configuration / total collapse |
| H9 seed variance | One original5000-batch seed; no new seed sweep; paired color tests retainseed0 | UNVERIFIED; deterministic defects should be resolved before spending on seed sweep |

### Pair selectivity and the actual loss coefficients

| Representation | Pool | Liver-anchor AUC | Average precision |
| --- | --- | --- | --- |
| final_tokens | intra | 0.964080 | 0.830029 |
| final_tokens | knn | 0.964215 | 0.827706 |
| final_tokens | random | 0.954274 | 0.778937 |
| keys | intra | 0.965750 | 0.813889 |
| keys | knn | 0.965747 | 0.809543 |
| keys | random | 0.956108 | 0.758068 |
| codes | intra | 0.967915 | 0.840356 |
| codes | knn | 0.966917 | 0.831603 |
| codes | random | 0.798600 | 0.531515 |

Producer affinity_recheck.py (calls feature_tests.py helper with corrected label coordinates) → affinity_results.json. All labels are train16 only; 200 anchors, 11²×11² pairs per anchor/pool, 2,928,200 pairs per pool. These hypothetical anchor/kNN pools are not a claim about which pairs forward() actually uses. Historical .968 quoted in the request is from a different sample; this is not an exact reproduction of that historical AUC.

| Actual term | Pairs | Attraction % | Mean shift [batch min,max] | Liver-target share among attracted liver anchors | All-anchor same-label / LL / mixed % |
| --- | --- | --- | --- | --- | --- |
| positive | 2928200 | 90.5808 | 0.303837 [0.273632, 0.325668] | 13.0196 | 84.5308 / 1.1803 / 15.4692 |
| negative | 14641000 | 0.0000 | 1.985076 [1.808050, 2.234724] | N/A: no attracted pairs | N/A |

Producer actual_correspondence.py → actual_correspondence_results.json: actual helper/forward/coordinate sampler/permutations, final checkpoint, dropout off, fixed seed, original photometric augmentation (Gaussian blur probability.5, sigma .1–2), 200 train anchors. This is a frozen diagnostic, not a replay of every training dropout/augmentation realization. Positive random baseline liver-target share is12.4281%; attracted share13.0196%. Positive same-label rate84.5308% looks high only because background/background dominates; liver/liver is1.1803% of attracted pairs. Negative shifts1.808–2.235 exceed every measured negative affinity (maximum1.393743), so no negative pair has an attractive coefficient. Zero-count purity fields in the raw JSON are placeholders and are reported here as N/A. [actual_correspondence_results.json]

The high intra-image AUC of trained codes (.967915) coexists with a lower random-cross-image AUC (.798600 versus .954274 frozen final tokens). Thus intra-image separation is not sufficient for one global K8 partition to preserve organ identity across images. [affinity_results.json]

Training-mode confirmation at the SAME saved final checkpoint, without optimizer steps: use model.train() and route both returned dropout-masked teacher features and codes exactly as one_batch() does. Same200 train slices and seeded augmentation; this does not replay the historical5000th batch. Producer actual_correspondence_trainmode.py → actual_correspondence_trainmode_results.json; the exact instrumentation changes are in actual_correspondence_trainmode_spec.json.

| Actual term, dropout ON | Attraction % | Liver-target share among attracted liver anchors % | Liver-anchor AUC | Mean shift |
| --- | --- | --- | --- | --- |
| positive | 91.7284 | 12.4914 | 0.964053 | 0.260665 |
| negative | 0.0000 | N/A | 0.955431 | 1.787707 |

The complete neighbour-cache audit verifies ordered sample IDs, valid unique indices and self-exclusion. This is an **image-neighbour cache**, not a patch-level organ-neighbour cache. The table below measures every train-cache edge and all patch combinations before affinity thresholding; same-label rates are dominated by background. Slice distance is within-patient row rank, not millimetres. Producer neighbors_full.py → neighbors_full.json; train16 labels for diagnostics only.

| Neighbour set | Edges | Same patient % | Same patient within3 slices % | Liver-target share for liver anchors % | Same-label % | Liver/liver % | Mixed % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 7 | 13083 | 99.0140 | 77.4287 | 11.5646 | 85.7188 | 0.9324 | 14.2812 |
| 30 | 56070 | 73.3672 | 19.6487 | 11.3474 | 85.7067 | 0.9149 | 14.2933 |

### Loss trajectory and gradients

| Batches | Weighted correspondence mean | Weighted object-NCE mean | Eigen mean | Detached online probe mean |
| --- | --- | --- | --- | --- |
| 1–200 | 0.101379 | 0.000000 | -0.299824 | -0.196453 |
| 201–500 | 0.005952 | 0.066540 | -0.304219 | -0.423211 |
| 501–1000 | 0.004273 | 0.061789 | -0.305861 | -0.493841 |
| 1001–2000 | 0.003575 | 0.060865 | -0.310193 | -0.456853 |
| 2001–4000 | 0.002621 | 0.060676 | -0.310751 | -0.408140 |
| 4001–5000 | 0.002058 | 0.059545 | -0.316056 | -0.406790 |

| Term | Weighted loss (fixed train batch) | Semantic-head gradient norm |
| --- | --- | --- |
| correspondence | 0.00308609 | 0.03919219 |
| object_nce | 0.04478417 | 0.04559158 |
| eigen | -0.32229412 | 0.00000000 |
| cluster_probe | -0.36417544 | 0.00000000 |

Producers figures_and_logs.py → log_analysis.json/training_trajectories.png; mechanisms.py → gradient_results.json. Scalar object-NCE exceeds correspondence late, but their measured head gradient norms .04559 and .03919 are comparable; do not infer gradient domination from scalar loss size. Their gradient cosine is .254897 on this one batch. Eigen/probe losses dominate the negative total numerically but send no direct gradient to the semantic head. The final representation is non-collapsed: std 0.03632514, cross-image cosine 0.44037846, entropy 1.51834238, bad checks0; all100 logged checks healthy. These monitor probe IDs are not the offline K8 IDs. [log_analysis.json]

Position-only template agreement does **not** support a uniquely stronger positional shortcut in EAGLE: train-derived coordinate-majority maps match50.86% of EAGLE val assignments versus67.39% of reference assignments. The image appearance alone cannot establish that causal explanation. [mechanisms.py → spatial_template_results.json]

Image-local cue qualification: global cue-ID purity is not an adequate test of image-local object cues. On 197 of the200 train slices with at least one liver-majority patch, the best single cue by per-image oracle IoU has mean precision 65.7446%, recall 61.7330%, and IoU 43.7744% at the28×28 patch grid. The mean of each image’s maximum cue precision is 73.8255%. Some cues do isolate liver fragments; pooled precision29.93% cannot prove all cues lack useful boundaries. These image-wise oracle diagnostics use train labels and are not native-resolution segmentation results. [cue_per_image.py → cue_per_image.json]

## 6. Pre-declared color ablation — train-only

Exactly two diagnostic runs, seed0, 300 batches each from scratch, sequential; identical original model/data/optimizer/RNG/settings. Only in-memory eigen adjacency changes from sem+color to sem+0*color, using the original function AST; no source edit. This includes100 batches after the existing batch200 object-loss transition. Parameters were written in PROTOCOL.md before the runs. New checkpoints are disposable diagnostic artifacts under color1/ and color0/; neither overwrites the original. Both training runs keep labels closed. Final-state readout uses the identical200-train-slice K8 protocol above; no validation-based selection. [h2_ablation.py; h2_change.json; h2_readout.py]

| Color weight | Batches | Train200 oracle IoU ± SD | Dice ± SD | Code std | Cross-image cosine |
| --- | --- | --- | --- | --- | --- |
| color1 | 300 | 68.4619 ± 3.8078 | 81.2215 ± 2.7032 | 0.04053268 | 0.76480800 |
| color0 | 300 | 47.5038 ± 6.4245 | 64.1720 ± 5.8436 | 0.03973770 | 0.85930890 |

Color0 minus control: -20.9581 IoU points. Maximum absolute errors versus original run’s first300 logged terms: {'loss': 0.0, 'correspondence': 0.0, 'positive': 0.0, 'negative': 0.0, 'eigen': 0.0, 'object_nce': 0.0, 'cluster_probe': 0.0, 'mix': 0.0}. Producer h2_readout.py → h2_readout.json. This bounded test cannot establish5000-batch performance, robustness across seeds, or validation improvement.

The simple color=0 proposal fails this bounded test. Do not apply it on the strength of the flat-affinity observation. The original300-batch control is close to the frozen train-sample baseline, whereas the5000-batch head is much worse; an investigation of later objective drift is more justified than assuming the teacher tap or early representation is unusable.

## 7. Visual evidence

- [Eight fixed slices: CT, GT, reference, EAGLE raw/hard/refined](eight_slices.pdf), also eight_slices.png. Producer figures_and_logs.py; exact per-slice scores in figure_scores.json.

- [Spectral eigenvectors and learned32-way cues](eight_eigen_cues.pdf), also eight_eigen_cues.png. Producer eigen_figures.py; measurements in spectral_results.json/eigen_maps.npz.

- [Training loss and collapse monitors](training_trajectories.png). Producer figures_and_logs.py.

Visual inspection: the reference follows much of the liver with coarse boundaries. EAGLE C6 fills broad abdominal interior regions, spilling into adjacent organs and tissue; other IDs form broad outer rings and smaller fragments. Refinement smooths this wrong region rather than identifying liver. Eigen maps divide broad regions and cue maps fragment them; their colors do not correspond consistently to a liver-only structure. This description is supported quantitatively by the high recall/low precision and cue-purity tests, not by colors alone. Four fixed slices were historically selected by validation-patient midpoint and four by largest liver area; those historical selections use labels for the latter four and are disclosed, not independently sampled evidence. [audit/improve/figure_selection.json; figure_scores.json]

## 8. Ranked proposed fixes — not applied

| Rank | Proposal | Expected effect / evidence | Cost and next verification |
| --- | --- | --- | --- |
| 1 | Use the existing frozen final-token K8 pipeline instead of this EAGLE head for CT liver | Already measured hard native70.8970 vs26.9223; baseline224 hard70.8308 and historical F177.962. This restores a known stronger partition; it is not a new gain claim. control_results.json; audit/naming/NAMING.md | No head training. Existing centers/features/naming suffice. Validate a restored frozen path against its saved masks before any new deployment; keep the original EAGLE artifacts. |
| 2 | If EAGLE research continues, isolate/recalibrate the correspondence coefficients using train-only label-free statistics, with a pre-declared purity/readout diagnostic | Measured positive attraction90.58% gives13.02% liver-target share; very broad attraction and all-repulsive negative coefficients do not preserve cross-image organ identity. No replacement shift or guaranteed gain established. actual_correspondence_results.json | New train-only bounded trial, at most500 batches, same seed/sample/readout; do not choose shifts from these validation results. Positive-pair design changes must be separately declared, not silently called original EAGLE. |
| 3 | Do not adopt color=0; any intensity-affinity redesign needs a new train-only declaration | The /255 scaling makes color nearly flat, but disabling it worsens train200 IoU20.9581 points at300. Grayscale intensity is not proven useless. spectral_results.json; h2_readout.json | No further color changes justified by this test. A different input scale/sigma is UNVERIFIED and must not be presented as a measured repair. |
| 4 | Require train-only semantic preservation checks before longer head runs; keep code-space K8 readout separate from online-probe monitors | Healthy collapse monitors coexist with a44-point held-out loss; online probe training cannot certify liver quality. log_analysis.json; mapping_results.json | Cheap fixedtrain-sample K8 snapshots plus frozen-feature control; no validation-based checkpoint or architecture selection. |

Recommendation: do not spend another full EAGLE run or additional seeds merely because it did not collapse. This run adds no CT liver benefit over the frozen baseline. The best-supported immediate remedy is to retain the frozen baseline. Continuing EAGLE is justified only as a new, separately declared train-only objective experiment, not as an assumed improvement.

Smallest confirming experiment for rank1 has already been executed: identical train200 images, grid, K8 algorithm and scoring, frozen tokens/keys versus initial/trained heads (Section4). The existing full-train-fit/val4 evaluation independently confirms the gap. No new training is needed to confirm that fallback. If EAGLE must continue, the smallest useful NEW test is a pre-declared seed0 replay capped at500 with fixed train-only K8 readouts at300/400/500, comparing the unchanged objective with one separately declared loss intervention; do not choose among interventions using validation scores. The observed300-batch control establishes a recoverable early partition but is not a deployable checkpoint selected on independent evidence. No such additional trial or pipeline fix was run here.

## 9. Label ledger, reproducibility and limits

| Activity | Label use | Output / producer |
| --- | --- | --- |
| Original saved predictions / model loading / source checks | No labels; exact artifacts reused | saved_artifact_checks.py; saved_artifact_verification.json |
| Control scoring and native confusion matrices | Train labels for diagnostic mapping; val labels for scoring and explicitly marked oracle upper bounds | controls.py; control_results.json; mapping_results.json; confusions.npz |
| Matched feature/head K8 | No labels for fitting; train200 labels only for diagnostic mapping/scoring | train_representations.py; train_representations.json |
| Pair and cue purity | Train16 labels only; never provided to loss, model or optimizer | feature_tests.py; affinity_recheck.py; actual_correspondence.py; mechanisms.py |
| Spectral stability / gradients / logs | No labels required for computation; later GT shown for visual diagnosis | spectral_results.json; gradient_results.json; log_analysis.json |
| Color ablation training | Zero label reads; enforced labels_closed; data train16 only | h2_ablation.py; h2_completed.json when finished |
| Color ablation readout | Train200 labels for mapping and scoring only; no val readout | h2_readout.py; h2_readout.json when finished |
| Figures | Validation labels displayed/scored; fixed historical eight, no parameter choices | figures_and_logs.py; eigen_figures.py |

All command lines are in commands.txt and their outputs in command_outputs.txt. *_provenance.json files hash explicit inputs and log project reads; the final MANIFEST.json inventories relied-on project inputs and new output hashes. label_ledger.json also identifies derived train_patch_labels.npz reads: the older convenience label_arrays_opened field detects source mask paths only and must not be interpreted as zero label use for scripts reading that derived cache. Source/checkpoint consistency is independently verified in saved_artifact_verification.json. Scripts enforce writes only below this directory and block diagnostic network calls. The separate pre-existing AMOS download is unrelated to the diagnosis.

Diagnostic execution corrections are disclosed in EXECUTION_NOTES.md: a JSON serialization failure was corrected and controls rerun; initial affinity-label sampling omitted the project sampler’s grid transpose. Those AUCs are invalid and preserved in affinity_results_INVALID_label_axis.json; the corrected affinity_recheck.py reproduces the same pairs with a verified synthetic coordinate alignment (maximum error0). No pipeline source changed, no method choice used the invalid scores, and no active training script was edited.

UNVERIFIED: a single uniquely causal loss term explaining the entire5000-batch degradation; 5000-batch performance after any proposed fix; additional-seed variance; raw-code linear/other nonlinear recoverability (not tested); robustness of spectral cues beyond the specified1e-5 perturbation; training-time coefficient distributions under every stochastic dropout realization; performance on an untouched external cohort. The8 fixed-image spectral/color measurements are not an all-slice distribution. Same-patient99% refers to the200 sampled top7 neighbours, not every cache edge. Train-sample oracle mappings are optimistic and must not be presented as label-free deployment scores. No new validation-based hyperparameter/design selection was performed.
