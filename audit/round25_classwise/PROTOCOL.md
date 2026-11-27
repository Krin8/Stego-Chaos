# Round 25 class-wise supplement protocol

Status: post-hoc exploratory development analysis. The existing Round 25 outputs and their seals remain unchanged.

## Question and scope

Report liver, spleen and background IoU separately for the Round 25 Hungarian, N1-only and N2-only spleen tests at K=24 and K=32. Use the same 128 AMOS DEVELOPMENT cases, five OOF folds, and every-third-slice rows as Round 25. The summary is the unweighted mean of per-case native-pixel pooled IoU; provide sample SD separately and per-case exact values. This is not an external or untouched-test estimate.

## Prediction construction (Stage A; labels closed)

1. Reuse the sealed Round 25 per-case spleen predictions, exactly as stored, for each K and naming arm.
2. Make the companion liver prediction from the sealed Round 18 global K-means `liver_soft` map for the same fold and K, rendered by the sealed F1 renderer with that fold/K's Round 18 selected liver threshold and the same image, crop and native inverse path.
3. Construct a mutually exclusive three-class prediction with fixed priority: liver first, then spleen on pixels not already assigned liver, then background. Save packed liver/spleen class masks; background is their complement. Do not tune, refit, or change any Round 25 naming choice, threshold, cluster ID, or assignment.
4. Seal all companion liver masks and combined class predictions before scoring labels. Verify the generated predictions' hashes and the unchanged Round 25 manifest before Stage B.

## Ground truth and metrics (Stage B)

Use the existing Round 18 derived target caches only; do not open AMOS archive label members. Liver and spleen are their cached organ masks. Ground-truth background is every pixel that is neither liver nor spleen (all other AMOS classes are collapsed into background). For each class, compute per-case pooled native-pixel IoU and Dice across sampled slices, then report the exact per-case values and the mean and sample SD across 128 cases. Also report class-mask overlap removed by the liver-first priority. Label access is recorded per case and purpose.

## Label-use and exclusions

This supplement may read DEVELOPMENT derived target cache arrays for scoring only after the Stage A prediction seal. No archive label volumes, TEST data, MRI data, feature extraction, training, K-means fitting, or parameter selection are permitted. The Round 25 report, predictions, manifests, and declaration files are read-only.
