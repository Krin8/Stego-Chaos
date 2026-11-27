# Round21 static diagnosis — S1–S3 INVALID

Source: audit/round21/stageA_b_v2.py, lines39–46. The saved56×56 soft maps describe shifted body-crop tokens. Line39 instead stretches them directly to512×512 with scipy.ndimage.zoom, losing the crop position/size and half-patch coordinate convention. The sealed F1 path (inverse_shift, guided filter, 2D largest component, hole fill, closing) is never called. Component rules operate on thresholded, incorrectly stretched native-sized volumes. S0 merely copies the correct sealed B1 masks (lines37–44), so reproducing S0 scores does not validate the other arms.

S1_1 and S1_2: Gaussian sigma1/2 along z of the wrongly stretched volumes, threshold, largest26-connected component. No sealed F1 chain. S2_0 and S3_0: despite their names, line46 writes the SAME dictionary keys for every sigma iteration. Sigma2 is last, so both outputs use sigma2-smoothed fields. Their unsmoothed outputs are overwritten before saving.

S2 selects highest summed evidence; S3 multiplies it by a full-frame fixed-half prior (line27), not body-bounding-box anatomy. Tie handling at line32 also does not implement the declared secondary unweighted-mass tie rule.

Thus S1_2, S2_0, S3_0 all start from the same sigma2-thresholded field. If their component rules choose the same component, they return identical predictions; their recorded identical metrics are consistent with this overwrite defect, not independent agreement of three methods. Exact component/prediction equality is UNVERIFIED in this static-only step: equal metrics alone cannot prove bitwise identity. No hypothesis conclusion is valid from these tables.

Additional scorer defects: audit/round21/score_b.py loads all128 DEV labels repeatedly across failed launches, does not verify the candidate seal before scoring, reselects a nominal S0 threshold despite identical copied masks, and supplies nearest resizing as a replacement for frozen crop inversion. The label ledger must report actual member opens, not just128 unique cases. PartA and PartC were never completed. Earlier files remain unchanged; Round22 is the corrective record.
