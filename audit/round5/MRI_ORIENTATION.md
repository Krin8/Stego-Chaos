# MRI DICOM orientation audit

Producer: mri_image_audit.py; all per-slice headers in mri_headers.json; all ordering arrays in orientation.json. No masks read. First triplet is direction when column index increases; second when row index increases; physical position projected on their cross product. “Axial exact” uses the declared 1e-4 component tolerance; slight obliquity is flagged without calling it a side reversal.

| Sequence | Patient | Slices | Column-index direction | Row-index direction | Exact axial / dominant | Position order | Duplicates |
|---|---|---:|---|---|---|---|---:|
| T1DUAL | 1 | 25 | [1.0, 0.0, 0.0] | [0.0, 1.0, 0.0] | True / True | strictly ascending | 0 |
| T1DUAL | 2 | 21 | [0.9999886155128, 0.0, -0.0047766352072] | [0.0, 1.0, 0.0] | False / False | strictly ascending | 0 |
| T1DUAL | 3 | 21 | [1.0, 0.0, 0.0] | [0.0, 1.0, 0.0] | True / True | strictly ascending | 0 |
| T1DUAL | 5 | 24 | [1.0, 0.0, 0.0] | [0.0, 1.0, 0.0] | True / True | strictly ascending | 0 |
| T1DUAL | 8 | 36 | [1.0, 0.0, 0.0] | [0.0, 1.0, 0.0] | True / True | strictly ascending | 0 |
| T1DUAL | 10 | 33 | [1.0, 0.0, 0.0] | [0.0, 1.0, 0.0] | True / True | strictly ascending | 0 |
| T1DUAL | 13 | 27 | [1.0, 0.0, 0.0] | [0.0, 1.0, 0.0] | True / True | strictly ascending | 0 |
| T1DUAL | 15 | 25 | [1.0, 0.0, 0.0] | [0.0, 1.0, 0.0] | True / True | strictly ascending | 0 |
| T1DUAL | 19 | 25 | [1.0, 0.0, 0.0] | [0.0, 1.0, 0.0] | True / True | strictly ascending | 0 |
| T1DUAL | 20 | 21 | [1.0, 0.0, 0.0] | [0.0, 1.0, 0.0] | True / True | strictly ascending | 0 |
| T1DUAL | 21 | 21 | [0.9997271895409, 0.0094338627532, -0.02136612311] | [-0.0094312336295, 0.9999554753304, 0.0002238224406] | False / False | strictly ascending | 0 |
| T1DUAL | 22 | 24 | [0.9999698996544, 0.0050446353853, -0.0058990521356] | [-0.0051399474032, 0.999854683876, -0.0162551701068] | False / False | strictly ascending | 0 |
| T1DUAL | 31 | 20 | [1.0, 0.0, 0.0] | [0.0, 0.9999789595604, -0.0064869225025] | False / False | strictly ascending | 0 |
| T1DUAL | 32 | 29 | [1.0, 0.0, 0.0] | [0.0, 1.0, 0.0] | True / True | strictly ascending | 0 |
| T1DUAL | 33 | 24 | [0.9999985098839, 0.0008235020796, 0.0015211423161] | [-0.0008405653643, 0.9999363422394, 0.0112510314211] | False / False | strictly ascending | 0 |
| T1DUAL | 34 | 35 | [1.0, 0.0, 0.0] | [0.0, 1.0, 0.0] | True / True | strictly ascending | 0 |
| T1DUAL | 36 | 21 | [1.0, 0.0, 0.0] | [0.0, 1.0, 0.0] | True / True | strictly ascending | 0 |
| T1DUAL | 37 | 23 | [1.0, 0.0, 0.0] | [0.0, 1.0, 0.0] | True / True | strictly ascending | 0 |
| T1DUAL | 38 | 24 | [1.0, 0.0, 0.0] | [0.0, 1.0, 0.0] | True / True | strictly ascending | 0 |
| T1DUAL | 39 | 21 | [0.999110519886, -0.0421353019773, 0.0016553440364] | [0.0421352423728, 0.9991118907928, 6.98104195e-05] | False / False | strictly ascending | 0 |
| T2SPIR | 1 | 24 | [1.0, 0.0, 0.0] | [0.0, 1.0, 0.0] | True / True | strictly ascending | 0 |
| T2SPIR | 2 | 23 | [0.9999886155128, 0.0, -0.0047766352072] | [0.0, 1.0, 0.0] | False / False | strictly ascending | 0 |
| T2SPIR | 3 | 21 | [1.0, 0.0, 0.0] | [0.0, 1.0, 0.0] | True / True | strictly ascending | 0 |
| T2SPIR | 5 | 24 | [1.0, 0.0, 0.0] | [0.0, 1.0, 0.0] | True / True | strictly ascending | 0 |
| T2SPIR | 8 | 29 | [1.0, 0.0, 0.0] | [0.0, 1.0, 0.0] | True / True | strictly ascending | 0 |
| T2SPIR | 10 | 25 | [1.0, 0.0, 0.0] | [0.0, 1.0, 0.0] | True / True | strictly ascending | 0 |
| T2SPIR | 13 | 28 | [1.0, 0.0, 0.0] | [0.0, 1.0, 0.0] | True / True | strictly ascending | 0 |
| T2SPIR | 15 | 26 | [1.0, 0.0, 0.0] | [0.0, 1.0, 0.0] | True / True | strictly ascending | 0 |
| T2SPIR | 19 | 25 | [1.0, 0.0, 0.0] | [0.0, 1.0, 0.0] | True / True | strictly ascending | 0 |
| T2SPIR | 20 | 24 | [1.0, 0.0, 0.0] | [0.0, 1.0, 0.0] | True / True | strictly ascending | 0 |
| T2SPIR | 21 | 21 | [0.9997271895409, 0.0094338627532, -0.02136612311] | [-0.0094312336295, 0.9999554753304, 0.0002238224406] | False / False | strictly ascending | 0 |
| T2SPIR | 22 | 27 | [0.9999698996544, 0.0050446353853, -0.0058990521356] | [-0.0051399474032, 0.999854683876, -0.0162551701068] | False / False | strictly ascending | 0 |
| T2SPIR | 31 | 20 | [1.0, 0.0, 0.0] | [0.0, 0.9999789595604, -0.0064869225025] | False / False | strictly ascending | 0 |
| T2SPIR | 32 | 30 | [1.0, 0.0, 0.0] | [0.0, 1.0, 0.0] | True / True | strictly ascending | 0 |
| T2SPIR | 33 | 27 | [0.9999985098839, 0.0008235020796, 0.0015211423161] | [-0.0008405653643, 0.9999363422394, 0.0112510314211] | False / False | strictly ascending | 0 |
| T2SPIR | 34 | 25 | [1.0, 0.0, 0.0] | [0.0, 1.0, 0.0] | True / True | strictly ascending | 0 |
| T2SPIR | 36 | 23 | [1.0, 0.0, 0.0] | [0.0, 1.0, 0.0] | True / True | strictly ascending | 0 |
| T2SPIR | 37 | 24 | [1.0, 0.0, 0.0] | [0.0, 1.0, 0.0] | True / True | strictly ascending | 0 |
| T2SPIR | 38 | 24 | [1.0, 0.0, 0.0] | [0.0, 1.0, 0.0] | True / True | strictly ascending | 0 |
| T2SPIR | 39 | 22 | [0.999110519886, -0.0421353019773, 0.0016553440364] | [0.0421352423728, 0.9991118907928, 6.98104195e-05] | False / False | strictly ascending | 0 |
