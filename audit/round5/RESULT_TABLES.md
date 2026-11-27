# Round 5 detailed result tables

All values are percent unless marked pp. Patient metrics pool pixels within a patient, then average patients equally. SD is sample SD. F1 denotes the fixed refinement, not the Dice metric. All cohorts informed earlier choices; all results exploratory. Producer: report_supplement.py from phaseB/selection_results.json, confirmation_results.json and mri_results.json; no masks opened.

## B2 per-patient primary F1 IoU

| Patient | B6 | B7 | B8 | B9 | B10 | B11 | B12 | V12 |
|---|---|---|---|---|---|---|---|---|
| 1 | 60.6241 | 63.9835 | 66.4315 | 72.1134 | 82.3022 | 79.3706 | 75.5484 | 79.7128 |
| 2 | 65.2858 | 68.1467 | 68.2639 | 72.3423 | 69.5998 | 75.7932 | 76.0412 | 84.4201 |
| 10 | 66.3919 | 69.4724 | 68.9828 | 69.8798 | 78.6022 | 76.5867 | 70.7187 | 80.5381 |
| 14 | 54.0203 | 49.1072 | 60.3002 | 63.4042 | 73.9754 | 74.4444 | 69.2717 | 77.9200 |
| 16 | 69.5281 | 70.4327 | 72.8746 | 74.4775 | 79.6209 | 80.1563 | 75.5081 | 82.6634 |
| 18 | 60.7660 | 63.1207 | 66.0485 | 68.1448 | 77.7369 | 73.9175 | 67.8751 | 77.6913 |
| 19 | 61.3053 | 63.1493 | 65.3432 | 70.2138 | 74.3409 | 73.9234 | 68.3016 | 78.8910 |
| 21 | 69.8490 | 73.7519 | 72.1436 | 74.4247 | 77.0480 | 82.9161 | 82.2842 | 80.7075 |
| 22 | 46.1528 | 57.0595 | 64.3646 | 72.4407 | 75.8530 | 79.0736 | 75.5948 | 83.0956 |
| 23 | 71.7123 | 73.3311 | 73.4741 | 76.6108 | 80.3753 | 82.1021 | 76.8808 | 79.0429 |
| 24 | 64.9256 | 67.3926 | 68.1056 | 70.3767 | 78.7446 | 76.3393 | 69.8875 | 78.4252 |
| 25 | 65.1759 | 63.9363 | 64.9485 | 70.0417 | 79.9131 | 61.0261 | 61.9341 | 78.1430 |
| 26 | 59.5417 | 61.7952 | 63.7089 | 71.9250 | 67.3464 | 78.2056 | 72.6042 | 77.5871 |
| 27 | 66.0390 | 67.0546 | 68.9403 | 71.1709 | 75.2547 | 79.6398 | 75.7185 | 78.1930 |
| 28 | 59.2205 | 61.0770 | 65.7596 | 66.5833 | 75.3279 | 73.9372 | 69.6029 | 78.9998 |
| 29 | 59.0124 | 61.6286 | 64.3839 | 70.7985 | 77.7998 | 76.1817 | 76.0350 | 82.1232 |

## B3 summary, all four patients

| Variant | Resolution | Method | IoU mean ± SD | Dice mean ± SD | Abstentions | Conditional IoU / Dice |
|---|---|---|---|---|---|---|
| B12 | 224 | hard | 68.3255 ± 2.9387 | 81.1554 ± 2.0792 | 0/4 | 68.3255 / 81.1554 |
| B12 | 224 | F1 | 71.4527 ± 3.7664 | 83.3073 ± 2.5748 | 0/4 | 71.4527 / 83.3073 |
| B12 | 512 | hard | 68.3963 ± 2.8576 | 81.2068 ± 2.0193 | 0/4 | 68.3963 / 81.2068 |
| B12 | 512 | F1 | 71.4319 ± 3.7636 | 83.2932 ± 2.5733 | 0/4 | 71.4319 / 83.2932 |
| V12 | 224 | hard | 71.2359 ± 1.9898 | 83.1903 ± 1.3517 | 0/4 | 71.2359 / 83.1903 |
| V12 | 224 | F1 | 80.0634 ± 1.7611 | 88.9200 ± 1.0906 | 0/4 | 80.0634 / 88.9200 |
| V12 | 512 | hard | 71.3056 ± 1.8919 | 83.2389 ± 1.2840 | 0/4 | 71.3056 / 83.2389 |
| V12 | 512 | F1 | 80.0282 ± 1.7502 | 88.8984 ± 1.0844 | 0/4 | 80.0282 / 88.8984 |

## B4 paired MRI contrasts: V12 minus B12, native soft F1

Abstentions are scored as empty masks. Each interval resamples the same 20 patients in both variants; 10,000 paired bootstrap draws, seed20261012. No MRI result triggers a new choice.

| Sequence / condition | Naming | Organ | Mean IoU difference pp | 95% CI | 99% CI |
|---|---|---|---:|---|---|
| T1DUAL / original | N1 | left_kidney | -1.0794 | [-1.5314, -0.5879] | [-1.6613, -0.4032] |
| T1DUAL / original | N1 | liver | 8.1143 | [4.2074, 12.1253] | [3.1143, 13.4053] |
| T1DUAL / original | N1 | right_kidney | -0.9303 | [-2.3232, 0.4446] | [-2.7544, 0.8816] |
| T1DUAL / original | N1 | spleen | -0.3700 | [-0.6981, -0.0799] | [-0.8171, -0.0097] |
| T1DUAL / original | N3 | left_kidney | 0.0000 | [0.0000, 0.0000] | [0.0000, 0.0000] |
| T1DUAL / original | N3 | liver | 8.1143 | [4.2074, 12.1253] | [3.1143, 13.4053] |
| T1DUAL / original | N3 | right_kidney | 0.0000 | [0.0000, 0.0000] | [0.0000, 0.0000] |
| T1DUAL / original | N3 | spleen | 0.0000 | [0.0000, 0.0000] | [0.0000, 0.0000] |
| T2SPIR / original | N1 | left_kidney | 1.8962 | [1.1578, 2.6756] | [0.9487, 2.8905] |
| T2SPIR / original | N1 | liver | 4.3423 | [2.0311, 6.7083] | [1.2528, 7.3880] |
| T2SPIR / original | N1 | right_kidney | 0.3763 | [0.1310, 0.7027] | [0.0852, 0.8262] |
| T2SPIR / original | N1 | spleen | -1.7807 | [-2.5452, -1.0536] | [-2.8157, -0.8488] |
| T2SPIR / original | N3 | left_kidney | 0.0000 | [0.0000, 0.0000] | [0.0000, 0.0000] |
| T2SPIR / original | N3 | liver | 4.3423 | [2.0311, 6.7083] | [1.2528, 7.3880] |
| T2SPIR / original | N3 | right_kidney | 0.0000 | [0.0000, 0.0000] | [0.0000, 0.0000] |
| T2SPIR / original | N3 | spleen | 0.0000 | [0.0000, 0.0000] | [0.0000, 0.0000] |
| T2SPIR / repaired | N1 | left_kidney | -0.0184 | [-0.0510, -0.0007] | [-0.0659, -0.0004] |
| T2SPIR / repaired | N1 | liver | 4.9547 | [2.5091, 7.3445] | [1.6956, 8.0011] |
| T2SPIR / repaired | N1 | right_kidney | -0.0012 | [-0.0200, 0.0141] | [-0.0279, 0.0184] |
| T2SPIR / repaired | N1 | spleen | -12.0328 | [-15.4785, -9.0600] | [-16.7345, -8.2549] |
| T2SPIR / repaired | N3 | left_kidney | 0.0000 | [0.0000, 0.0000] | [0.0000, 0.0000] |
| T2SPIR / repaired | N3 | liver | -54.7637 | [-61.3115, -46.4548] | [-62.6255, -43.7698] |
| T2SPIR / repaired | N3 | right_kidney | 0.0000 | [0.0000, 0.0000] | [0.0000, 0.0000] |
| T2SPIR / repaired | N3 | spleen | 0.0000 | [0.0000, 0.0000] | [0.0000, 0.0000] |

## B4 optimistic label-assisted diagnostic

The subset is chosen using pooled labels of the same 20 MRI patients being scored. These are hard-assignment diagnostic scores, without F1 refinement, and are not label-free inference results.

| Sequence / condition | Variant | Organ | Selected subset | IoU mean ± SD | Dice mean ± SD |
|---|---|---|---|---|---|
| T1DUAL / original | B12 | left_kidney | [5] | 4.0370 ± 0.7979 | 7.7500 ± 1.4726 |
| T1DUAL / original | B12 | liver | [0] | 30.4534 ± 7.8944 | 46.1498 ± 9.3903 |
| T1DUAL / original | B12 | right_kidney | [5] | 3.8810 ± 0.8812 | 7.4589 ± 1.6296 |
| T1DUAL / original | B12 | spleen | [0] | 3.8086 ± 3.2163 | 7.1729 ± 5.6056 |
| T1DUAL / original | V12 | left_kidney | [0] | 3.3331 ± 0.7834 | 6.4406 ± 1.4630 |
| T1DUAL / original | V12 | liver | [5] | 35.6455 ± 10.9787 | 51.6037 ± 12.4321 |
| T1DUAL / original | V12 | right_kidney | [0] | 3.1342 ± 0.8402 | 6.0657 ± 1.5805 |
| T1DUAL / original | V12 | spleen | [0] | 2.3394 ± 1.4755 | 4.5344 ± 2.7358 |
| T2SPIR / original | B12 | left_kidney | [2] | 3.9598 ± 4.8628 | 7.2536 ± 8.2179 |
| T2SPIR / original | B12 | liver | [3] | 40.2262 ± 12.2834 | 56.1388 ± 14.9991 |
| T2SPIR / original | B12 | right_kidney | [2] | 5.8433 ± 6.9622 | 10.3215 ± 11.5404 |
| T2SPIR / original | B12 | spleen | [3] | 5.1207 ± 3.6767 | 9.5248 ± 6.5583 |
| T2SPIR / original | V12 | left_kidney | [3] | 3.1857 ± 1.8919 | 6.1133 ± 3.5234 |
| T2SPIR / original | V12 | liver | [6] | 40.8819 ± 10.6272 | 57.1140 ± 12.9974 |
| T2SPIR / original | V12 | right_kidney | [3] | 5.1403 ± 3.3009 | 9.6012 ± 5.9311 |
| T2SPIR / original | V12 | spleen | [6] | 5.5353 ± 3.5764 | 10.2851 ± 6.3690 |
| T2SPIR / repaired | B12 | left_kidney | [4] | 6.8729 ± 2.8063 | 12.7423 ± 4.7925 |
| T2SPIR / repaired | B12 | liver | [7] | 54.4129 ± 13.2565 | 69.2818 ± 14.8002 |
| T2SPIR / repaired | B12 | right_kidney | [4] | 7.4234 ± 3.6047 | 13.6339 ± 5.8728 |
| T2SPIR / repaired | B12 | spleen | [4] | 12.6258 ± 5.1109 | 22.0691 ± 8.1826 |
| T2SPIR / repaired | V12 | left_kidney | [4] | 9.3112 ± 3.4971 | 16.8640 ± 5.6693 |
| T2SPIR / repaired | V12 | liver | [2] | 50.2466 ± 9.3261 | 66.3196 ± 9.6444 |
| T2SPIR / repaired | V12 | right_kidney | [4] | 7.6684 ± 2.7087 | 14.1361 ± 4.5339 |
| T2SPIR / repaired | V12 | spleen | [4] | 8.5980 ± 3.2545 | 15.6736 ± 5.6551 |

## B4 frozen naming decisions

| Sequence / condition | Variant | N1 | N2 | N3 |
|---|---|---|---|---|
| T1DUAL / original | B12 | {'liver': 0, 'spleen': 5, 'kidney': 5} | {'liver': 0, 'spleen': 3, 'kidney': 4} | {'liver': 0, 'spleen': None, 'kidney': None} |
| T1DUAL / original | V12 | {'liver': 5, 'spleen': 5, 'kidney': 0} | {'liver': 5, 'spleen': 2, 'kidney': 6} | {'liver': 5, 'spleen': None, 'kidney': None} |
| T2SPIR / original | B12 | {'liver': 3, 'spleen': 4, 'kidney': 0} | {'liver': 3, 'spleen': 6, 'kidney': 1} | {'liver': 3, 'spleen': None, 'kidney': None} |
| T2SPIR / original | V12 | {'liver': 6, 'spleen': 7, 'kidney': 7} | {'liver': 6, 'spleen': 2, 'kidney': 5} | {'liver': 6, 'spleen': None, 'kidney': None} |
| T2SPIR / repaired | B12 | {'liver': 7, 'spleen': 4, 'kidney': 2} | {'liver': 7, 'spleen': 6, 'kidney': 3} | {'liver': 7, 'spleen': None, 'kidney': None} |
| T2SPIR / repaired | V12 | {'liver': 2, 'spleen': 4, 'kidney': 5} | {'liver': 5, 'spleen': 1, 'kidney': 3} | {'liver': None, 'spleen': None, 'kidney': None} |

## Recorded label-read chronology

| Stage | Prediction seal UTC | First recorded label read UTC | Seal before labels |
|---|---|---|---|
| all_lopo_sealed.json | 2026-10-12T03:17:50.091958+00:00 | 2026-10-12T03:17:51.299000+00:00 | True |
| confirmation_sealed.json | 2026-10-12T03:30:21.194810+00:00 | 2026-10-12T03:30:22.203274+00:00 | True |
| mri_all_sealed.json | 2026-10-12T03:40:04.107743+00:00 | 2026-10-12T03:40:05.034897+00:00 | True |

133 CT/MRI fitting-and-prediction ledgers contain zero recorded label-file reads. See final_label_chronology.json. This verifies these current executions, not the missing historical VERIFY4 ledger.
