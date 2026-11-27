# Part A — exploratory diagnostic, all native slices

| Set | Organ | Cases | B1 IoU % | Component-oracle IoU % | Non-best B1 cases |
|---|---|---:|---:|---:|---:|
| all128 | liver | 128 | 80.7577 | 80.7577 | 0 |
| Round20_failures | liver | 5 | 50.3541 | 50.3541 | 0 |
| all128 | spleen | 128 | 59.9626 | 61.3700 | 4 |
| Round20_failures | spleen | 20 | 29.2551 | 38.2624 | 4 |

Oracle uses GT to pick a component and is not deployable. HU and distance distributions pool voxels; IoU averages patients. Tissue intervals do not partition all HU values. Non-best requires strictly lower IoU; equal-IoU ties are not failures.

| Set/organ | Voxels | Type | Mean HU | Q1 / median / Q3 | Air fraction | Fat fraction | Soft fraction | Bone fraction |
|---|---:|---|---:|---|---:|---:|---:|---:|
| liver_all128 | 90567467 | TP | 77.673 | 57.000 / 72.000 / 96.000 | 0.00000 | 0.00051 | 0.88603 | 0.00227 |
| liver_all128 | 9628872 | FP | 43.386 | 14.000 / 34.000 / 64.000 | 0.00057 | 0.02790 | 0.83705 | 0.00906 |
| liver_Round20_failures | 3337480 | TP | 97.804 | 51.000 / 77.000 / 158.000 | 0.00000 | 0.00027 | 0.69495 | 0.03563 |
| liver_Round20_failures | 2993932 | FP | 21.101 | 8.000 / 16.000 / 27.000 | 0.00000 | 0.00272 | 0.89102 | 0.00655 |
| spleen_all128 | 12796516 | TP | 91.426 | 58.000 / 92.000 / 118.000 | 0.00000 | 0.00200 | 0.76637 | 0.00935 |
| spleen_all128 | 4896046 | FP | 11.338 | 0.000 / 24.000 / 58.000 | 0.02710 | 0.12350 | 0.64475 | 0.02593 |
| spleen_Round20_failures | 1231383 | TP | 79.253 | 46.000 / 63.000 / 93.000 | 0.00000 | 0.00159 | 0.85072 | 0.06370 |
| spleen_Round20_failures | 1912212 | FP | 8.343 | 6.000 / 20.000 / 40.000 | 0.02301 | 0.02933 | 0.79426 | 0.00683 |

| Set/organ | FP inside GT box | Outside ≤10mm | >10–30mm | >30mm |
|---|---:|---:|---:|---:|
| liver_all128 | 8224587 | 730698 | 530096 | 143491 |
| liver_Round20_failures | 1953927 | 486379 | 460102 | 93524 |
| spleen_all128 | 3412185 | 817392 | 478010 | 188459 |
| spleen_Round20_failures | 927105 | 434383 | 367834 | 182890 |
