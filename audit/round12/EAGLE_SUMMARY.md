# EAGLE closure on CHAOS CT

All results are exploratory. Each comparison below uses its own recorded cohort, frame, mapping and metric. The oracle cue and supervised probe scores measure different things from deployable liver IoU.

| Study and question | Recorded result | Gate or interpretation | Historical label use and source |
|---|---|---|---|
| Diagnosis — does evaluation explain the EAGLE deficit? | Same native hard evaluation: frozen K8 70.8970%, EAGLE 26.9223%. Cluster C6 captured 80.3958% of liver pixels with 28.4412% precision. | The liver cluster included substantial background. Matching the evaluator did not close the gap. | Train diagnostics and four validation patients for scoring, mapping diagnostics and visual comparisons. See ../eagle_diag/DIAGNOSIS.md and label_ledger.json, including reads of derived patch labels. |
| Gate 0 — can a CT graph make better liver segments? | V2_8 single-segment oracle 58.915%, V1 per-image k-means 53.860%, V0_8 57.340%. V2_8 cross-image 67.585%, frozen K8 68.420%. | V2_8 exceeded V1 by 5.055 points but exceeded the control by only 1.575. No cue met both conditions. | Fixed 200 train slices for scoring. ../eagle_gate0/REPORT.md lines 5–46. |
| Gate 1H — does segment voting improve refinement? | At the declared 0.5 vote, V2_8 F1 71.8143% and V5_4 F1 72.3538% versus original F1 78.9260%. Neither improved any of the 16 patients. | Neither voting arm advanced. | Train16 only, 224 scoring. ../eagle_gate1h/REPORT.md lines 20–42. |
| H0 — does extra information improve a linear probe? | Frozen-token LOPO probe 81.5790%, compared with hard K8 69.4209% and F1 78.9260%. | No tested addition passed the declared improvement, consistency and random-control rules. The probe is a supervised diagnostic. | Train16 labels used for probe fitting and scoring and error analysis. ../eagle_h0/REPORT.md and label_ledger.json. |
| R4 — does the graph help after matching threshold calibration? | Best guided threshold 0.30 gave 85.5669%. W3 at 0.20 gave 85.353%, paired difference −0.214 points, 99% CI [−0.929, +0.461]. | The graph did not meet the additional-benefit criterion. | Train16 labels for scoring and threshold selection. ../eagle_r4/REPORT.md, first_label_reads.jsonl and grid_label_reads.jsonl. |
| E1 — can the student beat its frozen prototype readout? | Selected-threshold E0 86.462%, E1b seed 1 at batch 500 about 85.35%, with 92.566% teacher agreement. | None of the three arms met the two-seed, two-snapshot criterion. | Label-assisted teacher threshold, train16 scoring and readout calibration. No validation score. ../eagle_e1/REPORT.md and training/snapshot_tables.json. |

## Storage verification

The local project path is a symlink to the Google Drive directory. For shared inodes, inventory.py records a single SHA-256 under both names. This verifies the local filesystem view only. File Provider placeholders have no local bytes available to hash under the no-download rule.

| Directory | Files | With content digest | Online-only | Differences found |
|---|---:|---:|---:|---:|
| eagle_diag | 126 | 116 | 10 | 0 |
| eagle_gate0 | 47 | 46 | 1 | 0 |
| eagle_gate1h | 1898 | 1844 | 54 | 0 |
| eagle_h0 | 199 | 191 | 8 | 0 |
| eagle_r4 | 3758 | 3686 | 72 | 0 |
| eagle_e1 | 2241 | 2170 | 71 | 0 |

File-by-file paths, sizes, hash pairs and missing digests: tree_hashes_offline.jsonl. Independent cloud replica and server-side bytes: UNVERIFIED.

### Completed offline verification, 3 November 2026

The previous table records the first pass. The remaining byte digests are now present. All 8,269 regular files across the six EAGLE directories have SHA-256 digests under both path names, with zero differences and zero unverified file contents. Both names resolve to a single filesystem tree. An independent remote backup is still unverified. See offline_recovery/tree_verification.json for the per-tree counts and offline_recovery/tree_hashes_complete.jsonl for all paths and checksums. The original offline-only report is preserved under offline_checkpoint/.
