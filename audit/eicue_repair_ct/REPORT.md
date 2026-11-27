# CT EiCue repair pilot

Per-image clustering of spectral coordinates removed the cue probe’s sensitivity to arbitrary eigenvector signs in all 24 challenges. The sparse graph failed the liver-quality gate. Retain the frozen reference for CT. The dense spectral control is a candidate for studying how regions from different scans are assigned a common identity.

## Two different questions

The training lookup assigns each vector of three spectral coordinates to a shared cosine prototype. The sign correction in src_eagle/loss.py:26 flips whole embeddings by a combined sign statistic. It does not orient each axis independently. An eigensolver can legitimately return either sign for each axis. generate.py applies three single-axis sign flips separately to each of eight previously saved V0 train embeddings, using the actual batch-zero seed-0 probe weights. After ignoring arbitrary cluster-ID permutations, probe partitions averaged 0.529825 ARI (range 0.449887 to 0.625089). Refitting per-image Euclidean K32 with the same random seed gave 1.000000 on all 24. This controlled test holds the represented graph fixed. It does not measure how often a real scan or augmentation actually undergoes a sign change, or how often a fully trained probe would fail. Exact per-challenge values are in basis.json.

The separate liver test compares dense and sparse graphs at equal input features, colour graph, eigendimension, number of regions, clustering algorithm, and evaluation frame. The sparse semantic term makes two linked changes, retaining only nearby neighbours in feature space and scaling weights by local feature distances. Their separate effects were not measured.

| Frozen B12 method | Best single region per slice, liver IoU % | Shared groups across slices, liver IoU % |
|---|---:|---:|
| Global K8 reference | 58.49 | 68.42 |
| Direct K8 per slice | 55.70 | 63.93 |
| Dense spectral graph | 59.02 | 65.10 |
| Sparse locally scaled spectral graph | 54.15 | 63.28 |

The dense spectral control scored 3.32 points above direct per-image K8 for best-region overlap. The sparse repair scored 4.87 points below dense on that metric and 5.14 points below the global K8 reference on shared-group IoU. It failed the predeclared thresholds. The dense control’s 0.53-point best-region advantage over global K8 is descriptive. Its shared grouping scored 3.31 points below the global reference. The two columns allow different mappings and aggregation, so their within-row difference does not isolate a mapping effect.

Both columns are exploratory diagnostic ceilings. Masks from the same 200 train slices determine which predicted region or group subset is called liver during scoring. The first metric averages slices within patient, then patients. The second chooses a single global subset and computes pooled IoU per patient before averaging. Neither column measures deployable N2 naming or a final refined mask. Stage A sealed all partitions before scoring. score.py reopened exactly 200 train rows from 16 previously studied patients. It reproduced both frozen control scores to within 1e-10 in fractional units. The ledger records zero validation-label reads. This pilot used no external data or head training.

## Where to take the repair

Deploy the sign-invariance change only as an experimental cue module. For EAGLE training, per-image region IDs need a common interpretation before creating prototypes across the batch (src_eagle/vendor/modules.py:490 and :507). Passing arbitrary per-slice K-means IDs to the existing medoid calculation can pool unrelated organs across people. A further test would keep the dense graph and segment boundaries fixed, then assign each segment’s mean frozen B12 descriptor to the nearest existing train-fit frozen K8 centre. Compare that global assignment against the current equal-weight clustering of segment descriptors. This would change only the assignment of region identities. It requires a new declaration and evaluation. Liver accuracy after integration, augmentation consistency and prospective patient generalization remain unverified.

Protocol SHA-256 f6f70a02fc369fbb329c3e651001e099e4f1544635c2aacd972a998df8b00e97. Stage A seal SHA-256 3b931b84c807d755f1e8b289cb60304a200e07e6ccf003fb588a95a71b03a933. Producers are generate.py for basis and cue outputs and score.py for all organ metrics. Scores, slice/patient breakdowns and the row-level ledger are in this directory.
