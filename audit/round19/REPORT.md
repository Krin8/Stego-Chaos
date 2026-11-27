# Round 19 report

Exploratory development results: label-free inference with label-assisted development choices. No neural training was run.

## Part A

Round 18 teacher manifest `44961a7a969e2c2ebc8205cc83d2dfdc062a5778b893e35b99d1e04ce842d003` was verified. Round 18 used D1-shift, scale 0.5 and spleen threshold 0.40. Its teachers are superseded by Round 19.

## Part B fold selections

|Fold|Arm|Scale|Liver threshold|Spleen threshold|Objective|
|---|---|---:|---:|---:|---:|
|0|D1|0.35|0.2|0.3|66.18|
|0|D1-shift|0.35|0.2|0.3|68.26|
|1|D1|0.35|0.2|0.3|65.43|
|1|D1-shift|0.35|0.2|0.3|67.46|
|2|D1|0.35|0.2|0.3|66.49|
|2|D1-shift|0.35|0.2|0.3|68.43|
|3|D1|0.35|0.2|0.3|65.88|
|3|D1-shift|0.35|0.2|0.3|67.82|
|4|D1|0.35|0.2|0.3|66.27|
|4|D1-shift|0.35|0.2|0.3|68.28|

## Part D all-slice results

|Organ|IoU mean ± SD (%)|Dice mean ± SD (%)|Minimum IoU (%)|<40 IoU cases|Empty-GT FP pixels|Outside-range FP pixels|
|---|---:|---:|---:|---:|---:|---:|
|liver|80.23 ± 8.38|88.76 ± 5.93|41.48|0|1724580|1526316|
|spleen|56.12 ± 16.15|70.42 ± 14.47|12.99|20|2668340|2659488|

## Per-fold means

|Fold|Organ|IoU (%)|Dice (%)|n|
|---|---|---:|---:|---:|
|0|liver|79.10|87.93|26|
|0|spleen|55.59|70.25|26|
|1|liver|80.95|89.38|26|
|1|spleen|60.45|74.31|26|
|2|liver|79.53|88.23|25|
|2|spleen|53.59|68.55|25|
|3|liver|80.89|89.21|25|
|3|spleen|57.09|71.05|25|
|4|liver|80.69|89.05|26|
|4|spleen|53.84|67.92|26|

## Ledger and limits

Stage A and Part C label opens: 0. Stage B opened DEV labels only; TEST and MRI remain 0. Detailed records: `STAGE_B_LABEL_ACCESS.jsonl`. All-slice teachers are sealed in `TEACHER_MANIFEST.json`. Per-case flags are in `ALL_SLICE_RESULTS.json`. Paired CIs against the Round 16 all-slice liver masks and the scale-bracketing bootstrap are UNVERIFIED in this report. External generalization and true patient independence remain UNVERIFIED.
