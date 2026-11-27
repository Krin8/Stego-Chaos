# Round 25 class-wise results

Scope: AMOS DEV 128 cases; every-third slices; native 512x512; OOF.

The prior report used “mean ± SD” to show the mean of 128 per-case pooled IoUs followed by their sample standard deviation. These are not confidence intervals. Here mean and SD are in separate columns; all per-case values and confusion counts are in `RESULTS.json`.

Classes: liver = the existing Round 18 fold/K liver output; spleen = the tested Round 25 spleen output after removing overlap with liver; background = every pixel that is neither liver nor spleen, with all other AMOS labels collapsed into background. Liver has priority on overlap.

| K | Spleen method | Class | Mean case IoU (%) | Sample SD (percentage points) | Micro IoU (%) | n |
|---:|---|---|---:|---:|---:|---:|
| 24 | hungarian | liver | 77.5574478354 | 8.5740802741 | 78.0946333684 | 128 |
| 24 | hungarian | spleen | 4.1589771860 | 7.0437095839 | 6.7018318481 | 128 |
| 24 | hungarian | background | 99.0807756710 | 0.5135742740 | 99.0636680648 | 128 |
| 24 | n1 | liver | 77.5574478354 | 8.5740802741 | 78.0946333684 | 128 |
| 24 | n1 | spleen | 7.5413917856 | 7.6363981756 | 6.3707687000 | 128 |
| 24 | n1 | background | 98.6791891682 | 0.7500080609 | 98.6003121060 | 128 |
| 24 | n2 | liver | 77.5574478354 | 8.5740802741 | 78.0946333684 | 128 |
| 24 | n2 | spleen | 0.0024289906 | 0.0147444008 | 0.0012300518 | 128 |
| 24 | n2 | background | 97.3305655878 | 0.9250132654 | 97.2013112226 | 128 |
| 32 | hungarian | liver | 77.2332922157 | 8.8940307402 | 77.6953471909 | 128 |
| 32 | hungarian | spleen | 14.7219060807 | 22.4578211974 | 16.7188322287 | 128 |
| 32 | hungarian | background | 99.2646569563 | 0.4519787587 | 99.2702191993 | 128 |
| 32 | n1 | liver | 77.2332922157 | 8.8940307402 | 77.6953471909 | 128 |
| 32 | n1 | spleen | 17.9481998727 | 21.0972620165 | 13.0593284332 | 128 |
| 32 | n1 | background | 98.9706410888 | 0.6189412558 | 98.9879771581 | 128 |
| 32 | n2 | liver | 77.2332922157 | 8.8940307402 | 77.6953471909 | 128 |
| 32 | n2 | spleen | 0.0066996375 | 0.0312997897 | 0.0043428191 | 128 |
| 32 | n2 | background | 97.3907052493 | 0.8978588939 | 97.2719303292 | 128 |

Stage A seal SHA-256: `1524e17524d3aa968a1931580132248b2980ae5450c7cb8860c2c79ed229460d`.
Label-use ledger rows: 128 derived target-cache reads; raw AMOS archive labels opened: 0; TEST/MRI opened: 0.
