# Gate E1 · consolidated preflight

The preflight passed. No optimizer steps have been taken.

## Numerical amendment

The amendment followed the exact-bit failure, before any optimizer step or ground-truth label read. E0 uses the frozen B12 final-block output tokens. The head has 2,360,832 trainable parameters. Both seeds use the same eight training slices. The tolerances apply to maximum absolute errors; the final native and scoring masks must match exactly.

| Seed | Exact zero residual and sum | Max token error | Max liver soft error | Max all-class soft error | Exact masks at 0.30 | Changed native pixels |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 8/8 | 5.96046448e-08 | 5.96046448e-08 | 5.96046448e-08 | 8/8 | 0 |
| 1 | 8/8 | 5.96046448e-08 | 5.96046448e-08 | 5.96046448e-08 | 8/8 | 0 |

## D2 cue

Native D2 was regenerated from sealed inputs. All 1869 train predictions matched R4 at 224 bitwise. At least 128 of each cell’s 256 pixels must belong to body and at least 128 to D2 for a liver patch. Air takes precedence; remaining in-body patches retain the original K8 ID. Teacher threshold 0.30 was selected on these training patients. Independent S and E0 fits changed 0 medoid indices.

| Class | Patches | Slices present |
|---|---:|---:|
| K0 | 579 | 271 |
| K1 | 239,161 | 1869 |
| K2 | 14,362 | 1272 |
| K3 | 58,387 | 1869 |
| K4 | 785 | 269 |
| K5 | 111,159 | 1128 |
| K6 | 13 | 8 |
| K7 | 210,517 | 1869 |
| Liver | 114,055 | 1753 |
| Air | 716,278 | 1869 |

## E0 train16 prototype readout

The previous E1 stopped before E0 scoring. This is the first measured E1 prototype baseline. The earlier 85.566854% R4 number scores K8-centre D2. The methods share B12 input and downstream morphology.

| Threshold | Patient-mean pooled IoU ± sample SD (%) | Dice ± sample SD (%) |
|---|---:|---:|
| 0.50 | 61.7411 ± 3.3895 | 76.2942 ± 2.6198 |
| 0.40 | 72.6982 ± 3.1501 | 84.1547 ± 2.1266 |
| 0.30 (fixed) | 81.8448 ± 2.5870 | 89.9952 ± 1.5679 |
| 0.25 | 84.9709 ± 2.1039 | 91.8618 ± 1.2281 |
| 0.20 (selected) | 86.4623 ± 1.7255 | 92.7312 ± 0.9861 |
| 0.15 | 85.7005 ± 2.0346 | 92.2876 ± 1.1812 |
| 0.10 | 81.9305 ± 2.7401 | 90.0444 ± 1.6672 |

| Operating point | Tiny IoU / Dice | Medium IoU / Dice | Large IoU / Dice |
|---|---:|---:|---:|
| 0.30 | 51.122 / 66.486 | 79.629 / 88.587 | 87.821 / 93.492 |
| 0.20 | 62.360 / 75.635 | 85.092 / 91.914 | 90.721 / 95.125 |

Prediction-only patient-mean IoU agreement with the D2 teacher at E0 thresholds: 0.20: 94.844 ± 1.027%, 0.30: 86.369 ± 1.670%.

Independent second medoid fit and E0 prediction replay: 1869 slices; maximum centre difference 0.0; 224-mask pixel differences by threshold {'0.20': 0, '0.30': 0}. Equal predictions imply identical pooled scores against the same labels without opening them again.

## Timing and monitor checks

Twenty real batches per arm, seed 0, batch 16, MPS, synchronized forward and backward with no optimizer step. The benchmark checks finite gradients and equality of weights before and after. This measures gradient computation only; it does not measure parameter updates or later learned states. Both NCE directions use medoids; E1b keeps the within-view term, E1c adds the cross-view term (local paper Sec. 3.3.2 Eqs. 4–6 and vendor/modules.py lines 494–525).

| Arm | Completed dry batches | Wall seconds | Outcome |
|---|---:|---:|---|
| E1a | 20 | 66.55191937502241 | Passed |
| E1b | 20 | 81.78964500001166 | Passed |
| E1c | 20 | 67.89052583300509 | Passed |

T0 diagnostic exercise on frozen E0 codes (200 fixed train anchors): K8 oracle liver IoU 68.420%, random cross-image AUC 0.95427, code std 0.021204, cross-image cosine 0.926269. Code width is inferred as 768; sampling, mapping and pair labels use the original T0 definitions. This oracle uses train ground truth for mapping and scoring and is separate from the deployable prototype baseline.

Projected total 7.54 h: six runs at 500 batches 3.00 h, 30 snapshot readouts 4.53 h. Each readout is charged one train16 encoding extrapolated from 64 real slices, measured double prototype-fit/teacher-replay and seven-threshold prediction times, plus the T0 diagnostic time. Conservative work estimate, not an observed end-to-end time.

## Label ledger

{'grid_label_reads.jsonl': {'header_entries': 1, 'row_reads': 1869, 'patients': 16, 'indices_unique': 1869, 'sha256': '7321b2607f42d48f42fee9bd8d550849dd7969235d3d8cee6f80e332e1283b96'}, 'monitor_label_reads.jsonl': {'header_entries': 1, 'row_reads': 368, 'patients': 16, 'indices_unique': 368, 'sha256': '803dcab2543914b2ff60e241d9eccc01f4100b40c9ef67c76a0380d8f3f7994d'}}

Validation labels opened: zero. Optimizer steps: zero. No experimental arm scores, student trajectories, efficacy decision or held-out result can be reported from preflight. Raw evidence and full exceptions are in preflight/.

Evidence manifest SHA-256: `b168676873e2fa7fdfd00b46fe60a76ccf4ddfd3ed8fcc73ae3583fdeb510659`. Individual scored-grid masks are covered by e0_seal.json.
