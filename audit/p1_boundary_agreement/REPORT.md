# Boundary refinement with a frozen STEGO P1 head

Every third axial slice, 128 AMOS development CT cases. Direct prompt + F1 supplied every starting mask. The original optimized P1 head compared features at corresponding body locations across adjacent sampled slices. A pixel could flip only near the existing contour, when both surrounding masks agreed on the opposite label and both P1 feature similarities exceeded or equalled their slice-pair medians. The baseline and both controls received the identical 3D largest-component step. The frozen B12 and P1 arms used the same spatial rule and per-pair median calibration. Each representation computes its own similarity values.

| Pipeline | Mean case liver IoU (%) | Mean case spleen IoU (%) |
|---|---:|---:|
| Direct prompts + F1 + 3D cleanup | 80.1700 | 59.0361 |
| Boundary agreement only | 79.9649 | 58.0790 |
| Boundary agreement with frozen B12 features | 80.1591 | 58.9441 |
| Boundary agreement with trained P1 features | 80.1615 | 58.9699 |

## Paired gains from the P1 variant

Differences in percentage points; case-paired bootstrap 99% intervals with 10,000 resamples, seed 20261124.

- Liver, P1 minus Direct prompts + F1 + 3D cleanup: -0.0085 [-0.0242, +0.0063], 65/128 cases improved.
- Spleen, P1 minus Direct prompts + F1 + 3D cleanup: -0.0662 [-0.3454, +0.0849], 65/128 cases improved.
- Liver, P1 minus Boundary agreement only: +0.1967 [+0.1002, +0.2966], 77/128 cases improved.
- Spleen, P1 minus Boundary agreement only: +0.8910 [+0.4210, +1.4065], 75/128 cases improved.
- Liver, P1 minus Boundary agreement with frozen B12 features: +0.0024 [-0.0123, +0.0186], 66/128 cases improved.
- Spleen, P1 minus Boundary agreement with frozen B12 features: +0.0258 [-0.0460, +0.0939], 72/128 cases improved.

Predictions were sealed before reading derived development targets. The baseline masks and per-case baseline confusion counts reproduced exactly. No training or tuning in this run. Earlier direct-prompt thresholds were label-assisted development choices. These are exploratory results on previously used cases. The experiment did not evaluate all-slice inference, the locked test set, or MRI.
