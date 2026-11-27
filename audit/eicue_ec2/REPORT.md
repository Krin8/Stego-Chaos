# Gate EC2 — stopped at the declared time gate

The **label-free initialization passed**, but training did not start because the declared total-runtime estimate is **16.59 hours**, above the 8-hour limit. No optimizer step was taken and no label was opened. Please decide whether to authorize a longer run before any training begins.

## Frozen declaration

PROTOCOL.md SHA-256: `ac7862b6edcb337ff0b4bf40adb62a182ab06c14d16fb8a73167f5fd7e777de7`. User-approved choices recorded before work: calculate ObjNCE per image; add the T0-style learned 768→768 projection for ObjNCE only. The trained representation remains S=normalize(T+R(K)). The requested linear lambda ramp 0→0.9 over 200 batches is declared, with a note that the old T0 implementation used a step after batch 200. No earlier files were changed.

## Checks completed

| Check | Outcome | Evidence |
|---|---|---|
| EC1 E0/E2 cue reconstruction on 8 declared rows | PASS, bitwise on CPU and MPS, both training seeds | init_checks.json; device_gate.json |
| Head initialization | PASS: residual max 0; pre-normalization sum bitwise; max normalized S−T = 5.96e-8 (limit 1e-6) | init_checks.json; device_gate.json |
| Required images | 87 listed images made local; all matched their earlier recorded image-row hashes; 1,869 fit/heldout train-split images staged in local scratch; 1,887 required image, feature, naming and backbone paths stat-verified local after hydration | resume/download_summary.json; resume/local_input_manifest.json |
| C0 timing, 20 forward/backward batches | 67.37 s total; 3.368 s mean/batch | resume/timing_C0/complete.json |
| C1 timing, 20 forward/backward batches | 127.92 s total; 6.396 s mean/batch | resume/timing_C1/complete.json |
| C2 timing, 20 forward/backward batches | 124.23 s total; 6.211 s mean/batch | resume/timing_C2/complete.json |
| Timing run weights | Unchanged in each arm; optimizer updates = 0 | each timing complete.json |
| Overlap check | No overlapping STEGO/EAGLE training process found before the timing checks | resume/overlap_*.json |

Timing runs included forward and backward passes, with no optimizer updates. The training estimate projects 1,000 updates per arm (500 batches × 2 seeds) at the measured batch mean. It excludes optimizer-step cost, snapshots, extra extraction and monitoring, so the total is a lower bound.

## Why the estimate exceeds the limit

The three arms project to **4.44 hours** of forward/backward work. The readout requires **70 separate K-means fits/readouts**: five frozen baseline seeds, five shared batch-zero S seeds, and 3 arms × 2 training seeds × 2 trained snapshots × 5 K-means seeds. Batch-zero S is shared across arms/seeds because the initialization is identical. Three sealed E2 readouts on the same 16-patient data took 625.1 seconds on average (individual durations 614.3, 631.1, 629.9 s). At that measured rate, readouts project to **12.15 hours**. Together this is **16.59 hours**, before overhead.

## Stop state

No C0/C1/C2 production training, snapshot readout, naming, threshold selection, prediction sealing or Stage-B scoring has occurred. The 20-batch timing passes and initialization gates are the only EC2 computations. The original validation patients 5, 6, 8 and 30 remain excluded. Internal held-out labels remain unopened. No tuning or selection has occurred.

## Label-use ledger

- Stage A labels opened: **0**.
- Training labels opened: **0**.
- Threshold-selection labels opened: **0**.
- Held-out labels opened: **0**.
- Optimizer steps: **0**.
- Images read for initialization: only the 8 previously declared cached EC1 sign-test images, including internal heldout patients 18 and 27, solely for numerical parity; no training, fitting or scoring on them.
- User-authorized Drive hydration: 87 image PNGs only; no labels were read or downloaded.

## UNVERIFIED

No training trajectories, cue stability across snapshots, code monitors, K8/N3 scores, threshold choices, sealed predictions, held-out IoU or pass criterion have been produced. The runtime estimate is based on prior E2 sealed readout durations and excludes overhead; actual elapsed time may be longer. The full EC2 objective implementation has not been run through optimizer updates.

## Next step

The predeclared time gate requires a user decision because the lower-bound estimate is above eight hours. If you authorize the longer run, keep the protocol hash above unchanged and continue sequentially; if not, EC2 remains stopped here.
