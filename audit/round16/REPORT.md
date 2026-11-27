# Round 16 — Stage A seal report

**Status: Stage A sealed; stopped before Stage B.** This is image-only candidate generation, not a segmentation evaluation. No mask or label content was opened; no locked TEST image was processed.

## Scope and integrity

- DEVELOPMENT: 128 cases; 6,768 every-third slices (`z=0,3,...`); 2,385,049 eligible body patches. All feature/body/patch-geometry hashes matched the cache manifest. Frozen B12 features are 768-D final-block patch tokens, L2-normalized, uncentered, stored fp16.
- TEST: 80 cases excluded; no TEST image or label opened. Held-out fold counts: fold 0: 26, fold 1: 26, fold 2: 25, fold 3: 25, fold 4: 26. Training counts are 102/102/103/103/102.
- Fold rule: Round 15 metadata groups kept intact; sorted group IDs permuted using NumPy `RandomState(20261111)` and assigned round-robin to folds 0–4. Exact membership: `stageA_support/fold_membership.json`, SHA-256 `02a7bd0e75c118339a5e6fe60e079f138d33c4d68cb36d33aad72e479fddb1c5`.
- Spleen orientation: verified for 128/128 DEV cases from canonical affines. Array rows point anterior (LPS +Y); increasing image columns point patient-left (LPS +X), so image-right is patient-left. No ambiguity found.
- Frozen extractor match: crop boxes matched on 8 slices; feature arrays were bitwise identical after fp16 quantization. Before quantization, max absolute difference 0.000244141, mean 0.000004174.
- BiomedCLIP weight SHA-256: `52cc993c5c5ff962bd0c60931874bc001e7e9b41666a385530f4a036294576be`. F1 implementation `segment_ct.py` SHA-256: `83d196b8598e51db7d5aba735cfa85a96f3fb9c755d15f9f2fc3774082b1b8a4`. Stage A driver SHA-256: `7faec83b33a060de00a62fda3b46f26fbfa364575a880297826d6981b22b88d4`.

## Fits and naming

Each outer fold used a uniform, without-replacement sample of 1,000,000 body patches from the training fold’s every-third features. Seeds were `20261111 + 1000*fold`; the same sample was used for K=8/12/16. K-means used k-means++, `n_init=3`, Lloyd, `max_iter=100`, `tol=1e-4`, `copy_x=False`. Temperature was median nearest/second-nearest squared-distance gap divided by `log(4)`, floor `1e-6`, on that training sample.

### Fit times

| Fold | K | sample seed | fit seconds | temperature |
|---:|---:|---:|---:|---:|
| 0 | 8 | 20261111 | 26.533 | 0.095596 |
| 0 | 12 | 20261111 | 38.102 | 0.088986 |
| 0 | 16 | 20261111 | 33.596 | 0.071136 |
| 1 | 8 | 20262111 | 18.680 | 0.096211 |
| 1 | 12 | 20262111 | 27.214 | 0.085804 |
| 1 | 16 | 20262111 | 40.547 | 0.081158 |
| 2 | 8 | 20263111 | 21.176 | 0.096282 |
| 2 | 12 | 20263111 | 33.129 | 0.089958 |
| 2 | 16 | 20263111 | 32.866 | 0.073995 |
| 3 | 8 | 20264111 | 20.550 | 0.111252 |
| 3 | 12 | 20264111 | 29.615 | 0.085999 |
| 3 | 16 | 20264111 | 40.347 | 0.081251 |
| 4 | 8 | 20265111 | 17.645 | 0.096411 |
| 4 | 12 | 20265111 | 29.074 | 0.090093 |
| 4 | 16 | 20265111 | 37.152 | 0.081465 |

### N1/N2/N3 decisions

| Fold | K | Liver N1/N2/N3 | Spleen N1/N2/N3 |
|---:|---:|:---:|:---:|
| 0 | 8 | 6/6/6 | 3/5/abstain |
| 0 | 12 | 6/6/6 | 1/5/abstain |
| 0 | 16 | 5/5/5 | 9/0/abstain |
| 1 | 8 | 3/3/3 | 1/0/abstain |
| 1 | 12 | 8/8/8 | 7/6/abstain |
| 1 | 16 | 8/8/8 | 3/3/3 |
| 2 | 8 | 7/7/7 | 0/4/abstain |
| 2 | 12 | 4/4/4 | 6/1/abstain |
| 2 | 16 | 2/2/2 | 10/11/abstain |
| 3 | 8 | 3/3/3 | 0/5/abstain |
| 3 | 12 | 6/6/6 | 5/0/abstain |
| 3 | 16 | 4/4/4 | 10/11/abstain |
| 4 | 8 | 3/3/3 | 5/7/abstain |
| 4 | 12 | 5/5/5 | 6/3/abstain |
| 4 | 16 | 3/3/3 | 13/13/13 |

Across 15 fits: liver N3 accepted 15/15; spleen N3 accepted 2/15 and abstained 13/15. These are label-free naming outcomes, not segmentation scores. Abstentions are encoded as zero patch soft maps. Spleen N2 excludes the N3-accepted liver cluster, when one exists; when liver abstains, no cluster is considered previously named. Detailed per-cluster geometry, prompt similarities and decisions are in `stageA_sealed/naming/fold_*/K*/naming.json`.

## Stage A global seal

- Seal manifest: `stageA_sealed/stageA_manifest.json`; SHA-256 **`5d71b083773f0e3e6b82819d2aef6b45509b140caca702ff64bd96c727f6db09`** (matches its digest sidecar).
- 4,014 scientific outputs were hashed and reverified. The copied folder has 4,016 files, including manifest and digest sidecar; size 0.443 GiB. Every manifest file hash matched after copying from scratch.
- Contents: 15 center files and fit records; 15 naming records and nearest-200 lists; 1,920 candidate archives (cluster IDs uint8, liver/spleen 28×28 patch soft scores fp16); 90 rendered regression masks; indexes, prompts, and records.
- Regression sample rule: first lexicographic held-out DEV case per fold and its middle every-third slice. Rendered all K={8,12,16}, both organs, thresholds `{0.50,0.30,0.10}`.

| Fold | Case | sampled slice row | original z index |
|---:|---|---:|---:|
| 0 | amos_0038 | 21 | 63 |
| 1 | amos_0006 | 16 | 48 |
| 2 | amos_0018 | 17 | 51 |
| 3 | amos_0021 | 21 | 63 |
| 4 | amos_0014 | 15 | 45 |

Large artifacts are in `~/stego_scratch/round16`; sealed copy is `audit/round16/stageA_sealed/`. Support/timing records are in `audit/round16/stageA_support/`. Scratch free space after copy: 31.72 GiB; required stop floor is 15 GiB.

## Timing

- Pre-run projections: Stage A 2.71 h; all-slice streaming 1.53 h; both below the 12-hour limit.
- 20-slice timing: frozen feature extraction 0.1304 s/slice; F1 rendering 0.0172 s/mask. Timing-only outputs were not retained.
- First fold K=8, one-million-patch fit: 26.533 s, 57 iterations; reused after its sample digest matched.
- N1 crop timing: 0.02313 s/crop; projected 36,000 crops. Observed naming phase: 1,055.02 s.
- Observed component times: cache extraction 985.35 s (sum of per-case timers); fit phase 462.26 s (K-means fit calls sum 446.23 s); naming 1,055.02 s; assignment/scoring 48.60 s; regression render 2.01 s. Sum 42.6 min, excluding setup, seal hashing and copying.
- Free-space trace: `stageA_support/free_space.jsonl`.

## Deviations, label ledger, and stop point

- Two pre-seal implementation issues were corrected: initial image guard omitted DEV files in `imagesVa/` and stopped before opening the archive member; first score attempt failed on a final short slice batch before writing any score archive. Clean reruns used sealed fits/naming. A post-seal verifier field-name typo was corrected without changing artifacts. Full details: `stageA_support/execution_events.json`.
- Stage A label/mask opens: **0**. Stage B label opens: **0**. TEST image/feature/prediction operations: **0**. No scoring, threshold selection, teacher assembly, or all-slice inference was run.
- All-slice inference and selected OOF teacher masks depend on Stage B fold-label selection under the amended plan. Stage B has not started and requires separate approval.

## Declaration and input hashes

- `DECLARED.md`: `92bf761c9657d5bf9aada9cac9fa1b02198aa2217df34e6c7adc9fa0fc133c4c`
- `DECLARED_AMENDMENT.md`: `5a8539e4232b7b2be56c150c881f395202ffed89d4c9c78525a217625ff7dcd4`
- `EXECUTION_CLARIFICATION.md`: `37193711be530ecb29ea76e9300f0cf33b1b750d926ff05fb8000a6c284a1f23`
- Round 15 split manifest: `d73910754bc23529b1ae83b56190cff690e425eff3ec52b5fd2535f9d28919e7`
- DEV feature-cache manifest: `76aba76974e7052848b0850b49de83c11724e1f729e8176f26664201931bf5b9`
- Global Stage A seal: `5d71b083773f0e3e6b82819d2aef6b45509b140caca702ff64bd96c727f6db09`

## UNVERIFIED

- Liver and spleen segmentation quality (no labels scored).
- Selected K/threshold per fold, all-slice inference, and final OOF teacher-mask quality (Stage B pending).
- Locked TEST performance and generalization.
- Whether Round 15 metadata groups identify unique people; true patient identity remains UNVERIFIED.
- Whether Stage B/all-slice rendering reveals a bug; per protocol, a post-seal bug requires rerunning both stages.
