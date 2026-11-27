# EAGLE bounded repair report

## Verdict
Fidelity audit: the nearly constant color RBF and negative-shift factor3.5 are inherited upstream behavior. The image-kNN substitution is an adaptation; its positive loss still pairs each partner with its own augmentation. Whether bounded corrections improve CT remains unverified until the runs and replication gate finish.

Existing pipeline/source is unchanged. No validation scoring has been performed in this round. Train200 oracle mapping and AUC use training labels and are optimistic diagnostics.

## Phase A evidence
Full ranked fidelity table: [DEVIATIONS.md](DEVIATIONS.md). Measurements: phase_a_measurements.json; source/input hashes: phase_a_provenance.json. Control/helper parity and backward checks: adapter_verification.json. Calibration: color sigma0.2166289985179901; fixed negative shift0.8011875748634338. The latter attracts10% of the declared random pairs, versus0% with the prior final-head dynamic shifts1.8734–2.1446.

## Fixed gates and baseline spread
Protocol: [PROTOCOL.md](PROTOCOL.md). Pass is evaluated at batch1000 only, separately for seeds0 and1; both need IoU≥68.4+baseline seedSD and random-cross-image AUC≥.95. No validation result is used for choosing an arm, checkpoint or seed.

Frozen train200 K8 oracle patient-mean IoUs, seeds0/1/2: 68.419853%, 68.773127%, 68.429407%.
Baseline sample SD: 0.201261 IoU points; pass threshold: 68.601261%.
Producer: baseline_spread.py; training labels only for subset mapping and scoring. Seed0 reproduces the earlier68.4199% value.

## Snapshot results

| Arm | Seed | Batch | Train200 oracle patient IoU % | Random AUC | Intra AUC | Code std | Cross-image cosine | K8 active≥1% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|control|0|250|68.0634|0.950833|0.972271|0.040433|0.437648|8|
|control|0|500|67.9849|0.929005|0.968038|0.040167|0.310444|8|
|control|0|750|67.7607|0.919660|0.966868|0.040119|0.302099|8|
|control|0|1000|66.5562|0.905932|0.961544|0.040086|0.213989|8|
|control|0|1500|66.0297|0.892015|0.961791|0.039425|0.249585|8|
|control|0|2000|65.0736|0.885550|0.961558|0.039208|0.190190|8|
|color|0|250|67.8347|0.955210|0.974613|0.040665|0.396471|8|
|color|0|500|67.9962|0.916968|0.962175|0.040321|0.301895|8|
|color|0|750|68.0701|0.917665|0.963261|0.039994|0.335759|8|
|color|0|1000|68.1058|0.911931|0.964287|0.040208|0.244159|8|
|color|0|1500|67.8786|0.882308|0.956652|0.039789|0.211867|8|
|color|0|2000|67.1264|0.891118|0.960322|0.039461|0.188341|8|
|color|1|250|67.6228|0.955618|0.973241|0.040483|0.436492|8|
|color|1|500|68.7908|0.933224|0.966492|0.039752|0.438954|8|
|color|1|750|68.6193|0.928624|0.965753|0.039974|0.347798|8|
|color|1|1000|67.6543|0.902771|0.958695|0.039656|0.373371|8|
|color|1|1500|67.4884|0.894624|0.956209|0.039664|0.248767|8|
|color|1|2000|66.9035|0.881855|0.963615|0.039467|0.170471|8|
|negative|0|250|29.8957|0.873935|0.892305|0.028754|0.719814|8|
|negative|0|500|25.0908|0.843802|0.886444|0.029416|0.415926|8|
|negative|0|750|20.5472|0.835573|0.883762|0.029714|0.375310|8|
|negative|0|1000|24.3709|0.874161|0.915192|0.029901|0.384443|8|
|negative|0|1500|25.3171|0.815182|0.909940|0.029497|0.256230|8|
|negative|0|2000|23.3623|0.806081|0.896140|0.029542|0.243971|8|

Each row is produced by snapshot_readout.py and its named run/batch JSON. Those files include complete per-patient scores, confusion matrices, mappings and usage fractions. No row is a validation score.

## Decision and hypotheses
```json
{
  "threshold_iou_percent": 68.6012614654535,
  "auc_threshold": 0.95,
  "control": {
    "iou": 66.55617303725163,
    "auc": 0.9059319473028433
  },
  "points": {
    "color": {
      "seed0": {
        "iou": 68.10583285997305,
        "auc": 0.91193082308278
      },
      "replicated": true,
      "seed1": {
        "iou": 67.65430945915517,
        "auc": 0.9027711637503845
      }
    },
    "negative": {
      "seed0": {
        "iou": 24.370874068352784,
        "auc": 0.8741609724555628
      },
      "replicated": false
    }
  },
  "combined_eligible": false,
  "passing": [],
  "selected": null,
  "selected_seed": null,
  "selected_batch": null,
  "outcome": "FAILURE: no corrected configuration passed the pre-declared replicated train gate; validation remains closed",
  "validation_labels_opened": 0,
  "run_names": [
    "control_seed0",
    "color_seed0_retry1",
    "negative_seed0",
    "color_seed1"
  ]
}
```

Execution state: `{"state": "training_complete", "completed": ["control_seed0", "color_seed0_retry1", "negative_seed0", "color_seed1"], "validation": "pending only if pass; otherwise not permitted"}`.

## Label-use ledger
- Phase A, calibration, numerical adapter checks and gradient-training processes: no labels.
- Fixed frozen baseline and checkpoint readouts: train200/native training byte ranges and training-only random partner labels for diagnostic AUC. Each provenance JSON records exact row indices, byte offsets and SHA-256; no full mixed-label-array hash or validation pixels are read.
- Validation: zero new validation-label reads. It remains closed unless the protocol passes and one frozen prediction set is ready for final scoring.

## UNVERIFIED / limitations
- Corrected EAGLE beating or merely matching the frozen baseline is unverified until bounded runs and required seed1 replicas finish.
- The exact historical upstream Lightning optimizer/global_step units are unverified; its environment does not pin the Lightning version.
- Current input/output hashes verify local evidence, not the complete ancestry of the additional upstream download files.
- Training oracle scores are optimistic; seed spread is KMeans readout variability, not generalization uncertainty.
- The previous77.96 F1 reference is224-scale; native counterpart77.943 and EAGLE refinement settings differ. Any eventual final report must preserve this caveat.
- No external cohort or untouched test set is involved.

## Diagnostic tooling events
Phase A scheduler-only backward-in-no_grad error corrected and rerun. First baseline attempt missed AST mask lookup constants; second blocked reading a Drive PNG and was terminated before training. Final readout uses explicit train-only byte ranges from the existing native targets. Commands/errors and the waiting stack are retained; these were not new training configurations.

## Authorized interruption recovery

Color seed0 was interrupted after507 batches. Its original directory and checkpoints are preserved; retry1 starts from batch0 with the same sealed configuration. Control2000 is reused after checkpoint/readout hash verification. Decision gates exclude the interrupted partial run and use color_seed0_retry1. See RESTART_20261101.md and restart_seal.json. No automatic second retry.

## Final bounded-round decision

FAILURE: no configuration passed the fixed1000-batch criterion on both seeds. No final validation experiment was run; validation labels remained closed. This round does not establish that a corrected EAGLE beats the frozen baseline.
