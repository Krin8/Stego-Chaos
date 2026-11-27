"""Incremental report from saved train-only readouts; no label array access."""
from common import *

def write_report():
    def optional(name):
        p=OUT/name
        return json.loads(p.read_text()) if p.exists() else None
    spread=optional('baseline_spread.json');decision=optional('decision.json');status=optional('suite_status.json')
    text=['# EAGLE bounded repair report','',
        '## Verdict',
        'Fidelity audit: the nearly constant color RBF and negative-shift factor3.5 are inherited upstream behavior. The image-kNN substitution is an adaptation; its positive loss still pairs each partner with its own augmentation. Whether bounded corrections improve CT remains unverified until the runs and replication gate finish.',
        '', 'Existing pipeline/source is unchanged. No validation scoring has been performed in this round. Train200 oracle mapping and AUC use training labels and are optimistic diagnostics.',
        '', '## Phase A evidence',
        'Full ranked fidelity table: [DEVIATIONS.md](DEVIATIONS.md). Measurements: phase_a_measurements.json; source/input hashes: phase_a_provenance.json. Control/helper parity and backward checks: adapter_verification.json. Calibration: color sigma0.2166289985179901; fixed negative shift0.8011875748634338. The latter attracts10% of the declared random pairs, versus0% with the prior final-head dynamic shifts1.8734–2.1446.',
        '', '## Fixed gates and baseline spread',
        'Protocol: [PROTOCOL.md](PROTOCOL.md). Pass is evaluated at batch1000 only, separately for seeds0 and1; both need IoU≥68.4+baseline seedSD and random-cross-image AUC≥.95. No validation result is used for choosing an arm, checkpoint or seed.']
    if spread:
        text += ['',f'Frozen train200 K8 oracle patient-mean IoUs, seeds0/1/2: '+', '.join(f'{v:.6f}%' for v in spread['iou_percent'])+'.',
                 f'Baseline sample SD: {spread["seed_sample_sd_pp"]:.6f} IoU points; pass threshold: {spread["proposed_pass_threshold_iou_percent"]:.6f}%.',
                 'Producer: baseline_spread.py; training labels only for subset mapping and scoring. Seed0 reproduces the earlier68.4199% value.']
    text += ['','## Snapshot results','',
        '| Arm | Seed | Batch | Train200 oracle patient IoU % | Random AUC | Intra AUC | Code std | Cross-image cosine | K8 active≥1% |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    rows=[]
    for arm in ['control','color','negative','combined']:
        for seed in [0,1]:
            for batch in [250,500,750,1000,1500,2000]:
                path=OUT/f'{arm}_seed{seed}/batch{batch:04d}_readout.json'
                if not path.exists():continue
                r=json.loads(path.read_text());m=r['code_metrics'];iou=100*r['per_patient']['optimal']['patient_summary']['pooled']['liver_iou']['mean']
                rows.append(dict(arm=arm,seed=seed,batch=batch,iou=iou,random_auc=m['random'],intra_auc=m['intra'],std=m['code_std'],cosine=m['cross_image_cosine'],active=r['active_clusters_ge_1pct'],file=str(path.relative_to(ROOT))))
                text.append(f'|{arm}|{seed}|{batch}|{iou:.4f}|{m["random"]:.6f}|{m["intra"]:.6f}|{m["code_std"]:.6f}|{m["cross_image_cosine"]:.6f}|{r["active_clusters_ge_1pct"]}|')
    if not rows:text.append('| Pending | — | — | — | — | — | — | — | — |')
    text += ['','Each row is produced by snapshot_readout.py and its named run/batch JSON. Those files include complete per-patient scores, confusion matrices, mappings and usage fractions. No row is a validation score.',
        '', '## Decision and hypotheses']
    if decision:text.append('```json\n'+json.dumps(decision,indent=2)+'\n```')
    else:text.append('PENDING: color-scale and negative-shift causal hypotheses are not yet tested to the fixed batch1000 replication criterion. No corrected-EAGLE success claim is supported.')
    if status:text+=['','Execution state: `'+json.dumps(status)+'`.']
    text += ['','## Label-use ledger',
        '- Phase A, calibration, numerical adapter checks and gradient-training processes: no labels.',
        '- Fixed frozen baseline and checkpoint readouts: train200/native training byte ranges and training-only random partner labels for diagnostic AUC. Each provenance JSON records exact row indices, byte offsets and SHA-256; no full mixed-label-array hash or validation pixels are read.',
        '- Validation: zero new validation-label reads. It remains closed unless the protocol passes and one frozen prediction set is ready for final scoring.',
        '', '## UNVERIFIED / limitations',
        '- Corrected EAGLE beating or merely matching the frozen baseline is unverified until bounded runs and required seed1 replicas finish.',
        '- The exact historical upstream Lightning optimizer/global_step units are unverified; its environment does not pin the Lightning version.',
        '- Current input/output hashes verify local evidence, not the complete ancestry of the additional upstream download files.',
        '- Training oracle scores are optimistic; seed spread is KMeans readout variability, not generalization uncertainty.',
        '- The previous77.96 F1 reference is224-scale; native counterpart77.943 and EAGLE refinement settings differ. Any eventual final report must preserve this caveat.',
        '- No external cohort or untouched test set is involved.',
        '', '## Diagnostic tooling events',
        'Phase A scheduler-only backward-in-no_grad error corrected and rerun. First baseline attempt missed AST mask lookup constants; second blocked reading a Drive PNG and was terminated before training. Final readout uses explicit train-only byte ranges from the existing native targets. Commands/errors and the waiting stack are retained; these were not new training configurations.',
        '']
    (OUT/'REPORT.md').write_text('\n'.join(text));dump('snapshot_table.json',rows)

if __name__=='__main__':write_report()
