"""Evaluate the unchanged optimized P1 fit on all CT records; seal before scoring."""
import argparse
import csv
import datetime as dt
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                  OMP_NUM_THREADS='2', CUDA_VISIBLE_DEVICES='',
                  PYTHONDONTWRITEBYTECODE='1')
import numpy as np
import torch
from src2.utils import (load_config, setup, resolve_path, new_output,
                        write_json, sha256, contract, labels_closed)
from src2.data import FeatureStore
from src2.modules import load_head
from src2.clustering import load_fit, embed, fields
from src2.preprocessing import load_image, inverse_grid, resize224
from src2.postprocessing import refine
from src2.metrics import counts, scores, aggregate


def timestamp():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def log(message):
    print(timestamp(), message, flush=True)


def source_hashes():
    names = ['utils.py', 'data.py', 'modules.py', 'clustering.py',
             'preprocessing.py', 'postprocessing.py', 'metrics.py',
             'eval_segmentation.py']
    paths = [ROOT/'src2'/name for name in names]
    paths += [ROOT/'src2/configs/pipeline.yaml', Path(__file__),
              Path(__file__).with_name('DECLARED.md')]
    return {str(p.relative_to(ROOT)): sha256(p) for p in paths}


LABEL_OPENS = []
STAGE = 'startup'


def record_label_opens(event, args):
    if event != 'open' or isinstance(args[0], int):
        return
    name = os.fsdecode(args[0]).replace('\\', '/')
    if any(part in name for part in ('/Ground/', '/labels/', '/masks/', 'scoring_masks')):
        LABEL_OPENS.append(dict(stage=STAGE, time_utc=timestamp(), path=name))
        if STAGE != 'B':
            raise PermissionError('Label open outside Stage B: ' + name)


sys.addaudithook(record_label_opens)


def stage_a(cfg, out, fit_dir):
    global STAGE
    STAGE = 'A'
    started = time.monotonic()
    log('Stage A: images/features only; validating inputs')
    hashes = source_hashes()
    with labels_closed():
        store = FeatureStore(cfg)
        if len(store.records) != 2341:
            raise ValueError('Unexpected CT population')
        train, val = store.indices('train'), store.indices('val')
        if (len(train), len(val)) != (1869, 472):
            raise ValueError('Unexpected split sizes')
        model, checkpoint_sha = load_head(cfg)
        centers, fitted = load_fit(fit_dir, cfg, checkpoint_sha)
        if fitted['ordered_sample_ids_sha256'] != store.order_sha256:
            raise ValueError('Ordered sample identity differs from saved fit')
        log('Checking existing feature-cache SHA-256; cloud retrieval may take time')
        features_sha = sha256(store.path)
        if fitted['feature_cache_sha256'] != features_sha:
            raise ValueError('Feature cache differs from saved fit')
        if fitted['naming']['selected_cluster'] != 2 or fitted['train_samples'] != 1869:
            raise ValueError('Expected the recorded P1 train16 C2 fit')
        expected_patients = sorted({store.records[i]['patient'] for i in train}, key=int)
        if fitted['train_patients'] != expected_patients:
            raise ValueError('Saved fit training patients differ')
        write_json(out/'resolved_config.json', cfg)
        total = len(store.records)
        raw = np.lib.format.open_memmap(out/'raw_clusters.npy', mode='w+',
                                       dtype=np.uint8, shape=(total, 28, 28))
        hard = np.lib.format.open_memmap(out/'N2_hard.npy', mode='w+',
                                        dtype=np.uint8, shape=(total, 512, 512))
        final = np.lib.format.open_memmap(out/'N2_refined.npy', mode='w+',
                                         dtype=np.uint8, shape=(total, 512, 512))
        selected = fitted['naming']['selected_cluster']
        batch_size = cfg['inference']['batch_size']
        log('Computing unchanged optimized codes and predictions for 2,341 slices')
        for start in range(0, total, batch_size):
            ids = list(range(start, min(start+batch_size, total)))
            z = embed(model, store.batch(ids))
            for offset, i in enumerate(ids):
                record = store.records[i]
                image = load_image(resolve_path(cfg, record['image']), cfg)
                assignment, field = fields(z[offset], centers, fitted['temperature'], selected)
                raw[i] = assignment
                native = inverse_grid(assignment, record, mode='nearest', outside=8)
                hard[i] = native == selected
                final[i] = refine(field, image, record, cfg)
            if start == 0 or (start//batch_size+1) % 5 == 0 or ids[-1] == total-1:
                log(f'Predicted {ids[-1]+1}/{total}; elapsed {time.monotonic()-started:.1f}s')
        for array in (raw, hard, final):
            array.flush()
        if LABEL_OPENS:
            raise RuntimeError('Unexpected Stage A label access')
        outputs = {name: sha256(out/name) for name in
                   ('raw_clusters.npy', 'N2_hard.npy', 'N2_refined.npy')}
        if hashes != source_hashes():
            raise RuntimeError('Source changed during Stage A')
        manifest = dict(schema_version=1, sealed_at_utc=timestamp(), labels_read=False,
            scope='all20; train16 fit preserved', records=store.records,
            contract=contract(cfg), selected_cluster=selected,
            fit_path=str(fit_dir), fit_sha256=sha256(fit_dir/'fit.json'),
            centers_sha256=sha256(fit_dir/'centers.npy'), checkpoint_sha256=checkpoint_sha,
            feature_cache_sha256=features_sha, ordered_sample_ids_sha256=store.order_sha256,
            temperature=fitted['temperature'], sources=hashes, outputs=outputs,
            python=sys.version, torch=torch.__version__, numpy=np.__version__,
            git_commit=subprocess.check_output(['git','rev-parse','HEAD'], cwd=ROOT, text=True).strip(),
            elapsed_seconds=time.monotonic()-started)
        write_json(out/'prediction_manifest.json', manifest)
        write_json(out/'stage_a_label_ledger.json', dict(stage='A', labels_opened=[],
            prediction_manifest_sha256=sha256(out/'prediction_manifest.json'),
            finished_at_utc=timestamp()))
    log('Stage A sealed; no label files opened')
    return manifest


def verify_prior_validation(results, records):
    path = ROOT/'audit/p1_hungarian/n2_baseline/metrics.json'
    baseline = json.loads(path.read_text())
    differences = []
    for kind in ('hard','refined'):
        for scale in ('512','224'):
            current = results['val4'][kind][scale]
            prior = baseline['results'][kind][scale]
            old = {row['sample_id']: row for row in prior['slices']}
            if len(old) != 472 or len(current['slices']) != 472:
                raise ValueError('Unexpected validation-parity population')
            for row in current['slices']:
                ref = old[row['sample_id']]
                for metric in ('tp','fp','fn','tn','liver_iou','liver_dice'):
                    diff = abs(row[metric]-ref[metric])
                    differences.append(diff)
                    if diff > 1e-12:
                        raise ValueError(f'Validation parity failed: {kind}/{scale}/{row["sample_id"]}/{metric}')
    return dict(baseline=str(path), baseline_sha256=sha256(path),
                tolerance=1e-12, max_per_slice_count_or_metric_difference=max(differences),
                checks=len(differences), passed=True,
                scope='per-slice confusion counts and IoU/Dice; not bytewise mask comparison')


def stage_b(cfg, out, manifest):
    global STAGE
    STAGE = 'B'
    log('Stage B: verify prediction seal, then open labels for scoring only')
    if manifest['sources'] != source_hashes():
        raise ValueError('Source differs from Stage A')
    for name, expected in manifest['outputs'].items():
        if sha256(out/name) != expected:
            raise ValueError('Prediction seal mismatch: ' + name)
    mask_path = resolve_path(cfg, cfg['paths']['scoring_masks'])
    labels = np.load(mask_path, mmap_mode='r', allow_pickle=False)
    records = manifest['records']
    if labels.shape != (len(records),512,512):
        raise ValueError('Scoring-mask shape differs from declared population')
    results = {scope: {kind: {} for kind in ('hard','refined')}
               for scope in ('train16','val4','all20')}
    for kind, filename in [('hard','N2_hard.npy'),('refined','N2_refined.npy')]:
        masks = np.load(out/filename, mmap_mode='r', allow_pickle=False)
        for scale in (512,224):
            rows = []
            for i, record in enumerate(records):
                pred, target = masks[i], labels[i] == 1
                if scale == 224:
                    pred, target = resize224(pred), resize224(target)
                rows.append(dict(index=i, sample_id=record['sample_id'],
                    patient=record['patient'], split=record['split'],
                    **scores(counts(pred,target))))
            for scope, split in [('train16','train'),('val4','val'),('all20',None)]:
                subset = rows if split is None else [r for r in rows if r['split']==split]
                results[scope][kind][str(scale)] = aggregate(subset)
            log(f'Scored {kind} at {scale}: {len(rows)} slices')
    parity = verify_prior_validation(results, records)
    write_json(out/'verification.json', parity)
    write_json(out/'metrics.json', dict(units='fractions', selected_cluster=2,
        label_use='scoring only after all20 prediction seal; no mapping changes',
        interpretation='all20 includes training/fitting patients; not an independent test',
        prediction_manifest_sha256=sha256(out/'prediction_manifest.json'), results=results))
    write_json(out/'stage_b_label_ledger.json', dict(stage='B', label_opens=LABEL_OPENS,
        purpose='scoring only; no fitting, naming or parameter selection',
        masks_sha256=sha256(mask_path), patients=sorted({r['patient'] for r in records}, key=int),
        slices=len(records), completed_at_utc=timestamp()))
    patient_rows, slice_rows = [], []
    for kind in ('hard','refined'):
        for scale in ('512','224'):
            all_result = results['all20'][kind][scale]
            patient_split = {r['patient']:r['split'] for r in records}
            for patient, value in all_result['patients'].items():
                patient_rows.append(dict(patient=patient, split=patient_split[patient],
                    slices=value['slices'], kind=kind, scale=scale,
                    **value['pooled'], mean_slice_iou=value['mean_slice']['liver_iou'],
                    mean_slice_dice=value['mean_slice']['liver_dice']))
            slice_rows += [dict(kind=kind, scale=scale, **r) for r in all_result['slices']]
    for filename, rows in [('per_patient.csv',patient_rows),('per_slice.csv',slice_rows)]:
        with (out/filename).open('x', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)
    report = ['# Optimized P1 seed 0: all-20 CT evaluation', '',
        'The existing train-16 checkpoint, K=8 centres, C2 N2 selection and refinement are unchanged. No training/refitting or label-based naming. Labels were opened only after sealing all predictions.', '',
        '**All20 contains training/fitting patients. These are descriptive development results, not an independent test.** Validation patients also informed historical choices.', '',
        '## Patient-pooled scores, equally averaged across patients', '',
        '| Scope | Patients / slices | Prediction | Scoring | IoU mean ± sample SD % | Dice mean ± sample SD % | Global IoU / Dice % |',
        '|---|---|---|---|---|---|---|']
    for scope in ('all20','train16','val4'):
        for kind in ('refined','hard'):
            for scale in ('512','224'):
                value = results[scope][kind][scale]
                s = value['patient_summary']['pooled']; g = value['globally_pooled']
                report.append(f'| {scope} | {len(value["patients"])} / {len(value["slices"])} | {kind} | {scale} | '
                    f'{100*s["liver_iou"]["mean"]:.4f} ± {100*s["liver_iou"]["std"]:.4f} | '
                    f'{100*s["liver_dice"]["mean"]:.4f} ± {100*s["liver_dice"]["std"]:.4f} | '
                    f'{100*g["liver_iou"]:.4f} / {100*g["liver_dice"]:.4f} |')
    report += ['', '## Per-patient native scores', '',
        '| Patient | Original split | Slices | Hard IoU / Dice % | Refined IoU / Dice % | Refined mean-slice IoU / Dice % |',
        '|---|---|---|---|---|---|']
    for patient in sorted(results['all20']['refined']['512']['patients'], key=int):
        a = results['all20']['hard']['512']['patients'][patient]
        b = results['all20']['refined']['512']['patients'][patient]
        sp = next(r['split'] for r in records if r['patient']==patient)
        report.append(f'| {patient} | {sp} | {b["slices"]} | '
            f'{100*a["pooled"]["liver_iou"]:.4f} / {100*a["pooled"]["liver_dice"]:.4f} | '
            f'{100*b["pooled"]["liver_iou"]:.4f} / {100*b["pooled"]["liver_dice"]:.4f} | '
            f'{100*b["mean_slice"]["liver_iou"]:.4f} / {100*b["mean_slice"]["liver_dice"]:.4f} |')
    report += ['', '## Verification and artifacts', '',
        f'- Validation parity: PASS; {parity["checks"]} checks; max difference {parity["max_per_slice_count_or_metric_difference"]}.',
        '- Prediction seal and source digests verified before scoring. No Stage A label opens.',
        '- Full per-patient and per-slice results at both scales and for both paths are in metrics.json and the two CSVs.',
        '- Actual prediction arrays: raw_clusters.npy, N2_hard.npy, N2_refined.npy.',
        '- Native geometry and original sample ordering are recorded in prediction_manifest.json.',
        '- Producing script: ../evaluate.py; fixed protocol: ../DECLARED.md.',
        '- UNVERIFIED: untouched/external generalization, slice-absent-liver performance, and causal superiority over a different pipeline.']
    (out/'RESULTS.md').write_text('\n'.join(report)+'\n')
    hashes = {p.name:sha256(p) for p in out.iterdir() if p.is_file()}
    write_json(out/'final_manifest.json', dict(completed_at_utc=timestamp(), outputs=hashes,
        prediction_seal_sha256=sha256(out/'prediction_manifest.json'), validation_parity_passed=True))
    log('Complete: ' + str(out/'RESULTS.md'))
    for scope in ('all20','train16','val4'):
        value = results[scope]['refined']['512']['patient_summary']['pooled']
        log(scope + ' refined native patient mean: ' + json.dumps(value))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = new_output(args.output)
    cfg = load_config(ROOT/'src2/configs/pipeline.yaml')
    setup(cfg)
    manifest = stage_a(cfg, out, ROOT/'audit/p1_hungarian/p1_fit')
    stage_b(cfg, out, manifest)


if __name__ == '__main__':
    main()
