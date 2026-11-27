"""Score the already sealed train200 cue and group maps with the Gate 0 readout."""
import ast
import datetime
import hashlib
import json
import os
from pathlib import Path
import stat
import sys
from types import SimpleNamespace

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
MASK = ROOT / 'audit/improve/scoring_masks_native.npy'
ARMS = ('frozen_ref', 'direct', 'dense', 'sparse')
environment = SimpleNamespace(ALLOW_TRAIN_CONTAINER=False)
INPUTS = {}
sys.dont_write_bytecode = True
os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
                  HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')


def resident(path):
    if path.stat().st_flags & getattr(stat, 'SF_DATALESS', 0x40000000):
        raise OSError(f'Local file contents are unavailable: {path}')
    return path


def guard(event, args):
    if event == 'socket.connect':
        raise PermissionError('Offline scoring')
    if event != 'open' or isinstance(args[0], int):
        return
    path = Path(os.fsdecode(args[0])).resolve()
    mode, flags = args[1:]
    writing = (isinstance(mode, str) and any(c in mode for c in 'wax+')) or (
        isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC))
    if writing:
        if path.parent != OUT or path.name not in {
                'train_label_ledger.json', 'scores.json', 'patient_scores.json',
                'slice_scores.json'}:
            raise PermissionError(f'Score writes are restricted: {path}')
    elif path.is_relative_to(ROOT):
        rel = path.relative_to(ROOT)
        if ({'val', 'validation', 'external_data', 'round13', 'Ground', 'labels'} & set(rel.parts)
                or ('scoring_masks' in path.name and
                    (path != MASK or not environment.ALLOW_TRAIN_CONTAINER))):
            raise PermissionError(f'Closed input: {path}')
        if path.exists():
            resident(path)


sys.addaudithook(guard)
import numpy as np
import torch
import torch.nn.functional as F

torch.set_num_threads(1)


def sha(path):
    digest = hashlib.sha256()
    with resident(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def json_read(path):
    return json.loads(resident(path).read_text())


def write_result(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def definition(relative_path, name, namespace):
    """Run the original helper alone, excluding historical module-level experiments."""
    path = resident(ROOT / relative_path)
    tree = ast.parse(path.read_text())
    node, = (n for n in tree.body if getattr(n, 'name', None) == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), namespace)
    return namespace[name]


def load_sealed_maps(anchors):
    seal_path = resident(OUT / 'stage_a_seal.json')
    seal = json_read(seal_path)
    if seal['labels_opened'] != 0 or seal['anchors'] != anchors:
        raise ValueError('Pre-score label count or ordered train200 anchor mismatch')
    outputs = seal['outputs']
    if not {'cues.npz', 'groups.npz'} <= outputs.keys():
        raise ValueError('Both prediction archives must be sealed')
    for name, expected in outputs.items():
        path = (OUT / name).resolve()
        if not path.is_relative_to(OUT) or sha(path) != expected:
            raise ValueError(f'Stage A hash mismatch: {name}')
    archives = []
    for name in ('cues.npz', 'groups.npz'):
        with np.load(OUT / name, allow_pickle=False) as archive:
            if set(archive.files) != set(ARMS):
                raise ValueError(f'Expected four declared arms in {name}')
            maps = {arm: archive[arm] for arm in ARMS}
        for arm, grid in maps.items():
            if grid.shape != (200, 28, 28) or grid.dtype != np.uint8 or int(grid.max()) >= 8:
                raise ValueError(f'Invalid sealed map in {name}: {arm}')
        archives.append(maps)
    return *archives, sha(seal_path)


def main():
    anchors = json_read(ROOT / 'audit/eagle_diag/feature_plan.json')['anchors']
    cues, groups, seal_sha = load_sealed_maps(anchors)
    records = json_read(ROOT / 'audit/naming/image_records.json')
    metadata = json_read(ROOT / 'audit/improve/metadata.json')['records']
    if len(set(anchors)) != 200 or len(anchors) != 200:
        raise ValueError('Expected exactly 200 distinct anchors')
    for index in anchors:
        if not (0 <= index < 1869 and records[index]['split'] == 'train'
                and '/train/labels/' in metadata[index]['mask']
                and records[index]['sample_id'] == metadata[index]['sample_id']):
            raise ValueError(f'Train record mismatch at {index}')
    namespace = dict(np=np, torch=torch, F=F, hashlib=hashlib, ROOT=ROOT,
                     INPUTS=INPUTS, audit_environment=environment)
    targets_class = definition('audit/eagle_fix/readout.py', 'TrainTargets', namespace)
    inverse = definition('src2/preprocessing.py', 'inverse_grid', namespace)
    refscore = definition('audit/scratch/forensics/common.py', 'scores', dict(np=np))
    definition('src2/metrics.py', 'scores', namespace)
    definition('src2/metrics.py', 'aggregate', namespace)
    group_readout = definition('audit/eagle_diag/train_representations.py', 'score_grids', namespace)
    resident(MASK)
    targets = targets_class(records, metadata)
    # The only label read loop. Preload precisely these 200 authorized row ranges,
    # close the file, then give both readouts only the in-memory rows.
    try:
        labels = {i: targets[i] for i in anchors}
    finally:
        targets.stream.close()
        write_result('train_label_ledger.json', dict(
            seal_sha256_before_label_open=seal_sha,
            utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            validation_label_rows_opened=0, distinct_train_rows_opened=len(targets.identity['rows']),
            source=str(MASK.relative_to(ROOT)), **targets.identity))
    namespace.update(ids=anchors, records=records, target=labels, refscore=refscore)
    patients, slices, summary = {}, {}, {}
    for arm in ARMS:
        cross = group_readout(groups[arm])
        optimal = cross['per_patient']['optimal']
        cross_patients = optimal['patients']
        best_iou = {patient: [] for patient in cross_patients}
        slices[arm] = []
        for j, i in enumerate(anchors):
            raw = inverse(cues[arm][j], records[i], mode='nearest', outside=8).astype(np.int64)
            counts = np.bincount(raw.ravel() * 2 + labels[i].ravel(), minlength=18).reshape(9, 2)
            best = max((refscore(counts, [c]) for c in range(8)), key=lambda c: c['iou'])
            patient = records[i]['patient']
            best_iou[patient].append(best['iou'])
            slices[arm].append(dict(index=i, patient=patient, best_region=best['clusters'][0],
                                    best_region_iou=best['iou'], subset=optimal['slices'][j]))
        patients[arm] = {p: dict(n_slices=len(ious), best_region_iou=float(np.mean(ious)),
                                 subset_pooled=cross_patients[p]['pooled'])
                         for p, ious in best_iou.items()}
        summary[arm] = dict(
            best_region_iou=float(np.mean([p['best_region_iou'] for p in patients[arm].values()])),
            subset_iou=optimal['patient_summary']['pooled']['liver_iou']['mean'],
            subset=cross['optimal']['clusters'], global_fit_iou=cross['optimal']['iou'])
    ref = summary['frozen_ref']
    if (abs(ref['best_region_iou'] - .5849013018430342) > 1e-10
            or abs(ref['subset_iou'] - .6841985342070791) > 1e-10):
        raise ValueError(f'Frozen control reproduction failed: {ref}')
    sparse = summary['sparse']
    deltas = {name: 100 * (sparse['best_region_iou'] - summary[name]['best_region_iou'])
              for name in ('direct', 'dense')}
    deltas['subset_vs_frozen_ref'] = 100 * (sparse['subset_iou'] - ref['subset_iou'])
    passed = deltas['direct'] >= 5 and deltas['dense'] >= 5 and deltas['subset_vs_frozen_ref'] >= -1
    write_result('patient_scores.json', patients)
    write_result('slice_scores.json', slices)
    write_result('scores.json', dict(stage_a_seal_sha256=seal_sha, score_units='fractions',
                                     n_slices=len(anchors), n_patients=len(best_iou),
                                     validation_label_rows_opened=0, frozen_control_reproduced=True,
                                     arms=summary, sparse_deltas_in_percentage_points=deltas,
                                     sparse_passed=passed))
    print(json.dumps(summary), 'sparse_passed', passed, flush=True)


if __name__ == '__main__':
    main()
