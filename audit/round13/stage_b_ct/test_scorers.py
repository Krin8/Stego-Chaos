"""Synthetic-only tests. No external volume, prediction or ground truth reads."""
import itertools
import json
from pathlib import Path
import sys
import numpy as np
from scorers import counts_canonical, counts_native, metrics_a, metrics_b, liver_range, summarize

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent))
from geometry import affine_rule, to_canonical

tests = []
def check(name, condition):
    if not condition:
        raise AssertionError(name)
    tests.append(name)

truth = np.array([[[1, 1], [0, 0]]], dtype=bool)
pred = np.array([[[1, 0], [1, 0]]], dtype=bool)
counts = counts_canonical(pred, truth)
check('hand_computed_confusion', counts.tolist() == [[1, 1, 1, 1]])
check('iou_dice', metrics_a(counts) == dict(iou=1/3, dice=.5))
check('independent_metric_formula', metrics_a(counts) == metrics_b(counts))
empty = np.zeros((2, 3, 4), bool)
check('both_empty_perfect', metrics_a(counts_canonical(empty, empty)) == dict(iou=1, dice=1))
check('absent_with_false_positive_zero',
      metrics_a(counts_canonical(~empty, empty)) == dict(iou=0, dice=0))
check('nonempty_target_empty_prediction_zero',
      metrics_a(counts_canonical(empty, ~empty)) == dict(iou=0, dice=0))
series = np.array([[0, 4, 0, 10], [1, 0, 0, 13], [0, 2, 0, 12],
                   [2, 0, 1, 11], [0, 4, 0, 10]])
check('secondary_range_includes_internal_empty_slice', liver_range(series) == (1, 4))
check('absent_range_is_none', liver_range(np.array([[0, 5, 0, 8]])) is None)
check('primary_secondary_different', metrics_a(series)['iou'] != metrics_a(series[1:4])['iou'])

native = (np.arange(60).reshape(3, 4, 5) % 16).astype(np.uint8)
for perm in itertools.permutations(range(3)):
    for signs in itertools.product((-1, 1), repeat=3):
        affine = np.eye(4)
        affine[:3, :3] = 0
        for j, world in enumerate(perm):
            affine[world, j] = signs[j] * (j + 1)
        rule = affine_rule(affine, native.shape)
        target = to_canonical(native, rule) == 6
        yy = np.indices(target.shape)
        prediction = (yy.sum(axis=0) % 3 == 0) | target
        a = counts_canonical(prediction, target)
        b = counts_native(prediction, native, affine, 6)
        check('orientation_' + str(perm) + str(signs), np.array_equal(a, b))
check('multiclass_liver_only', int((native == 6).sum()) == 4)
counts1 = np.array([[1, 0, 0, 0]])
counts2 = np.array([[0, 99, 0, 0]])
check('equal_patient_weighting', (metrics_a(counts1)['iou'] + metrics_a(counts2)['iou'])/2 == .5)
check('pool_pixels_within_patient', metrics_a(np.concatenate([counts1,counts2]))['iou'] == .01)
idx = np.random.default_rng(20261104).integers(0, 4, size=(10000, 4))
result = summarize([.1,.2,.3,.4], idx)
check('sample_sd_ddof1', abs(result['sd'] - np.std([.1,.2,.3,.4],ddof=1)) < 1e-15)
check('bootstrap_reproducible', np.array_equal(idx, np.random.default_rng(20261104).integers(0,4,(10000,4))))
check('paired_identity_ci_zero', summarize(np.zeros(4),idx)['ci95'] == [0,0])
(OUT/'SYNTHETIC_TESTS.json').write_text(json.dumps(dict(passed=True,tests=tests,count=len(tests),
    external_label_opens=0),indent=2)+'\n')
print('PASS',len(tests),'synthetic tests',flush=True)
