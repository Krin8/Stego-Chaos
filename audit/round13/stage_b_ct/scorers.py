"""Two CT scorers with independent geometry and counting implementations."""
import numpy as np
from nibabel.orientations import io_orientation, ornt_transform, apply_orientation

CANONICAL_ORIENTATION = np.array([[2, 1], [1, -1], [0, -1]], dtype=float)


def counts_canonical(prediction, truth):
    """Implementation A, boolean counts on each canonical axial slice."""
    result = []
    for pred, target in zip(prediction, truth, strict=True):
        result.append([
            np.count_nonzero(pred & target),
            np.count_nonzero(pred & ~target),
            np.count_nonzero(~pred & target),
            np.count_nonzero(~pred & ~target),
        ])
    return np.asarray(result, dtype=np.int64)


def counts_native(prediction, labels_native, affine_ras, liver_id):
    """Implementation B, integer confusion histograms on native-axis slices."""
    source = io_orientation(np.asarray(affine_ras))
    transform = ornt_transform(CANONICAL_ORIENTATION, source)
    native_prediction = apply_orientation(prediction, transform)
    if native_prediction.shape != labels_native.shape:
        raise ValueError('Native prediction and label geometry differ')
    slice_axis = int(np.flatnonzero(source[:, 0] == 2)[0])
    result = []
    for index in range(labels_native.shape[slice_axis]):
        label_slice = np.take(labels_native, index, axis=slice_axis)
        pred_slice = np.take(native_prediction, index, axis=slice_axis)
        code = 2 * (label_slice == liver_id).astype(np.uint8) + pred_slice.astype(np.uint8)
        tn, fp, fn, tp = np.bincount(code.ravel(), minlength=4)
        result.append([tp, fp, fn, tn])
    if source[slice_axis, 1] < 0:
        result.reverse()
    return np.asarray(result, dtype=np.int64)


def metrics_a(counts):
    tp, fp, fn, _ = np.asarray(counts).sum(axis=0).tolist()
    union = tp + fp + fn
    dice_denominator = 2 * tp + fp + fn
    return dict(iou=tp / union if union else 1.0,
                dice=2 * tp / dice_denominator if dice_denominator else 1.0)


def metrics_b(counts):
    table = np.asarray(counts, dtype=np.int64)
    intersection = int(np.sum(table[:, 0]))
    prediction = intersection + int(np.sum(table[:, 1]))
    reference = intersection + int(np.sum(table[:, 2]))
    if prediction + reference == 0:
        return dict(iou=1.0, dice=1.0)
    return dict(iou=intersection / (prediction + reference - intersection),
                dice=2 * intersection / (prediction + reference))


def liver_range(counts):
    present = np.flatnonzero(np.asarray(counts)[:, 0] + np.asarray(counts)[:, 2])
    return None if not len(present) else (int(present[0]), int(present[-1]) + 1)


def summarize(values, resamples):
    values = np.asarray(values, dtype=float)
    means = values[resamples].mean(axis=1)
    return dict(n=len(values), mean=float(values.mean()),
                sd=float(values.std(ddof=1)) if len(values) > 1 else None,
                minimum=float(values.min()), maximum=float(values.max()),
                ci95=np.quantile(means, [.025, .975]).tolist())
