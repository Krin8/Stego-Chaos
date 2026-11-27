"""Image-only diagnosis and sampled parity for Round 24 N-dense scoring."""
from __future__ import annotations
import hashlib, json, time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
import sys
sys.path.insert(0, str(ROOT))
from audit.round24 import train as base
from audit.round24 import cluster_map_readout as maps

AUD = ROOT / "audit/round24"
SCR = Path.home() / "stego_scratch/round24"
CASE, FOLD, ARM, SNAP, K = "amos_0206", 0, "W", 0, 32
R0, R1 = 8, 12
SEED, N_RANDOM = 20261119, 64
EXPECTED = {
    "DECLARED.md": "c3f66e864851f86cfba16de48fbedd9d2ae206e16c789affcc5b574736032037",
    "DECLARED_AMENDMENT_1.md": "c7ea01882e7f92d73a137d61014c65b68b3b04632940b110d080251c875d1e3b",
    "DECLARED_AMENDMENT_2.md": "dadd9420958f8b2a23560ed75fc993289bb0a3548dd003afc8fcc2dfc7c575f7",
}

def sha(p: Path) -> str:
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(4 << 20), b""):
            h.update(b)
    return h.hexdigest()

for name, expected in EXPECTED.items():
    actual = sha(AUD / name)
    if actual != expected:
        raise RuntimeError(f"declaration hash mismatch: {name}: {actual}")

torch.set_num_threads(2)
device = "mps" if torch.backends.mps.is_available() else "cpu"
if device == "mps":
    # Current and sealed MPS operation is float32; retain the model path's device.
    torch.set_grad_enabled(False)
else:
    torch.set_grad_enabled(False)

def token_codes(arm: str, case: str, rows: np.ndarray, dev: str = device) -> np.ndarray:
    root = base.B if arm == "W" else base.R
    feat_path = root / f"{case}.npy"
    x = np.load(feat_path, mmap_mode="r", allow_pickle=False)
    t_np = np.asarray(x[rows], dtype=np.float32).reshape(len(rows), 28, 28, 768).transpose(0, 3, 1, 2).copy()
    with torch.inference_mode():
        t = torch.from_numpy(t_np).to(dev)
        z = F.normalize(t, dim=1).detach().cpu().numpy()
    return z.transpose(0, 2, 3, 1).reshape(-1, 768).astype(np.float32, copy=False)

center_path = SCR / f"candidate_fits/fold_{FOLD}/{ARM}/batch{SNAP:04d}/K{K}_centers.npy"
map_path = SCR / f"candidate_cluster_maps/fold_{FOLD}/{ARM}/{CASE}/batch{SNAP:04d}_K{K}.npy"
centers = np.load(center_path, allow_pickle=False)
saved_all = np.load(map_path, mmap_mode="r", allow_pickle=False)
codes = token_codes(ARM, CASE, np.arange(R0, R1))

# Recreate the prior soft path's separate distance computation, then compare
# it with the imported hard assignment and the sealed IDs.
xx = np.sum(codes * codes, axis=1, keepdims=True)
cc = np.sum(centers * centers, axis=1)[None, :]
soft_d = np.maximum(0.0, xx + cc - 2.0 * (codes @ centers.T))
soft_ids = np.argmin(soft_d, axis=1).astype(np.uint8)
hard_ids, imported_dist = maps.kmeans_assign(codes, centers, return_distances=True)
if not np.array_equal(np.argmin(imported_dist, axis=1).astype(np.uint8), hard_ids):
    raise RuntimeError("imported distance-return parity failure on diagnosis map")
sealed_ids = np.asarray(saved_all[R0:R1]).reshape(-1)
mismatch = np.flatnonzero(soft_ids != sealed_ids)
details = []
for ix in mismatch:
    a, b = int(soft_ids[ix]), int(sealed_ids[ix])
    v = codes[ix].astype(np.float64)
    d_a = float(np.sum((v - centers[a].astype(np.float64)) ** 2))
    d_b = float(np.sum((v - centers[b].astype(np.float64)) ** 2))
    lo, hi = sorted((d_a, d_b))
    details.append({"row": R0 + int(ix) // 784, "patch_flat": int(ix) % 784,
                    "patch_yx": [int(ix % 784 // 28), int(ix % 28)],
                    "soft_cluster": a, "sealed_cluster": b,
                    "soft_cluster_sqdist_f64": d_a,
                    "sealed_cluster_sqdist_f64": d_b,
                    "relative_gap": (hi - lo) / max(abs(lo), np.finfo(np.float64).tiny)})

# Report the closest float64 top-two pair even if the stale failure is not
# reproducible; this indicates whether the designated chunk contains a
# numerically fragile decision.
closest = None
c64 = centers.astype(np.float64)
for start in range(0, len(codes), 64):
    block = codes[start:start + 64].astype(np.float64)
    d64 = np.sum((block[:, None, :] - c64[None, :, :]) ** 2, axis=2)
    order = np.argsort(d64, axis=1, kind="stable")[:, :2]
    for j, pair in enumerate(order):
        d0, d1 = float(d64[j, pair[0]]), float(d64[j, pair[1]])
        gap = (d1 - d0) / max(abs(d0), np.finfo(np.float64).tiny)
        if closest is None or gap < closest["relative_gap"]:
            ix = start + j
            closest = {"row": R0 + int(ix) // 784, "patch_flat": int(ix) % 784,
                       "patch_yx": [int(ix % 784 // 28), int(ix % 28)],
                       "nearest_cluster": int(pair[0]), "runner_up_cluster": int(pair[1]),
                       "nearest_sqdist_f64": d0, "runner_up_sqdist_f64": d1,
                       "relative_gap": gap}

# Compare normalization batch shapes at the same spatial rows to expose a
# potential batching/device numerical difference.
batch_shape_checks = {}
for row_lo, row_hi in [(8, 12), (8, 16), (0, 16), (0, 101)]:
    # Restrict the last case to available rows; use same feature and current device.
    meta, xcase = base.load_case(ARM, CASE)
    row_hi = min(row_hi, len(xcase))
    if row_hi <= row_lo:
        continue
    c = token_codes(ARM, CASE, np.arange(row_lo, row_hi))
    d = maps.kmeans_assign(c, centers)
    expected_ids = np.asarray(saved_all[row_lo:row_hi]).reshape(-1)
    batch_shape_checks[f"{row_lo}:{row_hi}"] = {
        "mismatch_count": int(np.count_nonzero(d != expected_ids)),
        "n_patches": int(len(d)),
    }

# Deterministic sample of distinct fold/arm/case K=32 batch-0 maps. Compare
# the soft runner's historical batch-of-4 normalization with the cluster-map
# runner's sealed batch-of-8 normalization.
records = [(f, a, case) for f in range(5) for a in ("W", "R") for case in sorted(base.DEV)]
rng = np.random.default_rng(SEED)
chosen = rng.choice(len(records), size=N_RANDOM, replace=False)
sample_rows = []
for j in chosen:
    f, arm, case = records[int(j)]
    feat_root = base.B if arm == "W" else base.R
    feat = np.load(feat_root / f"{case}.npy", mmap_mode="r", allow_pickle=False)
    n = int(feat.shape[0])
    cp = SCR / f"candidate_fits/fold_{f}/{arm}/batch0000/K32_centers.npy"
    mp = SCR / f"candidate_cluster_maps/fold_{f}/{arm}/{case}/batch0000_K32.npy"
    cen = np.load(cp, allow_pickle=False)
    saved = np.load(mp, mmap_mode="r", allow_pickle=False)
    soft4_mismatches = hard8_mismatches = patch_count = 0
    max_abs_code_delta = 0.0
    mismatch_details = []
    for row0 in range(0, n, 8):
        rows8 = np.arange(row0, min(n, row0 + 8))
        code8 = token_codes(arm, case, rows8)
        hard8, d8 = maps.kmeans_assign(code8, cen, return_distances=True)
        if not np.array_equal(np.argmin(d8, axis=1).astype(np.uint8), hard8):
            raise RuntimeError("imported distance-return parity failure on sampled hard batch")
        target8 = np.asarray(saved[row0:row0 + len(rows8)]).reshape(-1)
        hard8_mismatches += int(np.count_nonzero(hard8 != target8))
        patch_count += int(len(hard8))
        # Recreate the old soft batch size (4) on each half of the hard batch.
        for offset in (0, 4):
            lo = row0 + offset
            if lo >= n:
                continue
            rows4 = np.arange(lo, min(n, lo + 4))
            code4 = token_codes(arm, case, rows4)
            max_abs_code_delta = max(max_abs_code_delta,
                                     float(np.max(np.abs(code4 - code8[offset * 784:(offset + len(rows4)) * 784]))))
            got4, d4 = maps.kmeans_assign(code4, cen, return_distances=True)
            if not np.array_equal(np.argmin(d4, axis=1).astype(np.uint8), got4):
                raise RuntimeError("imported distance-return parity failure on sampled soft batch")
            target4 = np.asarray(saved[lo:lo + len(rows4)]).reshape(-1)
            bad = np.flatnonzero(got4 != target4)
            soft4_mismatches += int(len(bad))
            for ix in bad:
                aa, bb = int(got4[ix]), int(target4[ix])
                v64 = code4[ix].astype(np.float64)
                da = float(np.sum((v64 - cen[aa].astype(np.float64)) ** 2))
                db = float(np.sum((v64 - cen[bb].astype(np.float64)) ** 2))
                mn, mx = sorted((da, db))
                mismatch_details.append({"row": lo + int(ix) // 784,
                    "patch_flat": int(ix) % 784, "soft_cluster": aa,
                    "sealed_cluster": bb, "soft_sqdist_f64": da,
                    "sealed_sqdist_f64": db,
                    "relative_gap": (mx - mn) / max(abs(mn), np.finfo(np.float64).tiny)})
    sample_rows.append({"fold": f, "arm": arm, "case": case,
                        "soft_batch4_mismatch_count": soft4_mismatches,
                        "hard_batch8_mismatch_count": hard8_mismatches,
                        "max_abs_code_delta_batch4_vs_batch8": max_abs_code_delta,
                        "batch4_mismatch_details": mismatch_details,
                        "patch_count": patch_count,
                        "feature_sha256": sha(feat_root / f"{case}.npy"),
                        "centers_sha256": sha(cp), "map_sha256": sha(mp)})

out = {
    "schema": "Round24 amendment-2 image-only parity diagnosis",
    "case": CASE, "fold": FOLD, "arm": ARM, "snapshot": SNAP, "K": K,
    "rows": [R0, R1], "device": device, "torch_dtype": "float32",
    "numpy_code_dtype": str(codes.dtype), "centers_dtype": str(centers.dtype),
    "assignment_function": "audit.round24.cluster_map_readout.kmeans_assign",
    "assignment_arithmetic": "xx=sum(x*x,axis=1,keepdims=True); cc=sum(c*c,axis=1)[None,:]; d=maximum(0.0,xx+cc-2.0*(x@c.T)); argmin(axis=1)",
    "tie_rule": "numpy.argmin returns first minimum index",
    "soft_path_mismatch_count": int(len(mismatch)),
    "soft_path_mismatch_details": details,
    "closest_float64_near_tie_in_failure_chunk": closest,
    "helper_vs_sealed_mismatch_count": int(np.count_nonzero(hard_ids != sealed_ids)),
    "batch_shape_checks": batch_shape_checks,
    "random_seed": SEED, "random_sample_count": len(sample_rows),
    "random_sample_match_count": sum(r["hard_batch8_mismatch_count"] == 0 for r in sample_rows),
    "random_sample_soft_batch4_mismatches": sum(r["soft_batch4_mismatch_count"] for r in sample_rows),
    "random_sample_hard_batch8_mismatches": sum(r["hard_batch8_mismatch_count"] for r in sample_rows),
    "random_samples": sample_rows,
    "feature_sha256": sha((base.B if ARM == "W" else base.R) / f"{CASE}.npy"),
    "centers_sha256": sha(center_path), "cluster_map_sha256": sha(map_path),
    "declaration_hashes": {k: sha(AUD / k) for k in EXPECTED},
    "labels_opened": 0, "test_features_opened": 0, "mri_opened": 0,
}
out_path = AUD / "NDENSE_PARITY_AMENDMENT_2_DIAGNOSIS_BATCH_COMPARE.json"
out_path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
print(json.dumps({k: v for k, v in out.items() if k != "random_samples"}, indent=2))
print("diagnosis_sha256", sha(out_path))
