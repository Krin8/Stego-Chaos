"""Exhaustively audit all sealed Round 24 cluster-ID maps on CPU.

No labels are accessed. Per-case receipts make the audit resumable. The final
exception table is assembled from those receipts, avoiding duplicate rows if
the process is restarted.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from audit.round24 import train as base
from audit.round24 import cluster_map_readout as maps

AUD = ROOT / "audit/round24"
SCR = Path.home() / "stego_scratch/round24"
OUT = SCR / "amend3_parity_enumeration"
RECEIPTS = OUT / "receipts"
RESOURCE_LOG = OUT / "resource_checks.jsonl"
SEAL_PATH = AUD / "RUN24_TRAINING_SEAL.json"
SEAL_SHA = "79cd8fc66aa18992adcd540dc006e2c6e9af61ff41bde4aa6f139a8807e39f3d"
DECLS = {
    "DECLARED.md": "c3f66e864851f86cfba16de48fbedd9d2ae206e16c789affcc5b574736032037",
    "DECLARED_AMENDMENT_1.md": "c7ea01882e7f92d73a137d61014c65b68b3b04632940b110d080251c875d1e3b",
    "DECLARED_ADDENDUM_5.md": "29eba6f796b448c6cbf22510d3b4685e9fcd182fd6963c0f8fc61194a6498059",
    "DECLARED_AMENDMENT_2.md": "dadd9420958f8b2a23560ed75fc993289bb0a3548dd003afc8fcc2dfc7c575f7",
    "DECLARED_AMENDMENT_3.md": "d6f91d328b6e9ea77487ae44ff9ec6a7aa98543f27b00fbbeb73c2f07dc34a1a",
}
SNAPS = (0, 100, 200, 300, 500, 1000)
KS = (16, 32, 48)
ARMS = ("W", "R")
REL_TIE = 1e-4
DEVICE = "cpu"
START_EPOCH = json.loads((SCR / "round24_session.json").read_text())["start_epoch"]


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def environment() -> dict:
    return {
        "device": DEVICE,
        "torch_dtype": "float32",
        "numpy_input_center_dtype": "float32; float64 used for exception distance recomputation",
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "torch_version": torch.__version__,
        "platform": platform.platform(),
        "assignment_helper": "audit.round24.cluster_map_readout.kmeans_assign",
        "assignment_helper_sha256": sha(AUD / "cluster_map_readout.py"),
        "parity_runner_sha256": sha(Path(__file__)),
        "declaration_hashes": {name: sha(AUD / name) for name in DECLS},
    }


ENV = environment()


def gate(unit: str) -> float:
    free = shutil.disk_usage(SCR).free / 2**30
    elapsed = (time.time() - START_EPOCH) / 3600
    row = {"unit": unit, "free_GiB": free, "elapsed_wall_hours": elapsed,
           "utc_epoch": time.time(), "labels_opened": 0, **ENV}
    with RESOURCE_LOG.open("a") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n")
    if free < 15:
        raise RuntimeError(f"STOP: scratch below 15 GiB before {unit}: {free:.3f}")
    if elapsed >= 48:
        raise RuntimeError(f"STOP: 48-hour cap reached before {unit}: {elapsed:.3f} h")
    return free


def require_seals() -> dict:
    for name, expected in DECLS.items():
        actual = sha(AUD / name)
        if actual != expected:
            raise RuntimeError(f"declaration hash mismatch {name}: {actual}")
    if sha(SEAL_PATH) != SEAL_SHA:
        raise RuntimeError("training seal hash mismatch")
    seal = json.loads(SEAL_PATH.read_text())
    if seal.get("labels_opened") != 0 or len(seal.get("training_units", [])) != 60:
        raise RuntimeError("training seal state mismatch")
    return seal


def exception_record(fold, arm, snap, k, case, row, patch, stored_id,
                     helper_id, code_vec, centers, metadata):
    x64 = np.asarray(code_vec, dtype=np.float64)
    c64 = np.asarray(centers, dtype=np.float64)
    ds = float(np.sum((x64 - c64[int(stored_id)]) ** 2, dtype=np.float64))
    dh = float(np.sum((x64 - c64[int(helper_id)]) ** 2, dtype=np.float64))
    lo, hi = sorted((ds, dh))
    if not np.isfinite(lo + hi) or lo <= 0:
        raise RuntimeError("float64 relative gap cannot be computed")
    return {
        **ENV, **metadata,
        "fold": int(fold), "arm": arm, "batch": int(snap), "K": int(k),
        "case": case, "row": int(row), "patch": int(patch),
        "stored_id": int(stored_id), "helper_id": int(helper_id),
        "stored_id_sqdist_f64": ds, "helper_id_sqdist_f64": dh,
        "relative_gap": float((hi - lo) / lo),
        "allowed_near_tie": bool((hi - lo) / lo < REL_TIE),
    }


def valid_receipt(path: Path) -> dict | None:
    side = path.with_suffix(".sha256")
    if not path.exists() or not side.exists():
        return None
    if sha(path) != side.read_text().split()[0]:
        raise RuntimeError(f"case receipt sidecar mismatch: {path}")
    rec = json.loads(path.read_text())
    if (rec.get("schema") != "Round24 Amendment 3 case parity receipt"
            or rec.get("assignment_helper_sha256") != ENV["assignment_helper_sha256"]
            or rec.get("map_count") != 18 or rec.get("labels_opened") != 0):
        raise RuntimeError(f"invalid prior case receipt: {path}")
    return rec


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    RECEIPTS.mkdir(parents=True, exist_ok=True)
    gate("enumeration preflight")
    train_seal = require_seals()
    idx_manifest_path = AUD / "CANDIDATE_CLUSTER_MAPS_PARTIAL_MANIFEST.json"
    idx_manifest = json.loads(idx_manifest_path.read_text())
    if sha(idx_manifest_path) != (AUD / "CANDIDATE_CLUSTER_MAPS_PARTIAL_MANIFEST.sha256").read_text().split()[0]:
        raise RuntimeError("candidate cluster-map manifest hash mismatch")
    if idx_manifest.get("cluster_maps_total") != 23040 or idx_manifest.get("labels_opened") != 0:
        raise RuntimeError("unexpected/incomplete candidate cluster-map manifest")
    if idx_manifest.get("stageA_complete") or idx_manifest.get("stageB_started"):
        raise RuntimeError("unexpected candidate map stage state")

    map_indexes = {}
    for fold in range(5):
        for arm in ARMS:
            gate(f"verify index fold{fold}_{arm}")
            index_path = AUD / "candidate_cluster_maps" / f"fold_{fold}_{arm}_cluster_map_index.json"
            expected = next(u["index_sha256"] for u in idx_manifest["units"]
                            if int(u["fold"]) == fold and u["arm"] == arm)
            if sha(index_path) != expected:
                raise RuntimeError(f"cluster map index hash mismatch: {index_path}")
            index = json.loads(index_path.read_text())
            if index.get("labels_opened") != 0 or len(index.get("maps", [])) != 128 * 18:
                raise RuntimeError(f"cluster map index incomplete: {index_path}")
            map_indexes[(fold, arm)] = {
                (r["case"], int(r["snapshot"]), int(r["K"])): r
                for r in index["maps"]
            }

    torch.set_num_threads(2)
    torch.set_grad_enabled(False)
    torch.backends.cudnn.enabled = False
    feature_cache, window_cache = {}, {}
    receipt_rows = []
    for fold in range(5):
        for arm in ARMS:
            gate(f"start fold{fold}_{arm}")
            heads, head_hashes = maps.load_heads(arm, fold, train_seal, DEVICE)
            centers, center_meta = maps.load_centers(arm, fold)
            cfg = json.loads((ROOT / "src_eagle/configs/ct_seed0_full.json").read_text())
            cfg["_root"] = str(ROOT)
            cfg["paths"]["backbone_folder"] = str(
                Path.home() / "stego_scratch/round16/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224")
            extractor = base.KeyExtractor(cfg, device=DEVICE)
            try:
                for case in sorted(base.DEV):
                    gate(f"case fold{fold}_{arm}_{case}")
                    receipt_path = RECEIPTS / f"fold{fold}_{arm}_{case}.json"
                    existing = valid_receipt(receipt_path)
                    if existing is not None:
                        expected_assignments = int(existing.get("rows", 0)) * 784 * 18
                        if existing.get("patch_assignments_checked") != expected_assignments:
                            raise RuntimeError(f"prior receipt has wrong assignment count: {receipt_path}")
                        if (existing.get("fold") != fold or existing.get("arm") != arm
                                or existing.get("case") != case):
                            raise RuntimeError(f"prior receipt identity mismatch: {receipt_path}")
                        receipt_rows.append({"path": str(receipt_path), "sha256": sha(receipt_path),
                                             "record": existing})
                        continue

                    if (arm, case) not in feature_cache:
                        metadata, x = base.load_case(arm, case, verify_hash=True)
                        feature_path = (base.B if arm == "W" else base.R) / f"{case}.npy"
                        feature_cache[(arm, case)] = (metadata, x, sha(feature_path))
                    metadata, x, feature_sha = feature_cache[(arm, case)]
                    if case not in window_cache:
                        window_cache[case] = base.ensure_windowed(case, metadata)
                    windows = window_cache[case]
                    rows_count = len(metadata["z_indices"])
                    records = map_indexes[(fold, arm)]
                    hard_maps, centers_by = {}, {}
                    hashes = {"cluster_maps": {}, "centers": {}, "checkpoints": {}}
                    for snap in SNAPS:
                        for k in KS:
                            rec = records[(case, snap, k)]
                            path = Path(rec["map_path"])
                            gate(f"hash map fold{fold}_{arm}_{case}_b{snap}_K{k}")
                            if sha(path) != rec["sha256"]:
                                raise RuntimeError(f"sealed map hash mismatch: {path}")
                            if rec.get("feature_sha256") != feature_sha:
                                raise RuntimeError(f"feature binding mismatch: {case}/b{snap}/K{k}")
                            center = centers[(snap, k)]
                            if rec.get("center_sha256") != center_meta[(snap, k)]["centers_sha256"]:
                                raise RuntimeError(f"center binding mismatch: {case}/b{snap}/K{k}")
                            hard_maps[(snap, k)] = np.load(path, mmap_mode="r", allow_pickle=False)
                            centers_by[(snap, k)] = center
                            hashes["cluster_maps"][f"b{snap}_K{k}"] = rec["sha256"]
                            hashes["centers"][f"b{snap}_K{k}"] = center_meta[(snap, k)]["centers_sha256"]
                            hashes["checkpoints"][str(snap)] = head_hashes[snap]

                    started = time.monotonic()
                    exceptions = []
                    checked_assignments = 0
                    max_gap = 0.0
                    max_record = None
                    for row0 in range(0, rows_count, 8):
                        gate(f"inference fold{fold}_{arm}_{case}_rows{row0}")
                        row1 = min(rows_count, row0 + 8)
                        images_np, tokens_np = [], []
                        for row in range(row0, row1):
                            image = np.asarray(windows[row], dtype=np.float32) / 65535.0
                            if arm == "W":
                                area = base.crop(image, metadata["boxes"][row])
                            else:
                                y, xx, yy, xr = metadata["rectangles"][row]
                                area = image[y:yy, xx:xr]
                            images_np.append(base.img_tensor(area))
                            tokens_np.append(np.asarray(x[row], dtype=np.float32)
                                             .reshape(28, 28, 768).transpose(2, 0, 1).copy())
                        images = torch.stack(images_np).to(DEVICE)
                        tokens = torch.from_numpy(np.stack(tokens_np)).to(DEVICE)
                        with torch.inference_mode():
                            keys = extractor(images)
                            code_by = {
                                snap: (F.normalize(tokens, dim=1) if snap == 0
                                       else heads[snap](tokens, keys))
                                .detach().cpu().numpy()
                                for snap in SNAPS
                            }
                        for snap in SNAPS:
                            flat = (code_by[snap].transpose(0, 2, 3, 1)
                                    .reshape(-1, 768).astype(np.float32, copy=False))
                            for k in KS:
                                assigned, _distances = maps.kmeans_assign(
                                    flat, centers_by[(snap, k)], return_distances=True)
                                stored = np.asarray(hard_maps[(snap, k)][row0:row1]).reshape(-1)
                                bad = np.flatnonzero(assigned != stored)
                                if len(bad):
                                    center = centers_by[(snap, k)]
                                    for ix in bad:
                                        local_row = int(ix) // 784
                                        patch = int(ix) % 784
                                        record = exception_record(
                                            fold, arm, snap, k, case, row0 + local_row, patch,
                                            stored[ix], assigned[ix], flat[ix], center,
                                            {"feature_sha256": feature_sha,
                                             "center_sha256": hashes["centers"][f"b{snap}_K{k}"],
                                             "cluster_map_sha256": hashes["cluster_maps"][f"b{snap}_K{k}"],
                                             "checkpoint_sha256": head_hashes[snap]},
                                        )
                                        record["exception_id"] = (
                                            f"{fold}/{arm}/b{snap}/K{k}/{case}/r{row0+local_row}/p{patch}")
                                        exceptions.append(record)
                                        if max_record is None or record["relative_gap"] > max_gap:
                                            max_record = record
                                            max_gap = record["relative_gap"]
                                        if record["relative_gap"] >= REL_TIE:
                                            failure_path = OUT / "DISALLOWED_EXCEPTION.json"
                                            failure_path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
                                            failure_path.with_suffix(".json.sha256").write_text(
                                                sha(failure_path) + "  " + failure_path.name + "\n")
                                            raise RuntimeError(
                                                "parity discrepancy outside declared near-tie tolerance; STOP: "
                                                + json.dumps(record, sort_keys=True))
                                checked_assignments += len(assigned)
                                del assigned, _distances, stored, bad
                        del images, tokens, keys, code_by, images_np, tokens_np

                    receipt = {
                        "schema": "Round24 Amendment 3 case parity receipt",
                        **ENV, "fold": fold, "arm": arm, "case": case,
                        "map_count": 18, "rows": rows_count,
                        "patch_assignments_checked": checked_assignments,
                        "exception_count": len(exceptions), "exceptions": exceptions,
                        "max_gap": max_gap, "max_gap_record": max_record,
                        "feature_sha256": feature_sha,
                        "map_center_checkpoint_hashes": hashes,
                        "labels_opened": 0, "test_features_opened": 0, "mri_opened": 0,
                        "elapsed_seconds": time.monotonic() - started,
                    }
                    tmp = receipt_path.with_suffix(".json.partial")
                    tmp.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
                    os.replace(tmp, receipt_path)
                    side = receipt_path.with_suffix(".sha256")
                    side.write_text(sha(receipt_path) + "  " + receipt_path.name + "\n")
                    receipt_rows.append({"path": str(receipt_path), "sha256": sha(receipt_path),
                                         "record": receipt})
                    print("PARITY_CASE_DONE", fold, arm, case, "assignments", checked_assignments,
                          "exceptions", len(exceptions), "max_gap", max_gap,
                          "free_GiB", round(shutil.disk_usage(SCR).free / 2**30, 2), flush=True)
            finally:
                extractor.close()
            del heads, centers, center_meta, head_hashes

    # Construct a deterministic complete table from per-case receipts.
    exception_rows = [e for item in receipt_rows for e in item["record"].get("exceptions", [])]
    exception_rows.sort(key=lambda e: (e["fold"], e["arm"], e["batch"], e["K"],
                                       e["case"], e["row"], e["patch"]))
    exception_path = OUT / "exceptions.jsonl"
    with exception_path.open("w") as f:
        for row in exception_rows:
            f.write(json.dumps(row, sort_keys=True) + "\n")
    maps_checked = sum(item["record"]["map_count"] for item in receipt_rows)
    assignments_checked = sum(item["record"]["patch_assignments_checked"] for item in receipt_rows)
    max_record = max(exception_rows, key=lambda e: e["relative_gap"]) if exception_rows else None
    summary = {
        "schema": "Round24 Amendment 3 exhaustive stored-map parity enumeration",
        **ENV, "threshold_relative_gap_strictly_less_than": REL_TIE,
        "expected_map_count": 23040, "maps_checked": maps_checked,
        "patch_assignments_checked": assignments_checked,
        "exception_count": len(exception_rows),
        "exception_table": str(exception_path), "exception_table_sha256": sha(exception_path),
        "maximum_exception_gap": max_record["relative_gap"] if max_record else 0.0,
        "maximum_gap_exception": max_record,
        "hard_failure": None,
        "receipt_count": len(receipt_rows),
        "receipt_hashes": [{"path": item["path"], "sha256": item["sha256"]}
                           for item in receipt_rows],
        "cluster_map_manifest_sha256": sha(AUD / "CANDIDATE_CLUSTER_MAPS_PARTIAL_MANIFEST.json"),
        "training_seal_sha256": SEAL_SHA,
        "elapsed_wall_hours": (time.time() - START_EPOCH) / 3600,
        "scratch_free_GiB": shutil.disk_usage(SCR).free / 2**30,
        "labels_opened": 0, "test_features_opened": 0, "mri_opened": 0,
        "stageA_softscore_regeneration_started": False,
    }
    if maps_checked != 23040 or len(receipt_rows) != 1280:
        raise RuntimeError(f"incomplete enumeration: {maps_checked} maps across {len(receipt_rows)} receipts")
    if any(e["relative_gap"] >= REL_TIE for e in exception_rows):
        raise RuntimeError("enumeration contains a disallowed discrepancy")
    out = AUD / "ROUND24_AMENDMENT_3_ENUMERATION.json"
    out.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    out.with_suffix(".json.sha256").write_text(sha(out) + "  " + out.name + "\n")
    print("PARITY_ENUMERATION_SUMMARY", json.dumps(summary, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
