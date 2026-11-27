#!/usr/bin/env python3
"""Round 25: compare Hungarian, N1-only, and N2-only spleen naming.

Consumes only the sealed Round 18 global K=24/32 outputs, the sampled B12
feature cache, CT image members for the F1 guide, and the Round 18 derived
DEV target caches. It never opens archive label members or TEST/MRI inputs.
"""
from __future__ import annotations

import ast
import datetime as dt
import argparse
import gzip
import hashlib
import json
import os
import sys
import time
import zipfile
import platform
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
AUDIT = ROOT / "audit/round25"
R18 = ROOT / "audit/round18"
SCR18 = Path.home() / "stego_scratch/round18"
FEAT = Path.home() / "stego_scratch/round16_v2/features_third"
ZIP = ROOT / "external_data/amos22/amos22.zip"
TARGETS = SCR18 / "stageB/targets"
OUT = AUDIT / "results"
KS = (24, 32)
ARMS = ("hungarian", "n1", "n2")
THRESHOLD = 0.30
OUTSIDE = 0.0
ONLINE_ONLY = 0x40000000

os.environ.update(
    CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
    OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2",
    PYTHONDONTWRITEBYTECODE="1",
)
sys.dont_write_bytecode = True


def sha(path: Path) -> str:
    path = Path(path)
    if path.stat().st_flags & ONLINE_ONLY:
        raise RuntimeError(f"ONLINE_ONLY: {path}")
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, obj) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    tmp.write_text(json.dumps(obj, sort_keys=True, indent=2) + "\n")
    os.replace(tmp, path)
    return sha(path)


def load_function(path: Path, name: str, namespace: dict):
    tree = ast.parse(path.read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
    return namespace[name]


def check_declared_hash(path: Path, sidecar: Path) -> str:
    expected = sidecar.read_text().split()[0]
    got = sha(path)
    if got != expected:
        raise RuntimeError(f"declaration hash mismatch: {path}")
    return got


def preflight():
    stage_manifest = R18 / "STAGE_A_MANIFEST.json"
    stage_hash = check_declared_hash(stage_manifest, R18 / "STAGE_A_MANIFEST.sha256")
    check_declared_hash(AUDIT / "DECLARED.md", AUDIT / "DECLARED.sha256")
    check_declared_hash(AUDIT / "DECLARED_ADDENDUM.md", AUDIT / "DECLARED_ADDENDUM.sha256")
    check_declared_hash(AUDIT / "DECLARED_IMPLEMENTATION.md", AUDIT / "DECLARED_IMPLEMENTATION.sha256")
    check_declared_hash(R18 / "DECLARED.md", R18 / "DECLARED.sha256")
    check_declared_hash(R18 / "DECLARED_CORRECTION_1.md", R18 / "DECLARED_CORRECTION_1.sha256")
    m = json.loads(stage_manifest.read_text())
    dev = list(m["DEV_cases"])
    folds = m["folds"]
    test = set((ROOT / "audit/round15/TEST.txt").read_text().split())
    if len(dev) != 128 or set(dev) & test:
        raise RuntimeError("DEV/TEST membership check failed")
    if m["labels_opened"] != 0 or m["kmeans_score_units"] != 3200:
        raise RuntimeError("unexpected Stage A state")

    # Verify every sealed input needed for K=24/32 and the complete B12 caches.
    expected = m["files"]
    used: dict[str, str] = {}

    def verify(path: Path):
        key = str(path)
        if key not in expected:
            raise RuntimeError(f"input not covered by Round 18 manifest: {key}")
        got = sha(path)
        if got != expected[key]:
            raise RuntimeError(f"Round 18 manifest mismatch: {key}")
        used[key] = got

    for c in dev:
        for p in (FEAT / f"{c}.npy", FEAT / f"{c}.json"):
            verify(p)
    for fold in range(5):
        for k in KS:
            base = SCR18 / "kmeans_v2/global"
            for p in (
                base / "fits" / f"fold_{fold}" / f"K{k}_centers.npy",
                base / "fits" / f"fold_{fold}" / f"K{k}_fit.json",
                base / "naming" / f"fold_{fold}" / f"K{k}" / "naming.json",
                base / "naming" / f"fold_{fold}" / f"K{k}" / "nearest200.json",
                base / "naming" / f"fold_{fold}" / f"K{k}" / "mean_image_embeddings.npy",
                base / "naming" / f"fold_{fold}" / f"K{k}" / "UNIT_RECEIPT.json",
            ):
                verify(p)
            for c in dev:
                for suffix in (".npz", ".json"):
                    verify(base / "scores" / f"fold_{fold}" / f"K{k}" / (c + suffix))

    # Derived target-cache receipts/hashes are integrity-checked but their
    # mask arrays are not decoded until the fold-specific Stage B use below.
    target_receipts = {}
    integrity_access = []
    for c in dev:
        rp = TARGETS / f"{c}.json"
        cp = TARGETS / f"{c}.npz"
        if rp.stat().st_flags & ONLINE_ONLY or cp.stat().st_flags & ONLINE_ONLY:
            raise RuntimeError(f"online-only derived target cache: {c}")
        rec = json.loads(rp.read_text())
        if sha(cp) != rec["cache_sha256"]:
            raise RuntimeError(f"derived target cache hash mismatch: {c}")
        target_receipts[c] = {"receipt_sha256": sha(rp), "cache_sha256": rec["cache_sha256"], "z_rows": len(rec["z_indices"])}
        integrity_access.append({
            "case_id": c, "purpose": "integrity hash only; no array decoded",
            "derived_target_cache": str(cp), "cache_sha256": rec["cache_sha256"],
            "label_values_opened": False,
        })

    for p in (
        ROOT / "audit/round18/rendering.py",
        ROOT / "audit/round16/stageA_support/stageA_run.py",
        ROOT / "audit/round13/geometry.py",
        ROOT / "audit/round13/HEADER_CENSUS.json",
        ROOT / "audit/round15/TEST.txt",
        ROOT / "audit/round15/DEVELOPMENT.txt",
    ):
        digest = sha(p)
        if str(p) in expected and expected[str(p)] != digest:
            raise RuntimeError(f"Stage A source hash mismatch: {p}")
        used[str(p)] = digest

    if ZIP.stat().st_flags & ONLINE_ONLY:
        state = "online-only"
    else:
        state = "local"
    receipt = {
        "utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "stage_a_manifest_sha256": stage_hash,
        "round25_declaration_sha256": sha(AUDIT / "DECLARED.md"),
        "round25_addendum_sha256": sha(AUDIT / "DECLARED_ADDENDUM.md"),
        "verified_stage_a_inputs": len(used),
        "verified_target_cache_receipts": len(target_receipts),
        "dev_cases": dev,
        "folds": folds,
        "test_case_count": len(test),
        "zip_stat_only_status": state,
        "zip_size_bytes": ZIP.stat().st_size,
        "inputs": used,
        "targets_integrity_only": target_receipts,
        "target_values_opened_in_preflight": 0,
        "implementation_detail_sha256": sha(AUDIT / "DECLARED_IMPLEMENTATION.md"),
    }
    write_json(AUDIT / "PREFLIGHT.json", receipt)
    (AUDIT / "TARGET_HASH_CHECKS.jsonl").write_text("".join(json.dumps(x, sort_keys=True) + "\n" for x in integrity_access))
    return m, receipt


def load_target(case: str, z_indices: list[int], ledger: list[dict], fold: int, role: str):
    rp = TARGETS / f"{case}.json"
    cp = TARGETS / f"{case}.npz"
    receipt = json.loads(rp.read_text())
    if receipt["z_indices"] != z_indices or sha(cp) != receipt["cache_sha256"]:
        raise RuntimeError(f"target cache receipt mismatch: {case}")
    event = {
        "utc": dt.datetime.now(dt.timezone.utc).isoformat(), "case_id": case,
        "fold": fold, "role": role, "rows": z_indices,
        "purpose": "Hungarian training confusion" if role == "training" else "held-out scoring",
        "derived_target_cache": str(cp), "cache_sha256": receipt["cache_sha256"],
        "archive_label_member_opened": False,
    }
    ledger.append(event)
    ledger_path = AUDIT / "LABEL_USE_LEDGER.jsonl"
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    with ledger_path.open("a") as f:
        f.write(json.dumps(event, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())
    with np.load(cp, allow_pickle=False) as ar:
        packed = ar["bits"][1]  # Round 18 cache order is liver=0, spleen=1.
        return np.unpackbits(packed, axis=-1)[..., :512].astype(bool)


def iou_dice(pred: np.ndarray, gt: np.ndarray):
    tp = int(np.count_nonzero(pred & gt))
    fp = int(np.count_nonzero(pred & ~gt))
    fn = int(np.count_nonzero(~pred & gt))
    union = tp + fp + fn
    denom = 2 * tp + fp + fn
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "iou": tp / union if union else 1.0,
        "dice": 2 * tp / denom if denom else 1.0,
    }


def summarize_rows(case_rows):
    summary = {}
    for k in KS:
        for arm in ARMS:
            rows = [r for r in case_rows if r["K"] == k and r["arm"] == arm]
            ious = np.asarray([r["iou"] for r in rows], dtype=np.float64)
            dices = np.asarray([r["dice"] for r in rows], dtype=np.float64)
            by_fold = {}
            for fold in range(5):
                fr = [r for r in rows if r["fold"] == fold]
                by_fold[str(fold)] = {
                    "n": len(fr),
                    "mean_iou": float(np.mean([r["iou"] for r in fr])) if fr else None,
                    "mean_dice": float(np.mean([r["dice"] for r in fr])) if fr else None,
                }
            summary[f"K{k}_{arm}"] = {
                "n": len(rows),
                "mean_iou": float(ious.mean()) if len(ious) else None,
                "sd_iou_sample": float(ious.std(ddof=1)) if len(ious) > 1 else None,
                "mean_dice": float(dices.mean()) if len(dices) else None,
                "sd_dice_sample": float(dices.std(ddof=1)) if len(dices) > 1 else None,
                "abstentions": sum(r["cluster_id"] is None for r in rows),
                "by_fold": by_fold,
            }
    return summary


def main():
    global np
    parser = argparse.ArgumentParser()
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    import numpy as np
    import nibabel as nib
    from scipy.optimize import linear_sum_assignment
    import torch
    import scipy
    torch.set_num_threads(2)
    torch.set_grad_enabled(False)

    m, pre = preflight()
    if args.preflight_only:
        print("PREFLIGHT_COMPLETE", pre["verified_stage_a_inputs"], "sealed inputs; zip", pre["zip_stat_only_status"], flush=True)
        return
    if pre["zip_stat_only_status"] != "local":
        raise RuntimeError("image archive still online-only; no scoring run")
    free_gib = __import__("shutil").disk_usage(AUDIT).free / 2**30
    if free_gib < 15:
        raise RuntimeError(f"STOP free space below 15 GiB: {free_gib:.2f}")

    # Import the already-sealed Round 18 renderer and extract only its frozen
    # image-volume loader and distance helper; no old runner is executed.
    import importlib.util
    spec = importlib.util.spec_from_file_location("round18_rendering", R18 / "rendering.py")
    rendering = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = rendering
    spec.loader.exec_module(rendering)
    sys.path.insert(0, str(ROOT / "audit/round13"))
    sys.path.insert(0, str(ROOT / "src"))
    from geometry import to_canonical
    from chaos_preprocessing import normalize_pixels

    ns = {"np": np, "hashlib": hashlib, "gzip": gzip, "nib": nib, "to_canonical": to_canonical, "sha_bytes": lambda b: hashlib.sha256(b).hexdigest()}
    load_archive_vol = load_function(ROOT / "audit/round16/stageA_support/stageA_run.py", "load_archive_vol", ns)
    dist_matrix = load_function(ROOT / "audit/round16/stageA_support/stageA_run.py", "dist_matrix", ns)
    census = json.loads((ROOT / "audit/round13/HEADER_CENSUS.json").read_text())
    records = {x["case_id"]: x for x in census["records"] if x["case_id"] in set(m["DEV_cases"])}
    dev = sorted(m["DEV_cases"])
    folds = m["folds"]
    image_members = {r["source_zip_member"] for r in records.values()}
    original_open = zipfile.ZipFile.open

    def guarded_open(zf, name, mode="r", *args, **kwargs):
        member = name.filename if isinstance(name, zipfile.ZipInfo) else str(name)
        if Path(zf.filename).resolve() == ZIP.resolve() and member not in image_members:
            raise PermissionError(f"Round 25 blocks archive member: {member}")
        return original_open(zf, name, mode, *args, **kwargs)

    zipfile.ZipFile.open = guarded_open
    predictions = OUT / "predictions"
    predictions.mkdir(parents=True, exist_ok=True)
    files = {}
    access = []
    case_rows = []
    mappings = {}
    t_all = time.monotonic()

    with zipfile.ZipFile(ZIP, "r") as z:
        for fold in range(5):
            held = sorted(folds[str(fold)])
            train = sorted(set(dev) - set(held))
            # Fit the declared binary Hungarian mapping from training labels
            # only. Cluster maps are first-order categorical masks on the same
            # 28x28 grid, nearest-inverted into the declared crop box.
            for k in KS:
                conf = np.zeros((k, 2), dtype=np.int64)  # columns: non-spleen, spleen
                for case in train:
                    meta = json.loads((FEAT / f"{case}.json").read_text())
                    target = load_target(case, meta["z_indices"], access, fold, "training")
                    map_path = SCR18 / "kmeans_v2/global/scores" / f"fold_{fold}" / f"K{k}" / f"{case}.npz"
                    with np.load(map_path, allow_pickle=False) as ar:
                        ids = ar["cluster_ids"]
                    if ids.shape[0] != target.shape[0]:
                        raise RuntimeError(f"row mismatch for {case}")
                    for row, (grid, gt, box) in enumerate(zip(ids, target, meta["boxes"], strict=True)):
                        native = rendering.inverse_grid(grid, {"box": box, "shape": [512, 512]}, mode="nearest", outside=0).astype(np.int64)
                        encoded = native.reshape(-1) * 2 + gt.reshape(-1).astype(np.int64)
                        conf += np.bincount(encoded, minlength=2 * k).reshape(k, 2)
                rows, cols = linear_sum_assignment(conf, maximize=True)
                spleen_rows = rows[cols == 1]
                if len(spleen_rows) != 1:
                    raise RuntimeError(f"Hungarian did not produce one spleen cluster: fold={fold}, K={k}")
                mappings[(fold, k)] = int(spleen_rows[0])
                mapping = {
                    "fold": fold, "K": k, "training_cases": train,
                    "columns": ["non-spleen", "spleen"], "confusion_counts": conf.tolist(),
                    "assignment_rows": rows.tolist(), "assignment_columns": cols.tolist(),
                    "spleen_cluster": int(spleen_rows[0]),
                    "heldout_labels_used": False,
                    "method": "scipy.optimize.linear_sum_assignment(maximize=True) on Kx2 native-pixel confusion; only crop pixels count",
                }
                mp = OUT / "mappings" / f"fold_{fold}_K{k}.json"
                h = write_json(mp, mapping)
                sidecar = mp.with_suffix(".sha256")
                sidecar.write_text(h + "\n")
                files[str(mp)] = h
                files[str(sidecar)] = sha(sidecar)

            for case in held:
                meta = json.loads((FEAT / f"{case}.json").read_text())
                z_indices = meta["z_indices"]
                vol, image_hash = load_archive_vol(z, records[case])
                if image_hash != meta["image_member_sha256"]:
                    raise RuntimeError(f"image member hash mismatch: {case}")
                windows = [
                    np.rint(normalize_pixels(vol[zi], "CT", 1, 0, (-150, 250)) * 65535)
                    .astype(np.uint16).astype(np.float32) / 65535.0
                    for zi in z_indices
                ]
                del vol
                predictions_for_case = {}
                for k in KS:
                    base = SCR18 / "kmeans_v2/global"
                    center_path = base / "fits" / f"fold_{fold}" / f"K{k}_centers.npy"
                    fit_path = center_path.with_name(f"K{k}_fit.json")
                    naming_path = base / "naming" / f"fold_{fold}" / f"K{k}" / "naming.json"
                    score_path = base / "scores" / f"fold_{fold}" / f"K{k}" / f"{case}.npz"
                    feat = np.load(FEAT / f"{case}.npy", mmap_mode="r")
                    centers = np.load(center_path, allow_pickle=False).astype(np.float32, copy=False)
                    fit = json.loads(fit_path.read_text())
                    names = json.loads(naming_path.read_text())
                    temp = float(fit["temperature"])
                    n1 = names["N1"]["spleen"]
                    n2 = names["N2"]["spleen"]
                    with np.load(score_path, allow_pickle=False) as ar:
                        saved_ids = ar["cluster_ids"]
                    selected_clusters = {"hungarian": mappings[(fold, k)], "n1": n1, "n2": n2}
                    probs = {arm: np.zeros((len(z_indices), 28, 28), dtype=np.float16) for arm in selected_clusters}
                    # A single exact distance-helper call per feature block,
                    # shared by all three naming rules.
                    for st in range(0, len(z_indices), 16):
                        nb = min(16, len(z_indices) - st)
                        xfeat = np.asarray(feat[st:st + nb], dtype=np.float32).reshape(-1, 768)
                        d = dist_matrix(xfeat, centers)
                        assigned = d.argmin(1).astype(np.uint8).reshape(nb, 28, 28)
                        if not np.array_equal(assigned, saved_ids[st:st + nb]):
                            raise RuntimeError(f"sealed cluster-ID mismatch: {case} fold={fold} K={k} row={st}")
                        w = np.exp(-(d - d.min(1, keepdims=True)) / temp)
                        w /= w.sum(1, keepdims=True)
                        for arm, cl in selected_clusters.items():
                            if cl is not None:
                                probs[arm][st:st + nb] = w[:, int(cl)].reshape(nb, 28, 28).astype(np.float16)
                    for arm, soft in probs.items():
                        outmask = np.zeros((len(z_indices), 512, 512), dtype=np.uint8)
                        if selected_clusters[arm] is not None:
                            for row, (grid, guide, box) in enumerate(zip(soft, windows, meta["boxes"], strict=True)):
                                outmask[row] = rendering.render_f1(grid, guide, box, THRESHOLD)
                        predictions_for_case[f"K{k}_{arm}"] = np.packbits(outmask, axis=-1)
                    del feat
                pred_path = predictions / f"fold_{fold}" / f"{case}.npz"
                pred_path.parent.mkdir(parents=True, exist_ok=True)
                tmp = pred_path.with_name(pred_path.name + ".partial")
                with tmp.open("wb") as f:
                    np.savez_compressed(f, **predictions_for_case)
                os.replace(tmp, pred_path)
                pred_hash = sha(pred_path)
                files[str(pred_path)] = pred_hash
                meta_out = {
                    "case_id": case, "fold": fold, "rows": z_indices,
                    "K_values": KS, "arms": ARMS, "threshold": THRESHOLD,
                    "clusters": {"K24": {"hungarian": mappings[(fold, 24)]}, "K32": {"hungarian": mappings[(fold, 32)]}},
                    "prediction_sha256": pred_hash, "archive_image_member_sha256": image_hash,
                    "archive_label_members_opened": 0,
                }
                write_json(pred_path.with_suffix(".json"), meta_out)
                files[str(pred_path.with_suffix(".json"))] = sha(pred_path.with_suffix(".json"))
                # Only after the complete per-case prediction file is sealed,
                # open this case's held-out derived target cache for scoring.
                target = load_target(case, z_indices, access, fold, "heldout")
                with np.load(pred_path, allow_pickle=False) as ar:
                    for k in KS:
                        for arm in ARMS:
                            pred = np.unpackbits(ar[f"K{k}_{arm}"], axis=-1)[..., :512].astype(bool)
                            metric = iou_dice(pred, target)
                            case_rows.append({"case_id": case, "fold": fold, "K": k, "arm": arm,
                                              "cluster_id": selected_clusters[arm], **metric})
                print("CASE_DONE", fold, case, flush=True)

    # Seal the label-access ledger and immutable results.
    ledger_path = AUDIT / "LABEL_USE_LEDGER.jsonl"
    ledger_hash = sha(ledger_path)
    summaries = summarize_rows(case_rows)
    result = {
        "scope": "AMOS DEV; spleen; every-third slices; 128 OOF cases; native 512 patient-pooled IoU/Dice",
        "stage_a_manifest_sha256": pre["stage_a_manifest_sha256"],
        "declaration_sha256": pre["round25_declaration_sha256"],
        "addendum_sha256": pre["round25_addendum_sha256"],
        "threshold": THRESHOLD,
        "n_cases": len(dev),
        "case_rows": case_rows,
        "summary": summaries,
        "mappings": {f"fold_{f}_K{k}": mappings[(f, k)] for f in range(5) for k in KS},
        "label_access_ledger_sha256": ledger_hash,
        "archive_label_members_opened": 0,
        "test_labels_features_opened": 0,
        "mri_opened": 0,
        "runtime_seconds": time.monotonic() - t_all,
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "nibabel": nib.__version__,
            "scipy": scipy.__version__,
            "device": "CPU",
            "torch_threads": torch.get_num_threads(),
        },
    }
    result_path = AUDIT / "RESULTS.json"
    result_hash = write_json(result_path, result)
    manifest = {
        "stage_a_manifest_sha256": pre["stage_a_manifest_sha256"],
        "round25_declaration_sha256": pre["round25_declaration_sha256"],
        "round25_addendum_sha256": pre["round25_addendum_sha256"],
        "round25_implementation_sha256": pre["implementation_detail_sha256"],
        "runner_sha256": sha(Path(__file__)),
        "preflight_sha256": sha(AUDIT / "PREFLIGHT.json"),
        "target_integrity_log_sha256": sha(AUDIT / "TARGET_HASH_CHECKS.jsonl"),
        "result_sha256": result_hash,
        "label_ledger_sha256": ledger_hash,
        "files_sha256": files,
        "labels": {"derived_target_cache_reads": len(access), "archive_label_members_opened": 0, "test": 0, "mri": 0},
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    mh = write_json(AUDIT / "MANIFEST.json", manifest)
    (AUDIT / "MANIFEST.sha256").write_text(mh + "  MANIFEST.json\n")
    report = [
        "# Round 25 — spleen naming comparison",
        "",
        "Exploratory development result. All inference is on the sealed Round 18 global K-means cluster maps, using every-third CT slices from 128 AMOS DEVELOPMENT cases. No TEST or MRI inputs were opened.",
        "",
        "Hungarian uses training-fold spleen and non-spleen labels to choose one cluster for spleen. N1 and N2 use only the frozen Round 18 prompt and anatomical cluster choices. Each method converts its chosen cluster's soft probability through the same fixed threshold-0.30 F1 chain.",
        "",
        "## Patient-level results",
        "",
        "IoU and Dice are pooled over sampled slices separately for each patient, then summarized across patients. SD is sample SD. The K=24/32 and naming methods use identical features, centres and assignments within each fold.",
        "",
        "| K | Naming | n | Mean IoU (%) | SD IoU | Mean Dice (%) | SD Dice | Abstentions |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for k in KS:
        for arm, label in (("hungarian", "Hungarian (train-fold labels)"), ("n1", "N1 only"), ("n2", "N2 only")):
            s = summaries[f"K{k}_{arm}"]
            report.append(f"| {k} | {label} | {s['n']} | {100*s['mean_iou']:.2f} | {100*s['sd_iou_sample']:.2f} | {100*s['mean_dice']:.2f} | {100*s['sd_dice_sample']:.2f} | {s['abstentions']} |")
    report += [
        "",
        "## Fold means",
        "",
        "| K | Naming | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    for k in KS:
        for arm, label in (("hungarian", "Hungarian"), ("n1", "N1 only"), ("n2", "N2 only")):
            vals = [summaries[f"K{k}_{arm}"]["by_fold"][str(f)]["mean_iou"] for f in range(5)]
            report.append(f"| {k} | {label} | " + " | ".join(f"{100*x:.2f}" for x in vals) + " |")
    report += [
        "",
        "## Interpretation and limits",
        "",
        "The Round 18 global K=24 and K=32 N3 baselines were empty on all 128 cases because N1 and N2 disagreed; their IoU was 0.00%. These tests remove that agreement gate for the N1-only and N2-only arms. Hungarian is a label-assisted comparison and maps only one cluster to spleen; it does not merge multiple spleen clusters. It is not directly comparable as a label-free method.",
        "",
        "The fold-wise selected Hungarian cluster IDs are recorded in `mappings/`. Per-case scores are in `RESULTS.json`; every held-out prediction was saved and hashed before its derived target cache was decoded.",
        "",
        "## Label-use ledger",
        "",
        f"Target-cache integrity checks: 128 cases; no target arrays were decoded during preflight. Value reads: {len(access)} fold-role accesses (training-fold confusion matrices and held-out scoring), covering DEVELOPMENT cases and every-third rows only. AMOS archive label members opened: 0; TEST labels/features: 0; MRI: 0. The input masks are existing Round 18 derived target caches, not newly opened archive labels.",
        "",
        f"Manifest SHA-256: `{mh}`. Stage A manifest SHA-256: `{pre['stage_a_manifest_sha256']}`.",
        "",
        "UNVERIFIED: performance on untouched patients; external-cohort transfer; whether anatomical spleen pixels split across several clusters beyond the single-cluster Hungarian limitation.",
    ]
    (AUDIT / "REPORT.md").write_text("\n".join(report) + "\n")
    report_hash = sha(AUDIT / "REPORT.md")
    (AUDIT / "REPORT.sha256").write_text(report_hash + "  REPORT.md\n")
    print("ROUND25_COMPLETE", len(case_rows), "case-method rows", "manifest", mh, flush=True)


if __name__ == "__main__":
    main()
