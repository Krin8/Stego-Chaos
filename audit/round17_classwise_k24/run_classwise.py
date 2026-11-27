#!/usr/bin/env python3
"""Reproduce Round 17 S0d K24 maps, then score a disjoint liver/spleen class assignment."""
import ast
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import pairwise_distances_argmin

ROOT = Path.cwd()
OUT = ROOT / "audit/round17_classwise_k24"
SCR = Path.home() / "stego_scratch"
R17 = ROOT / "audit/round17"
ROI = SCR / "round17/roi_features"
CENTERS = SCR / "round17"
TARGETS = SCR / "round18/stageB/targets"
FOLDS_PATH = SCR / "round16_v2/fold_membership.json"
DECL_HASH = "316fed76cab2263be6519ce44a046ec5f3debb4be0927abd78256f76712cfed9"
K = 24

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
torch.set_num_threads(4)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dump(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)


def inv_nearest(grid, box, outside=K):
    y, x, b, r = map(int, box)
    out = np.full((512, 512), outside, np.uint8)
    native = F.interpolate(
        torch.from_numpy(np.asarray(grid, dtype=np.float32))[None, None],
        size=(b - y, r - x), mode="nearest"
    )[0, 0].numpy().astype(np.uint8)
    out[y:b, x:r] = native
    return out


def input_check():
    assert sha(OUT / "DECLARED.md") == DECL_HASH
    sidecar = (OUT / "DECLARED.sha256").read_text().split()[0]
    assert sidecar == DECL_HASH
    diag = json.loads((R17 / "DIAGNOSTIC_INPUT_HASHES.json").read_text())["inputs"]
    r17manifest = json.loads((R17 / "MANIFEST.json").read_text())["files"]
    folds_doc = json.loads(FOLDS_PATH.read_text())
    folds = folds_doc["folds"] if isinstance(folds_doc["folds"], dict) else ast.literal_eval(folds_doc["folds"])
    dev = sorted((ROOT / "audit/round15/DEVELOPMENT.txt").read_text().split())
    test = set((ROOT / "audit/round15/TEST.txt").read_text().split())
    assert len(dev) == 128 and not (set(dev) & test)
    assert set(sum((folds[str(i)] for i in range(5)), [])) == set(dev)
    input_hashes = {}
    selections = {}
    feature_meta = {}
    for fold in range(5):
        s = R17 / f"selections/S0d_K24_fold{fold}.json"
        sh = sha(s)
        assert r17manifest[f"selections/S0d_K24_fold{fold}.json"] == sh
        side = s.with_suffix(".sha256")
        assert side.read_text().split()[0] == sh
        selection = json.loads(s.read_text())
        assert selection["centers_sha256"] == sha(CENTERS / f"roi_fold{fold}_K24_centers.npy")
        center = CENTERS / f"roi_fold{fold}_K24_centers.npy"
        assert tuple(np.load(center, mmap_mode="r").shape) == (24, 768)
        input_hashes[str(center)] = sha(center)
        input_hashes[str(s)] = sh
        selections[fold] = selection
    for c in dev:
        mp = ROI / f"{c}.json"
        md = json.loads(mp.read_text())
        fp = ROI / f"{c}.npy"
        bp = ROI / f"{c}_body.npy"
        assert sha(fp) == md["hashes"][fp.name]
        assert sha(bp) == md["hashes"][bp.name]
        assert diag[str(fp)] == sha(fp) and diag[str(bp)] == sha(bp)
        assert md["labels_opened"] == 0
        assert len(md["z_indices"]) == len(md["rectangles"])
        input_hashes[str(mp)] = sha(mp)
        input_hashes[str(fp)] = sha(fp)
        input_hashes[str(bp)] = sha(bp)
        feature_meta[c] = md
    assert sha(FOLDS_PATH) == json.loads((R17 / "INPUT_HASHES.json").read_text())[str(FOLDS_PATH)]
    input_hashes[str(FOLDS_PATH)] = sha(FOLDS_PATH)
    for p in [ROOT / "audit/round15/DEVELOPMENT.txt", ROOT / "audit/round15/TEST.txt"]:
        input_hashes[str(p)] = sha(p)
    return dev, folds, selections, feature_meta, input_hashes


def stage_a():
    dev, folds, selections, metas, input_hashes = input_check()
    outmaps = OUT / "stageA/maps"
    outmaps.mkdir(parents=True, exist_ok=True)
    map_hashes = {}
    started = time.monotonic()
    for fold in range(5):
        center = np.load(CENTERS / f"roi_fold{fold}_K24_centers.npy").astype(np.float32)
        fold_dir = outmaps / f"fold{fold}"
        fold_dir.mkdir(exist_ok=True)
        for ix, c in enumerate(dev, start=1):
            dst = fold_dir / f"{c}.npz"
            if dst.exists():
                map_hashes[str(dst.relative_to(OUT))] = sha(dst)
                continue
            features = np.load(ROI / f"{c}.npy", mmap_mode="r")
            z = len(features)
            rows = np.asarray(features).reshape(-1, 768).astype(np.float32, copy=False)
            ids = pairwise_distances_argmin(rows, center, metric="euclidean").reshape(z, 784).astype(np.uint8)
            tmp = dst.with_suffix(".npz.partial")
            with tmp.open("wb") as f:
                np.savez_compressed(f, ids=ids)
            os.replace(tmp, dst)
            map_hashes[str(dst.relative_to(OUT))] = sha(dst)
        print(f"STAGE_A fold={fold} cases={len(dev)}", flush=True)
    manifest = {
        "stage": "A image/features only",
        "declaration_sha256": DECL_HASH,
        "K": K,
        "fit": "saved Round 17 fold centres; no refit",
        "assignment": "sklearn pairwise_distances_argmin Euclidean on float32 cached features and float32 centres",
        "inverse": "native ROI rectangle; nearest interpolation from 28x28; outside sentinel 24",
        "inputs_sha256": input_hashes,
        "maps_sha256": map_hashes,
        "map_count": len(map_hashes),
        "seconds": time.monotonic() - started,
        "labels_opened": 0,
    }
    dump(OUT / "stageA/STAGE_A_SEAL.json", manifest)
    seal_hash = sha(OUT / "stageA/STAGE_A_SEAL.json")
    (OUT / "stageA/STAGE_A_SEAL.sha256").write_text(seal_hash + "\n")
    print("STAGE_A_SEAL", seal_hash, "maps", len(map_hashes), "seconds", manifest["seconds"], flush=True)


def open_targets(c, fold, role, access_log):
    p = TARGETS / f"{c}.npz"
    receipt = TARGETS / f"{c}.json"
    rec = json.loads(receipt.read_text())
    actual = sha(p)
    assert actual == rec["cache_sha256"]
    assert rec["case"] == c
    event = {"case": c, "fold": fold, "role": role, "purpose": "Round17 S0d K24 classwise scoring/selection; pre-existing derived DEV target cache", "path": str(p), "target_cache_sha256": actual, "z_indices": rec["z_indices"], "raw_archive_label_open": False, "action": "derived_target_values_read"}
    access_log.append(event)
    with (OUT / "stageB/LABEL_ACCESS.jsonl").open("a") as log:
        log.write(json.dumps(event, sort_keys=True) + "\n")
    with np.load(p, allow_pickle=False) as ar:
        assert ar.files == ["bits"]
        bits = ar["bits"]
        # Round 18 scorer declares bit planes as IDS=[6,1], i.e. liver then spleen.
        organs = ["liver", "spleen"]
        zs = rec["z_indices"]
        assert bits.shape == (2, len(zs), 512, 64)
        decoded = np.unpackbits(bits, axis=-1)[..., :512].astype(bool)
        liver = decoded[organs.index("liver")]
        spleen = decoded[organs.index("spleen")]
    return liver, spleen, zs


def load_map(fold, case):
    p = OUT / f"stageA/maps/fold{fold}/{case}.npz"
    with np.load(p, allow_pickle=False) as ar:
        return ar["ids"]


def class_counts(pred, truth):
    # classes in order: liver, spleen, background
    cm = np.zeros((3, 3), dtype=np.int64)
    for p, l, s in zip(pred, truth[0], truth[1]):
        gt = np.full((512, 512), 2, np.uint8)
        gt[l] = 0
        gt[s] = 1
        cm += np.bincount((gt.astype(np.int64) * 3 + p.astype(np.int64)).ravel(), minlength=9).reshape(3, 3)
    return cm


def scores_from_cm(cm):
    res = {}
    for i, name in enumerate(["liver", "spleen", "background"]):
        tp = int(cm[i, i])
        fp = int(cm[:, i].sum() - tp)
        fn = int(cm[i, :].sum() - tp)
        den = tp + fp + fn
        res[name] = {"tp": tp, "fp": fp, "fn": fn, "iou": tp / den if den else 1.0, "dice": 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 1.0}
    return res


def choose_liver_subset(fold, train_cases, spleen_subset, access_log):
    eligible = [j for j in range(K) if j not in set(spleen_subset)]
    confusion = np.zeros((K, 2), dtype=np.int64)  # [FP, TP]
    total_liver = 0
    for c in train_cases:
        liver, spleen, zs = open_targets(c, fold, "training_selection", access_log)
        ids = load_map(fold, c)
        boxes = json.loads((ROI / f"{c}.json").read_text())["rectangles"]
        assert len(ids) == len(zs) == len(boxes) == len(liver)
        for grid, box, gt in zip(ids, boxes, liver):
            field = inv_nearest(grid.reshape(28, 28), box, outside=K).astype(np.int16)
            valid = field < K
            total_liver += int(gt.sum())
            pred_counts = np.bincount(field[valid], minlength=K)
            tp_counts = np.bincount(field[valid & gt], minlength=K)
            confusion[:, 0] += pred_counts - tp_counts
            confusion[:, 1] += tp_counts
    ratio = []
    for cl in eligible:
        fp, tp = map(int, confusion[cl])
        ratio.append((float("inf") if fp == 0 else tp / fp, cl))
    order = [cl for _, cl in sorted(ratio, key=lambda x: (-x[0], x[1]))]
    best, best_iou, candidates = [], 0.0, []
    tp_prefix = fp_prefix = 0
    # Empty subset is the first candidate; ties retain the earlier prefix.
    candidates.append({"prefix": 0, "subset": [], "iou": (0.0 / total_liver if total_liver else 1.0)})
    for n, cl in enumerate(order, 1):
        fp, tp = map(int, confusion[cl])
        tp_prefix += tp
        fp_prefix += fp
        denom = total_liver + fp_prefix
        value = tp_prefix / denom if denom else 1.0
        candidates.append({"prefix": n, "subset": order[:n], "iou": value})
    best_row = max(candidates, key=lambda x: x["iou"])  # stable first row wins exact ties
    best, best_iou = best_row["subset"], best_row["iou"]
    record = {
        "fold": fold,
        "method": "Round17 best-subset prefix, descending training TP/FP; ascending cluster ID tie; maximize pooled liver IoU; empty allowed; stable earliest prefix tie",
        "training_cases": train_cases,
        "heldout_cases": sorted(json.loads((R17 / f"selections/S0d_K24_fold{fold}.json").read_text())["heldout"]),
        "fixed_spleen_subset": spleen_subset,
        "eligible_liver_clusters": eligible,
        "liver_subset": best,
        "training_pooled_iou": best_iou,
        "training_total_liver_pixels": total_liver,
        "cluster_confusion_FP_TP": confusion.tolist(),
        "prefix_candidates": candidates,
    }
    path = OUT / f"stageB/selections/fold{fold}_liver.json"
    dump(path, record)
    h = sha(path)
    path.with_suffix(".sha256").write_text(h + "\n")
    return best, h


def stage_b():
    seal_path = OUT / "stageA/STAGE_A_SEAL.json"
    seal = json.loads(seal_path.read_text())
    assert sha(seal_path) == (OUT / "stageA/STAGE_A_SEAL.sha256").read_text().split()[0]
    assert seal["declaration_sha256"] == DECL_HASH and seal["map_count"] == 640
    for rel, want in seal["maps_sha256"].items():
        assert sha(OUT / "stageA" / rel.removeprefix("stageA/")) == want
    access_log = []
    case_results = {}
    fold_summaries = []
    for fold in range(5):
        selpath = R17 / f"selections/S0d_K24_fold{fold}.json"
        old = json.loads(selpath.read_text())
        held = sorted(old["heldout"])
        train = sorted(old["train"])
        spleen_subset = old["subset"]
        liver_subset, selhash = choose_liver_subset(fold, train, spleen_subset, access_log)
        fold_cm = np.zeros((3, 3), dtype=np.int64)
        for c in held:
            liver, spleen, zs = open_targets(c, fold, "heldout_scoring", access_log)
            ids = load_map(fold, c)
            boxes = json.loads((ROI / f"{c}.json").read_text())["rectangles"]
            assert len(ids) == len(zs) == len(boxes) == len(liver)
            pred = []
            spleen_pred = []
            for grid, box in zip(ids, boxes):
                field = inv_nearest(grid.reshape(28, 28), box, outside=K).astype(np.int16)
                p = np.full((512, 512), 2, np.uint8)
                p[np.isin(field, spleen_subset)] = 1
                p[np.isin(field, liver_subset)] = 0
                pred.append(p)
                spleen_pred.append(np.isin(field, spleen_subset))
            cm = class_counts(pred, (liver, spleen))
            fold_cm += cm
            class_metrics = scores_from_cm(cm)
            spleen_cm = np.zeros((2, 2), np.int64)
            for pp, gt in zip(spleen_pred, spleen):
                spleen_cm += np.bincount((gt.astype(np.uint8) * 2 + pp.astype(np.uint8)).ravel(), minlength=4).reshape(2, 2)
            stp = int(spleen_cm[1, 1]); sfp = int(spleen_cm[0, 1]); sfn = int(spleen_cm[1, 0])
            siou = stp / (stp + sfp + sfn) if stp + sfp + sfn else 1.0
            rd17 = json.loads((R17 / f"readouts/S0d_K24_fold{fold}.json").read_text())["patients"][c]
            match = abs(siou - rd17["iou"]) < 1e-10
            if not match:
                raise RuntimeError(f"Round17 spleen parity failure: {c} fold{fold}: {siou} vs {rd17['iou']}")
            case_results[c] = {
                "fold": fold,
                "fixed_spleen_subset": spleen_subset,
                "selected_liver_subset": liver_subset,
                "selection_sha256": selhash,
                "confusion_gt_rows_pred_cols_liver_spleen_background": cm.tolist(),
                "classes": class_metrics,
                "round17_spleen_iou": rd17["iou"],
                "reproduced_spleen_iou": siou,
                "round17_spleen_exact_tolerance_match": match,
                "sampled_slices": len(zs),
            }
        fold_summaries.append({"fold": fold, "selection_sha256": selhash, "liver_subset": liver_subset, "spleen_subset": spleen_subset, "heldout_n": len(held), "confusion": fold_cm.tolist(), "classes": scores_from_cm(fold_cm)})
        print(f"STAGE_B fold={fold} heldout={len(held)} liver_subset={liver_subset}", flush=True)
    dump(OUT / "stageB/LABEL_ACCESS.json", {"note": "Derived Round18 label-cache reads only; no raw label members opened; DEV cases only.", "reads": access_log, "read_events": len(access_log), "unique_cases": len(set(x["case"] for x in access_log)), "test_opens": 0, "mri_opens": 0})
    # Aggregate per-case patient-pooled metrics and micro totals.
    summary = {}
    for idx, name in enumerate(["liver", "spleen", "background"]):
        vals = np.array([case_results[c]["classes"][name]["iou"] for c in sorted(case_results)])
        dices = np.array([case_results[c]["classes"][name]["dice"] for c in sorted(case_results)])
        allcm = np.sum([np.asarray(case_results[c]["confusion_gt_rows_pred_cols_liver_spleen_background"], np.int64) for c in case_results], axis=0)
        micro = scores_from_cm(allcm)[name]
        foldvals = {str(f["fold"]): f["classes"][name] for f in fold_summaries}
        summary[name] = {"case_mean_iou": float(vals.mean()), "case_sample_sd_iou": float(vals.std(ddof=1)), "case_mean_dice": float(dices.mean()), "case_sample_sd_dice": float(dices.std(ddof=1)), "micro_iou": micro["iou"], "micro_dice": micro["dice"], "folds": foldvals}
    results = {"scope": "every-third sampled slices; native 512x512; 128 DEV cases", "class_order": ["liver", "spleen", "background"], "background_definition": "all non-liver and non-spleen AMOS labels", "summary": summary, "folds": fold_summaries, "cases": case_results, "spleen_reproduction": {"all_128_match": all(x["round17_spleen_exact_tolerance_match"] for x in case_results.values()), "maximum_absolute_iou_difference": max(abs(x["round17_spleen_iou"] - x["reproduced_spleen_iou"]) for x in case_results.values())}}
    dump(OUT / "stageB/RESULTS.json", results)
    dump(OUT / "stageB/INPUTS.json", {"stageA_seal_sha256": sha(seal_path), "target_receipt_sha256": {str(TARGETS / f"{c}.json"): sha(TARGETS / f"{c}.json") for c in sorted(set(x["case"] for x in access_log))}, "declaration_sha256": DECL_HASH})
    print(json.dumps({"summary": summary, "spleen_reproduction": results["spleen_reproduction"]}, indent=2), flush=True)


if __name__ == "__main__":
    import sys
    if len(sys.argv) != 2 or sys.argv[1] not in {"stageA", "stageB"}:
        raise SystemExit("usage: run_classwise.py stageA|stageB")
    stage_a() if sys.argv[1] == "stageA" else stage_b()
