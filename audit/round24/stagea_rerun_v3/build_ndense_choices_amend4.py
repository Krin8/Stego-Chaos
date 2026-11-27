"""Image-only N-dense cluster naming choices for Round 24.

Uses the already sealed Round 19 D1-shift soft maps at each fold's frozen
Round 19 scale, pools them to the Round 24 W/R cluster grids, and averages
organ probabilities over body patches in the outer-training cases only.
No labels are opened.
"""
from __future__ import annotations
import hashlib, json, os, shutil, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from audit.round24 import train as base
from audit.round18 import rendering
import numpy as np

AUD = ROOT / "audit/round24"
SCR = Path.home() / "stego_scratch/round24"
MAP_AUD = AUD / "stagea_rerun_v3/candidate_cluster_maps"
MAP_SCR = SCR / "stagea_rerun_v3/candidate_cluster_maps"
R19_SCR = Path.home() / "stego_scratch/round19/candidates_v2"
R18_SCR = Path.home() / "stego_scratch/round18/dense_v2/receipts"
R19_MAN = ROOT / "audit/round19/CANDIDATE_MANIFEST_V2.json"
R19_MAN_SHA = ROOT / "audit/round19/CANDIDATE_MANIFEST_V2.sha256"
R18_MAN = ROOT / "audit/round18/DENSE_V2_MANIFEST.json"
PARTIAL_MAN = AUD / "stagea_rerun_v3/ROUND24_AMENDMENT_4_HARD_MAPS_PARTIAL_MANIFEST.json"
TRAIN_SEAL_SHA = "79cd8fc66aa18992adcd540dc006e2c6e9af61ff41bde4aa6f139a8807e39f3d"
CAP_AMEND_SHA = "ac169a5e268f28f15744d67b5580eedea937ecd33ee16061bf73253a0fae6e63"
CAP_HOURS = 40
DECLS = {
    "DECLARED.md": "c3f66e864851f86cfba16de48fbedd9d2ae206e16c789affcc5b574736032037",
    "DECLARED_AMENDMENT_1.md": "c7ea01882e7f92d73a137d61014c65b68b3b04632940b110d080251c875d1e3b",
    "DECLARED_ADDENDUM_2.md": "571933fe15b967410418cfb788b972c481c00a46d3a222f3a8c585d7fe41b142",
    "DECLARED_ADDENDUM_3.md": "590a7e7d31d360e5b6e71a157e172dc7073886c19e49bfd938cf65a35431f21a",
}
DECLS.update({
    "DECLARED_AMENDMENT_4.md": "372353960c5a2d4b2bf05b096d6c3e8c72cd86d102bb202a3987d9b801ccb91f",
    "DECLARED_AMENDMENT_4_EXECUTION.md": "58f3b1f4044c4f3210e6d740ce31307264b9e6ea2d5d4414ba74123b7e99a694",
    "DECLARED_AMENDMENT_2.md": "dadd9420958f8b2a23560ed75fc993289bb0a3548dd003afc8fcc2dfc7c575f7",
    "DECLARED_AMENDMENT_3.md": "d6f91d328b6e9ea77487ae44ff9ec6a7aa98543f27b00fbbeb73c2f07dc34a1a",
})
SNAPS, KS = (0, 100, 200, 300, 500, 1000), (16, 32, 48)
START = time.monotonic()
BODY_HASHES: dict[tuple[str, str], str] = {}


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def gate(label: str) -> float:
    free = shutil.disk_usage(SCR).free / 2**30
    elapsed = (time.time() - json.loads((AUD/'stagea_rerun_v3/RESTART_BUDGET.json').read_text())["start_epoch"]) / 3600
    with (AUD / "stagea_rerun_v3/RUN24_FREE_SPACE.jsonl").open("a") as f:
        f.write(json.dumps({"unit": "N-dense " + label, "free_GiB": free,
                            "elapsed_wall_hours": elapsed, "labels_opened": 0,
                            "utc_epoch": time.time()}) + "\n")
    if free < 15:
        raise RuntimeError(f"STOP scratch below 15 GiB before {label}: {free:.3f}")
    if sha(AUD / "DECLARED_ADDENDUM_4.md") != CAP_AMEND_SHA:
        raise RuntimeError("Round 24 user-approved cap amendment hash mismatch")
    for name, digest in DECLS.items():
        if sha(AUD / name) != digest:
            raise RuntimeError("declaration hash mismatch: " + name)
    if elapsed >= CAP_HOURS:
        raise RuntimeError(f"STOP Round 24 cap reached before {label}: {elapsed:.3f} h")
    return free


def roi_pool(native: np.ndarray, rect: list[int]) -> np.ndarray:
    """Average native pixel-centre probabilities over the 28x28 ROI footprints."""
    y0, x0, y1, x1 = map(int, rect)
    h, w = y1 - y0, x1 - x0
    if h <= 0 or w <= 0:
        raise RuntimeError(f"invalid ROI rectangle {rect}")
    yy = np.floor((np.arange(y0, y1, dtype=np.float64) + 0.5 - y0) * 28 / h).astype(np.int64)
    xx = np.floor((np.arange(x0, x1, dtype=np.float64) + 0.5 - x0) * 28 / w).astype(np.int64)
    yy = np.clip(yy, 0, 27); xx = np.clip(xx, 0, 27)
    cell = (yy[:, None] * 28 + xx[None, :]).ravel()
    count = np.bincount(cell, minlength=784).astype(np.float64)
    if np.any(count == 0):
        raise RuntimeError(f"empty native-pixel footprint in ROI {rect}")
    out = np.empty((784, native.shape[-1]), np.float32)
    view = native[y0:y1, x0:x1]
    for ch in range(native.shape[-1]):
        sums = np.bincount(cell, weights=view[..., ch].ravel().astype(np.float64), minlength=784)
        out[:, ch] = (sums / count).astype(np.float32)
    return out


def whole_pool(grid: np.ndarray) -> np.ndarray:
    n = grid.shape[0]
    return grid.reshape(n, 28, 2, 28, 2, 2).mean(axis=(2, 4)).reshape(n, 784, 2).astype(np.float32)


def main() -> None:
    gate("preflight")
    training_seal = AUD / "RUN24_TRAINING_SEAL.json"
    if sha(training_seal) != TRAIN_SEAL_SHA:
        raise RuntimeError("Round 24 training seal mismatch")
    for n, expected in DECLS.items():
        if sha(AUD / n) != expected:
            raise RuntimeError("Round 24 declaration hash mismatch: " + n)
    if sha(R19_MAN) != R19_MAN_SHA.read_text().split()[0]:
        raise RuntimeError("Round 19 candidate manifest sidecar mismatch")
    r19 = json.loads(R19_MAN.read_text())
    r18 = json.loads(R18_MAN.read_text())
    pmap = json.loads(PARTIAL_MAN.read_text())
    if sha(PARTIAL_MAN) != (AUD / "stagea_rerun_v3/ROUND24_AMENDMENT_4_HARD_MAPS_PARTIAL_MANIFEST.json.sha256").read_text().split()[0]:
        raise RuntimeError("Amendment-4 hard-map manifest hash mismatch")
    if r19.get("labels_opened") != 0 or r19.get("TEST") != 0 or r19.get("MRI") != 0:
        raise RuntimeError("Round 19 dense candidate provenance restriction failed")
    if r18.get("labels_opened") != 0 or r18.get("test_features_opened", 0) != 0 or r18.get("mri_opened") != 0:
        raise RuntimeError("Round 18 dense metadata provenance restriction failed")
    if pmap.get("stageA_complete") is not False or pmap.get("labels_opened") != 0:
        raise RuntimeError("Round 24 cluster maps are not the expected partial image-only seal")
    folds = base.folds
    dev = sorted(base.DEV)
    if set(dev) != set(r19["units"]) or len(dev) != 128:
        raise RuntimeError("Round 19 D1-shift maps do not cover the 128 Round 24 DEV cases")

    fold_settings = {}
    for fold in range(5):
        selp = ROOT / f"audit/round19/selections/fold_{fold}.json"
        side = selp.with_suffix(".sha256")
        if not side.exists() or sha(selp) != side.read_text().split()[0]:
            raise RuntimeError(f"Round 19 fold-{fold} selection hash mismatch")
        sel = json.loads(selp.read_text())["selected"]["D1-shift"]
        if float(sel["scale"]) != 0.35:
            raise RuntimeError(f"Round 19 fold-{fold} D1-shift scale is not the declared current-fold scale")
        fold_settings[fold] = {"arm": "D1-shift", "scale": 0.35,
                               "liver_threshold": float(sel["organs"]["liver"]["threshold"]),
                               "spleen_threshold": float(sel["organs"]["spleen"]["threshold"]),
                               "selection_sha256": sha(selp)}

    # Verify round-18 geometry receipts and Round-19 probabilities, without opening any label member.
    candidate_meta = {}
    for case in dev:
        gate("verify candidate " + case)
        r19_receipt = R19_SCR / (case + ".json")
        r19_arr = R19_SCR / (case + ".npy")
        if sha(r19_receipt) != r19["units"][case]:
            raise RuntimeError("Round 19 receipt mismatch: " + case)
        rr = json.loads(r19_receipt.read_text())
        if sha(r19_arr) != rr["sha256"]:
            raise RuntimeError("Round 19 probability cache mismatch: " + case)
        if rr.get("scales") != [0.25, 0.35, 0.5, 0.7, 1.0]:
            raise RuntimeError("unexpected Round 19 scale grid: " + case)
        r18_receipt = R18_SCR / (case + ".json")
        if sha(r18_receipt) != r18["receipts"][case + ".json"]:
            raise RuntimeError("Round 18 geometry receipt mismatch: " + case)
        r8 = json.loads(r18_receipt.read_text())
        if r8.get("labels_opened") != 0 or rr["z_indices"] != r8["z_indices"] or rr["image_sha256"] != r8["image_sha256"]:
            raise RuntimeError("Round 18/19 image geometry or provenance mismatch: " + case)
        if rr["boxes"] != r8["whole_boxes"]:
            raise RuntimeError("Round 19 whole crop boxes mismatch Round 18 geometry: " + case)
        arr = np.load(r19_arr, mmap_mode="r", allow_pickle=False)
        expected_shape = (5, len(rr["z_indices"]), 56, 56, 2)
        if arr.shape != expected_shape or arr.dtype != np.float32:
            raise RuntimeError(f"unexpected Round 19 candidate shape/dtype {case}: {arr.shape}/{arr.dtype}")
        # Validate per-case map/body metadata against the image-only map indexes.
        candidate_meta[case] = {"r19_array": r19_arr, "r19_receipt": rr,
                                "r18_rectangles": r8["roi_rectangles"],
                                "whole_boxes": r8["whole_boxes"], "z_indices": rr["z_indices"]}

    fold_arm_indexes = {}
    for fold in range(5):
        for arm in ("W", "R"):
            ix = MAP_AUD / f"fold_{fold}_{arm}_cluster_map_index.json"
            unit = next((u for u in pmap["units"] if u["fold"] == fold and u["arm"] == arm), None)
            if unit is None or sha(ix) != unit["index_sha256"]:
                raise RuntimeError(f"Round 24 cluster map index mismatch fold={fold} arm={arm}")
            data = json.loads(ix.read_text())
            lookup = {}
            for rec in data["maps"]:
                lookup[(rec["case"], int(rec["snapshot"]), int(rec["K"]))] = rec
            if len(lookup) != 128 * 6 * 3:
                raise RuntimeError(f"incomplete cluster map index fold={fold} arm={arm}")
            fold_arm_indexes[(fold, arm)] = lookup

    outputs = []
    # Each fold/arm is independently resumable and sealed; only its fit cases contribute.
    for fold in range(5):
        heldout = set(folds[str(fold)])
        train_cases = sorted(set(dev) - heldout)
        for arm in ("W", "R"):
            gate(f"start fold={fold} arm={arm}")
            out = AUD / "stagea_rerun_v3/n_dense_choices_amend4" / f"fold_{fold}_{arm}.json"
            if out.exists():
                old = json.loads(out.read_text())
                side = out.with_suffix(".sha256")
                side_hash = side.read_text().split()[0] if side.exists() else ""
                if (sha(out) == side_hash and
                    old.get("input_hashes", {}).get("training_seal") == TRAIN_SEAL_SHA and
                    old.get("labels_opened") == 0):
                    outputs.append({"path": str(out), "sha256": sha(out), "fold": fold, "arm": arm,
                                    "choice_count": len(old["choices"])})
                    continue
                raise RuntimeError("existing N-dense unit has mismatched provenance: " + str(out))

            accum = {(b, k): {"count": np.zeros(k, np.int64), "sum": np.zeros((k, 2), np.float64)}
                     for b in SNAPS for k in KS}
            index = fold_arm_indexes[(fold, arm)]
            body_root = base.B if arm == "W" else base.R
            for ci, case in enumerate(train_cases, 1):
                gate(f"fold={fold} arm={arm} case={case}")
                meta = candidate_meta[case]
                r19arr = np.load(meta["r19_array"], mmap_mode="r", allow_pickle=False)
                soft56 = np.asarray(r19arr[1], dtype=np.float32)  # Round 19 selected D1-shift scale 0.35.
                if arm == "W":
                    soft28 = whole_pool(soft56)
                else:
                    soft28 = np.empty((len(soft56), 784, 2), np.float32)
                    for row in range(len(soft56)):
                        geom = {"box": meta["whole_boxes"][row], "shape": [512, 512]}
                        # The frozen inverse-shift function accepts one HxW
                        # probability channel; invert each organ channel with
                        # that exact implementation, then restore HxWx2.
                        native = np.stack([
                            rendering.inverse_shift(soft56[row, :, :, ch].copy(), geom, 448)
                            for ch in range(2)
                        ], axis=-1)
                        soft28[row] = roi_pool(native, meta["r18_rectangles"][row])
                body_path = body_root / f"{case}_body.npy"
                body_digest = sha(body_path)
                cache_key = (arm, case)
                if cache_key not in BODY_HASHES:
                    # All 18 map records for this case/fold/arm must cite the same verified body mask.
                    cited = {index[(case, b, k)]["body_sha256"] for b in SNAPS for k in KS}
                    if cited != {body_digest}:
                        raise RuntimeError(f"body mask hash mismatch {case} {arm} fold {fold}")
                    BODY_HASHES[cache_key] = body_digest
                body = np.load(body_path, mmap_mode="r", allow_pickle=False).astype(bool, copy=False)
                if body.shape != (len(soft28), 784):
                    raise RuntimeError(f"body grid shape mismatch {case}/{arm}")
                for b in SNAPS:
                    for k in KS:
                        rec = index[(case, b, k)]
                        pred_path = Path(rec["map_path"])
                        pred = np.load(pred_path, mmap_mode="r", allow_pickle=False)
                        if pred.shape != body.shape or pred.dtype != np.uint8:
                            raise RuntimeError(f"cluster map shape/dtype mismatch {pred_path}")
                        v = body
                        ids = np.asarray(pred[v], dtype=np.int64)
                        s = accum[(b, k)]
                        s["count"] += np.bincount(ids, minlength=k)
                        for org in range(2):
                            weights = soft28[..., org][v].astype(np.float64, copy=False)
                            s["sum"][:, org] += np.bincount(ids, weights=weights, minlength=k)
                print("N_DENSE_CASE", fold, arm, ci, len(train_cases), case, flush=True)

            choices = []
            for b in SNAPS:
                for k in KS:
                    s = accum[(b, k)]
                    means = np.divide(s["sum"], s["count"][:, None], out=np.zeros_like(s["sum"]),
                                      where=s["count"][:, None] > 0)
                    row = {"snapshot": b, "K": k, "eligible_body_patch_counts": s["count"].tolist(),
                           "cluster_mean_organ_probability": means.tolist(), "organs": {}}
                    for oi, organ in enumerate(("liver", "spleen")):
                        order = np.lexsort((np.arange(k), -means[:, oi]))
                        row["organs"][organ] = {"selected_cluster": int(order[0]),
                            "top3": [{"cluster": int(c), "mean_probability": float(means[c, oi]),
                                      "body_patch_count": int(s["count"][c])} for c in order[:3]],
                            "abstains": False}
                    choices.append(row)
            result = {"schema": "Round24 N-dense image-only naming choices",
                "fold": fold, "feature_arm": arm, "training_cases": train_cases,
                "heldout_cases_excluded_from_naming": sorted(heldout),
                "configurations": len(choices), "choices": choices,
                "dense_source": "Round19 fold-specific selected D1-shift maps at scale 0.35; prior label-assisted selection is disclosed",
                "pooling": "W: arithmetic mean of each 2x2 block of the 56x56 map; R: frozen inverse_shift to native 512x512, then average native pixel-centre probabilities within each 28x28 ROI footprint",
                "cluster_score": "mean softmax organ probability over body patches assigned to each cluster in outer-training images; highest score, tie lowest cluster ID",
                "input_hashes": {"training_seal": TRAIN_SEAL_SHA,
                    "round19_candidate_manifest": sha(R19_MAN), "round18_dense_manifest": sha(R18_MAN),
                    "round24_cluster_map_manifest": sha(PARTIAL_MAN),
                    "cluster_map_index": sha(MAP_AUD / f"fold_{fold}_{arm}_cluster_map_index.json"),
                    "round19_selection": sha(ROOT / f"audit/round19/selections/fold_{fold}.json"),
                    "naming_source": sha(Path(__file__)), "inverse_shift_source": sha(ROOT / "audit/round9/v31.py")},
                "labels_opened": 0, "test_features_opened": 0, "mri_accessed": 0,
                "seconds": time.monotonic() - START, "scratch_free_GiB": shutil.disk_usage(SCR).free / 2**30}
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_suffix(".json.partial")
            tmp.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
            os.replace(tmp, out)
            outsha = sha(out)
            (out.with_suffix(".sha256")).write_text(outsha + "  " + out.name + "\n")
            outputs.append({"path": str(out), "sha256": outsha, "fold": fold, "arm": arm,
                            "choice_count": len(choices)})
            print("N_DENSE_UNIT_SEALED", fold, arm, outsha, "free_GiB", round(shutil.disk_usage(SCR).free / 2**30, 2), flush=True)

    manifest = {"schema": "Round24 partial image-only N-dense naming manifest; not the Stage A seal",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "units": outputs,
        "unit_count": len(outputs), "choice_count": sum(x["choice_count"] for x in outputs),
        "labels_opened": 0, "test_features_opened": 0, "mri_accessed": 0,
        "stageA_complete": False, "stageB_started": False,
        "training_seal_sha256": TRAIN_SEAL_SHA, "scratch_free_GiB": shutil.disk_usage(SCR).free / 2**30}
    mp = AUD / "stagea_rerun_v3/N_DENSE_CHOICES_AMEND4_PARTIAL_MANIFEST.json"
    tmp = mp.with_suffix(".json.partial"); tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n"); os.replace(tmp, mp)
    (AUD / "stagea_rerun_v3/N_DENSE_CHOICES_AMEND4_PARTIAL_MANIFEST.sha256").write_text(sha(mp) + "  " + mp.name + "\n")
    print("N_DENSE_PARTIAL_MANIFEST", sha(mp), "units", len(outputs), "choices", manifest["choice_count"], flush=True)


if __name__ == "__main__":
    main()
