"""Collect Round 24 N1 top-200 candidate patches, image-only.

The frozen Round 16 v2 distance and full-sort update functions are imported
verbatim. No labels are opened. Outputs live under round24 scratch, with one
atomic, resumable unit per outer fold and feature arm.
"""
from __future__ import annotations
import hashlib, json, os, shutil, time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
AUD = ROOT / "audit/round24"
SCR = Path.home() / "stego_scratch/round24"
OUT = SCR / "n1_candidates"
MAP_AUD = AUD / "candidate_cluster_maps"
PARTIAL_MAN = AUD / "CANDIDATE_CLUSTER_MAPS_PARTIAL_MANIFEST.json"
TRAIN_SEAL = AUD / "RUN24_TRAINING_SEAL.json"
CAP_SHA = "ac169a5e268f28f15744d67b5580eedea937ecd33ee16061bf73253a0fae6e63"
DECLS = {
    "DECLARED.md": "c3f66e864851f86cfba16de48fbedd9d2ae206e16c789affcc5b574736032037",
    "DECLARED_AMENDMENT_1.md": "c7ea01882e7f92d73a137d61014c65b68b3b04632940b110d080251c875d1e3b",
    "DECLARED_ADDENDUM_2.md": "571933fe15b967410418cfb788b972c481c00a46d3a222f3a8c585d7fe41b142",
    "DECLARED_ADDENDUM_3.md": "590a7e7d31d360e5b6e71a157e172dc7073886c19e49bfd938cf65a35431f21a",
}
SNAPS, KS = (0, 100, 200, 300, 500, 1000), (16, 32, 48)
START = time.monotonic()
INPUT_HASH_CACHE: dict[str, str] = {}

import sys
sys.path.insert(0, str(ROOT))
from audit.round24 import train as base
from audit.round16.stageA_v2.frozen_reuse import distances, update_nearest, REUSED


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def verified_sha(path: Path, expected: str | None = None) -> str:
    key = str(path)
    if key not in INPUT_HASH_CACHE:
        INPUT_HASH_CACHE[key] = sha(path)
    actual = INPUT_HASH_CACHE[key]
    if expected is not None and actual != expected:
        raise RuntimeError("input hash mismatch: " + key)
    return actual


def gate(unit: str) -> None:
    free = shutil.disk_usage(SCR).free / 2**30
    start_epoch = json.loads((SCR / "round24_session.json").read_text())["start_epoch"]
    elapsed = (time.time() - start_epoch) / 3600
    with (AUD / "RUN24_FREE_SPACE.jsonl").open("a") as f:
        f.write(json.dumps({"unit": "N1 candidates " + unit, "free_GiB": free,
                            "elapsed_wall_hours": elapsed, "labels_opened": 0,
                            "utc_epoch": time.time()}) + "\n")
    if free < 15:
        raise RuntimeError(f"STOP: scratch below 15 GiB before {unit}: {free:.3f}")
    if sha(AUD / "DECLARED_ADDENDUM_4.md") != CAP_SHA:
        raise RuntimeError("STOP: approved 48-hour cap addendum hash mismatch")
    if elapsed >= 48:
        raise RuntimeError(f"STOP: Round 24 48-hour cap reached before {unit}: {elapsed:.3f} h")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    gate("preflight")
    if sha(TRAIN_SEAL) != "79cd8fc66aa18992adcd540dc006e2c6e9af61ff41bde4aa6f139a8807e39f3d":
        raise RuntimeError("training seal mismatch")
    seal_data = json.loads(TRAIN_SEAL.read_text())
    if seal_data.get("labels_opened") != 0:
        raise RuntimeError("training seal records labels")
    sealed_heads = {(r["arm"], int(r["fold"]), int(r["batch"])): r
                    for r in seal_data["training_units"]}
    for name, expected in DECLS.items():
        if sha(AUD / name) != expected:
            raise RuntimeError("declaration changed: " + name)
    pmap = json.loads(PARTIAL_MAN.read_text())
    if pmap.get("stageA_complete") is not False or pmap.get("labels_opened") != 0:
        raise RuntimeError("cluster-map partial manifest invalid")
    dev = sorted(base.DEV)
    folds = base.folds
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.set_num_threads(2); torch.set_grad_enabled(False)
    cfg = json.loads((ROOT / "src_eagle/configs/ct_seed0_full.json").read_text())
    cfg["_root"] = str(ROOT)
    cfg["paths"]["backbone_folder"] = str(Path.home() / "stego_scratch/round16/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224")
    extractor = base.KeyExtractor(cfg, device=device)
    unit_index = []
    try:
        for fold in range(5):
            held = set(folds[str(fold)])
            fit_cases = sorted(set(dev) - held)
            for arm in ("W", "R"):
                gate(f"start fold={fold} arm={arm}")
                outfile = OUT / f"fold_{fold}_{arm}.npz"
                receipt = OUT / f"fold_{fold}_{arm}.json"
                side = OUT / f"fold_{fold}_{arm}.sha256"
                if outfile.exists() or receipt.exists() or side.exists():
                    if not (outfile.exists() and receipt.exists() and side.exists()):
                        raise RuntimeError("partial N1 unit exists; preserve and inspect: " + str(outfile))
                    old = json.loads(receipt.read_text())
                    claimed_receipt = old.pop("receipt_sha256", "")
                    actual_receipt = hashlib.sha256(json.dumps(old, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
                    if sha(outfile) != side.read_text().split()[0] or claimed_receipt != actual_receipt:
                        raise RuntimeError("N1 candidate unit hash mismatch: " + str(outfile))
                    if old.get("labels_opened") != 0 or old.get("training_cases") != fit_cases:
                        raise RuntimeError("N1 candidate unit provenance mismatch")
                    unit_index.append({"fold": fold, "arm": arm, "sha256": sha(outfile),
                                       "receipt_sha256": sha(receipt), "resumed": True})
                    continue

                fit_index_path = AUD / "candidate_fits" / f"fold_{fold}_{arm}_fit_index.json"
                fit_index = json.loads(fit_index_path.read_text())
                for pth, digest in fit_index["fits_sha256"].items():
                    if sha(Path(pth)) != digest:
                        raise RuntimeError("candidate fit mismatch: " + pth)
                fit_records = {}
                for fit_path in fit_index["fit_records"]:
                    fp = Path(fit_path)
                    fitrec = json.loads(fp.read_text())
                    fit_records[(int(fitrec["snapshot"]), int(fitrec["K"]))] = (fitrec, fp)
                centers = {}
                center_hashes = {}
                for batch in SNAPS:
                    for k in KS:
                        rec, fp = fit_records[(batch, k)]
                        cp = fp.with_name(f"K{k}_centers.npy")
                        if sha(cp) != rec["centers_sha256"]:
                            raise RuntimeError("center hash mismatch: " + str(cp))
                        a = np.load(cp, allow_pickle=False)
                        if a.shape != (k, 768) or a.dtype != np.float32:
                            raise RuntimeError("unexpected K-means centers: " + str(cp))
                        centers[(batch, k)] = a
                        center_hashes[f"{batch}:{k}"] = rec["centers_sha256"]

                nearest = {(b, k): [[] for _ in range(k)] for b in SNAPS for k in KS}
                slice_map = []
                global_slice = 0
                body_root = base.B if arm == "W" else base.R
                map_index_path = MAP_AUD / f"fold_{fold}_{arm}_cluster_map_index.json"
                map_unit = next(u for u in pmap["units"] if u["fold"] == fold and u["arm"] == arm)
                if sha(map_index_path) != map_unit["index_sha256"]:
                    raise RuntimeError("cluster map index mismatch")
                mi = json.loads(map_index_path.read_text())
                map_lookup = {(x["case"], int(x["snapshot"]), int(x["K"])): x for x in mi["maps"]}
                if len(map_lookup) != 128 * len(SNAPS) * len(KS):
                    raise RuntimeError("cluster map index incomplete")

                heads = {}
                for batch in SNAPS[1:]:
                    trec = sealed_heads[(arm, fold, batch)]
                    if verified_sha(Path(trec["checkpoint"])) != trec["checkpoint_sha256"]:
                        raise RuntimeError("head checkpoint hash mismatch")
                    for k in KS:
                        if fit_records[(batch, k)][0]["head_checkpoint_sha256"] != trec["checkpoint_sha256"]:
                            raise RuntimeError("candidate fit references a different head checkpoint")
                    ck = torch.load(Path(trec["checkpoint"]), map_location="cpu", weights_only=False)
                    model = base.ResidualHead().cpu().eval()
                    model.load_state_dict(ck["model"], strict=True)
                    heads[batch] = model.to(device)

                t0 = time.monotonic()
                for ci, case in enumerate(fit_cases, 1):
                    gate(f"fold={fold} arm={arm} case={case}")
                    meta, x = base.load_case(arm, case)
                    windows = base.ensure_windowed(case, meta)
                    body_path = body_root / f"{case}_body.npy"
                    body = np.load(body_path, mmap_mode="r", allow_pickle=False).astype(bool, copy=False)
                    if body.shape != (len(meta["z_indices"]), 784):
                        raise RuntimeError("body mask geometry mismatch: " + case)
                    boxes = meta["boxes"] if arm == "W" else meta["rectangles"]
                    n = len(meta["z_indices"])
                    body_refs = {x["body_sha256"] for x in map_lookup.values() if x["case"] == case}
                    if body_refs != {verified_sha(body_path)}:
                        raise RuntimeError("body-mask hash mismatch: " + case)
                    feature_path = body_root / f"{case}.npy"
                    if arm == "W":
                        expected_feature = base.BM["cases"][case]["output_sha256"][feature_path.name]
                    else:
                        expected_feature = meta["hashes"][feature_path.name]
                    feature_sha = verified_sha(feature_path, expected_feature)
                    image_path = base.SCR / "windowed_everythird" / f"{case}.npy"
                    image_sha = verified_sha(image_path)
                    row_start = global_slice
                    slice_map.extend([{"global_image_index": global_slice + row,
                                       "case": case, "slice_row": row,
                                       "z_index": int(meta["z_indices"][row])} for row in range(n)])
                    for r0 in range(0, n, 8):
                        gate(f"fold={fold} arm={arm} case={case} rows={r0}")
                        r1 = min(n, r0 + 8)
                        images=[]
                        for row in range(r0, r1):
                            im = np.asarray(windows[row], dtype=np.float32) / 65535.0
                            if arm == "W":
                                area = base.crop(im, boxes[row])
                            else:
                                y0, x0, y1, x1 = map(int, boxes[row])
                                area = im[y0:y1, x0:x1]
                            images.append(base.img_tensor(area))
                        t = torch.from_numpy(np.asarray(x[r0:r1], dtype=np.float32).reshape(-1, 28, 28, 768)
                                             .transpose(0, 3, 1, 2).copy()).to(device)
                        image_batch = torch.stack(images).to(device)
                        with torch.inference_mode():
                            keys = extractor(image_batch)
                            codes = {0: F.normalize(t, dim=1)}
                            for batch in SNAPS[1:]:
                                codes[batch] = heads[batch](t, keys)
                        body_batch = np.asarray(body[r0:r1], dtype=bool)
                        for batch in SNAPS:
                            flat_rows = codes[batch].detach().cpu().numpy().transpose(0, 2, 3, 1).reshape(-1, 768).astype(np.float32, copy=False)
                            for k in KS:
                                key = (batch, k)
                                d_all = distances(flat_rows, centers[key])
                                ids = d_all.argmin(1).astype(np.uint8).reshape(r1-r0, 784)
                                mrec = map_lookup[(case, batch, k)]
                                maparr = np.load(Path(mrec["map_path"]), mmap_mode="r", allow_pickle=False)
                                if not np.array_equal(ids, maparr[r0:r1]):
                                    raise RuntimeError(f"candidate distance/map mismatch {case}/{arm}/f{fold}/b{batch}/K{k}/row{r0}")
                                d_batch = d_all.reshape(r1-r0, 784, k)
                                for localrow in range(r1-r0):
                                    eligible = np.flatnonzero(body_batch[localrow])
                                    if len(eligible) == 0:
                                        continue
                                    for c in range(k):
                                        update_nearest(nearest[key], c, d_batch[localrow], eligible,
                                                       row_start + r0 + localrow)
                        del keys, codes, t, image_batch, images, flat_rows, d_all, d_batch, ids, maparr
                        print("N1_CANDIDATE_CASE", fold, arm, ci, len(fit_cases), case,
                              "rows", r0, r1, "elapsed_s", round(time.monotonic()-t0, 1),
                              "free_GiB", round(shutil.disk_usage(SCR).free/2**30, 2), flush=True)
                    global_slice += n

                payload = {}
                config_meta = {}
                for batch in SNAPS:
                    for k in KS:
                        key = (batch, k); rows = nearest[key]
                        if any(len(x) != 200 for x in rows):
                            raise RuntimeError(f"short N1 top-200 list in fold{fold}/{arm}/b{batch}/K{k}")
                        for c, seq in enumerate(rows):
                            if seq != sorted(seq)[:200]:
                                raise RuntimeError("N1 list is not sorted by the frozen tuple order")
                        stem = f"b{batch:04d}_K{k}"
                        payload[stem + "_distance"] = np.asarray([[x[0] for x in seq] for seq in rows], dtype=np.float64)
                        payload[stem + "_global_image_index"] = np.asarray([[x[1] for x in seq] for seq in rows], dtype=np.int32)
                        payload[stem + "_patch_index"] = np.asarray([[x[2] for x in seq] for seq in rows], dtype=np.int16)
                        config_meta[stem] = {"K": k, "snapshot": batch, "clusters": k,
                                             "candidate_count_each": 200,
                                             "rule": "all eligible body patches, frozen squared-Euclidean distance, tuple full-sort (distance, global image index, row-major patch), truncate 200"}

                tmp_npz = outfile.with_suffix(".npz.partial")
                with tmp_npz.open("wb") as f:
                    np.savez_compressed(f, **payload)
                os.replace(tmp_npz, outfile)
                record = {"schema": "Round24 N1 top-200 candidate lists; labels unopened",
                          "fold": fold, "feature_arm": arm, "training_cases": fit_cases,
                          "heldout_cases_excluded": sorted(held), "slice_map": slice_map,
                          "configurations": config_meta, "centers_sha256": center_hashes,
                          "fit_index_sha256": sha(fit_index_path), "cluster_map_index_sha256": sha(map_index_path),
                          "cluster_map_index_content_sha256": map_unit["index_sha256"],
                          "frozen_reuse": REUSED,
                          "features_sha256": {case: verified_sha(body_root / f"{case}.npy") for case in fit_cases},
                          "body_mask_sha256": {case: verified_sha(body_root / f"{case}_body.npy") for case in fit_cases},
                          "windowed_images_sha256": {case: verified_sha(base.SCR / "windowed_everythird" / f"{case}.npy") for case in fit_cases},
                          "seconds": time.monotonic() - t0, "labels_opened": 0,
                          "test_features_opened": 0, "mri_opened": 0}
                record["candidate_npz_sha256"] = sha(outfile)
                record["receipt_sha256"] = hashlib.sha256(json.dumps(record, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
                tmp_json = receipt.with_suffix(".json.partial")
                tmp_json.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
                os.replace(tmp_json, receipt)
                side.write_text(record["candidate_npz_sha256"] + "  " + outfile.name + "\n")
                unit_index.append({"fold": fold, "arm": arm, "candidate_npz_sha256": record["candidate_npz_sha256"],
                                   "receipt_sha256": sha(receipt), "seconds": record["seconds"], "resumed": False})
                print("N1_CANDIDATES_UNIT_SEALED", fold, arm, record["candidate_npz_sha256"],
                      "seconds", round(record["seconds"],1), flush=True)
    finally:
        extractor.close()

    manifest = {"schema": "Round24 partial N1 candidate manifest; image-only; not Stage A seal",
                "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "units": unit_index, "unit_count": len(unit_index),
                "labels_opened": 0, "test_features_opened": 0, "mri_opened": 0,
                "stageA_complete": False, "stageB_started": False,
                "declarations_sha256": {k: sha(AUD / k) for k in DECLS},
                "cap_addendum_sha256": sha(AUD / "DECLARED_ADDENDUM_4.md"),
                "elapsed_script_seconds": time.monotonic() - START,
                "scratch_free_GiB": shutil.disk_usage(SCR).free / 2**30}
    out = AUD / "N1_CANDIDATES_PARTIAL_MANIFEST.json"
    tmp = out.with_suffix(".json.partial")
    tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, out)
    (AUD / "N1_CANDIDATES_PARTIAL_MANIFEST.sha256").write_text(sha(out) + "  " + out.name + "\n")
    print("N1_CANDIDATES_PARTIAL_MANIFEST", sha(out), "units", len(unit_index), flush=True)


if __name__ == "__main__":
    main()
