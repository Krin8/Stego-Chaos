"""Image-only Round 24 candidate cluster maps for one fold/feature arm.

Writes large maps under ~/stego_scratch/round24. No labels are read.
"""
from __future__ import annotations
import argparse, hashlib, json, os, shutil, time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT_FOR_IMPORT = Path(__file__).resolve().parents[2]
import sys
sys.path.insert(0, str(ROOT_FOR_IMPORT))
from audit.round24 import train as base

ROOT, AUD, SCR = base.ROOT, base.AUD, base.SCR
SEAL_PATH = AUD / "RUN24_TRAINING_SEAL.json"
SEAL_SHA = "79cd8fc66aa18992adcd540dc006e2c6e9af61ff41bde4aa6f139a8807e39f3d"
DECLARATIONS = {
    "DECLARED.md": "c3f66e864851f86cfba16de48fbedd9d2ae206e16c789affcc5b574736032037",
    "DECLARED_AMENDMENT_1.md": "c7ea01882e7f92d73a137d61014c65b68b3b04632940b110d080251c875d1e3b",
    "DECLARED_ADDENDUM_2.md": "571933fe15b967410418cfb788b972c481c00a46d3a222f3a8c585d7fe41b142",
    "DECLARED_ADDENDUM_3.md": "590a7e7d31d360e5b6e71a157e172dc7073886c19e49bfd938cf65a35431f21a",
}
SNAPS, KS = (0, 100, 200, 300, 500, 1000), (16, 32, 48)
FIT_ROOT = SCR / "candidate_fits"
OUT = SCR / "candidate_cluster_maps"
AUD_OUT = AUD / "candidate_cluster_maps"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def gate(unit: str) -> float:
    free = shutil.disk_usage(SCR).free / 2**30
    elapsed = (time.time() - json.loads((SCR / "round24_session.json").read_text())["start_epoch"]) / 3600
    row = {"unit": "candidate maps " + unit, "free_GiB": free,
           "elapsed_wall_hours": elapsed, "utc_epoch": time.time(), "labels_opened": 0}
    with (AUD / "RUN24_FREE_SPACE.jsonl").open("a") as f:
        f.write(json.dumps(row) + "\n")
    if free < 15:
        raise RuntimeError(f"STOP: scratch below 15 GiB before {unit}: {free:.3f}")
    if elapsed >= 24:
        raise RuntimeError(f"STOP: Round 24 24-hour cap reached before {unit}: {elapsed:.3f} h")
    return free


def verify_contract() -> dict:
    if sha(SEAL_PATH) != SEAL_SHA:
        raise RuntimeError("training seal hash mismatch")
    for name, expected in DECLARATIONS.items():
        if sha(AUD / name) != expected:
            raise RuntimeError("declaration hash mismatch: " + name)
    seal = json.loads(SEAL_PATH.read_text())
    if seal.get("labels_opened") != 0 or len(seal.get("training_units", [])) != 60:
        raise RuntimeError("training seal does not match declared seed-0 runs")
    for unit in seal["training_units"]:
        if sha(Path(unit["checkpoint"])) != unit["checkpoint_sha256"]:
            raise RuntimeError("checkpoint hash mismatch: " + unit["checkpoint"])
        if sha(Path(unit["sidecar"])) != unit["sidecar_sha256"]:
            raise RuntimeError("checkpoint sidecar hash mismatch: " + unit["sidecar"])
    return seal


def fit_index(arm: str, fold: int) -> dict:
    path = AUD / "candidate_fits" / f"fold_{fold}_{arm}_fit_index.json"
    d = json.loads(path.read_text())
    for filename, digest in d["fits_sha256"].items():
        if sha(Path(filename)) != digest:
            raise RuntimeError("candidate K-means fit hash mismatch: " + filename)
    return d


def load_heads(arm: str, fold: int, seal: dict, device: str):
    rows = {(r["arm"], r["fold"], r["batch"]): r for r in seal["training_units"]}
    heads, head_hashes = {}, {}
    for batch in SNAPS:
        rec = rows[(arm, fold, batch)]
        p = Path(rec["checkpoint"])
        ck = torch.load(p, map_location="cpu", weights_only=False)
        model = base.ResidualHead().cpu().eval()
        model.load_state_dict(ck["model"], strict=True)
        heads[batch] = model.to(device)
        head_hashes[batch] = rec["checkpoint_sha256"]
    return heads, head_hashes


def load_centers(arm: str, fold: int):
    centers, meta = {}, {}
    for batch in SNAPS:
        for k in KS:
            p = FIT_ROOT / f"fold_{fold}" / arm / f"batch{batch:04d}" / f"K{k}_centers.npy"
            recp = p.with_name(f"K{k}_fit.json")
            rec = json.loads(recp.read_text())
            if sha(p) != rec["centers_sha256"]:
                raise RuntimeError("center hash mismatch: " + str(p))
            a = np.load(p, allow_pickle=False)
            if a.shape != (k, 768) or a.dtype != np.float32:
                raise RuntimeError("unexpected center array: " + str(p))
            centers[(batch, k)] = a
            meta[(batch, k)] = {"centers_path": str(p), "centers_sha256": rec["centers_sha256"],
                                "temperature": float(rec["temperature"]), "fit_record_sha256": sha(recp)}
    return centers, meta


def kmeans_assign(x: np.ndarray, c: np.ndarray, *, return_distances: bool = False):
    xx = np.sum(x * x, axis=1, keepdims=True)
    cc = np.sum(c * c, axis=1)[None, :]
    d = np.maximum(0.0, xx + cc - 2.0 * (x @ c.T))
    assignments = np.argmin(d, axis=1).astype(np.uint8)
    if return_distances:
        return assignments, d
    return assignments


def run(arm: str, fold: int, batch_size: int = 8):
    gate(f"start {arm} fold {fold}")
    seal = verify_contract()
    fidx = fit_index(arm, fold)
    if fidx.get("labels_opened") != 0 or len(fidx.get("fit_records", [])) != 18:
        raise RuntimeError("candidate fit index incomplete or nonzero labels")
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.set_num_threads(2)
    torch.set_grad_enabled(False)
    heads, head_hashes = load_heads(arm, fold, seal, device)
    centers, center_meta = load_centers(arm, fold)
    cfg = json.loads((ROOT / "src_eagle/configs/ct_seed0_full.json").read_text())
    cfg["_root"] = str(ROOT)
    cfg["paths"]["backbone_folder"] = str(Path.home() / "stego_scratch/round16/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224")
    extractor = base.KeyExtractor(cfg, device=device)
    fold_dir = OUT / f"fold_{fold}" / arm
    fold_dir.mkdir(parents=True, exist_ok=True)
    records = []
    started = time.monotonic()
    try:
        for ci, case in enumerate(sorted(base.DEV)):
            gate(f"case {arm}/fold{fold}/{case}")
            meta, x = base.load_case(arm, case)
            windows = base.ensure_windowed(case, meta)
            n = len(meta["z_indices"])
            body_root = base.B if arm == "W" else base.R
            body_path = body_root / f"{case}_body.npy"
            body = np.load(body_path, mmap_mode="r", allow_pickle=False)
            if body.shape != (n, 784):
                raise RuntimeError(f"body grid mismatch: {case} {body.shape}")
            if arm == "W":
                boxes = meta["boxes"]
            else:
                boxes = meta["rectangles"]
            # One resumable per-case group contains all 18 declared cluster maps.
            case_dir = fold_dir / case
            case_dir.mkdir(parents=True, exist_ok=True)
            done = True
            for b in SNAPS:
                for k in KS:
                    p = case_dir / f"batch{b:04d}_K{k}.npy"
                    q = p.with_suffix(".json")
                    if not p.exists() or not q.exists():
                        done = False
                    elif sha(p) != json.loads(q.read_text()).get("sha256"):
                        raise RuntimeError("existing candidate map hash mismatch: " + str(p))
            if done:
                for b in SNAPS:
                    for k in KS:
                        p = case_dir / f"batch{b:04d}_K{k}.npy"
                        q = p.with_suffix(".json")
                        records.append(json.loads(q.read_text()))
                continue
            for b in SNAPS:
                for k in KS:
                    p = case_dir / f"batch{b:04d}_K{k}.npy"
                    q = p.with_suffix(".json")
                    if p.exists() and q.exists():
                        records.append(json.loads(q.read_text()))

            tmp_arrays = {}
            finals = {}
            for b in SNAPS:
                for k in KS:
                    p = case_dir / f"batch{b:04d}_K{k}.npy"
                    if p.exists() and p.with_suffix(".json").exists():
                        continue
                    part = p.with_suffix(".npy.partial")
                    tmp_arrays[(b, k)] = np.lib.format.open_memmap(part, mode="w+", dtype=np.uint8,
                                                                 shape=(n, 784))
                    finals[(b, k)] = p
            for r0 in range(0, n, batch_size):
                gate(f"inference {arm}/fold{fold}/{case}/rows{r0}")
                r1 = min(n, r0 + batch_size)
                ims, toks = [], []
                for row in range(r0, r1):
                    im = np.asarray(windows[row], dtype=np.float32) / 65535.0
                    if arm == "W":
                        area = base.crop(im, boxes[row])
                    else:
                        y, xx, yy, xr = boxes[row]
                        area = im[y:yy, xx:xr]
                    ims.append(base.img_tensor(area))
                    toks.append(np.asarray(x[row], dtype=np.float32).reshape(28, 28, 768).transpose(2, 0, 1).copy())
                images = torch.stack(ims).to(device)
                t = torch.from_numpy(np.stack(toks)).to(device)
                with torch.inference_mode():
                    keys = extractor(images)
                    codes = {}
                    for b in SNAPS:
                        codes[b] = (F.normalize(t, dim=1) if b == 0 else heads[b](t, keys)).detach().cpu().numpy()
                body_rows = np.asarray(body[r0:r1], dtype=bool)
                for b in SNAPS:
                    flat = codes[b].transpose(0, 2, 3, 1).reshape(-1, 768).astype(np.float32, copy=False)
                    for k in KS:
                        a = kmeans_assign(flat, centers[(b, k)])
                        a = a.reshape(r1 - r0, 784)
                        # Body is retained as a separate input to later scoring; cluster IDs remain total-grid IDs.
                        if (b, k) in tmp_arrays:
                            tmp_arrays[(b, k)][r0:r1] = a
                del images, t, keys, codes, ims, toks
            for (b, k), arr in tmp_arrays.items():
                arr.flush(); del arr
                p = finals[(b, k)]; part = p.with_suffix(".npy.partial")
                os.replace(part, p)
                rec = {"case": case, "arm": arm, "fold": fold, "snapshot": b, "K": k,
                       "shape": [n, 28, 28], "dtype": "uint8", "z_indices": meta["z_indices"],
                       "feature_sha256": sha((base.B if arm == "W" else base.R) / f"{case}.npy"),
                       "body_sha256": sha(body_path), "center_sha256": center_meta[(b, k)]["centers_sha256"],
                       "checkpoint_sha256": head_hashes[b], "map_path": str(p), "sha256": sha(p),
                       "labels_opened": 0}
                jp = p.with_suffix(".json")
                jp.write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n")
                records.append(rec)
            print("CASE_CLUSTER_MAPS_DONE", arm, fold, ci + 1, len(base.DEV), case,
                  "elapsed_h", round((time.monotonic() - started) / 3600, 3),
                  "free_GiB", round(shutil.disk_usage(SCR).free / 2**30, 2), flush=True)
        index = {"arm": arm, "fold": fold, "case_count": len(base.DEV), "map_count": len(records),
                 "snapshots": list(SNAPS), "K_values": list(KS), "training_seal_sha256": SEAL_SHA,
                 "candidate_fit_index_sha256": sha(AUD / "candidate_fits" / f"fold_{fold}_{arm}_fit_index.json"),
                 "elapsed_seconds": time.monotonic() - started, "labels_opened": 0,
                 "maps": records}
        out = AUD_OUT / f"fold_{fold}_{arm}_cluster_map_index.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        part = out.with_suffix(".json.partial")
        part.write_text(json.dumps(index, indent=2, sort_keys=True) + "\n")
        os.replace(part, out)
        print("FOLD_ARM_CLUSTER_MAPS_COMPLETE", arm, fold, "maps", len(records),
              "index_sha256", sha(out), "elapsed_h", round((time.monotonic() - started) / 3600, 3), flush=True)
    finally:
        extractor.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=("W", "R"))
    parser.add_argument("--fold", type=int, choices=range(5))
    parser.add_argument("--all", action="store_true", help="run remaining arm/fold units in stable order")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    if args.all:
        for fid in range(5):
            for arm in ("W", "R"):
                index = AUD_OUT / f"fold_{fid}_{arm}_cluster_map_index.json"
                if index.exists():
                    rec = json.loads(index.read_text())
                    if rec.get("map_count") == len(base.DEV) * len(SNAPS) * len(KS) and all(
                        sha(Path(row["map_path"])) == row["sha256"] for row in rec["maps"]
                    ):
                        continue
                    raise RuntimeError("existing fold-arm map index is incomplete or corrupt: " + str(index))
                run(arm, fid, args.batch_size)
    else:
        if args.arm is None or args.fold is None:
            parser.error("--arm and --fold are required unless --all is used")
        run(args.arm, args.fold, args.batch_size)
