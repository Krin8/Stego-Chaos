"""Image-only Round 24 N1 crop embeddings; resumable per fold/arm."""
from __future__ import annotations
import ast, hashlib, json, os, shutil, time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torchvision.transforms import functional as TF, InterpolationMode

ROOT = Path(__file__).resolve().parents[2]
AUD = ROOT / "audit/round24"
SCR = Path.home() / "stego_scratch/round24"
SRC = ROOT / "audit/final_pipeline_n3/segment_ct.py"
TEXT = ROOT / "audit/naming/text_embeddings.npy"
TEXT_MANIFEST = ROOT / "audit/naming/stageA_manifest.json"
PROMPT_CONTRACT = ROOT / "audit/round16/stageA_sealed/naming/prompt_contract.json"
OUT = SCR / "n1_image_embeddings"
IN = SCR / "n1_candidates"
CAP_SHA = "ac169a5e268f28f15744d67b5580eedea937ecd33ee16061bf73253a0fae6e63"
EXPECTED_TEXT_SHA = "99a139219c56eb8d162404c74bfb5cf5d56323c942badf58040585809141b7f2"
DECLS = {
    "DECLARED.md": "c3f66e864851f86cfba16de48fbedd9d2ae206e16c789affcc5b574736032037",
    "DECLARED_AMENDMENT_1.md": "c7ea01882e7f92d73a137d61014c65b68b3b04632940b110d080251c875d1e3b",
    "DECLARED_ADDENDUM_2.md": "571933fe15b967410418cfb788b972c481c00a46d3a222f3a8c585d7fe41b142",
    "DECLARED_ADDENDUM_3.md": "590a7e7d31d360e5b6e71a157e172dc7073886c19e49bfd938cf65a35431f21a",
}

sys_path = str(ROOT)
import sys
if sys_path not in sys.path:
    sys.path.insert(0, sys_path)
from audit.round24 import train as base


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def gate(unit: str) -> float:
    free = shutil.disk_usage(SCR).free / 2**30
    started = json.loads((SCR / "round24_session.json").read_text())["start_epoch"]
    elapsed = (time.time() - started) / 3600
    with (AUD / "RUN24_FREE_SPACE.jsonl").open("a") as f:
        f.write(json.dumps({"unit": "N1 image embeddings " + unit, "free_GiB": free,
                            "elapsed_wall_hours": elapsed, "utc_epoch": time.time(),
                            "labels_opened": 0}) + "\n")
    if free < 15:
        raise RuntimeError(f"STOP: scratch below 15 GiB before {unit}: {free:.3f}")
    if elapsed >= 48:
        raise RuntimeError(f"STOP: Round24 48-hour cap reached before {unit}: {elapsed:.3f} h")
    if sha(AUD / "DECLARED_ADDENDUM_4.md") != CAP_SHA:
        raise RuntimeError("STOP: 48-hour cap addendum hash mismatch")
    for name, expected in DECLS.items():
        if sha(AUD / name) != expected:
            raise RuntimeError("STOP: declaration hash mismatch: " + name)
    return free


def frozen_image_ops():
    source = SRC.read_text()
    tree = ast.parse(source)
    namespace = {"np": np, "torch": torch, "TF": TF,
                 "InterpolationMode": InterpolationMode,
                 "MEAN": (.48145466, .4578275, .40821073),
                 "STD": (.26862954, .26130258, .27577711), "F": F}
    records = {}
    for name in ("crop_image", "image_tensor"):
        node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
        text = "\n".join(source.splitlines()[node.lineno-1:node.end_lineno]) + "\n"
        records[name] = {"source": str(SRC), "line_start": node.lineno,
                         "line_end": node.end_lineno,
                         "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
                         "verbatim_sha256": hashlib.sha256(text.encode()).hexdigest()}
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(SRC), "exec"), namespace)
    return namespace["crop_image"], namespace["image_tensor"], records


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    gate("preflight")
    if sha(TEXT) != EXPECTED_TEXT_SHA:
        raise RuntimeError("N1 text embedding hash mismatch")
    tm = json.loads(TEXT_MANIFEST.read_text())
    expected = tm.get("output_sha256", {}).get("text_embeddings.npy")
    if expected != EXPECTED_TEXT_SHA:
        raise RuntimeError("N1 text vector is not bound by its source manifest")
    tc = json.loads(PROMPT_CONTRACT.read_text())
    words = ["liver", "spleen", "kidney", "stomach", "pancreas", "gallbladder",
             "aorta", "vertebra", "muscle", "subcutaneous fat", "bowel", "lung",
             "heart", "rib", "air"]
    if tc.get("words") != words:
        raise RuntimeError("Round16 frozen N1 prompt order mismatch")
    expected_prompts = ["an axial abdominal CT image showing the " + x for x in words]
    n1p = tm.get("parameters", {}).get("N1", {}).get("prompts")
    if n1p != expected_prompts or tc.get("liver_prompts") != expected_prompts:
        raise RuntimeError("saved N1 text vectors do not match the frozen prompt strings")
    text_vectors = np.load(TEXT, mmap_mode="r", allow_pickle=False)
    if text_vectors.shape != (15, 512) or text_vectors.dtype != np.float32:
        raise RuntimeError("unexpected saved N1 text embedding geometry")
    crop_image, image_tensor, frozen_ops = frozen_image_ops()
    contract_sha = sha(PROMPT_CONTRACT)
    candidate_manifest_path = AUD / "N1_CANDIDATES_PARTIAL_MANIFEST.json"
    candidate_manifest_side = AUD / "N1_CANDIDATES_PARTIAL_MANIFEST.sha256"
    if not candidate_manifest_path.exists() or not candidate_manifest_side.exists():
        raise RuntimeError("N1 candidate global manifest/sidecar is missing")
    candidate_manifest_sha = sha(candidate_manifest_path)
    if candidate_manifest_sha != candidate_manifest_side.read_text().split()[0]:
        raise RuntimeError("N1 candidate global manifest hash mismatch")
    candidate_manifest = json.loads(candidate_manifest_path.read_text())
    if (candidate_manifest.get("unit_count") != 10 or
        candidate_manifest.get("labels_opened") != 0 or
        candidate_manifest.get("test_features_opened") != 0 or
        candidate_manifest.get("mri_opened") != 0):
        raise RuntimeError("N1 candidate global manifest is incomplete or has label access")
    candidate_index = {(int(x["fold"]), x["arm"]): x for x in candidate_manifest["units"]}
    if len(candidate_index) != 10:
        raise RuntimeError("duplicate/missing unit entries in N1 candidate global manifest")
    expected_units = {(f, arm) for f in range(5) for arm in ("W", "R")}
    if set(candidate_index) != expected_units:
        raise RuntimeError("N1 candidate global manifest unit set mismatch")
    dev_cases = set(base.DEV)
    fold_members = base.folds

    cfg = json.loads((ROOT / "src_eagle/configs/ct_seed0_full.json").read_text())
    cfg["_root"] = str(ROOT)
    weight_dir = Path.home() / "stego_scratch/round16/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
    cfg["paths"]["backbone_folder"] = str(weight_dir)
    weights = weight_dir / "open_clip_pytorch_model.bin"
    weight_hash = sha(weights)
    if weight_hash != tc.get("weight_sha256"):
        raise RuntimeError("visual weights differ from the frozen N1 contract")

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.set_num_threads(2)
    visual_wrapper = base.load_local_visual(cfg).to(device).eval().requires_grad_(False)
    visual = visual_wrapper.visual
    index = []
    try:
        for fold in range(5):
            for arm in ("W", "R"):
                gate(f"start fold={fold} arm={arm}")
                tag = f"fold_{fold}_{arm}"
                candidates = IN / f"{tag}.npz"
                receipt_path = IN / f"{tag}.json"
                side_path = IN / f"{tag}.sha256"
                out = OUT / f"{tag}.npz"
                recpath = OUT / f"{tag}.json"
                outside = OUT / f"{tag}.sha256"
                if not all(p.exists() for p in (candidates, receipt_path, side_path)):
                    raise RuntimeError("N1 candidate unit missing/incomplete: " + tag)
                cand_sha = sha(candidates)
                if cand_sha != side_path.read_text().split()[0]:
                    raise RuntimeError("N1 candidate sidecar mismatch: " + tag)
                cand_rec = json.loads(receipt_path.read_text())
                claimed = cand_rec.pop("receipt_sha256", "")
                actual = hashlib.sha256(json.dumps(cand_rec, sort_keys=True,
                                                   separators=(",", ":")).encode()).hexdigest()
                if claimed != actual or cand_rec.get("candidate_npz_sha256") != cand_sha:
                    raise RuntimeError("N1 candidate receipt mismatch: " + tag)
                if cand_rec.get("labels_opened") != 0:
                    raise RuntimeError("candidate receipt reports a label open")
                indexed = candidate_index[(fold, arm)]
                if indexed.get("candidate_npz_sha256") != cand_sha or indexed.get("receipt_sha256") != sha(receipt_path):
                    raise RuntimeError("candidate receipt is not listed in the hashed global manifest")
                expected_held = set(fold_members[str(fold)])
                expected_fit = sorted(dev_cases - expected_held)
                if (set(cand_rec.get("training_cases", [])) != set(expected_fit) or
                    set(cand_rec.get("heldout_cases_excluded", [])) != expected_held or
                    any(x.get("case") not in set(expected_fit) for x in cand_rec.get("slice_map", []))):
                    raise RuntimeError("candidate unit case partition violates DEV outer-fold split")
                if out.exists() or recpath.exists() or outside.exists():
                    if not all(p.exists() for p in (out, recpath, outside)):
                        raise RuntimeError("partial embedding unit exists; preserve and inspect: " + tag)
                    old = json.loads(recpath.read_text())
                    old_claim = old.pop("receipt_sha256", "")
                    old_actual = hashlib.sha256(json.dumps(old, sort_keys=True,
                                                           separators=(",", ":")).encode()).hexdigest()
                    if sha(out) != outside.read_text().split()[0] or old_claim != old_actual:
                        raise RuntimeError("existing N1 embedding unit hash mismatch: " + tag)
                    if old.get("candidate_npz_sha256") != cand_sha or old.get("labels_opened") != 0:
                        raise RuntimeError("existing embedding unit provenance mismatch: " + tag)
                    index.append({"unit": tag, "sha256": sha(out), "receipt_sha256": sha(recpath),
                                  "resumed": True})
                    continue

                slice_map = cand_rec["slice_map"]
                by_global = {int(x["global_image_index"]): x for x in slice_map}
                if len(by_global) != len(slice_map):
                    raise RuntimeError("duplicate global image indices in candidate receipt")
                pairs = set()
                with np.load(candidates, allow_pickle=False) as npz:
                    for b in (0, 100, 200, 300, 500, 1000):
                        for k in (16, 32, 48):
                            stem = f"b{b:04d}_K{k}"
                            gi = npz[stem + "_global_image_index"]
                            pi = npz[stem + "_patch_index"]
                            if gi.shape != (k, 200) or pi.shape != (k, 200):
                                raise RuntimeError("unexpected top-200 candidate array geometry " + stem)
                            for g, p in zip(gi.ravel(), pi.ravel()):
                                if int(g) not in by_global or not 0 <= int(p) < 784:
                                    raise RuntimeError("candidate image/patch index outside the sealed fit")
                                pairs.add((int(g), int(p)))
                ordered_pairs = sorted(pairs)
                keys_arr = np.asarray(ordered_pairs, dtype=np.int32)
                embeddings = np.empty((len(ordered_pairs), 512), dtype=np.float32)
                lookup = {key: j for j, key in enumerate(ordered_pairs)}
                case_cache = {}
                case_hashes = {}
                meta_hashes = {}
                start = time.monotonic()
                for start_i in range(0, len(ordered_pairs), 16):
                    gate(f"fold={fold} arm={arm} crops={start_i}/{len(ordered_pairs)}")
                    block = ordered_pairs[start_i:start_i+16]
                    tensors = []
                    for g, patch in block:
                        rowinfo = by_global[g]
                        case = rowinfo["case"]
                        row = int(rowinfo["slice_row"])
                        if case not in case_cache:
                            metadata_path = (base.B if arm == "W" else base.R) / f"{case}.json"
                            if metadata_path.stat().st_flags & 0x40000000:
                                raise RuntimeError("ONLINE_ONLY feature metadata: " + str(metadata_path))
                            meta = json.loads(metadata_path.read_text())
                            if arm == "W" and "boxes" not in meta:
                                raise RuntimeError("whole-frame crop metadata has no boxes: " + case)
                            if arm == "R" and "rectangles" not in meta:
                                raise RuntimeError("ROI crop metadata has no rectangles: " + case)
                            if len(meta["z_indices"]) != len(meta["boxes"] if arm == "W" else meta["rectangles"]):
                                raise RuntimeError("crop metadata row count mismatch: " + case)
                            windowed = base.ensure_windowed(case, meta)
                            case_cache[case] = (meta, windowed)
                            case_hashes[case] = cand_rec["windowed_images_sha256"][case]
                            meta_hashes[case] = sha(metadata_path)
                            imgpath = base.SCR / "windowed_everythird" / f"{case}.npy"
                            if sha(imgpath) != case_hashes[case]:
                                raise RuntimeError("windowed image hash differs from candidate receipt: " + case)
                        meta, windowed = case_cache[case]
                        r, c = divmod(patch, 28)
                        if arm == "W":
                            y0, x0, side = map(float, meta["boxes"][row])
                            cy = y0 + (r + .5) * side / 28.0 - .5
                            cx = x0 + (c + .5) * side / 28.0 - .5
                        else:
                            y0, x0, y1, x1 = map(float, meta["rectangles"][row])
                            cy = y0 + (r + .5) * (y1-y0) / 28.0 - .5
                            cx = x0 + (c + .5) * (x1-x0) / 28.0 - .5
                        iy = int(np.floor(cy + .5)); ix = int(np.floor(cx + .5))
                        box = [iy - 56, ix - 56, 112]
                        im = np.asarray(windowed[row], dtype=np.float32) / 65535.0
                        crop = crop_image(im, box)
                        tensors.append(image_tensor(crop, 224))
                    batch = torch.stack(tensors).to(device)
                    with torch.inference_mode():
                        vec = visual(batch)
                        if isinstance(vec, (tuple, list)):
                            vec = vec[0]
                        vec = F.normalize(vec.float(), dim=-1)
                    result = vec.detach().cpu().numpy().astype(np.float32, copy=False)
                    if result.shape != (len(block), 512) or not np.isfinite(result).all():
                        raise RuntimeError("invalid full CLIP image embedding output")
                    embeddings[start_i:start_i+len(block)] = result
                    if start_i % 4096 == 0:
                        print("N1_IMAGE_EMBEDDING_PROGRESS", fold, arm, start_i,
                              len(ordered_pairs), "elapsed_s", round(time.monotonic()-start, 1),
                              "free_GiB", round(shutil.disk_usage(SCR).free/2**30, 2), flush=True)
                tmp = out.with_suffix(".npz.partial")
                with tmp.open("wb") as f:
                    np.savez(f, global_image_index=keys_arr[:, 0], patch_index=keys_arr[:, 1],
                             image_embeddings=embeddings)
                os.replace(tmp, out)
                record = {"schema": "Round24 N1 image crop embeddings; image-only; no labels",
                          "fold": fold, "feature_arm": arm, "unique_crop_count": len(ordered_pairs),
                          "candidate_npz_sha256": cand_sha,
                          "candidate_receipt_sha256": sha(receipt_path),
                          "text_embeddings_sha256": EXPECTED_TEXT_SHA,
                          "text_manifest_sha256": sha(TEXT_MANIFEST),
                          "prompt_contract_sha256": contract_sha,
                          "visual_weight_sha256": weight_hash,
                          "visual_source_sha256": hashlib.sha256(Path(base.__file__).read_bytes()).hexdigest(),
                          "feature_metadata_sha256": meta_hashes,
                          "frozen_crop_resize_source": frozen_ops,
                          "windowed_image_sha256": case_hashes,
                          "crop_rule": "all eligible frozen top-200 candidates; map each 28x28 patch centre into its sealed native body crop/ROI rectangle, round floor(coord+0.5), zero-pad a 112x112 crop; frozen bilinear antialias resize to 224, apply BiomedCLIP mean/std once; full projected image tower output L2-normalized",
                          "device": device, "seconds": time.monotonic()-start,
                          "labels_opened": 0, "test_features_opened": 0, "mri_opened": 0}
                record["embedding_npz_sha256"] = sha(out)
                record["receipt_sha256"] = hashlib.sha256(json.dumps(record, sort_keys=True,
                                                                        separators=(",", ":")).encode()).hexdigest()
                t = recpath.with_suffix(".json.partial");t.write_text(json.dumps(record, indent=2, sort_keys=True)+"\n");os.replace(t, recpath)
                outside.write_text(record["embedding_npz_sha256"] + "  " + out.name + "\n")
                index.append({"unit": tag, "sha256": record["embedding_npz_sha256"],
                              "receipt_sha256": sha(recpath), "unique_crop_count": len(ordered_pairs),
                              "seconds": record["seconds"], "resumed": False})
                print("N1_IMAGE_EMBEDDINGS_UNIT_SEALED", tag, record["unique_crop_count"],
                      record["embedding_npz_sha256"], "seconds", round(record["seconds"],1), flush=True)
    finally:
        del visual_wrapper

    manifest = {"schema": "Round24 partial N1 image embeddings; image-only; not Stage A seal",
                "units": index, "unit_count": len(index), "labels_opened": 0,
                "test_features_opened": 0, "mri_opened": 0, "stageA_complete": False,
                "declarations_sha256": {name: sha(AUD/name) for name in DECLS},
                "cap_addendum_sha256": sha(AUD/"DECLARED_ADDENDUM_4.md"),
                "prompt_vectors_sha256": EXPECTED_TEXT_SHA,
                "prompt_contract_sha256": contract_sha,
                "n1_candidate_manifest_sha256": candidate_manifest_sha,
                "scratch_free_GiB": shutil.disk_usage(SCR).free / 2**30}
    manifest_path = AUD / "N1_IMAGE_EMBEDDINGS_PARTIAL_MANIFEST.json"
    tmp = manifest_path.with_suffix(".json.partial")
    tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True)+"\n");os.replace(tmp, manifest_path)
    (AUD / "N1_IMAGE_EMBEDDINGS_PARTIAL_MANIFEST.sha256").write_text(sha(manifest_path)+"  "+manifest_path.name+"\n")
    print("N1_IMAGE_EMBEDDINGS_PARTIAL_MANIFEST", sha(manifest_path), "units", len(index), flush=True)


if __name__ == "__main__":
    main()
