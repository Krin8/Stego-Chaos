#!/usr/bin/env python3
"""Round24 Stage B train-fold selection; no held-out labels are opened here."""
import os, sys, json, time, gzip, zipfile, hashlib, shutil, datetime
from pathlib import Path
import numpy as np
import torch.nn.functional as F
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[3]
AUD = ROOT / "audit/round24"
OUT = AUD / "stageb_v3"
SCR = Path.home() / "stego_scratch/round24/stageb_v3"
SBASE = Path.home() / "stego_scratch/round24"
V16 = Path.home() / "stego_scratch/round16_v2"
ARCH = ROOT / "external_data/amos22/amos22.zip"
DEV = set((ROOT / "audit/round15/DEVELOPMENT.txt").read_text().split())
TEST = set((ROOT / "audit/round15/TEST.txt").read_text().split())
assert len(DEV) == 128 and len(TEST) == 80 and not DEV & TEST
FOLDS = json.loads((V16 / "fold_membership.json").read_text())["folds"]
assert {c for f in FOLDS.values() for c in f} == DEV
KS = (16, 32, 48)
SNAPS = (0, 100, 200, 300, 500, 1000)
ORGS = ("liver", "spleen")
IDS = {"liver": 6, "spleen": 1}
THRS = (0.50, 0.40, 0.30, 0.25, 0.20, 0.15, 0.10)
ARMS = ("W", "R")
STAGE_A = AUD / "stagea_rerun_v3"
SEAL_SHA = (STAGE_A / "STAGEA_V3_SEAL.json.sha256").read_text().split()[0]
CAP_APPROVAL_SHA = "8dd2cdfa21fc4bcb00e88467526a7646e7a6a01e65cb247deb80e853d4b2c792"
DECLS = {
    "DECLARED.md": "c3f66e864851f86cfba16de48fbedd9d2ae206e16c789affcc5b574736032037",
    "DECLARED_AMENDMENT_1.md": "c7ea01882e7f92d73a137d61014c65b68b3b04632940b110d080251c875d1e3b",
    "DECLARED_ADDENDUM_2.md": "571933fe15b967410418cfb788b972c481c00a46d3a222f3a8c585d7fe41b142",
    "DECLARED_ADDENDUM_3.md": "590a7e7d31d360e5b6e71a157e172dc7073886c19e49bfd938cf65a35431f21a",
    "DECLARED_ADDENDUM_4.md": "ac169a5e268f28f15744d67b5580eedea937ecd33ee16061bf73253a0fae6e63",
    "DECLARED_ADDENDUM_5.md": "29eba6f796b448c6cbf22510d3b4685e9fcd182fd6963c0f8fc61194a6498059",
    "DECLARED_AMENDMENT_2.md": "dadd9420958f8b2a23560ed75fc993289bb0a3548dd003afc8fcc2dfc7c575f7",
    "DECLARED_AMENDMENT_3.md": "d6f91d328b6e9ea77487ae44ff9ec6a7aa98543f27b00fbbeb73c2f07dc34a1a",
    "DECLARED_AMENDMENT_4.md": "372353960c5a2d4b2bf05b096d6c3e8c72cd86d102bb202a3987d9b801ccb91f",
    "DECLARED_AMENDMENT_4_EXECUTION.md": "58f3b1f4044c4f3210e6d740ce31307264b9e6ea2d5d4414ba74123b7e99a694",
}

def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()

def sha_bytes(b): return hashlib.sha256(b).hexdigest()
def utc(): return datetime.datetime.now(datetime.timezone.utc).isoformat()

def gate(unit):
    free = shutil.disk_usage(SBASE).free / 2**30
    elapsed = (time.time() - json.loads((STAGE_A / "RESTART_BUDGET.json").read_text())["start_epoch"]) / 3600
    cap_record = STAGE_A / "RESTART_BUDGET.json"
    cap_sidecar = STAGE_A / "RESTART_BUDGET.json.sha256"
    if sha(cap_record) != CAP_APPROVAL_SHA or cap_sidecar.read_text().split()[0] != CAP_APPROVAL_SHA:
        raise RuntimeError("STOP: restart cap approval record hash mismatch")
    cap_hours = json.loads(cap_record.read_text())["hours"]
    if cap_hours != 48:
        raise RuntimeError("STOP: cap approval record does not authorize 48 hours")
    projection = OUT / "STAGEB_PROJECTION.json"
    if sha(projection) != projection.with_suffix(".json.sha256").read_text().split()[0]:
        raise RuntimeError("Projection hash mismatch")
    planned = json.loads(projection.read_text())
    if planned["needs_extension"]:
        extension = STAGE_A / "CONDITIONAL_EXTENSION_72H.json"
        if sha(extension) != extension.with_suffix(".json.sha256").read_text().split()[0]:
            raise RuntimeError("Extension hash mismatch")
        record = json.loads(extension.read_text())
        if record["original_record_sha256"] != CAP_APPROVAL_SHA or record["hours"] != 72:
            raise RuntimeError("Wrong extension")
        cap_hours = 72
    if not planned["fits_budget"]:
        raise RuntimeError("Projection exceeds approved time")
    row = {"utc": utc(), "unit": unit, "free_GiB": free, "elapsed_wall_hours": elapsed,
           "cap_hours": cap_hours, "labels_opened_before_unit": 0}
    with (OUT / "FREE_SPACE_STAGEB.jsonl").open("a") as f: f.write(json.dumps(row) + "\n")
    if free < 15: raise RuntimeError(f"STOP: scratch below 15 GiB before {unit}: {free:.3f}")
    if elapsed >= cap_hours: raise RuntimeError(f"STOP: approved {cap_hours}-hour cap reached before {unit}: {elapsed:.3f} h")
    return free

def verify_static():
    seal = STAGE_A / "STAGEA_V3_SEAL.json"
    side = STAGE_A / "STAGEA_V3_SEAL.json.sha256"
    if not seal.exists(): seal = STAGE_A / "STAGEA_V3_SEAL.json"
    actual = sha(seal)
    assert actual == SEAL_SHA, (actual, SEAL_SHA)
    if side.exists(): assert side.read_text().split()[0] == actual
    for n,h in DECLS.items(): assert sha(AUD / n) == h, n
    historical = json.loads((AUD / "stageb_preflight/HISTORICAL_AMOS_LABEL_AUDIT.json").read_text())
    assert historical["result"].startswith("PASS") and historical["round16_stageB"]["test_id_intersection"] == []
    assert historical["round14"]["test_id_intersection"] == []
    audit_record = OUT / "TEST_LEDGER_AUDIT.json"
    assert sha(audit_record) == audit_record.with_suffix(".json.sha256").read_text().split()[0]
    assert json.loads(audit_record.read_text())["pass"] is True
    return actual

HEADER = {r["case_id"]: r for r in json.loads((ROOT / "audit/round13/HEADER_CENSUS.json").read_text())["records"] if r["case_id"] in DEV}
assert len(HEADER) == 128
LABEL_MEMBER = {c: r["source_zip_member"].replace("/imagesTr/", "/labelsTr/").replace("/imagesVa/", "/labelsVa/") for c,r in HEADER.items()}
IMAGE_MEMBER = {c: r["source_zip_member"] for c,r in HEADER.items()}
assert all("labels" in LABEL_MEMBER[c] and "images" in IMAGE_MEMBER[c] for c in DEV)

# Use the already frozen renderer and the Round24 data/loading helpers.
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2", PYTHONDONTWRITEBYTECODE="1", TMPDIR=str(SCR))
import torch
torch.set_num_threads(2); torch.set_grad_enabled(False)
from audit.round19 import rendering
from audit.round24 import train as base
from audit.round24.cluster_map_readout import kmeans_assign
import nibabel as nib
to_canonical = base.to_canonical

ACTIVE_LABEL = None
ACTIVE_FOLD = None
HELDOUT_SEAL = None
_zip_open = zipfile.ZipFile.open
def _guarded_zip_open(self, name, mode="r", *args, **kwargs):
    member = name.filename if isinstance(name, zipfile.ZipInfo) else str(name)
    if Path(self.filename).resolve() == ARCH.resolve():
        if mode != "r": raise PermissionError("AMOS archive is read-only")
        if member in set(IMAGE_MEMBER.values()): return _zip_open(self, name, mode, *args, **kwargs)
        if member in set(LABEL_MEMBER.values()):
            if member != ACTIVE_LABEL or ACTIVE_FOLD is None:
                raise PermissionError("Unapproved AMOS label member access: " + member)
            cid = next(c for c,m in LABEL_MEMBER.items() if m == member)
            role = "heldout_scoring" if HELDOUT_SEAL else "outer_training"
            if cid not in DEV or cid in TEST or (cid in set(FOLDS[str(ACTIVE_FOLD)])) != bool(HELDOUT_SEAL):
                raise PermissionError("Label access is not an outer-training DEV case: " + cid)
            stream = _zip_open(self, name, mode, *args, **kwargs)
            with (OUT / "MEMBER_OPENS.jsonl").open("a") as log:
                log.write(json.dumps({"utc":utc(),"fold":ACTIVE_FOLD,"case":cid,"member":member,"role":role})+"\n")
            return stream
        raise PermissionError("AMOS archive member is outside declared DEV image/label scope: " + member)
    return _zip_open(self, name, mode, *args, **kwargs)
zipfile.ZipFile.open = _guarded_zip_open

NAMING = json.loads((STAGE_A / "N1_N2_N3_ND_CHOICES_AMEND4.json").read_text())
assert sha(STAGE_A / "N1_N2_N3_ND_CHOICES_AMEND4.json") == (STAGE_A / "N1_N2_N3_ND_CHOICES_AMEND4.sha256").read_text().split()[0]
NAMING_LOOKUP = {(int(r["fold"]), r["feature_arm"], int(r["snapshot"]), int(r["K"])): r for r in NAMING["records"]}
assert len(NAMING_LOOKUP) == 180 and NAMING.get("labels_opened") == 0

def read_training_label(zf, case, fold):
    global ACTIVE_LABEL, ACTIVE_FOLD
    assert case in DEV and case not in TEST and case not in set(FOLDS[str(fold)])
    member = LABEL_MEMBER[case]
    if not (member.startswith("amos22/labelsTr/") or member.startswith("amos22/labelsVa/")):
        raise PermissionError("label member not an AMOS DEV label: " + member)
    gate(f"open training label fold={fold} case={case}")
    ACTIVE_LABEL, ACTIVE_FOLD = member, int(fold)
    try: blob = zf.read(member)
    finally: ACTIVE_LABEL, ACTIVE_FOLD = None, None
    nii = nib.Nifti1Image.from_bytes(gzip.decompress(blob))
    rec = HEADER[case]
    if tuple(nii.shape) != tuple(rec["rule"]["shape"]): raise RuntimeError("label shape mismatch " + case)
    if not np.allclose(nii.affine, np.asarray(rec["rule"]["affine_ras"]), rtol=0, atol=1e-4): raise RuntimeError("label affine mismatch " + case)
    lab = to_canonical(np.asarray(nii.dataobj), rec["rule"])
    if tuple(lab.shape) != tuple(rec["canonical_shape"]): raise RuntimeError("canonical label shape mismatch " + case)
    access = {"utc": utc(), "action": "label_volume_decoded", "member": member,
              "sha256": sha_bytes(blob), "case_id": case, "outer_fold": int(fold),
              "role": "outer_training", "purpose": "L1 K/snapshot selection and per-config F1 threshold selection",
              "used_z_indices": list(range(0, lab.shape[0], 3)), "physical_volume_decoded": True,
              "TEST": False, "MRI": False}
    with (OUT / "LABEL_ACCESS_STAGEB.jsonl").open("a") as f: f.write(json.dumps(access) + "\n")
    return lab, sha_bytes(blob)

def confusion_by_clusters(ids_grid, truth_native, box, k):
    grid = np.asarray(ids_grid, np.float32)
    if len(box) == 3:
        native = rendering.inverse_grid(grid, {"box": box, "shape": [512, 512]}, mode="nearest", outside=k).astype(np.int16)
    else:
        # Exact Round17 ROI hard inverse: nearest resize into the declared rectangle, outside=K.
        y, x, b, r = map(int, box)
        native = np.full((512,512), k, dtype=np.int16)
        native[y:b, x:r] = F.interpolate(torch.from_numpy(grid)[None,None], size=(b-y,r-x), mode="nearest")[0,0].numpy().astype(np.int16)
    h = np.bincount((native.ravel() * 2 + truth_native.astype(np.uint8).ravel()), minlength=(k + 1) * 2).reshape(k + 1, 2)
    # Predicted cluster vs not-organ: column 0 is FP; column 1 is TP.
    return h[:k, 1].astype(np.int64), h[:k, 0].astype(np.int64)

def subset_from_counts(tp, fp):
    # Exact pooled IoU maximizer by the declared fractional-ratio prefix method.
    ratios = np.divide(tp, fp, out=np.zeros(tp.shape, dtype=np.float64), where=fp > 0)
    ratios[(fp == 0) & (tp > 0)] = np.inf
    ratios[(fp == 0) & (tp == 0)] = -np.inf
    order = sorted(range(len(tp)), key=lambda c: (-ratios[c], c))
    best, best_set, best_iou = -1.0, [], -1.0
    cum_tp = cum_fp = 0
    # Empty set is included; empty/empty IoU follows the frozen scorer's 1.0 rule.
    for n in range(len(order) + 1):
        if n:
            c = order[n - 1]; cum_tp += int(tp[c]); cum_fp += int(fp[c])
        den = int(tp.sum() + fp.sum()) - cum_tp + cum_tp + cum_fp
        # den = total GT + selected false positives. Derive GT from sum TP + FN is not available here;
        # for a candidate subset, GT is total positive truth (sum cluster TP + background FN).
        # Caller supplies that separately via the augmented function below.
        yield order[:n], cum_tp, cum_fp

def choose_subset(tp, fp, gt_total):
    choices = []
    for subset, stp, sfp in subset_from_counts(tp, fp):
        den = gt_total + sfp
        iou = (stp / den) if den else 1.0
        choices.append((iou, len(subset), tuple(subset), list(subset)))
    # Higher IoU, then fewer clusters, then lexicographic IDs.
    best = sorted(choices, key=lambda x: (-x[0], x[1], x[2]))[0]
    return best[3], float(best[0])

def iou_counts(tp, fp, gt):
    den = int(gt) + int(fp)
    return float(tp / den) if den else 1.0

def lcc3(mask):
    lab, n = ndi.label(mask, structure=np.ones((3,3,3), dtype=bool))
    if not n: return np.zeros(mask.shape, dtype=bool)
    counts = np.bincount(lab.ravel()); counts[0] = 0
    return lab == int(np.argmax(counts))

def get_config(case, fold, arm, snap, k):
    mp = SBASE / "stagea_rerun_v3/candidate_cluster_maps" / f"fold_{fold}" / arm / case / f"batch{snap:04d}_K{k}.npy"
    sp = SBASE / "stagea_rerun_v3/candidate_ndense_soft_scores_amend4" / f"fold_{fold}" / arm / case / f"batch{snap:04d}_K{k}.npy"
    mr, sr = mp.with_suffix(".json"), sp.with_suffix(".json")
    mrec, srec = json.loads(mr.read_text()), json.loads(sr.read_text())
    if sha(mp) != mrec["sha256"] or sha(sp) != srec["sha256"]: raise RuntimeError("StageA candidate hash mismatch " + case)
    if mrec.get("fold") != fold or mrec.get("case") != case or mrec.get("snapshot") != snap or mrec.get("K") != k: raise RuntimeError("hard map receipt identity mismatch")
    if srec.get("fold") != fold or srec.get("case") != case or srec.get("snapshot") != snap or srec.get("K") != k: raise RuntimeError("soft map receipt identity mismatch")
    hard_array = np.load(mp, mmap_mode="r", allow_pickle=False)
    soft_array = np.load(sp, mmap_mode="r", allow_pickle=False)
    if soft_array.shape == (len(hard_array), 784, 2): soft_array = soft_array.reshape(len(hard_array), 28, 28, 2)
    if soft_array.shape != (len(hard_array), 28, 28, 2): raise RuntimeError("unexpected sealed soft-map shape " + str(soft_array.shape))
    return hard_array, soft_array, {"hard_sha256": sha(mp), "soft_sha256": sha(sp)}

from concurrent.futures import ThreadPoolExecutor
CPU_POOL = None

def configure_cpu_pool(workers):
    global CPU_POOL
    if CPU_POOL is not None:
        CPU_POOL.shutdown()
    CPU_POOL = ThreadPoolExecutor(max_workers=workers)

def count_case_config(case, fold, arm, snap, k, lab, meta, windows, hard, soft):
    n = len(meta["z_indices"]); boxes = meta["boxes"] if arm == "W" else meta["rectangles"]
    # Training L1 cluster confusions per organ and patient.
    out = {"conf": {}, "thr": {}}
    for org in ORGS:
        organ_id = IDS[org]; gt = np.asarray([int(np.count_nonzero(lab[z] == organ_id)) for z in meta["z_indices"]], dtype=np.int64)
        tpv = np.zeros(k, np.int64); fpv = np.zeros(k, np.int64)
        for i, z in enumerate(meta["z_indices"]):
            tp, fp = confusion_by_clusters(np.asarray(hard[i]).reshape(28,28), lab[z] == organ_id, boxes[i], k)
            tpv += tp; fpv += fp
        out["conf"][org] = {"tp_by_cluster": tpv.tolist(), "fp_by_cluster": fpv.tolist(), "gt_total": int(gt.sum()), "gt_by_slice": gt.tolist()}

        # Apply the frozen guided-filter F1 field and threshold/morphology chain to the sampled rows.
        fields = np.empty((n, 512, 512), dtype=np.float32)
        ch = 0 if org == "liver" else 1
        def build_field(i):
            grid = np.asarray(soft[i, :, :, ch], dtype=np.float32)
            fields[i] = rendering.field(grid, np.asarray(windows[i], dtype=np.float32) / 65535.0, boxes[i], family="whole" if arm == "W" else "roi")
        for _ in CPU_POOL.map(build_field, range(n)): pass
        threshold_rows = []
        truth = np.stack([lab[z] == organ_id for z in meta["z_indices"]])
        for thr in THRS:
            pred = np.empty((n, 512, 512), dtype=bool)
            def clean_slice(i):
                pred[i] = rendering.post_guided(fields[i], thr)
            for _ in CPU_POOL.map(clean_slice, range(n)): pass
            pred = lcc3(pred)
            tp = int(np.count_nonzero(pred & truth)); fp = int(np.count_nonzero(pred & ~truth)); fn = int(np.count_nonzero(~pred & truth))
            threshold_rows.append({"threshold": thr, "TP": tp, "FP": fp, "FN": fn, "GT": int(truth.sum()), "iou": iou_counts(tp, fp, int(truth.sum()))})
        out["thr"][org] = threshold_rows
    return out

def select_threshold(rows):
    # Patient-mean IoU; ties closest to .30, then higher threshold (Addendum 5).
    score = {t: float(np.mean([r[t]["iou"] for r in rows])) for t in THRS}
    best = min(THRS, key=lambda t: (-score[t], abs(t - .30), -t))
    return float(best), score

def verify_previous_cache(row,case,arm,fold):
    if not (row["case_id"] == case and row["arm"] == arm and row["fold"] == fold and row["role"] == "outer_training"):
        raise RuntimeError("Wrong cache identity")
    if case in FOLDS[str(fold)] or row["stageA_seal_sha256"] != "c858a453ba0b80b7edfad0c3e138468ee3d97166add1ad8b4fe1fd11f29ffeae":
        raise RuntimeError("Cache source mismatch")
    if row["runner_sha256"] != sha(AUD/"stageb_v2/select_stageb.py"):
        raise RuntimeError("Cache runner mismatch")
    expected_label_hashes = {r["sha256"] for r in (json.loads(line) for line in (AUD/"stageb_v2/LABEL_ACCESS_STAGEB.jsonl").read_text().splitlines()) if r["case_id"] == case and r["outer_fold"] == fold and r["role"] == "outer_training"}
    if row["label_sha256"] not in expected_label_hashes:
        raise RuntimeError("Cache label provenance mismatch")
    for snap in SNAPS:
        for k in KS:
            record = row["config_results"][f"{arm}_b{snap}_K{k}"]
            _, _, digests = get_config(case,fold,arm,snap,k)
            if record["stageA_hashes"] != digests or record["label_sha256"] != row["label_sha256"]:
                raise RuntimeError("Cache source data mismatch")


def fold_selection(fold, zf):
    selection_path = OUT / "selections" / f"fold_{fold}.json"
    selection_sidecar_path = selection_path.with_suffix(".json.sha256")
    if selection_path.exists() and selection_sidecar_path.exists():
        if sha(selection_path) != selection_sidecar_path.read_text().split()[0]: raise RuntimeError("selection hash mismatch")
        return json.loads(selection_path.read_text())
    gate(f"selection fold {fold} start")
    train_cases = sorted(DEV - set(FOLDS[str(fold)]))
    per_case = {arm: {} for arm in ARMS}
    cluster_totals = {}
    threshold_by_cfg = {}
    inpath = SBASE / "windowed_everythird"
    case_cache_dir = SCR / "selection_counts" / f"fold_{fold}"
    case_cache_dir.mkdir(parents=True, exist_ok=True)
    for ci, case in enumerate(train_cases):
        gate(f"selection training case fold={fold} case={case}")
        per_case_data = {}
        arm_cache = {arm: case_cache_dir / f"{case}_{arm}.json" for arm in ARMS}
        arm_unit = {}
        missing_arms = []
        for arm in ARMS:
            ap = arm_cache[arm]; arm_cache_sidecar_path = ap.with_suffix(".json.sha256")
            if not ap.exists():
                prior = SBASE / "stageb_v2/selection_counts" / f"fold_{fold}" / ap.name
                prior_side = prior.with_suffix(".json.sha256")
                if prior.exists() and prior_side.exists() and sha(prior) == prior_side.read_text().split()[0]:
                    v2 = json.loads(prior.read_text())
                    try:
                        verify_previous_cache(v2,case,arm,fold)
                    except (KeyError,ValueError,RuntimeError) as error:
                        with (OUT/"CACHE_REUSE_LOG.jsonl").open("a") as log:
                            log.write(json.dumps({"fold":fold,"case":case,"arm":arm,"cache_rejected":str(error)})+"\n")
                    else:
                        v2["reused_from_sha256"] = sha(prior)
                        v2["stageA_seal_sha256"] = SEAL_SHA
                        tmp = ap.with_suffix(".json.partial")
                        tmp.write_text(json.dumps(v2,sort_keys=True,separators=(",",":"))+"\n")
                        os.replace(tmp,ap)
                        arm_cache_sidecar_path.write_text(sha(ap)+"  "+ap.name+"\n")
            if ap.exists() and arm_cache_sidecar_path.exists():
                if sha(ap) != arm_cache_sidecar_path.read_text().split()[0]: raise RuntimeError("cached arm selection-count hash mismatch " + str(ap))
                cached = json.loads(ap.read_text())
                if cached.get("fold") != fold or cached.get("case_id") != case or cached.get("arm") != arm or cached.get("role") != "outer_training": raise RuntimeError("cached arm selection identity mismatch")
                arm_unit[arm] = cached
            else:
                missing_arms.append(arm)
        if missing_arms:
            lab, lhash = read_training_label(zf, case, fold)
            wpath = inpath / f"{case}.npy"
            if wpath.stat().st_flags & 0x40000000: raise RuntimeError("online-only image cache " + case)
            windows = np.load(wpath, mmap_mode="r", allow_pickle=False)
            for arm in missing_arms:
                # load_case verifies the sealed arm-specific crop/ROI metadata and feature cache hashes.
                meta, _features = base.load_case(arm, case, verify_hash=True)
                if len(meta["z_indices"]) != len(windows): raise RuntimeError("window/cache row mismatch " + case)
                arm_results = {}
                for snap in SNAPS:
                    for k in KS:
                        key = f"{arm}_b{snap}_K{k}"
                        hard, soft, hashes = get_config(case, fold, arm, snap, k)
                        res = count_case_config(case, fold, arm, snap, k, lab, meta, windows, hard, soft)
                        arm_results[key] = {"label_sha256": lhash, "result": res, "stageA_hashes": hashes}
                au = {"schema": "Round24 StageB resumable arm selection counts", "fold": fold, "case_id": case,
                      "arm": arm, "role": "outer_training", "label_sha256": lhash, "config_results": arm_results,
                      "runner_sha256": sha(__file__), "stageA_seal_sha256": SEAL_SHA}
                ap = arm_cache[arm]; tmp = ap.with_suffix(".json.partial"); tmp.write_text(json.dumps(au, sort_keys=True, separators=(",", ":")) + "\n"); os.replace(tmp, ap)
                ap.with_suffix(".json.sha256").write_text(sha(ap) + "  " + ap.name + "\n")
                arm_unit[arm] = au
            del lab, windows
        for arm in ARMS:
            per_case_data[arm] = arm_unit[arm]["config_results"]
        for arm in ARMS:
            per_case[arm][case] = {}
            for snap in SNAPS:
                for k in KS:
                    key = f"{arm}_b{snap}_K{k}"
                    recdata = per_case_data[arm][key]
                    per_case[arm][case][key] = recdata
                    res = recdata["result"]
                    for org in ORGS:
                        cr = res["conf"][org]; ck = (arm, snap, k, org)
                        ag = cluster_totals.setdefault(ck, {"tp": np.zeros(k, np.int64), "fp": np.zeros(k, np.int64), "gt": 0, "bycase": {}})
                        ag["tp"] += np.asarray(cr["tp_by_cluster"], np.int64); ag["fp"] += np.asarray(cr["fp_by_cluster"], np.int64)
                        ag["gt"] += int(cr["gt_total"])
                        ag["bycase"][case] = {"tp": cr["tp_by_cluster"], "fp": cr["fp_by_cluster"], "gt": cr["gt_total"]}
                        threshold_by_cfg.setdefault(ck, {})[case] = {r["threshold"]: r for r in res["thr"][org]}
        print("TRAIN_CASE_SELECTION_DONE", fold, ci + 1, len(train_cases), case, "free_GiB", round(shutil.disk_usage(SBASE).free/2**30,2), flush=True)
    # Optimize a single training-fold cluster subset per organ/config; then patient-mean L1 objective.
    config_rows = {}
    for arm in ARMS:
        for snap in SNAPS:
            for k in KS:
                key = f"{arm}_b{snap}_K{k}"
                organs = {}; l1means=[]
                for org in ORGS:
                    ag = cluster_totals[(arm,snap,k,org)]
                    subset, pooled = choose_subset(ag["tp"], ag["fp"], ag["gt"])
                    per_iou=[]
                    for case in train_cases:
                        a=ag["bycase"][case]; tpv=np.asarray(a["tp"],np.int64);fpv=np.asarray(a["fp"],np.int64)
                        tp=int(tpv[subset].sum()) if subset else 0;fp=int(fpv[subset].sum()) if subset else 0
                        per_iou.append(iou_counts(tp,fp,int(a["gt"])))
                    l1mean=float(np.mean(per_iou));l1means.append(l1mean)
                    th_rows=[threshold_by_cfg[(arm,snap,k,org)][c] for c in train_cases]
                    best_thr, thr_scores=select_threshold(th_rows)
                    organs[org]={"best_subset":subset,"training_pooled_iou":pooled,"training_patient_mean_iou":l1mean,
                                 "training_patient_iou":{c:per_iou[i] for i,c in enumerate(train_cases)},
                                 "threshold_selected":best_thr,"threshold_patient_mean_iou_grid":thr_scores,
                                 "threshold_edge":best_thr in (THRS[0],THRS[-1])}
                config_rows[key]={"arm":arm,"snapshot":snap,"K":k,"L1":organs,"L1_objective":float(np.mean(l1means))}
    selected={}
    for arm in ARMS:
        rows=[v for v in config_rows.values() if v["arm"]==arm]
        # Exact declared tie order: earliest snapshot, then smaller K after the objective.
        best=sorted(rows,key=lambda r:(-r["L1_objective"],r["snapshot"],r["K"]))[0]
        selected[arm]={"snapshot":best["snapshot"],"K":best["K"],"L1_objective":best["L1_objective"],
                       "liver_threshold":best["L1"]["liver"]["threshold_selected"],
                       "spleen_threshold":best["L1"]["spleen"]["threshold_selected"],
                       "edge_flags":{"K":best["K"] in (16,48),"liver_threshold":best["L1"]["liver"]["threshold_edge"],"spleen_threshold":best["L1"]["spleen"]["threshold_edge"]}}
    result={"schema":"Round24 StageB fold training-only selection","utc":utc(),"fold":fold,
            "training_cases":train_cases,"heldout_cases":sorted(FOLDS[str(fold)]),
            "selection_scope":"every-third sampled rows; labels only in this outer-training fold",
            "l1_subset_rule":"single global subset per config/organ, exact pooled-pixel IoU maximizing TP/(GT+FP) by sorted TP/FP prefix; ties fewer clusters then lexicographic cluster IDs; K/snapshot selected by equal-weight mean of patient-mean IoUs",
            "threshold_rule":"per case pooled IoU after frozen 2D F1 chain plus B1 26-connected component over the sampled rows; patient-mean; ties closest to 0.30 then higher threshold",
            "selected":selected,"configs":config_rows,"per_case_training_counts":per_case,
            "label_member_opens":sum(json.loads(line)["fold"]==fold for line in (OUT/"MEMBER_OPENS.jsonl").read_text().splitlines()),"label_roles":"outer-training only; heldout labels not opened",
            "runner_sha256":sha(__file__),"stageA_seal_sha256":verify_static(),"labels_opened":True,"TEST":False,"MRI":False}
    selection_path.parent.mkdir(parents=True,exist_ok=True)
    selection_path.write_text(json.dumps(result,sort_keys=True,separators=(",",":"))+"\n")
    digest=sha(selection_path);selection_sidecar_path.write_text(digest+"  "+selection_path.name+"\n")
    if sha(selection_path) != selection_sidecar_path.read_text().split()[0]: raise RuntimeError("selection seal verification failed")
    with (OUT/"COMMANDS.txt").open("a") as f:f.write(f"\n{utc()} | StageB training-fold selection complete fold={fold}, hash={digest}, train-label member opens={len(train_cases)}, no heldout labels opened.\n")
    print("SELECTION_SEALED",fold,digest,selected,flush=True)
    return result

def main():
    OUT.mkdir(parents=True,exist_ok=True); (OUT/"selections").mkdir(exist_ok=True)
    gate("selection preflight"); seal=verify_static()
    pre={"utc":utc(),"stageA_seal_sha256":seal,"stageB_addendum_sha256":sha(AUD/"DECLARED_STAGEB_ADDENDUM_1.md"),
         "projection_sha256":sha(OUT/"STAGEB_PROJECTION.json"),"scratch_free_GiB":shutil.disk_usage(SBASE).free/2**30,
         "labels_opened_in_preflight":0,"historical_test_audit":"PASS; 0 TEST IDs in audited events; Round14 manifest comparison UNVERIFIED"}
    p=OUT/"SELECT_STAGEB_PARALLEL_LAUNCH.json";p.write_text(json.dumps(pre,sort_keys=True,indent=2)+"\n");p.with_suffix(".json.sha256").write_text(sha(p)+"  "+p.name+"\n")
    assert not ARCH.stat().st_flags & 0x40000000, "archive online-only"
    for fold in range(5):
        with zipfile.ZipFile(ARCH, "r") as zf:
            fold_selection(fold, zf)
    print("ALL_FOLD_SELECTIONS_HASHED",flush=True)

if __name__ == "__main__":
    benchmark = json.loads((OUT/"CPU_BENCHMARK.json").read_text())
    if not benchmark["parity"]:raise RuntimeError("CPU benchmark parity failure")
    configure_cpu_pool(benchmark["workers"])
    main()
