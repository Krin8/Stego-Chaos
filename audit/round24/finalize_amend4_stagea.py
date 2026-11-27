#!/usr/bin/env python3
"""Verify Round 24 Amendment 4 Stage A outputs and write image-only audits."""
from __future__ import annotations
import csv, hashlib, json, os, platform, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
AUD = ROOT / "audit/round24"
SCR = Path.home() / "stego_scratch/round24"
HARD_DIR = AUD / "candidate_cluster_maps_v2"
OLD_HARD_DIR = AUD / "candidate_cluster_maps"
SOFT_DIR = AUD / "candidate_ndense_soft_scores_amend4"
SOFT_SCR = SCR / "candidate_ndense_soft_scores_amend4"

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
EXPECTED_MAPS = 23040
HELPER_SHA = "65f6d829de173c084c84599dcb5cea0e5162715b4f26c6f55e873eaa70c1998f"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def json_read(path: Path):
    return json.loads(path.read_text())


def main() -> None:
    started = time.time()
    checks, failures, unverified = [], [], []
    for name, expected in DECLS.items():
        actual = sha(AUD / name)
        checks.append({"item": name, "expected_sha256": expected, "actual_sha256": actual, "pass": actual == expected})
        if actual != expected:
            failures.append(f"declaration hash mismatch: {name}")

    hard_manifest_path = AUD / "ROUND24_AMENDMENT_4_HARD_MAPS_PARTIAL_MANIFEST.json"
    hard_manifest_sha = sha(hard_manifest_path)
    hard_manifest = json_read(hard_manifest_path)
    hard_side = hard_manifest_path.with_suffix(hard_manifest_path.suffix + ".sha256")
    if hard_side.exists() and hard_side.read_text().split()[0] != hard_manifest_sha:
        failures.append("hard-map partial manifest sidecar mismatch")
    if hard_manifest.get("map_count") != EXPECTED_MAPS or hard_manifest.get("labels_opened") != 0:
        failures.append("hard-map manifest count/label ledger mismatch")

    old_idx_lookup, new_idx_lookup = {}, {}
    hard_unit_summary, groups = [], defaultdict(lambda: {
        "map_count": 0, "maps_with_differences": 0, "patch_count": 0,
        "patch_mismatches": 0, "max_relative_gap": 0.0,
        "uncomputable_gap_count": 0,
    })
    hard_map_count = hard_receipt_count = 0
    for unit in hard_manifest["units"]:
        ixp = Path(unit["index_path"])
        ixsha = sha(ixp) if ixp.exists() else None
        ok_index = ixsha == unit["index_sha256"]
        if not ok_index:
            failures.append(f"hard index hash mismatch/missing: {ixp}")
        data = json_read(ixp) if ok_index else {}
        if data.get("map_count") != 2304 or len(data.get("maps", [])) != 2304:
            failures.append(f"hard index incomplete: {ixp}")
        sside = ixp.with_suffix(ixp.suffix + ".sha256")
        if not sside.exists() or sside.read_text().split()[0] != ixsha:
            failures.append(f"hard index sidecar mismatch: {ixp}")
        hard_unit_summary.append({"fold": unit["fold"], "arm": unit["arm"], "index": str(ixp), "index_sha256": ixsha, "map_count": len(data.get("maps", [])), "pass": ok_index})
        for item in data.get("maps", []):
            hard_map_count += 1
            key = (int(unit["fold"]), unit["arm"], item["case"], int(item["snapshot"]), int(item["K"]))
            new_idx_lookup[key] = item
            mp = Path(item["map_path"])
            expected_map_sha = item.get("map_sha256", item.get("sha256"))
            if not mp.exists() or sha(mp) != expected_map_sha:
                failures.append(f"hard map hash mismatch/missing: {mp}")
            rp = Path(item["receipt_path"])
            hard_receipt_count += 1
            receipt = json_read(rp) if rp.exists() and sha(rp) == item.get("receipt_sha256") else None
            if receipt is None:
                failures.append(f"hard map receipt hash mismatch/missing: {rp}")
            if receipt is not None and (receipt.get("device") != "cpu" or receipt.get("code_dtype") != "float32" or receipt.get("center_dtype") != "float32" or receipt.get("map_dtype") != "uint8" or receipt.get("labels_opened", 0) != 0):
                failures.append(f"hard map receipt provenance mismatch: {rp}")
            g = groups[(key[0], key[1], key[3], key[4])]
            pc, mc = int(item["patch_count"]), int(item["mismatch_count"])
            g["map_count"] += 1
            g["maps_with_differences"] += int(mc > 0)
            g["patch_count"] += pc
            g["patch_mismatches"] += mc
            g["max_relative_gap"] = max(g["max_relative_gap"], float(item["max_relative_gap"]))
            g["uncomputable_gap_count"] += int(item.get("uncomputable_gap_count", 0))

    old_manifest = json_read(AUD / "CANDIDATE_CLUSTER_MAPS_PARTIAL_MANIFEST.json")
    old_maps_count = 0
    for unit in old_manifest["units"]:
        ixp = Path(unit["index"])
        data = json_read(ixp)
        if sha(ixp) != unit["index_sha256"]:
            failures.append(f"old hard index changed: {ixp}")
        if len(data.get("maps", [])) != 2304:
            failures.append(f"old hard index incomplete: {ixp}")
        for item in data.get("maps", []):
            key = (int(item["fold"]), item["arm"], item["case"], int(item["snapshot"]), int(item["K"]))
            old_idx_lookup[key] = item
            old_maps_count += 1

    old_new_groups = defaultdict(lambda: {"maps": 0, "different_maps": 0, "patches": 0, "different_patches": 0, "max_relative_gap": 0.0, "uncomputable_gap_count": 0})
    old_map_verifications = 0
    unchanged_fit_inputs_count = 0
    for key, new_item in new_idx_lookup.items():
        old_item = old_idx_lookup.get(key)
        if old_item is None:
            failures.append(f"missing v1 map entry: {key}")
            continue
        oldp, newp = Path(old_item["map_path"]), Path(new_item["map_path"])
        old_ok = oldp.exists() and sha(oldp) == old_item["sha256"]
        new_ok = newp.exists() and sha(newp) == new_item.get("map_sha256", new_item.get("sha256"))
        if not old_ok or not new_ok:
            unverified.append(f"hard-map comparison unavailable for {key}; old_ok={old_ok}, new_ok={new_ok}")
            continue
        new_receipt = json_read(Path(new_item["receipt_path"]))
        same_fit_inputs = (
            old_item.get("center_sha256") == new_item.get("center_sha256")
            and old_item.get("checkpoint_sha256") == new_item.get("checkpoint_sha256")
            and old_item.get("body_sha256") == new_item.get("body_sha256")
            and old_item.get("feature_sha256") == new_receipt.get("feature_sha256")
        )
        if same_fit_inputs:
            unchanged_fit_inputs_count += 1
        else:
            failures.append(f"v1/v2 feature, center, checkpoint, or body hash changed: {key}")
        a, b = np.load(oldp, mmap_mode="r", allow_pickle=False), np.load(newp, mmap_mode="r", allow_pickle=False)
        if a.shape != b.shape:
            failures.append(f"v1/v2 map shape mismatch: {key}")
            continue
        diffs = int(np.count_nonzero(a != b))
        patches = int(a.size)
        old_map_verifications += 1
        group = old_new_groups[(key[0], key[1], key[3], key[4])]
        group["maps"] += 1
        group["different_maps"] += int(diffs > 0)
        group["patches"] += patches
        group["different_patches"] += diffs
        group["max_relative_gap"] = max(group["max_relative_gap"], float(new_item["max_relative_gap"]))
        group["uncomputable_gap_count"] += int(new_item.get("uncomputable_gap_count", 0))
        del a, b

    diff_csv = AUD / "ROUND24_AMENDMENT_4_V1_V2_DIFF_BY_FIT.csv"
    with diff_csv.open("w", newline="") as f:
        fields = ["fold", "arm", "batch", "K", "maps_compared", "maps_with_any_difference", "patches_compared", "patches_different", "patch_difference_rate", "max_relative_gap", "uncomputable_gap_count"]
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for k, v in sorted(old_new_groups.items()):
            w.writerow({"fold": k[0], "arm": k[1], "batch": k[2], "K": k[3], "maps_compared": v["maps"], "maps_with_any_difference": v["different_maps"], "patches_compared": v["patches"], "patches_different": v["different_patches"], "patch_difference_rate": v["different_patches"] / v["patches"] if v["patches"] else 0, "max_relative_gap": v["max_relative_gap"], "uncomputable_gap_count": v["uncomputable_gap_count"]})

    soft_manifest_path = AUD / "NDENSE_SOFT_SCORES_AMEND4_PARTIAL_MANIFEST.json"
    soft_manifest_sha = sha(soft_manifest_path)
    soft_manifest = json_read(soft_manifest_path)
    soft_side = AUD / "NDENSE_SOFT_SCORES_AMEND4_PARTIAL_MANIFEST.sha256"
    if not soft_side.exists() or soft_side.read_text().split()[0] != soft_manifest_sha:
        failures.append("soft-score partial manifest sidecar mismatch")
    if soft_manifest.get("map_count") != EXPECTED_MAPS or soft_manifest.get("labels_opened") != 0:
        failures.append("soft-score manifest count/label ledger mismatch")
    soft_units = []
    soft_count = 0
    for unit in soft_manifest["units"]:
        ixp = Path(unit["path"])
        ixsha = sha(ixp) if ixp.exists() else None
        ok_index = ixsha == unit["index_sha256"]
        if not ok_index:
            failures.append(f"soft index hash mismatch/missing: {ixp}")
        data = json_read(ixp) if ok_index else {}
        if data.get("map_count") != 2304 or len(data.get("maps", [])) != 2304:
            failures.append(f"soft index incomplete: {ixp}")
        side = ixp.with_suffix(".sha256")
        if not side.exists() or side.read_text().split()[0] != ixsha:
            failures.append(f"soft index sidecar mismatch: {ixp}")
        soft_units.append({"fold": unit["fold"], "arm": unit["arm"], "index": str(ixp), "index_sha256": ixsha, "map_count": len(data.get("maps", [])), "pass": ok_index})
        for item in data.get("maps", []):
            soft_count += 1
            if item.get("labels_opened") != 0 or item.get("mri_opened") != 0 or item.get("test_features_opened") != 0:
                failures.append(f"soft receipt label/split provenance mismatch: fold{item.get('fold')}/{item.get('case')}")
            if item.get("device") != "cpu" or item.get("assignment_helper_sha256") != HELPER_SHA:
                failures.append(f"soft receipt computation provenance mismatch: fold{item.get('fold')}/{item.get('case')}")
            mp = SOFT_SCR / f"fold_{item['fold']}" / item["feature_arm"] / item["case"] / f"batch{int(item['snapshot']):04d}_K{int(item['K'])}.npy"
            rp = mp.with_suffix(".json")
            if not mp.exists() or sha(mp) != item["sha256"]:
                failures.append(f"soft map hash mismatch/missing: {mp}")
            if not rp.exists() or json_read(rp) != item:
                failures.append(f"soft receipt contents mismatch/missing: {rp}")
            arr = np.load(mp, mmap_mode="r", allow_pickle=False)
            if list(arr.shape) != [item["shape"][0], 784, 2] or arr.dtype != np.float16:
                failures.append(f"soft map shape/dtype mismatch: {mp}")
            del arr

    # Compare decision-bearing choices only; descriptive score rankings may move
    # slightly when regenerated assignments change, but they do not alter choices.
    old_choice_path = AUD / "N1_N2_N3_ND_CHOICES.json"
    new_choice_path = AUD / "N1_N2_N3_ND_CHOICES_AMEND4.json"
    old_choices, new_choices = json_read(old_choice_path), json_read(new_choice_path)
    if sha(new_choice_path) != (AUD / "N1_N2_N3_ND_CHOICES_AMEND4.sha256").read_text().split()[0]:
        failures.append("new naming choice sidecar mismatch")
    old_choice_by = {(int(r["fold"]), r["feature_arm"], int(r["snapshot"]), int(r["K"])): r for r in old_choices["records"]}
    changed_rows, n1_same_records = [], 0
    n1_rankings_same = 0
    for nr in new_choices["records"]:
        key = (int(nr["fold"]), nr["feature_arm"], int(nr["snapshot"]), int(nr["K"]))
        old = old_choice_by.get(key)
        if old is None:
            failures.append(f"missing old naming decision: {key}")
            continue
        if old.get("N1") == nr.get("N1"):
            n1_same_records += 1
        if old.get("N1_cross_prompt_cluster_ranking") == nr.get("N1_cross_prompt_cluster_ranking"):
            n1_rankings_same += 1
        for organ in ("liver", "spleen"):
            for rule in ("N1", "N2", "N3", "N_dense"):
                before = old.get(rule, {}).get(organ)
                after = nr.get(rule, {}).get(organ)
                if before != after:
                    changed_rows.append({"fold": key[0], "arm": key[1], "batch": key[2], "K": key[3], "organ": organ, "rule": rule, "v1": before, "v2": after})
            if old.get("N3", {}).get("abstains", {}).get(organ) != nr.get("N3", {}).get("abstains", {}).get(organ):
                changed_rows.append({"fold": key[0], "arm": key[1], "batch": key[2], "K": key[3], "organ": organ, "rule": "N3_abstains", "v1": old.get("N3", {}).get("abstains", {}).get(organ), "v2": nr.get("N3", {}).get("abstains", {}).get(organ)})
    naming_diff = {"schema": "Round24 Amendment 4 decision-only comparison, image-only", "records_compared": len(new_choices["records"]), "decision_changes": changed_rows, "decision_change_count": len(changed_rows), "N1_records_identical": n1_same_records, "N1_cross_prompt_rankings_identical": n1_rankings_same, "labels_opened": 0}
    naming_diff_path = AUD / "ROUND24_AMENDMENT_4_NAMING_DIFF.json"
    naming_diff_path.write_text(json.dumps(naming_diff, sort_keys=True, indent=2) + "\n")
    naming_csv = AUD / "ROUND24_AMENDMENT_4_NAMING_DECISIONS.csv"
    with naming_csv.open("w", newline="") as f:
        fields = ["fold", "arm", "batch", "K", "organ", "N1_cluster", "N2_cluster", "N3_cluster", "N3_abstains", "N_dense_cluster", "N1_margin_z"]
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for r in sorted(new_choices["records"], key=lambda x: (int(x["fold"]), x["feature_arm"], int(x["snapshot"]), int(x["K"]))):
            for organ in ("liver", "spleen"):
                w.writerow({"fold": r["fold"], "arm": r["feature_arm"], "batch": r["snapshot"], "K": r["K"], "organ": organ, "N1_cluster": r["N1"].get(organ), "N2_cluster": r["N2"].get(organ), "N3_cluster": r["N3"].get(organ), "N3_abstains": r["N3"]["abstains"].get(organ), "N_dense_cluster": r["N_dense"].get(organ), "N1_margin_z": r["N1"].get(f"{organ}_margin_z")})

    # Inventory the older partial N-dense outputs without changing them.
    old_soft_manifest = json_read(AUD / "NDENSE_SOFT_SCORES_STOP_MANIFEST.json")
    superseded = []
    for row in old_soft_manifest.get("complete_maps", []):
        p = SCR / "candidate_ndense_soft_scores" / row["path"]
        actual = sha(p) if p.exists() else None
        superseded.append({"kind": "old_complete_partial", "path": str(p), "recorded_sha256": row["sha256"], "actual_sha256": actual, "unchanged": actual == row["sha256"]})
    for row in old_soft_manifest.get("incomplete_partial_files", []):
        p = SCR / "candidate_ndense_soft_scores" / row["path"]
        actual = sha(p) if p.exists() else None
        superseded.append({"kind": "old_incomplete_partial", "path": str(p), "recorded_sha256": row["sha256"], "actual_sha256": actual, "unchanged": actual == row["sha256"]})
    if any(not row["unchanged"] for row in superseded):
        unverified.append("some older partial soft-score files did not match their old recorded hashes; see supersession inventory")
    sup_path = AUD / "ROUND24_AMENDMENT_4_SUPERSEDED_PARTIAL_INVENTORY.json"
    sup_path.write_text(json.dumps({"schema": "Amendment 4 supersession inventory; old artifacts retained unchanged", "old_manifest_sha256": sha(AUD / "NDENSE_SOFT_SCORES_STOP_MANIFEST.json"), "old_complete_count": sum(x["kind"] == "old_complete_partial" for x in superseded), "old_incomplete_count": sum(x["kind"] == "old_incomplete_partial" for x in superseded), "items": superseded}, sort_keys=True, indent=2) + "\n")

    if hard_map_count != EXPECTED_MAPS or old_maps_count != EXPECTED_MAPS:
        failures.append(f"hard-map count mismatch: new={hard_map_count}, old={old_maps_count}")
    if soft_count != EXPECTED_MAPS:
        failures.append(f"soft-map count mismatch: {soft_count}")
    if old_map_verifications != EXPECTED_MAPS:
        unverified.append(f"verified v1/v2 map pairs: {old_map_verifications}/{EXPECTED_MAPS}")

    total_patches = sum(v["patch_count"] for v in groups.values())
    total_patch_mismatches = sum(v["patch_mismatches"] for v in groups.values())
    total_max_gap = max((v["max_relative_gap"] for v in groups.values()), default=0.0)
    total_comparison_patches = sum(v["patches"] for v in old_new_groups.values())
    total_different_patches = sum(v["different_patches"] for v in old_new_groups.values())
    total_different_maps = sum(v["different_maps"] for v in old_new_groups.values())

    # Stage A v2 has no stored patch-ID arrays in its file inventory; retain this
    # requested cross-round map comparison as UNVERIFIED rather than reconstructing.
    stagea_v2_arrays = list((ROOT / "audit/round16/stageA_v2").rglob("*.npy")) + list((ROOT / "audit/round16/stageA_v2").rglob("*.npz"))
    if not stagea_v2_arrays:
        unverified.append("Round 16 Stage A v2 patch-ID map arrays are absent from its local output inventory; no direct batch-0 map comparison was performed.")

    summary = {
        "schema": "Round24 Amendment 4 final image-only Stage A verification",
        "created_utc_epoch": time.time(),
        "device": "cpu",
        "dtype": {"codes_centers": "float32", "cluster_ids": "uint8", "soft_maps": "float16"},
        "python": platform.python_version(), "numpy": np.__version__,
        "helper_sha256": HELPER_SHA,
        "declaration_checks": checks,
        "hard_map_manifest_sha256": hard_manifest_sha,
        "soft_score_manifest_sha256": soft_manifest_sha,
        "hard_map_count_verified": hard_map_count,
        "hard_receipt_count_verified": hard_receipt_count,
        "soft_map_count_verified": soft_count,
        "v1_map_count": old_maps_count,
        "v1_v2_pair_count_verified": old_map_verifications,
        "unchanged_center_feature_checkpoint_body_hash_pairs": unchanged_fit_inputs_count,
        "v1_v2_different_maps": total_different_maps,
        "v1_v2_different_patches": total_different_patches,
        "v1_v2_patches_compared": total_comparison_patches,
        "v1_v2_patch_difference_rate": total_different_patches / total_comparison_patches if total_comparison_patches else None,
        "amendment4_recorded_mismatch_patch_count": total_patch_mismatches,
        "amendment4_recorded_patch_count": total_patches,
        "amendment4_max_relative_gap": total_max_gap,
        "soft_argmin_gate": "enforced before writing each of 23,040 maps using one imported kmeans_assign(code, centers, return_distances=True) call; any mismatch would stop the runner; runner completed all maps",
        "soft_units": soft_units,
        "hard_units": hard_unit_summary,
        "naming_diff": {"records_compared": len(new_choices["records"]), "decision_rows": len(new_choices["records"]) * 2, "changed_decision_count": len(changed_rows), "changed_decisions_path": str(AUD / naming_diff_path.name), "all_decisions_path": str(AUD / naming_csv.name), "N1_records_identical": n1_same_records, "N1_rankings_identical": n1_rankings_same},
        "superseded_old_soft_files": {"complete_count": old_soft_manifest.get("complete_hash_verified_map_count"), "incomplete_count": old_soft_manifest.get("incomplete_partial_file_count"), "inventory_path": str(AUD / sup_path.name), "all_hashes_unchanged": all(x["unchanged"] for x in superseded)},
        "round16_stageA_v2_id_map_files_found": len(stagea_v2_arrays),
        "round16_map_comparison": "not performed where Stage A v2 ID maps are absent; listed UNVERIFIED",
        "labels_opened": 0, "test_labels_opened": 0, "test_features_opened": 0, "mri_opened": 0,
        "scratch_free_GiB": os.statvfs(SCR).f_bavail * os.statvfs(SCR).f_frsize / 2**30,
        "verification_elapsed_seconds": time.time() - started,
        "failures": failures,
        "unverified": unverified,
        "stageA_complete": not failures and hard_map_count == EXPECTED_MAPS and soft_count == EXPECTED_MAPS,
        "stageB_started": False,
    }
    out = AUD / "ROUND24_AMENDMENT_4_FINAL_VERIFICATION.json"
    out.write_text(json.dumps(summary, sort_keys=True, indent=2) + "\n")
    brief = {k: summary[k] for k in ["stageA_complete", "hard_map_count_verified", "hard_receipt_count_verified", "soft_map_count_verified", "v1_v2_pair_count_verified", "unchanged_center_feature_checkpoint_body_hash_pairs", "v1_v2_different_maps", "v1_v2_different_patches", "v1_v2_patch_difference_rate", "amendment4_recorded_mismatch_patch_count", "amendment4_max_relative_gap", "naming_diff", "superseded_old_soft_files", "round16_stageA_v2_id_map_files_found", "labels_opened", "scratch_free_GiB", "verification_elapsed_seconds", "unverified"]}
    brief["failure_count"] = len(failures)
    brief["failures_first_10"] = failures[:10]
    print(json.dumps(brief, indent=2))
    if failures:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
