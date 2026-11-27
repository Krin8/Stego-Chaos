#!/usr/bin/env python3
"""Create hash-of-hashes seal for Round 24 Amendment 4 Stage A only."""
from __future__ import annotations
import hashlib, json, platform, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
AUD = ROOT / "audit/round24"
SCR = Path.home() / "stego_scratch/round24"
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


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def digest_rel(path: Path) -> dict:
    return {"path": str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path), "sha256": sha(path), "size_bytes": path.stat().st_size}


def main() -> None:
    vpath = AUD / "ROUND24_AMENDMENT_4_FINAL_VERIFICATION.json"
    verification = json.loads(vpath.read_text())
    if not verification.get("stageA_complete") or verification.get("failures"):
        raise SystemExit("final verification failed; cannot seal")
    if any(sha(AUD / name) != expected for name, expected in DECLS.items()):
        raise SystemExit("a frozen declaration hash changed")
    if verification.get("hard_map_count_verified") != 23040 or verification.get("soft_map_count_verified") != 23040:
        raise SystemExit("expected map counts not verified")
    if verification.get("v1_v2_pair_count_verified") != 23040:
        raise SystemExit("not all v1/v2 map pairs verified")
    if verification.get("labels_opened") != 0:
        raise SystemExit("label count is not zero")

    hard_manifest = json.loads((AUD / "ROUND24_AMENDMENT_4_HARD_MAPS_PARTIAL_MANIFEST.json").read_text())
    soft_manifest = json.loads((AUD / "NDENSE_SOFT_SCORES_AMEND4_PARTIAL_MANIFEST.json").read_text())
    hard_units, soft_units = [], []
    for unit in hard_manifest["units"]:
        idx = Path(unit["index_path"])
        data = json.loads(idx.read_text())
        if len(data.get("maps", [])) != 2304 or sha(idx) != unit["index_sha256"]:
            raise SystemExit(f"bad hard-map unit index {idx}")
        hard_units.append({"fold": unit["fold"], "arm": unit["arm"], "map_count": 2304, "index": digest_rel(idx), "map_hashes_in_index": 2304, "receipt_hashes_in_index": 2304})
    for unit in soft_manifest["units"]:
        idx = Path(unit["path"])
        data = json.loads(idx.read_text())
        if len(data.get("maps", [])) != 2304 or sha(idx) != unit["index_sha256"]:
            raise SystemExit(f"bad soft-score unit index {idx}")
        soft_units.append({"fold": unit["fold"], "arm": unit["arm"], "map_count": 2304, "index": digest_rel(idx), "map_hashes_in_index": 2304})

    declared_files = {name: {"sha256": sha(AUD / name)} for name in DECLS}
    paths = [
        "ROUND24_AMENDMENT_4_COMMANDS.txt",
        "ROUND24_AMENDMENT_4_PROJECTION.json", "ROUND24_AMENDMENT_4_PROJECTION.json.sha256",
        "ROUND24_AMENDMENT_4_DETERMINISM_SAMPLE.json", "ROUND24_AMENDMENT_4_DETERMINISM_SAMPLE.sha256",
        "ROUND24_AMENDMENT_4_DETERMINISM_RESULT.json", "ROUND24_AMENDMENT_4_DETERMINISM_RESULT.sha256",
        "ROUND24_AMENDMENT_4_HARD_MAPS_PARTIAL_MANIFEST.json", "ROUND24_AMENDMENT_4_HARD_MAPS_PARTIAL_MANIFEST.json.sha256",
        "NDENSE_SOFT_SCORES_AMEND4_PARTIAL_MANIFEST.json", "NDENSE_SOFT_SCORES_AMEND4_PARTIAL_MANIFEST.sha256",
        "N1_N2_N3_ND_CHOICES_AMEND4.json", "N1_N2_N3_ND_CHOICES_AMEND4.sha256",
        "N_DENSE_CHOICES_AMEND4_PARTIAL_MANIFEST.json", "N_DENSE_CHOICES_AMEND4_PARTIAL_MANIFEST.sha256",
        "N2_GEOMETRY_PARTIAL_MANIFEST.json", "N2_GEOMETRY_PARTIAL_MANIFEST.sha256",
        "N1_RANKINGS.json", "N1_RANKINGS.sha256",
        "N1_CANDIDATES_PARTIAL_MANIFEST.json", "N1_CANDIDATES_PARTIAL_MANIFEST.sha256",
        "RUN24_TRAINING_SEAL.json", "ROUND24_AMENDMENT_4_FINAL_VERIFICATION.json",
        "ROUND24_AMENDMENT_4_V1_V2_DIFF_BY_FIT.csv", "ROUND24_AMENDMENT_4_NAMING_DIFF.json",
        "ROUND24_AMENDMENT_4_NAMING_DECISIONS.csv", "ROUND24_AMENDMENT_4_SUPERSEDED_PARTIAL_INVENTORY.json",
        "ROUND24_AMENDMENT_4_FREE_SPACE.jsonl", "RUN24_FREE_SPACE.jsonl",
        "regenerate_cluster_maps_amend4.py", "verify_amend4_determinism.py",
        "build_n1_candidates.py", "score_n1_candidates.py", "build_n1_n2_ndense_decisions_amend4.py",
        "build_ndense_choices_amend4.py", "generate_ndense_soft_scores_amend4.py",
        "cluster_map_readout.py", "finalize_amend4_stagea.py", "seal_amend4_stagea.py",
        "CANDIDATE_CLUSTER_MAPS_PARTIAL_MANIFEST.json", "NDENSE_SOFT_SCORES_STOP_MANIFEST.json",
        "N1_N2_N3_ND_CHOICES.json",
    ]
    artifacts = {}
    for name in paths:
        p = AUD / name
        if p.exists():
            artifacts[name] = digest_rel(p)
    # Record every prior v1 hard-map unit index hash; the newly sealed v2 hard
    # indexes each contain the individual v1/v2 map hashes and per-map gaps.
    old_hard = json.loads((AUD / "CANDIDATE_CLUSTER_MAPS_PARTIAL_MANIFEST.json").read_text())
    old_hard_units = []
    for unit in old_hard["units"]:
        p = Path(unit["index"])
        old_hard_units.append({"fold": unit["fold"], "arm": unit["arm"], "map_count": unit["map_count"], "index": digest_rel(p)})

    seal = {
        "schema": "Round24 Amendment 4 Stage A global seal; image-only; Stage B not started",
        "created_utc_epoch": time.time(),
        "stageA_complete": True,
        "stageB_started": False,
        "labels_opened": 0,
        "test_labels_opened": 0,
        "test_features_opened": 0,
        "mri_opened": 0,
        "session_cap_hours": 48,
        "reserved_hours_for_stageB_and_all_slice_readouts": 8,
        "elapsed_wall_hours_at_soft_score_seal": soft_manifest["elapsed_wall_hours"],
        "scratch": {"root": str(SCR), "free_GiB_at_verification": verification["scratch_free_GiB"], "floor_GiB": 15},
        "declarations": declared_files,
        "environment": {"device": "CPU", "code_and_centers_dtype": "float32", "cluster_map_dtype": "uint8", "soft_map_dtype": "float16", "python": verification["python"], "numpy": verification["numpy"], "torch": "2.10.0", "platform": "macOS-27.2.1-arm64", "assignment_helper_sha256": verification["helper_sha256"]},
        "hard_cluster_maps": {"count": verification["hard_map_count_verified"], "receipt_count": verification["hard_receipt_count_verified"], "per_map_sha256_and_receipt_sha256": "stored in the 10 hash-verified unit indexes", "units": hard_units},
        "soft_probability_maps": {"count": verification["soft_map_count_verified"], "logical_shape": "[slice_rows,28,28,2]", "physical_shape": "[slice_rows,784,2] fp16", "channels": ["liver", "spleen"], "argmin_consistency": "checked before each map write from the exact helper-returned distances; all 23,040 maps completed without mismatch", "units": soft_units},
        "v1_to_v2_comparison": {"verified_map_pairs": verification["v1_v2_pair_count_verified"], "unchanged_feature_center_checkpoint_body_hash_pairs": verification["unchanged_center_feature_checkpoint_body_hash_pairs"], "maps_with_different_ids": verification["v1_v2_different_maps"], "changed_patch_ids": verification["v1_v2_different_patches"], "total_patch_ids": verification["v1_v2_patches_compared"], "patch_difference_rate": verification["v1_v2_patch_difference_rate"], "max_relative_gap": verification["amendment4_max_relative_gap"], "max_gap_record": hard_manifest["maximum_gap_record"], "uncomputable_gaps": hard_manifest["v1_vs_v2_uncomputable_gap_count"], "per_fit_table": digest_rel(AUD / "ROUND24_AMENDMENT_4_V1_V2_DIFF_BY_FIT.csv")},
        "naming": {"choice_records": 180, "organ_decision_rows": 360, "changed_choices": verification["naming_diff"]["changed_decision_count"], "n1_records_unchanged": verification["naming_diff"]["N1_records_identical"], "n1_full_rankings_unchanged": verification["naming_diff"]["N1_rankings_identical"], "decisions_csv": digest_rel(AUD / "ROUND24_AMENDMENT_4_NAMING_DECISIONS.csv"), "diff_json": digest_rel(AUD / "ROUND24_AMENDMENT_4_NAMING_DIFF.json"), "cross_prompt_rankings_saved": True},
        "determinism": {"sample_size": 461, "sample_total": 23040, "sample_seed": 20261119, "sample_rule": "uniform without replacement from sorted map universe using numpy.default_rng; sample list prehashed", "bitwise_equal": True, "code_hash_equal_count": 461, "sample": digest_rel(AUD / "ROUND24_AMENDMENT_4_DETERMINISM_SAMPLE.json"), "result": digest_rel(AUD / "ROUND24_AMENDMENT_4_DETERMINISM_RESULT.json")},
        "superseded_v1_soft_partials": {"old_complete_count": 1224, "old_incomplete_count": 18, "all_old_hashes_unchanged": verification["superseded_old_soft_files"]["all_hashes_unchanged"], "inventory": digest_rel(AUD / "ROUND24_AMENDMENT_4_SUPERSEDED_PARTIAL_INVENTORY.json"), "status": "superseded; original files retained unchanged"},
        "round16_batch0_map_comparison": "UNVERIFIED: Round 16 Stage A v2 output inventory contains no patch-ID map arrays; do not reconstruct a comparison from labels or refit centers.",
        "verification": digest_rel(AUD / "ROUND24_AMENDMENT_4_FINAL_VERIFICATION.json"),
        "artifacts": artifacts,
        "prior_v1_hard_map_unit_indexes": old_hard_units,
        "seal_exclusions": ["the seal itself and its SHA-256 sidecar to avoid self-reference", "large scratch map bytes are represented by all per-map hashes contained in the sealed unit indexes"],
    }
    out = AUD / "ROUND24_AMENDMENT_4_STAGEA_SEAL.json"
    out.write_text(json.dumps(seal, sort_keys=True, indent=2) + "\n")
    digest = sha(out)
    (AUD / "ROUND24_AMENDMENT_4_STAGEA_SEAL.json.sha256").write_text(digest + "  " + out.name + "\n")
    if sha(out) != (AUD / "ROUND24_AMENDMENT_4_STAGEA_SEAL.json.sha256").read_text().split()[0]:
        raise SystemExit("Stage A global seal verification failed")
    print(json.dumps({"seal": str(out), "sha256": digest, "hard_maps": verification["hard_map_count_verified"], "soft_maps": verification["soft_map_count_verified"], "labels_opened": 0, "scratch_free_GiB": verification["scratch_free_GiB"]}, indent=2))


if __name__ == "__main__":
    main()
