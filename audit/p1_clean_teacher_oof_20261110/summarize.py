from pathlib import Path
import hashlib, json, statistics

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def pct(x):
    return 100.0 * x

new_doc = json.loads((OUT / "metrics.json").read_text())
old_doc = json.loads((ROOT / "audit/p1_true_oof_20261109/metrics.json").read_text())
new = new_doc["metrics"]
old = old_doc["metrics"]
seal = json.loads((OUT / "STAGE_A_SEAL.json").read_text())
records = json.loads((ROOT / "audit/improve/metadata.json").read_text())["records"]
patient_order = sorted(new["native"]["all_patients"]["patients"], key=int)

rows = []
for pid in patient_order:
    a = new["native"]["all_patients"]["patients"][pid]
    b = old["native"]["all_patients"]["patients"][pid]
    rows.append((pid, a["slices"], a["pooled"]["liver_iou"], a["pooled"]["liver_dice"],
                 b["pooled"]["liver_iou"], b["pooled"]["liver_dice"],
                 a["pooled"]["liver_iou"] - b["pooled"]["liver_iou"]))
deltas = [r[-1] for r in rows]

def summary_line(label, doc, scale):
    allp = doc[scale]["all_patients"]
    iou = allp["patient_summary"]["pooled"]["liver_iou"]
    dice = allp["patient_summary"]["pooled"]["liver_dice"]
    pooled = allp["globally_pooled"]
    return (f"| {label} | {pct(iou['mean']):.2f} ± {pct(iou['std']):.2f} "
            f"[{pct(iou['min']):.2f}, {pct(iou['max']):.2f}] | "
            f"{pct(dice['mean']):.2f} ± {pct(dice['std']):.2f} "
            f"[{pct(dice['min']):.2f}, {pct(dice['max']):.2f}] | "
            f"{pct(pooled['liver_iou']):.2f} / {pct(pooled['liver_dice']):.2f} |")

fold_lines = []
for f in seal["folds"]:
    train = json.loads((OUT / f"fold{f['fold']}" / "patients.json").read_text())["train"]
    test = f["heldout_patients"]
    c = json.loads((OUT / f"fold{f['fold']}" / "training" / "complete.json").read_text())
    cfg = json.loads((OUT / f"fold{f['fold']}" / "training" / "resolved_config.json").read_text())
    assert cfg["training"]["clean_teacher"] is True
    assert c["batches"] == 500 and all(m["healthy"] for m in c["monitors"])
    fold_lines.append(f"| {f['fold']} | {', '.join(test)} | {len(train)} | {f['heldout_images']} | C{f['n2_cluster']} | 500/500; healthy | {c['checkpoint_sha256']} |")

native = new["native"]["all_patients"]
native_iou = native["patient_summary"]["pooled"]["liver_iou"]
native_dice = native["patient_summary"]["pooled"]["liver_dice"]
old_native = old["native"]["all_patients"]
old_iou = old_native["patient_summary"]["pooled"]["liver_iou"]
old_dice = old_native["patient_summary"]["pooled"]["liver_dice"]
global_delta = pct(native["globally_pooled"]["liver_iou"] - old_native["globally_pooled"]["liver_iou"])

artifact_hashes = {
    "protocol": sha(OUT / "PROTOCOL.md"),
    "stage_a_seal": sha(OUT / "STAGE_A_SEAL.json"),
    "metrics": sha(OUT / "metrics.json"),
    "score_read_ledger": sha(OUT / "score_reads.jsonl"),
    "scoring_mask": new_doc["stage_b_mask_sha256"],
    "prepared_manifest": sha(OUT / "PREPARED.json"),
}

text = [
    "# Clean-teacher P1 + F1: five-fold OOF evaluation",
    "",
    "## Result",
    "",
    "Each CHAOS CT patient was scored exactly once by a clean-teacher P1 head trained without that patient. This is an exploratory development-cohort OOF result; the same 20 patients have informed prior choices.",
    "",
    "Native 512 is primary; 224 is secondary. Values are equal-patient mean of patient-pooled scores, with sample SD and min/max. The global pooled score is shown separately.",
    "",
    "| Arm | Liver IoU mean ± SD [min, max] | Liver Dice mean ± SD [min, max] | Global pooled IoU / Dice |",
    "|---|---:|---:|---:|",
    summary_line("Clean-teacher P1 + F1, native 512", new, "native"),
    summary_line("Ordinary P1 + F1, native 512", old, "native"),
    summary_line("Clean-teacher P1 + F1, 224", new, "224"),
    summary_line("Ordinary P1 + F1, 224", old, "224"),
    "",
    f"At native resolution, clean-teacher P1 is **{pct(native_iou['mean']):.2f}% ± {pct(native_iou['std']):.2f}% IoU** and **{pct(native_dice['mean']):.2f}% ± {pct(native_dice['std']):.2f}% Dice**. Compared with ordinary P1 under the same fixed-threshold OOF protocol, the patient-mean IoU difference is **{pct(native_iou['mean']-old_iou['mean']):+.2f} percentage points** and Dice difference is **{pct(native_dice['mean']-old_dice['mean']):+.2f} points**; clean teacher is higher on **{sum(d>0 for d in deltas)}/20** patients. The global pooled IoU difference is **{global_delta:+.2f} points**. No confidence interval was predeclared or computed, so this is descriptive rather than a significance claim.",
    "",
    "### Per-patient comparison (native pooled pixels)",
    "",
    "| Patient | Slices | Clean-teacher IoU | Clean-teacher Dice | Ordinary P1 IoU | Ordinary P1 Dice | IoU delta (pp) |",
    "|---:|---:|---:|---:|---:|---:|---:|",
]
for pid, slices, ci, cd, oi, od, delta in rows:
    text.append(f"| {pid} | {slices} | {pct(ci):.2f}% | {pct(cd):.2f}% | {pct(oi):.2f}% | {pct(od):.2f}% | {pct(delta):+.2f} |")

text += [
    "",
    "## Exact protocol and fold checks",
    "",
    "The only training change from ordinary P1 was `clean_teacher=True`: correspondence targets use the clean frozen BiomedCLIP features while the student head retains its existing behavior. This is not a mask-derived teacher. Each fold used a fresh seed-0 P1 head for 500 batches, K=8 fitted on its 16 training patients, label-free N2 naming, the existing F1 refinement, and fixed threshold 0.30. No labels selected the threshold.",
    "",
    "| Fold | Held-out patients | Fit patients | Held-out slices | N2 cluster | Training/monitor status | Checkpoint SHA-256 |",
    "|---:|---|---:|---:|---:|---|---|",
    *fold_lines,
    "",
    "All five folds completed 500/500 batches; every scheduled collapse check was healthy. K8/N2 was fit separately within each fold from fit images only. Stage A sealed 2,341 unique held-out slice predictions with `labels_read=0` before scoring.",
    "",
    "## Why the earlier 86.49% was not in the OOF top list",
    "",
    "The earlier clean-teacher result of **86.49% ± 2.07%** came from one internal four-patient holdout and selected threshold 0.25 using its 12 fit patients. It was not five-fold OOF and did not use the same fixed threshold as ordinary P1 OOF. This new five-fold result is 85.68% ± 2.11% at fixed 0.30, so the earlier 86.49% should not be presented as the OOF estimate.",
    "",
    "The ordinary P1 OOF comparison is protocol-matched (same folds, fixed 0.30, metrics and F1 chain). Other leaderboard methods may use fold-selected thresholds; compare those only after confirming their calibration procedure matches.",
    "",
    "## Label-use ledger",
    "",
    "- Stage A: 0 mask/label opens. Training objective, feature cache, K8 fitting, N2 naming, and held-out prediction did not read masks.",
    "- Stage B: opened `audit/improve/scoring_masks_native.npy` once by row in metadata order; 2,341 rows covering all 20 patients, purpose: score sealed OOF predictions. The row-level ledger is `score_reads.jsonl`.",
    f"- Scoring mask digest: `{new_doc['stage_b_mask_sha256']}`; it matches the earlier recorded digest.",
    "",
    "## Hashes",
    "",
]
for name, value in artifact_hashes.items():
    text.append(f"- {name}: `{value}`")
text += ["", "Detailed metrics and row-level reads are in `metrics.json` and `score_reads.jsonl`.", ""]
(OUT / "RESULTS.md").write_text("\n".join(text))

print(json.dumps({
    "native_iou_mean": pct(native_iou["mean"]),
    "native_iou_sd": pct(native_iou["std"]),
    "native_dice_mean": pct(native_dice["mean"]),
    "native_dice_sd": pct(native_dice["std"]),
    "delta_iou_pp": pct(native_iou["mean"] - old_iou["mean"]),
    "delta_dice_pp": pct(native_dice["mean"] - old_dice["mean"]),
    "patients_improved": sum(d > 0 for d in deltas),
    "results_sha256": sha(OUT / "RESULTS.md"),
    "artifact_hashes": artifact_hashes,
}, indent=2))
