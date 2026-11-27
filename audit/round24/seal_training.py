"""Verify and seal the Round 24 seed-0 snapshot set without reading labels."""
import hashlib
import json
import shutil
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
AUD = ROOT / "audit/round24"
SCR = Path.home() / "stego_scratch/round24/runs"
EXPECTED = (0, 100, 200, 300, 500, 1000)
DECLARATIONS = {
    "DECLARED.md": "c3f66e864851f86cfba16de48fbedd9d2ae206e16c789affcc5b574736032037",
    "DECLARED_AMENDMENT_1.md": "c7ea01882e7f92d73a137d61014c65b68b3b04632940b110d080251c875d1e3b",
    "DECLARED_ADDENDUM_2.md": "571933fe15b967410418cfb788b972c481c00a46d3a222f3a8c585d7fe41b142",
    "DECLARED_ADDENDUM_3.md": "590a7e7d31d360e5b6e71a157e172dc7073886c19e49bfd938cf65a35431f21a",
}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


decl_hashes = {name: sha(AUD / name) for name in DECLARATIONS}
if decl_hashes != DECLARATIONS:
    raise SystemExit(f"Declaration hash mismatch: {decl_hashes}")

units = []
for arm in ("W", "R"):
    for fold in range(5):
        run = SCR / f"{arm}_seed0" / f"fold_{fold}"
        if not (run / "train_snapshots.jsonl").is_file():
            raise SystemExit(f"Missing training log: {run}")
        for batch in EXPECTED:
            stem = f"snapshot_batch{batch:04d}"
            ck = run / f"{stem}.pt"
            meta = run / f"{stem}.json"
            if not ck.is_file() or not meta.is_file():
                raise SystemExit(f"Missing snapshot pair: {run}/{stem}")
            record = json.loads(meta.read_text())
            ck_hash, meta_hash = sha(ck), sha(meta)
            if (record.get("sha256") != ck_hash or record.get("arm") != arm
                    or record.get("fold") != fold or record.get("seed") != 0
                    or record.get("batch") != batch or record.get("labels_opened") != 0):
                raise SystemExit(f"Snapshot metadata/hash mismatch: {meta}")
            units.append({
                "arm": arm, "fold": fold, "seed": 0, "batch": batch,
                "checkpoint": str(ck), "checkpoint_sha256": ck_hash,
                "sidecar": str(meta), "sidecar_sha256": meta_hash,
                "bytes": ck.stat().st_size, "labels_opened": 0,
            })

if len(units) != 60:
    raise SystemExit(f"Expected 60 snapshots, got {len(units)}")
manifest = {
    "round": 24,
    "stage": "training snapshots only; Stage A predictions and Stage B scoring pending",
    "created_epoch": time.time(),
    "declaration_sha256": decl_hashes,
    "checkpoint_count": len(units),
    "arms": ["W", "R"], "folds": list(range(5)),
    "seed": 0, "batches": list(EXPECTED),
    "training_units": units,
    "training_log_repair": json.loads((AUD / "RUN24_LOG_REPAIR.json").read_text()),
    "labels_opened": 0,
    "scratch_free_GiB": shutil.disk_usage(Path.home() / "stego_scratch/round24").free / 2**30,
}
out = AUD / "RUN24_TRAINING_SEAL.json"
tmp = out.with_suffix(".json.partial")
tmp.write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n")
tmp.replace(out)
seal = sha(out)
(AUD / "RUN24_TRAINING_SEAL.sha256").write_text(f"{seal}  RUN24_TRAINING_SEAL.json\n")
print(json.dumps({"seal": str(out), "sha256": seal, "snapshots": len(units),
                  "labels_opened": 0, "scratch_free_GiB": manifest["scratch_free_GiB"]}, indent=2))
