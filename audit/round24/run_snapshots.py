"""Resumable, label-free Round 24 seed-0 correspondence training snapshots."""
import argparse
import hashlib
import json
import os
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from audit.round24 import train as base

ROOT = base.ROOT
AUD = base.AUD
SCR = base.SCR
SNAPS = (0, 100, 200, 300, 500, 1000)
ADD3_HASH = "590a7e7d31d360e5b6e71a157e172dc7073886c19e49bfd938cf65a35431f21a"
SESSION = SCR / "round24_session.json"


def isolated_gate(unit):
    free = shutil.disk_usage(SCR).free / (2 ** 30)
    with (AUD / "RUN24_FREE_SPACE.jsonl").open("a") as f:
        f.write(json.dumps({"unit": unit, "free_GiB": free, "time": time.time()}) + "\n")
    if free < 15:
        raise RuntimeError("STOP: scratch free space below 15 GiB")
    return free


# Keep the sealed timing log immutable; this run writes its own checks.
base.gate = isolated_gate


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def check_runtime(unit):
    if not SESSION.exists():
        raise RuntimeError("Run session clock has not been initialized")
    session = json.loads(SESSION.read_text())
    elapsed = time.time() - session["start_epoch"]
    if elapsed >= 24 * 3600:
        raise RuntimeError(f"STOP: amended 24-hour cap reached before {unit}; elapsed={elapsed/3600:.3f}h")
    free = base.gate(unit)
    return elapsed, free


def save_snapshot(run, model, opt, batch, arm, fold, seed, data, losses, device):
    elapsed, free = check_runtime(f"snapshot output {arm}/fold{fold}/batch{batch}")
    ck = {
        "model": model.state_dict(),
        "optimizer": opt.state_dict(),
        "batch": int(batch), "seed": int(seed), "fold": int(fold), "arm": arm,
        "device": device, "losses": losses,
        "fold_rng_state": data.rng.bit_generator.state,
        "python_rng_state": random.getstate(),
        "numpy_rng_state": np.random.get_state(),
        "torch_rng_state": torch.get_rng_state(),
        "mps_rng_state": torch.mps.get_rng_state() if device == "mps" and hasattr(torch.mps, "get_rng_state") else None,
        "labels_opened": 0,
        "declarations": {
            "DECLARED.md": base.DECL_HASH,
            "DECLARED_AMENDMENT_1.md": base.AMEND_HASH,
            "DECLARED_ADDENDUM_2.md": base.ADD2_HASH,
            "DECLARED_ADDENDUM_3.md": ADD3_HASH,
        },
        "elapsed_wall_hours": elapsed / 3600,
        "scratch_free_GiB": free,
    }
    dst = run / f"snapshot_batch{batch:04d}.pt"
    tmp = dst.with_suffix(".pt.tmp")
    torch.save(ck, tmp)
    os.replace(tmp, dst)
    rec = {
        "arm": arm, "seed": seed, "fold": fold, "batch": batch,
        "checkpoint": str(dst), "sha256": sha(dst), "losses": losses,
        "elapsed_wall_hours": elapsed / 3600, "scratch_free_GiB": free,
        "labels_opened": 0,
    }
    (run / f"snapshot_batch{batch:04d}.json").write_text(json.dumps(rec, indent=2) + "\n")
    with (AUD / "RUN24_SNAPSHOT_LEDGER.jsonl").open("a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps({"event": "snapshot_sealed", **rec}), flush=True)
    return dst


def run_fold(arm, fold, seed=0):
    base.verify_contract()
    if sha(AUD / "DECLARED_ADDENDUM_3.md") != ADD3_HASH:
        raise RuntimeError("Addendum 3 hash mismatch")
    check_runtime(f"initialize {arm}/fold{fold}")
    torch.set_num_threads(2)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    cfg = json.loads((ROOT / "src_eagle/configs/ct_seed0_full.json").read_text())
    cfg["_root"] = str(ROOT)
    cfg["paths"]["backbone_folder"] = str(Path.home() / "stego_scratch/round16/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224")
    extractor = base.KeyExtractor(cfg, device=device)
    model = base.ResidualHead().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=5e-4)
    params = type("P", (), {"pointwise": True, "zero_clamp": True, "stabalize": True,
                            "shift_bias": 0., "shift_value": 3.5, "feature_samples": 11,
                            "neg_samples": 5})()
    corr = base.Corr(params)
    data = base.FoldData(arm, fold, seed)
    run = SCR / "runs" / f"{arm}_seed{seed}" / f"fold_{fold}"
    run.mkdir(parents=True, exist_ok=True)
    log = run / "train_snapshots.jsonl"
    device_state = torch.mps.get_rng_state() if device == "mps" and hasattr(torch.mps, "get_rng_state") else None
    completed = [b for b in SNAPS if (run / f"snapshot_batch{b:04d}.pt").exists()]
    if completed:
        last = max(completed)
        ck_path = run / f"snapshot_batch{last:04d}.pt"
        if sha(ck_path) != json.loads((run / f"snapshot_batch{last:04d}.json").read_text())["sha256"]:
            raise RuntimeError(f"Checkpoint hash mismatch: {ck_path}")
        ck = torch.load(ck_path, map_location=device, weights_only=False)
        if ck["arm"] != arm or ck["fold"] != fold or ck["seed"] != seed:
            raise RuntimeError("Checkpoint identity mismatch")
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["optimizer"])
        data.rng.bit_generator.state = ck["fold_rng_state"]
        random.setstate(ck["python_rng_state"]); np.random.set_state(ck["numpy_rng_state"])
        torch.set_rng_state(ck["torch_rng_state"])
        if device == "mps" and ck.get("mps_rng_state") is not None:
            torch.mps.set_rng_state(ck["mps_rng_state"])
        start_batch = last
        losses = ck["losses"]
        print(json.dumps({"event": "resume", "arm": arm, "fold": fold, "batch": last, "device": device}), flush=True)
    else:
        start_batch = 0
        losses = []
        save_snapshot(run, model, opt, 0, arm, fold, seed, data, losses, device)
    next_snapshots = [b for b in SNAPS if b > start_batch]
    max_batch = max(next_snapshots, default=start_batch)
    started = time.monotonic()
    with log.open("a") as fp:
        for batch in range(start_batch + 1, max_batch + 1):
            check_runtime(f"optimizer update {arm}/fold{fold}/{batch}")
            ai, pi = data.sample_batch(16)
            ia, ta = data.inputs_features(ai); ip, tp = data.inputs_features(pi)
            ia, ip, ta, tp = ia.to(device), ip.to(device), ta.to(device), tp.to(device)
            model.train(); ka = extractor(ia); kp = extractor(ip)
            sa = model(ta, ka); sp = model(tp, kp)
            c1 = torch.rand((16, 11, 11, 2), device=device) * 2 - 1
            c2 = torch.rand((16, 11, 11, 2), device=device) * 2 - 1
            fa = base.sample(ka, c1); fp_ = base.sample(kp, c2)
            ca = base.sample(sa, c1); cp = base.sample(sp, c2)
            pos, _ = corr.helper(fa, fp_, ca, cp, POS=True)
            neg = []
            for _ in range(5):
                perm = base.super_perm(16, torch.device(device))
                fn = base.sample(ka[perm], c2); cn = base.sample(sa[perm], c2)
                nloss, _ = corr.helper(fa, fn, ca, cn, POS=False)
                neg.append(nloss.mean())
            loss = .1 * (.25 * pos.mean() + .63 * torch.stack(neg).mean())
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite loss at {arm}/fold{fold}/batch{batch}")
            opt.zero_grad(set_to_none=True); loss.backward()
            if not all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None):
                raise RuntimeError(f"Nonfinite gradient at {arm}/fold{fold}/batch{batch}")
            opt.step()
            row = {"arm": arm, "fold": fold, "seed": seed, "batch": batch,
                   "loss": float(loss.detach().cpu()), "positive": float(pos.mean().detach().cpu()),
                   "negative": float(torch.stack(neg).mean().detach().cpu()), "labels_opened": 0}
            losses.append(row); fp.write(json.dumps(row) + "\n"); fp.flush()
            if batch in (1, 20) or batch % 25 == 0:
                if device == "mps": torch.mps.synchronize()
                print(json.dumps({"event": "progress", **row,
                                  "unit_elapsed_s": time.monotonic() - started}), flush=True)
            if batch in next_snapshots:
                save_snapshot(run, model, opt, batch, arm, fold, seed, data, losses, device)
    extractor.close()
    if max_batch != 1000:
        raise RuntimeError(f"Training ended unexpectedly at batch {max_batch}")
    return {"arm": arm, "fold": fold, "seed": seed, "status": "complete", "last_batch": max_batch,
            "elapsed_s": time.monotonic() - started, "labels_opened": 0}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--arm", choices=("W", "R"), required=True)
    p.add_argument("--fold", type=int, required=True, choices=range(5))
    p.add_argument("--seed", type=int, default=0, choices=(0,))
    a = p.parse_args()
    print(json.dumps(run_fold(a.arm, a.fold, a.seed)), flush=True)
