"""Train one reference classifier with the TFM protocol (notebook 02) for a given seed.

Differences from the notebook, all deliberate:
  * --seed also drives the balanced sampler order (the notebook fixed it to SPLIT_SEED=42),
    so repeated seeds vary initialisation, augmentation AND data order.
  * DataLoaders use worker processes (the notebook used none).
  * After training, the best checkpoint is evaluated on validation and test and the logits are
    stored, so that seeds can be aggregated and compared with paired statistics later.

Run from the project root:
    python paper/experiments/train_ref.py --model convnext_tiny --seed 42
"""

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader

from photovoltaic_xai import CLASS_NAMES, PROTOCOL_ID
from photovoltaic_xai.balance import BalancedPatternSampler, BalancePlan
from photovoltaic_xai.dataset import PairedELTransform, PVELADDataset
from photovoltaic_xai.metrics import compute_metrics, optimize_thresholds
from photovoltaic_xai.models import (
    parameter_groups,
    predict,
    recalibrate_batchnorm,
    seed_everything,
    warmup_cosine,
)
from photovoltaic_xai.preparation import load_preparation

sys.path.insert(0, str(Path(__file__).resolve().parent))
from archs import build_model  # noqa: E402


class SeededBalancedSampler(BalancedPatternSampler):
    """Same balancing plan, with the permutation/shuffle seed exposed (42 == original)."""

    def __init__(self, labels, plan, *, ids, sampler_seed):
        self.sampler_seed = int(sampler_seed)
        super().__init__(labels, plan, ids=ids)

    def _permutation(self, indices, pattern):
        ordered = np.asarray(sorted(indices.tolist(), key=lambda i: self.ids[i]), dtype=int)
        encoded = json.dumps([self.sampler_seed, pattern], separators=(",", ":")).encode()
        seed = int.from_bytes(hashlib.sha256(encoded).digest()[:8], "big")
        return np.random.default_rng(seed).permutation(ordered)

    def __iter__(self):
        streams = [
            group[(self.epoch * budget + np.arange(budget)) % len(group)]
            for group, budget in zip(self._groups, self._budgets)
        ]
        rng = np.random.default_rng([self.sampler_seed, self.epoch])
        remaining = np.asarray(self._budgets, dtype=np.int64)
        positions = np.zeros(len(streams), dtype=int)
        output = []
        while remaining.sum():
            draw = int(rng.integers(int(remaining.sum())))
            k = int(np.searchsorted(np.cumsum(remaining), draw, side="right"))
            output.append(int(streams[k][positions[k]]))
            positions[k] += 1
            remaining[k] -= 1
        return iter(output)


def log(*args):
    print(time.strftime("%H:%M:%S"), *args, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--image-size", type=int, default=512)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--max-epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--effective-batch-size", type=int, default=32)
    ap.add_argument("--out", default="outputs/runs")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--prepared", default=None,
                    help="alternative prepared JSON (e.g. the naive split); default: TFM split")
    args = ap.parse_args()

    root = Path.cwd().resolve()
    tag = args.tag or f"{args.model}_r{args.image_size}_s{args.seed}"
    out = root / args.out / tag
    if (out / "run.json").is_file() and json.loads((out / "run.json").read_text()).get(
        "status"
    ) == "complete":
        log("already complete:", out)
        return
    out.mkdir(parents=True, exist_ok=True)

    config = {
        "seed": args.seed,
        "sampler_seed": args.seed,
        "image_size": args.image_size,
        "batch_size": args.batch_size,
        "effective_batch_size": args.effective_batch_size,
        "lr_backbone": 1e-4,
        "lr_head": 5e-4,
        "weight_decay": 0.01,
        "amp": True,
        "max_epochs": args.max_epochs,
        "patience": args.patience,
        "warmup_epochs": 2,
        "model_name": args.model,
        "workers": args.workers,
    }
    device = torch.device("cuda")
    if args.prepared:
        prepared = json.loads((root / args.prepared).read_text())
        config["prepared"] = args.prepared
    else:
        prepared = load_preparation(root)
    norm = prepared["normalization"]
    recs = {s: [r for r in prepared["records"] if r["split"] == s] for s in ("train", "val", "test")}

    seed_everything(args.seed)
    train_tf = PairedELTransform(args.image_size, mean=norm["mean"], std=norm["std"], training=True)
    eval_tf = PairedELTransform(args.image_size, mean=norm["mean"], std=norm["std"])
    train_set = PVELADDataset(recs["train"], root, train_tf)
    val_set = PVELADDataset(recs["val"], root, eval_tf)
    test_set = PVELADDataset(recs["test"], root, eval_tf, allow_test=True)
    sampler = SeededBalancedSampler(
        [r["labels"] for r in recs["train"]],
        BalancePlan.from_dict(prepared["balance"]),
        ids=[r["id"] for r in recs["train"]],
        sampler_seed=args.seed,
    )
    common = dict(num_workers=args.workers, pin_memory=True, persistent_workers=args.workers > 0)
    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        sampler=sampler,
        generator=torch.Generator().manual_seed(args.seed),
        **common,
    )
    val_loader = DataLoader(val_set, batch_size=32, shuffle=False, **common)
    test_loader = DataLoader(test_set, batch_size=32, shuffle=False, num_workers=args.workers)
    calib_set = PVELADDataset(recs["train"], root, eval_tf)
    calib_order = np.random.default_rng(args.seed).permutation(len(calib_set)).tolist()
    calib_loader = DataLoader(calib_set, batch_size=args.batch_size, sampler=calib_order,
                              num_workers=args.workers)

    model = build_model(args.model, pretrained=True).to(device).eval()
    n_params = sum(p.numel() for p in model.parameters())
    criterion = nn.BCEWithLogitsLoss()
    optimizer = AdamW(
        parameter_groups(model, config["lr_backbone"], config["lr_head"]),
        weight_decay=config["weight_decay"],
    )
    accumulation = args.effective_batch_size // args.batch_size
    updates_per_epoch = math.ceil(len(train_loader) / accumulation)
    scheduler = warmup_cosine(
        optimizer, config["warmup_epochs"] * updates_per_epoch, args.max_epochs * updates_per_epoch
    )
    scaler = torch.amp.GradScaler("cuda", enabled=True)
    run = {
        "protocol_id": PROTOCOL_ID,
        "data_fingerprint": prepared["data_fingerprint"],
        "class_names": list(CLASS_NAMES),
        "config": config,
        "parameters": n_params,
        "status": "running",
        "completed_updates": 0,
    }
    (out / "run.json").write_text(json.dumps(run, indent=2))
    history, best_map, stale = [], -math.inf, 0
    torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    log(f"{tag}: {n_params / 1e6:.2f}M params, {len(train_loader)} batches/epoch")

    for epoch in range(1, args.max_epochs + 1):
        t0 = time.perf_counter()
        sampler.set_epoch(epoch - 1)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        epoch_updates = run["completed_updates"]
        loss_sum, n_img, accumulated = 0.0, 0, 0
        lrs = [g["lr"] for g in optimizer.param_groups]
        for i, batch in enumerate(train_loader):
            images = batch["image"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", enabled=True):
                loss = criterion(model(images), labels)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite loss")
            count = len(images)
            scaler.scale(loss * count).backward()
            loss_sum += float(loss.detach()) * count
            n_img += count
            accumulated += count
            if (i + 1) % accumulation == 0 or i + 1 == len(train_loader):
                scaler.unscale_(optimizer)
                for p in model.parameters():
                    if p.grad is not None:
                        p.grad.div_(accumulated)
                prev = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= prev:
                    run["completed_updates"] += 1
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                accumulated = 0
        if run["completed_updates"] == epoch_updates:
            raise RuntimeError("No effective optimizer update")
        t_cal = time.perf_counter()
        calib = recalibrate_batchnorm(model, calib_loader, device)
        t_cal = time.perf_counter() - t_cal
        val = predict(model, val_loader, device=device)
        val_loss = F.binary_cross_entropy_with_logits(
            torch.from_numpy(val["logits"]), torch.from_numpy(val["labels"])
        ).item()
        # Same selection criterion as the thesis: mAP on FP32 sigmoid probabilities.
        val_map = compute_metrics(val["labels"], val["probabilities"])["overall"]["map"]
        if val_map > best_map:
            best_map, stale = val_map, 0
            run.update(best_epoch=epoch, best_map=best_map)
            torch.save(model.state_dict(), out / "best.pt")
        else:
            stale += 1
        history.append(
            {"epoch": epoch, "train_loss": loss_sum / n_img, "val_loss": val_loss,
             "val_map": val_map, "lr_backbone": lrs[0], "lr_head": lrs[-1],
             "bn_calibration_images": calib, "bn_calibration_seconds": t_cal,
             "epoch_seconds": time.perf_counter() - t0}
        )
        run["completed_epochs"] = epoch
        pd.DataFrame(history).to_csv(out / "history.csv", index=False)
        log(f"{tag} ep{epoch}: train={loss_sum / n_img:.4f} val={val_loss:.4f} "
            f"mAP={val_map:.5f} ({time.perf_counter() - t0:.0f}s)")
        if stale >= args.patience:
            break

    run["training_cost"] = {
        "training_seconds": time.perf_counter() - started,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "device": torch.cuda.get_device_name(device),
    }
    run["stop_reason"] = "early_stopping" if stale >= args.patience else "max_epochs"

    # Final evaluation of the selected checkpoint on validation and test.
    model.load_state_dict(torch.load(out / "best.pt", map_location=device, weights_only=True))
    preds = {"val": predict(model, val_loader, device=device),
             "test": predict(model, test_loader, device=device)}
    for split, p in preds.items():
        np.savez_compressed(out / f"{split}.npz", ids=np.asarray(p["ids"]), labels=p["labels"],
                            logits=p["logits"])
    thresholds = optimize_thresholds(preds["val"]["labels"], preds["val"]["probabilities"])
    run["metrics"] = {
        split: compute_metrics(p["labels"], p["probabilities"], thresholds, logits=p["logits"])
        for split, p in preds.items()
    }
    run["status"] = "complete"
    (out / "run.json").write_text(json.dumps(run, indent=2))
    t = run["metrics"]["test"]["overall"]
    log(f"DONE {tag}: best_ep={run['best_epoch']} test mAP={t['map']:.5f} F1={t['f1_macro']:.5f}")


if __name__ == "__main__":
    main()
